# Arquitectura de `vox-pipe`

## 1. Visión general desacoplada (3 artefactos + servicio independiente)

El workspace está dividido en **6 crates** con separación estricta entre **captura**, **lógica de negocio**, **cola de trabajos** e **interfaz web**:

```text
┌──────────────────────────────────────────────────────────────────────┐
│                       vox-ingestor (Captura HQ)                      │
│  Audio OS (PipeWire/PulseAudio) → RawWavRecorder (48 kHz estéreo)    │
│       │                                                              │
│       ▼                                                              │
│  AUDIO_ARCHIVE_DIR/*.wav  +  INSERT recordings en SQLite (WAL)       │
│  (Opcional: --auto-transcribe / --auto-note encolan TRANSCRIBE)      │
└───────────────────────────────────────┬──────────────────────────────┘
                                        │
        SQLite (WAL): recordings | transcripts | notes | jobs | metrics
                                        │
┌───────────────────────────────────────▼──────────────────────────────┐
│                     vox-worker (Cola delgada)                        │
│  claim_next_job() → despacha sin lógica de negocio:                  │
│    • TRANSCRIBE    → vox_service::LazyWhisperService                 │
│    • TRANSLATE     → vox_service::NoteSynthesisService::translate    │
│    • SYNTHESIZE_MD → vox_service::NoteSynthesisService::synthesize   │
│  Persiste transcripts / notes / metrics y gestiona reintentos        │
└───────────────────────────────────────┬──────────────────────────────┘
                                        │
┌───────────────────────────────────────▼──────────────────────────────┐
│               vox-service (Lógica de negocio pura)                   │
│  Sin SQLite ni colas. Reutilizable por worker, CLI, UI o HTTP API.   │
│    • openrouter_stt.rs → endpoint STT dedicado (/api/v1/audio/transcriptions)
│                          (activable con USE_OPENROUTER_STT=true, bloques 8m)
│    • whisper.rs        → GPU auto (CUDA/Vulkan) + fallback CPU,      │
│    • silence.rs        → filtro silencios + remapeo de timestamps    │
│    • chunking.rs       → división por líneas con solapamiento        │
│    • note_service.rs   → síntesis directa o Map-Reduce + RAG + Vault │
│    • llm_chain.rs      → Gemini / OpenRouter (LLM_PROVIDER_ORDER)    │
│    • audio_file.rs     → inspección WAV y normalización 16 kHz mono  │
│    • obsidian.rs       → escritura/append seguro + lectura segura    │
└──────────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────────┐
│                      vox-ui (Panel Studio local)                     │
│  Axum en http://127.0.0.1:7878                                       │
│    • Streaming de audio con HTTP Range (206 Partial Content)         │
│    • Solicita TRANSCRIBE y SYNTHESIZE_MD bajo demanda en SQLite      │
│    • Lee notas del Vault con vox_service::read_vault_note_content    │
│    • Timestamps [HH:MM:SS] clicables sincronizados con el reproductor│
│    • Controla procesos vox-ingestor y vox-worker                     │
└──────────────────────────────────────────────────────────────────────┘
```

## 2. Crates del workspace

| Crate | Responsabilidad |
|---|---|
| `crates/vox-core/` | Entidades de dominio (`Recording`, `Transcript`, `NoteArtifact`, `Job`, `JobType::Transcribe \| Translate \| SynthesizeMd`), esquema/migraciones SQLite WAL, DSP y perfiles TOML. |
| `crates/vox-rag/` | Servicio RAG BM25 independiente del Vault (carpetas existentes, catálogo de títulos y extractos). |
| `crates/vox-service/` | **Toda la lógica de negocio** desacoplada de la cola: `NoteSynthesisService` (directo y Map-Reduce), `TranscriptionService`, `LazyWhisperService` (features opcionales `whisper`, `cuda`, `vulkan`), compactación de silencios con mapa de timestamps, `LlmChain` con prioridad configurable (`LLM_PROVIDER_ORDER`), parser multi-nota, `ObsidianNoteWriter` y `read_vault_note_content`. |
| `crates/vox-ingestor/` | Captura en alta calidad (`48 kHz estéreo 16-bit WAV`) sin cargar Whisper durante la grabación; soporta `--auto-transcribe`, `--auto-note`, `--with-mic`, `--live` e `--input-wav`. |
| `crates/vox-worker/` | Consumidor minimalista de cola SQLite (`main.rs`, `orchestrator.rs`, `repository.rs`). |
| `crates/vox-ui/` | Servidor web + UI oscura con sidebar, biblioteca de 3 artefactos, reproductor `<audio>` persistente, modales de acción, visor de transcripciones/Markdown con timestamps clicables y consolas en vivo. |

## 3. Pipeline optimizado para sesiones largas (ej. clases de 2 horas)

1. **Captura sin inferencia**: `vox-ingestor` graba WAV 48 kHz estéreo 16-bit en disco sin cargar modelos en RAM.
2. **Transcripción limpia y fiel al reloj original**:
   - `LazyWhisperService` carga el modelo solo cuando se solicita una transcripción, eligiendo GPU (`WHISPER_USE_GPU=auto|true|false`) con fallback limpio a CPU y limitando hilos (`WHISPER_THREADS` o mitad de núcleos, mín. 2).
   - `compact_silence_with_time_map` elimina silencios prolongados en memoria (con márgenes de 300 ms pre-roll y 600 ms post-roll) antes de pasar el PCM a `whisper.cpp`, manteniendo el `.wav` intacto y remapeando cada segmento al timestamp `[HH:MM:SS]` exacto del audio original.
   - Parámetros anti-alucinación activos: `suppress_blank`, `suppress_nst`, `no_speech_thold = 0.6` y `no_context = true`.
3. **Síntesis Map-Reduce en `vox-service`**:
   - Si la transcripción supera `VOX_CHUNK_WORD_THRESHOLD` (por defecto `4500` palabras), se divide en bloques de `~2800` palabras respetando líneas completas y con `150` palabras de solapamiento.
   - **Fase MAP**: extrae conceptos, definiciones, fórmulas LaTeX, ejercicios, tareas/fechas y timestamps por bloque.
   - **Fase REDUCE**: consolida todos los extractos junto con el contexto RAG del Vault en 1..N notas finales para Obsidian, acumulando tokens y costos de toda la corrida.

## 4. Esquema SQLite (3 artefactos + cola)

1. **`recordings`** — Artefacto 1: ruta del `.wav` crudo en alta calidad, `sample_rate`, `channels`, `bits_per_sample`, `duration_s`, `file_size_bytes`.
2. **`transcripts`** — Artefacto 2: texto con timestamps `[HH:MM:SS]` vinculado opcionalmente a `recording_id`.
3. **`notes`** — Artefacto 3: metadata de cada archivo Markdown creado/anexado en Obsidian vinculado a `recording_id` y `transcript_id`.
4. **`jobs`** — Cola atómica (`TRANSCRIBE` | `TRANSLATE` | `SYNTHESIZE_MD`) con `recording_id` y `transcript_id` ambos *nullable*.
5. **`metrics`** — Telemetría de proveedor, tokens, costo USD y rutas generadas.

Al abrir una base de datos antigua, `Database::init_schema()` migra automáticamente `transcripts` y reconstruye `jobs` de forma segura preservando todos los registros previos.
