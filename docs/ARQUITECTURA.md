# Arquitectura de `vox-pipe`

## 1. Visión general del pipeline

El sistema está dividido en **dos binarios desacoplados** que se comunican únicamente mediante una base de datos **SQLite en modo WAL**, compartiendo una librería portable (`vox-core`).

```text
┌──────────────────────────────────────────────────────────────────────┐
│                        vox-ingestor (Binario 1)                      │
│                                                                      │
│  Audio OS (PipeWire/PulseAudio o WASAPI) o archivo .wav              │
│       │                                                              │
│       ▼                                                              │
│  WavStreamRecorder (Downmix Mono + Resample 16 kHz + --trim-silence) │
│       │  (solo termina al recibir 'q' o Ctrl+C del usuario)          │
│       ▼                                                              │
│  SimulatedProgressBar + WhisperTranscriber (whisper.cpp local CPU)   │
│       │                                                              │
│       ▼                                                              │
│  SqliteTranscriptRepository ──► INSERT transcripts + INSERT jobs     │
└───────────────────────────────────────┬──────────────────────────────┘
                                        │
                                  SQLite (WAL)
                          transcripts | jobs | metrics
                                        │
┌───────────────────────────────────────▼──────────────────────────────┐
│                        vox-worker (Binario 2)                        │
│                                                                      │
│  claim_next_job() atómico (UPDATE ... RETURNING)                     │
│       │                                                              │
│       ├──► TRANSLATE     ──► LocalTranslator ──► encola SYNTHESIZE_MD│
│       └──► SYNTHESIZE_MD ──► vox-rag (BM25 + catálogo + carpetas)    │
│                                    │                                 │
│                                    ▼                                 │
│                       Prompt único ──► Gemini -> OpenRouter          │
│                                    │                                 │
│                                    ▼                                 │
│                       Parser multi-nota (<<<VOX_NOTE_START>>>)       │
│                                    │                                 │
│                                    ▼                                 │
│                       ObsidianNoteWriter (crear o append seguro)     │
│                       + registra telemetría en `metrics`             │
└──────────────────────────────────────────────────────────────────────┘
```

### ¿Por qué separar `vox-ingestor` y `vox-worker`?
- **Tolerancia a fallos y modo offline**: si no hay internet o una API falla, la transcripción cruda ya quedó guardada en SQLite y el job puede reintentarse después.
- **Bajo consumo durante grabaciones**: mientras grabas una clase o reunión larga, solo corre `vox-ingestor` escribiendo audio comprimido a 16 kHz Mono en disco (~0% CPU de inferencia).

---

## 2. Estructura de crates

### `crates/vox-core/` (100% portable)
Librería compartida sin dependencias de sistema operativo:
- `src/domain.rs`: Entidades del dominio (`Transcript`, `Job`, `JobType`, `JobStatus`, `Metric`, `AudioChunk`, `TranscriptionResult`) y *traits* (interfaces): `AudioCapturer`, `Transcriber`, `Translator`, `Synthesizer`.
- `src/db.rs`: Inicialización automática de SQLite con `WAL`, `NORMAL`, `busy_timeout = 5000` y operaciones de cola atómica (`claim_next_job`).
- `src/dsp.rs`: Mezcla a Mono (`downmix_to_mono`), detección de silencio por energía RMS (`is_silence`) y resampling a 16 kHz (`MonoResampler` con `rubato`).
- `src/profile.rs`: Parser de archivos `profiles/*.toml` (`Profile`).

### `crates/vox-ingestor/` (Patrón Orquestador + SOLID)
Diseñado alrededor de **`IngestionOrchestrator`** (`src/orchestrator.rs`), cuyo método `run()` lee como una secuencia clara de pasos delegados a funciones auxiliares pequeñas y colaboradores inyectados por *trait*:

| Archivo | Responsabilidad única (SOLID) |
|---|---|
| `src/orchestrator.rs` | Coordina el flujo completo: capturar → validar audio → transcribir con barra de progreso → persistir → limpiar temporales. |
| `src/source.rs` | Representa y valida la fuente (`CaptureSource::System` o `CaptureSource::App(String)`). |
| `src/linux_pulse.rs` | Captura en Linux vía `libpulse-binding` / `libpulse-simple-binding`. Usa `@DEFAULT_MONITOR@` para todo el sistema o crea `module-null-sink` + `module-loopback` para aislar una app y restaura el enrutamiento en `Drop`. |
| `src/windows_wasapi.rs` | Adaptador reservado para WASAPI Process Loopback en Windows (`#[cfg(target_os = "windows")]`). |
| `src/recorder.rs` | `WavStreamRecorder`: convierte chunks entrantes a 16 kHz Mono en streaming y aplica recorte opcional de silencios con margen natural (`silence_margin_ms`). |
| `src/control.rs` | `SessionControl` / `CliSessionController`: escucha `p`, `r`, `q` y `Ctrl+C` sin bloquear la captura. |
| `src/progress.rs` | `ProgressReporter` / `SimulatedProgressBar`: barra animada con curva asíntotica hasta 95% y cierre limpio en 100% o error. |
| `src/whisper.rs` | `WhisperTranscriber`: ejecuta `whisper.cpp` (`whisper-rs`) en `spawn_blocking`, detecta idioma y formatea timestamps `[HH:MM:SS]`. |
| `src/audio_file.rs` | `load_wav_as_16khz_mono`: lee cualquier archivo `.wav` y lo normaliza a 16 kHz Mono `f32`. |
| `src/repository.rs` | `TranscriptRepository` / `SqliteTranscriptRepository`: abstrae la persistencia en SQLite. |
| `src/main.rs` | Raíz de composición: parsea argumentos CLI, instancia implementaciones concretas y llama al orquestador. |

### `crates/vox-rag/` (Servicio RAG independiente y ligero)
Crate completamente desacoplado de LLMs y de `vox-worker` (solo depende de `anyhow` y `serde`):
- Define el *trait* `RagService` y su implementación local `LocalVaultRag`.
- Extrae carpetas existentes en el Vault, catálogo acotado de títulos (para enlaces `[[...]]` y detección de notas existentes) y Top-K extractos por BM25 sin frontmatter YAML.

### `crates/vox-worker/` (Patrón Orquestador + SOLID)
- `src/orchestrator.rs`: `WorkerOrchestrator` — coordina recuperación al inicio, reclamación de jobs, consulta al RAG con degradación segura, síntesis, parseo, escritura y reintentos.
- `src/prompt.rs`: Construye un único `SynthesisPrompt` compartido entre todos los proveedores LLM, con reglas de granularidad (`[notes]` del perfil) y delimitadores `<<<VOX_NOTE_START>>>` / `<<<VOX_NOTE_END>>>`.
- `src/llm_chain.rs`: Cadena `GeminiProvider -> OpenRouterProvider` con clasificación de errores reintentables (429 / 5xx / red) vs fatales (400 / 401 / sin keys).
- `src/parser.rs`: Extrae 1..N notas con frontmatter YAML y aplica fallback seguro a 1 nota si el modelo omite delimitadores.
- `src/obsidian.rs`: `ObsidianNoteWriter` — sanitiza rutas contra *path traversal*, aplica prioridad de carpeta (`context` del usuario > `folder` de la IA > `output_subdir`) y realiza **merge de frontmatter + append fechado** si el archivo ya existe.
- `src/repository.rs`: *Trait* `WorkerRepository` sobre `vox_core::Database`.
- `src/translator.rs`: Adaptador para traducción local (`LocalTranslator`).
- `src/main.rs`: Raíz de composición y bucle asíncrono con Tokio.

---

## 3. Esquema SQLite

Al abrir la base de datos por primera vez se aplican:
- `PRAGMA journal_mode = WAL;` (lecturas y escrituras concurrentes entre `vox-ingestor` y `vox-worker`).
- `PRAGMA synchronous = NORMAL;`
- `PRAGMA busy_timeout = 5000;`
- `PRAGMA foreign_keys = ON;`

Tablas principales:
1. **`transcripts`**: Fuente de verdad inmutable con el texto crudo de `whisper.cpp`, app de origen, perfil, idioma detectado y duración.
2. **`jobs`**: Cola de trabajos (`TRANSLATE` | `SYNTHESIZE_MD`) con estado (`PENDING` | `PROCESSING` | `DONE` | `FAILED`), reintentos y log de errores. Los trabajos se reclaman atómicamente con `UPDATE ... RETURNING`.
3. **`metrics`**: Telemetría por job (proveedor utilizado, tokens de entrada/salida, costo estimado y ruta final de la nota generada).
