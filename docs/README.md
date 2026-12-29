# Documentación de `vox-pipe`

`vox-pipe` es un pipeline local en Rust de bajo consumo (CPU y RAM, con aceleración GPU opcional vía CUDA o Vulkan) organizado alrededor de **3 artefactos independientes**:
1. **Audio crudo de alta calidad** (WAV 48 kHz estéreo 16-bit guardado en `AUDIO_ARCHIVE_DIR`, reproducible desde el panel web).
2. **Transcripción textual** (generada con `whisper.cpp` bajo demanda o con `--auto-transcribe`, con filtro de silencios en memoria que preserva los timestamps originales).
3. **Nota estructurada en Obsidian** (generada por `vox-service` con `vox-rag`, chunking Map-Reduce para clases largas y cadena configurable Gemini / OpenRouter).

## Índice de guías

1. **[Guía de Uso (`GUIA_DE_USO.md`)](./GUIA_DE_USO.md)** — Compilación (CPU, CUDA y Vulkan), modelos cuantizados de Whisper, grabación de audio HQ, solicitud de transcripciones/notas, timestamps clicables y perfiles `.toml`.
2. **[Arquitectura y Base de Datos (`ARQUITECTURA.md`)](./ARQUITECTURA.md)** — Workspace de 6 crates (`vox-core`, `vox-rag`, `vox-service`, `vox-ingestor`, `vox-worker`, `vox-ui`), lógica de negocio desacoplada, Map-Reduce y esquema SQLite WAL.
3. **[Desarrollo y Tests (`DESARROLLO_Y_TESTS.md`)](./DESARROLLO_Y_TESTS.md)** — Entorno Docker, suite de 91 pruebas y convenciones de commits.

---

## Estado actual del proyecto

| Componente | Estado | Detalle |
|---|---|---|
| `vox-core` (Dominio, DB SQLite WAL, DSP, perfiles) | Listo | Tablas `recordings`, `transcripts`, `notes`, `jobs` (`TRANSCRIBE`, `TRANSLATE`, `SYNTHESIZE_MD`) y `metrics`, con migración automática desde esquemas previos. |
| `vox-rag` (Servicio RAG BM25 ligero) | Listo | Carpetas del Vault, catálogo de títulos y extractos BM25 sin frontmatter. |
| `vox-service` (Lógica de negocio desacoplada) | Listo | `NoteSynthesisService` con chunking Map-Reduce, `TranscriptionService`, `LazyWhisperService` (features `whisper`, `cuda`, `vulkan` con auto-detección y fallback CPU), filtro de silencios en memoria con remapeo exacto de timestamps, `LlmChain` con `LLM_PROVIDER_ORDER`, parser multi-nota, `ObsidianNoteWriter` y lectura segura de notas. Cero dependencia de SQLite o colas. |
| `vox-ingestor` (Captura HQ + `--live`) | Listo | Guarda WAV nativo 48 kHz estéreo 16-bit en `AUDIO_ARCHIVE_DIR` sin cargar Whisper al grabar; `--auto-transcribe`, `--auto-note`, `--with-mic`, `--live` e `--input-wav`. |
| `vox-worker` (Consumidor ligero de cola) | Listo | Solo coordina polling SQLite, recuperación, reintentos y métricas delegando todo el trabajo real a `vox-service`. |
| `vox-ui` (Panel Studio oscuro + 3 artefactos) | Listo | Sidebar con 6 vistas, biblioteca de grabaciones, reproductor `<audio>` persistente con HTTP Range (`206`), timestamps `[HH:MM:SS]` clicables en transcripciones y notas, solicitud de transcripción/nota bajo demanda y consolas en vivo. |
| `vox-ingestor` — Captura Windows (WASAPI) | Pendiente | Stub en `crates/vox-ingestor/src/windows_wasapi.rs`. |
| `vox-service` — Traductor local real (NLLB/ONNX) | Pendiente | Adaptador desacoplado en `crates/vox-service/src/translator.rs` (actualmente simulado). |
