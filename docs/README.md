# Documentación de `vox-pipe`

`vox-pipe` es un pipeline local en Rust de bajo consumo (CPU y RAM) para capturar audio del sistema o de una aplicación específica, transcribirlo localmente con `whisper.cpp` y sintetizar notas estructuradas en Markdown para un Vault de Obsidian.

## Índice de guías

1. **[Guía de Uso (`GUIA_DE_USO.md`)](./GUIA_DE_USO.md)** — Cómo compilar con Docker, descargar modelos de Whisper, grabar audio del sistema o de una app, transcribir `.wav`, usar `vox-worker` y personalizar perfiles `.toml`.
2. **[Arquitectura y Base de Datos (`ARQUITECTURA.md`)](./ARQUITECTURA.md)** — Cómo está dividido el workspace Rust (`vox-core`, `vox-ingestor`, `vox-worker`), patrón Orquestador + SOLID, flujo diferido y esquema SQLite WAL.
3. **[Desarrollo y Tests (`DESARROLLO_Y_TESTS.md`)](./DESARROLLO_Y_TESTS.md)** — Entorno aislado con Docker, ejecución de pruebas (happy path, casos borde y bad paths) y flujo de commits.

---

## Estado actual del proyecto

| Componente | Estado | Detalle |
|---|---|---|
| Entorno Docker (`Dockerfile.builder` + `docker-compose.yml`) | Listo | Ubuntu 24.04 con Rust estable, CMake, Clang, `libpulse-dev` y `libssl-dev`. |
| `vox-core` (DB SQLite WAL, DSP 16 kHz, perfiles TOML) | Listo | Crea tablas automáticamente y gestiona la cola atómica con `UPDATE ... RETURNING`. |
| `vox-ingestor` — Flujo B (Diferido) + Orquestador | Listo | Graba solo al terminar por orden del usuario (`q`/`Ctrl+C`), pausa manual (`p`), `--trim-silence`, `--keep-audio` y barra de progreso simulada. |
| `vox-ingestor` — Captura Linux (PipeWire / PulseAudio) | Listo | Soporta `--source system` (todo el sistema) y `--source app:<nombre>` (aislamiento con `null-sink` + restauración automática). |
| `vox-ingestor` — Motor `whisper.cpp` + lector `.wav` | Listo | Transcripción local en CPU con autodetección de idioma y timestamps `[HH:MM:SS]`. |
| `vox-worker` — Cola SQLite + Gemini/DeepSeek + Obsidian BM25 | Listo | Consume jobs `TRANSLATE` y `SYNTHESIZE_MD`, busca notas relacionadas por BM25 y escribe `.md` con frontmatter YAML. |
| `vox-ingestor` — Captura Windows (WASAPI) | Pendiente | Stub preparado en `crates/vox-ingestor/src/windows_wasapi.rs`. |
| `vox-worker` — Traductor local real (NLLB/ONNX) | Pendiente | Adaptador desacoplado en `crates/vox-worker/src/translator.rs` (actualmente simulado). |
| `vox-ingestor` — Modo `--live` (subtítulos en consola) | Pendiente | Diseñado para integrarse como modo opcional futuro. |
