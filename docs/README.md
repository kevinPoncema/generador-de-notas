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
| `vox-core` (DB SQLite WAL, DSP 16 kHz, perfiles TOML) | Listo | Crea tablas y migra columnas (`title`, `context`) automáticamente; cola atómica con `UPDATE ... RETURNING`, recuperación de jobs y reintentos. |
| `vox-rag` (Servicio RAG independiente y ligero) | Listo | Crate desacoplado (`LocalVaultRag` / trait `RagService`) sin dependencias pesadas: carpetas existentes, catálogo de títulos y BM25 en memoria. |
| `vox-ingestor` — Flujo B (Diferido) + Orquestador | Listo | Graba solo al terminar por orden del usuario (`q`/`Ctrl+C`), pausa manual (`p`), `--context`, `--trim-silence`, `--keep-audio`, barra de progreso y consulta por consola. |
| `vox-ingestor` — Captura Linux (PipeWire / PulseAudio) | Listo | Soporta `--source system` (todo el sistema) y `--source app:<nombre>` (aislamiento con `null-sink` + restauración automática). |
| `vox-ingestor` — Motor `whisper.cpp` + lector `.wav` | Listo | Transcripción local en CPU con autodetección de idioma y timestamps `[HH:MM:SS]`. |
| `vox-worker` — Orquestador + Gemini/OpenRouter + Obsidian | Listo | Mismo prompt para Gemini (degradación progresiva) y OpenRouter (fallback), salida multi-nota con delimitadores `<<<VOX_NOTE_START>>>`, enlaces entre notas, append seguro si la nota existe y reintentos automáticos. |
| `vox-ui` — Mini Web UI local unificada + Estadísticas | Listo | Servidor web ligero embebido (`http://127.0.0.1:7878`) que controla `vox-ingestor` y `vox-worker`, muestra consolas en vivo, cola de jobs, visor de transcripciones y KPIs/gráficos por proveedor y perfil. |
| `vox-ingestor` — Captura Windows (WASAPI) | Pendiente | Stub preparado en `crates/vox-ingestor/src/windows_wasapi.rs`. |
| `vox-worker` — Traductor local real (NLLB/ONNX) | Pendiente | Adaptador desacoplado en `crates/vox-worker/src/translator.rs` (actualmente simulado). |
| `vox-ingestor` — Modo `--live` (tiempo real + `--save-note`) | Listo | Transcribe por frases en consola sin tocar SQLite por defecto; con `--save-note` une todos los trozos y timestamps sin reprocesar audio. |
