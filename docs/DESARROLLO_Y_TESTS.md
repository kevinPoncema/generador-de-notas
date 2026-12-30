# Desarrollo y Tests

## 1. Entorno aislado con Docker

La compilación en modo CPU ocurre dentro de un contenedor Ubuntu 24.04 definido en [Dockerfile.builder](../Dockerfile.builder) y orquestado por [docker-compose.yml](../docker-compose.yml).

### Qué incluye la imagen `vox-pipe-builder:latest`
- Toolchain estable de Rust (`rustup`, `cargo`, `rustc`).
- Dependencias nativas C/C++ requeridas para compilar `whisper.cpp`, PulseAudio y OpenSSL: `build-essential`, `cmake`, `clang`, `libclang-dev`, `pkg-config`, `libpulse-dev`, `libssl-dev`.
- Volúmenes nombrados (`vox_cargo_registry` y `vox_cargo_git`) para que Cargo no vuelva a descargar las dependencias en cada compilación.
- Mapeo de `HOST_UID` y `HOST_GID` para que los archivos creados en `target/` pertenezcan a tu usuario del host.

### Comandos frecuentes de desarrollo

Desde `vox-pipe/`:

```bash
# Ejecutar toda la suite de tests del workspace
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo test --workspace

# Ejecutar tests de vox-service incluyendo módulo Whisper
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo test -p vox-service --features whisper

# Verificar compilación rápida solo CPU
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo check --workspace

# Compilar binarios debug / release (CPU)
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo build --workspace
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo build --workspace --release

# Compilar con aceleración GPU en host con CUDA Toolkit o Vulkan SDK
cargo build --release -p vox-worker -p vox-ingestor --features cuda
cargo build --release -p vox-worker -p vox-ingestor --features vulkan
```

---

## 2. Cobertura actual de tests (94 tests)

Gracias a la separación en `vox-service` y a la inyección de dependencias por *traits* (`AudioCapturer`, `Transcriber`, `SessionControl`, `ProgressReporter`, `TranscriptRepository`, `RecordingRepository`, `RagService`, `LlmSynthesizer`, `NoteWriter`, `WorkerRepository`, `AudioTranscriptionPipeline`, `NotePipeline`), el flujo completo se prueba sin depender de micrófonos, PulseAudio real, GPU, modelos pesados ni llamadas HTTP reales:

- **`vox-core` (7 tests)**:
  - Ciclo completo de 3 artefactos (`recordings`, `transcripts`, `notes`), cola atómica `TRANSCRIBE`/`TRANSLATE`/`SYNTHESIZE_MD` con `UPDATE ... RETURNING`, recuperación de jobs atascados, re-encolado, reintento de fallidos, estadísticas agregadas (`DashboardStats`), migración segura desde tablas legacy y métricas.
  - Mezcla estéreo→mono, detección de silencio RMS y resampling 48 kHz → 16 kHz.
  - Carga y validación de `profiles/clase.toml`, `reunion.toml` y `charla.toml`.
- **`vox-rag` (3 tests)**:
  - Descubrimiento de carpetas existentes, catálogo de títulos, ranking BM25 sin frontmatter, límites (`top_k`, `max_catalog_titles`, `max_snippet_chars`) y vaults vacíos/inexistentes.
- **`vox-service` (29 tests con `--features whisper`)**:
  - **OpenRouter STT & Silence**: codificación WAV 16 kHz en memoria, parseo `verbose_json` con remapeo exacto de timestamps por bloque, compactación de silencios con mapa de offsets y parseo de `USE_OPENROUTER_STT` (`true`/`false`).
  - **Whisper & GPU**: parseo de `WHISPER_USE_GPU`, resolución de plan de backend (`auto`/`true`/`false` con o sin backend compilado), cálculo de hilos (mitad de núcleos, mín. 2), idioma `"es"` por defecto y formato `[HH:MM:SS]`.
  - **Audio**: lectura y resampling de WAV 48 kHz estéreo → 16 kHz mono.
  - **Chunking & NoteSynthesisService**: preservación de textos cortos en 1 bloque, división por líneas con solapamiento en sesiones largas y flujo completo Map-Reduce acumulando tokens y costos.
  - **Prompt & Parser**: prompt unificado, prompts MAP/REDUCE, delimitadores multi-nota, limpieza de bloques ` ```markdown `, fallback y rechazo de salida vacía.
  - **LLM Chain**: `LLM_PROVIDER_ORDER` (ej. `openrouter,gemini`), degradación progresiva entre modelos Gemini antes de OpenRouter verificando el mismo prompt, errores reintentables vs fatales y ausencia de keys.
  - **Obsidian**: creación de notas nuevas, append seguro con merge de frontmatter, prioridad de carpeta y protección contra *path traversal*.
- **`vox-ingestor` (42 tests)**:
  - Captura cruda HQ (`RawCaptureOrchestrator`): guardado WAV 48 kHz estéreo sin encolar por defecto, `--auto-note`, slugify y formato de tamaños.
  - Modo diferido y modo `--live` (+ `--save-note`), mezcla de micrófono, control de sesión, barra de progreso y consulta `--show-transcript` / `--list-transcripts`.
- **`vox-worker` (6 tests)**:
  - Consumidor delgado de cola: ejecución de `TRANSCRIBE` (con encadenamiento opcional a nota), `TRANSLATE → SYNTHESIZE_MD`, síntesis multi-nota + append con RAG, degradación elegante ante fallo de RAG, reintentos hasta `max_attempts` y fallos fatales inmediatos.
- **`vox-ui` (7 tests)**:
  - Argumentos CLI de `vox-ingestor` (`--audio-dir`, `--auto-transcribe`, `--auto-note`) y `vox-worker` (`--model-path`), buffer circular de logs, catálogo de perfiles/modelos y endpoints HTTP (`/api/overview` con 3 artefactos, `/api/recordings/:id/audio` con HTTP Range `206`, `/api/recordings/:id/transcribe` y `/synthesize` con protección `409 Conflict` contra duplicados, `/api/notes/:id`, `/api/jobs/:id/retry` y `/api/jobs/:id/cancel`).

---

## 3. Convención de commits

El repositorio local en `vox-pipe/` utiliza commits atómicos siguiendo *Conventional Commits*:
- `feat(<crate>): ...` para nueva funcionalidad.
- `fix(<crate>): ...` para correcciones.
- `refactor(<crate>): ...` para mejoras internas sin cambio de comportamiento.
- `docs: ...` para documentación.
- `chore: ...` / `build: ...` para entorno, Docker o dependencias.

Los archivos sensibles o generados (`.env`, `target/`, `models/`, `data/`, `*.db*`) están ignorados en [.gitignore](../.gitignore).
