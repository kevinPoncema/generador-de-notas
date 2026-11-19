# Desarrollo y Tests

## 1. Entorno aislado con Docker

La compilación ocurre dentro de un contenedor Ubuntu 24.04 definido en [Dockerfile.builder](../Dockerfile.builder) y orquestado por [docker-compose.yml](../docker-compose.yml).

### Qué incluye la imagen `vox-pipe-builder:latest`
- Toolchain estable de Rust (`rustup`, `cargo`, `rustc`).
- Dependencias nativas C/C++ requeridas para compilar `whisper.cpp`, PulseAudio y OpenSSL: `build-essential`, `cmake`, `clang`, `libclang-dev`, `pkg-config`, `libpulse-dev`, `libssl-dev`.
- Volúmenes nombrados (`vox_cargo_registry` y `vox_cargo_git`) para que Cargo no vuelva a descargar las dependencias en cada compilación.
- Mapeo de `HOST_UID` y `HOST_GID` para que los archivos creados en `target/` pertenezcan a tu usuario del host.

### Comandos frecuentes de desarrollo

Desde `vox-pipe/`:

```bash
# Ejecutar toda la suite de tests
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo test --workspace

# Verificar compilación rápida sin generar binarios completos
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo check --workspace

# Compilar binarios debug
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo build --workspace

# Compilar binarios optimizados (release)
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo build --workspace --release
```

---

## 2. Cobertura actual de tests (74 tests)

Gracias a la inyección de dependencias por *traits* (`AudioCapturer`, `Transcriber`, `SessionControl`, `ProgressReporter`, `TranscriptRepository`, `RagService`, `LlmSynthesizer`, `NoteWriter`, `WorkerRepository`), el flujo completo se prueba sin depender de micrófonos, PulseAudio real, modelos pesados ni llamadas HTTP reales:

- **`vox-core` (7 tests)**:
  - Esquema SQLite WAL, inserción de transcripciones con `title` y `context`, reclamación atómica con `UPDATE ... RETURNING`, recuperación de jobs atascados, re-encolado, reintento de fallidos, estadísticas agregadas (`DashboardStats`), migración legacy y métricas.
  - Mezcla estéreo→mono, detección de silencio RMS y resampling 48 kHz → 16 kHz.
  - Carga y validación de `profiles/clase.toml`, `reunion.toml` y `charla.toml`.
- **`vox-rag` (3 tests)**:
  - Descubrimiento de carpetas existentes, catálogo de títulos, ranking BM25 sin frontmatter, límites (`top_k`, `max_catalog_titles`, `max_snippet_chars`) y vaults vacíos/inexistentes.
- **`vox-ingestor` (39 tests)**:
  - Modo diferido: happy paths, casos borde (descansos largos sin cortar sesión, pausa/reanudación, silencio puro, transcripción vacía), bad paths, resumen final y consulta `--show-transcript` / `--list-transcripts`.
  - Modo `--live`: desplazamiento de timestamps reales, `--live` sin `--save-note` (no toca SQLite), `--live --save-note` uniendo trozos tras pausa larga sin volver a invocar Whisper, pausa/reanudación, silencio puro y bad paths de capturador/transcriber.
- **`vox-worker` (19 tests)**:
  - **Parser**: múltiples notas delimitadas, enlaces cruzados, limpieza de bloques ` ```markdown `, fallback sin delimitadores y rechazo de respuestas vacías.
  - **Prompt**: prompt único con contexto explícito del usuario vs inferencia por carpetas del Vault y catálogo RAG.
  - **LLM Chain**: degradación progresiva entre modelos Gemini antes de OpenRouter verificando exactamente el mismo prompt, clasificación de errores reintentables vs fatales y ausencia de API keys.
  - **Obsidian**: creación de notas nuevas, **append seguro con merge de frontmatter** cuando la nota ya existe, prioridad de carpeta y protección contra *path traversal*.
  - **Orquestador**: flujo completo multi-nota + append usando `vox-rag`, encadenamiento `TRANSLATE → SYNTHESIZE_MD`, degradación elegante si falla el RAG, reintentos automáticos hasta `max_attempts` y bad paths fatales (perfil inexistente, error de escritura, error 401).
- **`vox-ui` (6 tests)**:
  - Construcción y validación de argumentos CLI de `vox-ingestor`, buffer circular de logs, descubrimiento de perfiles/modelos y endpoints HTTP (`/` HTML, `/api/overview` con estadísticas reales, `/api/transcripts/:id` existente/404 y `/api/jobs/:id/retry`).

---

## 3. Convención de commits

El repositorio local en `vox-pipe/` utiliza commits atómicos siguiendo *Conventional Commits*:
- `feat(<crate>): ...` para nueva funcionalidad.
- `fix(<crate>): ...` para correcciones.
- `refactor(<crate>): ...` para mejoras internas sin cambio de comportamiento.
- `docs: ...` para documentación.
- `chore: ...` / `build: ...` para entorno, Docker o dependencias.

Los archivos sensibles o generados (`.env`, `target/`, `models/`, `data/`, `*.db*`) están ignorados en [.gitignore](../.gitignore).
