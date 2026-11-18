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

## 2. Cobertura actual de tests (33 tests)

Gracias a la inyección de dependencias por *traits* (`AudioCapturer`, `Transcriber`, `SessionControl`, `ProgressReporter`, `TranscriptRepository`), el flujo completo se prueba sin depender de micrófonos, PulseAudio real ni archivos de modelos pesados:

- **`vox-core` (4 tests)**:
  - Esquema SQLite WAL, inserción de transcripciones, reclamación atómica con `UPDATE ... RETURNING`, cierre de jobs y métricas.
  - Mezcla estéreo→mono, detección de silencio RMS y resampling 48 kHz → 16 kHz.
  - Carga y validación de `profiles/clase.toml`, `reunion.toml` y `charla.toml`.
- **`vox-ingestor` (28 tests)**:
  - **Happy paths**: captura → WAV → barra de progreso → transcripción → persistencia (`SYNTHESIZE_MD` y `TRANSLATE`), conservación con `--keep-audio` y transcripción desde archivo `.wav`.
  - **Casos borde**:
    - Descanso largo (120 bloques de silencio consecutivos) sin cortar la sesión, recortando silencios con margen natural cuando `--trim-silence` está activo.
    - Pausa y reanudación manual (`p` / `r`) descartando únicamente el audio en pausa.
    - Chunks vacíos (`None`) intermitentes sin detener la sesión.
    - Audio de puro silencio (retorna `EmptyAudio`, no invoca a Whisper ni inserta en SQLite).
    - Transcripción vacía/en blanco (retorna `NoSpeechDetected` sin encolar job).
  - **Bad paths**:
    - Fallo del capturador a mitad de sesión (aborta limpio y borra archivo temporal).
    - Fallo de `whisper.cpp` (detiene la barra de progreso en error, limpia temporal y no ensucia SQLite).
    - Fallo al persistir en SQLite.
    - Archivo `.wav` inexistente y parseo de `--source` vacío o malformado (`app:`).
  - **Componentes aislados**: parseo de comandos CLI (`control.rs`), curva monotónica y cierre seguro de `SimulatedProgressBar` (`progress.rs`), formato de timestamps `[HH:MM:SS]` (`whisper.rs`) y lectura/resampling de WAV (`audio_file.rs`).
- **`vox-worker` (1 test)**:
  - Ranking BM25 sobre notas Markdown de un Vault temporal.

---

## 3. Convención de commits

El repositorio local en `vox-pipe/` utiliza commits atómicos siguiendo *Conventional Commits*:
- `feat(<crate>): ...` para nueva funcionalidad.
- `fix(<crate>): ...` para correcciones.
- `refactor(<crate>): ...` para mejoras internas sin cambio de comportamiento.
- `docs: ...` para documentación.
- `chore: ...` / `build: ...` para entorno, Docker o dependencias.

Los archivos sensibles o generados (`.env`, `target/`, `models/`, `data/`, `*.db*`) están ignorados en [.gitignore](../.gitignore).
