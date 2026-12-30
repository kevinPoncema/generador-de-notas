# Guía de Uso de `vox-pipe`

`vox-pipe` trabaja con **3 artefactos independientes**:
1. **Audio crudo** (WAV 48 kHz estéreo 16-bit guardado en `AUDIO_ARCHIVE_DIR`, listo para escuchar en cualquier momento).
2. **Transcripción** (generada con `whisper.cpp` bajo demanda desde `vox-ui` o con `--auto-transcribe`).
3. **Nota en Obsidian** (sintetizada por `vox-service` usando `vox-rag`, Map-Reduce para clases largas y Gemini / OpenRouter bajo demanda o con `--auto-note`).

---

## 1. Configurar variables de entorno (`.env`)

Revisa `.env` (basado en [.env.example](../.env.example)):

```env
# Orden de proveedores LLM: "openrouter,gemini" para ir directo a DeepSeek, o "gemini,openrouter"
LLM_PROVIDER_ORDER=gemini,openrouter

GEMINI_API_KEY=tu_api_key_de_gemini
GEMINI_MODEL=gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite

OPENROUTER_API_KEY=tu_api_key_de_openrouter
OPENROUTER_MODEL=deepseek/deepseek-v3.2

# Umbral de palabras para activar Map-Reduce en clases largas (opcional)
# VOX_CHUNK_WORD_THRESHOLD=4500
# VOX_CHUNK_TARGET_WORDS=2800

OBSIDIAN_VAULT_PATH=/ruta/a/tu/VaultDeObsidian
AUDIO_ARCHIVE_DIR=./data/audio
VOX_DB_PATH=./data/vox_pipe.db
VOX_PROFILES_DIR=./profiles

# Transcripción STT: true = OpenRouter dedicado (~$0.04/h), false = Whisper local ($0 CPU/GPU)
USE_OPENROUTER_STT=false
OPENROUTER_STT_MODEL=openai/whisper-large-v3-turbo,deepgram/nova-3

# Whisper local (cuando USE_OPENROUTER_STT=false)
# CPU recomendado: ./models/ggml-small-q5_1.bin (~190 MB)
# GPU recomendado: ./models/ggml-large-v3-turbo-q5_0.bin (~574 MB)
WHISPER_MODEL_PATH=./models/ggml-small-q5_1.bin
WHISPER_USE_GPU=auto
WHISPER_LANGUAGE=es
# WHISPER_THREADS=4
WHISPER_FILTER_SILENCE=true

RUST_LOG=info
```

---

## 2. Descargar un modelo de Whisper

Desde `vox-pipe/`:

```bash
# Recomendado para CPU (bajo consumo, ~190 MB)
./scripts/download-whisper-model.sh small-q5_1

# Recomendado para GPU CUDA / Vulkan (~574 MB)
./scripts/download-whisper-model.sh large-v3-turbo-q5_0

# Otras variantes soportadas: tiny, base, base-q5_1, small, medium, large-v3-turbo
./scripts/download-whisper-model.sh --help
```

---

## 3. Compilar (CPU por defecto, CUDA o Vulkan opcional)

Desde `vox-pipe/`:

```bash
# Solo CPU (con Docker, sin dependencias GPU extra)
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo build --workspace --release

# NVIDIA CUDA (en host con CUDA Toolkit / nvcc instalado)
cargo build --release -p vox-worker -p vox-ingestor --features cuda

# Vulkan — AMD / Intel / NVIDIA (en host con Vulkan SDK + glslc)
cargo build --release -p vox-worker -p vox-ingestor --features vulkan
```

Ejecutables generados en `./target/release/` (o `./target/debug/`):
- `vox-ingestor` — captura de audio crudo HQ (+ modo `--live` opcional).
- `vox-worker` — consumidor ligero de cola que ejecuta `vox-service` (`TRANSCRIBE`, `TRANSLATE`, `SYNTHESIZE_MD`).
- `vox-ui` — panel web Studio en `http://127.0.0.1:7878`.

---

## 4. Flujo recomendado (desde `vox-ui`)

```bash
./target/release/vox-ui --auto-start-worker
```

Abre `http://127.0.0.1:7878`:
1. Ve a **Estudio** y pulsa **Iniciar grabación** (por defecto **solo guarda el audio crudo** en `48 kHz estéreo WAV` sin cargar Whisper en RAM).
2. Al finalizar, entra en **Grabaciones**:
   - **▶ Escuchar** (reproductor persistente con búsqueda HTTP Range y velocidad `1×–2×`) o **↓ WAV**.
   - **Transcribir** (encola `TRANSCRIBE` en `vox-worker` con idioma `es` por defecto y perfil/contexto opcional).
   - **Generar nota** o **Transcribir + Nota** (encola `SYNTHESIZE_MD` en `vox-worker` delegando a `vox-service`).
   - Abre la **Transcripción** o la **Nota Markdown** y haz clic en cualquier timestamp **`▶ 00:24:15`** para saltar directo a ese segundo exacto en el reproductor de audio.
3. Revisa la **Cola de Jobs**, **Estadísticas** o **Consola** desde el menú lateral.

---

## 5. Uso por CLI

### Grabar solo audio crudo HQ (por defecto)
```bash
./target/release/vox-ingestor \
  --source app:chrome \
  --profile clase \
  --title "Álgebra Lineal - Autovalores" \
  --context "Álgebra Lineal" \
  --trim-silence
```

### Grabar y auto-encolar transcripción + nota
```bash
./target/release/vox-ingestor \
  --source system \
  --profile reunion \
  --auto-note \
  --language es
```

### Registrar un `.wav` existente
```bash
./target/release/vox-ingestor \
  --input-wav ./grabacion.wav \
  --profile charla \
  --auto-transcribe
```

### Ejecutar el worker (consume `TRANSCRIBE`, `TRANSLATE`, `SYNTHESIZE_MD`)
```bash
./target/release/vox-worker        # polling continuo
./target/release/vox-worker --once # procesa cola pendiente y sale
```

El modelo de Whisper se carga **de forma perezosa** la primera vez que entra un job `TRANSCRIBE`. Con `WHISPER_USE_GPU=auto` usa GPU si el binario tiene soporte `cuda`/`vulkan` disponible y cae a CPU automáticamente en caso contrario.

### Consultar transcripciones
```bash
./target/release/vox-ingestor --list-transcripts
./target/release/vox-ingestor --show-transcript 1
```
