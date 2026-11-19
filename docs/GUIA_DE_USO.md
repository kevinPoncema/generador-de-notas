# Guía de Uso de `vox-pipe`

Esta guía explica paso a paso cómo compilar y usar todo lo que está implementado hasta ahora, sin necesidad de conocer Rust.

---

## 1. Requisitos previos

- **Docker** y **Docker Compose** (para compilar los binarios sin instalar compiladores en tu PC).
- En Linux, servidor de audio **PipeWire** (con `pipewire-pulse`, activo por defecto en Ubuntu 24.04) o **PulseAudio** para capturar audio en vivo.
- Un modelo de **Whisper** descargado (ver paso 3).
- Una API Key de **Gemini** y/o **OpenRouter** (solo necesaria para `vox-worker`, no para transcribir con `vox-ingestor`).

---

## 2. Configurar variables de entorno (`.env`)

En la carpeta `vox-pipe/` ya existe un archivo `.env` (y su plantilla `.env.example`). Ábrelo y ajusta tus valores:

```env
GEMINI_API_KEY=tu_api_key_de_gemini
GEMINI_MODEL=gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite

OPENROUTER_API_KEY=tu_api_key_de_openrouter
OPENROUTER_MODEL=deepseek/deepseek-v3.2

OBSIDIAN_VAULT_PATH=/ruta/a/tu/VaultDeObsidian
VOX_DB_PATH=./data/vox_pipe.db
VOX_PROFILES_DIR=./profiles
WHISPER_MODEL_PATH=./models/ggml-base.bin

RUST_LOG=info
```

> `GEMINI_MODEL` y `OPENROUTER_MODEL` aceptan **listas separadas por comas**: `vox-worker` intenta cada modelo de Gemini en orden (degradación progresiva) y solo cae a OpenRouter si todos los modelos de Gemini fallan.

> Si el archivo SQLite indicado en `VOX_DB_PATH` no existe, `vox-ingestor` o `vox-worker` lo crean automáticamente junto con sus tablas (`transcripts`, `jobs`, `metrics`).

---

## 3. Compilar los binarios con Docker

Todos los comandos se ejecutan desde `vox-pipe/`.

```bash
# Construir la imagen de compilación (solo la primera vez o si cambias Dockerfile.builder)
docker compose build builder

# Compilar en modo desarrollo (rápido para probar)
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo build --workspace

# Compilar en modo producción/release (MUCHO más rápido al ejecutar whisper.cpp)
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose run --rm builder cargo build --workspace --release
```

Los ejecutables quedarán listos en tu máquina:
- Desarrollo: `./target/debug/vox-ingestor`, `./target/debug/vox-worker` y `./target/debug/vox-ui`
- Release (recomendado para uso real): `./target/release/vox-ingestor`, `./target/release/vox-worker` y `./target/release/vox-ui`

---

## 4. Descargar un modelo local de `whisper.cpp`

Usa el script incluido desde `vox-pipe/`:

```bash
./scripts/download-whisper-model.sh tiny
```

Modelos disponibles que puedes pasar al script:

| Modelo | Peso aprox. | Uso recomendado |
|---|---|---|
| `tiny` | ~75 MB | Pruebas rápidas y equipos con muy poca RAM/CPU. |
| `base` | ~142 MB | Buen equilibrio velocidad/calidad para español e inglés. |
| `small` | ~466 MB | Muy buena precisión en español para clases y reuniones. |
| `medium` | ~1.5 GB | Alta precisión (más lento en CPU). |
| `large-v3-turbo` | ~1.6 GB | Máxima calidad con velocidad optimizada. |

El archivo se guarda en `vox-pipe/models/ggml-<modelo>.bin`.

---

## 5. Usar `vox-ingestor` (Captura y Transcripción)

`vox-ingestor` utiliza el **Flujo B (Diferido)**: durante toda la sesión solo graba el audio con consumo mínimo de CPU y **nunca se detiene por silencios largos** (por ejemplo, un descanso de 20 minutos). La grabación termina **únicamente cuando tú se lo indicas**.

> Para capturar audio real de tu PC Linux, ejecuta el binario directamente en tu host (no dentro del contenedor Docker).

### 5.1. Capturar TODO el audio del sistema (sin excepciones)

```bash
./target/release/vox-ingestor \
  --source system \
  --profile reunion \
  --trim-silence \
  --language es \
  --model-path ./models/ggml-base.bin
```

### 5.2. Capturar únicamente una aplicación específica

La aplicación debe estar reproduciendo audio al momento de iniciar `vox-ingestor` (por ejemplo, una pestaña de Chrome, Zoom, Teams o OBS). Al terminar, `vox-ingestor` devuelve el audio de la app a tu salida normal automáticamente.

```bash
./target/release/vox-ingestor \
  --source app:chrome \
  --profile clase \
  --trim-silence \
  --keep-audio ./grabaciones/clase_hoy.wav \
  --language es \
  --model-path ./models/ggml-base.bin
```

### 5.3. Controles interactivos durante la grabación

Mientras `vox-ingestor` está grabando, puedes controlar la sesión desde la terminal:

| Comando | Acción |
|---|---|
| `p` + Enter | **Pausa** la grabación (descarta audio temporalmente). Volver a escribir `p` + Enter **reanuda**. |
| `r` + Enter | **Reanuda** explícitamente si estaba en pausa. |
| `q` + Enter | **Finaliza** la captura, cierra el audio, muestra la barra de progreso y corre `whisper.cpp`. |
| `Ctrl+C` | Igual que `q`: detiene limpiamente la captura y lanza la transcripción sin perder datos. |

Cuando presionas `q` o `Ctrl+C`:
1. Se cierra el archivo `.wav` (ya normalizado a 16 kHz Mono y con los silencios largos recortados si usaste `--trim-silence`).
2. Aparece una barra de progreso animada en consola mientras `whisper.cpp` procesa el audio.
3. Al completar, guarda la transcripción en SQLite, encola el trabajo en `jobs` y muestra un **resumen con el ID de base de datos, título, perfil, fuente, idioma, duración, silencio recortado, cantidad de palabras y job encolado**.
4. Si no pasaste `--keep-audio`, borra el `.wav` temporal automáticamente.

### 5.4. Transcripción en tiempo real (`--live` y `--save-note`)

Sin afectar el flujo diferido por defecto, puedes activar subtítulos en vivo en consola con `--live`:

- **Solo consola (NO guarda ni genera nota)**:
  ```bash
  ./target/release/vox-ingestor \
    --source system \
    --live \
    --language es \
    --model-path ./models/ggml-base.bin
  ```
- **En vivo + generar nota al terminar (`--save-note` / `--generate-note`)**:
  ```bash
  ./target/release/vox-ingestor \
    --source system \
    --profile clase \
    --context "Filosofia" \
    --live \
    --save-note \
    --language es \
    --model-path ./models/ggml-base.bin
  ```
  Al escribir `q` + Enter (o `Ctrl+C`), une todos los fragmentos y timestamps ya transcritos en una sola transcripción en SQLite y encola el job para `vox-worker` **sin volver a ejecutar Whisper sobre todo el audio**.

### 5.5. Consultar y listar transcripciones guardadas en consola

Para ver el texto completo de cualquier transcripción por su ID de SQLite:

```bash
./target/release/vox-ingestor --show-transcript 1
```

Para listar las transcripciones recientes con su ID, fecha, perfil, fuente, idioma, duración y título:

```bash
./target/release/vox-ingestor --list-transcripts
```

### 5.5. Transcribir un archivo `.wav` que ya tengas grabado

```bash
./target/release/vox-ingestor \
  --source wav \
  --profile charla \
  --title "Charla de arquitectura" \
  --language auto \
  --model-path ./models/ggml-tiny.bin \
  --input-wav ./mi_audio.wav
```

### 5.6. Solicitar traducción antes de generar la nota

Si el audio está en inglés (u otro idioma) y quieres encolar primero un job de traducción:

```bash
./target/release/vox-ingestor \
  --source app:chrome \
  --profile clase \
  --translate-to es \
  --trim-silence \
  --model-path ./models/ggml-base.bin
```

### 5.7. Probar el flujo SQLite sin audio ni Whisper (`--dry-run`)

```bash
./target/debug/vox-ingestor --source system --profile clase --title "Prueba inicial" --dry-run
```

### Referencia completa de flags de `vox-ingestor`

| Flag | Por defecto | Descripción |
|---|---|---|
| `--source <fuente>` (alias `--app`) | `system` | `system` / `all` para todo el sistema, o `app:<nombre>` / `<nombre>` para aislar una app. |
| `--profile <nombre>` | `clase` | Nombre del archivo TOML en `profiles/` (`clase`, `reunion`, `charla`). |
| `--title <texto>` | *(automático)* | Título personalizado para guardar en SQLite; si se omite, se genera automáticamente del inicio del texto. |
| `--context <texto>` | *(inferido por IA)* | Contexto/carpeta opcional (ej. asignatura `"Sistemas Distribuidos"` o `"Cliente Acme"`). Si se omite, `vox-worker` lo infiere usando las carpetas existentes en tu Vault. |
| `--show-transcript <ID>` | *(ninguno)* | Muestra en consola los metadatos y el texto completo de la transcripción con ese ID en SQLite. |
| `--list-transcripts` | `false` | Lista las transcripciones guardadas en SQLite con su ID, fecha, duración y título. |
| `--list-limit <N>` | `20` | Número máximo de filas al usar `--list-transcripts`. |
| `--trim-silence` | `false` | Descarta silencios prolongados del audio final sin detener la grabación (modo diferido). |
| `--live` | `false` | Activa transcripción en tiempo real por frases en consola. Por defecto **no** guarda ni encola nota. |
| `--save-note` (alias `--generate-note`) | `false` | Usado junto a `--live`, une todos los trozos y timestamps ya transcritos en una única transcripción y encola el job al terminar sin reprocesar audio. |
| `--silence-margin-ms <ms>` | `1500` | Milisegundos de silencio natural que se conservan tras cada frase cuando `--trim-silence` está activo. |
| `--keep-audio <ruta.wav>` | *(temporal)* | Conserva el archivo `.wav` grabado (16 kHz Mono) en la ruta indicada. |
| `--input-wav <ruta.wav>` | *(ninguno)* | Omite la captura en vivo y transcribe directamente un archivo `.wav` existente. |
| `--translate-to <idioma>` | *(ninguno)* | Si se indica (ej. `es`), encola un job `TRANSLATE` previo a `SYNTHESIZE_MD`. |
| `--model-path <ruta.bin>` | `$WHISPER_MODEL_PATH` | Ruta al modelo GGML de `whisper.cpp`. |
| `--language <cod>` | `auto` | Código ISO-639-1 (`es`, `en`, etc.) o `auto` para detección automática. |
| `--threads <N>` | *(automático, máx. 8)* | Hilos de CPU asignados a `whisper.cpp`. |
| `--db-path <ruta.db>` | `$VOX_DB_PATH` | Ruta a la base de datos SQLite compartida. |
| `--profiles-dir <dir>` | `$VOX_PROFILES_DIR` | Carpeta donde viven los perfiles `.toml`. |
| `--dry-run` | `false` | Inserta una transcripción ficticia para validar SQLite y `vox-worker`. |

---

## 6. Usar `vox-worker` (Generación asíncrona de notas en Obsidian)

`vox-worker` lee los trabajos pendientes (`PENDING`) de SQLite, consulta el servicio RAG independiente (`vox-rag`) para obtener carpetas existentes, catálogo de notas y extractos BM25, envía **el mismo prompt unificado** a **Gemini** (con fallback automático a **OpenRouter**), parsea las 1..N notas delimitadas y las escribe en Obsidian:
- Si la nota **no existe**, la crea con su frontmatter YAML.
- Si la nota **ya existe**, conserva el contenido anterior, fusiona etiquetas y `transcript_ids`, y **anexa al final** una nueva sección fechada (`## Actualización — YYYY-MM-DD`).

### Ejecutar en segundo plano (polling continuo)

```bash
./target/release/vox-worker
```

Detener con `Ctrl+C`. Al arrancar, `vox-worker` recupera automáticamente cualquier job que hubiera quedado atascado en `PROCESSING`.

### Procesar los trabajos pendientes y salir (`--once`)

```bash
./target/release/vox-worker \
  --db-path ./data/vox_pipe.db \
  --vault-path /ruta/a/tu/VaultDeObsidian \
  --once
```

### Referencia de flags de `vox-worker`

| Flag | Por defecto | Descripción |
|---|---|---|
| `--db-path <ruta.db>` | `$VOX_DB_PATH` | Base de datos SQLite compartida con `vox-ingestor`. |
| `--profiles-dir <dir>` | `$VOX_PROFILES_DIR` | Carpeta con los perfiles TOML. |
| `--vault-path <dir>` | `$OBSIDIAN_VAULT_PATH` | Carpeta raíz de tu Vault de Obsidian. |
| `--poll-interval-ms <ms>` | `1500` | Cada cuántos milisegundos revisa la cola cuando está vacía. |
| `--max-attempts <N>` | `3` | Número máximo de reintentos ante errores temporales (HTTP 429 / 5xx / red). |
| `--rag-top-k <N>` | `3` | Cantidad máxima de extractos BM25 inyectados en el prompt. |
| `--rag-max-catalog <N>` | `50` | Cantidad máxima de títulos del catálogo del Vault enviados al prompt. |
| `--once` | `false` | Procesa la cola actual y termina al vaciarla. |

---

## 7. Usar `vox-ui` (Mini Web UI local unificada + Estadísticas)

`vox-ui` levanta una interfaz web local ultraligera embebida en un solo binario Rust (sin Node.js) que controla por debajo los binarios `vox-ingestor` y `vox-worker` y consulta SQLite en tiempo real.

```bash
# Iniciar la mini UI en http://127.0.0.1:7878
./target/debug/vox-ui

# O iniciarla encendiendo vox-worker automáticamente en segundo plano
./target/debug/vox-ui --auto-start-worker
```

Desde `http://127.0.0.1:7878` puedes:
- Ver **estadísticas**: total de grabaciones, tiempo total grabado, jobs completados/pendientes/fallidos, tokens procesados, costo acumulado USD y desglose visual por proveedor LLM y por perfil.
- Iniciar, pausar y detener grabaciones (`--source system` o `app:<nombre>`, `--trim-silence`, `--live`, `--save-note`, `--context`, `--title`) viendo la consola/subtítulos en vivo.
- Encender/detener `vox-worker`, procesar la cola al instante (`--once`) y **reintentar jobs fallidos** con un clic.
- Explorar el historial de transcripciones y leer el texto completo en un visor con botón de copiar.

---

## 8. Personalizar o crear perfiles (`profiles/*.toml`)

Puedes editar [clase.toml](../profiles/clase.toml), [reunion.toml](../profiles/reunion.toml), [charla.toml](../profiles/charla.toml) o crear uno nuevo (ej. `profiles/entrevista.toml`) sin recompilar el proyecto:

```toml
name = "entrevista"
description = "Notas de entrevistas técnicas"
output_subdir = "Entrevistas"
default_language = "es"
tags = ["entrevista", "reclutamiento"]

[audio]
silence_threshold_rms = 0.01
chunk_duration_secs = 30

[prompt]
system = """
Resume los puntos fuertes, debilidades y respuestas clave del candidato en formato Obsidian.
"""
sections = [
    "Perfil del Candidato",
    "Puntos Fuertes",
    "Áreas de Mejora",
    "Conclusión",
]
```

Luego úsalo directamente con `--profile entrevista`.

---

## 8. Solución de problemas frecuentes

- **"No se encontró ninguna aplicación activa reproduciendo audio que coincida con '...'"**:  
  Con `--source app:<nombre>`, la app debe tener un flujo de audio activo al iniciar la grabación. Reproduce audio en esa app antes de lanzar el comando, o usa `--source system`.
- **"No se encontró el modelo de Whisper"**:  
  Ejecuta `./scripts/download-whisper-model.sh base` o apunta `--model-path` al archivo `.bin` que descargaste.
- **"No hay API keys válidas configuradas" en `vox-worker`**:  
  Verifica que `GEMINI_API_KEY` o `OPENROUTER_API_KEY` en `.env` tengan una clave real (no el texto de ejemplo).
- **Errores de permisos en `target/` tras compilar con Docker**:  
  Pasa siempre `HOST_UID=$(id -u) HOST_GID=$(id -g)` delante de `docker compose run`.
