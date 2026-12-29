#!/usr/bin/env bash
set -euo pipefail

# Descarga un modelo GGML oficial de whisper.cpp desde Hugging Face.
# Uso: ./scripts/download-whisper-model.sh [modelo]
#
# Modelos estándar:
#   tiny | base | small | medium | large-v3-turbo
#
# Modelos cuantizados recomendados (bajo consumo):
#   base-q5_1            (~60 MB)  - pruebas ultrarrápidas en CPU
#   small-q5_1           (~190 MB) - recomendado para CPU en español/inglés
#   large-v3-turbo-q5_0  (~574 MB) - recomendado para GPU (CUDA / Vulkan)

MODEL="${1:-small-q5_1}"

if [[ "${MODEL}" == "-h" || "${MODEL}" == "--help" ]]; then
    sed -n '4,14p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
fi

case "${MODEL}" in
    tiny|base|small|medium|large-v3-turbo|base-q5_1|small-q5_1|large-v3-turbo-q5_0)
        ;;
    *)
        echo "Modelo no reconocido: '${MODEL}'" >&2
        echo "Opciones soportadas: tiny, base, small, medium, large-v3-turbo, base-q5_1, small-q5_1, large-v3-turbo-q5_0" >&2
        exit 1
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${SCRIPT_DIR}/../models"
OUT_FILE="${MODELS_DIR}/ggml-${MODEL}.bin"
URL="https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-${MODEL}.bin"

mkdir -p "${MODELS_DIR}"

if [ -f "${OUT_FILE}" ]; then
    echo "El modelo ya existe en: ${OUT_FILE}"
    exit 0
fi

echo "Descargando ggml-${MODEL}.bin desde Hugging Face..."
curl -L --fail --progress-bar -o "${OUT_FILE}" "${URL}"
echo "Modelo guardado en: ${OUT_FILE}"
