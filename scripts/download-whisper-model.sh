#!/usr/bin/env bash
set -euo pipefail

# Descarga un modelo GGML oficial de whisper.cpp desde Hugging Face.
# Uso: ./scripts/download-whisper-model.sh [tiny|base|small|medium|large-v3-turbo]

MODEL="${1:-base}"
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
