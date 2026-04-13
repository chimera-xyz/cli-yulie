#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${1:-${REPO_ROOT}/build}"
INSTALL_ROOT="${HOME}/.yulie"
BIN_DIR="${HOME}/.local/bin"

mkdir -p "${BUILD_DIR}"
mkdir -p "${INSTALL_ROOT}/models"
mkdir -p "${BIN_DIR}"

cmake -S "${REPO_ROOT}" \
  -B "${BUILD_DIR}" \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DGGML_METAL=ON

cmake --build "${BUILD_DIR}" --target yulie -j"$(sysctl -n hw.ncpu)"

cp "${BUILD_DIR}/bin/yulie" "${BIN_DIR}/yulie"
chmod +x "${BIN_DIR}/yulie"

cat <<EOF
Install selesai.

Binary : ${BIN_DIR}/yulie
Models : ${INSTALL_ROOT}/models
Config : ${INSTALL_ROOT}/config.json

Kalau ${BIN_DIR} belum ada di PATH shell lu, tambahin ke ~/.zshrc:
export PATH="${BIN_DIR}:\$PATH"

Setelah itu:
1. Taruh file GGUF di ${INSTALL_ROOT}/models
2. buka terminal baru
3. jalankan: yulie

Kalau model ada di path lain, sekali saja jalankan:
yulie -m /path/ke/model.gguf
EOF
