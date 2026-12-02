#!/usr/bin/env bash
set -euo pipefail

# Script idempotente para provisionar ambiente Python + Jupyter em VM Ubuntu/Debian.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="${PROJECT_ROOT}/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/4] Verificando Python em ${PROJECT_ROOT}..."
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Erro: ${PYTHON_BIN} não encontrado. Instale Python 3.10+ antes de continuar." >&2
  exit 1
fi

echo "[2/4] Criando/reutilizando virtualenv em ${VENV_DIR}..."
if [ ! -d "${VENV_DIR}" ]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

echo "[3/4] Atualizando pip e instalando cufs-cnn[notebook,kaggle]..."
"${VENV_DIR}/bin/python" -m pip install --upgrade pip
"${VENV_DIR}/bin/python" -m pip install -e "${PROJECT_ROOT}[notebook,kaggle]"

echo "[4/4] Verificando CLI instalada..."
"${VENV_DIR}/bin/cufs-cnn" --version
echo "Setup da VM concluído! Inicie o Jupyter com: ./deploy/vm/start_jupyter_vm.sh"
