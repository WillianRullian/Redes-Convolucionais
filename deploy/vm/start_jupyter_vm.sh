#!/usr/bin/env bash
set -euo pipefail

# Inicia o servidor Jupyter Lab/Notebook acessível remotamente em VM Linux.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_JUPYTER="${PROJECT_ROOT}/.venv/bin/jupyter"
JUPYTER_PORT="${JUPYTER_PORT:-8888}"
JUPYTER_HOST="${JUPYTER_HOST:-0.0.0.0}"
JUPYTER_MODE="${JUPYTER_MODE:-lab}"

if [ ! -x "${VENV_JUPYTER}" ]; then
  echo "Erro: Jupyter não encontrado em ${VENV_JUPYTER}. Execute ./deploy/vm/setup_vm.sh primeiro." >&2
  exit 1
fi

if [ -z "${JUPYTER_TOKEN:-}" ]; then
  JUPYTER_TOKEN="$(${PROJECT_ROOT}/.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(24))')"
  echo "JUPYTER_TOKEN não definido; gerado token seguro temporário:"
  echo "  TOKEN=${JUPYTER_TOKEN}"
fi

echo "Iniciando Jupyter (${JUPYTER_MODE}) em ${JUPYTER_HOST}:${JUPYTER_PORT}..."
echo "Dica de acesso seguro via túnel SSH no seu computador local:"
echo "  ssh -N -L ${JUPYTER_PORT}:localhost:${JUPYTER_PORT} <usuario>@<IP_DA_VM>"
echo "Depois abra no navegador: http://localhost:${JUPYTER_PORT}/?token=${JUPYTER_TOKEN}"

exec "${VENV_JUPYTER}" "${JUPYTER_MODE}" \
  --ip="${JUPYTER_HOST}" \
  --port="${JUPYTER_PORT}" \
  --no-browser \
  --ServerApp.root_dir="${PROJECT_ROOT}" \
  --IdentityProvider.token="${JUPYTER_TOKEN}"
