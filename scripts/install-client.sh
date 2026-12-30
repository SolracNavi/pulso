#!/usr/bin/env bash
# Instala el perfil CLIENT de forma reproducible (ligero, sin motor de inferencia).
#
# NOTA DE CORRECCIÓN: este es un equivalente de BAJO NIVEL para
# DESARROLLO (crea el `.venv` del checkout con `uv`). La vía pública para instalar
# es `./install.sh --client` (instala por ranuras en XDG y obtiene uv/Python
# automáticamente). No lo uses como procedimiento de instalación pública.
#
# Instala SOLO numpy + sounddevice + soundfile desde uv.lock. No requiere JAX,
# CUDA, magenta-rt, fastapi ni hardware de GPU.
#
# Uso: ./scripts/install-client.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

uv sync --locked --extra client --no-dev

echo "==> Perfil CLIENT instalado. Arrancá con ./scripts/start-client.sh --server <HOST>"
