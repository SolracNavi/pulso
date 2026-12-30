#!/usr/bin/env bash
# Instala el perfil SERVER de forma reproducible:
#  1. Prepara el motor externo en la revisión fijada (ver configs/engine-manifest.toml).
#  2. Instala las dependencias bloqueadas con uv.lock (`--extra server`).
#
# NOTA DE CORRECCIÓN: este es un equivalente de BAJO NIVEL para
# DESARROLLO (prepara `vendor/` y crea el `.venv` del checkout). La vía pública
# para instalar es `./install.sh --server` (instala por ranuras en XDG y obtiene
# uv/Python automáticamente). No lo uses como procedimiento de instalación pública.
#
# Requisitos: uv, git (aria2c se necesita en scripts/download-models.sh, no aquí).
# No instala paquetes globalmente ni requiere sudo.
#
# Uso: ./scripts/install-server.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Motor externo: clonar/fijar revisión y aplicar parches (idempotente).
./scripts/prepare-engine.sh

# Dependencias bloqueadas (uv.lock). `--no-dev` excluye pytest/playwright de producción.
uv sync --locked --extra server --no-dev

echo "==> Perfil SERVER instalado. Descargá los pesos con ./scripts/download-models.sh"
echo "    y arrancá con ./scripts/start-server.sh"
