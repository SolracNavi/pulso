#!/usr/bin/env bash
# Benchmark GPU de MRT3 con ganchos opcionales de gestión de VRAM.
#
# No depende de herramientas privadas. Para liberar/restaurar una GPU
# compartida, define los ganchos opcionales:
#   MAGENTA_PRE_START_CMD   antes del benchmark (p. ej. liberar VRAM).
#   MAGENTA_POST_STOP_CMD   siempre al terminar (p. ej. restaurar la GPU).
# Uso: ./scripts/benchmark.sh [--duration SEGUNDOS]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PRE_CMD="${MAGENTA_PRE_START_CMD:-}"
POST_CMD="${MAGENTA_POST_STOP_CMD:-}"

if [ -n "$PRE_CMD" ]; then
  echo "==> Ejecutando gancho previo (MAGENTA_PRE_START_CMD)"
  eval "$PRE_CMD"
fi
if [ -n "$POST_CMD" ]; then
  trap 'echo "==> Ejecutando gancho posterior (MAGENTA_POST_STOP_CMD)"; eval "$POST_CMD"' EXIT
fi

echo "==> Ejecutando benchmark"
"$ROOT/.venv/bin/python" "$ROOT/scripts/benchmark.py" "$@"
