#!/usr/bin/env bash
# Ejecuta las pruebas del proyecto (CPU; no requiere GPU).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export JAX_PLATFORMS=cpu
"$ROOT/.venv/bin/python" -m pytest "$ROOT/tests" -q "$@"
