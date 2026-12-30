#!/usr/bin/env bash
# Gestor de modelos de Pulso.
#
# Punto de entrada público. Delega en `model_management.cli` (biblioteca estándar
# de Python ≥ 3.11), de modo que funciona antes o después de instalar cualquier
# perfil y sin depender del entorno virtual.
#
# Uso:
#   ./scripts/models.sh list
#   ./scripts/models.sh status
#   ./scripts/models.sh info mrt3_base
#   ./scripts/models.sh plan mrt3_base
#   ./scripts/models.sh download mrt3_base
#   ./scripts/models.sh verify mrt3_base
#   ./scripts/models.sh repair mrt3_base
#   ./scripts/models.sh import mrt3_base /ruta/a/los/pesos
#
# Banderas: --dry-run --yes --offline --json --models-dir DIR
#           --connections N --timeout SEC --retries N
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# MODO USUARIO vs MODO DESARROLLO: delega en `magenta-models` si hay
# instalación administrada. MAGENTA_DEV=1 fuerza el modo desarrollo (código del
# checkout).
. "$(dirname "${BASH_SOURCE[0]}")/lib-mode.sh"
maybe_delegate magenta-models "$@"

# Resuelve un intérprete Python con `tomllib` (≥ 3.11; el proyecto usa 3.12) para
# la CLI de modelos. Precedencia consistente:
#   1. Intérprete explícitamente configurado (MAGENTA_PYTHON).
#   2. Python resuelto por el instalador (exportado como $PYTHON).
#   3. Python de la ranura administrada (`<ranura>/.venv/bin/python`): es el
#      intérprete 3.12 creado por uv, imprescindible en Ubuntu 22.04, cuyo
#      Python del sistema (3.10) carece de `tomllib`.
#   4. Python del sistema si ya es compatible (`tomllib`).
#   5. Python administrado por uv (buscado/instalado con uv), sin depender de un
#      uv global ni del PATH personal del propietario.
# El modo desarrollo (MAGENTA_DEV=1) se preserva: usa el `.venv` del checkout.
resolve_model_python() {
  local cand p uvbin uvp
  # 1. Override explícito.
  if [ -n "${MAGENTA_PYTHON:-}" ] && [ -x "${MAGENTA_PYTHON:-}" ]; then
    printf '%s\n' "$MAGENTA_PYTHON"; return 0
  fi
  # 2. Python resuelto por el instalador.
  if [ -n "${PYTHON:-}" ] && [ -x "${PYTHON:-}" ] && "$PYTHON" -c 'import tomllib' >/dev/null 2>&1; then
    printf '%s\n' "$PYTHON"; return 0
  fi
  # 3. Python de la ranura administrada (o del .venv del checkout en modo
  #    desarrollo). `$ROOT` es `<ranura>/app` cuando se ejecuta desde un lanzador.
  for cand in \
      "$ROOT/../.venv/bin/python" \
      "$ROOT/.venv/bin/python" \
      "$ROOT/.magenta/magenta-linux/current/.venv/bin/python" \
      "$ROOT/.magenta/current/.venv/bin/python"; do
    if [ -x "$cand" ] && "$cand" -c 'import tomllib' >/dev/null 2>&1; then
      printf '%s\n' "$cand"; return 0
    fi
  done
  # 4. Python del sistema compatible (sin exigir actualizarlo).
  for cand in python3 python; do
    if command -v "$cand" >/dev/null 2>&1; then
      p="$(command -v "$cand")"
      if "$p" -c 'import tomllib' >/dev/null 2>&1; then
        printf '%s\n' "$p"; return 0
      fi
    fi
  done
  # 5. Python administrado por uv. Se busca uv en la instalación administrada
  #    (fuera del PATH) antes que en el PATH del propietario.
  uvbin=""
  if [ -n "${UV_BIN:-}" ] && [ -x "${UV_BIN:-}" ]; then
    uvbin="$UV_BIN"
  elif [ -x "$ROOT/../../../tools/uv" ]; then
    uvbin="$ROOT/../../../tools/uv"
  elif [ -x "$ROOT/.magenta/magenta-linux/tools/uv" ]; then
    uvbin="$ROOT/.magenta/magenta-linux/tools/uv"
  elif command -v uv >/dev/null 2>&1; then
    uvbin="$(command -v uv)"
  fi
  if [ -n "$uvbin" ]; then
    uvp="$("$uvbin" python find 3.12 2>/dev/null || true)"
    if [ -z "$uvp" ] || [ ! -x "$uvp" ] || ! "$uvp" -c 'import tomllib' >/dev/null 2>&1; then
      # Instalar el intérprete administrado por uv si falta (no toca el
      # Python global del usuario).
      if "$uvbin" python install 3.12 >/dev/null 2>&1; then
        uvp="$("$uvbin" python find 3.12 2>/dev/null || true)"
      fi
    fi
    if [ -n "$uvp" ] && [ -x "$uvp" ] && "$uvp" -c 'import tomllib' >/dev/null 2>&1; then
      printf '%s\n' "$uvp"; return 0
    fi
  fi
  return 1
}

python_bin="$(resolve_model_python)" || {
  echo "error: no se encontró un intérprete Python ≥ 3.12 (con tomllib)." >&2
  echo "  Si ya instalaste un perfil, usá su intérprete; si no, instalá Python 3.12" >&2
  echo "  (p. ej. apt install python3.12), o asegurá conectividad para que uv" >&2
  echo "  obtenga Python 3.12 (uv python install 3.12)." >&2
  exit 1
}

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -m model_management.cli "$@"
