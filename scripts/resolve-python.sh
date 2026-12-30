#!/usr/bin/env bash
# Resuelve el intérprete de Python del entorno administrado o de desarrollo.
#
# Orden de resolución (compatible con versiones anteriores):
#   1. MAGENTA_PYTHON (override explícito; p. ej. pruebas o copias limpias).
#   2. Entorno administrado por el instalador (.magenta/magenta-linux/current/.venv).
#   3. Entorno de desarrollo (.venv del repositorio).
#
# Uso:
#   scripts/resolve-python.sh            imprime la ruta del intérprete
#   scripts/resolve-python.sh server     exige un perfil con servidor (SERVER/FULL)
#   scripts/resolve-python.sh client     exige un perfil con cliente (CLIENT/FULL)
#
# Si el entorno administrado no satisface el perfil requerido, termina con un
# mensaje claro y código de salida 1. No modifica nada.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# La instalación administrada vive en XDG (independiente del directorio del
# código). `MAGENTA_INSTALL_ROOT` es una RAÍZ CONTENEDORA; lo administrado se
# anida en `magenta-linux/`.
XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
INSTALL_ROOT="${MAGENTA_INSTALL_ROOT:-$XDG_DATA_HOME/magenta-linux/install}/magenta-linux"
REQUIRED="${1:-}"

managed_profile() {
  "${PYTHON:-python3}" - "$INSTALL_ROOT/current/install.json" 2>/dev/null <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get('profile', ''))
except Exception:
    pass
PY
}

# 1. Override explícito.
if [ -n "${MAGENTA_PYTHON:-}" ]; then
  printf '%s\n' "$MAGENTA_PYTHON"
  exit 0
fi

# 2. Entorno administrado.
if [ -x "$INSTALL_ROOT/current/.venv/bin/python" ]; then
  local_prof="$(managed_profile)"
  case "$REQUIRED" in
    server)
      if [ "$local_prof" = "client" ]; then
        echo "ERROR: la instalación administrada es de perfil CLIENT (no incluye el servidor)." >&2
        echo "       Instalá SERVER o FULL con ./install.sh --server o ./install.sh --full." >&2
        exit 1
      fi
      ;;
    client)
      if [ "$local_prof" = "server" ]; then
        echo "ERROR: la instalación administrada es de perfil SERVER (no incluye captura de audio local)." >&2
        echo "       Instalá CLIENT o FULL con ./install.sh --client o ./install.sh --full." >&2
        exit 1
      fi
      ;;
  esac
  printf '%s\n' "$INSTALL_ROOT/current/.venv/bin/python"
  exit 0
fi

# 3. Entorno de desarrollo.
if [ -x "$ROOT/.venv/bin/python" ]; then
  printf '%s\n' "$ROOT/.venv/bin/python"
  exit 0
fi

echo "ERROR: no se encontró un intérprete de Python (ni entorno administrado ni .venv)." >&2
echo "       Ejecutá ./install.sh --server/--client/--full primero." >&2
exit 1
