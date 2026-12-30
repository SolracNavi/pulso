#!/usr/bin/env bash
# Arranca el servidor de Magenta RealTime 3 (FastAPI en :7860).
#
# No depende de herramientas privadas ni de alias del shell. Para gestionar una
# GPU compartida, define ganchos opcionales (comandos completos del usuario):
#   MAGENTA_PRE_START_CMD   se ejecuta justo antes de arrancar (p. ej. liberar VRAM).
#   MAGENTA_POST_STOP_CMD   se ejecuta siempre al terminar, incluso si el servidor
#                           falla (p. ej. restaurar la GPU compartida).
# Si no se definen, no se realiza ninguna gestión de GPU y el servidor arranca
# directamente. Ver docs/installation.md.
#
# Uso: ./scripts/start-server.sh [--host HOST] [--port PUERTO] [--no-gpu] ...
# El intérprete se resuelve con scripts/resolve-python.sh (MAGENTA_PYTHON ->
# entorno administrado -> .venv). Si la instalación administrada es CLIENT, se
# informa que corresponde instalar SERVER o FULL.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# MODO USUARIO vs MODO DESARROLLO: si hay instalación administrada, se
# delega en `magenta-server` (código de la ranura + su entorno). MAGENTA_DEV=1
# fuerza el modo desarrollo (código del checkout).
. "$(dirname "${BASH_SOURCE[0]}")/lib-mode.sh"
maybe_delegate magenta-server "$@"
cd "$ROOT"

# Registro/parada local confinada de procesos: el servidor queda
# registrado con identidad de instalación para que stop.sh lo detenga sin usar
# patrones globales.
. "$(dirname "${BASH_SOURCE[0]}")/lib-process.sh"

PY="$(./scripts/resolve-python.sh server)"

PRE_CMD="${MAGENTA_PRE_START_CMD:-}"
POST_CMD="${MAGENTA_POST_STOP_CMD:-}"

if [ -n "$PRE_CMD" ]; then
  echo "==> Ejecutando gancho previo al arranque (MAGENTA_PRE_START_CMD)"
  eval "$PRE_CMD"
fi

echo "==> Arrancando servidor (${*:-puerto 7860})"
if [ -n "$POST_CMD" ]; then
  # Sin `exec`: así el `trap ... EXIT` ejecuta el gancho posterior al parar.
  trap 'echo "==> Ejecutando gancho posterior (MAGENTA_POST_STOP_CMD)"; eval "$POST_CMD"' EXIT
  "$PY" -m server.app "$@" &
  process_register server server.app "$!" || true
  wait "$!"
else
  # Registra el servidor de ESTA instalación (mismo PID tras el `exec`) para que
  # la parada local sea inequívoca. Si no puede registrarse, arranca igual.
  process_register server server.app || true
  exec "$PY" -m server.app "$@"
fi
