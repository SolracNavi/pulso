#!/usr/bin/env bash
# Arranca el cliente de audio en vivo.
#
# Resuelve el intérprete con scripts/resolve-python.sh (MAGENTA_PYTHON ->
# entorno administrado -> .venv). Si la instalación administrada es SERVER, se
# informa que corresponde instalar CLIENT o FULL.
#
# El destino del servidor (--server) se puede omitir si existe una configuración
# inicial del cliente en $XDG_CONFIG_HOME/magenta-linux/client.toml (escrita por
# el instalador); en ese caso se usan sus valores por defecto.
#
# Uso: ./scripts/start-client.sh [--server HOST] [--port UDP] [--http-port P]
#                                [--prompt bass] [--role bass] ...
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# MODO USUARIO vs MODO DESARROLLO: delega en `magenta-client` si hay
# instalación administrada. MAGENTA_DEV=1 fuerza el modo desarrollo.
. "$(dirname "${BASH_SOURCE[0]}")/lib-mode.sh"
maybe_delegate magenta-client "$@"
cd "$ROOT"

PY="$(./scripts/resolve-python.sh client)"

# Lee los valores por defecto de la configuración inicial del cliente (opcional).
# Se usa la biblioteca estándar (tomllib) para no añadir dependencias.
read_client_defaults() {
  local cfg="${XDG_CONFIG_HOME:-$HOME/.config}/magenta-linux/client.toml"
  [ -r "$cfg" ] || return 0
  "$PY" - "$cfg" <<'PY'
import sys, tomllib
try:
    with open(sys.argv[1], 'rb') as f:
        d = tomllib.load(f)
except Exception:
    sys.exit(0)
for k in ('server', 'port', 'http_port'):
    v = d.get(k)
    if isinstance(v, str) and v:
        print(f'{k}={v}')
    elif isinstance(v, int):
        print(f'{k}={v}')
PY
}

CFG_VALS="$(read_client_defaults || true)"
DEFAULT_SERVER="$(printf '%s\n' "$CFG_VALS" | sed -n 's/^server=//p' | head -1)"
DEFAULT_PORT="$(printf '%s\n' "$CFG_VALS" | sed -n 's/^port=//p' | head -1)"
DEFAULT_HTTP_PORT="$(printf '%s\n' "$CFG_VALS" | sed -n 's/^http_port=//p' | head -1)"

# Reconstruir argumentos, rellenando --server/--port/--http-port solo si faltan.
ARGS=()
HAS_SERVER=0 HAS_PORT=0 HAS_HTTP_PORT=0
while [ $# -gt 0 ]; do
  case "$1" in
    --server)
      [ $# -ge 2 ] || { echo "error: --server requiere un valor (p. ej. --server 127.0.0.1)" >&2; exit 2; }
      HAS_SERVER=1; ARGS+=("$1" "$2"); shift 2 ;;
    --port)
      [ $# -ge 2 ] || { echo "error: --port requiere un valor (p. ej. --port 7861)" >&2; exit 2; }
      HAS_PORT=1; ARGS+=("$1" "$2"); shift 2 ;;
    --http-port)
      [ $# -ge 2 ] || { echo "error: --http-port requiere un valor (p. ej. --http-port 7860)" >&2; exit 2; }
      HAS_HTTP_PORT=1; ARGS+=("$1" "$2"); shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
[ "$HAS_SERVER" = "1" ] || { [ -n "$DEFAULT_SERVER" ] && ARGS+=(--server "$DEFAULT_SERVER"); }
[ "$HAS_PORT" = "1" ] || { [ -n "$DEFAULT_PORT" ] && ARGS+=(--port "$DEFAULT_PORT"); }
[ "$HAS_HTTP_PORT" = "1" ] || { [ -n "$DEFAULT_HTTP_PORT" ] && ARGS+=(--http-port "$DEFAULT_HTTP_PORT"); }

exec "$PY" -m client.audio_client "${ARGS[@]}"
