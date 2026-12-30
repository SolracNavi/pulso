#!/usr/bin/env bash
# stop-jam.sh — detiene la sesión musical (cliente local + sesión en el servidor).
#
# Flujo:
#   1. Detiene el cliente de audio local (cierre del propio cliente).
#   2. Aplica la política de red protegida antes de enviar credenciales,
#      reutilizando `transport/netpolicy.py` (mismo criterio que start-jam.sh).
#   3. Consulta el estado de la sesión para distinguir "no había sesión" de
#      "sesión detenida" y detiene la sesión administrativa explícitamente.
#
# Usa el mismo destino predeterminado que start-jam.sh (localhost) y el token por
# entorno o archivo/SSH, nunca como argumento visible ni impreso.
#
# Uso:
#   ./scripts/stop-jam.sh [--server HOST] [--http-port PUERTO]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# MODO USUARIO vs MODO DESARROLLO: delega en `magenta-stop` si hay
# instalación administrada. MAGENTA_DEV=1 fuerza el modo desarrollo.
. "$(dirname "${BASH_SOURCE[0]}")/lib-mode.sh"
maybe_delegate magenta-stop "$@"
cd "$ROOT"

# Registro/parada local confinada de procesos: la detención del
# cliente actúa únicamente sobre el proceso registrado por esta instalación.
. "$(dirname "${BASH_SOURCE[0]}")/lib-process.sh"

# Intérprete: entorno administrado -> .venv (solo se usa para la política de
# red y el parseo JSON; no requiere hardware de audio ni GPU).
PY="$(./scripts/resolve-python.sh)"

SERVER_HOST="${SERVER_HOST:-localhost}"
HTTP_PORT="${HTTP_PORT:-7860}"

say()  { printf '    %s\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --server)    SERVER_HOST="$2"; shift 2 ;;
    --http-port) HTTP_PORT="$2"; shift 2 ;;
    --help|-h)   usage; exit 0 ;;
    *) echo "opción desconocida: $1" >&2; usage; exit 2 ;;
  esac
done

BASE_URL="http://${SERVER_HOST}:${HTTP_PORT}"

# Misma política de red que start-jam.sh, reutilizando netpolicy.
check_network_policy() {
  local url="$1"
  "$PY" - "$url" <<'PYEOF' || exit 1
import sys
from transport.netpolicy import assert_url_protected
try:
    assert_url_protected(sys.argv[1])
except RuntimeError as e:
    print(f"ERROR: {e}", file=sys.stderr)
    sys.exit(1)
PYEOF
}

is_loopback() {
  case "$1" in
    localhost|127.*|::1|\[::1\]) return 0 ;;
    *) return 1 ;;
  esac
}

token_path() {
  printf '%s' "${MAGENTA_AUTH_TOKEN_PATH:-$HOME/.local/state/magenta-linux/credentials/auth_token}"
}

resolve_token() {
  # 1. Entorno (preferente).
  if [ -n "${MAGENTA_AUTH_TOKEN:-}" ]; then
    printf '%s' "$MAGENTA_AUTH_TOKEN"
    return 0
  fi
  # 2. Archivo local (servidor en esta máquina).
  if is_loopback "$SERVER_HOST" && [ -r "$(token_path)" ]; then
    tr -d '\n' < "$(token_path)"
    return 0
  fi
  # 3. Servidor remoto por SSH (sin imprimir el token).
  if ! is_loopback "$SERVER_HOST" && command -v ssh >/dev/null 2>&1; then
    ssh -o BatchMode=yes -o ConnectTimeout=8 "${SSH_HOST:-$SERVER_HOST}" \
      "cat '$(token_path)' 2>/dev/null" 2>/dev/null | tr -d '\n'
    return 0
  fi
  return 1
}

json_field() {
  local json="$1" field="$2"
  printf '%s' "$json" | "$PY" -c '
import json, sys
field = sys.argv[1]
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)
val = data.get(field)
if isinstance(val, bool):
    print("true" if val else "false")
else:
    print("" if val is None else str(val))
' "$field" 2>/dev/null || true
}

# Petición autenticada sin exponer el token en la línea de comandos (cabecera por
# stdin hacia `curl -H @-`). Devuelve cuerpo + última línea con el código HTTP.
# El método es opcional (GET por defecto); la detención usa POST.
authorized_request() {
  local token="$1" url="$2" method="${3:-GET}"
  printf 'Authorization: Bearer %s\n' "$token" \
    | curl -sS -m 10 -w '\n%{http_code}' -H @- -X "$method" "$url"
}

echo "==> Deteniendo cliente local administrado (si está registrado)"
if process_stop_registered client client.audio_client; then
  say "cliente local administrado detenido"
else
  say "no había cliente local administrado (se conserva cualquier proceso ajeno)"
fi

echo "==> Deteniendo sesión en el servidor (${BASE_URL})"

# Validar la política antes de enviar credenciales.
check_network_policy "$BASE_URL"

TOKEN="$(resolve_token || true)"
if [ -z "$TOKEN" ]; then
  fail "credencial ausente: fijá MAGENTA_AUTH_TOKEN o asegurate de que exista $(token_path)"
fi

# Consultar el estado (autorizado) para distinguir "no había sesión" de "sesión
# detenida", y respetar los permisos administrativos (401/403).
RESP="$(authorized_request "$TOKEN" "$BASE_URL/api/status" || true)"
CODE="$(printf '%s\n' "$RESP" | tail -n1)"
BODY="$(printf '%s\n' "$RESP" | sed '$d')"
case "$CODE" in
  200) ;;
  401) fail "credencial inválida (el servidor la rechazó)" ;;
  403) fail "credencial sin autorización suficiente (403)" ;;
  *)   fail "no se pudo consultar el estado de la sesión (HTTP ${CODE:-sin respuesta})" ;;
esac

if [ "$(json_field "$BODY" transport_active)" != "true" ]; then
  say "no había sesión activa en el servidor"
  exit 0
fi

RESP="$(authorized_request "$TOKEN" "$BASE_URL/api/session/stop" POST || true)"
CODE="$(printf '%s\n' "$RESP" | tail -n1)"
case "$CODE" in
  200) say "sesión detenida" ;;
  401) fail "credencial inválida (el servidor la rechazó)" ;;
  403) fail "credencial sin autorización suficiente (403)" ;;
  *)   fail "no se pudo detener la sesión (HTTP ${CODE:-sin respuesta})" ;;
esac

echo "==> Para detener el servidor por completo: ./scripts/stop.sh"
echo "    Si usás un gestor de GPU compartida, restaurá la VRAM al parar el servidor."
