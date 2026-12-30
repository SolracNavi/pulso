#!/usr/bin/env bash
# start-jam.sh — inicia una sesión musical completa (servidor + cliente de audio).
#
# Flujo:
#   1. Comprueba la disponibilidad del servidor con un punto de estado público
#      (/api/v1/health) — no con una ruta protegida.
#   2. Distingue "servidor iniciado" de "modelo cargándose/preparado" usando
#      /api/v1/model/status (público).
#   3. Comprueba la credencial de administración y detecta una sesión ocupada.
#   4. Respeta la política de red protegida y el comportamiento 409:
#      no sustituye automáticamente una sesión musical activa.
#   5. Lanza el cliente de audio con la credencial por el **entorno**
#      (MAGENTA_AUTH_TOKEN), nunca como argumento visible de línea de comandos
#      ni impresa en la terminal.
#
# Estados distinguibles: servidor no disponible · servidor iniciado · modelo
# cargándose · modelo preparado · credencial ausente · credencial inválida ·
# conexión remota no autorizada · sesión ocupada · cliente iniciado · error de
# dispositivo · tiempo de espera agotado.
#
# Uso:
#   ./scripts/start-jam.sh [--server HOST] [--prompt P] [--role R]
#                          [--input-device D] [--output-device D] [--start-server]
#                          [--takeover]
#
# Variables de entorno:
#   SERVER_HOST/--server     Host HTTP/UDP del servidor (por defecto localhost).
#   HTTP_PORT/UDP_PORT       Puertos de control y audio.
#   MAGENTA_AUTH_TOKEN       Credencial de administración (se entrega al cliente
#                            por entorno; prioridad sobre el archivo/SSH).
#   MAGENTA_PROTECTED_NETS   Redes CIDR protegidas para control remoto.
#   MAGENTA_AUTH_TOKEN_PATH  Ruta del archivo de token (local o en el servidor).
#   SSH_HOST                 Equipo al que se conecta SSH para arrancar el
#                            servidor o leer la credencial (por defecto SERVER_HOST).
#   MAGENTA_REMOTE_ROOT      Directorio del proyecto en el servidor remoto.
#   MAGENTA_CLIENT_CMD       (Pruebas/adaptadores) ejecutable que sustituye al
#                            cliente de audio; recibe los mismos argumentos.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# MODO USUARIO vs MODO DESARROLLO: delega en `magenta-jam` si hay
# instalación administrada. MAGENTA_DEV=1 fuerza el modo desarrollo.
. "$(dirname "${BASH_SOURCE[0]}")/lib-mode.sh"
maybe_delegate magenta-jam "$@"
cd "$ROOT"

# Registro/parada local confinada de procesos: el cliente que
# arranca este guion queda registrado con identidad de instalación para que
# stop-jam.sh lo detenga sin alcanzar procesos ajenos.
. "$(dirname "${BASH_SOURCE[0]}")/lib-process.sh"

# Intérprete de Python: entorno administrado -> .venv; reemplazable con
# MAGENTA_PYTHON (pruebas/copias limpias). Se exige un perfil con cliente
# (CLIENT/FULL): la captura/reproducción local necesita sounddevice.
PY="$(./scripts/resolve-python.sh client)"

SERVER_HOST="${SERVER_HOST:-localhost}"
HTTP_PORT="${HTTP_PORT:-7860}"
UDP_PORT="${UDP_PORT:-7861}"
PROMPT="bass"
ROLE="bass"
INPUT_DEVICE=""
OUTPUT_DEVICE=""
START_SERVER=0
TAKEOVER=0
MODEL_LOAD_TIMEOUT="${MODEL_LOAD_TIMEOUT:-180}"
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-30}"

usage() {
  sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --server)       SERVER_HOST="$2"; shift 2 ;;
    --http-port)    HTTP_PORT="$2"; shift 2 ;;
    --udp-port)     UDP_PORT="$2"; shift 2 ;;
    --prompt)       PROMPT="$2"; shift 2 ;;
    --role)         ROLE="$2"; shift 2 ;;
    --input-device) INPUT_DEVICE="$2"; shift 2 ;;
    --output-device) OUTPUT_DEVICE="$2"; shift 2 ;;
    --start-server) START_SERVER=1; shift ;;
    --takeover)     TAKEOVER=1; shift ;;
    --help|-h)      usage; exit 0 ;;
    *) echo "opción desconocida: $1" >&2; usage; exit 2 ;;
  esac
done

BASE_URL="http://${SERVER_HOST}:${HTTP_PORT}"
say()  { printf '    %s\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# Comprueba la política de red protegida reutilizando la implementación
# centralizada de `transport/netpolicy.py`, antes de enviar cualquier secreto.
# La mera existencia de MAGENTA_PROTECTED_NETS no autoriza por sí sola: se resuelve
# el nombre y se valida que el destino efectivo pertenezca a las redes declaradas
# o sea un canal protegido admitido (loopback/HTTPS).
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

# Envía una petición autenticada sin exponer el token en la línea de comandos.
# La cabecera Authorization viaja por stdin hacia `curl -H @-`. Devuelve el
# cuerpo seguido de una última línea con el código HTTP (`curl -w`).
authorized_request() {
  local token="$1" url="$2"
  printf 'Authorization: Bearer %s\n' "$token" \
    | curl -sS -m 5 -w '\n%{http_code}' -H @- "$url"
}

# Extrae un campo JSON (booleano o cadena) sin depender de herramientas privadas.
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

resolve_token() {
  # 1. Entorno (preferente; ya es un secreto en memoria del proceso).
  if [ -n "${MAGENTA_AUTH_TOKEN:-}" ]; then
    printf '%s' "$MAGENTA_AUTH_TOKEN"
    return 0
  fi
  # 2. Archivo local (servidor en esta máquina).
  if is_loopback "$SERVER_HOST" && [ -r "$(token_path)" ]; then
    tr -d '\n' < "$(token_path)"
    return 0
  fi
  # 3. Servidor remoto: leer la credencial por SSH (sin imprimirla).
  if ! is_loopback "$SERVER_HOST" && command -v ssh >/dev/null 2>&1; then
    ssh -o BatchMode=yes -o ConnectTimeout=8 "${SSH_HOST:-$SERVER_HOST}" \
      "cat '$(token_path)' 2>/dev/null" 2>/dev/null | tr -d '\n'
    return 0
  fi
  return 1
}

start_remote_server() {
  local remote_root="${MAGENTA_REMOTE_ROOT:-magenta-linux}"
  ssh -o BatchMode=yes -o ConnectTimeout=8 "${SSH_HOST:-$SERVER_HOST}" \
    "cd '$remote_root' && nohup ./scripts/start-server.sh >/tmp/magenta-server.log 2>&1 & echo ok"
}

echo "==> start-jam (servidor http://${SERVER_HOST}:${HTTP_PORT})"

# La política de red protegida se comprueba **antes** de enviar
# cualquier secreto, reutilizando `transport/netpolicy.py` (resolución + validación
# real del destino). Se ejecuta antes de resolver la credencial (archivo/SSH) y
# antes de cualquier petición autenticada.
check_network_policy "$BASE_URL"

echo "==> [1/5] Disponibilidad del servidor"
HEALTH="$(curl -sS -m 5 "$BASE_URL/api/v1/health" 2>/dev/null || true)"
if [ -z "$HEALTH" ]; then
  if [ "$START_SERVER" = "1" ]; then
    say "servidor no disponible; arrancando remotamente por SSH…"
    if ! start_remote_server >/dev/null 2>&1; then
      fail "no se pudo arrancar el servidor remoto; hacelo manualmente en ${SSH_HOST:-$SERVER_HOST}"
    fi
    for _ in $(seq 1 "$SERVER_START_TIMEOUT"); do
      HEALTH="$(curl -sS -m 2 "$BASE_URL/api/v1/health" 2>/dev/null || true)"
      [ -n "$HEALTH" ] && break
      sleep 1
    done
    [ -n "$HEALTH" ] || fail "tiempo de espera agotado: el servidor no respondió tras arrancar"
    say "servidor iniciado"
  else
    fail "servidor no disponible en ${BASE_URL} (usá --start-server para arrancarlo remotamente)"
  fi
else
  say "servidor iniciado"
fi

echo "==> [2/5] Estado del modelo"
MODEL_READY=0
for _ in $(seq 1 $((MODEL_LOAD_TIMEOUT / 3))); do
  MS="$(curl -sS -m 3 "$BASE_URL/api/v1/model/status" 2>/dev/null || true)"
  STATE="$(json_field "$MS" model)"
  case "$STATE" in
    loaded)  MODEL_READY=1; say "modelo preparado"; break ;;
    error)   fail "el modelo no pudo cargarse (estado 'error')" ;;
    loading) say "modelo cargándose…" ;;
    *)       say "modelo no cargado aún (estado '${STATE:-desconocido}'); esperando…" ;;
  esac
  sleep 3
done
[ "$MODEL_READY" = "1" ] || fail "tiempo de espera agotado: el modelo no quedó preparado"

echo "==> [3/5] Credencial y sesión"
TOKEN="$(resolve_token || true)"
if [ -z "$TOKEN" ]; then
  fail "credencial ausente: fijá MAGENTA_AUTH_TOKEN o asegurate de que exista $(token_path)"
fi
# Una sola petición autorizada: cuerpo + código HTTP separados (el token nunca
# aparece en la línea de comandos ni en la salida).
RESP="$(authorized_request "$TOKEN" "$BASE_URL/api/status" || true)"
CODE="$(printf '%s\n' "$RESP" | tail -n1)"
BODY="$(printf '%s\n' "$RESP" | sed '$d')"
case "$CODE" in
  200) ;;
  401) fail "credencial inválida (el servidor la rechazó)" ;;
  403) fail "credencial sin autorización suficiente (403)" ;;
  *)   fail "no se pudo comprobar la credencial (HTTP ${CODE:-sin respuesta})" ;;
esac
if [ "$(json_field "$BODY" transport_active)" = "true" ] && [ "$TAKEOVER" = "0" ]; then
  fail "sesión ocupada: ya hay una sesión musical activa con transporte; usá --takeover para sustituirla deliberadamente"
fi
if [ "$(json_field "$BODY" transport_active)" = "true" ]; then
  say "sesión activa: sustitución autorizada con --takeover"
fi
say "credencial válida"

echo "==> [4/5] Iniciando cliente de audio"
say "prompt=${PROMPT}, rol=${ROLE}"

echo "==> [5/5] LISTO PARA TOCAR (Ctrl-C para detener)"
# Construir argumentos del cliente con comprobaciones explícitas: `--takeover` solo
# se propaga cuando TAKEOVER=1 (evita que `${TAKEOVER:+...}` se expanda con "0").
CLIENT_ARGS=(--server "$SERVER_HOST" --port "$UDP_PORT" --http-port "$HTTP_PORT" \
             --prompt "$PROMPT" --role "$ROLE")
[ "$TAKEOVER" = "1" ] && CLIENT_ARGS+=(--takeover)
[ -n "$INPUT_DEVICE" ] && CLIENT_ARGS+=(--input-device "$INPUT_DEVICE")
[ -n "$OUTPUT_DEVICE" ] && CLIENT_ARGS+=(--output-device "$OUTPUT_DEVICE")
if [ -n "${MAGENTA_CLIENT_CMD:-}" ]; then
  # Adaptador/prueba: reemplaza al cliente real; recibe los mismos argumentos y
  # la credencial por MAGENTA_AUTH_TOKEN (nunca en la línea de comandos).
  exec env MAGENTA_AUTH_TOKEN="$TOKEN" $MAGENTA_CLIENT_CMD "${CLIENT_ARGS[@]}"
fi
# Registra el cliente de ESTA instalación (mismo PID tras el `exec`) para que la
# parada local sea inequívoca. Si no puede registrarse, el cliente arranca igual
# (la parada informará que no hay proceso administrado registrado).
process_register client client.audio_client || true
exec env MAGENTA_AUTH_TOKEN="$TOKEN" "$PY" -m client.audio_client "${CLIENT_ARGS[@]}"
