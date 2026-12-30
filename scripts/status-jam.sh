#!/usr/bin/env bash
# Muestra el estado de la sesión musical (servidor, modelo, audio, GPU).
set -uo pipefail
SERVER_HOST="${SERVER_HOST:-localhost}"
SERVER_IP="$(getent hosts "$SERVER_HOST" 2>/dev/null | awk '{print $1}' | head -1)"
SERVER_IP="${SERVER_IP:-127.0.0.1}"
HTTP_PORT="${HTTP_PORT:-7860}"

echo "==> Estado de la sesión (http://$SERVER_IP:$HTTP_PORT)"
curl -s -m 5 "http://$SERVER_IP:$HTTP_PORT/api/status" 2>/dev/null \
  | python3 -m json.tool 2>/dev/null \
  || echo "  (servidor no responde)"

echo
echo "==> Procesos del cliente local"
pgrep -af "client\.audio_client" 2>/dev/null || echo "  (sin cliente corriendo)"
