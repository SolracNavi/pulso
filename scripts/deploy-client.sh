#!/usr/bin/env bash
# Despliega/actualiza el cliente de audio en un equipo remoto por SSH + rsync.
#
# Usa la instalación CLIENT reproducible (`./install.sh --client`):
# no existe un mecanismo de instalación del cliente independiente. El cliente se
# instala sin JAX/CUDA/motor/servidor/vendor/modelos, con la política de red
# compartida y el transporte UDP v3 del repositorio versionado.
#
# Configuración (variables de entorno; sin valores privados codificados):
#   MAGENTA_CLIENT_SSH    Prefijo del comando SSH (opciones; sin host). Ejemplo:
#                           "ssh -p 22 -i ~/.ssh/mi_clave"
#   MAGENTA_CLIENT_HOST   Destino `usuario@host` (obligatorio). Ejemplo:
#                           "usuario@192.0.2.10"
#   MAGENTA_CLIENT_ROOT   Directorio del proyecto en el equipo remoto
#                           (por defecto ~/magenta-linux; `~` se expande en el
#                           remoto, de modo que un HOME remoto distinto funciona).
# Uso: ./scripts/deploy-client.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SSH="${MAGENTA_CLIENT_SSH:-ssh}"
HOST="${MAGENTA_CLIENT_HOST:-}"
REMOTE_ROOT="${MAGENTA_CLIENT_ROOT:-~/magenta-linux}"

if [ -z "$HOST" ]; then
  echo "ERROR: definí MAGENTA_CLIENT_HOST (usuario@host del cliente)." >&2
  echo "  Ejemplo:" >&2
  echo "    MAGENTA_CLIENT_SSH='ssh -p 22 -i ~/.ssh/mi_clave' \\" >&2
  echo "    MAGENTA_CLIENT_HOST='usuario@192.0.2.10' \\" >&2
  echo "    ./scripts/deploy-client.sh" >&2
  exit 1
fi

echo "==> Verificando conectividad con el equipo cliente"
$SSH "$HOST" 'hostname' >/dev/null

# Expandir `~` en el equipo remoto (el HOME remoto puede diferir del local). Una
# ruta absoluta (con o sin espacios) se usa tal cual.
if [[ "$REMOTE_ROOT" == "~/"* ]]; then
  rhome="$($SSH "$HOST" 'printf "%s" "$HOME"')"
  REMOTE_ROOT="${rhome%/}/${REMOTE_ROOT#"~/"}"
fi

echo "==> Empaquetando el código versionado (sin .git/.venv/vendor/modelos)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
tarball="$tmp/magenta-linux-src.tar"
if [ -d "$ROOT/.git" ]; then
  git -C "$ROOT" archive --format=tar HEAD -o "$tarball"
else
  # Copia sin .git (p. ej. ya extraída de un `git archive`): empaquetar el árbol
  # de trabajo excluyendo lo pesado/ajeno.
  tar -cf "$tarball" -C "$ROOT" \
    --exclude='.git' --exclude='.venv' --exclude='vendor' \
    --exclude='models' --exclude='.magenta' --exclude='recordings' \
    --exclude='__pycache__' --exclude='.pytest_cache' --exclude='*.pyc' .
fi

echo "==> Sincronizando código (repositorio completo ligero; sin GPU/CUDA/motor)"
$SSH "$HOST" "mkdir -p \"$REMOTE_ROOT\""
rsync -az -e "$SSH" "$tarball" "$HOST:$REMOTE_ROOT/magenta-linux-src.tar"
$SSH "$HOST" "cd \"$REMOTE_ROOT\" && tar -xf magenta-linux-src.tar && rm -f magenta-linux-src.tar"

echo "==> Instalando el perfil CLIENT (reproducible, sin GPU/CUDA/motor/servidor)"
$SSH "$HOST" "cd \"$REMOTE_ROOT\" && ./install.sh --client --yes"

echo "==> Verificación"
$SSH "$HOST" "cd \"$REMOTE_ROOT\" && \$(./scripts/resolve-python.sh client) -c \"import client.control, transport.channel; print('cliente OK')\""

echo "==> Cliente desplegado en $HOST:$REMOTE_ROOT"
