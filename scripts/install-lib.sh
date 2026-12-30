# shellcheck shell=bash
# Librería del instalador público multiperfil de Pulso.
#
# Perfiles: CLIENT (ligero, sin GPU/CUDA/motor), SERVER (inferencia + web) y
# FULL (servidor + cliente en una máquina). Instalación por ranuras aisladas con
# activación atómica (enlace `current`), metadatos persistentes, verificación
# posterior, cambios de perfil no destructivos, rollback y estado de
# almacenamiento. No ejecutar directamente: se usa desde `install.sh`.
#
# El perfil se pasa como parámetro a cada función (no hay un global mutable):
# así se evita duplicar lógica y se conserva un único mecanismo de resolución de
# dependencias (`uv sync --locked --extra <perfil> --no-dev` sobre `uv.lock`).
#
# A partir todo lo administrado vive en un subdirectorio dedicado
# (`$MAGENTA_INSTALL_ROOT/magenta-linux`) protegido por un marcador de propiedad
# versionado; la desinstalación solo elimina lo que puede demostrar como propio.

# --------------------------------------------------------------------------- #
# Constantes y estado
# --------------------------------------------------------------------------- #
xdg_data_home() {
  if [ -n "${XDG_DATA_HOME:-}" ]; then printf '%s' "$XDG_DATA_HOME"; else printf '%s/.local/share' "${HOME:-$ROOT}"; fi
}

# Raíz base donde se anida lo administrado. Por defecto vive en XDG_DATA_HOME
# (independiente del directorio del código), no dentro del repositorio. Con
# `MAGENTA_INSTALL_ROOT` puede apuntarse a otro disco. `MAGENTA_INSTALL_ROOT` es
# una RAÍZ CONTENEDORA; lo administrado se anida en su subdirectorio
# `magenta-linux/` (marcador de propiedad, ).
: "${MAGENTA_INSTALL_ROOT:=$(xdg_data_home)/magenta-linux/install}"
MG_ROOT="$MAGENTA_INSTALL_ROOT/magenta-linux" # subdirectorio dedicado administrado
PRODUCT_NAME="magenta-linux"
OWNER_SCHEMA=1
UV_MIN_VERSION="0.6.6"                         # versión mínima de uv verificada
UV_PINNED_VERSION="0.6.6"                      # versión de uv descargada si falta
INSTALLER_VERSION="4.2.8"                      # versión del instalador (metadata)

# Integridad del tarball de uv (sha256). Valores fijados de antemano desde los
# archivos `.sha256` oficiales publicados por Astral para el release inmutable
# 0.6.6 (https://github.com/astral-sh/uv/releases/download/0.6.6/…). Verificados
# cruzando el hash con el tarball descargado.
# No hay firma GPG/minisign oficial: la integridad descansa en HTTPS + la
# inmutabilidad del release de GitHub (deuda documentada para distribución pública).
UV_X86_64_SHA256="4c3426c4919d9f44633ab9884827fa1ad64ad8d993516d636eb955a3835c4a8c"
UV_AARCH64_SHA256="37a543598cdb7d8fc9b74e6b1fe1fdf8b9a279c6137c7ff8396a88f69ec7a43c"

# Estimaciones de espacio del venv por perfil (sin modelos).
CLIENT_VENV_GIB="0.2"
SERVER_VENV_GIB="6.5"
FULL_VENV_GIB="6.5"

_install_step=0
_install_no_color="${NO_COLOR:-}"
_install_tty=0
[ -t 1 ] && _install_tty=1

# Colores (solo en terminal y sin NO_COLOR).
if [ -z "$_install_no_color" ] && [ "$_install_tty" = "1" ]; then
  _c_ok=$'\033[32m'; _c_warn=$'\033[33m'; _c_err=$'\033[31m'; _c_dim=$'\033[2m'; _c_rst=$'\033[0m'
else
  _c_ok=""; _c_warn=""; _c_err=""; _c_dim=""; _c_rst=""
fi

# --------------------------------------------------------------------------- #
# Salida y progreso
# --------------------------------------------------------------------------- #
say()  { printf '%s\n' "$*"; }
ok()   { printf '%s[OK]%s %s\n' "$_c_ok" "$_c_rst" "$*"; }
warn() { printf '%s[AVISO]%s %s\n' "$_c_warn" "$_c_rst" "$*" >&2; }
err()  { printf '%s[ERROR]%s %s\n' "$_c_err" "$_c_rst" "$*" >&2; exit 1; }
failmsg() { printf '%s[ERROR]%s %s\n' "$_c_err" "$_c_rst" "$*" >&2; }
step() { _install_step=$((_install_step + 1)); printf '[%d] %s\n' "$_install_step" "$*"; }

# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
version_ge() {  # 0 si $1 >= $2
  [ "$(printf '%s\n' "$1" "$2" | sort -V | head -1)" = "$2" ]
}

run_py() {  # ejecuta un fragmento Python con la biblioteca estándar
  "${PYTHON_BIN:-${PYTHON:-python3}}" - "$@" 2>/dev/null
}

run_py_stderr() {  # como run_py, pero conserva stderr (diagnósticos de la migración)
  "${PYTHON_BIN:-${PYTHON:-python3}}" - "$@"
}

# Resuelve un intérprete Python con `tomllib` (≥ 3.12, la versión del proyecto)
# para leer manifiestos TOML.
# Precedencia: MAGENTA_PYTHON → python3 del sistema (si tiene tomllib) → Python
# administrado por uv (3.12, ya instalado) → instalarlo con `uv python install`.
# Evita exigir una actualización global del sistema.
resolve_python() {
  # 1. Override explícito.
  if [ -n "${MAGENTA_PYTHON:-}" ] && [ -x "${MAGENTA_PYTHON:-}" ]; then
    PYTHON_BIN="$MAGENTA_PYTHON"; export PYTHON="$PYTHON_BIN"; return 0
  fi
  # 2. Python del sistema si ya es compatible (tomllib, ≥ 3.11; se usa también en
  #    Ubuntu 22.04 cuando se instala una versión compatible del sistema).
  if command -v python3 >/dev/null 2>&1 && python3 -c 'import tomllib' >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"; export PYTHON="$PYTHON_BIN"; return 0
  fi
  # 3/4. Python administrado por uv: buscar primero, instalar si falta.
  if [ -n "${UV_BIN:-}" ] && [ -x "${UV_BIN:-}" ]; then
    local uvp
    uvp="$("$UV_BIN" python find 3.12 2>/dev/null || true)"
    if [ -z "$uvp" ] || [ ! -x "$uvp" ] || ! "$uvp" -c 'import tomllib' >/dev/null 2>&1; then
      # `uv python install 3.12` descarga el intérprete gestionado por uv si falta
      # (directorio de uv, sin tocar el Python global del usuario). No atribuye la
      # ausencia de la biblioteca del intérprete a un manifiesto TOML corrupto.
      if ! "$UV_BIN" python install 3.12 >/dev/null 2>&1; then
        warn "no se pudo instalar el Python 3.12 administrado por uv (¿sin red o sin espacio?). Se intenta con los intérpretes ya disponibles."
        return 1
      fi
      uvp="$("$UV_BIN" python find 3.12 2>/dev/null || true)"
    fi
    if [ -n "$uvp" ] && [ -x "$uvp" ] && "$uvp" -c 'import tomllib' >/dev/null 2>&1; then
      PYTHON_BIN="$uvp"; export PYTHON="$PYTHON_BIN"; return 0
    fi
    warn "el Python 3.12 administrado por uv no es utilizable (intérprete incompatible o dañado)."
  fi
  return 1
}

sha256_of() { sha256sum "$1" 2>/dev/null | awk '{print $1}'; }

read_toml() {  # lee revision, repository, declared_version del manifiesto del motor
  run_py "$1" <<'PY'
import sys, tomllib
with open(sys.argv[1], 'rb') as f:
    m = tomllib.load(f)
print(m['engine']['revision'])
print(m['engine']['repository'])
print(m['engine']['declared_version'])
PY
}

# Validación TOML del manifiesto del motor para la comprobación previa. Con un
# Python con `tomllib`, un manifiesto inválido se detecta; sin `tomllib`, NO se
# informa "corrupto" (se difiere a la validación con el Python administrado).
validate_engine_manifest() {
  if "${PYTHON_BIN:-${PYTHON:-python3}}" -c 'import tomllib' >/dev/null 2>&1; then
    read_toml "$ROOT/configs/engine-manifest.toml" >/dev/null \
      || err "configs/engine-manifest.toml no es válido."
  else
    warn "no se pudo validar configs/engine-manifest.toml en la comprobación previa (falta Python ≥ 3.11/tomllib); se validará durante la instalación con el Python administrado."
  fi
}

project_revision() {  # revisión del checkout, o "archive" sin .git (git archive)
  if [ -e "$ROOT/.git" ] && git -C "$ROOT" rev-parse HEAD 2>/dev/null; then
    :
  else
    printf 'archive'
  fi
}

project_version() {
  run_py "$ROOT/pyproject.toml" <<'PY'
import sys, tomllib
with open(sys.argv[1], 'rb') as f:
    print(tomllib.load(f)['project']['version'])
PY
}

lockfile_sha() {  # hash del artefacto de resolución usado por el perfil
  if [ "$1" = "client" ]; then
    sha256_of "$ROOT/configs/requirements-client.txt"
  else
    sha256_of "$ROOT/uv.lock"
  fi
}

engine_identity() {  # identidad reproducible del motor preparado (manifiesto completo)
  sha256_of "$ROOT/configs/engine-manifest.toml"
}

# Directorios y archivos distribuibles que componen el **código** de la aplicación
# (se copian a cada ranura para que la instalación sea independiente del checkout).
DIST_CODE_DIRS=(server client transport inference audio model_management frontend)
DIST_CODE_FILES=(
  configs/presets.json
  configs/profiles.json
  configs/simple_controls.json
  configs/models-manifest.toml
)
# Scripts de ejecución que se copian a la ranura (los lanzadores los invocan).
DIST_CODE_SCRIPTS=(
  start-server.sh
  start-client.sh
  start-jam.sh
  stop-jam.sh
  stop.sh
  status-jam.sh
  resolve-python.sh
  models.sh
  lib-process.sh
  lib-mode.sh
)

# Identidad de contenido del código distribuible (independiente de uv.lock y del
# motor). Detecta cambios de solo código (Python/frontend/configs/scripts) aunque
# las dependencias y el motor no cambien, y funciona también desde `git archive`.
code_identity() {
  (
    cd "$ROOT" || exit 1
    {
      for d in "${DIST_CODE_DIRS[@]}"; do
        [ -d "$d" ] || continue
        find "$d" -type f -not -path '*/__pycache__/*' -not -name '*.pyc' -print0
      done
      for f in "${DIST_CODE_FILES[@]}"; do
        [ -f "$f" ] && printf '%s\0' "$f"
      done
      for s in "${DIST_CODE_SCRIPTS[@]}"; do
        [ -f "scripts/$s" ] && printf 'scripts/%s\0' "$s"
      done
      true
    } | sort -z | xargs -0 -r sha256sum | sha256sum | awk '{print $1}'
  )
}

# Copia el código distribuible (sin vendor/, modelos, grabaciones, credenciales,
# historial ni datos) al interior de la ranura. Cada instalación funcional lleva
# su propia copia del código correspondiente a su versión.
install_code() {
  local slot="$1" app d f s
  app="$slot/app"
  mkdir -p "$app"
  for d in "${DIST_CODE_DIRS[@]}"; do
    [ -d "$ROOT/$d" ] || continue
    mkdir -p "$app/$d"
    ( cd "$ROOT" && tar -cf - --exclude='__pycache__' --exclude='*.pyc' --exclude='*.pyo' "$d" ) \
      | ( cd "$app" && tar -xf - )
  done
  mkdir -p "$app/configs" "$app/scripts"
  for f in "${DIST_CODE_FILES[@]}"; do
    [ -f "$ROOT/$f" ] || continue
    cp "$ROOT/$f" "$app/$f"
  done
  for s in "${DIST_CODE_SCRIPTS[@]}"; do
    [ -f "$ROOT/scripts/$s" ] || continue
    cp "$ROOT/scripts/$s" "$app/scripts/$s"
  done
  # Artefactos de resolución y del instalador: cada ranura es una fuente
  # de reconstrucción completa para --repair (código + lockfiles + motor +
  # parches), de modo que reparar tras un rollback conserve la versión activa en
  # lugar de reinstalar la última versión instalada.
  for f in uv.lock pyproject.toml configs/requirements-client.txt configs/engine-manifest.toml; do
    [ -f "$ROOT/$f" ] || continue
    mkdir -p "$app/$(dirname "$f")"
    cp "$ROOT/$f" "$app/$f"
  done
  [ -d "$ROOT/patches" ] && cp -r "$ROOT/patches" "$app/patches"
  [ -f "$ROOT/install.sh" ] && cp "$ROOT/install.sh" "$app/install.sh"
  for s in install-lib.sh prepare-engine.sh; do
    [ -f "$ROOT/scripts/$s" ] && cp "$ROOT/scripts/$s" "$app/scripts/$s"
  done
  printf '%s\n' "$(code_identity)" > "$app/.magenta-code-identity"
}

# Copia un "paquete de administración" autocontenido a $MG_ROOT/admin:
# el punto de entrada del instalador, su librería, el código distribuible, los
# lockfiles, los parches y el manifiesto del motor. Así `magenta-install`
# administra (status/verify/repair/rollback/uninstall) la instalación sin
# depender del checkout original ni del código o entorno de una ranura dañada.
install_admin_bundle() {
  local admin="$MG_ROOT/admin" d f
  # Si ya se está ejecutando desde el paquete de administración (magenta-install),
  # no hay que "refrescarlo" desde sí mismo (evita `rm -rf` sobre la fuente usada
  # para reinstalar/reparar).
  if [ "$ROOT" = "$admin" ]; then
    return 0
  fi
  rm -rf "$admin"
  mkdir -p "$admin/scripts" "$admin/configs"
  for d in "${DIST_CODE_DIRS[@]}"; do
    [ -d "$ROOT/$d" ] || continue
    mkdir -p "$admin/$d"
    ( cd "$ROOT" && tar -cf - --exclude='__pycache__' --exclude='*.pyc' --exclude='*.pyo' "$d" ) \
      | ( cd "$admin" && tar -xf - )
  done
  for f in "${DIST_CODE_FILES[@]}"; do
    [ -f "$ROOT/$f" ] || continue
    cp "$ROOT/$f" "$admin/$f"
  done
  # Scripts de ejecución (los mismos que copia install_code a cada ranura), para
  # que el paquete de administración sea una fuente completa y `code_identity`
  # coincida con la instalada, y un repair desde admin copie todo el código.
  for s in "${DIST_CODE_SCRIPTS[@]}"; do
    [ -f "$ROOT/scripts/$s" ] || continue
    cp "$ROOT/scripts/$s" "$admin/scripts/$s"
  done
  # Artefactos de resolución y motor necesarios para reinstalar/reparar.
  for f in uv.lock pyproject.toml configs/requirements-client.txt configs/engine-manifest.toml; do
    [ -f "$ROOT/$f" ] || continue
    cp "$ROOT/$f" "$admin/$f"
  done
  [ -d "$ROOT/patches" ] && cp -r "$ROOT/patches" "$admin/patches"
  # Punto de entrada y scripts del instalador (solo los presentes, según perfil).
  cp "$ROOT/install.sh" "$admin/install.sh"
  for f in install-lib.sh prepare-engine.sh models.sh; do
    [ -f "$ROOT/scripts/$f" ] || continue
    cp "$ROOT/scripts/$f" "$admin/scripts/$f"
  done
  printf '%s\n' "$(code_identity)" > "$admin/.magenta-code-identity"
}

detect_distro() {
  if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    printf '%s' "${ID:-linux}"
  else
    printf 'linux'
  fi
}

# --------------------------------------------------------------------------- #
# Raíz administrada y marcador de propiedad
# --------------------------------------------------------------------------- #
managed_root() { printf '%s' "$MG_ROOT"; }
owner_marker_path() { printf '%s/.owner.json' "$MG_ROOT"; }

owner_marker_valid() {
  local m
  m="$(owner_marker_path)"
  [ -f "$m" ] || return 1
  run_py "$m" >/dev/null 2>&1 <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    ok = (isinstance(d, dict) and d.get("schema") == 1 and d.get("product") == "magenta-linux")
    sys.exit(0 if ok else 1)
except Exception:
    sys.exit(1)
PY
}

write_owner_marker() {
  run_py "$(owner_marker_path)" >/dev/null 2>&1 <<'PY'
import json, sys, datetime
json.dump({
    "schema": 1,
    "product": "magenta-linux",
    "installer_version": "4.2.8",
    "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "managed": ["slots", "admin", "tools", "tmp", "cache", "cache-repair"],
}, open(sys.argv[1], "w"), indent=2)
PY
}

owned_manifest_path() { printf '%s/.owned.json' "$MG_ROOT"; }

# Inventario actual de archivos regulares dentro de tools/tmp/cache/cache-repair
# (rutas relativas a $MG_ROOT). Se usa como "antes" y "después" para registrar
# SOLO lo que el instalador crea.
owned_inventory() {
  run_py "$MG_ROOT" <<'PY'
import json, os, sys
root = sys.argv[1]
files = []
for sub in ("tools", "tmp", "cache", "cache-repair"):
    base = os.path.join(root, sub)
    if not os.path.isdir(base) or os.path.islink(base):
        continue
    for dirpath, _dnames, fnames in os.walk(base):
        for fn in fnames:
            full = os.path.join(dirpath, fn)
            if os.path.islink(full):
                continue
            files.append(os.path.relpath(full, root))
print(json.dumps(sorted(files)))
PY
}

# Instantánea del inventario ANTES de que el instalador cree recursos. Se guarda
# en un temporal (nunca en $MG_ROOT, para no interferir con la desinstalación).
_owned_before=""
snapshot_owned_inventory() {
  _owned_before="$(mktemp "${TMPDIR:-/tmp}/magenta-owned-before.XXXXXX" 2>/dev/null || true)"
  if [ -n "$_owned_before" ]; then
    owned_inventory > "$_owned_before" 2>/dev/null || true
  fi
}

# Manifiesto de creación de los recursos administrados de grano fino
# (tools/tmp/cache/cache-repair). La desinstalación solo elimina los archivos
# regulares aquí registrados (propiedad demostrable), nunca por nombre, ubicación
# ni extensión. Los enlaces simbólicos no se registran ni se eliminan.
#
# Se registran SOLO los archivos creados por el instalador, calculando la
# diferencia entre el inventario previo (instantánea) y el posterior, más la
# propiedad ya existente. Un archivo ajeno que ya estaba en cache/ o tools/ antes
# de la instalación/reparación NO se inscribe como propio.
record_owned_assets() {
  local m before
  m="$(owned_manifest_path)"
  before="${_owned_before:-}"
  run_py "$m" "$before" "$MG_ROOT" >/dev/null 2>&1 <<'PY'
import json, os, sys
manifest, before_path, root = sys.argv[1], sys.argv[2], sys.argv[3]

def inventory():
    files = []
    for sub in ("tools", "tmp", "cache", "cache-repair"):
        base = os.path.join(root, sub)
        if not os.path.isdir(base) or os.path.islink(base):
            continue
        for dirpath, _dnames, fnames in os.walk(base):
            for fn in fnames:
                full = os.path.join(dirpath, fn)
                if os.path.islink(full):
                    continue
                files.append(os.path.relpath(full, root))
    return set(files)

prev_owned = set()
try:
    prev_owned = set(json.load(open(manifest)).get("files", []))
except Exception:
    pass
before = None
if before_path:
    try:
        before = set(json.load(open(before_path)))
    except Exception:
        before = None
now = inventory()
if before is None:
    # Sin instantánea previa fiable, se es conservador: no se inscribe nada nuevo
    # (solo se conserva la propiedad ya demostrada y aún presente).
    owned = prev_owned & now
else:
    owned = (prev_owned & now) | (now - before)
json.dump({"schema": 1, "product": "magenta-linux", "files": sorted(owned)},
          open(manifest, "w"))
PY
  rm -f "$before" 2>/dev/null || true
  _owned_before=""
}

# Elimina únicamente lo registrado en el manifiesto de creación y retira los
# directorios que quedan vacíos. Devuelve 0 salvo que un archivo propio no
# pudiera eliminarse (se conserva y se informa; nunca se borra lo ajeno).
remove_owned_assets() {
  local m rc=0
  m="$(owned_manifest_path)"
  [ -f "$m" ] || return 0
  run_py "$m" "$MG_ROOT" >/dev/null 2>&1 <<'PY'
import json, os, sys
manifest, root = sys.argv[1], sys.argv[2]
try:
    data = json.load(open(manifest))
except Exception:
    sys.exit(0)
failed = 0
for rel in data.get("files", []):
    full = os.path.join(root, rel)
    if os.path.islink(full) or not os.path.isfile(full):
        continue
    try:
        os.remove(full)
    except OSError:
        failed += 1
for sub in ("tools", "tmp", "cache", "cache-repair"):
    base = os.path.join(root, sub)
    if not os.path.isdir(base) or os.path.islink(base):
        continue
    for dirpath, _dnames, _fnames in os.walk(base, topdown=False):
        try:
            os.rmdir(dirpath)
        except OSError:
            pass
sys.exit(1 if failed else 0)
PY
  rc=$?
  rm -f "$m" 2>/dev/null
  return "$rc"
}

# Elimina únicamente los archivos propios registrados bajo un subárbol dado
# (p. ej. cache/), retirando los directorios que queden vacíos. Nunca borra
# archivos ajenos del usuario.
remove_owned_under() {
  local sub="$1" m rc=0
  m="$(owned_manifest_path)"
  [ -f "$m" ] || return 0
  run_py "$m" "$MG_ROOT" "$sub" >/dev/null 2>&1 <<'PY'
import json, os, sys
manifest, root, sub = sys.argv[1], sys.argv[2], sys.argv[3]
try:
    data = json.load(open(manifest))
except Exception:
    sys.exit(0)
failed = 0
for rel in data.get("files", []):
    if rel != sub and not rel.startswith(sub + os.sep):
        continue
    full = os.path.join(root, rel)
    if os.path.islink(full) or not os.path.isfile(full):
        continue
    try:
        os.remove(full)
    except OSError:
        failed += 1
base = os.path.join(root, sub)
if os.path.isdir(base) and not os.path.islink(base):
    for dirpath, _dnames, _fnames in os.walk(base, topdown=False):
        try:
            os.rmdir(dirpath)
        except OSError:
            pass
sys.exit(1 if failed else 0)
PY
  rc=$?
  return "$rc"
}

# Crea la raíz administrada y su marcador SOLO cuando es seguro reclamarla. No se
# reclama nunca un directorio preexistente con contenido ajeno (conservadurismo).
ensure_owned_root() {
  mkdir -p "$MAGENTA_INSTALL_ROOT" 2>/dev/null || err "no se puede crear $MAGENTA_INSTALL_ROOT (¿permisos?)."
  if [ -e "$MG_ROOT" ] && [ ! -d "$MG_ROOT" ] && [ ! -L "$MG_ROOT" ]; then
    err "$MG_ROOT existe y no es un directorio; no se puede administrar. Elegí otro MAGENTA_INSTALL_ROOT."
  fi
  if [ -L "$MG_ROOT" ]; then
    err "$MG_ROOT es un enlace simbólico; por seguridad el instalador no reclama enlaces ajenos. Elegí otro MAGENTA_INSTALL_ROOT."
  fi
  if [ -d "$MG_ROOT" ]; then
    if owner_marker_valid; then
      return 0
    fi
    if [ -n "$(ls -A "$MG_ROOT" 2>/dev/null)" ]; then
      err "$MG_ROOT ya existe con contenido y sin un marcador de propiedad válido de Pulso. Por seguridad no se reclamará como administrado; elegí otro MAGENTA_INSTALL_ROOT o revisá ese directorio."
    fi
  fi
  mkdir -p "$MG_ROOT" 2>/dev/null || err "no se puede crear $MG_ROOT."
  write_owner_marker || err "no se pudo escribir el marcador de propiedad en $MG_ROOT."
}

# --------------------------------------------------------------------------- #
# Perfiles
# --------------------------------------------------------------------------- #
valid_profile() { case "$1" in client|server|full) return 0 ;; *) return 1 ;; esac; }
profile_extra() { case "$1" in client) printf 'client' ;; server) printf 'server' ;; full) printf 'full' ;; esac; }
profile_needs_engine() { case "$1" in client) return 1 ;; server|full) return 0 ;; esac; }
profile_space_gib() {
  case "$1" in client) printf '%s' "$CLIENT_VENV_GIB" ;; server) printf '%s' "$SERVER_VENV_GIB" ;; full) printf '%s' "$FULL_VENV_GIB" ;; esac
}
profile_description() {
  case "$1" in
    client) printf 'cliente de audio ligero (captura, reproducción y transporte UDP; sin GPU ni motor generativo)' ;;
    server) printf 'servidor de inferencia y web (motor + API; sin captura de audio local)' ;;
    full)   printf 'instalación completa en una sola máquina (servidor + cliente de audio)' ;;
  esac
}

# --------------------------------------------------------------------------- #
# Bloqueo de ejecución (evita dos instalaciones simultáneas)
# --------------------------------------------------------------------------- #
acquire_lock() {
  mkdir -p "$MG_ROOT"
  exec 9>"$MG_ROOT/.install.lock"
  if ! flock -n 9; then
    err "ya hay una instalación en curso sobre $MG_ROOT (lock presente). Esperá a que termine."
  fi
}

# --------------------------------------------------------------------------- #
# Comprobaciones previas (según perfil)
# --------------------------------------------------------------------------- #
detect_audio_backends() {
  local pw=0 pa=0 jack=0 alsa=0 portaudio=0
  if command -v pipewire >/dev/null 2>&1 || command -v pw-cli >/dev/null 2>&1 || pgrep -x pipewire >/dev/null 2>&1; then pw=1; fi
  if command -v pulseaudio >/dev/null 2>&1 || command -v pactl >/dev/null 2>&1 || pgrep -x pulseaudio >/dev/null 2>&1; then pa=1; fi
  if command -v jackd >/dev/null 2>&1 || command -v jack_lsp >/dev/null 2>&1 || pgrep -x jackd >/dev/null 2>&1; then jack=1; fi
  if [ -d /proc/asound ] || command -v aplay >/dev/null 2>&1; then alsa=1; fi
  if ldconfig -p 2>/dev/null | grep -q 'libportaudio' \
     || find /usr/lib /usr/local/lib /lib -name 'libportaudio.so*' -print -quit 2>/dev/null | grep -q .; then
    portaudio=1
  fi
  say "Backends de audio: PipeWire=$([ "$pw" = 1 ] && printf 'sí' || printf 'no'), PulseAudio=$([ "$pa" = 1 ] && printf 'sí' || printf 'no'), JACK=$([ "$jack" = 1 ] && printf 'sí' || printf 'no'), ALSA=$([ "$alsa" = 1 ] && printf 'sí' || printf 'no'), PortAudio(lib)=$([ "$portaudio" = 1 ] && printf 'sí' || printf 'no')."
}

preflight() {
  local profile="$1" dry="${2:-0}"
  local warnings=0
  step "Verificando el sistema"

  # Sistema operativo y arquitectura.
  if [ "$(uname -s)" != "Linux" ]; then
    warn "sistema operativo no Linux ($(uname -s)): no se declara compatible."
    warnings=$((warnings + 1))
  fi
  case "$(uname -m)" in
    x86_64) ;;
    *) warn "arquitectura $(uname -m): solo x86_64 está verificado."; warnings=$((warnings + 1)) ;;
  esac

  # Herramientas del sistema imprescindibles (comunes a todos los perfiles).
  for t in df stat sha256sum curl tar; do
    if ! command -v "$t" >/dev/null 2>&1; then
      err "falta la herramienta del sistema '$t'. Instalala con el gestor de paquetes (p. ej. apt install $t) y reintentá."
    fi
  done
  # git solo es necesario para preparar el motor (server/full).
  if profile_needs_engine "$profile" && ! command -v git >/dev/null 2>&1; then
    err "falta la herramienta del sistema 'git' (necesaria para preparar el motor musical)."
  fi
  if ! command -v "${PYTHON:-python3}" >/dev/null 2>&1; then
    err "no se encontró Python 3. Instalalo (p. ej. apt install python3) y reintentá."
  fi

  # Archivos del proyecto (según perfil). El cliente usa un lockfile derivado
  # de uv.lock (configs/requirements-client.txt) para no necesitar vendor/.
  if [ "$profile" = "client" ]; then
    [ -f "$ROOT/configs/requirements-client.txt" ] || err "falta configs/requirements-client.txt (lockfile del cliente). El repositorio está incompleto."
  else
    [ -f "$ROOT/uv.lock" ] || err "falta uv.lock. El repositorio está incompleto."
    [ -f "$ROOT/pyproject.toml" ] || err "falta pyproject.toml. El repositorio está incompleto."
  fi
  if profile_needs_engine "$profile"; then
    [ -f "$ROOT/configs/engine-manifest.toml" ] || err "falta configs/engine-manifest.toml (manifiesto del motor)."
    validate_engine_manifest
    [ -f "$ROOT/scripts/prepare-engine.sh" ] && [ -d "$ROOT/patches" ] || err "faltan componentes de instalación (scripts/prepare-engine.sh o patches/)."
  fi

  # Permisos de escritura (la raíz administrada se crea y marca en
  # `ensure_owned_root`, llamado después de esta comprobación previa). En
  # --dry-run no se crea ningún directorio: se comprueba el primer ancestro
  # existente de la raíz contenedora.
  local space_dir
  if [ "$dry" = "1" ]; then
    space_dir="$MAGENTA_INSTALL_ROOT"
    while [ ! -d "$space_dir" ] && [ "$space_dir" != "/" ]; do space_dir="$(dirname "$space_dir")"; done
    [ -w "$space_dir" ] || err "sin permiso de escritura en $space_dir (para crear $MAGENTA_INSTALL_ROOT)."
  else
    mkdir -p "$MAGENTA_INSTALL_ROOT" 2>/dev/null || err "no se puede crear $MAGENTA_INSTALL_ROOT (¿permisos?)."
    [ -w "$MAGENTA_INSTALL_ROOT" ] || err "sin permiso de escritura en $MAGENTA_INSTALL_ROOT."
    space_dir="$MAGENTA_INSTALL_ROOT"
  fi
  [ -w "$ROOT" ] || err "sin permiso de escritura en el repositorio ($ROOT)."

  # Espacio en disco (según perfil; los modelos NO están incluidos).
  local free_kb gib need_kb
  free_kb="$(df -k --output=avail "$space_dir" 2>/dev/null | tail -1 | tr -d ' ')"
  gib="$(profile_space_gib "$profile")"
  need_kb="$(awk "BEGIN{print int(($gib + 0.5) * 1024 * 1024)}")"
  if [ -n "$free_kb" ] && [ "$free_kb" -lt "$need_kb" ]; then
    err "espacio insuficiente en $(df -k --output=target "$space_dir" | tail -1): se necesitan ~${gib} GiB libres para el perfil $profile (los modelos NO están incluidos)."
  fi

  # GPU: solo relevante para server/full (informativo, no bloquea).
  if profile_needs_engine "$profile"; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
      local gpu; gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
      say "GPU NVIDIA detectada: ${gpu:-desconocida}."
    else
      warn "no se detectó una GPU NVIDIA utilizable: la instalación y el arranque sin modelo funcionan; la inferencia GPU requiere un controlador NVIDIA."
      warnings=$((warnings + 1))
    fi
  else
    say "Perfil CLIENT: no se requieren GPU, CUDA ni controladores NVIDIA."
  fi

  # Audio: solo relevante para client/full (informativo, no bloquea).
  if [ "$profile" != "server" ]; then
    detect_audio_backends
    if [ ! -d /proc/asound ] && ! command -v aplay >/dev/null 2>&1; then
      warn "no se detectó ALSA (sin interfaz de audio visible). El cliente se instala igual; la captura/reproducción necesitará un servidor de audio."
      warnings=$((warnings + 1))
    fi
  fi

  # Instalaciones previas administradas y .venv ajeno.
  if [ -L "$MG_ROOT/current" ] || [ -f "$MG_ROOT/current/install.json" ]; then
    local prof rev
    prof="$(current_profile 2>/dev/null || printf '?')"
    rev="$(current_field engine_revision 2>/dev/null || printf '?')"
    warn "existe una instalación administrada previa (perfil=$prof, motor=$rev). Se preservará hasta que la nueva quede verificada."
  fi
  if [ -d "$ROOT/.venv" ]; then
    say "Se detectó un entorno '.venv' existente; no será modificado (el instalador usa $MG_ROOT)."
  fi

  return 0
}

# --------------------------------------------------------------------------- #
# Gestión de uv
# --------------------------------------------------------------------------- #
ensure_uv() {
  step "Preparando herramientas"
  local v
  if command -v uv >/dev/null 2>&1; then
    v="$(uv --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
    if version_ge "$v" "$UV_MIN_VERSION"; then
      UV_BIN="$(command -v uv)"; say "uv $v (del sistema) es compatible."; return 0
    fi
    warn "uv $v es anterior a $UV_MIN_VERSION; se usará una copia local."
  fi
  local local_uv="$MG_ROOT/tools/uv"
  if [ -x "$local_uv" ]; then
    v="$("$local_uv" --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
    if version_ge "$v" "$UV_MIN_VERSION"; then UV_BIN="$local_uv"; return 0; fi
  fi
  download_uv "$local_uv"
  UV_BIN="$local_uv"
}

download_uv() {
  local dest="$1" arch url tgz tmpdir expect
  arch="$(uname -m)"
  case "$arch" in x86_64|aarch64) ;; *) err "arquitectura $arch no soportada para descargar uv." ;; esac
  url="https://github.com/astral-sh/uv/releases/download/${UV_PINNED_VERSION}/uv-${arch}-unknown-linux-gnu.tar.gz"
  mkdir -p "$MG_ROOT/tmp" "$(dirname "$dest")"
  tgz="$MG_ROOT/tmp/uv-${UV_PINNED_VERSION}.tar.gz"
  tmpdir="$MG_ROOT/tmp/uv-extract"
  say "Descargando uv ${UV_PINNED_VERSION} (origen oficial GitHub)…"
  curl -fsSL --retry 2 "$url" -o "$tgz" \
    || err "no se pudo descargar uv desde $url (revisá la red). Alternativa: instalá uv manualmente y reintentá."

  # Integridad: solo si existe un hash fijado de antemano (fuente oficial previa).
  case "$arch" in
    x86_64)  expect="${UV_X86_64_SHA256:-}" ;;
    aarch64) expect="${UV_AARCH64_SHA256:-}" ;;
  esac
  if [ -n "$expect" ]; then
    local got
    got="$(sha256_of "$tgz")"
    if [ "$got" != "$expect" ]; then
      rm -f "$tgz"
      err "verificación de integridad de uv fallida (sha256 $got ≠ $expect). No se ejecutará el binario descargado."
    fi
    say "Integridad de uv verificada (sha256 $got)."
  fi

  rm -rf "$tmpdir"; mkdir -p "$tmpdir"
  tar -xzf "$tgz" -C "$tmpdir" || err "no se pudo descomprimir uv."
  local bin="$tmpdir/uv-${arch}-unknown-linux-gnu/uv"
  [ -f "$bin" ] || err "estructura inesperada en el tarball de uv."
  install -m 0755 "$bin" "$dest"
  rm -rf "$tmpdir" "$tgz"
  say "uv ${UV_PINNED_VERSION} instalado de forma local en $dest (sin cambios globales ni en tu shell)."
}

# --------------------------------------------------------------------------- #
# Motor externo (solo server/full)
# --------------------------------------------------------------------------- #
prepare_engine() {
  step "Preparando el motor musical"
  "$ROOT/scripts/prepare-engine.sh" || err "falló la preparación del motor (la instalación previa se preserva)."
}

# --------------------------------------------------------------------------- #
# Metadatos de instalación
# --------------------------------------------------------------------------- #
new_slot_id() { printf '%s' "$(date +%Y%m%dT%H%M%S)-$$"; }

current_slot() {
  if [ -L "$MG_ROOT/current" ]; then
    readlink -f "$MG_ROOT/current"
  else
    return 1
  fi
}

current_field() {  # current_field <clave> — lee una clave del install.json activo
  local slot
  slot="$(current_slot 2>/dev/null)" || return 1
  [ -f "$slot/install.json" ] || return 1
  run_py "$slot/install.json" "$1" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
print(d.get(sys.argv[2], ''))
PY
}

slot_field() {  # slot_field <directorio-ranura> <clave> — clave de un install.json arbitrario
  local slot="$1" key="$2"
  [ -f "$slot/install.json" ] || return 1
  run_py "$slot/install.json" "$key" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
print(d.get(sys.argv[2], ''))
PY
}

# install.json válido de una ranura administrada: parsea, es un objeto, su `id`
# coincide con el nombre del directorio y declara el producto correcto. Es la
# prueba de pertenencia usada para desinstalar y para seleccionar rollback.
slot_owned() {  # slot_owned <directorio-ranura>
  local slot="$1" sid
  [ -f "$slot/install.json" ] || return 1
  sid="$(basename "$slot")"
  run_py "$slot/install.json" "$sid" >/dev/null 2>&1 <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
    ok = (isinstance(d, dict)
          and isinstance(d.get("id"), str)
          and d.get("id") == sys.argv[2]
          and d.get("product") == "magenta-linux")
    sys.exit(0 if ok else 1)
except Exception:
    sys.exit(1)
PY
}

# Una ranura es "activa" (válida estructuralmente para rollback) solo si
# pertenece a la instalación, su preparación finalizó (status=active), conserva
# metadatos válidos y su intérprete es ejecutable. Un fallo de instalación deja
# un install.json "preparing" y un esqueleto de .venv que NO debe contarse.
slot_is_active() {  # slot_is_active <directorio-ranura>
  local slot="$1"
  slot_owned "$slot" && [ -x "$slot/.venv/bin/python" ] \
    && [ "$(slot_field "$slot" status)" = "active" ]
}

# Comprobación funcional ligera (imports clave, sin arrancar servidor ni sondear
# audio). Detecta instalaciones "dañadas" (dependencia ausente o rota) antes de
# declarar "nada que hacer", restaurar por rollback o reclamar vigencia.
slot_functional() {  # slot_functional <directorio-ranura> <perfil>
  local slot="$1" profile="$2" venv app
  venv="$slot/.venv/bin/python"
  app="$slot/app"
  [ -x "$venv" ] || return 1
  # `-P` evita anteponer el directorio actual a sys.path: la comprobación
  # usa el entorno de la ranura, no el código del directorio de trabajo.
  case "$profile" in
    client)
      PYTHONPATH="$app" "$venv" -P -c 'import numpy, soundfile' >/dev/null 2>&1 || return 1
      ;;
    server)
      PYTHONPATH="$app" JAX_PLATFORMS=cpu "$venv" -P -c 'import fastapi, uvicorn, jax, magenta_rt' >/dev/null 2>&1 || return 1
      ;;
    full)
      PYTHONPATH="$app" JAX_PLATFORMS=cpu "$venv" -P -c 'import fastapi, uvicorn, jax, magenta_rt' >/dev/null 2>&1 || return 1
      PYTHONPATH="$app" "$venv" -P -c 'import numpy, soundfile' >/dev/null 2>&1 || return 1
      ;;
    *) return 1 ;;
  esac
  return 0
}

current_profile()  { current_field profile; }
current_revision() { current_field engine_revision; }

write_metadata() {
  local slot="$1" status="$2" profile="$3"
  local lock_sha rev ver uv_ver py pver prev sid eng_id code_id
  lock_sha="$(lockfile_sha "$profile")"
  pver="$(project_version 2>/dev/null || printf '0.1.0')"
  prev="$(project_revision 2>/dev/null || printf 'archive')"
  uv_ver="$("$UV_BIN" --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1)"
  py="$("$slot/.venv/bin/python" --version 2>/dev/null | awk '{print $2}')"
  rev=""; ver=""; eng_id=""
  if profile_needs_engine "$profile"; then
    # `read_toml` emite tres LÍNEAS (revisión, repositorio, versión); leer
    # una por línea. El antiguo `read -r rev _ ver` leía una sola línea y dejaba
    # `ver` (engine_version) vacío.
    { read -r rev; read -r _repo; read -r ver; } < <(read_toml "$ROOT/configs/engine-manifest.toml")
    eng_id="$(engine_identity)"
  fi
  code_id="$(code_identity)"
  sid="$(basename "$slot")"
  run_py "$slot/install.json" "$status" "$profile" "$rev" "$ver" "$lock_sha" "$uv_ver" "$py" "$pver" "$prev" "$sid" "$INSTALLER_VERSION" "$eng_id" "$code_id" <<'PY'
import json, sys, datetime
(path, status, profile, rev, ver, lock, uv, py, pver, prev, sid, iv, eid, cid) = sys.argv[1:15]
json.dump({
  "product": "magenta-linux",
  "id": sid,
  "profile": profile,
  "installed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
  "installer_version": iv,
  "project_version": pver,
  "python": py,
  "uv_version": uv,
  "project_revision": prev,
  "lockfile_sha256": lock,
  "engine_revision": rev,
  "engine_version": ver,
  "engine_identity": eid,
  "code_identity": cid,
  "verification": "pending",
  "compatibility": "ok",
  "status": status,
}, open(path, "w"), indent=2)
PY
}

set_slot_field() {  # set_slot_field <slot> <clave> <valor>
  local slot="$1" key="$2" val="$3"
  run_py "$slot/install.json" "$key" "$val" <<'PY'
import json, sys
p, k, v = sys.argv[1:4]
try:
    d = json.load(open(p))
except Exception:
    sys.exit(1)
d[k] = v
json.dump(d, open(p, 'w'), indent=2)
PY
}

# --------------------------------------------------------------------------- #
# Instalación de dependencias
# --------------------------------------------------------------------------- #
# En modo "repair" se usa una caché uv independiente y fresca (nunca se reutiliza
# una caché posiblemente dañada) junto con UV_LINK_MODE=copy, de modo que la
# ranura reparada se reconstruye a partir de recursos íntegros y no comparte
# inodos con la caché anterior.
install_deps() {
  local slot="$1" profile="$2" mode="${3:-}"
  step "Creando el entorno de ejecución"
  mkdir -p "$slot"
  write_metadata "$slot" "preparing" "$profile" 2>/dev/null || true
  step "Instalando dependencias (perfil $profile)"

  # En modo "repair" se usa una caché uv independiente y fresca (nunca se
  # reutiliza una caché posiblemente dañada) junto con UV_LINK_MODE=copy, de modo
  # que la ranura reparada se reconstruye a partir de recursos íntegros y no
  # comparte inodos con la caché anterior.
  local cache_dir="$MG_ROOT/cache"
  if [ "$mode" = "repair" ]; then
    cache_dir="$MG_ROOT/cache-repair"
    rm -rf "$cache_dir"
  else
    cache_dir="${UV_CACHE_DIR:-$MG_ROOT/cache}"
  fi

  if [ "$profile" = "client" ]; then
    # CLIENT: instala desde el lockfile derivado (sin vendor/ ni el motor).
    ( cd "$ROOT" \
        && export UV_CACHE_DIR="$cache_dir" \
        && { [ "$mode" = "repair" ] && export UV_LINK_MODE=copy || true; } \
        && "$UV_BIN" venv --python 3.12 "$slot/.venv" \
        && "$UV_BIN" pip install --python "$slot/.venv" -r "$ROOT/configs/requirements-client.txt" ) \
      || err "falló la instalación de dependencias del cliente. La instalación previa se preserva."
  else
    ( cd "$ROOT" \
        && export UV_CACHE_DIR="$cache_dir" \
        && { [ "$mode" = "repair" ] && export UV_LINK_MODE=copy || true; } \
        && export UV_PROJECT_ENVIRONMENT="$slot/.venv" \
        && "$UV_BIN" sync --locked --extra "$(profile_extra "$profile")" --no-dev ) \
      || err "falló la instalación de dependencias (uv sync). La instalación previa se preserva."
  fi
  if [ "$mode" = "repair" ]; then replace_managed_cache_after_repair; fi
}

# Tras un repair correcto, sustituye la caché administrada dañada por la
# caché de reparación íntegra, de modo que una actualización posterior no
# reutilice artefactos conocidos como corruptos. Nunca toca una caché externa
# del usuario (UV_CACHE_DIR): en ese caso solo limpia cache-repair y avisa.
# No se borra `cache/` a ciegas (podría contener archivos ajenos): solo se
# retiran los archivos propios registrados y se integra la caché reparada.
replace_managed_cache_after_repair() {
  local cache="$MG_ROOT/cache" repair="$MG_ROOT/cache-repair"
  if [ -n "${UV_CACHE_DIR:-}" ]; then
    rm -rf "$repair"
    warn "se usó una caché uv externa (UV_CACHE_DIR); no se modifica. Si esa caché estaba dañada, la próxima actualización podría reutilizarla: purgala manualmente o quitá UV_CACHE_DIR y repará de nuevo."
    return 0
  fi
  if [ -d "$repair" ]; then
    # No borrar `cache/` a ciegas (puede contener archivos ajenos). Se
    # retiran solo los archivos propios registrados y se integra la caché reparada.
    remove_owned_under cache
    mkdir -p "$cache"
    if [ -z "$(ls -A "$cache" 2>/dev/null)" ]; then
      # Caché vacía tras retirar lo propio: sustitución atómica.
      rm -rf "$cache"
      if mv "$repair" "$cache" 2>/dev/null; then
        say "Caché administrada de uv sustituida por la reparada (la dañada se descartó)."
      else
        rm -rf "$repair"
        warn "no se pudo sustituir la caché administrada por la reparada; se conserva la caché anterior (reintentá con espacio libre)."
      fi
    else
      # Quedan archivos ajenos: integrar la caché reparada sin sobrescribirlos.
      if cp -an "$repair"/. "$cache"/ 2>/dev/null; then
        rm -rf "$repair"
        say "Caché administrada de uv integrada; los archivos ajenos en cache/ se conservan."
      else
        rm -rf "$repair"
        warn "no se pudo integrar la caché reparada en $cache; se conserva la caché anterior (reintentá con espacio libre)."
      fi
    fi
  fi
}

# --------------------------------------------------------------------------- #
# Verificación posterior (según perfil)
# --------------------------------------------------------------------------- #
verify_slot() {
  local slot="$1" profile="$2"
  case "$profile" in
    client) verify_slot_client "$slot" "client" ;;
    server) verify_slot_server "$slot" ;;
    full)   verify_slot_server "$slot"; verify_slot_client "$slot" "full" ;;
    *) err "perfil desconocido: $profile" ;;
  esac
}

verify_slot_server() {
  local slot="$1" venv app
  venv="$slot/.venv/bin/python"
  app="$slot/app"
  step "Verificando componentes del servidor"
  # `-P` evita anteponer el directorio actual a sys.path; la procedencia
  # de los módulos del proyecto se confirma con `__file__` contra `$app`.
  MAGENTA_SLOT_APP="$app" PYTHONPATH="$app" JAX_PLATFORMS=cpu "$venv" -P - <<'PY' || err "verificación de imports del servidor fallida en $slot"
import importlib, os
import fastapi, uvicorn, jax, magenta_rt
assert magenta_rt.__version__ == '3.0.0'
from magenta_rt.jax.system import MagentaRTSystem
assert hasattr(MagentaRTSystem, 'init_state') and hasattr(MagentaRTSystem, '_build_conditioning')
ss = open(importlib.import_module('magenta_rt.jax.spectrostream').__file__).read()
sy = open(importlib.import_module('magenta_rt.jax.system').__file__).read()
assert 'validate_input_spec=False' in ss
assert 'self._seed = seed' in sy and 'def init_state' in sy and '_init_state_rng' in sy
assert 'self._params =' in sy and 'self._jit_streaming_step =' in sy and 'self._model =' in sy
# Los paquetes del proyecto deben provenir del código de ESTA ranura.
import server, transport
app = os.path.realpath(os.environ['MAGENTA_SLOT_APP'])
for m in (server, transport):
    assert os.path.realpath(m.__file__).startswith(app + os.sep), (m.__name__, m.__file__)
print('imports y motor parcheado: OK')
PY

  # Arranque sin modelo en puerto efímero. `-P -m` impide que el directorio
  # actual gane al código de la ranura al resolver `server.app`.
  local port tmp srv h
  port="$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1]);s.close()')"
  tmp="$(mktemp -d)"
  HOME="$tmp/home" XDG_STATE_HOME="$tmp/state" XDG_CONFIG_HOME="$tmp/config" \
    MAGENTA_STATE_DIR="$tmp/state" MAGENTA_CREDENTIALS_DIR="$tmp/state/credentials" \
    MAGENTA_RECORDINGS_DIR="$tmp/recordings" MAGENTA_AUTH_TOKEN=synth-verify-token \
    PYTHONPATH="$app" JAX_PLATFORMS=cpu "$venv" -P -m server.app --no-gpu --host 127.0.0.1 --port "$port" \
    >"$tmp/log" 2>&1 &
  srv=$!; h=""
  for _ in $(seq 1 40); do
    sleep 1
    h="$(curl -s -m 2 "http://127.0.0.1:$port/api/v1/health" 2>/dev/null || true)"
    [ -n "$h" ] && break
  done
  kill "$srv" 2>/dev/null || true
  wait "$srv" 2>/dev/null || true
  case "$h" in *'"status":"ok"'*) ok "servidor arranca sin modelo y responde salud.";; \
    *) err "el servidor no respondió a /api/v1/health (log: $tmp/log)";; esac
  rm -rf "$tmp"
}

verify_slot_client() {
  local slot="$1" mode="${2:-client}" venv app
  venv="$slot/.venv/bin/python"
  app="$slot/app"
  step "Verificando componentes del cliente"

  # Componentes de software (obligatorios): numpy/soundfile, transporte UDP v3
  # (fragmentación + reensamblado + autenticación), política de red y configuración
  # del cliente. No se importa sounddevice aquí: su ausencia es del sistema, no
  # del software, y se informa aparte (sin impedir la instalación).
  # `-P` evita anteponer el directorio actual a sys.path; la procedencia
  # de los módulos del proyecto se confirma con `__file__` contra `$app`.
  MAGENTA_SLOT_APP="$app" PYTHONPATH="$app" "$venv" -P - "$mode" <<'PY' || err "verificación de componentes del cliente fallida en $slot"
import os, sys
mode = sys.argv[1] if len(sys.argv) > 1 else 'client'
import numpy, soundfile
# Ausencia de dependencias GPU/servidor: exigida SOLO en el perfil CLIENT puro
# (en FULL, jax/magenta_rt/fastapi son legítimas del lado servidor).
if mode == 'client':
    for mod in ('jax', 'magenta_rt', 'fastapi', 'uvicorn'):
        try:
            __import__(mod)
        except ImportError:
            continue
        raise SystemExit(f'dependencia inesperada en el perfil CLIENT: {mod}')
# Transporte UDP v3: fragmentación, reensamblado y autenticación HMAC.
from transport.credentials import generate_transport_credentials
from transport.packet import (pack_fragment_v3, unpack_fragment_v3,
    float32_to_int16_bytes, int16_bytes_to_float32, MAX_DATAGRAM_BYTES)
from transport.channel import AudioChannel, DEFAULT_SERVER_PORT
assert hasattr(AudioChannel, 'send_frame') and hasattr(AudioChannel, 'recv_frame_frag') and hasattr(AudioChannel, 'close')
c = generate_transport_credentials()
samples = numpy.zeros((1920, 2), dtype=numpy.float32); samples[:, 0] = 0.25
payload = float32_to_int16_bytes(samples)
frags = [payload[i:i+1150] for i in range(0, len(payload), 1150)]
reassembled = b''
for i, f in enumerate(frags):
    dg = pack_fragment_v3(f, stream_id=c.stream_id, direction=0, frame_id=1,
                          frag_index=i, frag_total=len(frags), timestamp=0,
                          direction_key=c.client_key)
    assert len(dg) <= MAX_DATAGRAM_BYTES
    out = unpack_fragment_v3(dg, c.client_key)
    assert out is not None and out['payload'] == f
    reassembled += out['payload']
assert reassembled == payload
back = int16_bytes_to_float32(reassembled, 1920, 2)
assert back.shape == (1920, 2) and abs(back[0, 0] - 0.25) < 1e-3
# Autenticación y política de red + configuración/control del cliente.
from transport.netpolicy import assert_url_protected
import client.control, audio.constants, audio.monitor
assert audio.constants.SAMPLE_RATE == 48000
# Los paquetes del proyecto deben provenir del código de ESTA ranura.
app = os.path.realpath(os.environ['MAGENTA_SLOT_APP'])
for m in (client.control, audio.constants):
    assert os.path.realpath(m.__file__).startswith(app + os.sep), (m.__name__, m.__file__)
print('imports, transporte UDP v3 (fragmentación/reensamblado) y autenticación: OK')
PY

  # Bibliotecas de audio (mejor esfuerzo): distingue software de hardware.
  step "Comprobando bibliotecas de audio"
  local distro
  distro="$(detect_distro)"
  PYTHONPATH="$app" "$venv" -P - "$distro" <<'PY'
import sys
distro = sys.argv[1] if len(sys.argv) > 1 else 'linux'
try:
    import sounddevice as sd
    import client.audio_client  # punto de entrada real del cliente en vivo
    try:
        devs = sd.query_devices()
    except Exception as e:
        print(f'AVISO: la biblioteca de audio inicializó pero no se pudieron enumerar dispositivos ({e})')
        sys.exit(0)
    n = len(devs)
    if n == 0:
        print('Audio inicializado sin dispositivos conectados (instalación válida; la captura/')
        print('reproducción se habilitará cuando haya una interfaz de audio).')
    else:
        print(f'Audio inicializado: {n} dispositivo(s) de audio enumerado(s).')
except Exception as e:
    print(f'AVISO: no se pudo cargar PortAudio ({e}). El cliente queda instalado, pero la')
    print('captura/reproducción necesitan la biblioteca de sistema PortAudio y un servidor de')
    print('audio (ALSA/PipeWire/PulseAudio/JACK).')
    if distro in ('debian', 'ubuntu', 'linuxmint', 'pop', 'raspbian', 'devuan'):
        print('  Instalala con:  sudo apt install libportaudio2 libsndfile1')
    elif distro in ('fedora', 'rhel', 'centos', 'almalinux', 'rocky'):
        print('  Instalala con:  sudo dnf install portaudio portaudio-devel libsndfile')
    elif distro in ('arch', 'manjaro', 'endeavouros'):
        print('  Instalala con:  sudo pacman -S portaudio libsndfile')
    else:
        print('  Instalá los paquetes equivalentes de PortAudio y libsndfile de tu distribución.')
    print('  (Es un requisito del sistema, no de Python: no lo instala el instalador.)')
PY
  ok "cliente verificado (software); la disponibilidad de hardware de audio se informa aparte."
}

# --------------------------------------------------------------------------- #
# Lanzadores de usuario (~/.local/bin o XDG_BIN_HOME)
# --------------------------------------------------------------------------- #
LAUNCHER_NAMES=(magenta-server magenta-client magenta-jam magenta-stop magenta-models magenta-install)

launcher_bindir() {
  if [ -n "${MAGENTA_BIN_DIR:-}" ]; then printf '%s' "$MAGENTA_BIN_DIR"
  elif [ -n "${XDG_BIN_HOME:-}" ]; then printf '%s' "$XDG_BIN_HOME"
  else printf '%s/.local/bin' "${HOME:-$ROOT}"; fi
}

launcher_is_managed() {  # launcher_is_managed <archivo>
  grep -q "Launcher administrado de Magenta Linux" "$1" 2>/dev/null
}

install_launchers() {
  local bindir="$1" slot="$2" name script dest
  if ! mkdir -p "$bindir" 2>/dev/null; then
    warn "no se pudo crear $bindir para los lanzadores; se omite (la instalación ya está completa)."
    return 0
  fi
  for name in "${LAUNCHER_NAMES[@]}"; do
    dest="$bindir/$name"
    if [ "$name" = "magenta-install" ]; then
      # Lanzador administrativo: apunta al paquete de administración independiente
      # (no a una ranura activa), para poder reparar/desinstalar incluso si la
      # ranura activa está dañada.
      if [ -e "$dest" ] && ! launcher_is_managed "$dest"; then
        warn "no se sobrescribe $dest (existe y no es un lanzador administrado)."
        continue
      fi
      cat > "$dest" <<'LAUNCHER'
#!/usr/bin/env bash
# Launcher administrado de Magenta Linux (generado por install.sh; no editar).
set -euo pipefail
XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
BASE="${MAGENTA_INSTALL_ROOT:-$XDG_DATA_HOME/magenta-linux/install}/magenta-linux"
[ -x "$BASE/admin/install.sh" ] || { echo "magenta-install: no hay administración instalada en $BASE" >&2; exit 1; }
exec "$BASE/admin/install.sh" "$@"
LAUNCHER
      chmod 0755 "$dest"
      continue
    fi
    script="${name#magenta-}"
    # Mapeo de nombre de lanzador -> script de la ranura.
    case "$name" in
      magenta-server) script="start-server.sh" ;;
      magenta-client) script="start-client.sh" ;;
      magenta-jam)    script="start-jam.sh" ;;
      magenta-stop)   script="stop-jam.sh" ;;
      magenta-models) script="models.sh" ;;
    esac
    if [ -e "$dest" ] && ! launcher_is_managed "$dest"; then
      warn "no se sobrescribe $dest (existe y no es un lanzador administrado)."
      continue
    fi
    cat > "$dest" <<'LAUNCHER'
#!/usr/bin/env bash
# Launcher administrado de Magenta Linux (generado por install.sh; no editar).
set -euo pipefail
XDG_DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
BASE="${MAGENTA_INSTALL_ROOT:-$XDG_DATA_HOME/magenta-linux/install}/magenta-linux"
CUR="$(readlink "$BASE/current" 2>/dev/null || true)"
[ -n "$CUR" ] || { echo "magenta: no hay instalación activa" >&2; exit 1; }
case "$CUR" in /*) SLOT="$CUR" ;; *) SLOT="$BASE/$CUR" ;; esac
exec "$SLOT/app/scripts/SCRIPT_PLACEHOLDER" "$@"
LAUNCHER
    # Sustituir el script concreto (la plantilla usa un marcador literal).
    sed -i "s|SCRIPT_PLACEHOLDER|$script|" "$dest"
    chmod 0755 "$dest"
  done
  say "Lanzadores instalados en $bindir (magenta-server/client/jam/stop/models/install)."
  # avisar si el directorio de lanzadores no está en el PATH (la
  # primera sesión daría "command not found").
  case ":$PATH:" in
    *":$bindir:"*) ;;
    *) warn "$bindir no está en tu PATH; los lanzadores (magenta-*) no se encontrarán hasta añadirlo o abrir una sesión nueva." ;;
  esac
}

remove_launchers() {
  local bindir="$1" name dest
  [ -d "$bindir" ] || return 0
  for name in "${LAUNCHER_NAMES[@]}"; do
    dest="$bindir/$name"
    # Solo archivos regulares que demuestran ser administrados (cabecera). Los
    # enlaces simbólicos `magenta-*` creados por el usuario se conservan.
    if [ -f "$dest" ] && [ ! -L "$dest" ] && launcher_is_managed "$dest"; then
      rm -f "$dest"
    fi
  done
}

# --------------------------------------------------------------------------- #
# Activación atómica y ayuda posterior
# --------------------------------------------------------------------------- #
activate() {
  local slot="$1" profile="$2"
  # Reescribir metadatos completos (ahora con la versión de Python disponible).
  write_metadata "$slot" "active" "$profile" 2>/dev/null || true
  set_slot_field "$slot" verification "ok" 2>/dev/null || true
  ln -sfn "$slot" "$MG_ROOT/current"
  # Paquete de administración independiente: refrescado tras cada
  # instalación/reparación exitosa para que `magenta-install` funcione sin
  # checkout. No se refresca en el rollback (el paquete conserva el código de la
  # última instalación; reparar tras un rollback reconstruye ese código).
  install_admin_bundle
  install_launchers "$(launcher_bindir)" "$slot"
  # Registrar la propiedad de grano fino (tools/tmp/cache/cache-repair) para que
  # la desinstalación solo elimine lo creado por el instalador.
  record_owned_assets
  step "Instalación completada"
  ok "Perfil $profile instalado en $MG_ROOT/current."
  print_post_install_hints "$profile"
}

print_post_install_hints() {
  case "$1" in
    server)
      say "  Arranque: magenta-server"
      say "  Los modelos generativos NO se descargaron: usá magenta-models download mrt3_base cuando lo decidas."
      ;;
    client)
      say "  Arranque: magenta-client --server <HOST>"
      say "  El cliente no incluye GPU, CUDA ni pesos del modelo."
      ;;
    full)
      say "  Arranque del servidor: magenta-server"
      say "  Sesión completa local:  magenta-jam (o magenta-client --server localhost)"
      say "  Los modelos generativos NO se descargaron: usá magenta-models download mrt3_base cuando lo decidas."
      ;;
  esac
}

# --------------------------------------------------------------------------- #
# Transiciones de perfil
# --------------------------------------------------------------------------- #
describe_transition() {
  local old="$1" new="$2"
  [ "$old" = "$new" ] && return 0
  say "Cambio de perfil: $old -> $new"
  case "$old:$new" in
    client:full)   say "  Se añaden: inferencia, servidor web y API (perfil SERVER). Se conserva la captura de audio." ;;
    server:full)   say "  Se añaden: captura y reproducción de audio local (perfil CLIENT). Se conserva la inferencia y la web." ;;
    full:client)   say "  Se dejan de usar en esta máquina: inferencia, servidor web y API. Se conservan datos, grabaciones y credenciales." ;;
    full:server)   say "  Se deja de usar en esta máquina: la captura/reproducción local de audio. Se conservan datos, grabaciones y credenciales." ;;
    client:server) say "  Se sustituye la captura de audio por la inferencia y la web. Se conservan datos, grabaciones y credenciales." ;;
    server:client) say "  Se sustituye la inferencia y la web por la captura de audio. Se conservan datos, grabaciones y credenciales." ;;
  esac
  say "  La instalación anterior queda preservada en su ranura y puede restaurarse con --rollback."
}

# --------------------------------------------------------------------------- #
# Configuración inicial opcional del cliente (XDG)
# --------------------------------------------------------------------------- #
client_config_path() {
  if [ -n "${XDG_CONFIG_HOME:-}" ]; then
    printf '%s/magenta-linux/client.toml' "$XDG_CONFIG_HOME"
  else
    printf '%s/.config/magenta-linux/client.toml' "${HOME:-$ROOT}"
  fi
}

ensure_client_config() {
  local cfg cfgdir
  if [ -z "${XDG_CONFIG_HOME:-}" ] && [ -z "${HOME:-}" ]; then
    warn "no se puede determinar el directorio de configuración (HOME/XDG_CONFIG_HOME sin definir); se omite la configuración inicial del cliente."
    return 0
  fi
  cfg="$(client_config_path)"
  cfgdir="$(dirname "$cfg")"
  if [ -f "$cfg" ]; then
    say "Configuración del cliente ya existente en $cfg (no se modifica)."
    return 0
  fi
  # La configuración es opcional y nunca debe hacer fallar una instalación ya
  # completada (p. ej. un $HOME de solo lectura): ante cualquier problema se
  # omite con aviso y se continúa.
  if ! mkdir -p "$cfgdir" 2>/dev/null; then
    warn "no se pudo crear $cfgdir para la configuración inicial del cliente (se omite; la instalación ya está completa)."
    return 0
  fi
  if cat > "$cfg" 2>/dev/null <<'CFG'
# Configuración inicial del cliente de Pulso (generada por el instalador).
# No contiene secretos: el token de administración se entrega por entorno
# (MAGENTA_AUTH_TOKEN) o se lee del almacén de credenciales del servidor.
#
# Dirección del servidor de control/inferencia (HTTP y UDP).
server = "localhost"
# Puerto UDP del transporte de audio.
port = 7861
# Puerto HTTP del plano de control.
http_port = 7860
# Perfil de transporte (referencia; el perfil de jitter buffer se configura en
# el servidor). Valores orientativos: "low-latency", "balanced", "stable".
transport_profile = "low-latency"
# Preferencias de dispositivo (índice o subcadena; comentadas por defecto).
# input_device = ""
# output_device = ""
CFG
  then
    say "Configuración inicial del cliente escrita en $cfg (podés editarla)."
  else
    warn "no se pudo escribir $cfg (se omite la configuración inicial; la instalación ya está completa)."
  fi
}

# --------------------------------------------------------------------------- #
# Flujo principal de instalación
# --------------------------------------------------------------------------- #
# Resuelve el directorio de modelos que usará el servidor (misma lógica que
# model_management.paths.resolve_server_models_dir): MAGENTA_MODELS_DIR -> XDG
# administrado -> ubicación heredada <repo>/models -> XDG por defecto. Así el
# instalador descarga exactamente donde el servidor buscará, y reutiliza pesos
# existentes sin duplicarlos entre SERVER y FULL.
resolve_models_dir() {
  PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" run_py <<'PY' || printf '%s/models' "$ROOT"
import sys
from model_management.paths import resolve_server_models_dir
print(resolve_server_models_dir())
PY
}

# Registra la ubicación heredada del checkout (si contiene los recursos
# requeridos) en la configuración persistente, para que el servidor instalado y
# la CLI sigan resolviendo el mismo directorio sin depender de `__file__`.
# Nunca sobrescribe una configuración existente del usuario ni copia los pesos.
register_legacy_models() {
  PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" run_py <<'PY' || true
from model_management import paths
paths.register_legacy_models_if_appropriate()
PY
}

# Descarga los modelos (mrt3_base) al directorio resuelto. Muestra el plan
# (información previa: destino, espacio, recursos pendientes) y delega la
# confirmación/licencia en `models.sh download`.
install_models() {
  local yes="$1" dir
  dir="$(resolve_models_dir)"
  say ""
  step "Descarga de modelos (mrt3_base)"
  "$ROOT/scripts/models.sh" --models-dir "$dir" plan mrt3_base || true
  local -a args=(download mrt3_base)
  [ "$yes" = "1" ] && args+=(--yes)
  "$ROOT/scripts/models.sh" --models-dir "$dir" "${args[@]}"
}

# Oferta interactiva de descarga tras instalar SERVER/FULL (sin --yes ni
# --with-models). No cambia el comportamiento automatizado anterior.
offer_models() {
  say ""
  say "Podés descargar los pesos (mrt3_base, ~11 GB) para habilitar la generación."
  "$ROOT/scripts/models.sh" --models-dir "$(resolve_models_dir)" plan mrt3_base || true
  printf '¿Descargar los modelos ahora? [s/N] '
  read -r ans
  case "$ans" in s|S|si|sí|SI|Sí|y|Y|yes) install_models 0 ;; *) say "Omitido. Usá ./scripts/models.sh download mrt3_base cuando quieras." ;; esac
}

do_install() {
  local profile="$1" dry_run="$2" yes="$3" models="${4:-}"

  if [ "$dry_run" = "1" ]; then
    preflight "$profile" 1 || exit 1
    say ""
    say "Plan de instalación (--dry-run):"
    say "  Perfil:   $profile — $(profile_description "$profile")"
    say "  Destino:  $MG_ROOT"
    say "  Espacio:  ~$(profile_space_gib "$profile") GiB (venv; sin modelos)"
    if profile_needs_engine "$profile"; then
      if [ "$models" = "with" ]; then
        say "  Modelos:  sí (mrt3_base, ~11 GB) — se descargarán tras instalar"
        "$ROOT/scripts/models.sh" --models-dir "$(resolve_models_dir)" plan mrt3_base || true
      else
        say "  Modelos:  NO incluidos (usá ./scripts/models.sh download mrt3_base)"
      fi
      say "  Motor:    $(sed -n 's/^revision = "\(.*\)"/\1/p' "$ROOT/configs/engine-manifest.toml")"
    else
      say "  Motor:    no se instala (perfil CLIENT ligero, sin GPU/CUDA)"
      say "  Modelos:  no aplica (CLIENT no usa modelos)"
    fi
    say "  uv:       ${UV_PINNED_VERSION} (mín. $UV_MIN_VERSION)"
    say "  Se crearía: el entorno virtual en una ranura nueva; sin tocar .venv existente."
    return 0
  fi

  # Confirmación salvo --yes.
  if [ "$yes" != "1" ]; then
    if [ -t 0 ]; then
      printf 'Se instalará el perfil %s (venv ~%s GiB, sin modelos). ¿Continuar? [s/N] ' "$profile" "$(profile_space_gib "$profile")"
      read -r ans
      case "$ans" in s|S|si|sí|SI|Sí|y|Y|yes) ;; *) say "Cancelado."; return 1 ;; esac
    else
      warn "no hay terminal interactiva; usá --yes para instalación no interactiva."
      return 1
    fi
  fi

  preflight "$profile" || exit 1
  ensure_owned_root
  acquire_lock

  # Cambio de perfil: informar antes de construir (y antes de confirmar, si aplica).
  if [ -L "$MG_ROOT/current" ]; then
    local cur
    cur="$(current_profile 2>/dev/null || true)"
    if [ -n "$cur" ] && [ "$cur" != "$profile" ]; then
      describe_transition "$cur" "$profile"
    fi
  fi

  # Idempotencia: "nada que hacer" solo si la ranura activa es del mismo
  # perfil, está vigente (lockfile/motor) Y supera una comprobación funcional
  # ligera. Una instalación dañada no se declara "vigente y coherente".
  if [ -L "$MG_ROOT/current" ] && [ -f "$(current_slot 2>/dev/null || true)/install.json" ]; then
    local cur_prof cur_lock want_lock cur_ver compatible=1 cur_rev want_rev cur_func=1 cur_codeid want_codeid
    cur_prof="$(current_profile 2>/dev/null || true)"
    cur_lock="$(current_field lockfile_sha256 2>/dev/null || true)"
    want_lock="$(lockfile_sha "$profile")"
    if [ "$cur_prof" = "$profile" ] && [ "$cur_lock" = "$want_lock" ]; then
      # Un cambio de SOLO código (Python/frontend/configs), aunque las dependencias
      # y el motor no cambien, debe producir una ranura nueva.
      cur_codeid="$(current_field code_identity 2>/dev/null || true)"
      want_codeid="$(code_identity)"
      [ "$cur_codeid" = "$want_codeid" ] || compatible=0
      if profile_needs_engine "$profile"; then
        cur_rev="$(current_field engine_revision 2>/dev/null || true)"
        want_rev="$(sed -n 's/^revision = "\(.*\)"/\1/p' "$ROOT/configs/engine-manifest.toml")"
        cur_engid="$(current_field engine_identity 2>/dev/null || true)"
        want_engid="$(engine_identity)"
        { [ "$cur_rev" = "$want_rev" ] && [ "$cur_engid" = "$want_engid" ]; } || compatible=0
      fi
      if [ "$compatible" = "1" ]; then
        cur_ver="$(current_field verification 2>/dev/null || true)"
        if [ "$cur_ver" != "failed" ] && slot_functional "$(current_slot 2>/dev/null)" "$profile"; then
          cur_func=0
        fi
      fi
    fi
    if [ "$cur_prof" = "$profile" ] && [ "$cur_lock" = "$want_lock" ] && [ "$compatible" = "1" ] && [ "$cur_func" = "0" ]; then
      say "Ya existe una instalación $profile vigente y coherente."
      say "Nada que hacer. Usá ./install.sh --verify para comprobarla."
      # Idempotencia de modelos: si se pidió --with-models, descargar lo que
      # falte sin reinstalar las dependencias.
      if [ "$models" = "with" ] && profile_needs_engine "$profile"; then
        install_models "$yes"
      fi
      return 0
    fi
    if [ "$cur_prof" = "$profile" ] && [ "$cur_lock" = "$want_lock" ] && [ "$compatible" = "1" ]; then
      warn "La instalación activa está dañada o incompleta (no supera la comprobación funcional); se reconstruirá en una ranura nueva."
    else
      warn "La instalación existente está desactualizada o es de otro perfil; se preparará una nueva y se activará solo tras verificarla."
    fi
  fi

  snapshot_owned_inventory
  ensure_uv
  resolve_python || err "no se encontró un intérprete Python ≥ 3.12 (con tomllib) y no se pudo obtener uno administrado por uv. Instalá Python 3.12 (p. ej. apt install python3.12) o asegurá conectividad y espacio para que uv obtenga Python 3.12."
  if profile_needs_engine "$profile"; then
    read_toml "$ROOT/configs/engine-manifest.toml" >/dev/null || err "configs/engine-manifest.toml no es un TOML válido o no se pudo leer."
    register_legacy_models
    prepare_engine
  fi
  local slot="$MG_ROOT/slots/$(new_slot_id)"
  install_deps "$slot" "$profile"
  install_code "$slot"
  verify_slot "$slot" "$profile"
  activate "$slot" "$profile"
  if [ "$profile" != "server" ]; then ensure_client_config; fi

  # Gestión de modelos (solo SERVER/FULL).
  if profile_needs_engine "$profile"; then
    case "$models" in
      with)
        install_models "$yes"
        ;;
      skip)
        say "Modelos: omisión explícita (--skip-models). Usá ./scripts/models.sh download mrt3_base cuando quieras."
        ;;
      "")
        if [ "$yes" != "1" ] && [ -t 0 ]; then
          offer_models
        else
          say "Modelos no descargados (automatizado). Usá ./scripts/models.sh download mrt3_base cuando quieras."
        fi
        ;;
    esac
  fi
}

# --------------------------------------------------------------------------- #
# Verificación, reparación, estado y rollback
# --------------------------------------------------------------------------- #
do_verify() {
  local profile="$1" slot cur target
  if ! slot="$(current_slot 2>/dev/null)"; then
    err "no hay instalación administrada que verificar (usá ./install.sh --server/--client/--full)."
  fi
  cur="$(current_profile 2>/dev/null || true)"
  if [ -n "$profile" ] && [ -n "$cur" ] && [ "$cur" != "$profile" ]; then
    err "la instalación activa es de perfil $cur, no $profile. Verificala con ./install.sh --verify."
  fi
  target="${profile:-$cur}"
  [ -n "$target" ] || err "no se pudo determinar el perfil de la instalación activa."
  step "Verificando la instalación activa (perfil $target)"
  # En un subshell para que un fallo (err→exit) no aborte el proceso antes de
  # registrar el estado real en los metadatos.
  if ( verify_slot "$slot" "$target" ); then
    set_slot_field "$slot" verification "ok" 2>/dev/null || true
    ok "Instalación en $slot verificada (perfil $target)."
  else
    set_slot_field "$slot" verification "failed" 2>/dev/null || true
    err "la verificación falló en $slot (perfil $target). La instalación queda marcada como dañada; usá ./install.sh --$target --repair para reconstruirla."
  fi
}

# --repair reconstruye la VERSIÓN ACTIVA (código + frontend + motor +
# parches + dependencias), no la última versión instalada. Cada ranura lleva sus
# propios artefactos de reconstrucción en `app/` (copiados por install_code).
slot_app() { printf '%s/app' "$1"; }

# code_identity de un directorio `app` (como si fuera ROOT).
slot_code_identity() {
  ( ROOT="$1" code_identity )
}

# Devuelve 0 si la ranura `$1` tiene recursos de reconstrucción íntegros para el
# perfil `$2` (código + lockfile + motor/parches si aplica), coherentes con su
# identidad registrada en install.json. No se reconstruye a ciegas desde archivos
# corruptos ni se cambia de versión en silencio.
repair_source_ok() {
  local slot="$1" profile="$2" app wantcode codeid lockfile wantlock wanteng
  app="$(slot_app "$slot")"
  [ -d "$app" ] || return 1
  wantcode="$(slot_field "$slot" code_identity 2>/dev/null || true)"
  [ -n "$wantcode" ] || return 1
  codeid="$(slot_code_identity "$app" 2>/dev/null || true)"
  { [ -n "$codeid" ] && [ "$codeid" = "$wantcode" ]; } || return 1
  if [ "$profile" = "client" ]; then
    lockfile="$app/configs/requirements-client.txt"
  else
    lockfile="$app/uv.lock"
  fi
  wantlock="$(slot_field "$slot" lockfile_sha256 2>/dev/null || true)"
  { [ -n "$wantlock" ] && [ -f "$lockfile" ] && [ "$(sha256_of "$lockfile")" = "$wantlock" ]; } || return 1
  if profile_needs_engine "$profile"; then
    [ -f "$app/configs/engine-manifest.toml" ] || return 1
    [ -d "$app/patches" ] || return 1
    [ -f "$app/scripts/prepare-engine.sh" ] || return 1
    wanteng="$(slot_field "$slot" engine_identity 2>/dev/null || true)"
    { [ -n "$wanteng" ] && [ "$(sha256_of "$app/configs/engine-manifest.toml")" = "$wanteng" ]; } || return 1
  fi
  return 0
}

do_repair() {
  local profile="$1" cur slot src admin_code
  if [ ! -L "$MG_ROOT/current" ]; then
    err "no hay instalación administrada que reparar (usá ./install.sh --server/--client/--full)."
  fi
  slot="$(current_slot 2>/dev/null)" || err "no se pudo resolver la ranura activa."
  cur="$(current_profile 2>/dev/null || true)"
  if [ -n "$cur" ] && [ "$profile" != "$cur" ]; then
    err "la instalación activa es de perfil $cur, no $profile. Para cambiar de perfil usá ./install.sh --$profile."
  fi
  ensure_owned_root
  acquire_lock
  # Reconstruir desde los recursos íntegros de la ranura ACTIVA, no desde
  # el checkout/administración (que reflejan la última versión tras un rollback).
  src="$(slot_app "$slot")"
  if ! repair_source_ok "$slot" "$profile"; then
    admin_code="$(code_identity 2>/dev/null | cut -c1-12 || true)"
    failmsg "no se puede reparar la versión activa ($(basename "$slot")): sus recursos de recuperación (código/lockfile/motor/parches) no están íntegros."
    say "Se conserva el estado existente sin cambios; no se cambia de versión en silencio."
    if [ -n "$admin_code" ]; then
      say "La versión del paquete de administración disponible tiene código $admin_code."
    fi
    say "Para cambiar de versión, elegí explícitamente: ./install.sh --$profile (instala la versión actual) o ./install.sh --rollback <id>."
    exit 1
  fi
  warn "Se reconstruirá la versión activa ($(basename "$slot")) en una ranura independiente y se activará solo tras verificarla."
  ROOT="$src"
  snapshot_owned_inventory
  ensure_uv
  resolve_python || err "no se encontró un intérprete Python ≥ 3.12 (con tomllib) y no se pudo obtener uno administrado por uv. Instalá Python 3.12 o asegurá conectividad y espacio para que uv obtenga Python 3.12."
  if profile_needs_engine "$profile"; then
    read_toml "$ROOT/configs/engine-manifest.toml" >/dev/null || err "configs/engine-manifest.toml no es un TOML válido o no se pudo leer."
    prepare_engine
  fi
  local newslot="$MG_ROOT/slots/$(new_slot_id)"
  install_deps "$newslot" "$profile" repair
  install_code "$newslot"
  verify_slot "$newslot" "$profile"
  activate "$newslot" "$profile"
  if [ "$profile" != "server" ]; then ensure_client_config; fi
}

list_slot_ids_desc() {
  if [ -d "$MG_ROOT/slots" ]; then
    ls -1 "$MG_ROOT/slots" 2>/dev/null | sort -r
  fi
}

slot_size_kib() { du -sk "$1" 2>/dev/null | awk '{print $1}' || true; }

report_storage() {
  local root="$MG_ROOT" d id sz prof state marker cur total=0 n=0
  say "Almacenamiento de instalaciones (en $root):"
  cur="$(current_slot 2>/dev/null || true)"
  if [ ! -d "$root/slots" ]; then
    say "  (sin ranuras)"
  else
    for d in "$root/slots"/*/; do
      [ -d "$d" ] || continue
      id="$(basename "$d")"
      sz="$(slot_size_kib "$d")"; [ -n "$sz" ] || sz=0
      total=$((total + sz)); n=$((n + 1))
      prof="?"; state="incompleta"
      if [ -f "$d/install.json" ]; then
        prof="$(run_py "$d/install.json" <<'PY'
import json, sys
try: print(json.load(open(sys.argv[1])).get('profile', '?'))
except Exception: print('?')
PY
)"
        state="$(run_py "$d/install.json" <<'PY'
import json, sys
try: print(json.load(open(sys.argv[1])).get('status', '?'))
except Exception: print('?')
PY
)"
      fi
      marker=""
      [ "$d" = "$cur/" ] && marker="  <- activa"
      printf '  %s  %-8s  %5s MiB  [%s]%s\n' "$id" "$prof" "$((sz / 1024))" "$state" "$marker"
    done
    say "  Total: $n ranura(s), ~$((total / 1024 / 1024)) GiB."
  fi
  if [ -n "${cur:-}" ] && [ -d "$cur" ]; then
    say "  Ranura activa: ~$(( $(slot_size_kib "$cur") / 1024 / 1024 )) GiB."
  fi
  local free_kb
  free_kb="$(df -k --output=avail "$root" 2>/dev/null | tail -1 | tr -d ' ' || true)"
  [ -n "$free_kb" ] && say "  Espacio libre en el volumen: ~$((free_kb / 1024 / 1024)) GiB."
  say "  Los pesos del modelo NO están incluidos (se gestionan con magenta-models)."
  # Detección de ranuras incompletas (nunca se eliminan automáticamente).
  local incomplete=0
  for d in "$root/slots"/*/; do
    [ -d "$d" ] || continue
    if ! slot_is_active "$d"; then
      incomplete=$((incomplete + 1))
    fi
  done
  if [ "$incomplete" -gt 0 ]; then
    warn "$incomplete ranura(s) incompleta(s) detectada(s) (sin entorno o sin metadatos). No se eliminan automáticamente."
  fi
}

do_status() {
  local slot cur_lock want_lock compatible=1
  if [ -L "$MG_ROOT/current" ] && [ -f "$(current_slot 2>/dev/null || true)/install.json" ]; then
    slot="$(current_slot 2>/dev/null || true)"
    say "Instalación activa:"
    run_py "$slot/install.json" <<'PY' || say "  (no se pudo leer la metadata)"
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  Perfil:        {d.get('profile','?')}")
print(f"  Ranura:        {d.get('id','?')}")
print(f"  Instalada:     {d.get('installed_at','?')}")
print(f"  Instalador:    {d.get('installer_version','?')} (proyecto {d.get('project_version','?')})")
print(f"  Python:        {d.get('python','?')}")
print(f"  uv:            {d.get('uv_version','?')}")
print(f"  Revisión:      {d.get('project_revision','?')}")
print(f"  Lockfile:      {(d.get('lockfile_sha256','') or '?')[:12]}…")
print(f"  Motor:         {d.get('engine_revision','') or '(sin motor)'} ({d.get('engine_version','') or '—'})")
print(f"  Verificación:  {d.get('verification','?')}")
print(f"  Estado:        {d.get('status','?')}")
PY
    # Estado real: interpreta status+verification sin re-importar nada.
    local ver state
    ver="$(current_field verification 2>/dev/null || true)"
    state="$(current_field status 2>/dev/null || true)"
    case "$state:$ver" in
      active:ok)      say "  Estado real: instalación vigente y verificada (funcional)." ;;
      active:failed)  warn "  Estado real: instalación dañada (la última verificación falló). Usá ./install.sh --$(current_profile 2>/dev/null || printf 'client') --repair." ;;
      active:pending) say "  Estado real: instalación activa pendiente de verificación." ;;
      preparing:*)    say "  Estado real: instalación incompleta (preparación no finalizada)." ;;
      *)              say "  Estado real: instalación presente (estado $state, verificación $ver)." ;;
    esac
    # Compatibilidad dinámica con el código actual.
    local cur_prof cur_codeid want_codeid
    cur_prof="$(current_profile 2>/dev/null || true)"
    cur_lock="$(current_field lockfile_sha256 2>/dev/null || true)"
    want_lock="$(lockfile_sha "$cur_prof")"
    [ "$cur_lock" = "$want_lock" ] || compatible=0
    cur_codeid="$(current_field code_identity 2>/dev/null || true)"
    want_codeid="$(code_identity)"
    [ "$cur_codeid" = "$want_codeid" ] || compatible=0
    if profile_needs_engine "$cur_prof"; then
      local cur_rev want_rev cur_engid want_engid
      cur_rev="$(current_field engine_revision 2>/dev/null || true)"
      want_rev="$(sed -n 's/^revision = "\(.*\)"/\1/p' "$ROOT/configs/engine-manifest.toml" 2>/dev/null || true)"
      cur_engid="$(current_field engine_identity 2>/dev/null || true)"
      want_engid="$(engine_identity)"
      { [ "$cur_rev" = "$want_rev" ] && [ "$cur_engid" = "$want_engid" ]; } || compatible=0
    fi
    if [ "$compatible" = "1" ]; then
      say "  Compatibilidad: compatible con el código actual."
    else
      warn "  Compatibilidad: DIFIERE del código actual (cambió el lockfile, el motor o el código). Considerá reinstalar o reparar."
    fi
  else
    say "No hay instalación administrada activa en $MG_ROOT."
  fi
  echo
  report_storage
  report_legacy_resources
}

# Avisos de recursos heredados detectados en ubicaciones conocidas
# (checkout). No migra, no copia ni crea directorios; solo informa y ofrece el
# comando de diagnóstico/migración correspondiente.
report_legacy_resources() {
  local legacy_rec="$ROOT/recordings" legacy_magenta="$ROOT/.magenta" legacy_models="$ROOT/models"
  local xdg_rec reg
  # Biblioteca heredada sin migrar.
  if [ -d "$legacy_rec" ] && [ -n "$(find "$legacy_rec" -mindepth 1 -print -quit 2>/dev/null)" ]; then
    xdg_rec="$(xdg_recordings_dir)"
    if [ -z "$(find "$xdg_rec" -type f -print -quit 2>/dev/null)" ]; then
      warn "Se detectó una biblioteca heredada en $legacy_rec que no está migrada a $xdg_rec. No se migra automáticamente."
      say "  Para revisar el plan: ./install.sh --migration-status  ·  Para migrar: ./install.sh --migrate-data"
    fi
  fi
  # Instalación .magenta antigua (formato anterior).
  if [ -e "$legacy_magenta" ]; then
    warn "Se detectó una instalación antigua en $legacy_magenta (formato anterior). No es la instalación administrada actual y no se migra automáticamente."
    say "  La instalación administrada vive en $MG_ROOT; revisá $legacy_magenta manualmente si querés retirarla."
  fi
  # Modelos heredados sin registrar (se registran automáticamente al instalar).
  if [ -d "$legacy_models" ] && [ -n "$(find "$legacy_models" -mindepth 1 -print -quit 2>/dev/null)" ]; then
    reg="$(PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" run_py <<'PY' 2>/dev/null || true
from model_management import paths
p = paths.read_persistent_models_dir()
print(p if p else '')
PY
)"
    if [ -z "$reg" ]; then
      warn "Se detectaron modelos en $legacy_models sin registrar. No se copian ni registran automáticamente."
      say "  Para registrarlos sin copiar: ./scripts/models.sh import mrt3_base $legacy_models"
    fi
  fi
}

# Lista las versiones instaladas (ranuras) con identidad, perfil, fecha, estado
# funcional y la indicación de la versión activa.
do_list_versions() {
  local cur d id prof created code_id eng_id state marker
  local short_v
  short_v() { local v="$1"; if [ "${#v}" -gt 12 ]; then printf '%s…' "${v:0:12}"; else printf '%s' "$v"; fi; }
  cur="$(current_slot 2>/dev/null || true)"
  if [ ! -d "$MG_ROOT/slots" ]; then
    say "No hay versiones instaladas en $MG_ROOT/slots."
    return 0
  fi
  say "Versiones instaladas (de más reciente a más antigua):"
  for id in $(list_slot_ids_desc); do
    d="$MG_ROOT/slots/$id"
    [ -d "$d" ] || continue
    prof="?"; created="?"; code_id="?"; eng_id="—"; state="incompleta"
    if [ -f "$d/install.json" ]; then
      prof="$(slot_field "$d" profile 2>/dev/null || printf '?')"
      created="$(slot_field "$d" installed_at 2>/dev/null || printf '?')"
      code_id="$(slot_field "$d" code_identity 2>/dev/null || printf '?')"
      if profile_needs_engine "$prof"; then
        eng_id="$(slot_field "$d" engine_identity 2>/dev/null || printf '—')"
      fi
      state="$(slot_field "$d" status 2>/dev/null || printf '?')"
      if slot_is_active "$d"; then
        if slot_functional "$d" "$prof" 2>/dev/null; then
          state="activa (funcional)"
        else
          state="activa (no funcional)"
        fi
      fi
    fi
    marker=""
    [ "$d" = "$cur" ] && marker="  <- activa"
    printf '  %s\n' "$id"
    printf '      perfil=%s  creada=%s\n' "$prof" "$created"
    printf '      código=%s  motor=%s  estado=%s%s\n' \
      "$(short_v "$code_id")" "$(short_v "$eng_id")" "$state" "$marker"
  done
}

do_rollback() {
  local yes="$1" requested_id="${2:-}" slot cand found="" tpath tprof
  if ! slot="$(current_slot 2>/dev/null)"; then
    err "no hay instalación activa que restaurar (usá ./install.sh --rollback o magenta-install --rollback)."
  fi

  if [ -n "$requested_id" ]; then
    # Selección explícita por identificador. Nunca se activa una ranura
    # incompleta, inválida, ajena o dañada.
    tpath="$MG_ROOT/slots/$requested_id"
    if [ ! -d "$tpath" ] || [ -L "$tpath" ]; then
      err "no existe la versión '$requested_id'. Usá --list-versions para ver las disponibles."
    fi
    if [ "$requested_id" = "$(basename "$slot")" ]; then
      err "la versión '$requested_id' ya es la activa."
    fi
    slot_is_active "$tpath" \
      || err "la versión '$requested_id' está incompleta, es inválida o no pertenece a esta instalación; no se activa."
    tprof="$(slot_field "$tpath" profile 2>/dev/null)" \
      || err "no se pudo leer el perfil de la versión '$requested_id'."
    if ! slot_functional "$tpath" "$tprof"; then
      err "la versión '$requested_id' no superó la comprobación funcional (dependencias dañadas o incompletas); no se activa."
    fi
    found="$requested_id"
  else
    # Selección automática (compatibilidad con `--rollback` sin identificador):
    # la ranura más reciente distinta de la activa que sea válida.
    for cand in $(list_slot_ids_desc); do
      [ "$cand" = "$(basename "$slot")" ] && continue
      tpath="$MG_ROOT/slots/$cand"
      slot_is_active "$tpath" || continue
      tprof="$(slot_field "$tpath" profile 2>/dev/null)" || continue
      [ -n "$tprof" ] || continue
      if ! slot_functional "$tpath" "$tprof"; then
        warn "la ranura $cand no superó la comprobación funcional; se descarta."
        continue
      fi
      found="$cand"
      break
    done
    if [ -z "$found" ]; then
      err "no hay una ranura anterior válida que restaurar (solo existe la activa, o las alternativas están incompletas o dañadas). Se conserva la instalación actual sin cambios."
    fi
    tpath="$MG_ROOT/slots/$found"
  fi

  say "Se restaurará la versión: $found (perfil $tprof)."

  # Servicios activos que podrían verse afectados.
  if pgrep -f 'server\.app' >/dev/null 2>&1; then
    warn "hay un servidor en ejecución que podría verse afectado por la restauración. Detenelo antes (./scripts/stop.sh)."
  fi

  # Confirmación salvo --yes.
  if [ "$yes" != "1" ]; then
    if [ -t 0 ]; then
      printf '¿Restaurar la versión %s? [s/N] ' "$found"
      read -r ans
      case "$ans" in s|S|si|sí|SI|Sí|y|Y|yes) ;; *) say "Cancelado."; return 1 ;; esac
    else
      warn "no hay terminal interactiva; usá --rollback --yes para confirmar."
      return 1
    fi
  fi

  acquire_lock
  # Re-verificación funcional justo antes de activar (bajo lock, sin ventana TOCTOU).
  slot_functional "$tpath" "$tprof" \
    || err "la versión $found ya no supera la comprobación funcional; no se restaura (la instalación actual se conserva)."

  # Activación atómica (el destino anunciado es exactamente el destino activado).
  ln -sfn "$tpath" "$MG_ROOT/current"
  ok "Restaurada la versión: $found (perfil $tprof)."
}

# --------------------------------------------------------------------------- #
# Migración de datos heredados
# --------------------------------------------------------------------------- #
legacy_recordings_dir() { printf '%s/recordings' "$ROOT"; }

xdg_recordings_dir() {
  if [ -n "${MAGENTA_RECORDINGS_DIR:-}" ]; then
    printf '%s' "$MAGENTA_RECORDINGS_DIR"
  else
    printf '%s/magenta-linux/recordings' "$(xdg_data_home)"
  fi
}

# Inventario/plan de migración de la biblioteca heredada (recordings) a XDG.
# No modifica nada; imprime JSON estable para `--migration-status`/`--dry-run`.
migration_plan() {
  run_py_stderr "$(legacy_recordings_dir)" "$(xdg_recordings_dir)" <<'PY'
import hashlib, json, os, shutil, sys
from pathlib import Path
origin = Path(sys.argv[1])
dest = Path(sys.argv[2])

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

def existing_ancestor(p):
    # Subir hasta el primer ancestro existente (el destino puede no existir
    # todavía, p. ej. en la primera consulta de un usuario sin XDG).
    p = Path(p)
    while not p.exists() and p != p.parent:
        p = p.parent
    return p

plan = {"origin": str(origin), "destination": str(dest),
        "to_copy": [], "skipped": [], "conflicts": [], "total_bytes": 0}
if not origin.is_dir():
    plan["exists"] = False
    print(json.dumps(plan, ensure_ascii=False, sort_keys=True)); sys.exit(0)
plan["exists"] = True

# Rechazar equivalencias y anidamientos (incluidos los introducidos por
# enlaces simbólicos) antes de copiar nada.
o = origin.resolve()
d = dest.resolve()
if o == d:
    print("ERROR: el origen y el destino de la migración son el mismo directorio.", file=sys.stderr); sys.exit(1)
try:
    d.relative_to(o)
    print("ERROR: el destino de la migración está dentro del origen; se rechaza para evitar recursión.", file=sys.stderr); sys.exit(1)
except ValueError:
    pass
try:
    o.relative_to(d)
    print("ERROR: el origen de la migración está dentro del destino; se rechaza.", file=sys.stderr); sys.exit(1)
except ValueError:
    pass

origin_files = {}
origin_links = []
for src in sorted(origin.rglob('*')):
    rel = src.relative_to(origin)
    if src.is_symlink():
        # Política conservadora — los enlaces del origen se excluyen con
        # diagnóstico; nunca se siguen hacia recursos externos.
        plan["conflicts"].append({"path": str(rel), "reason": "enlace simbólico en el origen (no se sigue)"})
        origin_links.append(str(rel))
        continue
    if src.is_dir():
        continue
    sh = sha(src)
    origin_files[str(rel)] = sh
    dst = dest / rel
    if dst.is_symlink():
        plan["conflicts"].append({"path": str(rel), "reason": "destino es enlace simbólico"})
        continue
    if dst.exists():
        if dst.is_file() and dst.stat().st_size == src.stat().st_size and sha(dst) == sh:
            plan["skipped"].append(str(rel))
        else:
            plan["conflicts"].append({"path": str(rel), "reason": "destino distinto existente"})
        continue
    plan["to_copy"].append({"path": str(rel), "size": src.stat().st_size, "sha256": sh})
    plan["total_bytes"] += src.stat().st_size
# Manifiesto completo del origen (para revalidar al final que no cambió durante
# la copia).
plan["origin_files"] = origin_files
plan["origin_links"] = sorted(origin_links)
plan["free_bytes"] = shutil.disk_usage(existing_ancestor(dest)).free
plan["sufficient_space"] = plan["total_bytes"] <= plan["free_bytes"]
print(json.dumps(plan, ensure_ascii=False, sort_keys=True))
PY
}

do_migration_status() {
  local plan planfile
  plan="$(migration_plan)" || exit 1
  # El plan se pasa por ARCHIVO (nunca por argv), para bibliotecas grandes.
  planfile="$(mktemp "${TMPDIR:-/tmp}/magenta-migration-status.XXXXXX")"
  printf '%s' "$plan" > "$planfile"
  run_py_stderr "$planfile" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
print("Estado de migración de datos heredados (recordings):")
print(f"  Origen:      {p['origin']}")
print(f"  Destino:     {p['destination']}")
if not p.get("exists"):
    print("  No hay biblioteca heredada (recordings/ del repositorio). Nada que migrar.")
    sys.exit(0)
print(f"  Por migrar:  {len(p['to_copy'])} archivo(s), {p['total_bytes']/ (1024**2):.1f} MiB")
print(f"  Ya migrados: {len(p['skipped'])} archivo(s)")
print(f"  Conflictos:  {len(p['conflicts'])}")
for c in p['conflicts']:
    print(f"    [conflicto] {c['path']} ({c['reason']})")
print(f"  Espacio:     necesario {p['total_bytes']/ (1024**2):.1f} MiB, libre {p['free_bytes']/ (1024**2):.1f} MiB")
if p['to_copy']:
    print("  Para migrar: ./install.sh --migrate-data")
PY
  rm -f "$planfile"
}

# Copia verificada y conservadora de la biblioteca heredada a XDG. El origen se
# conserva intacto; no se sobrescriben archivos distintos ni se siguen enlaces.
do_migrate_data() {
  local dry_run="$1"
  local plan planfile lockfile
  # --dry-run no debe crear el directorio de migración ni el lockfile
  # (efectos persistentes). El lock solo se adquiere en la migración real.
  if [ "$dry_run" != "1" ]; then
    lockfile="$(xdg_recordings_dir)/.migration.lock"
    mkdir -p "$(dirname "$lockfile")" 2>/dev/null \
      || { err "no se pudo crear el directorio de migración $(dirname "$lockfile")."; }
    # No silenciar stderr del `exec` (los diagnósticos deben ser visibles).
    exec 9>"$lockfile" || err "no se pudo abrir el lock de migración $lockfile (¿permisos?)."
    if ! flock -n 9; then
      err "ya hay una migración en curso sobre $(xdg_recordings_dir). Esperá a que termine y reintentá."
    fi
  fi
  plan="$(migration_plan)" || exit 1
  # El plan se pasa por ARCHIVO (nunca por argv), para bibliotecas grandes.
  planfile="$(mktemp "${TMPDIR:-/tmp}/magenta-migration-plan.XXXXXX")"
  printf '%s' "$plan" > "$planfile"
  run_py_stderr "$planfile" "$dry_run" <<'PY'
import hashlib, json, os, shutil, sys
from pathlib import Path
p = json.load(open(sys.argv[1])); dry = sys.argv[2] == "1"
origin = Path(p["origin"]); dest = Path(p["destination"])
if not p.get("exists"):
    print("No hay biblioteca heredada que migrar."); sys.exit(0)
if not p["to_copy"] and not p["conflicts"]:
    print("Nada que migrar (biblioteca ya migrada o sin archivos pendientes)."); sys.exit(0)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()

if dry:
    print(f"[dry-run] se migrarían {len(p['to_copy'])} archivo(s) de {origin} a {dest}.")
    print(f"  Conflictos (no se migran): {len(p['conflicts'])}")
    for c in p["conflicts"]:
        print(f"    [conflicto] {c['path']} ({c['reason']})")
    sys.exit(0)

if p["to_copy"] and not p["sufficient_space"]:
    print("ERROR: espacio insuficiente para la migración.", file=sys.stderr); sys.exit(1)

copied = 0
for entry in p["to_copy"]:
    src = origin / entry["path"]; dst = dest / entry["path"]
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"ERROR: no se pudo crear el directorio de destino para {entry['path']}: {e}", file=sys.stderr); sys.exit(1)
    # Preparación temporal + verificación: nunca un parcial visible como completo.
    tmp = dst.with_name(dst.name + ".migrating")
    try:
        shutil.copy2(src, tmp)
    except OSError as e:
        try: tmp.unlink(missing_ok=True)
        except OSError: pass
        print(f"ERROR: falló la copia de {entry['path']}: {e}", file=sys.stderr); sys.exit(1)
    if sha(tmp) != entry["sha256"]:
        try: tmp.unlink(missing_ok=True)
        except OSError: pass
        print(f"ERROR: la verificación SHA-256 falló al copiar {entry['path']} (el archivo cambió durante la copia o la copia quedó corrupta).", file=sys.stderr); sys.exit(1)
    # publicar sin sobrescritura accidental. `os.link` falla atómicamente
    # si el destino fue creado/modificado después de planificar (escritor concurrente).
    try:
        os.link(tmp, dst)
    except FileExistsError:
        try: tmp.unlink(missing_ok=True)
        except OSError: pass
        print(f"ERROR: el destino {entry['path']} fue creado o modificado por otro proceso durante la migración; se conserva y no se sobrescribe.", file=sys.stderr); sys.exit(1)
    except OSError as e:
        try: tmp.unlink(missing_ok=True)
        except OSError: pass
        print(f"ERROR: no se pudo publicar {entry['path']}: {e}", file=sys.stderr); sys.exit(1)
    try: tmp.unlink(missing_ok=True)
    except OSError: pass
    copied += 1

# revalidar el inventario completo del origen. Si cambió durante la
# copia (archivos nuevos/eliminados/modificados), no se declara éxito.
files = {}; links = []
for src in origin.rglob('*'):
    rel = str(src.relative_to(origin))
    if src.is_symlink():
        links.append(rel); continue
    if src.is_dir():
        continue
    files[rel] = sha(src)
if files != p["origin_files"] or sorted(links) != p["origin_links"]:
    print("ERROR: el origen cambió durante la migración; la biblioteca migrada podría ser incoherente. No se declara éxito y el origen se conserva.", file=sys.stderr); sys.exit(1)

print(f"Migración completada: {copied} archivo(s) copiado(s) a {dest}.")
print(f"  Omitidos (ya presentes): {len(p['skipped'])}; conflictos: {len(p['conflicts'])}.")
for c in p["conflicts"]:
    print(f"    [conflicto] {c['path']} ({c['reason']})")
if p["conflicts"]:
    print("  Resolvé los conflictos manualmente antes de retirar el origen.", file=sys.stderr)
    sys.exit(1)
print("  El origen NO se eliminó; revisá y, cuando estés seguro, podés retirarlo manualmente.")
PY
  rm -f "$planfile"
}

# --------------------------------------------------------------------------- #
# Desinstalación (solo recursos administrados por el instalador)
# --------------------------------------------------------------------------- #
# Elimina exclusivamente lo que el instalador crea dentro de `$MG_ROOT`
# (subdirectorio dedicado y marcado). NUNCA toca: pesos de modelos, grabaciones,
# proyectos, configuración XDG, credenciales, `.venv` de desarrollo, `vendor/`,
# archivos ajenos ni directorios compartidos. La propiedad se demuestra con el
# marcador de la raíz y, dentro de `slots/`, con `install.json` válido de
# Pulso. Sin marcador válido no se elimina nada (conservadurismo).
#
# - `--dry-run`: muestra el plan sin eliminar nada (mismo cálculo que la real).
# - Confirmación explícita salvo `--yes`.
# - No sigue enlaces simbólicos hacia directorios externos al eliminar.
do_uninstall() {
  local dry_run="$1" yes="$2" d prof state id sz n=0 total=0 failures=0
  local removed_slots=0 removed_other=0

  if [ ! -e "$MG_ROOT" ] && [ ! -L "$MG_ROOT" ]; then
    say "No hay instalación administrada que desinstalar en $MG_ROOT."
    say "  Nota: nada fuera de $MG_ROOT fue tocado (datos, configuración, modelos y archivos ajenos permanecen intactos)."
    return 0
  fi

  # Puerta de propiedad: sin marcador válido no se elimina nada.
  if ! owner_marker_valid; then
    err "no se puede demostrar que $MG_ROOT pertenezca a Pulso (falta el marcador de propiedad o es inválido). Por seguridad no se eliminará nada. Si es una instalación anterior, revisala manualmente."
  fi

  # Servidor en uso.
  if pgrep -f 'server\.app' >/dev/null 2>&1; then
    warn "hay un servidor de Magenta en ejecución; detenelo antes (./scripts/stop.sh) para no dejarlo sin entorno."
  fi

  step "Plan de desinstalación (solo recursos administrados en $MG_ROOT)"

  # Ranuras administradas (entornos virtuales aislados). Solo se cuentan/eliminan
  # directorios reales con install.json válido de Pulso; los enlaces se
  # informan (se elimina el enlace, no su destino) y lo ajeno se conserva.
  if [ -d "$MG_ROOT/slots" ]; then
    for d in "$MG_ROOT/slots"/*; do
      [ -e "$d" ] || continue
      id="$(basename "$d")"; prof="?"; state="?"
      if [ -L "$d" ]; then
        say "  ranura (ENLACE, no se sigue): $id"
        continue
      fi
      [ -d "$d" ] || continue
      if ! slot_owned "$d"; then
        say "  entrada NO administrada (sin install.json válido; se conservará): $id"
        continue
      fi
      prof="$(slot_field "$d" profile 2>/dev/null || printf '?')"
      state="$(slot_field "$d" status 2>/dev/null || printf '?')"
      sz="$(slot_size_kib "$d")"; [ -n "$sz" ] || sz=0
      n=$((n + 1)); total=$((total + sz))
      say "  ranura $id  [$prof]  $((sz / 1024)) MiB  [$state]"
    done
  fi
  [ -L "$MG_ROOT/current" ] && say "  enlace de activación: current"
  [ -d "$MG_ROOT/admin" ] && say "  administración independiente: admin/ (magenta-install)"
  [ -e "$MG_ROOT/tools" ] && say "  herramientas locales (uv): tools/"
  [ -e "$MG_ROOT/tmp" ] && say "  temporales: tmp/"
  [ -e "$MG_ROOT/cache" ] && say "  caché de uv: cache/"
  [ -e "$MG_ROOT/cache-repair" ] && say "  caché de reparación: cache-repair/"
  [ -f "$MG_ROOT/.install.lock" ] && say "  lock de instalación: .install.lock"

  say ""
  say "Se conservan SIEMPRE (viven fuera de $MG_ROOT):"
  say "  - pesos de modelos (compartidos) y su configuración;"
  say "  - grabaciones y proyectos;"
  say "  - configuración XDG (incluido client.toml) y credenciales;"
  say "  - entornos de desarrollo (.venv) y vendor/;"
  say "  - Python administrado por uv (fuera de $MG_ROOT) y cachés globales de uv;"
  say "  - archivos originales y recursos externos no administrados."

  if [ "$dry_run" = "1" ]; then
    say ""
    say "--dry-run: no se eliminó ningún archivo."
    return 0
  fi

  # Confirmación explícita salvo --yes.
  if [ "$yes" != "1" ]; then
    if [ -t 0 ]; then
      printf '¿Eliminar únicamente los recursos administrados listados? [s/N] '
      read -r ans
      case "$ans" in s|S|si|sí|SI|Sí|y|Y|yes) ;; *) say "Cancelado."; return 1 ;; esac
    else
      warn "no hay terminal interactiva; usá --uninstall --yes para confirmar."
      return 1
    fi
  fi

  acquire_lock

  # 1. Enlace de activación (no se sigue el destino).
  if [ -L "$MG_ROOT/current" ]; then
    if rm -f "$MG_ROOT/current"; then removed_other=$((removed_other + 1)); else failures=$((failures + 1)); fi
  fi

  # 2. Ranuras: solo directorios reales con install.json válido; los enlaces se
  #    eliminan (el enlace, no su destino) y las entradas ajenas se conservan.
  if [ -d "$MG_ROOT/slots" ]; then
    for d in "$MG_ROOT/slots"/*; do
      [ -e "$d" ] || continue
      if [ -L "$d" ]; then
        if rm -f "$d"; then :; else failures=$((failures + 1)); fi
      elif [ -d "$d" ] && slot_owned "$d"; then
        if rm -rf "$d"; then removed_slots=$((removed_slots + 1)); else failures=$((failures + 1)); fi
      fi
    done
    rmdir "$MG_ROOT/slots" 2>/dev/null || true
  fi

  # 3. Administración independiente (magenta-install): creada por completo por el
  #    instalador (se recrea en cada instalación/reparación); se demuestra con su
  #    marcador propio. No contiene archivos del usuario.
  if [ -L "$MG_ROOT/admin" ]; then
    rm -f "$MG_ROOT/admin" || failures=$((failures + 1))
  elif [ -d "$MG_ROOT/admin" ] && [ -f "$MG_ROOT/admin/.magenta-code-identity" ]; then
    if rm -rf "$MG_ROOT/admin"; then :; else failures=$((failures + 1)); fi
  fi

  # 4. Herramientas, temporales y caché de uv: solo lo registrado como creado
  #    por el instalador (manifiesto .owned.json). Los enlaces simbólicos se
  #    eliminan (el enlace, no su destino) y el contenido ajeno se conserva.
  for sub in tools tmp cache cache-repair; do
    if [ -L "$MG_ROOT/$sub" ]; then
      rm -f "$MG_ROOT/$sub" || failures=$((failures + 1))
    fi
  done
  remove_owned_assets || failures=$((failures + 1))
  rm -f "$MG_ROOT/.install.lock"

  # 4. Marcador de propiedad (último) y la raíz si quedó vacía. El marcador se
  #    conserva si hubo fallos o si queda contenido ajeno: no bloquear una
  #    reinstalación ni impedir reintentar la desinstalación.
  if [ "$failures" -eq 0 ]; then
    if [ -z "$(find "$MG_ROOT" -mindepth 1 -maxdepth 1 ! -name '.owner.json' ! -name '.owned.json' -print -quit 2>/dev/null)" ]; then
      rm -f "$MG_ROOT/.owner.json" || failures=$((failures + 1))
      rm -f "$MG_ROOT/.owned.json" 2>/dev/null || true
      rmdir "$MG_ROOT" 2>/dev/null || true
    else
      warn "se conserva el marcador de propiedad porque queda contenido no administrado en $MG_ROOT (no se elimina para permitir reintentar o reinstalar)."
    fi
  fi

  # 4b. Lanzadores administrados (solo los que demuestran ser propios).
  remove_launchers "$(launcher_bindir)"

  # 5. Informe transparente: distingue desinstalación completa,
  #    componentes retirados con residuos ajenos conservados, o incompleta.
  local marker_kept=0 residues=0
  [ -f "$MG_ROOT/.owner.json" ] && marker_kept=1
  if [ -d "$MG_ROOT" ] && [ -n "$(find "$MG_ROOT" -mindepth 1 ! -name '.owner.json' ! -name '.owned.json' -print -quit 2>/dev/null)" ]; then
    residues=1
  fi
  say ""
  say "Resumen de la desinstalación:"
  say "  Eliminados de $MG_ROOT: $removed_slots ranura(s) administrada(s) (~$((total / 1024 / 1024)) GiB), enlace current, administración independiente (admin/), contenido administrado de tools/, tmp/, cache/ (uv), cache-repair/, lock, lanzadores administrados y (si la raíz quedó vacía) el marcador de propiedad."
  say "  Conservados (no administrados por el instalador):"
  say "    - pesos/modelos y su configuración (MAGENTA_MODELS_DIR / XDG / <repo>/models);"
  say "    - grabaciones y proyectos;"
  say "    - configuración XDG, incluido client.toml (no se elimina);"
  say "    - credenciales;"
  say "    - vendor/ del repositorio (no se elimina);"
  say "    - Python administrado por uv (fuera de $MG_ROOT) y cachés globales de uv;"
  say "    - cualquier archivo ajeno colocado dentro de $MG_ROOT (se conservó)."
  say "  Recursos que requieren intervención manual si querés liberarlos (el instalador no los toca): vendor/, el Python de uv y la configuración XDG."
  if [ "$failures" -gt 0 ]; then
    say "  Resultado: desinstalación INCOMPLETA por error."
    warn "hubo $failures error(es) al eliminar: algunos recursos administrados permanecen. Revisá los permisos y repetí la desinstalación."
    exit 1
  fi
  if [ "$residues" = "1" ]; then
    say "  Resultado: componentes del programa retirados; se conservan residuos AJENOS dentro de $MG_ROOT."
    if [ "$marker_kept" = "1" ]; then
      say "    El marcador de propiedad se conserva (permite reintentar o reinstalar)."
    fi
    say "    Para liberar los residuos ajenos, revisalos manualmente en $MG_ROOT."
    return 0
  fi
  say "  Resultado: desinstalación COMPLETA (raíz administrada retirada)."
  ok "Desinstalación completada: se eliminaron $removed_slots ranura(s) administradas (~$((total / 1024 / 1024)) GiB)."
}
