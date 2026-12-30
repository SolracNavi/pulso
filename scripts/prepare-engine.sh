#!/usr/bin/env bash
# Prepara el motor externo magenta-realtime en la revisión fijada por el manifiesto.
#
# Idempotente, determinista y sin fallos silenciosos:
#  1. Lee `configs/engine-manifest.toml` (única fuente de verdad) y verifica la
#     integridad (sha256) de cada parche.
#  2. Calcula una **identidad reproducible** del motor preparado: repositorio,
#     revisión completa, versión declarada, orden de parches, sha256 de cada
#     parche y sha256 del manifiesto completo (que incluye `[patches.expected_files]`).
#  3. Obtiene la revisión exacta (nunca `main`/`master`/`latest`).
#  4. Aplica los parches en el orden declarado.
#  5. Verifica: revisión, parches aplicados, **contenido** de los archivos
#     parcheados (sha256) y ausencia de cambios inesperados en el árbol.
#  6. Registra la identidad en un marcador del motor preparado.
#  7. Preserva un motor previo funcional: prepara en staging y solo sustituye al
#     final; un fallo deja intacta la versión anterior.
#
# Ejecutarla dos veces sobre un estado ya preparado no duplica parches ni
# corrompe el motor. Un cambio efectivo de parche (o del manifiesto) provoca la
# preparación de la nueva versión. Un destino existente no reconocido (sin `.git`
# ni marcador de identidad) se conserva y se rechaza sin sobrescribir.
#
# Uso: ./scripts/prepare-engine.sh [directorio-objetivo]
#   Objetivo por defecto: $MAGENTA_ENGINE_DIR o vendor/magenta-realtime.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${MAGENTA_ENGINE_MANIFEST:-$ROOT/configs/engine-manifest.toml}"
PATCHES_DIR="${MAGENTA_PATCHES_DIR:-$ROOT/patches}"
TARGET="${1:-${MAGENTA_ENGINE_DIR:-$ROOT/vendor/magenta-realtime}}"
PY="${PYTHON:-python3}"
IDENTITY_MARKER=".magenta-engine-identity"

say() { printf '==> %s\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# Lee el manifiesto y verifica la integridad de los parches. Emite pares
# CLAVE=VALOR (sin espacios en los valores) para `eval`, incluyendo la identidad
# reproducible del motor preparado y los archivos esperados.
read_manifest() {
  "$PY" - "$MANIFEST" "$PATCHES_DIR" <<'PY'
import hashlib, sys, tomllib
from pathlib import Path
manifest = Path(sys.argv[1])
patches_dir = Path(sys.argv[2])
data = manifest.read_bytes()
m = tomllib.loads(data.decode("utf-8"))
e, p = m["engine"], m["patches"]
order = p["order"]
integrity = p["integrity"]
expected = p.get("expected_files", {})
if not order or not expected:
    raise SystemExit("ERROR: el manifiesto debe declarar [patches] con order, integrity y expected_files")
for name in order:
    patch = patches_dir / name
    if not patch.is_file():
        raise SystemExit(f"ERROR: falta el parche {patch}")
    h = hashlib.sha256(patch.read_bytes()).hexdigest()
    if h != integrity.get(name):
        raise SystemExit(f"ERROR: integridad del parche {name} no coincide (sha256 {h})")
# Identidad reproducible: el manifiesto completo (revisión + orden + hashes de
# parches + archivos esperados) determina el resultado preparado.
print(f"REPOSITORY={e['repository']}")
print(f"REVISION={e['revision']}")
print(f"DECLARED_VERSION={e['declared_version']}")
print(f"PATCHES={','.join(order)}")
print(f"MANIFEST_IDENTITY={hashlib.sha256(data).hexdigest()}")
print("EXPECTED_FILES='" + "|".join(f"{p}={h}" for p, h in expected.items()) + "'")
PY
}

# Verifica un motor preparado: revisión exacta, parches aplicados, contenido
# (sha256) de los archivos parcheados y ausencia de cambios inesperados. Ignora
# el marcador de identidad (archivo propio) y los archivos parcheados.
verify_engine() {
  local target="$1"
  "$PY" - "$target" "$MANIFEST" "$PATCHES_DIR" <<'PY'
import hashlib, subprocess, sys, tomllib
from pathlib import Path
target = Path(sys.argv[1])
manifest = Path(sys.argv[2])
patches_dir = Path(sys.argv[3])
m = tomllib.loads(manifest.read_bytes().decode("utf-8"))
rev = m["engine"]["revision"]
order = m["patches"]["order"]
expected = m["patches"]["expected_files"]

def git(*args):
    return subprocess.run(["git", "-C", str(target), *args],
                          capture_output=True, text=True)

head = git("rev-parse", "HEAD")
if head.returncode != 0 or head.stdout.strip() != rev:
    raise SystemExit(f"ERROR: revisión {head.stdout.strip()!r} != {rev!r} en {target}")
for name in order:
    r = git("apply", "--reverse", "--check", str(patches_dir / name))
    if r.returncode != 0:
        raise SystemExit(f"ERROR: el parche {name} no está aplicado en {target}")
for rel, want in expected.items():
    f = target / rel
    if not f.is_file():
        raise SystemExit(f"ERROR: falta el archivo esperado {rel} en {target}")
    got = hashlib.sha256(f.read_bytes()).hexdigest()
    if got != want:
        raise SystemExit(f"ERROR: contenido de {rel} no coincide (sha256 {got} ≠ {want})")
st = git("status", "--short")
if st.returncode != 0:
    raise SystemExit("ERROR: no se pudo consultar `git status`")
marker = ".magenta-engine-identity"
unexpected = []
for line in st.stdout.splitlines():
    line = line.rstrip("\n")
    if not line.strip():
        continue
    path = line[3:] if len(line) > 3 else line
    if path == marker:
        continue                      # marcador de identidad propio
    if path in expected:
        continue                      # archivo parcheado (modificación esperada)
    unexpected.append(line)
if unexpected:
    raise SystemExit("ERROR: modificaciones no explicadas por los parches en "
                     + str(target) + ": " + ", ".join(unexpected))
print("revisión, parches y contenido del motor: OK")
PY
}

# Aplica los parches en orden determinista sobre una copia recién obtenida.
apply_patches() {
  local target="$1"
  for p in "${PATCH_LIST[@]}"; do
    if git -C "$target" apply --check "$PATCHES_DIR/$p" 2>/dev/null; then
      say "aplicando parche $p"
      if ! git -C "$target" apply "$PATCHES_DIR/$p"; then
        fail "no se pudo aplicar el parche $p sobre la revisión $REVISION."
      fi
    else
      fail "el parche $p no aplica limpiamente sobre la revisión $REVISION (¿parche incompatible con el motor?)."
    fi
  done
}

# Prepara un motor nuevo en `stage` (directorio inexistente) y lo verifica.
prepare_stage() {
  local stage="$1"
  rm -rf "$stage"
  say "obteniendo magenta-realtime @ $REVISION"
  if ! git init -q "$stage"; then
    fail "no se pudo inicializar el directorio de staging del motor ($stage)."
  fi
  if ! git -C "$stage" remote add origin "$REPOSITORY"; then
    fail "no se pudo configurar el repositorio remoto del motor ($REPOSITORY)."
  fi
  # Comprobar el código de salida del fetch. Un fallo de obtención
  # (conectividad/repositorio/revisión/espacio) NO debe anunciarse como "el
  # parche no aplica"; la causa real debe identificarse.
  if ! git -C "$stage" fetch --depth 1 origin "$REVISION"; then
    fail "no se pudo obtener el motor ($REVISION) desde $REPOSITORY. Causas posibles: sin conectividad, repositorio no disponible, revisión inaccesible o espacio insuficiente. La versión anterior del motor se conserva."
  fi
  if ! git -C "$stage" checkout -q --detach FETCH_HEAD; then
    fail "no se pudo posicionar el motor en la revisión $REVISION (FETCH_HEAD no disponible)."
  fi
  apply_patches "$stage"
  verify_engine "$stage" || fail "la verificación del motor preparado en $stage falló."
  printf '%s\n' "$MANIFEST_IDENTITY" > "$stage/$IDENTITY_MARKER"
}

# Activa el stage recién preparado de forma controlada, preservando la versión
# anterior hasta que la nueva quede en su lugar.
activate_stage() {
  local stage="$1" backup="${TARGET}.prev.$$"
  rm -rf "$backup"
  if [ -e "$TARGET" ] || [ -L "$TARGET" ]; then
    mv "$TARGET" "$backup"
    if mv "$stage" "$TARGET"; then
      rm -rf "$backup"
    else
      mv "$backup" "$TARGET" 2>/dev/null || true
      return 1
    fi
  else
    mkdir -p "$(dirname "$TARGET")"
    mv "$stage" "$TARGET" || return 1
  fi
}

# Limpia stages huérfanos de una interrupción previa (SIGKILL no ejecuta traps).
rm -rf "${TARGET}".tmp.*

manifest_vars="$(read_manifest)" || fail "no se pudo leer o verificar $MANIFEST"
eval "$manifest_vars"
IFS=',' read -r -a PATCH_LIST <<< "$PATCHES"

if [ -e "$TARGET" ] || [ -L "$TARGET" ]; then
  if [ -n "$(ls -A "$TARGET" 2>/dev/null)" ]; then
    # Destino existente y NO vacío: solo se toca si es un motor administrado
    # reconocido (repositorio git en la revisión fijada o marcador de identidad).
    if [ -d "$TARGET/.git" ]; then
      current="$(git -C "$TARGET" rev-parse HEAD 2>/dev/null || true)"
      if [ "$current" != "$REVISION" ]; then
        fail "el directorio $TARGET es un repositorio git en la revisión $current, distinta de la esperada $REVISION; no se modifica (¿copia de otra versión del motor?). Elegí otro directorio o revisá esa copia manualmente."
      fi
      marker="$(cat "$TARGET/$IDENTITY_MARKER" 2>/dev/null || true)"
      if [ -n "$marker" ] && [ "$marker" = "$MANIFEST_IDENTITY" ]; then
        say "revisión e identidad correctas en $TARGET; verificando contenido"
        verify_engine "$TARGET" \
          || fail "la verificación del motor en $TARGET falló (¿modificación manual o contenido corrupto?). No se sobrescribe; revisá los cambios o eliminá esa copia manualmente."
        say "motor preparado en $TARGET (revisión $REVISION, versión $DECLARED_VERSION)"
        exit 0
      fi
      say "identidad distinta (cambio de parches/manifiesto) o sin marcador en $TARGET; preparando una nueva versión"
    elif [ -f "$TARGET/$IDENTITY_MARKER" ]; then
      marker="$(cat "$TARGET/$IDENTITY_MARKER" 2>/dev/null || true)"
      if [ "$marker" = "$MANIFEST_IDENTITY" ]; then
        say "identidad correcta en $TARGET"
        exit 0
      fi
      say "identidad distinta en $TARGET; preparando una nueva versión"
    else
      fail "el destino $TARGET existe, no está vacío y no es un motor magenta-rt reconocido (sin .git ni marcador de identidad). No se sobrescribe ni se anida; elegí otro directorio o revisá ese contenido."
    fi
  else
    # Destino vacío: se puede reclamar para el motor.
    rm -rf "$TARGET"
  fi
fi

# Preparación en staging + activación controlada (la versión anterior se
# conserva ante cualquier fallo durante la obtención/parcheado/verificación).
stage="${TARGET}.tmp.$$"
rm -rf "$stage"
trap 'rm -rf "$stage"' EXIT
prepare_stage "$stage" || fail "falló la preparación del motor (la versión anterior se conserva)."
activate_stage "$stage" || fail "no se pudo activar la nueva versión del motor en $TARGET (la versión anterior se conserva)."
trap - EXIT
say "motor preparado en $TARGET (revisión $REVISION, versión $DECLARED_VERSION)"
