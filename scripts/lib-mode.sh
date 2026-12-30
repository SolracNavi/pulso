#!/usr/bin/env bash
# scripts/lib-mode.sh — separación MODO USUARIO / MODO DESARROLLO.
#
# Los scripts del checkout pueden ejecutarse en dos modos:
#   - MODO USUARIO (por defecto): si hay una instalación administrada, se delega
#     en el lanzador público (magenta-*), que ejecuta el código de la ranura
#     activa con su propio entorno. Así no se mezcla el código del checkout con
#     el entorno de una ranura (y un rollback es efectivo).
#   - MODO DESARROLLO (explícito): MAGENTA_DEV=1 ejecuta el código del checkout
#     con su propio intérprete resuelto, sin delegar.
#
# Requiere que ROOT esté definido antes de cargar esta librería. No cargar en
# scripts sin lanzador equivalente.

managed_install_base() {
  printf '%s/magenta-linux' "${MAGENTA_INSTALL_ROOT:-${XDG_DATA_HOME:-${HOME:-$ROOT}/.local/share}/magenta-linux/install}"
}

launcher_bindir() {
  if [ -n "${MAGENTA_BIN_DIR:-}" ]; then printf '%s' "$MAGENTA_BIN_DIR"
  elif [ -n "${XDG_BIN_HOME:-}" ]; then printf '%s' "$XDG_BIN_HOME"
  else printf '%s/.local/bin' "${HOME:-$ROOT}"; fi
}

# Normaliza una ruta a su forma física canónica (sin separadores finales, sin
# componentes relativos y resolviendo enlaces simbólicos), para comparar rutas
# que representan el mismo directorio con representaciones distintas:
# XDG/INSTALL_ROOT con «/» final, enlaces simbólicos, espacios o Unicode.
# `realpath -m` no exige que la ruta exista (bases aún no creadas).
normalize_path() {
  local p="${1:-}"
  [ -n "$p" ] || return 1
  if command -v realpath >/dev/null 2>&1; then
    realpath -m "$p"
  else
    ( cd -P "$p" 2>/dev/null && pwd -P ) || printf '%s' "$p"
  fi
}

# Devuelve 0 si se debe delegar al lanzador (instalación administrada presente y
# no se está ejecutando ya desde una ranura administrada), 1 en caso contrario.
should_delegate() {
  [ "${MAGENTA_DEV:-0}" = "1" ] && return 1
  # Guardián anti-recursión (defensa adicional): una vez delegado, no se
  # vuelve a delegar; una delegación accidental no puede generar una cadena
  # ilimitada de procesos o llamadas `exec`.
  [ "${MAGENTA_DELEGATED:-0}" = "1" ] && return 1
  local base root
  base="$(normalize_path "$(managed_install_base)")" || return 1
  root="$(normalize_path "$ROOT")" || return 1
  case "$root" in
    "$base"|"$base"/*) return 1 ;;  # ya dentro de la instalación
  esac
  [ -L "$(managed_install_base)/current" ] || return 1
  return 0
}

# maybe_delegate <lanzador> [args...]: delega al lanzador público si corresponde.
# Si delega, reemplaza el proceso con `exec` (no retorna) y marca la delegación
# para que el destino no vuelva a delegar (protección explícita contra recursión).
maybe_delegate() {
  local launcher="$1"; shift
  if should_delegate; then
    local dest
    dest="$(launcher_bindir)/$launcher"
    if [ -x "$dest" ]; then
      echo "==> Hay una instalación administrada; delegando en $launcher (usá MAGENTA_DEV=1 para ejecutar el código del checkout)." >&2
      export MAGENTA_DELEGATED=1
      exec "$dest" "$@"
    fi
    echo "AVISO: hay una instalación administrada; usá '$launcher' (no $(basename "$0")) para ejecutar la versión instalada." >&2
  fi
}
