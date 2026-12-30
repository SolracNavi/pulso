#!/usr/bin/env bash
# lib-process.sh — registro y parada LOCAL y CONFINADA de los procesos
# administrados (servidor y cliente de audio). Corrige Ninguna
# operación de parada usa patrones globales (pkill/pgrep) que puedan alcanzar
# procesos ajenos a la instalación que lo invoca.
#
# Principios:
#   - Un proceso solo se detiene si está registrado por ESTA instalación en un
#     archivo PID dentro de `XDG_RUNTIME_DIR` (identidad de instalación).
#   - El registro guarda PID + `starttime` (identidad de inicio, contra la
#     reutilización del PID) + el módulo esperado (`server.app` o
#     `client.audio_client`).
#   - La parada verifica que el PID siga vivo, que su `starttime` coincida y que
#     su línea de órdenes contenga el módulo esperado. Si no puede demostrarse la
#     propiedad, NO se detiene nada y se informa.
#
# Las funciones devuelven 0/1 y son seguras de llamar bajo `set -e` dentro de un
# `if`, `&&` o `||`; no deben invocarse «desnudas» (devolver 1 abortaría).

# Raíz administrada de la instalación (idéntica a la usada por `stop.sh` y
# `resolve-python.sh`): raíz contenedora + subdirectorio `magenta-linux`.
process_install_root() {
  local xdg="${XDG_DATA_HOME:-$HOME/.local/share}"
  printf '%s/magenta-linux' "${MAGENTA_INSTALL_ROOT:-$xdg/magenta-linux/install}"
}

# Identidad corta y estable de la instalación (SHA-256 truncado de la raíz).
process_install_id() {
  printf '%s' "$(process_install_root)" | sha256sum | awk '{print substr($1,1,16)}'
}

# Directorio de registros de PID (prefiere el runtime del usuario; sin él, el
# estado del usuario; en último término /tmp).
process_runtime_dir() {
  if [ -n "${XDG_RUNTIME_DIR:-}" ] && [ -d "$XDG_RUNTIME_DIR" ]; then
    printf '%s/magenta-linux' "$XDG_RUNTIME_DIR"
  elif [ -n "${HOME:-}" ]; then
    printf '%s/.local/state/magenta-linux/run' "$HOME"
  else
    printf '/tmp/magenta-linux-%s' "$(id -u)"
  fi
}

# Archivo de PID para un tipo de proceso (`client` o `server`).
process_pidfile() {
  printf '%s/%s-%s.pid' "$(process_runtime_dir)" "$1" "$(process_install_id)"
}

# `starttime` (ticks desde el arranque) del proceso, campo 22 de /proc/<pid>/stat.
# Vacío si el proceso no existe. Distingue un PID reutilizado.
process_starttime() {
  local pid="$1" line rest
  line="$(cat "/proc/$pid/stat" 2>/dev/null)" || return 1
  rest="${line##*\)}"          # quita `pid (comm)` (comm puede llevar espacios)
  set -- $rest                 # tokens = campos 3..n; starttime es el 20.º
  printf '%s\n' "${20:-}"
}

# Registra `pid` (por defecto $$) como el proceso administrado `<tipo>`.
# Formato del archivo: PID\nSTARTTIME\nMODULO\n (rutas/módulos sin saltos de línea).
process_register() {
  local tipo="$1" modulo="$2" pid="${3:-$$}" dir pidf st
  dir="$(process_runtime_dir)"
  pidf="$(process_pidfile "$tipo")"
  mkdir -p "$dir" 2>/dev/null || return 1
  st="$(process_starttime "$pid" 2>/dev/null || true)"
  if [ -z "$st" ]; then
    return 1
  fi
  printf '%s\n%s\n%s\n' "$pid" "$st" "$modulo" > "$pidf" 2>/dev/null || return 1
}

# Devuelve (stdout) el PID administrado válido, o vacío si no puede demostrarse
# la propiedad. También limpia registros obsoletos/inválidos.
process_registered_pid() {
  local tipo="$1" modulo="$2" pidf pid rec_st rec_mod st cmd
  pidf="$(process_pidfile "$tipo")"
  [ -f "$pidf" ] || return 0
  { read -r pid; read -r rec_st; read -r rec_mod; } < "$pidf" 2>/dev/null
  case "$pid" in ''|*[!0-9]*) rm -f "$pidf" 2>/dev/null; return 0 ;; esac
  if [ ! -d "/proc/$pid" ]; then
    rm -f "$pidf" 2>/dev/null; return 0
  fi
  st="$(process_starttime "$pid" 2>/dev/null || true)"
  if [ -z "$st" ] || [ -z "$rec_st" ] || [ "$st" != "$rec_st" ]; then
    rm -f "$pidf" 2>/dev/null; return 0
  fi
  cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  case "$cmd" in
    *"$modulo"*) ;;
    *) rm -f "$pidf" 2>/dev/null; return 0 ;;
  esac
  printf '%s\n' "$pid"
}

# Detiene el proceso administrado `<tipo>` si su propiedad es demostrable.
# Devuelve 0 si se detuvo (o ya no existía), 1 si no había proceso administrado.
process_stop_registered() {
  local tipo="$1" modulo="$2" pid pidf
  pidf="$(process_pidfile "$tipo")"
  pid="$(process_registered_pid "$tipo" "$modulo")"
  if [ -z "$pid" ]; then
    rm -f "$pidf" 2>/dev/null
    return 1
  fi
  kill "$pid" 2>/dev/null || true
  rm -f "$pidf" 2>/dev/null
  return 0
}
