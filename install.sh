#!/usr/bin/env bash
# Instalador público de Pulso.
#
# Instala uno de tres perfiles de forma reproducible, sin privilegios y sin tocar
# otros entornos virtuales:
#
#   SERVER  servidor de inferencia y web (requiere GPU NVIDIA para inferencia).
#   CLIENT  cliente de audio ligero (sin GPU/CUDA/motor; captura y reproducción).
#   FULL    todo en una sola máquina (servidor + cliente).
#
# Uso:
#   ./install.sh                    menú interactivo (o ayuda si no hay terminal)
#   ./install.sh --server           instala el perfil SERVER
#   ./install.sh --client           instala el perfil CLIENT (ligero)
#   ./install.sh --full             instala el perfil FULL
#   ./install.sh --server --yes     instalación no interactiva
#   ./install.sh --server --dry-run muestra el plan sin instalar
#   ./install.sh --server --with-models     instala y descarga los pesos
#   ./install.sh --server --skip-models     instala sin descargar pesos (defecto)
#   ./install.sh --verify           verifica la instalación activa
#   ./install.sh --status           muestra el estado y el almacenamiento
#   ./install.sh --repair           (con --server/--client/--full) repara
#   ./install.sh --rollback         restaura la ranura anterior
#   ./install.sh --list-versions    lista las versiones instaladas
#   ./install.sh --rollback <id>    restaura una versión concreta (por id)
#   ./install.sh --uninstall [--dry-run]   desinstala solo recursos administrados
#   ./install.sh --migration-status estado/plan de migración de datos heredados
#   ./install.sh --migrate-data [--dry-run]  migra la biblioteca heredada a XDG
#   ./install.sh --help             esta ayuda
#
# Los pesos del modelo NO se descargan durante la instalación por defecto
#; con --with-models sí se descargan tras instalar SERVER/FULL.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/install-lib.sh
. "$ROOT/scripts/install-lib.sh"

usage() {
  sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'
}

usage_error() {
  printf '%s[ERROR]%s %s\n' "$_c_err" "$_c_rst" "$*" >&2
  say "Probá ./install.sh --help para ver el uso."
  exit 2
}

print_menu() {
  cat <<'MENU'
Pulso — instalador multiperfil.

Perfiles:
  SERVER  servidor de inferencia y web. Para una computadora con GPU NVIDIA que
          hace la inferencia y sirve la web de control; no captura audio local.
  CLIENT  cliente de audio ligero. Para una computadora (sin GPU) conectada a un
          servidor: captura el instrumento y reproduce el acompañamiento.
  FULL    todo en una sola computadora (inferencia + web + captura/reproducción).
          Para una computadora con GPU e interfaz de audio conectadas.

Escenarios típicos:
  - Una computadora con GPU e instrumento conectados: instalá FULL.
  - Una computadora con GPU destinada solo a servidor: instalá SERVER.
  - Una computadora sin GPU conectada a un servidor remoto: instalá CLIENT.

Opciones:
  1. Instalación completa (FULL)
  2. Instalación de servidor (SERVER)
  3. Instalación de cliente (CLIENT)
  4. Estado de la instalación
  5. Verificar instalación
  6. Reparar instalación
  7. Restaurar instalación anterior (rollback)
  8. Salir

Elegí una opción [1-8]:
MENU
}

interactive_menu() {
  # Sin terminal disponible: no quedarse esperando entrada.
  if [ ! -t 0 ]; then
    cat <<'WELCOME'
Pulso — instalador multiperfil.

Sin argumentos y sin una terminal interactiva no se puede mostrar el menú. Usá:

  ./install.sh --server | --client | --full [--yes | --dry-run]
  ./install.sh --verify | --status | --rollback | --list-versions
  ./install.sh --uninstall [--dry-run]
  ./install.sh --help

Perfiles:
  SERVER  inferencia + web (GPU NVIDIA).     CLIENT  audio ligero (sin GPU).
  FULL    servidor + cliente en una máquina.
WELCOME
    exit 0
  fi

  print_menu
  read -r choice
  case "$choice" in
    1) do_install full 0 0 ;;
    2) do_install server 0 0 ;;
    3) do_install client 0 0 ;;
    4) do_status ;;
    5) do_verify "" ;;
    6)
      if prof="$(current_profile 2>/dev/null)"; then
        do_repair "$prof"
      else
        err "no hay instalación activa que reparar. Instalá un perfil primero."
      fi
      ;;
    7) do_rollback 0 ;;
    8|"") say "Salir."; exit 0 ;;
    *) usage_error "opción inválida: $choice (elegí un número entre 1 y 8)." ;;
  esac
}

main() {
  local profile="" action="" dry_run=0 yes=0 models="" rollback_id=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --server)
        [ -z "$profile" ] || usage_error "solo se admite un perfil (--server, --client o --full)."
        profile="server" ;;
      --client)
        [ -z "$profile" ] || usage_error "solo se admite un perfil (--server, --client o --full)."
        profile="client" ;;
      --full)
        [ -z "$profile" ] || usage_error "solo se admite un perfil (--server, --client o --full)."
        profile="full" ;;
      --with-models)
        [ -z "$models" ] || usage_error "--with-models y --skip-models son mutuamente excluyentes."
        models="with" ;;
      --skip-models)
        [ -z "$models" ] || usage_error "--with-models y --skip-models son mutuamente excluyentes."
        models="skip" ;;
      --dry-run) dry_run=1 ;;
      --yes|-y) yes=1 ;;
      --verify)
        [ -z "$action" ] || usage_error "acciones incompatibles: --verify, --repair, --status, --rollback, --list-versions y --uninstall son mutuamente excluyentes."
        action="verify" ;;
      --repair)
        [ -z "$action" ] || usage_error "acciones incompatibles: --verify, --repair, --status, --rollback, --list-versions y --uninstall son mutuamente excluyentes."
        action="repair" ;;
      --status)
        [ -z "$action" ] || usage_error "acciones incompatibles: --verify, --repair, --status, --rollback, --list-versions y --uninstall son mutuamente excluyentes."
        action="status" ;;
      --rollback)
        [ -z "$action" ] || usage_error "acciones incompatibles: --verify, --repair, --status, --rollback, --list-versions y --uninstall son mutuamente excluyentes."
        action="rollback"
        # Identificador opcional de la versión a restaurar: se acepta un
        # argumento posicional que no empiece por '-'.
        if [ $# -gt 1 ] && [ "${2#-}" = "$2" ]; then
          rollback_id="$2"; shift
        fi
        ;;
      --list-versions)
        [ -z "$action" ] || usage_error "acciones incompatibles: --verify, --repair, --status, --rollback, --list-versions y --uninstall son mutuamente excluyentes."
        action="list_versions" ;;
      --uninstall)
        [ -z "$action" ] || usage_error "acciones incompatibles: --verify, --repair, --status, --rollback, --list-versions y --uninstall son mutuamente excluyentes."
        action="uninstall" ;;
      --migration-status)
        [ -z "$action" ] || usage_error "acciones incompatibles: --migration-status y --migrate-data son mutuamente excluyentes con las demás."
        action="migration_status" ;;
      --migrate-data)
        [ -z "$action" ] || usage_error "acciones incompatibles: --migration-status y --migrate-data son mutuamente excluyentes con las demás."
        action="migrate_data" ;;
      --help|-h) usage; exit 0 ;;
      *) usage_error "opción desconocida: $1" ;;
    esac
    shift
  done

  # Coherencia de argumentos.
  if [ "$dry_run" = "1" ] && [ "$action" != "uninstall" ] && [ "$action" != "migrate_data" ] && { [ -z "$profile" ] || [ -n "$action" ]; }; then
    usage_error "--dry-run solo se admite junto a un perfil (p. ej. ./install.sh --server --dry-run), a --uninstall o a --migrate-data."
  fi
  if [ -n "$models" ] && [ -z "$profile" ]; then
    usage_error "--with-models/--skip-models solo se admiten junto a un perfil (--server/--full)."
  fi
  if [ "$models" = "with" ] && [ "$profile" = "client" ]; then
    usage_error "CLIENT no descarga modelos: --with-models solo aplica a SERVER o FULL."
  fi
  if [ -n "$models" ] && [ -n "$action" ]; then
    usage_error "--with-models/--skip-models no se combinan con --verify/--repair/--status/--rollback."
  fi
  case "$action" in
    status|rollback|list_versions|uninstall|migration_status|migrate_data)
      [ -z "$profile" ] || usage_error "--$action no se combina con un perfil."
      ;;
    repair)
      [ -n "$profile" ] || usage_error "--repair requiere un perfil (p. ej. ./install.sh --server --repair)."
      ;;
  esac

  # Despacho.
  if [ -n "$profile" ] && [ -z "$action" ]; then
    do_install "$profile" "$dry_run" "$yes" "$models"
  elif [ -n "$profile" ] && [ "$action" = "verify" ]; then
    do_verify "$profile"
  elif [ -n "$profile" ] && [ "$action" = "repair" ]; then
    do_repair "$profile"
  elif [ "$action" = "verify" ]; then
    do_verify ""
  elif [ "$action" = "status" ]; then
    do_status
  elif [ "$action" = "rollback" ]; then
    do_rollback "$yes" "$rollback_id"
  elif [ "$action" = "list_versions" ]; then
    do_list_versions
  elif [ "$action" = "uninstall" ]; then
    do_uninstall "$dry_run" "$yes"
  elif [ "$action" = "migration_status" ]; then
    do_migration_status
  elif [ "$action" = "migrate_data" ]; then
    do_migrate_data "$dry_run"
  else
    interactive_menu
  fi
}

main "$@"
