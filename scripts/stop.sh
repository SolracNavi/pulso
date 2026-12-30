#!/usr/bin/env bash
# Detiene el servidor de Magenta RealTime 3 de la instalación administrada.
#
# La parada actúa únicamente sobre el proceso registrado por ESTA instalación
# (archivo PID con identidad de instalación en XDG_RUNTIME_DIR, starttime y
# módulo verificados). No se usa ningún patrón global que pueda alcanzar otras
# copias del proyecto, descargas o procesos ajenos.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$(dirname "${BASH_SOURCE[0]}")/lib-process.sh"

if process_stop_registered server server.app; then
  echo "servidor administrado detenido"
else
  echo "no hay servidor administrado registrado de esta instalación (ningún proceso ajeno fue tocado)"
fi
