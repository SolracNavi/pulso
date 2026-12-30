#!/usr/bin/env bash
# Descarga los pesos y recursos de MRT3 (mrt3_base).
#
# NOTA DE CORRECCIÓN: este script se conserva por compatibilidad
# con guías y referencias antiguas, pero ya NO es una implementación independiente:
# delega en el gestor de modelos canónico (`scripts/models.sh download`), que es
# reanudable y verifica SHA-256 antes de declarar cada recurso disponible. El
# antiguo `download-models.sh` verificaba solo tamaños y podía terminar con éxito
# (EXIT 0) dejando todos los recursos en falta.
#
# Uso recomendado: `./scripts/models.sh download mrt3_base` (o `magenta-models
# download mrt3_base` en una instalación administrada).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "==> download-models.sh delega en el gestor de modelos canónico (models.sh download mrt3_base)." >&2
exec "$ROOT/scripts/models.sh" download mrt3_base "$@"
