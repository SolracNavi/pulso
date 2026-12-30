# Recovery

> Recuperación ante fallos de instalación, actualización o descarga, y
> restauración de una revisión anterior completa. El diseño por ranuras y la
> activación atómica garantizan que una instalación anterior funcional siga
> disponible hasta que la nueva quede verificada.

## Garantías del instalador

- Cada instalación se construye en una ranura nueva bajo la raíz administrada
  `MAGENTA_INSTALL_ROOT/magenta-linux/slots/<id>`; el enlace `current` solo se
  sustituye **tras verificar** la ranura nueva.
- Un fallo (dependencias, motor, parche, `uv sync`, verificación) **no** deja el
  sistema apuntando a una instalación parcial: la ranura anterior se conserva.
- Las ranuras incompletas (`status: preparing`, sin entorno utilizable) y las
  dañadas (que no superan la comprobación funcional) se identifican en `--status`
  y **se ignoran** para `--rollback`. Si no queda una alternativa válida,
  `--rollback` conserva `current` sin cambios y devuelve un código de salida no
  exitoso.

## Fallos comunes y recuperación

| Fallo | Síntoma | Recuperación |
| :--- | :--- | :--- |
| Descarga interrumpida | `<archivo>.part` presente | repetir `./scripts/models.sh download mrt3_base` (reanuda) |
| `uv sync` falla / lockfile incompatible | `ERROR: falló la instalación de dependencias` | corregir el código/lockfile y reintentar; `--rollback` para volver (solo si hay una alternativa funcional) |
| Motor no disponible / revisión inexistente | `ERROR: falló la preparación del motor` | verificar `configs/engine-manifest.toml`; `--rollback` |
| Parche no aplicable / checksum de parche | `ERROR: el parche … no aplica` | regenerar/verificar parches; `--rollback` |
| Checksum de peso incorrecto | `verify` → `corrupto` | `./scripts/models.sh repair mrt3_base` |
| Espacio insuficiente | `ERROR: espacio insuficiente` | liberar espacio o `--models-dir`/`MAGENTA_INSTALL_ROOT` en otro disco |
| Verificación posterior falla | `ERROR: verificación … fallida` | `--verify` para diagnosticar; `--rollback` |
| Instalación concurrente | `ERROR: ya hay una instalación en curso` | esperar a que termine; el lock se libera solo |
| Configuración parcialmente inválida | avisos de cliente/config | `--verify`/`--repair`; la config XDG se reescribe solo si falta |

## Comandos de recuperación

```bash
./install.sh --status              # estado, compatibilidad y almacenamiento
./install.sh --verify              # verifica la instalación activa
./install.sh --server --repair     # reconstruye en ranura nueva (mismo perfil)
./install.sh --rollback --yes      # restaura la versión anterior (código + deps)
./install.sh --list-versions       # id, perfil, fecha, código, motor, estado
./install.sh --rollback <id> --yes # restaura una versión concreta
./scripts/models.sh verify mrt3_base    # integridad de pesos
./scripts/models.sh repair mrt3_base    # re-descarga recursos corruptos

# Sin el checkout (administración independiente):
magenta-install --status|--verify|--repair|--rollback|--list-versions|--uninstall
```

## Restaurar una revisión anterior completa (código + dependencias)

`--rollback` restaura la ranura anterior **incluido su
código** (cada ranura lleva su propia copia en `<ranura>/app`), no solo el
entorno de dependencias. Por tanto, para volver a una revisión anterior completa
basta:

```bash
./install.sh --rollback --yes
```

La aplicación ejecutará efectivamente la versión anterior. Para recuperar una
revisión que ya no está en ninguna ranura, obtén una copia independiente de esa
revisión y reinstala:

1. Obtener la revisión deseada (sin tocar el checkout actual ni su historial):

   ```bash
   mkdir /tmp/magenta-recuperado && cd /tmp/magenta-recuperado
   git clone <repo> . && git checkout <revision>       # o git -C <repo> archive <revision> | tar -x
   ```

2. Instalar el perfil (los pesos se reutilizan, no se descargan):

   ```bash
   ./install.sh --server --yes
   ./scripts/models.sh import mrt3_base /ruta/a/los/pesos   # o MAGENTA_MODELS_DIR
   ```

3. Verificar y arrancar:

   ```bash
   ./install.sh --verify
   ./scripts/start-server.sh
   ```

**No** ejecutar `git pull` ni operaciones destructivas sobre árboles con cambios
del usuario; usar siempre copias independientes.

## Datos heredados y migración

Las grabaciones/proyectos/versiones viven ahora en
`$XDG_DATA_HOME/magenta-linux/recordings/` (o `MAGENTA_RECORDINGS_DIR`). Si tenés
una biblioteca en `<repositorio>/recordings/`, migrala explícitamente:

```bash
./install.sh --migration-status
./install.sh --migrate-data --dry-run
./install.sh --migrate-data
```

La migración conserva el origen, no sobrescribe destinos distintos y es
idempotente (ver `docs/migration.md`).

## Consistencia tras un fallo

Después de cada fallo controlado (descarga, `uv sync`, motor, parche, verificación)
se comprueba que:

- El enlace `current` sigue apuntando a la ranura anterior válida.
- La ranura incompleta queda marcada (`preparing`) y no se activa ni se restaura.
- Los pesos, configuraciones, credenciales, grabaciones y proyectos permanecen
  intactos (viven fuera de `MAGENTA_INSTALL_ROOT`).

## Reparar una caché compartida dañada

uv enlaza por enlaces duros la caché y cada ranura; un archivo corrompido *in
situ* afecta a la vez a la caché y a las ranuras. `--repair` lo corrige usando
una caché uv **fresca** y copias independientes (`UV_LINK_MODE=copy`), de modo que
reconstruye a partir de recursos íntegros aunque la caché anterior esté dañada:

```bash
./install.sh --client --repair   # (o --server/--full según el perfil)
# o sin el checkout:
magenta-install --client --repair
```

Tras un repair **correcto**, la caché administrada dañada se sustituye por la
reparada, de modo que una actualización posterior no vuelve a instalar
artefactos conocidos como corruptos. Una caché **externa** (`UV_CACHE_DIR`) nunca
se toca: solo se limpia `cache-repair/` y se avisa.

No es necesario borrar la caché a mano. La recuperación es **funcional** (la
ranura reparada usa copias independientes), no un aislamiento completo de
archivos: las ranuras anteriores siguen compartiendo enlaces duros con la caché
que tuvieran en su momento.
