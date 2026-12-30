# Actualizar una instalación

> Cómo actualizar una instalación pública existente de Pulso de forma
> segura, atómica y reversible. El instalador por ranuras
> construye cada instalación en una **ranura nueva**, la verifica y solo entonces
> activa el enlace `current`; la ranura anterior se conserva para `--rollback`.

## Principios

- **Independiente del código descargado**: podés actualizar desde un clon existente
  (`git pull`), un clon nuevo o un tarball; la instalación activa no cambia hasta que
  ejecutás el instalador.
- **Sin actualizaciones automáticas silenciosas**: el usuario ejecuta el
  instalador explícitamente.
- **Detección de dependencias desactualizadas**: `install.sh` compara el hash del
  lockfile (`uv.lock` o `configs/requirements-client.txt`) y la revisión del motor
  (`configs/engine-manifest.toml`) con la instalación activa. Si difieren,
  prepara una ranura nueva.
- **Activación atómica**: `current` es un enlace simbólico que se sustituye solo
  tras verificar la ranura nueva (imports, motor parcheado y arranque sin modelo).
- **Raíz administrada anidada**: las ranuras viven en
  `$MAGENTA_INSTALL_ROOT/magenta-linux/slots/<id>` (subdirectorio dedicado con
  marcador de propiedad); la desinstalación solo actúa sobre lo marcado.
- **Reutilización de pesos**: los pesos viven fuera de las ranuras (XDG o
  `MAGENTA_MODELS_DIR`); nunca se descargan de nuevo durante una actualización.
- **Conservación**: datos, grabaciones, proyectos, configuración XDG, credenciales
  y pesos no se tocan (están fuera de `MAGENTA_INSTALL_ROOT`).

## Procedimiento (mismo perfil)

1. Obtener la nueva revisión del código en un directorio limpio **distinto** del
   anterior:

   ```bash
   mkdir /tmp/magenta-nuevo && cd /tmp/magenta-nuevo
   git -C <repo> archive <revision> | tar -x   # o: git clone <repo> . && git checkout <revision>
   ```

2. Ejecutar el instalador del **mismo perfil** apuntando a la misma raíz de
   instalación (por defecto XDG, compartida entre copias):

   ```bash
   ./install.sh --server --yes        # CLIENT/FULL análogos
   ```

   El instalador detecta la instalación anterior (por `MAGENTA_INSTALL_ROOT`/XDG),
   compara lockfile, motor **y código**, construye la ranura nueva y la activa solo
   tras verificarla.

3. Verificar:

   ```bash
   ./install.sh --status              # perfil, revisión, compatibilidad
   ./install.sh --verify
   ```

4. Si algo no funciona, revertir (restaura la ranura anterior **incluido su
   código y dependencias**):

   ```bash
   ./install.sh --rollback --yes            # restaura la versión anterior
   ./install.sh --rollback <id> --yes       # restaura una versión concreta
   ./install.sh --list-versions             # id, perfil, fecha, código, estado
   ```

   Tras el rollback, la aplicación ejecuta efectivamente la versión elegida (cada
   ranura lleva su propia copia del código y su entorno en `<ranura>/app` y
   `<ranura>/.venv`).

5. Cuando la nueva versión funcione, podés retirar el directorio fuente anterior:
   la instalación administrada es independiente del checkout.

## Cambios que disparan una ranura nueva

| Cambio | Cómo se detecta | Qué se hace |
| :--- | :--- | :--- |
| `uv.lock` cambió (SERVER/FULL) | `lockfile_sha256` distinto | nueva ranura + `uv sync --locked` |
| `configs/requirements-client.txt` cambió (CLIENT) | `lockfile_sha256` distinto | nueva ranura + `uv pip install -r` |
| `configs/engine-manifest.toml` (motor/parches) | `engine_identity` distinto | nueva ranura + `prepare-engine` |
| Solo código (Python/frontend/configs/scripts) | `code_identity` distinto | nueva ranura (se copia el código nuevo a `<ranura>/app`) |

## Actualización sin cambios de dependencias

Si solo cambió el código de la aplicación (no `uv.lock`, ni el manifiesto del
motor, ni el lockfile del cliente), `code_identity` difiere y se prepara una
ranura nueva con el código nuevo; el entorno de dependencias se reutiliza de la
caché de uv. `./install.sh --status` lo indica como `DIFIERE del código actual`.

## Cambio de perfil

Un cambio de perfil (CLIENT↔SERVER↔FULL) es una actualización especial: construye
una ranura nueva del perfil nuevo, informa qué se añade/quita y conserva datos,
grabaciones, credenciales y pesos. Ver `docs/installation.md`.

## Notas de seguridad y versiones

- El rollback restaura la versión elegida **código + dependencias** (cada ranura es
  autocontenida); no depende del checkout actual ni de un código de ranura dañada.
- Con tres o más versiones, `--rollback` sin identificador restaura la inmediata
  anterior; para elegir una anterior concreta usar `--list-versions` y
  `--rollback <id>`. Nunca se activa una ranura incompleta, inválida o ajena.
- La administración (status/verify/repair/rollback/list-versions/uninstall) puede
  hacerse sin el checkout mediante `magenta-install`.
