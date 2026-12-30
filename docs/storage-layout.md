# Arquitectura de almacenamiento persistente

> La aplicación (código e instalación) y los datos del usuario tienen ciclos de vida
> independientes: la instalación sigue funcionando aunque se mueva o elimine la
> carpeta del código, y reinstalar no toca grabaciones, proyectos ni pesos.

## 1. Clasificación código vs. datos

| Recurso | Tipo | Ubicación |
| :--- | :--- | :--- |
| `server/ client/ transport/ inference/ audio/ model_management/ frontend/` | código | copiado a cada ranura (`<slot>/app/`) |
| `configs/presets.json profiles.json simple_controls.json models-manifest.toml` | código (config distribuida) | copiado a cada ranura |
| `scripts/start-*.sh stop-*.sh resolve-python.sh models.sh …` | código (ejecutables) | copiado a cada ranura |
| `configs/engine-manifest.toml` `requirements-client.txt` `pyproject.toml` `uv.lock` `patches/` `vendor/` | instalación (no runtime) | solo en el checkout/instalación |
| grabaciones, proyectos, versiones, demos, exportaciones | **datos del usuario** | `$XDG_DATA_HOME/magenta-linux/recordings/` (o `MAGENTA_RECORDINGS_DIR`) |
| pesos del modelo | datos (regenerables) | `$XDG_DATA_HOME/magenta-linux/models/` o `MAGENTA_MODELS_DIR` o importado |
| configuración del cliente (`client.toml`) y `models.toml` | datos (config del usuario) | `$XDG_CONFIG_HOME/magenta-linux/` |
| credenciales, token, sesiones de dispositivos | **secretos** | `$XDG_STATE_HOME/magenta-linux/credentials/` (0700/0600) |
| ranuras, `current`, `admin/`, `tools/`, `tmp/`, `cache/` | instalación administrada | `$XDG_DATA_HOME/magenta-linux/install/magenta-linux/` |
| cachés uv/pip | regenerable | `$XDG_CACHE_HOME/…` o `MAGENTA_INSTALL_ROOT/magenta-linux/cache` |
| lanzadores | administrado (propio) | `~/.local/bin/magenta-*` (o `XDG_BIN_HOME`) |

## 2. Árbol de destinos por defecto

```text
$XDG_CONFIG_HOME/magenta-linux/          ~/.config/magenta-linux/
    client.toml                          (configuración del cliente)
    models.toml                          (ubicación registrada de modelos, import)

$XDG_DATA_HOME/magenta-linux/            ~/.local/share/magenta-linux/
    install/                             raíz contenedora de instalación
        magenta-linux/                   subdirectorio administrado (marcador .owner.json)
            current -> slots/<id>
            admin/                       paquete de administración autocontenido (magenta-install)
            slots/<id>/.venv             entorno de dependencias
            slots/<id>/app               CÓDIGO de la versión (copia por ranura)
            slots/<id>/install.json      metadatos (perfil, código, motor, lockfile…)
            tools/ tmp/ cache/ cache-repair/
    models/                              pesos (o MAGENTA_MODELS_DIR)
    recordings/                          grabaciones/proyectos/versiones (o MAGENTA_RECORDINGS_DIR)

$XDG_STATE_HOME/magenta-linux/           ~/.local/state/magenta-linux/
    credentials/                         0700 (token, claves API, sesiones)

$XDG_CACHE_HOME/magenta-linux/           ~/.cache/magenta-linux/   (cachés)

$HOME/.local/bin/magenta-{server,client,jam,stop,models,install}
                                          lanzadores administrados
```

## 3. Precedencia de configuraciones (de mayor a menor)

| Variable | Representa | Precedencia |
| :--- | :--- | :--- |
| `MAGENTA_MODELS_DIR` | raíz de modelos (destino final) | explícita; nunca se ignora en silencio |
| `MAGENTA_RECORDINGS_DIR` | raíz de grabaciones (destino final) | explícita |
| `MAGENTA_INSTALL_ROOT` | **raíz contenedora** de instalación | explícita; lo administrado se anida en su `magenta-linux/` |
| `MAGENTA_BIN_DIR` / `XDG_BIN_HOME` | directorio de lanzadores | explícito; defecto `~/.local/bin` |
| `MAGENTA_STATE_DIR` / `MAGENTA_CREDENTIALS_DIR` | estado/credenciales | explícitas (no se modifican) |
| `XDG_*_HOME` | bases estándar | si no hay `MAGENTA_*` |

- Una ubicación explícita inválida produce un diagnóstico claro; no se usa
  silenciosamente otra ubicación para guardar datos.
- No se duplican niveles `magenta-linux/magenta-linux/`; `MAGENTA_INSTALL_ROOT`
  es una raíz contenedora y el subdirectorio administrado conserva el nombre
  `magenta-linux`.

## 4. Gestión del código por versión

Cada ranura contiene en `<slot>/app/` una copia del código distribuible de su
versión. `install.json` registra `code_identity` (hash del contenido del código
distribuible, independiente de `uv.lock` y del motor). Así:

- Una actualización que solo cambia código Python/frontend/configs/scripts se
  detecta aunque las dependencias y el motor no cambien.
- `--rollback` activa la ranura anterior y ejecuta efectivamente su código (no
  solo cambia el enlace `current`).
- El modo de desarrollo (ejecutar desde el checkout con `.venv`) se conserva.

## 5. Compatibilidad con instalaciones heredadas

- `recordings/` heredado en el repositorio: se detecta con `--migration-status`
  y se migra con `--migrate-data` (copia verificada, origen conservado).
- Modelos heredados (`<repo>/models`): se reutilizan por la resolución única de
  `model_management/paths.py` (precedencia compartida por CLI/servidor/instalador)
  y se **registran automáticamente al instalar** desde un checkout que los contenga
  (`register_legacy_models_if_appropriate`), o con `models.sh import` (sin copiar
  los ~10 GiB).
- Instalaciones sin marcador de propiedad: la desinstalación no las elimina
  automáticamente.

## 6. Discos diferentes

`MAGENTA_MODELS_DIR` y `MAGENTA_RECORDINGS_DIR` pueden apuntar a otro disco. Una
ubicación configurada pero inaccesible produce un error claro, no una biblioteca
vacía alternativa silenciosa.
