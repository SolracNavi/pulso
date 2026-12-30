# Desinstalación

> Desinstalación segura de **únicamente** los recursos administrados por el
> instalador. La propiedad se demuestra con un **marcador de
> propiedad versionado** y un **subdirectorio dedicado**; los datos del usuario,
> pesos, configuraciones y credenciales viven fuera de él y **nunca** se eliminan.

## Dónde vive lo administrado

El instalador anida todo lo que gestiona en un subdirectorio dedicado bajo la
raíz contenedora `MAGENTA_INSTALL_ROOT` (por defecto
`$XDG_DATA_HOME/magenta-linux/install`, independiente del directorio del código):

```
$MAGENTA_INSTALL_ROOT/magenta-linux/      # subdirectorio administrado
    .owner.json                           # marcador de propiedad (esquema 1)
    slots/  admin/  tools/  tmp/  cache/  current
```

Además se generan **lanzadores administrados** en `~/.local/bin/` (o
`XDG_BIN_HOME`): `magenta-server`, `magenta-client`, `magenta-jam`,
`magenta-stop`, `magenta-models` y `magenta-install`.

## Comandos

```bash
./install.sh --uninstall --dry-run    # plan: qué se eliminaría (sin cambios)
./install.sh --uninstall              # pide confirmación explícita [s/N]
./install.sh --uninstall --yes        # no interactivo (no desactiva comprobaciones)
```

`--uninstall` no se combina con un perfil ni con `--verify/--repair/--status/
--rollback`.

## Qué elimina (solo dentro de `magenta-linux/`, con marcador válido)

- **Ranuras** (`slots/<id>`): solo directorios reales con `install.json` válido de
  Pulso (producto + id coherentes).
- **Enlace de activación** (`current`): se elimina el enlace, no su destino.
- **Administración independiente** (`admin/`): creada por completo por el
  instalador y demostrada por su marcador propio (`.magenta-code-identity`).
- **Herramientas locales** (`tools/`), **temporales** (`tmp/`), **caché de uv**
  (`cache/`) y **caché de reparación** (`cache-repair/`): se elimina **únicamente**
  el contenido registrado en el manifiesto de creación (`.owned.json`), no por
  nombre ni ubicación.
- **Lock** (`.install.lock`).
- **Lanzadores administrados** en `~/.local/bin/` (solo archivos regulares con la
  cabecera administrada; los enlaces `magenta-*` del usuario se conservan).
- **Marcador de propiedad** (`.owner.json`): se retira **solo** si no hubo fallos y
  la raíz quedó vacía. Si queda contenido ajeno o hubo un fallo parcial, se
  conserva para permitir reintentar o reinstalar.

## Qué conserva SIEMPRE

- **Pesos de modelos** (compartidos) y su configuración (`MAGENTA_MODELS_DIR`,
  XDG `models/`, o la ubicación heredada `<repo>/models`).
- **Grabaciones** y **proyectos**.
- **Configuración XDG** (`~/.config/magenta-linux/…`, incluido `client.toml`) y
  **credenciales** (`~/.local/state/magenta-linux/credentials/…`).
- **Entornos de desarrollo** (`.venv` del repositorio) y **`vendor/`**.
- **Python administrado por uv** (fuera de `magenta-linux/`) y **cachés globales
  de uv**.
- **Archivos ajenos** colocados dentro de `magenta-linux/` (p. ej. en `slots/`
  sin `install.json` válido) y cualquier recurso externo no administrado.

## Seguridad

- Sin marcador válido (ausente o corrupto), la desinstalación **no elimina nada**
  y termina con código de salida no exitoso.
- **Propiedad demostrable**: los archivos de `tools/`, `tmp/`, `cache/` y
  `cache-repair/` solo se eliminan si figuran en el manifiesto de creación
  (`.owned.json`). La mera ubicación, el nombre o la extensión **no** bastan; el
  contenido ajeno colocado dentro del área administrada se conserva.
- **Desinstalación recuperable**: ante un fallo parcial se conserva el
  marcador de propiedad y se informa qué quedó pendiente; se puede reintentar y no
  se bloquea una reinstalación.
- No se sigue enlaces simbólicos hacia directorios externos.
- El propio `MAGENTA_INSTALL_ROOT` no se elimina; solo se retira el subdirectorio
  administrado si queda vacío.
- `--dry-run` usa el mismo cálculo que la desinstalación efectiva.

## Instalaciones heredadas

Las instalaciones creadas con versiones anteriores del instalador (sin el
subdirectorio dedicado ni el marcador) **no** se eliminan automáticamente: no
puede demostrarse su propiedad de forma automática. Para limpiarlas, revisá
manualmente `<repo>/.magenta/slots/` cuando estés seguro de que ya no las
necesitás.

## Limpieza de ranuras antiguas y almacenamiento

- Las ranuras anteriores se conservan tras actualizar/perfilar para permitir
  `--rollback`; ocupan ~6.4 GiB cada una (SERVER/FULL).
- `./install.sh --status` muestra el total de ranuras, el espacio libre y marca
  las ranuras incompletas.
- Para liberar espacio sin desinstalar todo, use `--uninstall` (elimina todas las
  ranuras administradas) y reinstale el perfil deseado; los pesos y datos se
  conservan y reutilizan (sin descargarlos de nuevo).
- No hay limpieza automática de ranuras: el usuario decide cuándo.
