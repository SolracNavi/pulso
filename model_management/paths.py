"""Resolución del almacenamiento persistente de modelos (XDG) y precedencia.

Almacenamiento canónico propuesto:

    $XDG_DATA_HOME/magenta-linux/models/          (por defecto)
    ~/.local/share/magenta-linux/models/           (fallback si no hay XDG_DATA_HOME)

Dentro de esa raíz se mantiene el layout que espera el motor
``magenta_rt.paths`` (que añade ``magenta-rt-v3``):

    <models_dir>/magenta-rt-v3/checkpoints/…
    <models_dir>/magenta-rt-v3/resources/spectrostream/…
    <models_dir>/magenta-rt-v3/resources/musiccoca/…

Precedencia al resolver ``models_dir`` (de mayor a menor; **única** para el
gestor, el instalador y el servidor):

1. Parámetro de línea de comandos (``--models-dir``, solo CLI).
2. Variable de entorno ``MAGENTA_MODELS_DIR`` (configuración explícita; nunca
   se ignora en silencio).
3. Configuración persistente ``~/.config/magenta-linux/models.toml``
   (clave ``[storage] models_dir``; registrada con ``models.sh import`` o al
   instalar desde un checkout con recursos heredados).
4. Ubicación administrada XDG frente a la heredada ``<repo>/models``: gana la
   que tenga **más recursos requeridos presentes** (por tamaño; la existencia de
   un directorio, un ``.lock`` o un parcial no demuestra disponibilidad).
5. Ubicación predeterminada XDG.

El almacenamiento es independiente del repositorio, del ``.venv``, de
``vendor/``, de las ranuras del instalador y del directorio de trabajo actual.

Para **compatibilidad con instalaciones anteriores**, la ubicación heredada
``<repo>/models`` del checkout se resuelve cuando se ejecuta desde el checkout;
al instalar desde un checkout con recursos heredados, esa ubicación se
**registra** de forma persistente (``register_legacy_models_if_appropriate``)
para que el servidor instalado y la CLI sigan resolviendo el mismo directorio
sin depender del ``__file__`` de la ranura.

Las funciones leen el entorno en el momento de la llamada (como
``server.paths``), de modo que un test puede redirigir el almacenamiento antes
de importar el módulo.
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

# Raíz del proyecto (directorio que contiene a `model_management/`).
ROOT = Path(__file__).resolve().parent.parent

# Subdirectorio que el motor añade bajo `models_dir`.
ENGINE_SUBDIR = "magenta-rt-v3"

# Nombre de la variable de entorno de override.
ENV_MODELS_DIR = "MAGENTA_MODELS_DIR"
# Variable de entorno para redirigir la configuración persistente (tests).
ENV_MODELS_CONFIG_PATH = "MAGENTA_MODELS_CONFIG_PATH"


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser()
    return None


def _home() -> Path:
    home = os.environ.get("HOME")
    if home:
        return Path(home).expanduser()
    return Path.home()


def _xdg_data_home() -> Path:
    value = os.environ.get("XDG_DATA_HOME")
    if value:
        return Path(value).expanduser()
    return _home() / ".local" / "share"


def _xdg_config_home() -> Path:
    value = os.environ.get("XDG_CONFIG_HOME")
    if value:
        return Path(value).expanduser()
    return _home() / ".config"


def default_models_dir() -> Path:
    """Raíz XDG por defecto del almacenamiento de modelos."""
    return _xdg_data_home() / "magenta-linux" / "models"


def config_path() -> Path:
    """Ruta de la configuración persistente del gestor de modelos."""
    return _env_path(ENV_MODELS_CONFIG_PATH) or (
        _xdg_config_home() / "magenta-linux" / "models.toml"
    )


def read_persistent_models_dir() -> Path | None:
    """Lee ``[storage] models_dir`` de la configuración persistente, si existe."""
    path = config_path()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, tomllib.TOMLDecodeError):
        return None
    value = data.get("storage", {}).get("models_dir")
    if value:
        return Path(str(value)).expanduser()
    return None


def write_persistent_models_dir(models_dir: str | Path) -> Path:
    """Escribe ``[storage] models_dir`` en la configuración persistente.

    Devuelve la ruta del archivo escrito. Crea el directorio padre. Escritura
    atómica (archivo temporal + ``os.replace``).
    """
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "# Configuración persistente del gestor de modelos de Pulso.\n"
        "# Precedencia: --models-dir > MAGENTA_MODELS_DIR > este archivo > XDG.\n\n"
        "[storage]\n"
        f'models_dir = "{Path(models_dir).expanduser()}"\n'
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
    return path


def _env_models_dir() -> Path | None:
    return _env_path(ENV_MODELS_DIR)


def resolve_models_dir(cli_override: str | Path | None = None) -> Path:
    """Resuelve ``models_dir`` con la precedencia única compartida.

    ``cli_override`` corresponde al parámetro ``--models-dir`` del CLI (máxima
    prioridad, solo aplicable por línea de comandos). El resto de la precedencia
    es **idéntico** para el gestor, el instalador y el servidor
    (``resolve_server_models_dir``): todos resuelven el mismo directorio.
    """
    if cli_override:
        return Path(cli_override).expanduser()
    return resolve_server_models_dir()


def magenta_home(models_dir: str | Path | None = None) -> Path:
    """Directorio ``magenta-rt-v3`` (raíz que espera ``magenta_rt.paths``)."""
    base = Path(models_dir).expanduser() if models_dir else resolve_models_dir()
    return base / ENGINE_SUBDIR


def legacy_models_dir() -> Path:
    """Raíz heredada dentro del repositorio (``<repo>/models``)."""
    return ROOT / "models"


def legacy_magenta_home() -> Path:
    """Directorio heredado ``<repo>/models/magenta-rt-v3``."""
    return legacy_models_dir() / ENGINE_SUBDIR


def models_dir_has_layout(models_dir: str | Path) -> bool:
    """True si ``models_dir`` contiene el layout ``magenta-rt-v3`` (no un mero
    archivo suelto ni un directorio vacío).

    La existencia de un directorio, de un ``.lock`` o de un parcial ``.part`` **no**
    demuestra disponibilidad de los pesos: se exige la estructura
    ``magenta-rt-v3/checkpoints`` o ``magenta-rt-v3/resources``.
    """
    home = Path(models_dir).expanduser() / ENGINE_SUBDIR
    return (home / "checkpoints").is_dir() or (home / "resources").is_dir()


def required_resources_present(models_dir: str | Path, *,
                               deep: bool = False) -> tuple[int, int]:
    """Devuelve ``(presentes, total)`` de los recursos **requeridos** del modelo
    principal que están presentes (con el tamaño esperado) en ``models_dir``.

    La comprobación es **rápida** (tamaño, sin calcular hashes) salvo que se pida
    ``deep=True`` (verificación profunda explícita). Sirve para preferir la
    ubicación con recursos completos sin recorrer decenas de GiB en cada consulta
    de estado o petición HTTP. Si el manifiesto no se puede cargar, devuelve
    ``(0, 0)`` (no rompe la resolución).
    """
    try:
        from . import manifest as _manifest
        from . import verify as _verify

        mf = _manifest.load_manifest()
        home = Path(models_dir).expanduser() / ENGINE_SUBDIR
        total = 0
        present = 0
        for resource in mf.required_resources("mrt3_base"):
            total += 1
            status = _verify.resource_status(resource, home / resource.path,
                                             full=deep)["status"]
            if status in (_verify.VERIFIED, _verify.INSTALLED):
                present += 1
        return present, total
    except Exception:
        return 0, 0


def resolve_server_models_dir() -> Path:
    """Resolución única usada por el SERVIDOR, el instalador y el diagnóstico.

    Precedencia (inequívoca, de mayor a menor):

    1. ``MAGENTA_MODELS_DIR`` — configuración **explícita**. Nunca se ignora en
       silencio: si apunta a una ruta incorrecta, el servidor la usa y reporta
       ``model_not_ready`` con esa ruta (no cae a otra ubicación).
    2. Ubicación **registrada** con ``models.sh import`` (``models.toml``,
       ``[storage] models_dir``) — solo si aún contiene el layout; si fue
       eliminada, se continúa con las siguientes.
    3. Ubicación **XDG administrada** vs. **heredada** ``<repo>/models``: se
       prefiere la que tenga **más recursos requeridos presentes** (tamaño
       correcto), no la que simplemente "exista" (un XDG con solo un ``.lock`` o
       un parcial no oculta pesos completos en la heredada). En empate se prefiere
       la administrada.
    4. XDG administrada por defecto.

    Los modelos registrados por ``import`` se consideran **externos**: se
    reutilizan en su ubicación original y esta función nunca los mueve, copia ni
    elimina.
    """
    env = _env_models_dir()
    if env is not None:
        return env
    persisted = read_persistent_models_dir()
    if persisted is not None and models_dir_has_layout(persisted):
        return persisted
    managed = default_models_dir()
    legacy = legacy_models_dir()
    managed_present, _ = required_resources_present(managed)
    legacy_present, _ = required_resources_present(legacy)
    if legacy_present > managed_present:
        return legacy
    return managed


def resolve_server_magenta_home() -> Path:
    """Directorio ``magenta-rt-v3`` que debe usar el servidor."""
    return resolve_server_models_dir() / ENGINE_SUBDIR


def register_legacy_models_if_appropriate() -> Path | None:
    """Registra la ubicación heredada del checkout si es la que se resolverá.

    Cuando una instalación se realiza desde un checkout que contiene los recursos
    requeridos en ``<checkout>/models`` y no hay configuración persistente previa,
    se registra esa ruta en ``models.toml`` para que los componentes instalados
    (que ya no pueden derivar la ubicación a partir de ``__file__``) sigan
    resolviendo el mismo directorio.

    Nunca sobrescribe una configuración existente del usuario ni una variable
    ``MAGENTA_MODELS_DIR`` explícita. No copia ni modifica los pesos.

    Devuelve la ruta registrada, o ``None`` si no corresponde registrar nada.
    """
    if _env_models_dir() is not None:
        return None  # configuración explícita: prevalece, no se toca
    if read_persistent_models_dir() is not None:
        return None  # no sustituir una configuración existente del usuario
    resolved = resolve_server_models_dir()
    if resolved == legacy_models_dir():
        write_persistent_models_dir(resolved)
        return resolved
    return None
