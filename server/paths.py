"""Resolución centralizada de rutas de almacenamiento persistente.

Toda ruta que la aplicación lee o escribe de forma persistente (claves de API,
grabaciones, proyectos, trabajos, exportaciones, configuraciones) se resuelve
aquí, con un override por variable de entorno. Esto permite aislar las pruebas
redirigiendo el almacenamiento a un directorio temporal **antes** de importar los
módulos que crean objetos globales, sin cambiar el comportamiento de producción.

Variables de entorno reconocidas (todas opcionales):

- ``MAGENTA_API_KEYS_PATH``  → archivo del almacén de claves de API.
- ``MAGENTA_AUTH_TOKEN_PATH`` → archivo del token de administración.
- ``MAGENTA_DEVICE_SESSIONS_PATH`` → archivo de sesiones de dispositivos.
- ``MAGENTA_CREDENTIALS_DIR`` → directorio de credenciales (claves, token,
  sesiones de dispositivos) por defecto.
- ``MAGENTA_STATE_DIR``      → raíz de estado de la aplicación (XDG).
- ``MAGENTA_RECORDINGS_DIR`` → raíz de grabaciones y salidas (projects, versions,
  api_v1, demo, demos, demos_corregidas).
- ``MAGENTA_CONFIG_DIR``     → directorio de configuración (presets, perfiles,
  controles simples).

Las credenciales se guardan **fuera del árbol del repositorio**, según las
convenciones XDG de Linux: por defecto en ``$XDG_STATE_HOME/magenta-linux/
credentials`` (``$XDG_STATE_HOME`` por defecto ``~/.local/state``). No se
reutiliza ni migra automáticamente el almacenamiento anterior del repositorio
(``configs/api_keys.json`` y ``.auth_token``): la transición la realiza el
propietario (ver ``docs/authentication.md``).

Las funciones leen el entorno **en el momento de la llamada**, de modo que una
instancia creada después de configurar el entorno (por ejemplo, en un test que
monkeypatchea una variable) resuelve la ruta configurada.
"""
from __future__ import annotations

import os
from pathlib import Path

# Raíz del proyecto (directorio que contiene a `server/`).
ROOT = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser()
    return default


def _home() -> Path:
    """Directorio del usuario, incluso si ``HOME`` no está definida."""
    home = os.environ.get('HOME')
    if home:
        return Path(home).expanduser()
    return Path.home()


def _xdg_state() -> Path:
    value = os.environ.get('XDG_STATE_HOME')
    if value:
        return Path(value).expanduser()
    return _home() / '.local' / 'state'


def _xdg_data() -> Path:
    value = os.environ.get('XDG_DATA_HOME')
    if value:
        return Path(value).expanduser()
    return _home() / '.local' / 'share'


def state_dir() -> Path:
    """Raíz de estado de la aplicación (``~/.local/state/magenta-linux``)."""
    return _env_path('MAGENTA_STATE_DIR', _xdg_state() / 'magenta-linux')


def credentials_dir() -> Path:
    """Directorio privado de credenciales (claves, token, sesiones)."""
    return _env_path('MAGENTA_CREDENTIALS_DIR', state_dir() / 'credentials')


def config_dir() -> Path:
    """Directorio de configuración (presets.json, profiles.json, ...)."""
    return _env_path('MAGENTA_CONFIG_DIR', ROOT / 'configs')


def api_keys_path() -> Path:
    """Ruta del almacén de claves de API.

    Por defecto, fuera del repositorio (XDG); override con
    ``MAGENTA_API_KEYS_PATH``.
    """
    return _env_path('MAGENTA_API_KEYS_PATH', credentials_dir() / 'api_keys.json')


def auth_token_path() -> Path:
    """Ruta del archivo de token de administración.

    Por defecto, fuera del repositorio (XDG); override con
    ``MAGENTA_AUTH_TOKEN_PATH`` para aislar pruebas o automatización sin tocar
    el archivo real del usuario.
    """
    return _env_path('MAGENTA_AUTH_TOKEN_PATH', credentials_dir() / 'auth_token')


def device_sessions_path() -> Path:
    """Ruta del archivo de sesiones de dispositivos recordados.

    Por defecto, fuera del repositorio (XDG); override con
    ``MAGENTA_DEVICE_SESSIONS_PATH``.
    """
    return _env_path('MAGENTA_DEVICE_SESSIONS_PATH',
                     credentials_dir() / 'device_sessions.json')


def recordings_dir() -> Path:
    """Raíz de grabaciones y salidas persistentes (XDG por defecto).

    Las grabaciones, proyectos, versiones, demos y exportaciones son **datos del
    usuario** y viven fuera del repositorio y de la instalación administrada, en
    ``$XDG_DATA_HOME/magenta-linux/recordings`` (override ``MAGENTA_RECORDINGS_DIR``,
    por ejemplo para un disco secundario). Una ubicación explícita prevalece y una
    ubicación configurada pero inaccesible produce un error claro, nunca un
    reemplazo silencioso por otra biblioteca.
    """
    return _env_path('MAGENTA_RECORDINGS_DIR', _xdg_data() / 'magenta-linux' / 'recordings')


def models_dir() -> Path:
    """Raíz del almacenamiento de modelos que usa el servidor.

    Delegado en ``model_management.paths`` (fuente única de verdad): prefiere
    ``MAGENTA_MODELS_DIR``, luego la ubicación XDG administrada, luego la
    ubicación heredada ``<repo>/models`` (compatibilidad con instalaciones
    previas) y, por defecto, la XDG.
    """
    from model_management.paths import resolve_server_models_dir
    return resolve_server_models_dir()


def magenta_models_home() -> Path:
    """Directorio ``magenta-rt-v3`` que espera el motor (``magenta_rt.paths``)."""
    from model_management.paths import resolve_server_magenta_home
    return resolve_server_magenta_home()


def projects_dir() -> Path:
    return recordings_dir() / 'projects'


def versions_dir() -> Path:
    return recordings_dir() / 'versions'


def api_v1_dir() -> Path:
    return recordings_dir() / 'api_v1'


def demo_dir() -> Path:
    return recordings_dir() / 'demo'
