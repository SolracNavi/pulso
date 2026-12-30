"""Aislamiento de pruebas.

Este conftest se importa **antes** que los módulos de la aplicación y que los
módulos de test. Configura variables de entorno que redirigen todo el
almacenamiento persistente (claves de API, grabaciones, proyectos, trabajos,
exportaciones) a un directorio temporal único por sesión y fuerza el backend
CPU de JAX. Con esto se garantiza que:

- Ningún test lee ni escribe datos reales del usuario.
- La suite puede ejecutarse dos veces consecutivas sin heredar estado.
- No se requieren GPU, modelos reales ni conexiones externas.
"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from tests.proc_cleanup import terminate_process  # noqa: E402

# CPU siempre: la suite no debe cargar JAX/CUDA ni requerir GPU.
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

# Directorio temporal único por sesión de pytest.
_SESSION_TMP = Path(tempfile.mkdtemp(prefix='magenta-test-'))

# Evitar que JAX escriba su caché de compilación dentro del repositorio.
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', str(_SESSION_TMP / 'jax-cache'))

# Almacenamiento persistente -> directorio temporal de la sesión. Se fijan
# TODAS las rutas relevantes, incluido el override del archivo de token, para
# que ningún punto de entrada (ni un proceso secundario) escriba en el repo.
os.environ['MAGENTA_API_KEYS_PATH'] = str(_SESSION_TMP / 'configs' / 'api_keys.json')
os.environ['MAGENTA_RECORDINGS_DIR'] = str(_SESSION_TMP / 'recordings')
os.environ['MAGENTA_CONFIG_DIR'] = str(_SESSION_TMP / 'configs')
os.environ['MAGENTA_AUTH_TOKEN_PATH'] = str(_SESSION_TMP / '.auth_token')
os.environ['MAGENTA_DEVICE_SESSIONS_PATH'] = str(_SESSION_TMP / 'creds' / 'device_sessions.json')
# Defensa adicional: toda credencial por defecto (XDG) queda bajo el temporal.
os.environ['MAGENTA_STATE_DIR'] = str(_SESSION_TMP / 'state')
os.environ['MAGENTA_CREDENTIALS_DIR'] = str(_SESSION_TMP / 'state' / 'credentials')

# Aislamiento de modelos: el servidor y el gestor no deben leer
# ni escribir pesos/productivos ni el almacenamiento XDG real del usuario.
os.environ['MAGENTA_MODELS_DIR'] = str(_SESSION_TMP / 'models')
os.environ['MAGENTA_MODELS_CONFIG_PATH'] = str(_SESSION_TMP / 'config' / 'models.toml')

# Credenciales sintéticas asignadas de forma incondicional: la suite nunca debe
# heredar un token o una clave reales del entorno del desarrollador.
os.environ['MAGENTA_AUTH_TOKEN'] = 'test-auth-token-4-1-1'
os.environ['MAGENTA_API_KEYS'] = 'mg_testkey'


def _cleanup() -> None:
    shutil.rmtree(_SESSION_TMP, ignore_errors=True)


atexit.register(_cleanup)


@pytest.fixture
def admin_headers() -> dict:
    """Cabeceras de autenticación sintéticas para las rutas de administración."""
    token = os.environ.get('MAGENTA_AUTH_TOKEN', 'test-auth-token-4-1-1')
    return {'Authorization': f'Bearer {token}'}


@pytest.fixture
def proc_registry():
    """Registro de subprocesos propios con limpieza garantizada al final.

    La prueba registra cada ``Popen`` en el momento de crearlo; el teardown
    termina (en orden inverso) cualquier proceso que aún siga vivo, cubriendo
    tanto el camino feliz como una aserción fallida, un error de arranque o un
    timeout. Solo se escalan procesos registrados por la propia prueba.
    """
    procs: list = []

    def register(proc):
        if proc is not None:
            procs.append(proc)
        return proc

    yield register

    for proc in reversed(procs):
        terminate_process(proc)
