"""Pruebas de autenticación y política de acceso.

Cubren:

- Recursos públicos explícitos.
- Recursos protegidos sin credencial / con credencial inválida / con credencial
  válida.
- Separación entre la clave de API (v1) y el token de administración.
- Protección de operaciones de lectura y de escritura, sin efectos secundarios
  cuando se rechaza una operación.
- Cobertura automática del registro de rutas (una ruta protegida futura sin
  autenticación es detectada por la suite).
- Autenticación del WebSocket (primer mensaje, timeout, ausencia de datos
  protegidos antes de autenticar).
- Límite de subida configurable (413 y limpieza de parciales).
- Documentación interactiva desactivable (MAGENTA_DISABLE_DOCS).
- Escucha local por defecto y configuración explícita de interfaces.

Todas las credenciales son sintéticas; no se usan claves reales ni servicios
activos.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import server.app as app_module
from server.audio_server import AudioServer

TOKEN = app_module.AUTH_TOKEN
ADMIN = {'Authorization': f'Bearer {TOKEN}'}
API_KEY = {'X-API-Key': 'mg_testkey'}

plain = TestClient(app_module.app)
authed = TestClient(app_module.app, headers=ADMIN)


def _dep_names(route) -> list[str]:
    deps = getattr(getattr(route, 'dependant', None), 'dependencies', None) or []
    return [d.call.__name__ for d in deps if hasattr(d.call, '__name__')]


def _iter_routes(app):
    """Recorre las rutas de la aplicación, aplanando los routers incluidos."""
    for route in app.routes:
        if route.__class__.__name__ == '_IncludedRouter':
            yield from _iter_routes(route.original_router)
        else:
            yield route


# ===================================================================
# Recursos públicos
# ===================================================================
def test_public_resources_accessible():
    assert plain.get('/').status_code == 200
    assert plain.get('/api/v1/health').status_code == 200
    assert plain.get('/api/v1/version').status_code == 200


# ===================================================================
# Recursos protegidos: sin credencial / inválida / válida
# ===================================================================
def test_protected_read_requires_auth():
    for path in ['/api/status', '/api/presets', '/api/profiles',
                 '/api/simple_controls', '/api/recordings', '/api/projects',
                 '/api/demos', '/api/demos_corregidas', '/api/jobs',
                 '/api/demo/status']:
        assert plain.get(path).status_code == 401, path


def test_protected_write_requires_auth():
    # La dependencia corre antes de validar el cuerpo: sin credencial -> 401.
    assert plain.post('/api/projects', json={'name': 'x'}).status_code == 401
    assert plain.post('/api/demo/stop').status_code == 401
    assert plain.post('/api/jobs/abc/cancel').status_code == 401
    assert plain.patch('/api/projects/abcdef12', json={'name': 'x'}).status_code == 401
    assert plain.delete('/api/projects/abcdef12').status_code == 401
    assert plain.post('/api/generate_versions').status_code == 401
    assert plain.post('/api/generate').status_code == 401
    assert plain.post('/api/analyze').status_code == 401


def test_invalid_credential_rejected():
    r = plain.get('/api/status', headers={'Authorization': 'Bearer incorrecta'})
    assert r.status_code == 401


def test_valid_credential_accepted():
    assert authed.get('/api/status').status_code == 200
    assert authed.get('/api/presets').status_code == 200


# ===================================================================
# Separación entre clave de API (v1) y token de administración
# ===================================================================
def test_api_key_does_not_grant_admin_routes():
    assert plain.get('/api/status', headers=API_KEY).status_code == 401


def test_admin_token_does_not_grant_api_v1():
    # La API v1 usa claves propias, no el token de administración.
    r = plain.get('/api/v1/resources', headers=ADMIN)
    assert r.status_code == 401


# ===================================================================
# Sin efectos secundarios al rechazar
# ===================================================================
def test_rejected_delete_has_no_side_effect():
    pid = authed.post('/api/projects', json={'name': 'conservar'}).json()['id']
    # Sin credencial -> rechazado; el proyecto sigue existiendo.
    assert plain.delete(f'/api/projects/{pid}').status_code == 401
    assert authed.get(f'/api/projects/{pid}').status_code == 200


# ===================================================================
# Cobertura automática del registro de rutas
# ===================================================================
def test_every_route_covered_by_explicit_policy():
    """Inspecciona `app.routes` y falla si una ruta protegida carece de auth.

    Distingue rutas HTTP, WebSocket, documentación y recursos estáticos, y
    clasifica cada ruta en pública / API v1 / documentación / WebSocket /
    protegida por el token. Una ruta nueva sin política explícita es detectada.
    """
    problems: list[str] = []
    static_count = 0
    for route in _iter_routes(app_module.app):
        path = getattr(route, 'path', None)
        name = getattr(route, 'name', None)
        methods = getattr(route, 'methods', None)

        # Recursos estáticos (Mount/StaticFiles) no existen hoy; si aparecen,
        # deben tener una política explícita.
        if getattr(route, '__class__', None).__name__ == 'Mount':
            static_count += 1
            problems.append(f'recurso estático sin política explícita: {path!r}')
            continue

        if methods is None:
            # WebSocket.
            if path == '/ws':
                continue  # autenticación por primer mensaje (probada aparte)
            problems.append(f'WebSocket sin política clara: {path!r}')
            continue

        # Documentación interactiva.
        if name in ('openapi', 'swagger_ui_html', 'swagger_ui_redirect', 'redoc_html'):
            if path not in app_module.DOCS_PATHS:
                problems.append(f'documentación sin proteger: {path!r}')
            continue

        # Públicas.
        if path in app_module.PUBLIC_PATHS:
            continue

        # API v1 (esquema de claves propio; las rutas administrativas usan
        # `require_admin`, que a su vez exige `require_api_key`).
        if path.startswith('/api/v1/'):
            deps = _dep_names(route)
            if path in app_module.PUBLIC_API_V1_PATHS:
                if 'require_api_key' in deps:
                    problems.append(f'api_v1 pública protegida de más: {path!r}')
                continue
            if 'require_api_key' not in deps and 'require_admin' not in deps:
                problems.append(f'api_v1 sin autenticación de clave: {path!r}')
            continue

        # Resto: debe exigir el token de administración (denegado por defecto).
        deps = _dep_names(route)
        if 'require_auth' not in deps:
            problems.append(f'ruta sin require_auth: {methods} {path!r}')

    assert problems == [], problems


def test_public_surface_matches_policy_exactly():
    """La superficie pública real coincide con la política (ni una ruta más).

    Comprobación empírica (no solo estructural): recorre todas las rutas GET y
    verifica que las que responden 200 sin credencial son exactamente las siete
    declaradas públicas. Si se añade accidentalmente una ruta pública nueva, el
    test falla; si una ruta declarada pública deja de responder, también.
    """
    expected = set(app_module.PUBLIC_PATHS) | set(app_module.PUBLIC_API_V1_PATHS)
    public_found: set = set()
    problems: list[str] = []

    for route in _iter_routes(app_module.app):
        methods = getattr(route, 'methods', None)
        path = getattr(route, 'path', None)
        if not methods or 'GET' not in methods or path is None:
            continue
        url = re.sub(r'\{[^}]+\}', 'x', path)
        r = plain.get(url)
        if r.status_code == 200:
            if path not in expected:
                problems.append(
                    f'ruta pública no declarada: {path} (200 sin credencial)')
            public_found.add(path)
        elif path in expected:
            problems.append(
                f'ruta declarada pública no responde 200: {path} -> {r.status_code}')

    missing = expected - public_found
    if missing:
        problems.append(f'rutas públicas no observadas: {sorted(missing)}')

    assert problems == [], problems


def test_public_model_status_is_minimal():
    """`/api/v1/model/status` expone solo disponibilidad y versión."""
    r = plain.get('/api/v1/model/status')
    assert r.status_code == 200
    data = r.json()
    assert 'model' in data and 'loaded' in data
    assert 'software_version' in data and 'model_version' in data
    for field in ('metrics', 'last_error', 'gpu_availability',
                  'session_active', 'loading'):
        assert field not in data, f'campo operativo expuesto: {field}'


# ===================================================================
# WebSocket
# ===================================================================
def test_ws_authorized():
    with plain.websocket_connect('/ws') as ws:
        ws.send_text(json.dumps({'type': 'auth', 'token': TOKEN}))
        assert ws.receive_json() == {'type': 'auth_ok'}
        ws.send_text('ping')
        status = ws.receive_json()
        assert 'model' in status  # datos protegidos solo tras autenticar


def test_ws_invalid_credential():
    with plain.websocket_connect('/ws') as ws:
        ws.send_text(json.dumps({'type': 'auth', 'token': 'incorrecta'}))
        assert ws.receive_json() == {'type': 'auth_error'}


def test_ws_missing_credential_timeout(monkeypatch):
    monkeypatch.setattr(app_module, 'WS_AUTH_TIMEOUT', 0.3)
    with plain.websocket_connect('/ws') as ws:
        assert ws.receive_json() == {'type': 'auth_required'}


def test_ws_no_protected_info_before_auth():
    """Antes de autenticar, el servidor solo envía mensajes de control de auth."""
    with plain.websocket_connect('/ws') as ws:
        ws.send_text(json.dumps({'type': 'auth', 'token': 'incorrecta'}))
        msg = ws.receive_json()
        assert msg == {'type': 'auth_error'}
        assert 'model' not in msg and 'metrics' not in msg


def test_ws_reconnect():
    for _ in range(2):
        with plain.websocket_connect('/ws') as ws:
            ws.send_text(json.dumps({'type': 'auth', 'token': TOKEN}))
            assert ws.receive_json() == {'type': 'auth_ok'}


# ===================================================================
# Límite de subida
# ===================================================================
class _FakeSpool:
    def __init__(self, data: bytes):
        self._data = data

    def read(self, size: int = -1) -> bytes:
        if size < 0 or size >= len(self._data):
            out, self._data = self._data, b''
            return out
        out, self._data = self._data[:size], self._data[size:]
        return out


class _FakeUpload:
    def __init__(self, data: bytes):
        self.file = _FakeSpool(data)


def test_save_upload_cleans_partial_on_413(monkeypatch, tmp_path):
    import server.upload as upload
    monkeypatch.setattr(upload, 'max_upload_bytes', lambda: 10)
    target = tmp_path / 'parcial.wav'

    def fake_mkstemp(suffix=''):
        fd = os.open(str(target), os.O_CREAT | os.O_WRONLY, 0o600)
        return fd, str(target)

    monkeypatch.setattr(upload.tempfile, 'mkstemp', fake_mkstemp)

    with pytest.raises(HTTPException) as exc:
        upload.save_upload(_FakeUpload(b'x' * 100))
    assert exc.value.status_code == 413
    assert not target.exists()  # el parcial se limpió


def test_upload_limit_413_on_route(monkeypatch):
    import server.upload as upload
    monkeypatch.setattr(upload, 'max_upload_bytes', lambda: 100)
    buf = io.BytesIO(b'\x00' * 500)
    r = authed.post('/api/generate', files={'file': ('t.wav', buf, 'audio/wav')})
    assert r.status_code == 413


# ===================================================================
# Documentación interactiva
# ===================================================================
def test_docs_require_auth_when_enabled():
    assert plain.get('/docs').status_code == 401
    assert plain.get('/redoc').status_code == 401
    assert plain.get('/openapi.json').status_code == 401
    assert authed.get('/openapi.json').status_code == 200


def test_docs_disable_env_removes_routes():
    env = dict(os.environ, MAGENTA_DISABLE_DOCS='1')
    env.setdefault('JAX_PLATFORMS', 'cpu')
    code = (
        "import server.app as m\n"
        "paths = [getattr(r, 'path', None) for r in m.app.routes]\n"
        "print('/docs' in paths, '/redoc' in paths, '/openapi.json' in paths)\n"
    )
    r = subprocess.run([sys.executable, '-c', code], env=env,
                       capture_output=True, text=True,
                       cwd=str(Path(app_module.__file__).resolve().parent.parent))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().split() == ['False', 'False', 'False']


# ===================================================================
# Escucha local por defecto y configuración explícita
# ===================================================================
def test_default_host_is_local():
    parser = app_module._build_arg_parser()
    assert parser.parse_args([]).host == '127.0.0.1'


def test_explicit_host_configurable():
    parser = app_module._build_arg_parser()
    assert parser.parse_args(['--host', '0.0.0.0']).host == '0.0.0.0'
    assert parser.parse_args(['--host', '100.64.0.1']).host == '100.64.0.1'


def test_session_manager_audio_host_default_local():
    assert app_module.SessionManager().audio_host == '127.0.0.1'


def test_audio_server_binds_localhost_by_default():
    class _Mock:
        def process_chunk(self, frame):
            return frame

    srv = AudioServer(_Mock(), port=0)
    try:
        host = srv.channel._sock.getsockname()[0]
        assert host == '127.0.0.1'
    finally:
        srv.stop()
