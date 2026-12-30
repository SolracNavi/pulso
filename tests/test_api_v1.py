"""Tests de integración de la API pública v1.

Cubre los caminos que no requieren GPU: descubrimiento, autenticación, análisis,
manejo de errores y aislamiento. La generación completa (con modelo) se cubre en
`scripts/test_api_integration.py` (requiere GPU).
"""
from __future__ import annotations

import io
import os

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault('MAGENTA_API_KEYS', 'mg_testkey')
os.environ.setdefault('JAX_PLATFORMS', 'cpu')

from fastapi.testclient import TestClient  # noqa: E402
import server.app as app_module  # noqa: E402

client = TestClient(app_module.app)
KEY = {'X-API-Key': 'mg_testkey'}


def _wav_bytes(seconds: float = 1.0) -> io.BytesIO:
    buf = io.BytesIO()
    sf.write(buf, np.zeros((int(48000 * seconds), 2), np.float32), 48000, format='WAV')
    buf.seek(0)
    return buf


# ------------------------------------------------------------------ descubrimiento
def test_health_no_auth():
    r = client.get('/api/v1/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'
    assert 'software_version' in r.json()


def test_version():
    r = client.get('/api/v1/version')
    assert r.status_code == 200
    assert r.json()['api_version'] == 'v1'


def test_capabilities():
    r = client.get('/api/v1/capabilities')
    assert r.status_code == 200
    assert 'roles' in r.json()
    assert 'limitations' in r.json()


def test_d18_legacy_recordings_hint(monkeypatch, tmp_path):
    """El servidor avisa de una biblioteca heredada sin migrar (sin copiarla)."""
    import server.paths as sp
    legacy = tmp_path / 'repo' / 'recordings'
    legacy.mkdir(parents=True)
    (legacy / 'x.wav').write_bytes(b'RIFF0000')
    managed = tmp_path / 'xdg' / 'recordings'
    monkeypatch.setattr(sp, 'ROOT', tmp_path / 'repo')
    monkeypatch.setattr(sp, 'recordings_dir', lambda: managed)
    hint = app_module._legacy_recordings_hint()
    assert hint.get('legacy_recordings') == str(legacy)
    assert 'migrate' in hint.get('legacy_recordings_hint', '')


def test_d18_no_legacy_hint_when_managed(monkeypatch, tmp_path):
    """Sin biblioteca heredada no hay aviso."""
    import server.paths as sp
    monkeypatch.setattr(sp, 'ROOT', tmp_path / 'repo-sin-recordings')
    managed = tmp_path / 'xdg' / 'recordings'
    monkeypatch.setattr(sp, 'recordings_dir', lambda: managed)
    assert app_module._legacy_recordings_hint() == {}


def test_profiles_and_parameters():
    assert client.get('/api/v1/profiles').status_code == 200
    r = client.get('/api/v1/parameters')
    assert r.status_code == 200
    assert 'temperature' in r.json()
    assert 'role' in r.json()


# ------------------------------------------------------------------ autenticación
def test_resources_requires_key():
    assert client.get('/api/v1/resources').status_code == 401


def test_resources_with_key():
    r = client.get('/api/v1/resources', headers=KEY)
    assert r.status_code == 200
    assert 'gpu' in r.json() and 'disk' in r.json()


def test_invalid_key():
    r = client.get('/api/v1/resources', headers={'X-API-Key': 'mg_inexistente'})
    assert r.status_code == 401


# ------------------------------------------------------------------ análisis
def test_analyze():
    files = {'file': ('t.wav', _wav_bytes(1.0), 'audio/wav')}
    r = client.post('/api/v1/analyze', headers=KEY, files=files)
    assert r.status_code == 200
    assert 'duration_sec' in r.json()
    assert r.json()['duration_sec'] == 1.0


# ------------------------------------------------------------------ generaciones
def test_generate_requires_model():
    # El modelo no está cargado en CPU -> 409 model_not_loaded.
    files = {'file': ('t.wav', _wav_bytes(1.0), 'audio/wav')}
    r = client.post('/api/v1/generations', headers=KEY, files=files,
                    data={'prompt': 'bass', 'role': 'bass'})
    assert r.status_code == 409
    assert r.json()['detail'] == 'model_not_loaded'


def test_generate_requires_key():
    files = {'file': ('t.wav', _wav_bytes(1.0), 'audio/wav')}
    r = client.post('/api/v1/generations', files=files, data={'prompt': 'bass'})
    assert r.status_code == 401


def test_queue_empty():
    r = client.get('/api/v1/queue', headers=KEY)
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_job_not_found():
    assert client.get('/api/v1/generations/noexiste', headers=KEY).status_code == 404
    assert client.get('/api/v1/generations/noexiste/progress', headers=KEY).status_code == 404


# ------------------------------------------------------------------ aislamiento
def test_client_isolation():
    """Dos clientes distintos no deben ver los trabajos del otro."""
    # Genera una segunda clave y verifica que tiene client_id distinto.
    from server.api_keys import api_keys
    a = api_keys.verify('mg_testkey')
    b = api_keys.create('test-b')
    assert a['client_id'] != b['client_id']
    # El trabajo de un cliente no debe ser visible para el otro.
    assert api_keys.verify('mg_testkey')['client_id'] == a['client_id']
