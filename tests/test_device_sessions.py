"""Dispositivos recordados: sesiones independientes, revocables y con vencimiento."""
from __future__ import annotations

from fastapi.testclient import TestClient

import server.app as app_module
from server.device_sessions import DeviceSessionStore

TOKEN = app_module.AUTH_TOKEN
ADMIN = {'Authorization': f'Bearer {TOKEN}'}
plain = TestClient(app_module.app)
authed = TestClient(app_module.app, headers=ADMIN)


def test_remember_requires_auth():
    assert plain.post('/api/session/remember', json={}).status_code == 401


def test_remember_mints_revocable_session():
    r = authed.post('/api/session/remember', json={'label': 'telefono'})
    assert r.status_code == 200
    body = r.json()
    assert body['id'].startswith('ds_')
    assert body['token']
    assert body['expires_at'] > 0

    device_headers = {'Authorization': f"Bearer {body['token']}"}
    # El token de dispositivo autentica las rutas web.
    assert plain.get('/api/status', headers=device_headers).status_code == 200
    # Pero NO autoriza la API v1 (credenciales separadas).
    assert plain.get('/api/v1/resources', headers=device_headers).status_code == 401

    # El listado no expone el token.
    listed = authed.get('/api/session/devices').json()
    assert any(d['id'] == body['id'] for d in listed)
    assert body['token'] not in str(listed)

    # Revocación por id: el token deja de autenticar.
    assert authed.delete(f"/api/session/devices/{body['id']}").json() == {'revoked': True}
    assert plain.get('/api/status', headers=device_headers).status_code == 401


def test_admin_token_and_device_token_are_distinct():
    r = authed.post('/api/session/remember', json={})
    dev = r.json()['token']
    assert dev != TOKEN


def test_device_sessions_store_persistence_and_permissions(tmp_path):
    p = tmp_path / 'creds' / 'device_sessions.json'
    s = DeviceSessionStore(p, ttl_sec=3600)
    out = s.mint('test')
    assert s.verify(out['token']) is not None
    assert (p.stat().st_mode & 0o777) == 0o600
    assert (p.parent.stat().st_mode & 0o777) == 0o700
    # El token completo no se persiste.
    assert out['token'] not in p.read_text()

    # Persistencia: una instancia nueva (equivalente a reiniciar) la recuerda.
    s2 = DeviceSessionStore(p, ttl_sec=3600)
    assert s2.verify(out['token']) is not None


def test_device_sessions_expiry_and_revoke(tmp_path):
    # TTL vencido: verify falla.
    s = DeviceSessionStore(tmp_path / 'a.json', ttl_sec=-1)
    out = s.mint('x')
    assert s.verify(out['token']) is None

    # Revocación explícita.
    s2 = DeviceSessionStore(tmp_path / 'b.json', ttl_sec=3600)
    out2 = s2.mint('y')
    assert s2.verify(out2['token']) is not None
    assert s2.revoke(out2['id']) is True
    assert s2.verify(out2['token']) is None
    assert s2.revoke('inexistente') is False
