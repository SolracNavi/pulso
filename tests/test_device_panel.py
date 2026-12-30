"""Administración de dispositivos desde la interfaz (backend).

Cubre los permisos reales del backend y la construcción de enlaces de
vinculación:

- Solo el administrador principal lista y revoca dispositivos de otros.
- Una sesión de dispositivo puede revocarse a sí misma (cierre/desvinculación)
  pero no a otros dispositivos.
- ``/api/status`` informa ``is_primary_admin`` para que el frontend muestre las
  funciones administrativas solo a quien corresponde.
- El enlace de vinculación usa ``MAGENTA_EXTERNAL_URL`` cuando está configurada
  explícitamente, y loopback en caso contrario; nunca deduce una dirección
  remota de cabeceras del navegador.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

import server.app as app_module

TOKEN = app_module.AUTH_TOKEN
ADMIN = {'Authorization': f'Bearer {TOKEN}'}
plain = TestClient(app_module.app)
authed = TestClient(app_module.app, headers=ADMIN)


def _device():
    """Crea una sesión de dispositivo sintética y devuelve su dict + cabeceras."""
    body = authed.post('/api/session/remember', json={'label': 'telefono'}).json()
    return body, {'Authorization': f"Bearer {body['token']}"}


def test_status_reports_primary_admin():
    st = authed.get('/api/status').json()
    assert st['is_primary_admin'] is True
    _, h = _device()
    st_dev = plain.get('/api/status', headers=h).json()
    assert st_dev['is_primary_admin'] is False


def test_device_cannot_list_devices():
    _, h = _device()
    assert plain.get('/api/session/devices', headers=h).status_code == 403
    # El administrador principal sí puede listar.
    assert authed.get('/api/session/devices').status_code == 200


def test_device_can_revoke_itself_only():
    a, ha = _device()
    b, hb = _device()
    # Un dispositivo no puede revocar a otro.
    assert plain.delete(f"/api/session/devices/{b['id']}", headers=ha).status_code == 403
    # Pero puede revocarse a sí mismo.
    assert plain.delete(f"/api/session/devices/{a['id']}", headers=ha).status_code == 200
    assert plain.get('/api/status', headers=ha).status_code == 401


def test_pair_link_uses_request_origin_by_default():
    r = authed.post('/api/pair').json()
    # Sin MAGENTA_EXTERNAL_URL, el enlace usa el origen de la petición (aquí el
    # host sintético de TestClient) y no se marca como dirección externa.
    assert r['pairing_url'].startswith('http://testserver/#pair=')
    assert r['external_configured'] is False


def test_url_loopback_detection():
    assert app_module._url_is_loopback('http://127.0.0.1:7860/#pair=x') is True
    assert app_module._url_is_loopback('http://localhost/#pair=x') is True
    assert app_module._url_is_loopback('http://[::1]:7860/#pair=x') is True
    assert app_module._url_is_loopback('http://192.168.1.50/#pair=x') is False
    assert app_module._url_is_loopback('https://jam.example.com/#pair=x') is False


def test_pair_link_uses_configured_external_url(monkeypatch):
    monkeypatch.setenv('MAGENTA_EXTERNAL_URL', 'https://jam.example.com')
    r = authed.post('/api/pair').json()
    assert r['pairing_url'].startswith('https://jam.example.com/#pair=')
    assert r['loopback'] is False
    assert r['external_configured'] is True


def test_revoked_device_disappears_from_list():
    dev, _ = _device()
    listed = authed.get('/api/session/devices').json()
    assert any(d['id'] == dev['id'] for d in listed)
    authed.delete(f"/api/session/devices/{dev['id']}")
    # Una vez revocado, el dispositivo deja de aparecer como autorizado.
    listed2 = authed.get('/api/session/devices').json()
    assert not any(d['id'] == dev['id'] for d in listed2)


def test_pair_link_never_leaks_admin_token():
    r = authed.post('/api/pair').json()
    assert TOKEN not in r['pairing_url']
    # El enlace lleva únicamente el código de vinculación temporal.
    code = r['pairing_url'].split('=', 1)[1]
    assert code and '#' in r['pairing_url']
    assert TOKEN not in code
