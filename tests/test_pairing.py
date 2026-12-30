"""Vinculación de dispositivos con código de un solo uso."""
from __future__ import annotations

from urllib.parse import urlsplit

from fastapi.testclient import TestClient

import server.app as app_module
from server.pairing import PairingManager

TOKEN = app_module.AUTH_TOKEN
ADMIN = {'Authorization': f'Bearer {TOKEN}'}
plain = TestClient(app_module.app)
authed = TestClient(app_module.app, headers=ADMIN)


def _code_from_url(url: str) -> str:
    fragment = urlsplit(url).fragment  # 'pair=<code>'
    return fragment.split('=', 1)[1]


def test_pair_requires_admin_token():
    assert plain.post('/api/pair').status_code == 401


def test_pair_issue_and_redeem_creates_device_session():
    r = authed.post('/api/pair')
    assert r.status_code == 200
    data = r.json()
    assert '#pair=' in data['pairing_url']
    assert data['expires_in'] > 0

    code = _code_from_url(data['pairing_url'])
    r2 = plain.post('/api/pair/redeem', json={'code': code})
    assert r2.status_code == 200
    body = r2.json()
    # El canje NUNCA entrega el token administrativo permanente; produce
    # una sesión de dispositivo propia, independiente y revocable.
    assert body['token'] != TOKEN
    assert body['id'].startswith('ds_')
    assert plain.get('/api/status',
                     headers={'Authorization': f"Bearer {body['token']}"}).status_code == 200
    listed = authed.get('/api/session/devices').json()
    assert any(d['id'] == body['id'] for d in listed)


def test_pair_code_is_single_use():
    r = authed.post('/api/pair')
    code = _code_from_url(r.json()['pairing_url'])

    assert plain.post('/api/pair/redeem', json={'code': code}).status_code == 200
    # El segundo uso falla.
    assert plain.post('/api/pair/redeem', json={'code': code}).status_code == 401


def test_pair_invalid_code_rejected():
    assert plain.post('/api/pair/redeem', json={'code': 'inexistente'}).status_code == 401
    assert plain.post('/api/pair/redeem', json={'code': ''}).status_code == 401


def test_pair_codes_are_random_and_independent():
    a = authed.post('/api/pair').json()['pairing_url']
    b = authed.post('/api/pair').json()['pairing_url']
    assert a != b


def test_pairing_manager_expiry_and_revoke():
    # TTL vencido: el código ya no canjea.
    expired = PairingManager(ttl_sec=-1)
    code = expired.issue()['code']
    assert expired.redeem(code) is False

    # revoke_all invalida todos los activos.
    pm = PairingManager()
    code2 = pm.issue()['code']
    assert pm.redeem(code2) is True
    code3 = pm.issue()['code']
    pm.revoke_all()
    assert pm.redeem(code3) is False
