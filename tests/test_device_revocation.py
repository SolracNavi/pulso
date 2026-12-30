"""Revocación efectiva de dispositivos.

Regresión: el canje de un código de vinculación entregaba
el token administrativo permanente y la rotación del token no invalidaba los
dispositivos recordados. Estas pruebas verifican, con credenciales y dispositivos
sintéticos, que:

- El canje produce una credencial propia, independiente y revocable (no el token
  permanente).
- Un dispositivo vinculado/recordado NO puede emitir códigos ni crear sesiones.
- La revocación individual y la revocación de todos los dispositivos tienen
  efectos inmediatos sobre la autorización.
- La rotación del token administrativo invalida el token anterior, los
  dispositivos y los códigos de vinculación pendientes.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

import server.app as app_module

REPO = Path(app_module.__file__).resolve().parent.parent
TOKEN = app_module.AUTH_TOKEN
ADMIN = {'Authorization': f'Bearer {TOKEN}'}
plain = TestClient(app_module.app)
authed = TestClient(app_module.app, headers=ADMIN)


def _device_headers(token: str) -> dict:
    return {'Authorization': f'Bearer {token}'}


# ---------------------------------------------------------------------------
# Independencia de la credencial del dispositivo
# ---------------------------------------------------------------------------
def test_redeem_produces_revocable_device_session():
    code = authed.post('/api/pair').json()['pairing_url'].split('=', 1)[1]
    r = plain.post('/api/pair/redeem', json={'code': code})
    assert r.status_code == 200
    body = r.json()
    assert body['token'] != TOKEN
    assert body['id'].startswith('ds_')
    # Autentica la web pero no es el token permanente.
    assert plain.get('/api/status', headers=_device_headers(body['token'])).status_code == 200
    # Es administrable: aparece en el listado y se puede revocar individualmente.
    listed = authed.get('/api/session/devices').json()
    assert any(d['id'] == body['id'] for d in listed)
    assert authed.delete(f"/api/session/devices/{body['id']}").json() == {'revoked': True}
    assert plain.get('/api/status', headers=_device_headers(body['token'])).status_code == 401


def test_device_cannot_issue_codes_nor_remember():
    dev = authed.post('/api/session/remember', json={'label': 'telefono'}).json()
    h = _device_headers(dev['token'])
    # La sesión de dispositivo autentica las funciones musicales de la web...
    assert plain.get('/api/status', headers=h).status_code == 200
    # ...pero no puede emitir códigos de vinculación ni crear nuevas sesiones.
    assert plain.post('/api/pair', headers=h).status_code == 403
    assert plain.post('/api/session/remember', json={'label': 'x'}, headers=h).status_code == 403
    # Tampoco puede revocar todos los dispositivos.
    assert plain.delete('/api/session/devices', headers=h).status_code == 403


def test_revoke_all_devices_keeps_admin_token():
    a = authed.post('/api/session/remember', json={}).json()
    b = authed.post('/api/session/remember', json={}).json()
    assert plain.get('/api/status', headers=_device_headers(a['token'])).status_code == 200

    r = authed.delete('/api/session/devices')
    assert r.status_code == 200
    assert r.json() == {'revoked_all': True}

    assert plain.get('/api/status', headers=_device_headers(a['token'])).status_code == 401
    assert plain.get('/api/status', headers=_device_headers(b['token'])).status_code == 401
    # Las claves de API y el token administrativo no dependen de la revocación.
    assert authed.get('/api/status').status_code == 200


def test_individual_revoke_is_immediate():
    dev = authed.post('/api/session/remember', json={}).json()
    h = _device_headers(dev['token'])
    assert plain.get('/api/status', headers=h).status_code == 200
    assert authed.delete(f"/api/session/devices/{dev['id']}").status_code == 200
    assert plain.get('/api/status', headers=h).status_code == 401


# ---------------------------------------------------------------------------
# Rotación del token administrativo (aislada en un subproceso)
# ---------------------------------------------------------------------------
def _proc_env(tmp_path: Path) -> dict:
    env = {
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'HOME': str(tmp_path / 'home'),
        'XDG_STATE_HOME': str(tmp_path / 'xdg-state'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
        'JAX_PLATFORMS': 'cpu',
        'MAGENTA_AUTH_TOKEN': 'token-administrativo-sintetico',
        'MAGENTA_AUTH_TOKEN_PATH': str(tmp_path / 'creds' / 'auth_token'),
        'MAGENTA_DEVICE_SESSIONS_PATH': str(tmp_path / 'creds' / 'device_sessions.json'),
        'MAGENTA_API_KEYS_PATH': str(tmp_path / 'creds' / 'api_keys.json'),
        'MAGENTA_STATE_DIR': str(tmp_path / 'state'),
        'MAGENTA_CREDENTIALS_DIR': str(tmp_path / 'state' / 'credentials'),
        'MAGENTA_RECORDINGS_DIR': str(tmp_path / 'recordings'),
        'MAGENTA_CONFIG_DIR': str(tmp_path / 'configs'),
        'MAGENTA_API_KEYS': '',
        'MAGENTA_ADMIN_API_KEY': '',
    }
    for d in ('home', 'xdg-state', 'creds', 'recordings', 'configs'):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    return env


def test_rotation_invalidates_token_devices_and_codes(tmp_path):
    env = _proc_env(tmp_path)
    code = (
        'import server.app as m\n'
        'm.ensure_auth_token(rotate=False)\n'
        'old = m.AUTH_TOKEN\n'
        'dev = m.device_sessions.mint("dispositivo")\n'
        'pcode = m.pairing.issue()["code"]\n'
        'assert m._verify_admin_token(old) is True\n'
        'assert m.device_sessions.verify(dev["token"]) is not None\n'
        'assert m.pairing.redeem(pcode) is True\n'
        'm.ensure_auth_token(rotate=True)\n'
        'new = m.AUTH_TOKEN\n'
        'print(new != old)\n'
        'print(m._verify_admin_token(old))\n'
        'print(m._verify_admin_token(new))\n'
        'print(m.device_sessions.verify(dev["token"]) is None)\n'
        'print(m.pairing.redeem(pcode))\n'
    )
    r = subprocess.run([sys.executable, '-c', code], cwd=str(REPO), env=env,
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.strip().splitlines()
    # new != old, old invalidado, new válido, dispositivo invalidado, código
    # pendiente consumido/ya no canjeable (redeem devuelve False la 2ª vez).
    assert lines[0] == 'True'   # token nuevo distinto
    assert lines[1] == 'False'  # token anterior rechazado
    assert lines[2] == 'True'   # token nuevo aceptado
    assert lines[3] == 'True'   # dispositivo recordado invalidado
    assert lines[4] == 'False'  # código de vinculación ya no canjea


def test_rotation_invalidates_pending_unredeemed_codes(tmp_path):
    """Rotar el token invalida códigos **pendientes** (aún no canjeados), no solo los ya consumidos.

    Cubre la mutación M10 (rotar sin borrar códigos pendientes): un código emitido
    y nunca canjeado debe quedar inutilizable tras la rotación.
    """
    env = _proc_env(tmp_path)
    code = (
        'import server.app as m\n'
        'm.ensure_auth_token(rotate=False)\n'
        'pcode = m.pairing.issue()["code"]\n'
        'assert m.pairing.redeem("codigo-que-no-existe") is False\n'
        'assert pcode in m.pairing._codes\n'  # pendiente, aún sin canjear
        'm.ensure_auth_token(rotate=True)\n'
        'print(pcode in m.pairing._codes)\n'
        'print(m.pairing.redeem(pcode))\n'
    )
    r = subprocess.run([sys.executable, '-c', code], cwd=str(REPO), env=env,
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.strip().splitlines()
    assert lines[0] == 'False'  # la rotación retiró el código pendiente
    assert lines[1] == 'False'  # el código pendiente ya no canjea


def test_ws_closes_after_device_revocation():
    """Un WebSocket autenticado se cierra (1008) al revocar el dispositivo (M12)."""
    import json as _json
    from starlette.websockets import WebSocketDisconnect

    dev = authed.post('/api/session/remember', json={'label': 'ws-revocable'}).json()
    token = dev['token']
    with plain.websocket_connect('/ws') as ws:
        ws.send_text(_json.dumps({'type': 'auth', 'token': token}))
        assert ws.receive_json() == {'type': 'auth_ok'}
        ws.send_text('ping')
        first = ws.receive_json()
        assert 'model' in first  # ya autenticado, entrega estado protegido
        # Revocar el dispositivo mientras la conexión sigue abierta.
        assert authed.delete(f"/api/session/devices/{dev['id']}").json() == {'revoked': True}
        ws.send_text('ping')
        # Consumir el estado que quedó en vuelo antes de la revocación.
        ws.receive_json()
        # La siguiente iteración comprueba la credencial y cierra con 1008.
        try:
            ws.receive_json()
            raise AssertionError('el WebSocket no se cerró tras la revocación')
        except WebSocketDisconnect as e:
            assert e.code == 1008
