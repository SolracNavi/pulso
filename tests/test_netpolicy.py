"""Política de protección del plano de control remoto.

Verifica, con entornos sintéticos aislados (sin red física real), que:

- Loopback está autorizado (modalidad predeterminada).
- HTTPS está autorizado.
- Una red protegida declarada explícitamente (``MAGENTA_PROTECTED_NETS``)
  autoriza el par declarado.
- Una dirección privada cualquiera **no** se asume protegida por defecto.
- El servidor rechaza (403) la entrega de secretos a un par remoto no protegido,
  con mensaje comprensible.
- El cliente comprueba la política **antes** de enviar secretos.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import server.app as app_module
import transport.netpolicy as netpolicy
from transport.netpolicy import assert_url_protected, is_protected_peer

TOKEN = app_module.AUTH_TOKEN
ADMIN = {'Authorization': f'Bearer {TOKEN}'}


def test_loopback_protected():
    assert is_protected_peer('127.0.0.1', 'http')[0] is True
    assert is_protected_peer('127.0.0.2', 'http')[0] is True
    assert is_protected_peer('::1', 'http')[0] is True


def test_https_protected():
    assert is_protected_peer('203.0.113.5', 'https')[0] is True


def test_declared_protected_net(monkeypatch):
    monkeypatch.setenv('MAGENTA_PROTECTED_NETS', '100.64.0.0/10, 192.168.50.0/24')
    assert is_protected_peer('100.100.1.2', 'http')[0] is True
    assert is_protected_peer('192.168.50.7', 'http')[0] is True


def test_remote_unprotected_rejected():
    ok, reason = is_protected_peer('203.0.113.5', 'http')
    assert ok is False
    assert 'no protegido' in reason


def test_private_ip_not_auto_protected(monkeypatch):
    """Una dirección privada no equivale a una VPN protegida."""
    monkeypatch.delenv('MAGENTA_PROTECTED_NETS', raising=False)
    for host in ('192.168.1.5', '10.0.0.3', '172.16.0.9', '100.64.0.1'):
        assert is_protected_peer(host, 'http')[0] is False, host


def test_assert_url_protected_client_side():
    # Loopback y HTTPS se permiten; HTTP remoto se rechaza sin enviar secretos.
    assert_url_protected('http://127.0.0.1:7860')
    assert_url_protected('https://servidor.ejemplo:7860')
    with pytest.raises(RuntimeError) as exc:
        assert_url_protected('http://192.168.1.5:7860')
    assert 'plano de control remoto sin protección' in str(exc.value)
    assert 'MAGENTA_PROTECTED_NETS' in str(exc.value)


def test_session_start_rejected_on_unprotected_peer(monkeypatch):
    """El servidor aplica su propia política antes de entregar el secreto."""
    monkeypatch.setattr(
        netpolicy, 'is_protected_peer', lambda host, scheme: (False, 'par simulado'))
    client = TestClient(app_module.app)
    r = client.post('/api/session/start', headers=ADMIN, json={})
    assert r.status_code == 403
    detail = r.json()['detail']
    assert 'plano de control remoto sin protección' in detail
    assert 'MAGENTA_PROTECTED_NETS' in detail


def test_secret_bearing_paths_reject_remote(monkeypatch):
    monkeypatch.setattr(
        netpolicy, 'is_protected_peer', lambda host, scheme: (False, 'par simulado'))
    client = TestClient(app_module.app)
    for path, method in (('/api/session/reconnect', 'post'),
                         ('/api/session/remember', 'post'),
                         ('/api/pair', 'post'),
                         # también protege el canje de vinculación (M17).
                         ('/api/pair/redeem', 'post')):
        r = getattr(client, method)(path, headers=ADMIN, json={})
        assert r.status_code == 403, path


def test_non_secret_paths_unaffected(monkeypatch):
    """Las rutas que no entregan secretos no se ven bloqueadas por la política."""
    monkeypatch.setattr(
        netpolicy, 'is_protected_peer', lambda host, scheme: (False, 'par simulado'))
    client = TestClient(app_module.app)
    assert client.get('/api/status', headers=ADMIN).status_code == 200
    assert client.get('/api/v1/health').status_code == 200


def test_client_control_connection_error_clear_message(monkeypatch):
    """Fallo de conexión (servidor apagado) → ``RuntimeError`` claro, sin traceback.

    Al apuntar el cliente a un servidor no disponible,
    ``request_transport_session`` debe traducir el error de red a un mensaje
    comprensible que ``client/audio_client.py`` muestre como ``error: …``.
    """
    import urllib.request
    import client.control as control

    def boom(req, timeout=None):
        raise __import__('urllib.error', fromlist=['URLError']).URLError(
            ConnectionRefusedError(111, 'Connection refused'))

    monkeypatch.setattr(urllib.request, 'urlopen', boom)
    with pytest.raises(RuntimeError) as exc:
        control.request_transport_session('http://127.0.0.1:7860', 'tok-sintetico')
    assert 'servidor no disponible' in str(exc.value)


def test_client_control_calls_policy_before_sending(monkeypatch):
    """``client/control.py`` invoca la política **antes** de enviar credenciales (M18).

    No basta con que la función ``assert_url_protected`` exista: el punto de
    entrada real del cliente debe llamarla. Se sustituye por un centinela que
    lanza una excepción propia; si el cliente la invoca antes de enviar, la
    excepción se propaga sin que se realice ninguna petición HTTP.
    """
    import client.control as control

    def centinela(url):
        raise RuntimeError('política invocada')

    monkeypatch.setattr(control, 'assert_url_protected', centinela)
    with pytest.raises(RuntimeError) as exc:
        control.request_transport_session('http://192.0.2.1:7860', 'tok-sintetico')
    assert 'política invocada' in str(exc.value)
