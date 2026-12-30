"""Resolución coherente de nombres de servidor.

Verifica, sin red física real (``localhost`` es la única resolución real del
sistema; el resto se simula con ``getaddrinfo``), que:

- Un nombre se resuelve una sola vez y se valida con la política de red.
- Las direcciones IP literales se conservan (compatibilidad previa).
- Un nombre con varias direcciones solo se acepta si TODAS están protegidas.
- Un nombre que no resuelve se rechaza con un mensaje claro.
- Se elige una dirección coherente (IPv4 preferente) para HTTP y UDP.
- HTTPS se preserva (validación TLS) y no aplica la política de red, aunque sí
  resuelve para el destino UDP coherente.
"""
from __future__ import annotations

import socket

import pytest

import transport.netpolicy as netpolicy
from transport.hosts import (is_ip_literal, pick_coherent_address,
                             resolve_host_addresses)


def _fake_getaddrinfo(mapping: dict[str, list[str]]):
    def fake(host, port, *args, **kwargs):
        if host in mapping:
            return [(socket.AF_INET, socket.SOCK_DGRAM, 17, '', (ip, 0))
                    for ip in mapping[host]]
        raise socket.gaierror('Name or service not known')
    return fake


def test_ip_literal_passthrough():
    assert resolve_host_addresses('127.0.0.1') == ['127.0.0.1']
    assert resolve_host_addresses('::1') == ['::1']
    assert is_ip_literal('127.0.0.1') is True
    assert is_ip_literal('localhost') is False


def test_localhost_resolves_to_loopback_ipv4():
    addrs = resolve_host_addresses('localhost')
    assert '127.0.0.1' in addrs
    assert netpolicy.resolve_protected_host('localhost', 'http') == '127.0.0.1'


def test_pick_prefers_ipv4():
    assert pick_coherent_address(['::1', '127.0.0.1']) == '127.0.0.1'
    assert pick_coherent_address(['::1']) == '::1'


def test_resolve_protected_host_ip_literal():
    assert netpolicy.resolve_protected_host('127.0.0.1', 'http') == '127.0.0.1'


def test_unresolvable_name_raises(monkeypatch):
    monkeypatch.setattr(socket, 'getaddrinfo', _fake_getaddrinfo({}))
    with pytest.raises(RuntimeError) as exc:
        resolve_host_addresses('nombre-inexistente.invalid')
    assert 'no se pudo resolver' in str(exc.value)


def test_multiple_all_authorized(monkeypatch):
    monkeypatch.setattr(
        socket, 'getaddrinfo',
        _fake_getaddrinfo({'sintetico.loopback': ['127.0.0.1', '127.0.0.2']}))
    assert netpolicy.resolve_protected_host('sintetico.loopback', 'http') == '127.0.0.1'
    # La política acepta el nombre (todas las direcciones son loopback).
    netpolicy.assert_url_protected('http://sintetico.loopback:7860')


def test_multiple_with_unauthorized_rejected(monkeypatch):
    monkeypatch.setattr(
        socket, 'getaddrinfo',
        _fake_getaddrinfo({'sintetico.mixto': ['127.0.0.1', '192.0.2.10']}))
    with pytest.raises(RuntimeError) as exc:
        netpolicy.resolve_protected_host('sintetico.mixto', 'http')
    assert 'plano de control remoto sin protección' in str(exc.value)
    assert 'MAGENTA_PROTECTED_NETS' in str(exc.value)


def test_https_preserved_and_resolves_for_udp(monkeypatch):
    """HTTPS no aplica la política de red (TLS) pero sigue resolviendo para UDP."""
    monkeypatch.setattr(
        socket, 'getaddrinfo',
        _fake_getaddrinfo({'sintetico.https': ['127.0.0.1', '203.0.113.5']}))
    # No rechaza por política aunque incluya una dirección no protegida.
    assert netpolicy.resolve_protected_host('sintetico.https', 'https') == '127.0.0.1'
    # La comprobación de URL con https no intenta resolver (validación TLS intacta).
    netpolicy.assert_url_protected('https://servidor.ejemplo:7860')


def test_assert_url_protected_accepts_localhost():
    netpolicy.assert_url_protected('http://localhost:7860')
