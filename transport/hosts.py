"""Resolución coherente de nombres de servidor (compartida por control y transporte).

La resolución de un nombre de servidor debe hacerse **una sola vez** y la
dirección obtenida debe reutilizarse de forma coherente para el plano de control
HTTP y para el transporte UDP. Este módulo aporta la fuente única de esa
resolución, sin dependencias externas (solo la biblioteca estándar), para que:

- ``transport/netpolicy.py`` valide la política de red sobre las direcciones resueltas.
- ``transport/channel.py`` fije el destino UDP a la misma dirección coherente.

No se resuelven nombres que no puedan resolverse: se lanza ``RuntimeError`` con
un mensaje claro, en lugar de enviar credenciales o paquetes a un destino
desconocido.
"""
from __future__ import annotations

import ipaddress
import socket


def is_ip_literal(host: str) -> bool:
    """True si ``host`` es una dirección IP literal (IPv4 o IPv6), no un nombre."""
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def resolve_host_addresses(host: str) -> list[str]:
    """Devuelve las direcciones IP únicas (IPv4 e IPv6) de ``host``.

    Una IP literal se devuelve tal cual (sin resolución). Un nombre se resuelve
    con ``getaddrinfo``; si no resuelve a ninguna dirección, se lanza
    ``RuntimeError`` (no se aceptan destinos sin resolver).
    """
    if is_ip_literal(host):
        return [host]
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_DGRAM)
    except socket.gaierror as exc:
        raise RuntimeError(f'no se pudo resolver el nombre de servidor: {host}') from exc
    addresses: list[str] = []
    for info in infos:
        ip = info[4][0]
        if ip not in addresses:
            addresses.append(ip)
    if not addresses:
        raise RuntimeError(f'no se pudo resolver el nombre de servidor: {host}')
    return addresses


def pick_coherent_address(addresses: list[str]) -> str:
    """Elige una dirección coherente: IPv4 preferentemente, si no la primera.

    El transporte UDP v3 (``transport/channel.py``) usa sockets IPv4; preferir
    IPv4 evita que un nombre como ``localhost`` (que resuelve a ``::1`` y a
    ``127.0.0.1``) deje al cliente conectado por HTTP pero sin audio UDP. Si solo
    hay direcciones IPv6, se devuelve la primera (el control HTTP puede usarla;
    el transporte UDP IPv6 queda fuera de las capacidades actuales del proyecto).
    """
    for addr in addresses:
        if ':' not in addr:  # IPv4
            return addr
    return addresses[0]


def normalize_remote_host(host: str) -> str:
    """Devuelve una dirección IP coherente para ``host`` (destino UDP).

    Reutiliza la misma selección que el plano de control, de modo que HTTP y UDP
    coinciden sin resoluciones posteriores independientes.
    """
    return pick_coherent_address(resolve_host_addresses(host))
