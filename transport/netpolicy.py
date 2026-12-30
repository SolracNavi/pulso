"""Política centralizada de protección del plano de control.

Módulo **neutral** compartido por servidor y cliente: vive en `transport/` para
que el cliente ligero no dependa del paquete `server/`. (`server/netpolicy.py`
es un shim de compatibilidad que reexporta este módulo.)

El plano de control HTTP entrega secretos (credenciales efímeras de transporte
UDP, sesiones de dispositivo y códigos de vinculación). Para no exponerlos por
un canal remoto sin protección, cada entrega consulta ``is_protected_peer`` antes
de responder y el cliente consulta ``assert_url_protected`` antes de enviarlos.

Reglas (denegado por defecto):

- **Loopback** (``127.0.0.0/8``, ``::1``): permitido; el sistema protege el canal.
- **HTTPS** (``scheme == 'https'``): permitido; el transporte está cifrado.
- **Red protegida declarada explícitamente** con ``MAGENTA_PROTECTED_NETS``
  (lista de CIDR separada por comas, p. ej. ``100.64.0.0/10`` para Tailscale):
  permitido.
- Cualquier otra combinación: denegado con mensaje claro.

No se confía en cabeceras de proxy (``X-Forwarded-For``/``X-Forwarded-Proto``)
para decidir: se usa el par TCP real (``scope['client']``) y el esquema real de
la conexión. ``--host`` no es autorización suficiente por sí solo.

No introduce dependencias: solo la biblioteca estándar.
"""
from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlsplit

from transport.hosts import pick_coherent_address, resolve_host_addresses

_LOOPBACK_V4 = ipaddress.ip_network('127.0.0.0/8')
_LOOPBACK_V6 = ipaddress.ip_network('::1/128')

# Starlette's TestClient usa este centinela no-IP como dirección del par; los
# servidores ASGI reales (uvicorn) siempre entregan una dirección IP. Se trata
# como entorno de prueba protegido (en proceso), nunca como una IP remota.
_TEST_PEER = 'testclient'


def protected_networks() -> list:
    """Redes declaradas en ``MAGENTA_PROTECTED_NETS`` (CIDR, separadas por comas).

    Las entradas malformadas se ignoran (no desactivan la política; solo no
    aportan una red protegida adicional).
    """
    nets = []
    for raw in os.environ.get('MAGENTA_PROTECTED_NETS', '').split(','):
        raw = raw.strip()
        if not raw:
            continue
        try:
            nets.append(ipaddress.ip_network(raw, strict=False))
        except ValueError:
            continue
    return nets


def is_protected_peer(host: str | None, scheme: str | None) -> tuple[bool, str]:
    """Decide si un par del plano de control es un canal protegido para secretos.

    Devuelve ``(permitido, motivo)``. ``host`` es la dirección IP del par (o el
    centinela de TestClient); ``scheme`` es el esquema de la conexión.
    """
    if scheme == 'https':
        return True, 'https'
    if not host:
        return False, 'no se pudo determinar el par remoto'
    if host == _TEST_PEER:
        return True, 'entorno de prueba (TestClient)'
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False, 'par remoto no resoluble'
    if ip.version == 4 and ip in _LOOPBACK_V4:
        return True, 'loopback'
    if ip.version == 6 and ip in _LOOPBACK_V6:
        return True, 'loopback'
    for net in protected_networks():
        if ip in net:
            return True, 'red protegida declarada'
    return False, 'par remoto no protegido'


def resolve_protected_host(host: str, scheme: str = 'http') -> str:
    """Resuelve ``host`` a una dirección IP coherente y **validada** por la política.

    Es la operación central de El nombre se resuelve una sola vez, se exige
    que **todas** las direcciones resueltas estén protegidas por la política (un
    destino ambiguo con alguna dirección no autorizada se rechaza) y se devuelve
    una dirección coherente para reutilizarla en HTTP y UDP. No se aceptan nombres
    que no resuelvan.

    - Para ``http``: cada dirección resuelta debe ser loopback o pertenecer a una
      red declarada en ``MAGENTA_PROTECTED_NETS``; si no, se lanza ``RuntimeError``.
    - Para ``https``: el canal ya está cifrado (TLS), de modo que no se aplica la
      política de red; aun así se resuelve para devolver la dirección de transporte
      coherente (el audio UDP sigue necesitando una dirección).
    """
    addresses = resolve_host_addresses(host)
    if scheme.lower() != 'https':
        for addr in addresses:
            ok, reason = is_protected_peer(addr, scheme)
            if not ok:
                raise RuntimeError(
                    'plano de control remoto sin protección: no se envían '
                    f'credenciales por {scheme or "http"} hacia {host} '
                    f'({addr}: {reason}). Declará MAGENTA_PROTECTED_NETS o '
                    'usá HTTPS/Tailscale.')
    return pick_coherent_address(addresses)


def assert_url_protected(base_url: str) -> None:
    """Lanza ``RuntimeError`` si ``base_url`` no es un canal protegido (cliente).

    El cliente comprueba la política **antes** de enviar credenciales por el
    plano de control, de modo que nunca se envían secretos por HTTP remoto
    convencional sin protección. Admite nombres de servidor (p. ej. ``localhost``)
    resolviéndolos una vez y validando todas sus direcciones.
    """
    parts = urlsplit(base_url)
    scheme = (parts.scheme or 'http').lower()
    if scheme == 'https':
        return
    host = parts.hostname
    if not host:
        raise RuntimeError(
            'plano de control remoto sin protección: la URL no tiene un host '
            'resoluble. Declará MAGENTA_PROTECTED_NETS o usá HTTPS/Tailscale.')
    resolve_protected_host(host, scheme)
