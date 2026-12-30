"""Shim de compatibilidad para la política de red.

La implementación vive en `transport/netpolicy.py` (módulo neutral compartido por
servidor y cliente). Este archivo se conserva solo para no romper importaciones
legadas (`from server import netpolicy`); reexporta la misma interfaz pública.
"""
from transport.netpolicy import *  # noqa: F401,F403
from transport.netpolicy import (  # noqa: F401
    assert_url_protected,
    is_protected_peer,
    protected_networks,
    resolve_protected_host,
)
