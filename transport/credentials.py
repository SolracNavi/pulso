"""Credenciales efímeras del transporte UDP v3.

Este módulo contiene la generación y el manejo de las **credenciales de
transporte** (identidad de flujo + clave efímera) y la derivación de las claves
de dirección. No contiene criptografía propia: usa únicamente

- ``secrets`` (generador criptográficamente seguro del sistema) para la
  identidad y la clave, y
- ``hmac``/``hashlib`` (HMAC-SHA256) como PRF para derivar dos claves de
  dirección independientes a partir de la clave maestra.

La clave maestra es **efímera**: se genera por sesión, se entrega una sola vez
al cliente autorizado por el plano de control y **no se persiste** en archivos
del proyecto. El ``stream_id`` es un identificador de flujo de 64 bits **no
secreto** (distingue sesiones y evita colisiones/mezclas accidentales); la
autenticidad la aporta la clave, no el identificador.

## Diferenciación explícita de propiedades

- **Identidad de sesión**: ``stream_id`` (64 bits, no secreto).
- **Autenticidad + integridad**: etiqueta HMAC-SHA256 truncada a 128 bits con
  una clave de dirección. **No** es cifrado: el audio viaja en claro (la
  confidencialidad la aporta la VPN, p. ej. Tailscale, fuera de este alcance).
- **Separación de direcciones**: dos claves derivadas (cliente→servidor y
  servidor→cliente) mediante HMAC-SHA256 con etiquetas de dominio distintas.
- **Protección contra repetición**: la aporta la numeración monotónica por
  sesión (``frame_id``) y la deduplicación de fragmentos (ver ``channel.py``).
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field

# Etiquetas de dominio para derivar las dos claves de dirección con HMAC-SHA256
# como PRF (patrón HKDF-Expand con "info" fijo). Las etiquetas son constantes
# públicas, no secretos.
_C2S_LABEL = b'magenta-linux/udp-v3/client-to-server\x00'
_S2C_LABEL = b'magenta-linux/udp-v3/server-to-client\x00'

SESSION_KEY_BYTES = 32      # 256 bits
STREAM_ID_BITS = 64


def derive_direction_keys(master_key: bytes) -> tuple[bytes, bytes]:
    """Deriva las dos claves de dirección (cliente→servidor, servidor→cliente).

    Usa HMAC-SHA256 con la clave maestra y una etiqueta de dominio distinta por
    dirección. Devuelve ``(client_to_server_key, server_to_client_key)``, cada
    una de 256 bits. Es criptográficamente inviable pasar de una a la otra sin
    la clave maestra, lo que aísla las dos direcciones del transporte.
    """
    if not isinstance(master_key, (bytes, bytearray, memoryview)):
        raise ValueError('session_key debe ser bytes')
    if len(master_key) != SESSION_KEY_BYTES:
        raise ValueError(f'session_key debe tener {SESSION_KEY_BYTES} bytes (256 bits)')
    key = bytes(master_key)
    c2s = hmac.new(key, _C2S_LABEL, hashlib.sha256).digest()
    s2c = hmac.new(key, _S2C_LABEL, hashlib.sha256).digest()
    return c2s, s2c


@dataclass(frozen=True)
class TransportCredentials:
    """Identidad de transporte de una sesión (stream_id + clave efímera)."""

    stream_id: int
    # ``repr=False`` evita que una traza o un registro accidental incluyan la
    # clave efímera completa en la representación del objeto.
    session_key: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.session_key, (bytes, bytearray)):
            raise ValueError('session_key debe ser bytes')
        if len(self.session_key) != SESSION_KEY_BYTES:
            raise ValueError(
                f'session_key debe tener {SESSION_KEY_BYTES} bytes (256 bits)')
        if not (0 <= self.stream_id < (1 << STREAM_ID_BITS)):
            raise ValueError('stream_id debe caber en 64 bits sin signo')

    @property
    def direction_keys(self) -> tuple[bytes, bytes]:
        """Devuelve ``(cliente→servidor, servidor→cliente)``."""
        return derive_direction_keys(self.session_key)

    @property
    def client_key(self) -> bytes:
        """Clave de dirección cliente→servidor (firma el audio entrante)."""
        return self.direction_keys[0]

    @property
    def server_key(self) -> bytes:
        """Clave de dirección servidor→cliente (firma el audio saliente)."""
        return self.direction_keys[1]

    def to_dict(self) -> dict[str, str]:
        """Representación JSON segura (hex) para entregar al cliente autorizado."""
        return {
            'version': 3,
            'stream_id': f'{self.stream_id:016x}',
            'session_key': self.session_key.hex(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'TransportCredentials':
        """Reconstruye credenciales desde el dict hex de ``to_dict``."""
        return cls(
            stream_id=int(data['stream_id'], 16),
            session_key=bytes.fromhex(data['session_key']),
        )


def generate_transport_credentials() -> TransportCredentials:
    """Genera una identidad de transporte nueva (stream_id + clave efímera).

    ``stream_id``: ``secrets.randbits(64)`` (identificador de flujo no secreto).
    ``session_key``: ``secrets.token_bytes(32)`` (clave efímera de 256 bits).
    """
    return TransportCredentials(
        stream_id=secrets.randbits(STREAM_ID_BITS),
        session_key=secrets.token_bytes(SESSION_KEY_BYTES),
    )
