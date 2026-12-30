"""Formato de paquete del protocolo de transporte de audio sobre UDP.

Cabecera (little-endian):
  magic        : 2 bytes  (0x4D54 = "MT")
  version      : 1 byte   (1)
  type         : 1 byte   (0=audio, 1=control, 2=stats, 3=ack)
  seq          : 4 bytes  (uint32, número de secuencia)
  timestamp    : 8 bytes  (uint64, muestras acumuladas desde el inicio del flujo)
  payload_size : 4 bytes  (uint32, bytes del payload)

El payload de audio es PCM float32 interleaved (num_samples, num_channels).
"""
from __future__ import annotations

import struct

MAGIC = 0x4D54
VERSION = 1
HEADER_SIZE = 20

TYPE_AUDIO = 0
TYPE_CONTROL = 1
TYPE_STATS = 2
TYPE_ACK = 3

# Tipos definidos por el contrato del protocolo (v1 y v2 comparten el campo).
VALID_TYPES = frozenset((TYPE_AUDIO, TYPE_CONTROL, TYPE_STATS, TYPE_ACK))

_HEADER = struct.Struct('<HBBIQI')


def pack_packet(payload: bytes, seq: int, timestamp: int, type_: int = TYPE_AUDIO) -> bytes:
    return _HEADER.pack(MAGIC, VERSION, type_, seq, timestamp, len(payload)) + payload


def unpack_packet(data: bytes):
    """Desempaqueta y valida un datagrama v1 (float32). Devuelve dict o ``None``.

    Reglas de validación (centralizadas): cabecera íntegra, magic y
    versión exactas, tipo conocido y ``payload_size`` exactamente igual a los
    bytes realmente presentes (nunca se recorta ni se ignora carga sobrante).
    """
    if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) < HEADER_SIZE:
        return None
    try:
        magic, version, type_, seq, timestamp, size = _HEADER.unpack_from(data)
    except struct.error:
        return None
    if magic != MAGIC or version != VERSION:
        return None
    if type_ not in VALID_TYPES:
        return None
    if size != len(data) - HEADER_SIZE:
        return None
    payload = data[HEADER_SIZE:]
    return {
        'type': type_,
        'seq': seq,
        'timestamp': timestamp,
        'payload': payload,
    }


def payload_to_audio(payload: bytes) -> bytes:
    """Devuelve el payload PCM crudo (float32 interleaved)."""
    return payload


def audio_to_payload(samples) -> bytes:
    """Convierte un ndarray float32 a bytes (little-endian C-contiguous)."""
    import numpy as np
    arr = np.ascontiguousarray(samples, dtype=np.float32)
    return arr.tobytes()


# ---------------------------------------------------------------------------
# Formato v2: int16 + fragmentación.
# Cabecera v2 (24 bytes, little-endian):
#   magic(2) version(1)=2 type(1) frame_id(4) frag_index(2) frag_total(2)
#   timestamp(8) payload_size(4)
# El payload es PCM int16 interleaved. Los fragmentos evitan la fragmentación IP
# (MTU efectiva de Tailscale ~1280).
# ---------------------------------------------------------------------------
VERSION_2 = 2
HEADER_V2 = 24

# Límite estructural de fragmentos por trama. La trama actual
# (40 ms, estéreo, int16 = 7 680 bytes) viaja en 7 fragmentos a 1 200 bytes;
# 64 da ~9× de margen y acota el trabajo de reensamblado y la memoria.
MAX_FRAGMENTS = 64

_HEADER_V2 = struct.Struct('<HBB IHH Q I')


def pack_fragment(payload: bytes, frame_id: int, frag_index: int,
                  frag_total: int, timestamp: int, type_: int = TYPE_AUDIO) -> bytes:
    return _HEADER_V2.pack(MAGIC, VERSION_2, type_, frame_id, frag_index,
                           frag_total, timestamp, len(payload)) + payload


def unpack_fragment(data: bytes):
    """Desempaqueta y valida un datagrama v2. Devuelve dict o ``None``.

    Validación estructural centralizada. Se rechaza con ``None``
    cualquier datagrama que no cumpla el contrato del protocolo, antes de que
    llegue al reensamblado:

    - Cabecera íntegra (>= 24 bytes) y desempaquetable.
    - ``magic`` y ``version`` exactos.
    - ``type`` dentro de los tipos definidos.
    - ``payload_size`` exactamente igual a los bytes realmente presentes
      (ni recorte silencioso ni carga sobrante ignorada).
    - Carga no vacía y de longitud par (cada fragmento es PCM int16, 2 bytes).
    - ``1 <= frag_total <= MAX_FRAGMENTS``.
    - ``0 <= frag_index < frag_total``.

    Una entrada inválida nunca debe alterar el estado de la sesión: el emisor
    (``remote``) no se actualiza con datagramas rechazados.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) < HEADER_V2:
        return None
    try:
        magic, version, type_, frame_id, frag_index, frag_total, timestamp, size = (
            _HEADER_V2.unpack_from(data))
    except struct.error:
        return None
    if magic != MAGIC or version != VERSION_2:
        return None
    if type_ not in VALID_TYPES:
        return None
    if size != len(data) - HEADER_V2:
        return None
    if size == 0 or size % 2 != 0:
        return None
    if not (1 <= frag_total <= MAX_FRAGMENTS):
        return None
    if not (0 <= frag_index < frag_total):
        return None
    payload = data[HEADER_V2:]
    return {'type': type_, 'frame_id': frame_id, 'frag_index': frag_index,
            'frag_total': frag_total, 'timestamp': timestamp, 'payload': payload}


def float32_to_int16_bytes(samples) -> bytes:
    """Convierte un ndarray float32 [-1,1] a bytes int16 (interleaved)."""
    import numpy as np
    arr = np.ascontiguousarray(samples, dtype=np.float32)
    i16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype(np.int16)
    return i16.tobytes()


# ---------------------------------------------------------------------------
# Formato v3: identidad de sesión + autenticación.
#
# Cabecera v3 (49 bytes, little-endian):
#   magic(2) version(1)=3 type(1) stream_id(8, uint64)
#   direction(1) frame_id(4, uint32) frag_index(2) frag_total(2)
#   timestamp(8, uint64) payload_size(4, uint32) auth_tag(16, HMAC-SHA256
#   truncado a 128 bits)
#
# La etiqueta de autenticación se calcula con HMAC-SHA256 sobre la **cabecera
# sin etiqueta** (33 bytes) + la **carga completa** (audio PCM int16), usando la
# clave de dirección correspondiente (cliente→servidor o servidor→cliente). La
# etiqueta no se incluye en su propia entrada HMAC: es la salida.
#
# ``direction`` separa explícitamente las dos direcciones del transporte. La
# separación criptográfica la aportan las dos claves derivadas (ver
# ``transport/credentials.py``); el campo de dirección hace la representación
# canónica inequívoca y añade una comprobación de defensa en profundidad.
#
# El payload sigue siendo PCM int16 interleaved (40 ms @ 48 kHz, estéreo =
# 7 680 bytes), fragmentado para no superar el tamaño máximo total de datagrama.
# ---------------------------------------------------------------------------
VERSION_3 = 3
HEADER_V3_PREFIX = 33   # cabecera sin etiqueta (todo salvo auth_tag)
AUTH_TAG_BYTES = 16     # 128 bits
HEADER_V3 = HEADER_V3_PREFIX + AUTH_TAG_BYTES  # 49 bytes
# Tamaño máximo total del datagrama UDP (requisito). La carga máxima por
# fragmento se redondea a par (cada muestra int16 ocupa 2 bytes), de modo que
# ningún fragmento intermedio tenga longitud impar.
MAX_DATAGRAM_BYTES = 1200
MAX_PAYLOAD_V3 = (MAX_DATAGRAM_BYTES - HEADER_V3) & ~1  # 1 150 bytes (par)

DIR_CLIENT_TO_SERVER = 0
DIR_SERVER_TO_CLIENT = 1
VALID_DIRECTIONS = frozenset((DIR_CLIENT_TO_SERVER, DIR_SERVER_TO_CLIENT))

# magic(2) version(1) type(1) stream_id(8) direction(1) frame_id(4)
# frag_index(2) frag_total(2) timestamp(8) payload_size(4) = 33 bytes.
_HEADER_V3 = struct.Struct('<HBBQBIHHQI')


def _hmac_tag(direction_key: bytes, authenticated: bytes) -> bytes:
    """Etiqueta de autenticación HMAC-SHA256 truncada a ``AUTH_TAG_BYTES``."""
    import hmac
    import hashlib
    return hmac.new(direction_key, authenticated, hashlib.sha256).digest()[:AUTH_TAG_BYTES]


def pack_fragment_v3(payload: bytes, *, stream_id: int, direction: int,
                     frame_id: int, frag_index: int, frag_total: int,
                     timestamp: int, direction_key: bytes,
                     type_: int = TYPE_AUDIO) -> bytes:
    """Serializa y autentica un fragmento v3. Devuelve el datagrama completo.

    La etiqueta HMAC cubre la cabecera (sin etiqueta) y la carga completa.
    """
    prefix = _HEADER_V3.pack(MAGIC, VERSION_3, type_, stream_id, direction,
                             frame_id, frag_index, frag_total, timestamp,
                             len(payload))
    tag = _hmac_tag(direction_key, prefix + payload)
    return prefix + tag + payload


def unpack_fragment_v3(data: bytes, direction_key: bytes):
    """Desempaqueta, valida y autentica un datagrama v3. Devuelve dict o ``None``.

    Validación estructural centralizada (heredera de) **más** la
    verificación de la etiqueta HMAC:

    - Cabecera íntegra (>= 49 bytes) y desempaquetable.
    - ``magic`` y ``version`` exactos (version == 3).
    - ``type`` dentro de los tipos definidos y ``direction`` válida.
    - ``payload_size`` exactamente igual a los bytes realmente presentes.
    - Carga no vacía y de longitud par (PCM int16).
    - ``1 <= frag_total <= MAX_FRAGMENTS`` y ``0 <= frag_index < frag_total``.
    - Etiqueta HMAC-SHA256 válida para ``direction_key`` (comparación en tiempo
      constante). Un fallo de etiqueta es indistinguible de un fallo estructural
      para quien no posee la clave: se devuelve ``None``.

    Una entrada inválida **nunca** debe alterar el estado de la sesión.
    """
    import hmac
    if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) < HEADER_V3:
        return None
    try:
        (magic, version, type_, stream_id, direction, frame_id,
         frag_index, frag_total, timestamp, size) = _HEADER_V3.unpack_from(data)
    except struct.error:
        return None
    if magic != MAGIC or version != VERSION_3:
        return None
    if type_ not in VALID_TYPES:
        return None
    if direction not in VALID_DIRECTIONS:
        return None
    if size != len(data) - HEADER_V3:
        return None
    if size == 0 or size % 2 != 0:
        return None
    if not (1 <= frag_total <= MAX_FRAGMENTS):
        return None
    if not (0 <= frag_index < frag_total):
        return None
    prefix = data[:HEADER_V3_PREFIX]
    payload = data[HEADER_V3:]
    tag = data[HEADER_V3_PREFIX:HEADER_V3]
    expected = _hmac_tag(direction_key, prefix + payload)
    if not hmac.compare_digest(tag, expected):
        return None
    return {'type': type_, 'stream_id': stream_id, 'direction': direction,
            'frame_id': frame_id, 'frag_index': frag_index,
            'frag_total': frag_total, 'timestamp': timestamp, 'payload': payload}


def int16_bytes_to_float32(payload: bytes, num_samples: int,
                           channels: int = 2) -> 'np.ndarray':
    """Convierte bytes int16 a ndarray float32 [-1,1] (num_samples, channels)."""
    import numpy as np
    i16 = np.frombuffer(payload, dtype=np.int16)
    arr = i16.astype(np.float32) / 32768.0
    return arr.reshape(num_samples, channels)
