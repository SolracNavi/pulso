"""Canal UDP full-duplex de audio PCM (una sola socket por extremo).

Patrón: el cliente vincula una socket local y envía al servidor; el servidor
vincula la suya y responde a la dirección de origen del cliente. Ambos extremos
usan el mismo canal para enviar y recibir.
"""
from __future__ import annotations

import socket
import threading
import time

import numpy as np

from transport import packet
from transport.credentials import derive_direction_keys
from transport.hosts import normalize_remote_host

DEFAULT_SERVER_PORT = 7861

# Límites de gestión de buffers. Justificación:
# - MAX_PENDING_FRAMES: tramas incompletas simultáneas en el buffer de
#   reensamblado. 32 tramas × 40 ms = 1,28 s, muy por encima de cualquier
#   reordenamiento o deriva legítimos, y acota la memoria.
# - MAX_FRAME_BYTES: tamaño máximo de una trama reensamblada. La trama estéreo
#   actual (40 ms int16) mide 7 680 bytes; 128 KiB admite ~17× esa medida.
# - FRAME_TTL_SEC: permanencia máxima de una trama incompleta antes de purgarla.
MAX_PENDING_FRAMES = 32
MAX_FRAME_BYTES = 128 * 1024
FRAME_TTL_SEC = 2.0


class AudioChannel:
    """Envía y recibe audio PCM float32 por UDP, rastreando al par.

    Métricas. ``stats``:
      - ``sent``: tramas completas enviadas.
      - ``received``: datagramas de audio **autenticados** aceptados en el buffer.
      - ``lost``: secuencias/tramas saltadas al detectar un hueco.
      - ``late``: datagramas autenticados descartados por ser anteriores al
        esperado (incluye repeticiones de tramas ya consumidas).
      - ``datagrams``: total bruto de datagramas recibidos del socket.
      - ``invalid``: datagramas rechazados por validación estructural o de
        etiqueta HMAC.
      - ``unauthorized``: datagramas estructural y criptográficamente válidos,
        pero con identidad (``stream_id``), dirección u origen incorrectos para
        la sesión vinculada.
      - ``stale``: tramas descartadas en ``send_frame`` por pertenecer a una
        generación anterior.

    ``stats_frag`` (reensamblado v2):
      - ``frames``: tramas completas entregadas.
      - ``frags_received``: fragmentos válidos recibidos (== ``received`` en v2).
      - ``frags_lost``: fragmentos faltantes rellenados por PLC.
      - ``frames_recovered``: tramas reconstruidas con PLC.
      - ``frames_partial``: tramas entregadas incompletas (PLC).
      - ``frags_duplicate``: fragmentos duplicados descartados.
      - ``frags_out_of_window``: fragmentos con frame_id fuera de la ventana.
      - ``frags_inconsistent``: fragmento cuyo ``frag_total`` no coincide con el
        almacenado para su trama.
      - ``frames_oversize``: tramas descartadas por exceder ``max_frame_bytes``.
      - ``frames_invalid``: tramas descartadas por formato de muestras incoherente.
      - ``frames_expired``: tramas incompletas purgadas por expiración (TTL).
      - ``buf_frames_max``: máxima ocupación observada del buffer de reensamblado.
    """

    def __init__(self, local_port: int, remote_host: str | None = None,
                 remote_port: int | None = None, local_host: str = '0.0.0.0',
                 max_pending_frames: int = MAX_PENDING_FRAMES,
                 max_frame_bytes: int = MAX_FRAME_BYTES,
                 frame_ttl: float = FRAME_TTL_SEC,
                 role: str = 'client',
                 stream_id: int | None = None,
                 session_key: bytes | None = None):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # ``local_host`` permite enlazar a una interfaz concreta (por defecto
        # 0.0.0.0 en el cliente; el servidor pasa la interfaz configurada).
        self._sock.bind((local_host, local_port))
        self._sock.settimeout(0.3)
        # ``remote`` es el destino efectivo: configurado en el cliente, aprendido
        # en el servidor (primer datagrama autenticado). ``_configured_remote``
        # preserva el destino fijado por el cliente a través de ``bind_session``.
        # Si se recibe un nombre de servidor, se resuelve una sola vez a una
        # dirección IP coherente, de modo que ``remote`` (usado también para
        # comparar la dirección de origen de las respuestas) coincide con la IP
        # recibida en lugar de comparar un nombre con una dirección.
        if remote_host:
            remote_host = normalize_remote_host(remote_host)
        self._configured_remote = (remote_host, remote_port) if remote_host else None
        self.remote = self._configured_remote
        self._seq = 0
        self._timestamp = 0
        self._buf: dict[int, bytes] = {}
        self._next_seq = 0
        # Métricas del transporte (definición exacta en el docstring de la clase):
        # ``sent``/``lost``/``late`` conservan su significado previo; se añaden
        # ``datagrams`` (bruto recibido), ``invalid`` (rechazados por
        # validación/etiqueta) y ``unauthorized`` (identidad/origen incorrectos).
        self.stats = {'sent': 0, 'received': 0, 'lost': 0, 'late': 0,
                      'datagrams': 0, 'invalid': 0, 'unauthorized': 0,
                      'stale': 0}
        # Fragmentación int16.
        self._frame_buf: dict[int, dict] = {}
        self._frame_next = 0
        self._last_frame: bytes | None = None
        self.stats_frag = {'frames': 0, 'frags_received': 0, 'frags_lost': 0,
                           'frames_recovered': 0, 'frames_partial': 0,
                           'frags_duplicate': 0, 'frags_out_of_window': 0,
                           'frags_inconsistent': 0, 'frames_oversize': 0,
                           'frames_invalid': 0, 'frames_expired': 0,
                           'buf_frames_max': 0}
        self._last_frame_frags: list[bytes] | None = None
        self._max_pending_frames = max(1, int(max_pending_frames))
        self._max_frame_bytes = max(1, int(max_frame_bytes))
        self._frame_ttl = max(0.0, float(frame_ttl))
        # Serializa la mutación de la identidad/estado de sesión frente a los
        # hilos de envío/recepción (la reconexión puede ocurrir en caliente).
        self._session_lock = threading.RLock()
        # Generación interna del plano de datos. Se incrementa en
        # cada ``bind_session`` y permite descartar tramas de una generación
        # anterior aunque sigan en vuelo (cola de entrada, inferencia o cola de
        # salida). Es distinta del ``stream_id`` de red: identifica la
        # re-identificación local del canal, no el flujo transmitido.
        self._generation = 0
        # Generación de la última trama entregada por ``recv_frame_frag``,
        # capturada bajo ``_session_lock`` de forma atómica con la entrega.
        self._delivered_generation = 0
        # Identidad de transporte v3: stream_id + claves de dirección.
        self.bind_session(stream_id, session_key, role=role)

    # ------------------------------------------------------------ sesión v3
    def bind_session(self, stream_id: int | None, session_key: bytes | None,
                     role: str = 'client') -> None:
        """Vincula (o renueva) la identidad de transporte v3 de esta socket.

        Configura ``stream_id`` y las claves de dirección derivadas de la clave
        efímera, y **reinicia el plano de datos** (contadores, reensamblado,
        buffers y par aprendido) para que una sesión nueva no herede datos ni
        destino de una sesión anterior. La socket permanece abierta: la
        reconexión no cambia el puerto vinculado.

        Si ``session_key`` es ``None`` el canal queda sin autenticar y los
        métodos v3 (``send_frame``/``recv_frame_frag``) fallan de forma explícita.
        """
        if role not in ('client', 'server'):
            raise ValueError("role debe ser 'client' o 'server'")
        with self._session_lock:
            # Nueva generación de transporte. Todo lo que esté en vuelo
            # con la generación anterior será descartado al firmar/enviar.
            self._generation += 1
            self._role = role
            self._stream_id = stream_id
            self._session_key = bytes(session_key) if session_key is not None else None
            if self._session_key is not None:
                c2s_key, s2c_key = derive_direction_keys(self._session_key)
            else:
                c2s_key = s2c_key = None
            if role == 'server':
                # El servidor firma la salida con s2c y verifica la entrada con c2s.
                self._tx_key, self._rx_key = s2c_key, c2s_key
                self._tx_direction = packet.DIR_SERVER_TO_CLIENT
                self._rx_direction = packet.DIR_CLIENT_TO_SERVER
            else:
                self._tx_key, self._rx_key = c2s_key, s2c_key
                self._tx_direction = packet.DIR_CLIENT_TO_SERVER
                self._rx_direction = packet.DIR_SERVER_TO_CLIENT
            # Reiniciar el plano de datos (sin cerrar la socket ni tocar métricas
            # acumuladas de observabilidad).
            self._frame_next = 0
            self._frame_buf.clear()
            self._last_frame_frags = None
            self._last_frame = None
            self._buf.clear()
            self._next_seq = 0
            self._seq = 0
            self._timestamp = 0
            # El par efectivo vuelve al destino configurado (None en el servidor:
            # se re-aprende del primer datagrama autenticado de la nueva generación).
            self.remote = self._configured_remote


    # -------------------------------------------------------------------- send
    def send(self, samples: np.ndarray) -> None:
        if self.remote is None:
            return
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        raw = samples.tobytes()
        # Un paquete por trama pequeña; si es grande, fragmentar.
        for off in range(0, len(raw), packet.MTU_PAYLOAD if False else 65507):
            chunk = raw[off:off + 65507]
            self._sock.sendto(
                packet.pack_packet(chunk, self._seq, self._timestamp, packet.TYPE_AUDIO),
                self.remote,
            )
            self._seq += 1
        self._timestamp += samples.shape[0]
        self.stats['sent'] += 1

    # -------------------------------------------------------------------- recv
    def _drain(self) -> None:
        """Lee datagramas pendientes (no bloqueante) y los encola por secuencia."""
        import time
        deadline = time.time() + 0.005  # 5 ms de ventana (latencia baja)
        while time.time() < deadline:
            try:
                data, addr = self._sock.recvfrom(65535)
            except socket.timeout:
                break
            p = packet.unpack_packet(data)
            if p is None or p['type'] != packet.TYPE_AUDIO:
                continue
            self.remote = addr  # aprender la dirección del par
            self.stats['received'] += 1
            if p['seq'] < self._next_seq:
                self.stats['late'] += 1
                continue
            self._buf[p['seq']] = p['payload']

    def recv(self, num_samples: int, channels: int = 2,
             max_buffered_packets: int = 8) -> np.ndarray:
        """Devuelve exactamente `num_samples` muestras (silencio si faltan).

        `max_buffered_packets` limita la cola (compensación de deriva de reloj):
        si el emisor va más rápido que el receptor, se descartan los paquetes más
        viejos para no acumular latencia progresiva.
        """
        needed = num_samples * channels * 4
        out = bytearray()
        self._drain()

        if len(self._buf) > max_buffered_packets:
            keys = sorted(self._buf.keys())
            keep_from = keys[-max_buffered_packets]
            for k in keys[:-max_buffered_packets]:
                self._buf.pop(k, None)
            if self._next_seq < keep_from:
                self.stats['late'] += keep_from - self._next_seq
                self._next_seq = keep_from

        while len(out) < needed:
            if self._next_seq in self._buf:
                out += self._buf.pop(self._next_seq)
                self._next_seq += 1
                continue
            seqs = sorted(self._buf.keys())
            if seqs and seqs[0] > self._next_seq:
                self.stats['lost'] += seqs[0] - self._next_seq
                self._next_seq = seqs[0]
                continue
            break
        if len(out) < needed:
            out += b'\x00' * (needed - len(out))
        arr = np.frombuffer(bytes(out[:needed]), dtype=np.float32)
        return arr.reshape(-1, channels)

    def recv_frame(self, timeout: float = 0.05, channels: int = 2) -> np.ndarray | None:
        """Bloquea hasta `timeout` s por la siguiente trama completa; `None` si no llega.

        A diferencia de `recv`, no rellena con silencio: distingue "sin datos"
        (None) de "trama real". Usa `select` para no depender del timeout del
        socket (que en `recv` es de 300 ms y bloquea el bucle de inferencia).
        """
        import select
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            try:
                r, _, _ = select.select([self._sock], [], [], remaining)
            except (ValueError, OSError):
                return None
            if not r:
                return None
            try:
                data, addr = self._sock.recvfrom(65535)
            except (socket.timeout, BlockingIOError):
                continue
            p = packet.unpack_packet(data)
            if p is None or p['type'] != packet.TYPE_AUDIO:
                continue
            self.remote = addr
            self.stats['received'] += 1
            if p['seq'] < self._next_seq:
                self.stats['late'] += 1
                continue
            self._buf[p['seq']] = p['payload']
            # devolver la siguiente trama en orden si ya está disponible
            if self._next_seq in self._buf:
                payload = self._buf.pop(self._next_seq)
                self._next_seq += 1
                return np.frombuffer(payload, dtype=np.float32).reshape(-1, channels)
            seqs = sorted(self._buf.keys())
            if seqs and seqs[0] > self._next_seq:
                self.stats['lost'] += seqs[0] - self._next_seq
                self._next_seq = seqs[0]
                if self._next_seq in self._buf:
                    payload = self._buf.pop(self._next_seq)
                    self._next_seq += 1
                    return np.frombuffer(payload, dtype=np.float32).reshape(-1, channels)

    def send_frame(self, samples: np.ndarray, max_datagram: int = packet.MAX_DATAGRAM_BYTES,
                   generation: int | None = None) -> None:
        """Envía una trama como fragmentos int16 **autenticados** (v3).

        ``max_datagram`` es el tamaño máximo **total** del datagrama UDP
        (cabecera v3 + carga). El audio float32 se convierte a int16 y se
        fragmenta para no superar ese límite; cada fragmento lleva la identidad
        de flujo (``stream_id``) y su etiqueta HMAC con la clave de dirección de
        salida.

        ``generation`` (opcional) identifica la generación de transporte a la
        que pertenece la trama. Si no coincide con la generación actual del
        canal, la trama se descarta sin enviarse: pertenece a una
        generación anterior y no debe firmarse con las credenciales de la nueva.

        Todas las lecturas compartidas (destino, clave, identidad, contadores y
        generación) se realizan bajo el mismo candado de sesión, de modo que un
        ``bind_session`` concurrente no pueda intercalarse entre la comprobación
        del destino y su uso.
        """
        # Conversión CPU fuera del candado: no toca estado compartido.
        payload = packet.float32_to_int16_bytes(samples)
        with self._session_lock:
            # Descartar tramas de una generación anterior (sin enviar ni
            # firmar con las credenciales actuales).
            if generation is not None and generation != self._generation:
                self.stats['stale'] += 1
                return
            # Leer destino, clave e identidad dentro del candado y usar
            # una instantánea local para todo el envío.
            remote = self.remote
            if remote is None:
                return
            if self._tx_key is None or self._stream_id is None:
                raise RuntimeError('transporte v3 sin sesión vinculada (falta session_key)')
            frame_id = self._seq
            timestamp = self._timestamp
            # Carga máxima por fragmento redondeada a par (muestras int16 de 2 bytes).
            max_payload = max(2, (int(max_datagram) - packet.HEADER_V3) & ~1)
            n = (len(payload) + max_payload - 1) // max_payload
            for i in range(n):
                chunk = payload[i * max_payload:(i + 1) * max_payload]
                self._sock.sendto(packet.pack_fragment_v3(
                    chunk, stream_id=self._stream_id, direction=self._tx_direction,
                    frame_id=frame_id, frag_index=i, frag_total=n,
                    timestamp=timestamp, direction_key=self._tx_key,
                    type_=packet.TYPE_AUDIO), remote)
            self._seq += 1
            self._timestamp += samples.shape[0]
            self.stats['sent'] += 1

    def _reassemble(self, frame_id: int, entry: dict, plc: str) -> bytes | None:
        """Reconstruye una trama completa o aplica PLC si faltan fragmentos."""
        total = entry['total']
        received = entry['received']
        frag_sizes = {i: len(p) for i, p in received.items()}
        if len(received) == total:
            frags = [received[i] for i in range(total)]
            self._last_frame_frags = frags
            return b''.join(frags)
        # Faltan fragmentos -> Packet Loss Concealment.
        missing = [i for i in range(total) if i not in received]
        self.stats_frag['frags_lost'] += len(missing)
        self.stats_frag['frames_partial'] += 1
        if plc == 'reuse' and self._last_frame_frags is not None and \
                len(self._last_frame_frags) == total:
            # Reutilizar el fragmento correspondiente del frame anterior, atenuado.
            out = []
            prev = self._last_frame_frags
            for i in range(total):
                if i in received:
                    out.append(received[i])
                else:
                    frag = prev[i]
                    # atenuación 0.6 (evita repetición a todo volumen)
                    arr = np.frombuffer(frag, dtype=np.int16).astype(np.float32) * 0.6
                    out.append(np.clip(np.round(arr), -32768, 32767).astype(np.int16).tobytes())
            self.stats_frag['frames_recovered'] += 1
            return b''.join(out)
        # silence: rellenar con ceros (referencia, produce discontinuidad)
        out = []
        for i in range(total):
            if i in received:
                out.append(received[i])
            else:
                ln = max(frag_sizes.values()) if frag_sizes else 0
                out.append(b'\x00' * ln)
        self.stats_frag['frames_recovered'] += 1
        return b''.join(out)

    def _expire_frames(self) -> None:
        """Purgar tramas incompletas que exceden su tiempo de permanencia (TTL).

        Evita que una trama a medio recibir ocupe un slot indefinidamente (p. ej.
        si el cliente se detiene tras enviar un único fragmento). Solo se purgan
        entradas incompletas; las completas se consumen inmediatamente.
        """
        if not self._frame_buf:
            return
        now = time.monotonic()
        expired = [fid for fid, e in self._frame_buf.items()
                   if now - e['arrived'] > self._frame_ttl]
        for fid in expired:
            self._frame_buf.pop(fid, None)
        self.stats_frag['frames_expired'] += len(expired)

    def _accept_fragment(self, p: dict) -> str:
        """Aplica las reglas de reensamblado a un fragmento válido.

        Devuelve el estado del fragmento: ``'accepted'``, ``'late'``,
        ``'duplicate'``, ``'inconsistent'`` u ``'oversize'``. Solo
        ``'accepted'`` almacena datos; el resto se descarta de forma controlada
        sin alterar la sesión.

        Un fragmento **ya autenticado y verificado en origen** cuyo ``frame_id``
        está por delante de la ventana de reensamblado es una discontinuidad
        legítima de numeración: en lugar de rechazarlo y dejar sordo al
        receptor, se resincroniza la ventana hasta él, se cuentan las tramas
        perdidas y se descartan los estados obsoletos. La memoria sigue acotada
        (la ventana no crece) y no se reconstruyen las tramas perdidas.
        """
        fid = p['frame_id']
        if fid < self._frame_next:
            self.stats['late'] += 1
            return 'late'
        if fid >= self._frame_next + self._max_pending_frames:
            # El flujo legítimo avanzó más allá de la ventana (>= 32
            # tramas a 40 ms ≈ 1,28 s). Resincronizar y continuar recibiendo.
            self.stats['lost'] += fid - self._frame_next
            self._frame_next = fid
            self._frame_buf.clear()
            self.stats_frag['frags_out_of_window'] += 1
            # Continuar: este fragmento inicia la nueva ventana.
        e = self._frame_buf.get(fid)
        if e is None:
            e = {'total': p['frag_total'], 'received': {}, 'timestamp': p['timestamp'],
                 'bytes': 0, 'arrived': time.monotonic()}
            self._frame_buf[fid] = e
        elif e['total'] != p['frag_total']:
            self.stats_frag['frags_inconsistent'] += 1
            return 'inconsistent'
        if p['frag_index'] in e['received']:
            self.stats_frag['frags_duplicate'] += 1
            return 'duplicate'
        if e['bytes'] + len(p['payload']) > self._max_frame_bytes:
            self._frame_buf.pop(fid, None)
            self.stats_frag['frames_oversize'] += 1
            return 'oversize'
        e['received'][p['frag_index']] = p['payload']
        e['bytes'] += len(p['payload'])
        if len(self._frame_buf) > self.stats_frag['buf_frames_max']:
            self.stats_frag['buf_frames_max'] = len(self._frame_buf)
        return 'accepted'

    def recv_frame_frag(self, timeout: float = 0.05, plc: str = 'reuse',
                        channels: int = 2) -> np.ndarray | None:
        """Recibe y reensambla una trama int16 fragmentada **autenticada** (v3).

        Antes de aceptar cualquier fragmento se verifica la etiqueta HMAC
        (``packet.unpack_fragment_v3``), la identidad de flujo (``stream_id``),
        la dirección y el origen, y se aplican los límites de memoria
        (``_accept_fragment``). Una entrada inválida o no autorizada no altera
        ``remote`` ni el estado de la sesión.
        """
        import select
        if self._rx_key is None or self._stream_id is None:
            raise RuntimeError('transporte v3 sin sesión vinculada (falta session_key)')
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            with self._session_lock:
                self._expire_frames()
            try:
                r, _, _ = select.select([self._sock], [], [], remaining)
            except (ValueError, OSError):
                return None
            if not r:
                return None
            try:
                data, addr = self._sock.recvfrom(65535)
            except (socket.timeout, BlockingIOError):
                continue
            except OSError:
                return None
            # Procesar el datagrama bajo el lock de sesión: la reconexión
            # (``bind_session``) muta identidad/claves/estado sin intercalarse.
            with self._session_lock:
                self.stats['datagrams'] += 1
                p = packet.unpack_fragment_v3(data, self._rx_key)
                if p is None or p['type'] != packet.TYPE_AUDIO:
                    self.stats['invalid'] += 1
                    continue
                # Identidad y dirección (defensa en profundidad: la etiqueta HMAC
                # ya liga la dirección a la clave, pero se comprueba explícitamente).
                if p['stream_id'] != self._stream_id or p['direction'] != self._rx_direction:
                    self.stats['unauthorized'] += 1
                    continue
                # Destino de retorno estable: se fija al primer origen autenticado y
                # no se reasigna ante datagramas de otro origen (anti-secuestro).
                if self.remote is None:
                    self.remote = addr
                elif addr != self.remote:
                    self.stats['unauthorized'] += 1
                    continue
                self.stats['received'] += 1
                self.stats_frag['frags_received'] += 1
                self._accept_fragment(p)
                # Devolver la siguiente trama cuando esté COMPLETA o cuando ya llegó
                # una trama posterior (los fragmentos faltantes se dan por perdidos).
                if self._frame_next in self._frame_buf:
                    entry = self._frame_buf[self._frame_next]
                    complete = len(entry['received']) == entry['total']
                    has_later = any(x > self._frame_next for x in self._frame_buf)
                    if complete or has_later:
                        payload = self._reassemble(
                            self._frame_next, self._frame_buf.pop(self._frame_next), plc)
                        self._frame_next += 1
                        if payload is not None:
                            if len(payload) % (channels * 2) != 0:
                                self.stats_frag['frames_invalid'] += 1
                                continue
                            self.stats_frag['frames'] += 1
                            num = len(payload) // 2 // channels
                            # Capturar la generación de esta entrega de
                            # forma atómica (bajo el lock de sesión) para que el
                            # consumidor pueda descartarla si hubo reconexión.
                            self._delivered_generation = self._generation
                            return packet.int16_bytes_to_float32(payload, num, channels)
                # si hay frames posteriores pero el siguiente está incompleto, saltar
                seqs = sorted(self._frame_buf.keys())
                if seqs and seqs[0] > self._frame_next:
                    self.stats['lost'] += seqs[0] - self._frame_next
                    self._frame_next = seqs[0]

    @property
    def bound_port(self) -> int:
        """Puerto local realmente asignado por el SO (útil con ``local_port=0``)."""
        try:
            return self._sock.getsockname()[1]
        except OSError:
            return 0

    @property
    def stream_id(self) -> int | None:
        """Identidad de flujo v3 vinculada (``None`` si el canal no está autenticado)."""
        return self._stream_id

    @property
    def generation(self) -> int:
        """Generación interna del plano de datos (se incrementa en cada ``bind_session``).

        Distinta del ``stream_id`` de red: identifica la re-identificación local
        del canal (reconexión/sustitución de transporte), no el flujo transmitido.
        """
        return self._generation

    @property
    def delivered_generation(self) -> int:
        """Generación de la última trama entregada por ``recv_frame_frag``.

        Se captura bajo el lock de sesión de forma atómica con la entrega, de
        modo que el consumidor (``AudioServer``) pueda etiquetar cada trama con
        la generación correcta aunque una reconexión ocurra justo después.
        """
        return self._delivered_generation

    @property
    def is_bound(self) -> bool:
        """True si el canal tiene una sesión v3 vinculada (clave presente)."""
        return self._session_key is not None

    @property
    def pending_frames(self) -> int:
        """Ocupación actual del buffer de reensamblado (tramas incompletas)."""
        return len(self._frame_buf)

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
        # Liberar el estado de reensamblado y las colas de secuencia.
        self._frame_buf.clear()
        self._buf.clear()
        self._last_frame_frags = None
        self._last_frame = None
