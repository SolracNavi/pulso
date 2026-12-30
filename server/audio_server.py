"""Servidor de audio UDP desacoplado.

Arquitectura por etapas independientes para no acoplar la espera del socket a la
inferencia (causa del cuello de botella anterior):

  receptor (hilo) ──> cola de entrada (acotada) ──> worker (inferencia)
        ──> cola de salida (acotada) ──> transmisor (hilo)

- Preserva el orden temporal y el estado incremental (un solo worker, FIFO).
- Colas acotadas: ante sobrecarga se descarta la trama MÁS ANTIGUA y se cuenta.
- Instrumentación por etapas con relojes monotónicos (p50/p95/p99/max).
"""
from __future__ import annotations

import logging
import queue
import threading
import time

import numpy as np

from inference.engine import FRAME_SAMPLES
from transport.channel import AudioChannel, DEFAULT_SERVER_PORT
from transport import packet

logger = logging.getLogger(__name__)

# Perfiles de jitter buffer. Cada perfil define el tamaño
# de las colas (que acotan la latencia adicional) y la latencia estimada.
JITTER_PROFILES = {
    'low_latency': {'label': 'Baja latencia', 'in_queue': 4, 'out_queue': 4,
                    'added_ms': 160},
    'balanced': {'label': 'Equilibrado', 'in_queue': 8, 'out_queue': 8,
                 'added_ms': 320},
    'max_stability': {'label': 'Máxima estabilidad', 'in_queue': 16, 'out_queue': 16,
                      'added_ms': 640},
}


class _Timing:
    """Acumulador de tiempos por etapa (muestras limitadas, percentiles)."""

    def __init__(self, max_samples: int = 4000):
        self.max_samples = max_samples
        self.samples: list[float] = []
        self._lock = threading.Lock()

    def add(self, dt: float) -> None:
        with self._lock:
            self.samples.append(dt)
            if len(self.samples) > self.max_samples:
                self.samples = self.samples[-self.max_samples:]

    def summary(self) -> dict:
        with self._lock:
            if not self.samples:
                return {'count': 0, 'p50': 0.0, 'p95': 0.0, 'p99': 0.0, 'max': 0.0}
            s = sorted(self.samples)
            n = len(s)

            def pct(p):
                return s[min(n - 1, int(n * p))]
            return {'count': n, 'p50_ms': round(pct(0.5) * 1000, 2),
                    'p95_ms': round(pct(0.95) * 1000, 2),
                    'p99_ms': round(pct(0.99) * 1000, 2),
                    'max_ms': round(s[-1] * 1000, 2)}


class AudioServer:
    def __init__(self, manager, port: int = DEFAULT_SERVER_PORT,
                 host: str = '127.0.0.1',
                 in_queue_size: int = 8, out_queue_size: int = 8,
                 plc: str = 'reuse', max_datagram: int = packet.MAX_DATAGRAM_BYTES,
                 stream_id: int | None = None, session_key: bytes | None = None):
        self.manager = manager
        self.host = host
        self.channel = AudioChannel(local_port=port, local_host=host, role='server')
        self.port = port
        self.plc = plc
        self.max_datagram = max_datagram
        # Vincular la identidad de transporte v3 (si se proporciona; si no, el
        # servidor se re-vincula en `start`/`reconnect`). ``bind_session``
        # reinicia contadores y buffers y fija el par a `None` (re-aprendizaje).
        self.channel.bind_session(stream_id, session_key, role='server')
        self.running = False
        self._threads: list[threading.Thread] = []
        self._in_q: queue.Queue = queue.Queue(maxsize=in_queue_size)
        self._out_q: queue.Queue = queue.Queue(maxsize=out_queue_size)
        self.stats = {
            'frames_in': 0, 'frames_out': 0, 'rtf': None,
            'dropped_input': 0, 'dropped_output': 0,
            # Errores clasificados: ``errors`` = recuperables de
            # transporte (recv/send); ``errors_inference`` = inferencia.
            'errors': 0, 'errors_inference': 0,
            # Sesión de transporte: generaciones vinculadas (inicio o
            # reconexión autorizada) y reconexiones en caliente.
            'session_binds': 0, 'reconnects': 0,
        }
        self.timings = {
            'recv': _Timing(), 'process': _Timing(), 'send': _Timing(),
            'in_q_wait': _Timing(), 'out_q_wait': _Timing(),
        }
        # Control de inundación del registro de errores (máx. 1 traza/segundo).
        self._last_error_log = 0.0
        self._q_lock = threading.Lock()

    @property
    def bound_port(self) -> int:
        """Puerto UDP local asignado por el SO (permite usar ``port=0`` en tests)."""
        return self.channel.bound_port

    @property
    def stream_id(self) -> int | None:
        """Identidad de flujo v3 actual del transporte del servidor."""
        return self.channel.stream_id

    def bind_transport(self, stream_id: int, session_key: bytes) -> None:
        """Vincula una identidad de transporte v3 (inicio de sesión).

        Además de renovar la identidad, vacía las colas de entrada/salida y la
        generación interna avanza: una trama de la generación anterior en
        vuelo no se entrega a la nueva.
        """
        with self._q_lock:
            self._drain_queue(self._in_q)
            self._drain_queue(self._out_q)
        self.channel.bind_session(stream_id, session_key, role='server')
        self.stats['session_binds'] += 1

    def reconnect(self, stream_id: int, session_key: bytes) -> None:
        """Reconexión autorizada: renueva identidad y credenciales del transporte.

        - Renueva ``stream_id`` y la clave efímera (la anterior queda invalidada:
          sus datagramas ya no superan la verificación HMAC).
        - Limpia los estados de reensamblado y reinicia los contadores de
          transporte (``bind_session``) sin cerrar la socket (el puerto no cambia).
        - Vacía las colas de entrada/salida para que tramas de la generación
          anterior no se entreguen a la nueva.
        - **No** recarga el modelo ni reinicia el motor de inferencia: solo se
          renueva el plano de datos.
        """
        with self._q_lock:
            self._drain_queue(self._in_q)
            self._drain_queue(self._out_q)
        self.channel.bind_session(stream_id, session_key, role='server')
        self.stats['session_binds'] += 1
        self.stats['reconnects'] += 1

    @staticmethod
    def _drain_queue(q: 'queue.Queue') -> None:
        """Descarta todas las tramas pendientes de una cola (sin bloquear)."""
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                return

    # ------------------------------------------------------------------ bucles
    def _log_error(self, where: str) -> None:
        """Registra una traza de error sin inundar el log (máx. 1/s)."""
        now = time.monotonic()
        if now - self._last_error_log >= 1.0:
            self._last_error_log = now
            logger.exception('AudioServer: error recuperable en %s', where)

    def _receive_loop(self) -> None:
        while self.running:
            try:
                t0 = time.monotonic()
                frame = self.channel.recv_frame_frag(timeout=0.05, plc=self.plc)
                self.timings['recv'].add(time.monotonic() - t0)
            except Exception:
                # Un datagrama inválido ya se descarta en el receptor; esto solo
                # ocurre ante un error inesperado. Registrar, contar y continuar.
                self.stats['errors'] += 1
                self._log_error('receive_loop')
                time.sleep(0.001)  # evita un bucle caliente ante error persistente
                continue
            if frame is None:
                continue  # sin datos; no procesar silencio
            self._put_in(self.channel.delivered_generation, frame)

    def _put_in(self, generation: int, frame: np.ndarray) -> None:
        """Inserta ``(generación, trama)`` en la cola de entrada; descarta la más
        antigua ante saturación y las tramas de una generación anterior."""
        if generation != self.channel.generation:
            self.stats['dropped_input'] += 1
            return
        try:
            self._in_q.put_nowait((generation, frame))
        except queue.Full:
            try:
                self._in_q.get_nowait()  # descarta la más antigua
                self.stats['dropped_input'] += 1
            except queue.Empty:
                pass
            try:
                self._in_q.put_nowait((generation, frame))
            except queue.Full:
                self.stats['dropped_input'] += 1
        self.stats['frames_in'] += 1

    def _worker_loop(self) -> None:
        while self.running:
            t0 = time.monotonic()
            generation, frame = self._in_q.get()
            self.timings['in_q_wait'].add(time.monotonic() - t0)
            if generation != self.channel.generation:
                # Trama de una generación anterior: no desperdiciar inferencia.
                self.stats['dropped_input'] += 1
                continue
            try:
                t0 = time.monotonic()
                out = self.manager.process_chunk(frame)
                dt = time.monotonic() - t0
                self.timings['process'].add(dt)
            except Exception:
                # Error de inferencia recuperable: descartar la trama y continuar.
                self.stats['errors_inference'] += 1
                self._log_error('worker_loop')
                time.sleep(0.001)
                continue
            if out.shape[0]:
                self.stats['rtf'] = dt / (out.shape[0] / 48000)
                self._put_out(generation, out)
            self.stats['frames_out'] += 1

    def _put_out(self, generation: int, out: np.ndarray) -> None:
        try:
            self._out_q.put_nowait((generation, out))
        except queue.Full:
            try:
                self._out_q.get_nowait()  # descarta la más antigua
                self.stats['dropped_output'] += 1
            except queue.Empty:
                pass
            try:
                self._out_q.put_nowait((generation, out))
            except queue.Full:
                self.stats['dropped_output'] += 1

    def _send_loop(self) -> None:
        while self.running:
            t0 = time.monotonic()
            generation, out = self._out_q.get()
            self.timings['out_q_wait'].add(time.monotonic() - t0)
            try:
                t0 = time.monotonic()
                # ``send_frame`` descarta la trama si su generación ya no coincide
                # con la del canal, bajo el candado de sesión.
                self.channel.send_frame(out, max_datagram=self.max_datagram,
                                        generation=generation)
                self.timings['send'].add(time.monotonic() - t0)
            except Exception:
                self.stats['errors'] += 1
                self._log_error('send_loop')
                time.sleep(0.001)

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self._threads = [
            threading.Thread(target=self._receive_loop, daemon=True, name='audio-recv'),
            threading.Thread(target=self._worker_loop, daemon=True, name='audio-worker'),
            threading.Thread(target=self._send_loop, daemon=True, name='audio-send'),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self.running = False
        # Desbloquear los get() con sentinelas (tuplas ``(generación, trama)``).
        gen = self.channel.generation
        sentinel = (gen, np.zeros((FRAME_SAMPLES, 2), np.float32))
        for _ in self._threads:
            try:
                self._in_q.put_nowait(sentinel)
                self._out_q.put_nowait(sentinel)
            except queue.Full:
                pass
        for t in self._threads:
            t.join(timeout=2)
        self.channel.close()

    def status(self) -> dict:
        st = dict(self.stats, transport=self.channel.stats,
                  timings={k: v.summary() for k, v in self.timings.items()},
                  frag=self.channel.stats_frag)
        st['latency_ms'] = self._latency_estimate()
        # Estado de los hilos y ocupación de buffers.
        st['threads'] = {t.name: t.is_alive() for t in self._threads}
        st['buf_frames_cur'] = self.channel.pending_frames
        st['buf_frames_max'] = self.channel.stats_frag.get('buf_frames_max', 0)
        # Identidad de transporte v3: se expone solo la presencia de una
        # sesión vinculada y su id de flujo, **nunca** la clave efímera.
        st['transport_bound'] = self.channel.is_bound
        st['stream_id'] = self.channel.stream_id
        # Generación interna del plano de datos: distinta del stream_id.
        st['transport_generation'] = self.channel.generation
        return st

    def _latency_estimate(self) -> dict:
        """Desglose de latencia de extremo a extremo (estimado, sin relojes comunes).

        `transport_ms` (RTT) no lo mide el servidor: se estima aparte (ver
        `scripts/latency_diag.py`). Los demás son medidos por la instrumentación.
        """
        def p50(name):
            s = self.timings.get(name)
            return s.summary().get('p50_ms', 0.0) if s else 0.0
        recv = p50('recv')
        in_q = p50('in_q_wait')
        proc = p50('process')
        out_q = p50('out_q_wait')
        send = p50('send')
        rtt = 0.0  # medido aparte (RTT de red), no inventar aquí
        return {
            'rtt_ms': rtt, 'recv_ms': recv, 'in_queue_ms': in_q,
            'inference_ms': proc, 'out_queue_ms': out_q, 'send_ms': send,
            'server_total_ms': round(recv + in_q + proc + out_q + send, 2),
        }
