"""Pruebas de separación de generaciones de transporte y carrera de envío.

Verifican que una trama de una generación anterior (recibida, en inferencia o
encolada) jamás se firme con las credenciales de la generación nueva ni se
entregue al cliente nuevo. Incluyen:

- Una prueba determinista con barreras que reproduce el cambio de generación
  durante una inferencia activa.
- Una prueba de que ``bind_transport`` (inicio sobre sesión activa, sustitución
  autorizada) también descarta las tramas de la generación anterior.
- Una prueba de carrera de envío/re-identificación (regresión de `bc69943`).

Todo usa motor simulado determinista, credenciales sintéticas y loopback.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from audio.constants import FRAME_SAMPLES
from server.audio_server import AudioServer
from transport import packet
from transport.channel import AudioChannel
from transport.credentials import generate_transport_credentials


def _frame() -> np.ndarray:
    t = np.arange(FRAME_SAMPLES) / 48000
    x = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    return np.stack([x, x], axis=1)


def _marked_frame(gen: int) -> np.ndarray:
    """Trama con el número de generación codificado en la primera muestra."""
    f = _frame()
    f[0, 0] = gen / 32767.0
    f[0, 1] = 0.0
    return f


def _marker(out: np.ndarray) -> int:
    return int(round(out[0, 0] * 32768))


def _creds():
    return generate_transport_credentials()


class _BlockingEcho:
    """Motor simulado que se detiene en ``process_chunk`` hasta que se libere."""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def process_chunk(self, frame: np.ndarray) -> np.ndarray:
        self.entered.set()
        self.release.wait(timeout=5.0)
        return np.ascontiguousarray(frame, dtype=np.float32)


class _SlowEcho:
    """Motor simulado con retardo fijo (para reproducir el ritmo del modelo)."""

    def __init__(self, ms: float):
        self.ms = ms

    def process_chunk(self, frame: np.ndarray) -> np.ndarray:
        if self.ms:
            time.sleep(self.ms / 1000.0)
        return np.ascontiguousarray(frame, dtype=np.float32)


def test_generation_change_during_inference_drops_stale_frame():
    """Cambio de generación con una inferencia en curso: la trama antigua no llega al cliente nuevo.

    Determinista (sin pausas estadísticas): el motor se bloquea con una barrera,
    se reconecta, y se libera el motor. La trama de la generación 1 que termina
    después del cambio debe descartarse y no entregarse al cliente de la
    generación 2.
    """
    creds1 = _creds()
    creds2 = _creds()
    blocking = _BlockingEcho()
    srv = AudioServer(blocking, port=0, stream_id=creds1.stream_id,
                      session_key=creds1.session_key)
    srv.start()
    port = srv.bound_port
    cli1 = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                        role='client', stream_id=creds1.stream_id,
                        session_key=creds1.session_key)
    cli1.send_frame(_marked_frame(1))
    assert blocking.entered.wait(5.0), 'el worker no entró en inferencia'
    # Reconexión autorizada con la inferencia todavía en curso.
    srv.reconnect(creds2.stream_id, creds2.session_key)
    blocking.release.set()  # la inferencia de la gen 1 termina después del cambio
    cli2 = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                        role='client', stream_id=creds2.stream_id,
                        session_key=creds2.session_key)
    cli2.send_frame(_marked_frame(2))
    out = cli2.recv_frame_frag(timeout=3.0, plc='silence')
    assert out is not None
    assert _marker(out) == 2, 'se entregó audio de la generación anterior'
    # La trama antigua se descartó al intentar firmarla.
    assert srv.channel.stats['stale'] >= 1
    srv.stop()
    cli1.close()
    cli2.close()


def test_bind_transport_drops_stale_frames():
    """Sustitución autorizada (``bind_transport``) no entrega tramas de la generación anterior.

    Reproduce la ruta de ``start`` sobre una sesión activa con ``takeover``: la
    cola de salida con audio de la generación anterior se descarta.
    """
    creds1 = _creds()
    creds2 = _creds()
    blocking = _BlockingEcho()
    srv = AudioServer(blocking, port=0, stream_id=creds1.stream_id,
                      session_key=creds1.session_key)
    srv.start()
    port = srv.bound_port
    cli1 = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                        role='client', stream_id=creds1.stream_id,
                        session_key=creds1.session_key)
    cli1.send_frame(_marked_frame(1))
    assert blocking.entered.wait(5.0)
    # Sustitución autorizada del transporte (equivalente a start con takeover).
    srv.bind_transport(creds2.stream_id, creds2.session_key)
    blocking.release.set()
    cli2 = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                        role='client', stream_id=creds2.stream_id,
                        session_key=creds2.session_key)
    cli2.send_frame(_marked_frame(2))
    out = cli2.recv_frame_frag(timeout=3.0, plc='silence')
    assert out is not None
    assert _marker(out) == 2
    srv.stop()
    cli1.close()
    cli2.close()


def test_reconnect_drains_and_no_stale_at_60ms():
    """Con motor de 60 ms (sobrecarga), la reconexión no filtra audio anterior.

    Prueba estadística ligera (los casos deterministas de arriba son la garantía
    principal): un cliente de la generación anterior sigue emitiendo durante la
    reconexión y el cliente nuevo solo recibe audio de su propia generación.
    """
    creds1 = _creds()
    creds2 = _creds()
    srv = AudioServer(_SlowEcho(60.0), port=0, stream_id=creds1.stream_id,
                      session_key=creds1.session_key)
    srv.start()
    port = srv.bound_port
    cli1 = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                        role='client', stream_id=creds1.stream_id,
                        session_key=creds1.session_key)
    on = threading.Event()
    on.set()

    def emit_old():
        while on.is_set():
            cli1.send_frame(_marked_frame(1))
            time.sleep(0.04)

    t = threading.Thread(target=emit_old, daemon=True)
    t.start()
    time.sleep(0.2)
    srv.reconnect(creds2.stream_id, creds2.session_key)
    cli2 = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                        role='client', stream_id=creds2.stream_id,
                        session_key=creds2.session_key)
    seen = []
    for _ in range(6):
        cli2.send_frame(_marked_frame(2))
        deadline = time.monotonic() + 0.04
        while time.monotonic() < deadline:
            out = cli2.recv_frame_frag(timeout=0.01, plc='silence')
            if out is not None:
                seen.append(_marker(out))
    on.clear()
    t.join(timeout=2)
    assert seen and all(m == 2 for m in seen), f'audio ajeno entregado: {seen}'
    srv.stop()
    cli1.close()
    cli2.close()


def test_send_frame_fragments_share_one_identity_under_rebind(monkeypatch):
    """El candado de sesión garantiza que una trama se firma con una sola identidad.

    Detecta la mutación M2 (anular el candado): con identidades **distintas**, sin
    el candado ``send_frame`` relee ``stream_id`` y ``_tx_key`` en cada fragmento y
    una misma trama puede salir firmada con la identidad vieja y con la nueva
    (fragmentos mezclados). Con el candado, cada trama se firma íntegra con la
    identidad vigente en el instante de la llamada.
    """
    creds_a = _creds()
    creds_b = _creds()
    ch = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=1,
                      role='client', stream_id=creds_a.stream_id,
                      session_key=creds_a.session_key)
    recorded: list[tuple[int, int, int]] = []  # (stream_id, generation, frame_id)
    orig = packet.pack_fragment_v3

    def spy(payload, *, stream_id, frame_id, frag_index, **kwargs):
        # ``generation`` identifica de forma única la invocación de ``send_frame``
        # (dentro de una generación, ``frame_id`` es monotónico y no se reutiliza).
        recorded.append((stream_id, ch.generation, frame_id))
        return orig(payload, stream_id=stream_id, frame_id=frame_id,
                    frag_index=frag_index, **kwargs)

    monkeypatch.setattr(packet, 'pack_fragment_v3', spy)
    stop = threading.Event()

    def rebind():
        i = 0
        while not stop.is_set():
            creds = creds_b if i % 2 else creds_a
            ch.bind_session(creds.stream_id, creds.session_key, role='client')
            i += 1

    t = threading.Thread(target=rebind, daemon=True)
    t.start()
    try:
        for _ in range(300):
            ch.send_frame(_frame())
    finally:
        stop.set()
        t.join(timeout=2)
        ch.close()

    frames: dict[tuple[int, int], set[int]] = {}
    for sid, gen, fid in recorded:
        frames.setdefault((gen, fid), set()).add(sid)
    assert frames, 'no se firmó ningún fragmento'
    mixed = [key for key, sids in frames.items() if len(sids) > 1]
    assert not mixed, f'tramas con identidad mezclada: {mixed[:5]}'


def test_concurrent_send_and_bind_no_errors():
    """Carrera envío/re-identificación (regresión de `bc69943`).

    Con el candado de sesión anulado (mutación), ``send_frame`` y ``bind_session``
    se intercalan y producen errores (TypeError/struct.error) contados en
    ``stats['errors']``. Con el candado correcto, cero errores.
    """
    creds = _creds()
    srv = AudioServer(_SlowEcho(0.0), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    stop = threading.Event()

    def emit():
        i = 0
        while not stop.is_set():
            cli.send_frame(_marked_frame(i % 9000))
            i += 1
            time.sleep(0.0005)

    t = threading.Thread(target=emit, daemon=True)
    t.start()
    t0 = time.monotonic()
    binds = 0
    while time.monotonic() - t0 < 1.5:
        # Re-identificación en caliente con la MISMA identidad (la emisión sigue
        # siendo válida; solo cambia el estado interno del plano de datos).
        srv.channel.bind_session(creds.stream_id, creds.session_key, role='server')
        cli._seq = 0
        binds += 1
        time.sleep(0.002)
    stop.set()
    t.join(timeout=2)
    assert binds > 0
    assert srv.stats['errors'] == 0, f'errores de carrera de envío: {srv.stats["errors"]}'
    srv.stop()
    cli.close()
