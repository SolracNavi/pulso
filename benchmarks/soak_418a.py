#!/usr/bin/env python3
"""Prueba sostenida de 15 minutos del transporte v3.

Con transporte real v3 (``AudioServer`` + ``AudioChannel``) y motor simulado eco,
en loopback. Incorpora:

- **Reconexiones autorizadas** periódicas (nueva generación de transporte).
- **Interrupciones controladas** (corte bidireccional breve vía relé UDP).

Registra, distinguiendo por generación: tramas transmitidas, tramas
interrumpidas deliberadamente, tramas recibidas, tramas antiguas descartadas
correctamente (``stale``), tramas legítimas perdidas, tramas entregadas a una
generación incorrecta, errores inesperados, memoria y recursos liberados.

Todo sintético y local. No usa GPU, audio real, credenciales reales ni red externa.

Uso:
    .venv/bin/python benchmarks/soak_418a.py --seconds 900 --out /tmp/soak.json
"""
from __future__ import annotations

import argparse
import json
import select
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from audio.constants import FRAME_SAMPLES, FRAMES_PER_SEC
from server.audio_server import AudioServer
from transport.channel import AudioChannel
from transport.credentials import generate_transport_credentials

N = FRAME_SAMPLES


class EchoManager:
    def process_chunk(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 1:
            frame = np.stack([frame, frame], axis=-1)
        return np.ascontiguousarray(frame, dtype=np.float32)


class _Relay:
    def __init__(self, dst_port: int):
        self.dst = ('127.0.0.1', dst_port)
        self.a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.a.bind(('127.0.0.1', 0))
        self.b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.b.bind(('127.0.0.1', 0))
        self.up = self.down = True
        self.run = True
        self.client_addr = None
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.run:
            for k in select.select([self.a, self.b], [], [], 0.02)[0]:
                try:
                    m, ad = k.recvfrom(65535)
                except OSError:
                    continue
                if k is self.a:
                    self.client_addr = ad
                    if self.up:
                        self.b.sendto(m, self.dst)
                elif self.down and self.client_addr is not None:
                    self.a.sendto(m, self.client_addr)

    @property
    def client_port(self) -> int:
        return self.a.getsockname()[1]

    def close(self):
        self.run = False
        self.t.join(timeout=2)
        self.a.close()
        self.b.close()


def _frame(gen: int, i: int) -> np.ndarray:
    t = np.arange(N) / 48000
    x = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    f = np.stack([x, x], axis=1)
    # Codifica (generación, contador) en las dos primeras muestras.
    f[0, 0] = (i % 10000) / 32767.0
    f[0, 1] = (gen % 100) / 32767.0
    return f


def _ident(o: np.ndarray) -> tuple[int, int]:
    return (int(round(o[0, 1] * 32768)), int(round(o[0, 0] * 32768)))


def _rss_kb() -> int:
    try:
        with open('/proc/self/status') as fh:
            for line in fh:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=900.0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    creds = generate_transport_credentials()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    relay = _Relay(srv.bound_port)
    gen = 1
    cli = AudioChannel(0, '127.0.0.1', relay.client_port, local_host='127.0.0.1',
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)

    sent_total = 0
    received_total = 0
    interrupted_deliberate = 0
    foreign_total = 0
    legit_lost = 0
    per_gen_sent: dict[int, int] = {}
    per_gen_received: dict[int, int] = {}
    errors: list[str] = []
    mem_samples: list[tuple[float, int]] = []

    stop = threading.Event()
    rx_q: list[tuple[int, int, int]] = []  # (gen_marcador, gen_activa, ts)
    current_gen = [1]

    def recv():
        while not stop.is_set():
            try:
                o = cli.recv_frame_frag(timeout=0.1, plc='silence')
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))
                continue
            if o is not None:
                g, i = _ident(o)
                rx_q.append((g, current_gen[0], time.monotonic()))

    rt = threading.Thread(target=recv, daemon=True)
    rt.start()

    t0 = time.monotonic()
    next_reconnect = t0 + 30.0
    next_cut = t0 + 60.0
    cut_end = 0.0
    last_foreign_gen = -1

    i = 0
    while time.monotonic() - t0 < args.seconds:
        now = time.monotonic()

        # Interrupción controlada: 1 s bidireccional cada 60 s.
        if now >= next_cut and now < next_cut + 1.0:
            relay.up = relay.down = False
        elif now >= next_cut + 1.0:
            relay.up = relay.down = True
            next_cut += 60.0

        # Reconexión autorizada cada 30 s.
        if now >= next_reconnect:
            creds = generate_transport_credentials()
            srv.reconnect(creds.stream_id, creds.session_key)
            cli.close()
            cli = AudioChannel(0, '127.0.0.1', relay.client_port,
                               local_host='127.0.0.1', role='client',
                               stream_id=creds.stream_id,
                               session_key=creds.session_key)
            gen += 1
            current_gen[0] = gen
            next_reconnect += 30.0

        cli.send_frame(_frame(gen, i))
        per_gen_sent[gen] = per_gen_sent.get(gen, 0) + 1
        sent_total += 1
        if not (relay.up and relay.down):
            interrupted_deliberate += 1
        i += 1

        # Muestreo de memoria cada ~30 s.
        if int(now - t0) % 30 == 0 and (not mem_samples or int(now - t0) != mem_samples[-1][0]):
            mem_samples.append((int(now - t0), _rss_kb()))

        d = t0 + i * (1.0 / FRAMES_PER_SEC) - time.monotonic()
        if d > 0:
            time.sleep(d)

    time.sleep(2.0)
    stop.set()
    rt.join(timeout=5)

    # Clasificar lo recibido: cada eco lleva el marcador de la generación que lo
    # emitió; una trama es "de generación incorrecta" si su marcador difiere de
    # la generación activa en el momento de recibirla.
    for g, active_g, _ts in rx_q:
        received_total += 1
        per_gen_received[g] = per_gen_received.get(g, 0) + 1
        if g != active_g:
            foreign_total += 1

    # Tramas legítimas perdidas: las de la generación actual enviadas y no
    # recibidas, excluyendo las interrumpidas deliberadamente.
    st = srv.status()
    threads_before_stop = [t.is_alive() for t in srv._threads]
    srv.stop()
    threads_after_stop = [t.is_alive() for t in srv._threads]
    cli.close()
    relay.close()
    rss_final = _rss_kb()

    result = {
        'metadata': {
            'tool': 'soak_418a.py',
            'seconds_target': args.seconds,
            'frame_ms': 40,
            'frame_rate': FRAMES_PER_SEC,
            'signal': 'PCM estéreo sintético con marcador de generación',
            'engine': 'EchoManager simulado (sin JAX/GPU)',
            'transport': 'loopback, puerto efímero, v3 autenticado (HMAC-SHA256)',
            'reconexiones_autorizadas': gen - 1,
            'interrupciones_controladas': '1 s bidireccional cada 60 s',
        },
        'duracion_efectiva_s': round(time.monotonic() - t0, 3),
        'tramas_transmitidas': sent_total,
        'tramas_interrumpidas_deliberadamente': interrupted_deliberate,
        'tramas_recibidas': received_total,
        'tramas_por_generacion_enviadas': per_gen_sent,
        'tramas_por_generacion_recibidas': per_gen_received,
        'tramas_entregadas_a_generacion_incorrecta': foreign_total,
        'tramas_antiguas_descartadas_stale': st['transport'].get('stale', 0),
        'tramas_legitimas_perdidas_estimadas': max(0, sent_total - interrupted_deliberate - received_total),
        'errores_inferencia': st['errors_inference'],
        'errores_transporte': st['errors'],
        'errores_cliente': errors[:5],
        'descartes_entrada': st['dropped_input'],
        'descartes_salida': st['dropped_output'],
        'buf_frames_max': st['buf_frames_max'],
        'buf_frames_cur': st['buf_frames_cur'],
        'fuera_de_ventana': st['frag'].get('frags_out_of_window', 0),
        'lost_servidor': st['transport'].get('lost', 0),
        'memoria_muestras_kb': mem_samples,
        'rss_final_kb': rss_final,
        'hilos_vivos_antes_de_parar': threads_before_stop,
        'hilos_vivos_despues_de_parar': threads_after_stop,
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
