#!/usr/bin/env python3
"""Medición de fuga entre generaciones de transporte.

Reproduce la metodología de ``exp_fuga_manager.py`` de una revisión interna con la
ruta real ``SessionManager`` + motor SIMULADO determinista. A diferencia del
original, la sustitución de una sesión activa se ejercita por la vía autorizada
(``start_session(takeover=True)``): la vía accidental ahora devuelve 409 y
no sustituye nada.

Criterio de aceptación: CERO tramas de una generación anterior entregadas a la
siguiente, en cualquier tiempo de inferencia simulado y en ambas vías
(reconexión y sustitución autorizada).

Todo es sintético y local (loopback, puerto efímero, credenciales sintéticas,
motor simulado). No usa GPU, audio real ni red externa.

Uso:
    .venv/bin/python benchmarks/generation_leak.py --cycles 40 --out /tmp/fuga.json
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import server.app as app_module
from transport.channel import AudioChannel
from transport.credentials import TransportCredentials


class _Waveform:
    def __init__(self, x):
        self.samples = x
        self.num_samples = x.shape[0]


class _Session:
    delay = 0.0

    def process(self, x):
        time.sleep(_Session.delay)
        return _Waveform(np.ascontiguousarray(np.array(x)))


class _Engine:
    cfg_scales = {}
    temperature = 1.0
    top_k = 1

    def new_session(self, **kwargs):
        return _Session()


def _frame(gen: int) -> np.ndarray:
    f = np.full((1920, 2), 0.1, np.float32)
    f[0, 0] = gen / 32767.0
    return f


def _marker(o: np.ndarray) -> int:
    return int(round(o[0, 0] * 32768))


def _run_cycle(mode: str) -> tuple[bool, int]:
    manager = app_module.manager
    A = TransportCredentials.from_dict(manager.start_session()['transport'])
    port = manager.audio_server.bound_port
    ca = AudioChannel(0, '127.0.0.1', port, local_host='127.0.0.1',
                      stream_id=A.stream_id, session_key=A.session_key)
    on = [True]

    def emit():
        while on:
            ca.send_frame(_frame(1))
            time.sleep(0.04)

    t = threading.Thread(target=emit, daemon=True)
    t.start()
    time.sleep(0.6 + 0.04 * np.random.rand())
    if mode == 'reconnect':
        B = TransportCredentials.from_dict(manager.reconnect_session()['transport'])
    else:  # takeover
        B = TransportCredentials.from_dict(
            manager.start_session(takeover=True)['transport'])
    cb = AudioChannel(0, '127.0.0.1', port, local_host='127.0.0.1',
                      stream_id=B.stream_id, session_key=B.session_key)
    foreign = 0
    for _ in range(12):
        cb.send_frame(_frame(2))
        deadline = time.monotonic() + 0.04
        while time.monotonic() < deadline:
            o = cb.recv_frame_frag(timeout=0.01)
            if o is not None and _marker(o) == 1:
                foreign += 1
    on.clear()
    t.join(timeout=2)
    manager.stop_session()
    ca.close()
    cb.close()
    return foreign > 0, foreign


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cycles', type=int, default=40)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    manager = app_module.manager
    manager.engine = _Engine()
    manager.audio_port = 0
    delays = [0.0, 0.025, 0.030, 0.034, 0.038, 0.040, 0.050, 0.060]
    modes = ['reconnect', 'takeover']

    results = {}
    for mode in modes:
        for delay in delays:
            _Session.delay = delay
            affected = 0
            total_foreign = 0
            for _ in range(args.cycles):
                has_foreign, foreign = _run_cycle(mode)
                affected += has_foreign
                total_foreign += foreign
            results[f'{mode} motor {int(delay * 1000)} ms'] = {
                'ciclos': args.cycles,
                'ciclos_con_audio_ajeno': affected,
                'tramas_ajenas_total': total_foreign,
            }
    out = {
        'metadata': {
            'tool': 'generation_leak.py',
            'criterio': 'CERO tramas de una generación anterior entregadas a la siguiente',
            'rutas': 'SessionManager.reconnect_session y start_session(takeover=True)',
            'motor': 'simulado determinista (SessionManager real)',
            'transport': 'loopback, puerto efímero, v3 autenticado',
        },
        'results': results,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
