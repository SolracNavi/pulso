"""Servidor temporal real (uvicorn + `server.app`) con motor de inferencia simulado.

Se ejecuta como subproceso para las pruebas del cliente musical simulado y para
la caracterización de latencia. El motor simulado devuelve el eco (estéreo) tras
un retardo configurable por bloque y, opcionalmente, una pausa única para
caracterizar la latencia acumulada.

Variables de entorno:
  SIM_HTTP_PORT       Puerto HTTP del plano de control (obligatorio).
  MAGENTA_AUDIO_PORT  Puerto UDP del transporte de audio.
  SIM_DELAY_MS        Retardo del motor por bloque (0 por defecto).
  SIM_PAUSE_BLOCK     Índice de bloque en el que el motor hace una pausa única.
  SIM_PAUSE_MS        Duración de la pausa (500 ms por defecto).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import server.app as app_module  # noqa: E402

DELAY_MS = float(os.environ.get('SIM_DELAY_MS', '0'))
PAUSE_BLOCK = int(os.environ.get('SIM_PAUSE_BLOCK', '-1'))
PAUSE_MS = float(os.environ.get('SIM_PAUSE_MS', '500'))


class _Waveform:
    def __init__(self, samples: np.ndarray):
        self.samples = samples
        self.num_samples = samples.shape[0]


class SimSession:
    def __init__(self):
        self.processed = 0

    def process(self, chunk: np.ndarray) -> _Waveform:
        n = self.processed
        self.processed += 1
        if n == PAUSE_BLOCK:
            time.sleep(PAUSE_MS / 1000.0)
        if DELAY_MS:
            time.sleep(DELAY_MS / 1000.0)
        if chunk.ndim == 1:
            chunk = np.stack([chunk, chunk], axis=-1)
        return _Waveform(np.ascontiguousarray(chunk, dtype=np.float32))

    def reset(self) -> None:
        self.processed = 0


class SimEngine:
    cfg_scales = {'musiccoca': 1.0, 'audio': 1.0, 'role': 1.0}

    def __init__(self):
        self.new_session_calls = 0

    def new_session(self, **kwargs) -> SimSession:
        self.new_session_calls += 1
        return SimSession()


manager = app_module.manager
manager.engine = SimEngine()
manager.model_status = 'loaded'
manager.audio_host = '127.0.0.1'
manager.audio_port = int(os.environ.get('MAGENTA_AUDIO_PORT', '7861'))
app_module.ensure_auth_token()

import uvicorn  # noqa: E402

uvicorn.run(app_module.app, host='127.0.0.1',
            port=int(os.environ['SIM_HTTP_PORT']), log_level='warning')
