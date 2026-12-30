"""Servidor temporal real (uvicorn + `server.app`) con motor de generación BLOQUEANTE.

Regresión Reproduce el defecto en el que `/api/generate` retiene
el candado de inferencia durante toda la generación (decenas de segundos). El
motor simulado bloquea ``SIM_GEN_SEC`` segundos en ``generate()``, de modo que la
prueba puede verificar —durante ese bloqueo— que ``/api/v1/health``, ``/``,
``/api/status`` y el WebSocket siguen respondiendo.

Variables de entorno:
  SIM_HTTP_PORT  Puerto HTTP del plano de control (obligatorio).
  SIM_GEN_SEC    Duración del bloqueo de ``engine.generate`` (segundos; 4 por defecto).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import server.app as app_module  # noqa: E402

SIM_GEN_SEC = float(os.environ.get('SIM_GEN_SEC', '4'))


class _Waveform:
    def __init__(self, samples: np.ndarray):
        self.samples = samples

    @property
    def seconds(self) -> float:
        return self.samples.shape[0] / 48000.0


class BlockingEngine:
    cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}
    temperature = 1.0
    top_k = 30

    def generate(self, input_audio=None, **kwargs):
        # Bloquea el candado de inferencia el tiempo de una generación larga.
        time.sleep(SIM_GEN_SEC)
        n = int(np.asarray(input_audio).shape[0]) if input_audio is not None else 0
        return _Waveform(np.zeros((n, 2), np.float32)), None


manager = app_module.manager
manager.engine = BlockingEngine()
manager.model_status = 'loaded'
# Determinismo: no consultar nvidia-smi durante las mediciones de latencia de la
# regresión (la consulta de estado no es lo que se verifica aquí).
app_module._gpu_info = lambda: {}
app_module.ensure_auth_token()

import uvicorn  # noqa: E402

uvicorn.run(app_module.app, host='127.0.0.1',
            port=int(os.environ['SIM_HTTP_PORT']), log_level='warning')
