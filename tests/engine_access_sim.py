"""Servidor real para las pruebas de acceso al motor.

Combina en un solo motor simulado las tres operaciones que comparten el intérprete
TFLite: ``generate`` (bloqueante, ``SIM_GEN_SEC``), ``new_session``+``process``
(eco con retardo ``SIM_ECHO_DELAY_MS`` por trama) y contadores de inferencias
activas/simultáneas. Un endpoint de prueba ``/_sim/counters`` (autenticado como
cualquier otra ruta) expone los contadores al test.

Variables de entorno:
  SIM_HTTP_PORT       Puerto HTTP (obligatorio).
  MAGENTA_AUDIO_PORT  Puerto UDP del transporte.
  SIM_GEN_SEC         Duración del bloqueo de ``generate`` (segundos).
  SIM_ECHO_DELAY_MS   Retardo del eco por trama (ms).
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import server.app as app_module  # noqa: E402

SIM_GEN_SEC = float(os.environ.get('SIM_GEN_SEC', '2'))
SIM_ECHO_DELAY_MS = float(os.environ.get('SIM_ECHO_DELAY_MS', '5'))


class _Waveform:
    def __init__(self, samples):
        self.samples = samples
        self.num_samples = samples.shape[0]

    @property
    def seconds(self) -> float:
        return self.samples.shape[0] / 48000.0


class SimSession:
    def __init__(self, engine):
        self.engine = engine

    def process(self, chunk: np.ndarray) -> _Waveform:
        self.engine._enter()
        try:
            if SIM_ECHO_DELAY_MS:
                time.sleep(SIM_ECHO_DELAY_MS / 1000.0)
            if chunk.ndim == 1:
                chunk = np.stack([chunk, chunk], axis=-1)
            return _Waveform(np.ascontiguousarray(chunk, dtype=np.float32))
        finally:
            self.engine._exit()

    def reset(self) -> None:
        pass


class CoordinatedEngine:
    cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}
    temperature = 1.0
    top_k = 30

    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.generate_calls = 0
        self._lock = threading.Lock()

    def _enter(self) -> None:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)

    def _exit(self) -> None:
        with self._lock:
            self.active -= 1

    def new_session(self, **kwargs) -> SimSession:
        return SimSession(self)

    def generate(self, input_audio=None, **kwargs):
        self._enter()
        try:
            time.sleep(SIM_GEN_SEC)
            with self._lock:
                self.generate_calls += 1
            n = int(np.asarray(input_audio).shape[0]) if input_audio is not None else 0
            return _Waveform(np.zeros((n, 2), np.float32)), None
        finally:
            self._exit()


manager = app_module.manager
manager.engine = CoordinatedEngine()
manager.model_status = 'loaded'
manager.audio_host = '127.0.0.1'
manager.audio_port = int(os.environ.get('MAGENTA_AUDIO_PORT', '7861'))
app_module._gpu_info = lambda: {}
app_module.ensure_auth_token()

# Si se pide, hacer que el análisis sea lento para verificar que el
# event loop no se bloquea durante /api/analyze.
SIM_ANALYZE_SEC = float(os.environ.get('SIM_ANALYZE_SEC', '0'))
if SIM_ANALYZE_SEC > 0:
    import audio.analysis as _analysis
    _original_analyze = _analysis.analyze

    def _slow_analyze(x, sr):
        time.sleep(SIM_ANALYZE_SEC)
        return _original_analyze(x, sr)

    _analysis.analyze = _slow_analyze

# Endpoint de prueba (solo en este servidor simulado): expone los contadores de
# concurrencia del motor. Queda protegido por la autenticación por defecto.
from fastapi import APIRouter  # noqa: E402

_sim_router = APIRouter()


@_sim_router.get('/_sim/counters')
def _sim_counters():
    e = manager.engine
    return {'active': e.active, 'max_active': e.max_active,
            'generate_calls': e.generate_calls}


app_module.app.include_router(_sim_router)

import uvicorn  # noqa: E402

uvicorn.run(app_module.app, host='127.0.0.1',
            port=int(os.environ['SIM_HTTP_PORT']), log_level='warning')
