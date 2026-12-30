"""Bloque A: compensación en el modo demo.

Una validación previa detectó que el archivo de la demo perdía
40 ms adicionales (la sesión de streaming descarta la primera salida por el
priming del encoder) y quedaba con el mismo adelanto de 280 ms. Este módulo
verifica, con un motor y una sesión simulados (sin GPU ni pesos), que:

- la demo recupera la última trama (la duración coincide con la referencia), y
- aplica exactamente una vez la compensación offline de 7 tramas (sin duplicarla
  y sin compensar el transporte en vivo, que sigue siendo responsabilidad de la
  sesión de streaming y no de esta corrección).
"""
from __future__ import annotations

import threading
import time

import numpy as np
import soundfile as sf
import pytest

from inference.engine import FRAME_SAMPLES, SAMPLE_RATE
from server.demo import DemoPlayer

F = FRAME_SAMPLES
K = 7  # tramas de compensación


class _Waveform:
    def __init__(self, samples):
        self.samples = samples


class _FakeSession:
    """Sesión de streaming simulada: descarta la primera salida (priming) y
    después emite una trama numerada por llamada. El marcador ``(n+1)/16`` es
    exacto en la conversión int16 de ``sf.write`` (0,0625 → 2048), lo que permite
    verificar el orden exacto tras leer el WAV como int16."""

    def __init__(self):
        self.calls = 0

    def process(self, chunk):
        self.calls += 1
        if self.calls == 1:
            return _Waveform(np.zeros((0, 2), np.float32))
        n = self.calls - 2  # 0, 1, 2, ...
        arr = np.zeros((F, 2), np.float32)
        arr[0, 0] = (n + 1) / 16.0
        arr[0, 1] = (n + 1) / 32.0
        return _Waveform(arr)


class _FakeEngine:
    cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}

    def new_session(self, style=None, role=None, cfg_scales=None):
        return _FakeSession()


class _FakeManager:
    def __init__(self):
        self.engine = _FakeEngine()
        # El DemoPlayer usa el candado de inferencia del gestor.
        self._lock = threading.RLock()

    def end_demo(self):
        pass


def _markers(path) -> np.ndarray:
    data, _ = sf.read(path, dtype='int16', always_2d=True)
    return data[::F, 0].astype(np.int64)


def test_demo_recovers_frame_and_compensates_once(tmp_path, monkeypatch):
    # Acelerar el ritmo real del demo (no afecta la lógica de generación).
    monkeypatch.setattr('server.demo.time.sleep', lambda s: None)

    total = 8  # 8 tramas de referencia (320 ms)
    wav_path = tmp_path / 'ref.wav'
    sf.write(str(wav_path), np.zeros((total * F, 2), np.float32), SAMPLE_RATE)

    out_dir = tmp_path / 'demo'
    out_dir.mkdir()
    demo = DemoPlayer(_FakeManager(), out_dir)
    demo.start(wav_path, 'bass', 'bass')

    # Esperar a que termine (el demo procesa al ritmo real, pero sleep está
    # anulado por monkeypatch).
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        st = demo.status()
        if st['status'] in ('done', 'error'):
            break
        time.sleep(0.01)
    assert demo.status()['status'] == 'done', demo.status()

    out_path = out_dir / 'demo_acompanamiento.wav'
    assert out_path.is_file()
    markers = _markers(str(out_path))
    # Duración de la referencia (8 tramas): la trama perdida por el priming se
    # recupera con la trama final de flush.
    assert markers.shape == (total,)
    # Compensación exactamente una vez: 7 tramas de silencio al comienzo y la
    # trama 0 (marcador 1/16 → 2048) en la posición 7. Sin wrap ni doble
    # compensación.
    assert np.array_equal(markers[:K], np.zeros(K, dtype=markers.dtype))
    assert markers[K] == 2048  # marcador de la trama 0 (1/16 × 32768)

    # Metadatos con la compensación registrada.
    meta_path = out_dir / 'metadata.json'
    assert meta_path.is_file()
    import json
    meta = json.loads(meta_path.read_text())
    assert meta['alignment']['applied_frames'] == K
    assert meta['alignment']['applied_ms'] == 280
