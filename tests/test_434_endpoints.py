"""Integración del tempo y pre-roll en los endpoints.

Verifica, con motor **simulado** (sin GPU ni pesos), que:

- ``/api/generate`` resuelve el tempo/pre-roll en pulsos (manual, libre y
  automático con metrónomo sintético) y lo entrega al motor una sola vez.
- Los valores inválidos (BPM NaN/infinito/fuera de rango, modo y pre-roll
  desconocidos) responden 400 sin tocar el motor.
- El audio más corto que el pre-roll se recorta sin error y sin desplazar el
  comienzo.
- Las capas de proyecto y las versiones usan la misma resolución centralizada y
  registran los parámetros solicitados y efectivos.
- La API v1 conserva el contrato ``pre_roll_sec`` (legacy) y además acepta los
  parámetros musicales nuevos sin romper clientes anteriores.
"""
from __future__ import annotations

import io
import json
import time

import numpy as np
import pytest
import soundfile as sf

from audio.constants import FRAME_SAMPLES

F = FRAME_SAMPLES


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
class _FakeWaveform:
    def __init__(self, samples):
        self.samples = samples

    @property
    def seconds(self):
        return self.samples.shape[0] / 48000.0


def _wav_bytes_from(samples: np.ndarray, sr: int = 48000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format='WAV')
    return buf.getvalue()


def _silence(frames: int) -> np.ndarray:
    return np.zeros((frames * F, 2), np.float32)


def _metronome(bpm: float, dur: float = 5.0, sr: int = 48000) -> np.ndarray:
    n = int(sr * dur)
    y = np.zeros(n, dtype=np.float32)
    step = int(round(sr * 60.0 / bpm))
    if step > 0:
        y[::step] = 1.0
    return np.stack([y, 0.9 * y], axis=-1)


def _spy_generate(calls: list):
    """Spy de ``SessionManager.generate_offline_audio`` (captura los kwargs).

    Se asigna como atributo de instancia (``monkeypatch.setattr``), por lo que se
    invoca **sin** enlazar ``self``: el primer argumento posicional es el audio.
    """

    def generate_offline_audio(audio, **kw):
        calls.append({'frames_in': len(audio) // F, **kw})
        return _FakeWaveform(np.zeros((len(audio), 2), np.float32))

    return generate_offline_audio


class _FakeEngine:
    cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}
    temperature = 1.0
    top_k = 30


@pytest.fixture
def app_client(admin_headers):
    import server.app as app_module
    from fastapi.testclient import TestClient
    return app_module, TestClient(app_module.app, headers=admin_headers)


# --------------------------------------------------------------------------- #
# /api/generate — modalidades
# --------------------------------------------------------------------------- #
def test_generate_manual_mode_sizes_preroll_in_beats(app_client, monkeypatch):
    app_module, client = app_client
    calls: list = []
    monkeypatch.setattr(app_module.manager, 'engine', _FakeEngine())
    monkeypatch.setattr(app_module.manager, 'generate_offline_audio', _spy_generate(calls))

    r = client.post('/api/generate', files={'file': ('a.wav', _wav_bytes_from(_silence(125)), 'audio/wav')},
                    params={'role': 'bass', 'tempo_mode': 'manual', 'bpm': 120,
                            'pre_roll_beats': 8})
    assert r.status_code == 200, r.text
    assert len(calls) == 1
    # 8 pulsos a 120 BPM = 4 s = 100 tramas.
    assert calls[0]['pre_roll_sec'] == pytest.approx(4.0)
    assert calls[0]['pre_roll_audio'].shape == (100 * F, 2)
    # La compensación de 280 ms sigue aplicándose (rutas offline intactas).
    assert r.headers.get('X-Alignment-Ms') == '280'
    assert r.headers.get('X-Pre-Roll-Beats') == '8'


def test_generate_libre_mode_no_preroll(app_client, monkeypatch):
    app_module, client = app_client
    calls: list = []
    monkeypatch.setattr(app_module.manager, 'engine', _FakeEngine())
    monkeypatch.setattr(app_module.manager, 'generate_offline_audio', _spy_generate(calls))

    r = client.post('/api/generate', files={'file': ('a.wav', _wav_bytes_from(_silence(50)), 'audio/wav')},
                    params={'role': 'bass', 'tempo_mode': 'libre', 'pre_roll_beats': 'auto'})
    assert r.status_code == 200
    assert calls[0]['pre_roll_sec'] == 0.0
    assert calls[0]['pre_roll_audio'] is None


def test_generate_auto_detects_metronome(app_client, monkeypatch):
    app_module, client = app_client
    calls: list = []
    monkeypatch.setattr(app_module.manager, 'engine', _FakeEngine())
    monkeypatch.setattr(app_module.manager, 'generate_offline_audio', _spy_generate(calls))

    r = client.post('/api/generate', files={'file': ('m.wav', _wav_bytes_from(_metronome(120)), 'audio/wav')},
                    params={'role': 'bass', 'tempo_mode': 'auto', 'pre_roll_beats': 'auto'})
    assert r.status_code == 200
    # Metrónomo 120 BPM -> fiable -> 8 pulsos por defecto (~4 s, 100 tramas).
    assert calls[0]['pre_roll_sec'] == pytest.approx(4.0, abs=0.1)
    assert calls[0]['pre_roll_audio'].shape[0] == 100 * F


def test_generate_auto_silence_is_unreliable_and_off(app_client, monkeypatch):
    app_module, client = app_client
    calls: list = []
    monkeypatch.setattr(app_module.manager, 'engine', _FakeEngine())
    monkeypatch.setattr(app_module.manager, 'generate_offline_audio', _spy_generate(calls))

    r = client.post('/api/generate', files={'file': ('s.wav', _wav_bytes_from(_silence(100)), 'audio/wav')},
                    params={'role': 'bass', 'tempo_mode': 'auto', 'pre_roll_beats': 'auto'})
    assert r.status_code == 200
    # Silencio -> sin referencia fiable -> sin pre-roll (no se inventa un tempo).
    assert calls[0]['pre_roll_sec'] == 0.0
    assert calls[0]['pre_roll_audio'] is None


def test_generate_audio_shorter_than_preroll_clamps(app_client, monkeypatch):
    app_module, client = app_client
    calls: list = []
    monkeypatch.setattr(app_module.manager, 'engine', _FakeEngine())
    monkeypatch.setattr(app_module.manager, 'generate_offline_audio', _spy_generate(calls))

    r = client.post('/api/generate', files={'file': ('c.wav', _wav_bytes_from(_silence(5)), 'audio/wav')},
                    params={'role': 'bass', 'tempo_mode': 'manual', 'bpm': 60,
                            'pre_roll_beats': 8})
    assert r.status_code == 200
    # 8 pulsos a 60 BPM = 8 s = 200 tramas solicitadas; solo 5 disponibles.
    assert calls[0]['pre_roll_sec'] == pytest.approx(5 / 25.0)
    assert calls[0]['pre_roll_audio'].shape == (5 * F, 2)


# --------------------------------------------------------------------------- #
# /api/generate — validación (400 sin tocar el motor)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('params', [
    {'tempo_mode': 'manual', 'pre_roll_beats': 8},             # manual sin bpm -> 400
    {'tempo_mode': 'manual', 'bpm': float('nan'), 'pre_roll_beats': 8},
    {'tempo_mode': 'manual', 'bpm': 0, 'pre_roll_beats': 8},
    {'tempo_mode': 'manual', 'bpm': 301, 'pre_roll_beats': 8},
    {'tempo_mode': 'auto', 'bpm': float('inf'), 'pre_roll_beats': 8},
    {'tempo_mode': 'grilla', 'pre_roll_beats': 'auto'},
    {'tempo_mode': 'auto', 'pre_roll_beats': 5},
    {'tempo_mode': 'auto', 'pre_roll_beats': 'tres'},
])
def test_generate_invalid_tempo_params_return_400(app_client, monkeypatch, params):
    app_module, client = app_client
    calls: list = []
    monkeypatch.setattr(app_module.manager, 'engine', _FakeEngine())
    monkeypatch.setattr(app_module.manager, 'generate_offline_audio', _spy_generate(calls))

    r = client.post('/api/generate', files={'file': ('a.wav', _wav_bytes_from(_silence(30)), 'audio/wav')},
                    params={'role': 'bass', **params})
    assert r.status_code == 400, (params, r.text)
    assert calls == []  # el motor nunca se usó


def test_generate_manual_bpm_precedes_estimate(app_client, monkeypatch):
    """El BPM manual prevalece sobre la estimación (modo manual)."""
    app_module, client = app_client
    calls: list = []
    monkeypatch.setattr(app_module.manager, 'engine', _FakeEngine())
    monkeypatch.setattr(app_module.manager, 'generate_offline_audio', _spy_generate(calls))

    # Metrónomo 120 BPM, pero modo manual a 60: 8 pulsos = 8 s = 200 tramas.
    r = client.post('/api/generate', files={'file': ('m.wav', _wav_bytes_from(_metronome(120, dur=9.0)), 'audio/wav')},
                    params={'role': 'bass', 'tempo_mode': 'manual', 'bpm': 60,
                            'pre_roll_beats': 8})
    assert r.status_code == 200
    assert calls[0]['pre_roll_sec'] == pytest.approx(8.0)
    assert calls[0]['pre_roll_audio'].shape[0] == 200 * F


# --------------------------------------------------------------------------- #
# Capas de proyecto
# --------------------------------------------------------------------------- #
def test_project_layer_uses_tempo_config_and_records_metadata(app_client, monkeypatch):
    app_module, client = app_client
    calls: list = []
    monkeypatch.setattr(app_module.manager, 'engine', _FakeEngine())
    monkeypatch.setattr(app_module.manager, 'generate_offline_audio', _spy_generate(calls))

    m = app_module.project_store.create('proyecto de prueba')
    app_module.project_store.add_original(m['id'], _silence(60), 48000)

    r = client.post(f"/api/projects/{m['id']}/layers",
                    params={'role': 'bass', 'tempo_mode': 'manual', 'bpm': 120,
                            'pre_roll_beats': 4})
    assert r.status_code == 200, r.text
    assert len(calls) == 1
    # 4 pulsos a 120 BPM = 2 s = 50 tramas.
    assert calls[0]['pre_roll_sec'] == pytest.approx(2.0)

    meta = app_module.project_store.get(m['id'])
    layer = meta['layers'][0]
    assert layer['params']['alignment']['applied_frames'] == 7
    assert layer['params']['tempo']['mode'] == 'manual'
    assert layer['params']['tempo']['pre_roll']['beats_effective'] == 4
    assert layer['params']['tempo']['pre_roll']['frames'] == 50


# --------------------------------------------------------------------------- #
# Versiones (trabajo en segundo plano)
# --------------------------------------------------------------------------- #
def test_generate_versions_resolves_preroll_once(app_client, monkeypatch):
    app_module, client = app_client
    submitted: list = []

    def fake_submit(audio, sr, style, role, cfg, temp, topk, n, **kw):
        submitted.append(kw)
        return 'job-434'

    monkeypatch.setattr(app_module.job_queue, 'submit', fake_submit)
    monkeypatch.setattr(app_module.manager, 'session', None)
    monkeypatch.setattr(app_module.manager, 'engine', _FakeEngine())

    r = client.post('/api/generate_versions',
                    files={'file': ('m.wav', _wav_bytes_from(_metronome(120)), 'audio/wav')},
                    params={'role': 'bass', 'n': 2, 'tempo_mode': 'auto',
                            'pre_roll_beats': 'auto'})
    assert r.status_code == 200, r.text
    assert r.json()['job_id'] == 'job-434'
    assert len(submitted) == 1
    kw = submitted[0]
    assert kw['pre_roll_sec'] == pytest.approx(4.0, abs=0.1)
    assert kw['pre_roll_audio'].shape[0] == 100 * F
    assert kw['tempo_plan']['pre_roll']['beats_effective'] == 8


# --------------------------------------------------------------------------- #
# API v1 — compatibilidad y parámetros nuevos
# --------------------------------------------------------------------------- #
def test_v1_generate_legacy_pre_roll_sec_keeps_contract(app_client, monkeypatch):
    app_module, client = app_client
    submitted: list = []

    def fake_submit(client_id, audio, sr, spec):
        submitted.append(spec)
        return 'job-v1-legacy'

    monkeypatch.setattr(app_module.generation_manager, 'submit', fake_submit)
    monkeypatch.setattr(app_module.manager, 'engine', object())

    r = client.post('/api/v1/generations',
                    files={'file': ('a.wav', _wav_bytes_from(_silence(50)), 'audio/wav')},
                    headers={'X-API-Key': 'mg_testkey'},
                    data={'role': 'bass', 'pre_roll_sec': 2.0})
    assert r.status_code == 202, r.text
    assert submitted[0]['pre_roll_sec'] == 2.0
    assert submitted[0]['tempo_mode'] == 'auto'


def test_v1_generate_invalid_bpm_returns_400(app_client, monkeypatch):
    app_module, client = app_client
    monkeypatch.setattr(app_module.manager, 'engine', object())
    r = client.post('/api/v1/generations',
                    files={'file': ('a.wav', _wav_bytes_from(_silence(50)), 'audio/wav')},
                    headers={'X-API-Key': 'mg_testkey'},
                    data={'role': 'bass', 'tempo_mode': 'manual', 'bpm': float('nan'),
                          'pre_roll_beats': 8})
    assert r.status_code == 400


# --------------------------------------------------------------------------- #
# GenerationManager (v1) — resolución musical en el hilo del trabajo
# --------------------------------------------------------------------------- #
class _SpyManager:
    def __init__(self):
        self.engine = _FakeEngine()
        self.calls: list = []

    def generate_offline_audio(self, audio, **kw):
        self.calls.append(kw)
        return _FakeWaveform(np.zeros((len(audio), 2), np.float32))

    def recover_memory(self):
        pass


def _wait_job(gm, job_id, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = gm.get(job_id)
        if j and j['status'] in ('done', 'error', 'cancelled'):
            return j
        time.sleep(0.01)
    raise AssertionError('el trabajo no terminó a tiempo')


def test_v1_generation_resolves_musical_tempo(tmp_path):
    from server.generation import GenerationManager

    spy = _SpyManager()
    gm = GenerationManager(spy, tmp_path / 'gen')
    spec = {
        'role': 'bass', 'variations': 1, 'tempo_mode': 'manual', 'bpm': 120,
        'pre_roll_beats': 8, 'output_format': 'wav', 'output_sample_rate': 48000,
        'output_bit_depth': 'PCM_16',
    }
    jid = gm.submit('client-a', _silence(125), 48000, spec)
    j = _wait_job(gm, jid)
    assert j['status'] == 'done'
    assert spy.calls[0]['pre_roll_sec'] == pytest.approx(4.0)
    assert spy.calls[0]['pre_roll_audio'].shape == (100 * F, 2)
    assert j['params']['tempo']['mode'] == 'manual'
    assert j['params']['tempo']['pre_roll']['beats_effective'] == 8


def test_v1_generation_legacy_seconds_no_tempo_field(tmp_path):
    from server.generation import GenerationManager

    spy = _SpyManager()
    gm = GenerationManager(spy, tmp_path / 'gen')
    spec = {
        'role': 'bass', 'variations': 1, 'pre_roll_sec': 2.0,
        'output_format': 'wav', 'output_sample_rate': 48000,
        'output_bit_depth': 'PCM_16',
    }
    jid = gm.submit('client-a', _silence(80), 48000, spec)
    j = _wait_job(gm, jid)
    assert j['status'] == 'done'
    assert spy.calls[0]['pre_roll_sec'] == pytest.approx(2.0)
    assert 'tempo' not in j['params']
