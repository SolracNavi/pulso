"""Contratos restantes.

- exportar y reexportar no vuelve a desplazar el audio (WAV y
  FLAC con remuestreo); el ajuste de siete tramas offline y la ruta viva siguen
  intactos.
- Archivo inválido, rol inválido y modelo no disponible producen errores
  útiles acordes con los contratos (400/409), sin ocultar fallos internos ni
  filtrar rutas.
- `alignment` se publica solo en resultados efectivamente generados.
- No se pierde una trama por coma flotante (debajo, en y encima de cada
  borde), preservando el truncamiento de duraciones verdaderamente fraccionarias.
"""
from __future__ import annotations

import io
import json
import time

import numpy as np
import pytest
import soundfile as sf

# --------------------------------------------------------------------------- #
# Pérdida de trama por coma flotante
# --------------------------------------------------------------------------- #


def test_frames_for_seconds_no_float_frame_loss():
    from inference.engine import _frames_for_seconds

    fps = 25
    # 1.16 s = 29 tramas exactas en decimal (antes 28 por el truncamiento de FP).
    assert _frames_for_seconds(1.16, fps) == 29
    # Debajo, en y encima de cada borde de trama (0.04 s).
    for k in range(1, 60):
        exact = k / fps
        assert _frames_for_seconds(exact, fps) == k, (exact, k)
        assert _frames_for_seconds(exact - 1e-4, fps) == k - 1, (exact, k)
        assert _frames_for_seconds(exact + 1e-4, fps) == k, (exact, k)
    # Duraciones verdaderamente fraccionarias conservan el truncamiento.
    assert _frames_for_seconds(1.14, fps) == 28  # 28.5 -> 28
    assert _frames_for_seconds(0.06, fps) == 1   # 1.5 -> 1
    assert _frames_for_seconds(3.0, fps) == 75


# --------------------------------------------------------------------------- #
# exportar/reexportar no desplaza
# --------------------------------------------------------------------------- #


def _numbered_frames(total: int, fps: int = 25, sr: int = 48000) -> np.ndarray:
    frame = sr // fps
    data = np.zeros((total * frame, 2), np.float32)
    for k in range(total):
        data[k * frame, 0] = (k + 1) / 32.0  # exacto en int16: (k+1)*1024
    return data


def test_convert_does_not_apply_alignment_shift(tmp_path):
    from server.export import convert

    total = 20
    src = tmp_path / 'src.wav'
    sf.write(str(src), _numbered_frames(total), 48000)

    # WAV 48 kHz: los marcadores quedan exactamente en su trama (sin 7 de silencio).
    out = tmp_path / 'out.wav'
    convert(src, out, 'wav', 'PCM_16', 48000)
    y, _ = sf.read(str(out), dtype='int16', always_2d=True)
    frame = 48000 // 25
    markers = y[::frame, 0].astype(np.int64)
    assert np.array_equal(markers, (np.arange(total) + 1) * 1024)

    # FLAC 44.1 kHz: remuestreo proporcional, sin desplazamiento adicional. El
    # marcador de la trama 0 queda en el primer tramo (no se anteponen 7 tramas
    # de silencio).
    out_flac = tmp_path / 'out.flac'
    convert(src, out_flac, 'flac', 'PCM_16', 44100)
    y, sr2 = sf.read(str(out_flac), dtype='float32', always_2d=True)
    assert sr2 == 44100
    frame441 = 44100 // 25
    assert float(np.max(np.abs(y[:frame441, 0]))) > 0.01  # trama 0 presente


def test_reexport_does_not_accumulate_shift(tmp_path):
    from server.export import convert

    total = 16
    src = tmp_path / 'src.wav'
    sf.write(str(src), _numbered_frames(total), 48000)

    once = tmp_path / 'once.wav'
    twice = tmp_path / 'twice.wav'
    convert(src, once, 'wav', 'PCM_16', 48000)
    convert(once, twice, 'wav', 'PCM_16', 48000)

    a, _ = sf.read(str(once), dtype='int16', always_2d=True)
    b, _ = sf.read(str(twice), dtype='int16', always_2d=True)
    assert np.array_equal(a, b)  # reexportar no desplaza ni altera


# --------------------------------------------------------------------------- #
# Alignment solo en resultados generados
# --------------------------------------------------------------------------- #


class _Waveform:
    def __init__(self, samples):
        self.samples = samples

    @property
    def seconds(self):
        return self.samples.shape[0] / 48000.0


class _OkManager:
    def __init__(self):
        self.engine = object()

    def generate_offline_audio(self, *a, **k):
        return _Waveform(np.zeros((4800, 2), np.float32))

    def recover_memory(self):
        pass


class _BoomManager:
    def __init__(self):
        self.engine = object()

    def generate_offline_audio(self, *a, **k):
        raise RuntimeError('fallo inducido')

    def recover_memory(self):
        pass


def _wait_job(queue, job_id, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = queue.get(job_id)
        if j and j['status'] in ('done', 'error', 'cancelled'):
            return j
        time.sleep(0.01)
    raise AssertionError('el trabajo no terminó a tiempo')


def test_jobs_metadata_alignment_only_on_success(tmp_path):
    from server.jobs import JobQueue

    ok = JobQueue(_OkManager(), tmp_path / 'ok')
    jid = ok.submit(np.zeros((4800, 2), np.float32), 48000, 'bass', 'bass',
                    None, 1.0, 30, 1)
    j = _wait_job(ok, jid)
    assert j['status'] == 'done'
    meta = json.loads((tmp_path / 'ok' / jid / 'metadata.json').read_text())
    assert meta['alignment']['applied_frames'] == 7

    bad = JobQueue(_BoomManager(), tmp_path / 'bad')
    jid2 = bad.submit(np.zeros((4800, 2), np.float32), 48000, 'bass', 'bass',
                      None, 1.0, 30, 1)
    j2 = _wait_job(bad, jid2)
    assert j2['status'] == 'error'
    meta2 = json.loads((tmp_path / 'bad' / jid2 / 'metadata.json').read_text())
    # Un fallo no puede afirmar que generó audio compensado.
    assert 'alignment' not in meta2


# --------------------------------------------------------------------------- #
# Errores útiles (archivo inválido, rol inválido, modelo no disponible)
# --------------------------------------------------------------------------- #


@pytest.fixture
def app_client(admin_headers):
    import server.app as app_module
    from fastapi.testclient import TestClient
    return app_module, TestClient(app_module.app, headers=admin_headers)


def _wav_bytes(n=4800):
    buf = io.BytesIO()
    sf.write(buf, np.zeros((n, 2), np.float32), 48000, format='WAV')
    return buf.getvalue()


def test_generate_invalid_audio_returns_400(app_client, monkeypatch):
    app_module, client = app_client

    class Eng:
        cfg_scales = {'musiccoca': 1.0, 'audio': 1.0, 'role': 1.0}

        def generate(self, **kw):
            raise AssertionError('no debe generarse con archivo inválido')

    monkeypatch.setattr(app_module.manager, 'engine', Eng())
    r = client.post('/api/generate', files={'file': ('bad.wav', b'basura', 'audio/wav')},
                    params={'role': 'bass'})
    assert r.status_code == 400
    body = r.json()
    assert 'audio' in body['detail']
    # Sin rutas internas en el mensaje.
    assert '/tmp' not in body['detail']


def test_generate_invalid_role_returns_400(app_client):
    app_module, client = app_client
    r = client.post('/api/generate', files={'file': ('a.wav', _wav_bytes(), 'audio/wav')},
                    params={'role': 'rol-inexistente'})
    assert r.status_code == 400
    assert 'rol inválido' in r.json()['detail']


def test_generate_model_not_loaded_returns_409(app_client, monkeypatch):
    app_module, client = app_client
    monkeypatch.setattr(app_module.manager, 'engine', None)
    r = client.post('/api/generate', files={'file': ('a.wav', _wav_bytes(), 'audio/wav')},
                    params={'role': 'bass'})
    assert r.status_code == 409
    assert r.json()['error'] == 'model_not_loaded'


def test_v1_generate_invalid_role_returns_400(monkeypatch):
    import server.app as app_module
    from fastapi.testclient import TestClient
    from server.api_keys import api_keys

    # El modelo debe estar "cargado" para que la validación de rol se alcance
    # (la ruta comprueba primero el modelo y luego el rol).
    monkeypatch.setattr(app_module.manager, 'engine', object())
    client = TestClient(app_module.app)
    key = api_keys.create('test', role='client')['key']
    files = {'file': ('a.wav', _wav_bytes(), 'audio/wav')}
    r = client.post('/api/v1/generations', files=files, headers={'X-API-Key': key},
                    data={'role': 'rol-inexistente'})
    assert r.status_code == 400
    assert 'rol inválido' in r.json()['detail']
