"""Errores de generación, interfaz y CPU.

Cubre:

- Capas de proyecto devuelven 507 estructurado ante OOM (no 500 vacío).
- ``last_error`` se limpia tras una generación exitosa.
- Mensaje legible en español; el volcado técnico queda en los
  registros y no se sugiere BF16 cuando ya se usa BF16.
- ``generate_versions`` (JobQueue) reutiliza el manejo común (error
  legible y recuperación).
- La web no sugiere iniciar sesión con el modelo en error (inspección de
  la lógica del frontend + regresión de navegador opcional).
- ``--no-gpu`` prevalece sobre ``--device gpu`` en ambos órdenes y no se
  inicializa CUDA.

Sin GPU real: motor y memoria simulados, procesos aislados en CPU.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from server import runtime_config as rc
from server.generation_errors import (GenerationMemoryError,
                                      memory_exhausted_detail,
                                      memory_exhausted_hint)

REPO = Path(__file__).resolve().parents[1]


class _FakeEngine:
    cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}

    def __init__(self, precision='fp32'):
        self.precision = precision
        self.temperature = 1.0
        self.top_k = 30
        self._precision_stats = {}


def _fresh_manager():
    from server.app import SessionManager
    return SessionManager()


# --------------------------------------------------------------------------- #
# Generación offline
# --------------------------------------------------------------------------- #
def test_generate_offline_audio_clears_last_error_on_success(monkeypatch):
    from magenta_rt import audio as mrt_audio
    mgr = _fresh_manager()

    class OkEngine(_FakeEngine):
        def generate(self, **kwargs):
            return mrt_audio.Waveform(np.zeros((1920, 2), np.float32), 48000), None

    mgr.engine = OkEngine()
    mgr.last_error = 'error obsoleto'
    wav = mgr.generate_offline_audio(np.zeros((1920, 2), np.float32), style='bass')
    assert mgr.last_error is None
    assert wav.num_samples == 1920


def test_memory_exhausted_detail_and_hint_bf16_aware():
    assert 'BF16' in memory_exhausted_hint('fp32')
    assert 'BF16' not in memory_exhausted_hint('bf16')
    assert 'BF16' in memory_exhausted_detail(10.5, 'fp32')
    assert 'BF16' not in memory_exhausted_detail(6.5, 'bf16')


def test_generate_route_507_body_has_detail_and_hint(monkeypatch):
    from fastapi.testclient import TestClient
    import server.app as app_module

    def boom(*args, **kwargs):
        raise GenerationMemoryError(
            code='gpu_memory_exhausted',
            detail='memoria de GPU insuficiente para generar',
            cause='RESOURCE_EXHAUSTED: Out of memory',
        )
    monkeypatch.setattr(app_module.manager, 'generate_offline', boom)
    monkeypatch.setattr(app_module.manager, 'recover_memory', lambda: None)

    token = app_module.AUTH_TOKEN
    client = TestClient(app_module.app)
    tmp = Path('/tmp') / 'magenta-42812c-route.wav'
    sf.write(str(tmp), np.zeros((48000, 2), np.float32), 48000)
    try:
        with open(tmp, 'rb') as f:
            r = client.post('/api/generate',
                            files={'file': ('a.wav', f, 'audio/wav')},
                            headers={'Authorization': f'Bearer {token}'})
        assert r.status_code == 507
        body = r.json()
        assert body['error'] == 'gpu_memory_exhausted'
        assert 'detail' in body
        assert 'hint' in body
        # El detalle técnico crudo no se expone en la respuesta.
        assert 'RESOURCE_EXHAUSTED' not in json.dumps(body)
    finally:
        tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Capas de proyecto -> 507 (no 500 vacío)
# --------------------------------------------------------------------------- #
def test_project_layer_returns_507_on_oom(tmp_path, monkeypatch, admin_headers):
    import server.app as app_module
    from fastapi.testclient import TestClient
    from server.projects import ProjectStore

    s = ProjectStore(tmp_path / 'projects')
    monkeypatch.setattr(app_module, 'project_store', s)
    client = TestClient(app_module.app, headers=admin_headers)

    pid = client.post('/api/projects', json={'name': 'p'}).json()['id']
    buf = io.BytesIO()
    sf.write(buf, np.zeros((4800, 2), np.float32), 48000, format='WAV')
    buf.seek(0)
    r = client.post(f'/api/projects/{pid}/original',
                    files={'file': ('t.wav', buf, 'audio/wav')})
    assert r.status_code == 200

    # Modelo cargado (doble) y OOM en la generación de la capa.
    monkeypatch.setattr(app_module.manager, 'engine', _FakeEngine())

    def boom(*a, **k):
        raise GenerationMemoryError(
            code='gpu_memory_exhausted',
            detail='memoria de GPU insuficiente para generar',
            cause='RESOURCE_EXHAUSTED',
        )
    monkeypatch.setattr(app_module.manager, 'generate_offline_audio', boom)
    monkeypatch.setattr(app_module.manager, 'recover_memory', lambda: None)

    r = client.post(f'/api/projects/{pid}/layers', data={'role': 'bass'})
    assert r.status_code == 507
    body = r.json()
    assert body['error'] == 'gpu_memory_exhausted'
    assert 'memoria de GPU insuficiente' in body['detail']


# --------------------------------------------------------------------------- #
# Generate_versions (JobQueue) reutiliza el manejo común
# --------------------------------------------------------------------------- #
def _wait_job(queue, job_id, timeout=10.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = queue.get(job_id)
        if j and j['status'] in ('done', 'error', 'cancelled'):
            return j
        time.sleep(0.01)
    raise AssertionError('el trabajo no terminó a tiempo')


def test_generate_versions_job_error_is_readable(tmp_path, monkeypatch):
    from server.jobs import JobQueue
    mgr = _fresh_manager()
    mgr.engine = _FakeEngine()

    def boom(*a, **k):
        raise GenerationMemoryError(
            code='gpu_memory_exhausted',
            detail='memoria de GPU insuficiente para generar',
            cause='RESOURCE_EXHAUSTED: Out of memory',
        )
    monkeypatch.setattr(mgr, 'generate_offline_audio', boom)
    monkeypatch.setattr(mgr, 'recover_memory', lambda: None)

    q = JobQueue(mgr, tmp_path / 'jobs')
    job_id = q.submit(np.zeros((1920, 2), np.float32), 48000,
                      'bass', 'bass', mgr.engine.cfg_scales, 1.0, 30, 1,
                      pre_roll_sec=0.0)
    j = _wait_job(q, job_id)
    assert j['status'] == 'error'
    assert 'memoria de GPU insuficiente' in j['error']
    assert 'RESOURCE_EXHAUSTED' not in j['error']


# --------------------------------------------------------------------------- #
# La web no sugiere iniciar sesión con el modelo en error
# --------------------------------------------------------------------------- #
def test_frontend_does_not_suggest_session_when_model_in_error():
    html = (REPO / 'frontend' / 'index.html').read_text(encoding='utf-8')
    # La recomendación de iniciar sesión queda condicionada al modelo cargado.
    assert "else if(st.model==='loaded'&&!st.session_active)" in html
    assert "if(st.model==='error')rec.push" in html


# --------------------------------------------------------------------------- #
# --no-gpu prevalece sobre --device gpu
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('argv', [
    ['server.app', '--no-gpu', '--device', 'gpu'],
    ['server.app', '--device', 'gpu', '--no-gpu'],
    ['server.app', '--no-gpu', '--device=gpu'],
    ['server.app', '--device=gpu', '--no-gpu'],
])
def test_no_gpu_prevails_both_orders(argv):
    cli = rc._scan_argv(argv)
    assert cli['device'] == 'cpu'


@pytest.mark.parametrize('args', [
    ['--no-gpu', '--device', 'gpu'],
    ['--device', 'gpu', '--no-gpu'],
])
def test_no_gpu_prevails_forces_cpu_not_cuda(tmp_path, args):
    """En ambos órdenes, ``--no-gpu`` fuerza CPU antes de importar JAX: CUDA no
    se inicializa (JAX_PLATFORM_NAME=cpu y CUDA_VISIBLE_DEVICES vacío)."""
    script = (
        'import json, os, sys\n'
        'sys.path.insert(0, os.environ["MAGENTA_REPO"])\n'
        'from server import runtime_config as rc\n'
        'c = rc.early_apply(argv=["server.app"] + json.loads(os.environ["ARGS"]))\n'
        'print(c.device)\n'
        'print(c.jax_platform_forced)\n'
        'print(os.environ.get("JAX_PLATFORM_NAME"))\n'
        'print(os.environ.get("CUDA_VISIBLE_DEVICES"))\n'
        'import jax\n'
        'print(jax.devices()[0].platform)\n'
    )
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp_path / 'home'),
        'XDG_CONFIG_HOME': str(tmp_path / 'config'),
        'MAGENTA_REPO': str(REPO),
        'ARGS': json.dumps(args),
        'PYTHONDONTWRITEBYTECODE': '1',
    }
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'config').mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, '-c', script], env=env,
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    out = r.stdout.splitlines()
    assert out[0] == 'cpu'        # device solicitado
    assert out[1] == 'cpu'        # plataforma forzada
    assert out[2] == 'cpu'        # JAX_PLATFORM_NAME
    assert out[3] == ''           # CUDA_VISIBLE_DEVICES vacío (CUDA oculto)
    assert out[4] == 'cpu'        # dispositivo JAX efectivo
