"""Los cinco mutantes supervivientes.

Una revisión interna introdujo 12 defectos deliberados; 5 sobrevivieron a las
pruebas existentes. Este módulo añade una regresión funcional por cada uno:

1. ``engine.generate`` no debe acumular la canción completa en GPU.
2. ``unload_model`` debe limpiar cachés JAX y recolectar ciclos por sí mismo.
3. Una carga GPU exitosa debe marcar el backend como inicializado.
4. La ruta ``/api/generate`` debe recuperar memoria tras un OOM.
5. ``main()`` debe conservar la configuración aplicada por ``early_apply``.

Cada prueba falla por la razón prevista si se reintroduce el defecto; no busca
cadenas en el código fuente. Motor y memoria simulados; sin GPU real.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from server import runtime_config as rc
from server.generation_errors import GenerationMemoryError

REPO = Path(__file__).resolve().parents[1]


class _FakeEngine:
    cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}
    temperature = 1.0
    top_k = 30

    def __init__(self, checkpoint_path=None, encoder_path=None, precision='fp32'):
        self.precision = precision
        self._precision_stats = {}


def _fresh_manager():
    from server.app import SessionManager
    return SessionManager()


# --------------------------------------------------------------------------- #
# 1. Generate no acumula la canción completa en GPU
# --------------------------------------------------------------------------- #
class _StepOutput:
    def __init__(self, values):
        self.values = values


class _FakeSystem:
    def init_state(self, seed):
        return object()

    def _build_conditioning(self, *a, **k):
        return object(), object()

    def _jit_streaming_step(self, *a, **k):
        return _StepOutput(np.ones((1, 1920, 2), np.float32)), object(), None


def _make_generate_engine():
    from inference.engine import MRT3Engine
    e = MRT3Engine.__new__(MRT3Engine)
    e.cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}
    e.temperature = 1.0
    e.top_k = 30
    e._seed = 0
    e._params = {}
    e._system = _FakeSystem()
    return e


def test_generate_transfers_in_bounded_groups(monkeypatch):
    import jax
    e = _make_generate_engine()
    n_frames = 120
    tokens = np.zeros((n_frames, 8), np.int32)

    real_device_get = jax.device_get
    frames_per_call: list[int] = []

    def spy(x):
        frames_per_call.append(int(np.asarray(x).shape[0]))  # nº de tramas del grupo
        return real_device_get(x)

    monkeypatch.setattr(jax, 'device_get', spy)

    wav, _ = e.generate(input_tokens=tokens)
    assert wav.num_samples == n_frames * 1920
    assert sum(frames_per_call) == n_frames
    # La transferencia es por grupos: nunca la canción completa de una vez.
    assert max(frames_per_call) < n_frames


# --------------------------------------------------------------------------- #
# 2. Unload limpia cachés y recolecta ciclos por sí mismo
# --------------------------------------------------------------------------- #
def test_unload_clears_caches_and_collects(monkeypatch):
    import jax
    mgr = _fresh_manager()
    mgr.engine = _FakeEngine()
    calls: list[str] = []
    monkeypatch.setattr(jax, 'clear_caches', lambda *a, **k: calls.append('jax'))
    monkeypatch.setattr(gc, 'collect', lambda *a, **k: calls.append('gc') or 0)
    mgr.unload_model()
    assert 'jax' in calls
    assert 'gc' in calls


def test_unload_collects_reference_cycles(monkeypatch):
    # Comportamiento observable: un motor con un ciclo autorreferencial debe
    # recolectarse durante unload (sin que el test llame a gc).
    import weakref
    mgr = _fresh_manager()
    eng = _FakeEngine()
    eng._cycle = eng
    mgr.engine = eng
    ref = weakref.ref(eng)
    del eng
    mgr.unload_model()
    assert ref() is None


# --------------------------------------------------------------------------- #
# 3. Una carga GPU exitosa marca el backend inicializado
# --------------------------------------------------------------------------- #
def test_load_marks_gpu_backend_initialized(monkeypatch):
    import jax
    mgr = _fresh_manager()

    class _FakeDev:
        platform = 'gpu'

    monkeypatch.setattr(jax, 'devices', lambda kind=None: [_FakeDev()])
    monkeypatch.setattr(jax.config, 'update', lambda *a, **k: None)
    monkeypatch.setattr('server.app.model_readiness', lambda: {'ready': True})
    monkeypatch.setattr('server.app.MRT3Engine', _FakeEngine)
    # Simular la telemetría de GPU. Sin esto, la primera carga
    # consulta `_gpu_info` (nvidia-smi real) y la prueba depende del estado de
    # ocupación/VRAM del anfitrión, fallando con la GPU ocupada.
    monkeypatch.setattr('server.app._gpu_info',
                        lambda: {'vram_total_mb': 24576, 'vram_used_mb': 0})

    result = mgr.load_model(use_gpu=True)
    assert result['status'] == 'loaded'
    assert mgr._gpu_backend_initialized is True


# --------------------------------------------------------------------------- #
# 4. La ruta /api/generate recupera memoria tras un OOM
# --------------------------------------------------------------------------- #
def test_generate_route_recovers_memory_after_oom(monkeypatch):
    from fastapi.testclient import TestClient
    import server.app as app_module
    import soundfile as sf

    def boom(*args, **kwargs):
        raise GenerationMemoryError(
            code='gpu_memory_exhausted',
            detail='memoria de GPU insuficiente para generar',
            cause='RESOURCE_EXHAUSTED',
        )
    monkeypatch.setattr(app_module.manager, 'generate_offline', boom)
    recovered: list[bool] = []
    monkeypatch.setattr(app_module.manager, 'recover_memory',
                        lambda: recovered.append(True))

    token = app_module.AUTH_TOKEN
    client = TestClient(app_module.app)
    tmp = Path('/tmp') / 'magenta-42812c-recover.wav'
    sf.write(str(tmp), np.zeros((48000, 2), np.float32), 48000)
    try:
        with open(tmp, 'rb') as f:
            r = client.post('/api/generate',
                            files={'file': ('a.wav', f, 'audio/wav')},
                            headers={'Authorization': f'Bearer {token}'})
        assert r.status_code == 507
        assert recovered == [True]
    finally:
        tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# 5. Main() conserva la configuración aplicada por early_apply
# --------------------------------------------------------------------------- #
def test_main_preserves_applied_config(tmp_path):
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    (bindir / 'nvidia-smi').write_text('#!/bin/sh\necho 24576\n')
    (bindir / 'nvidia-smi').chmod(0o755)

    for d in ('home', 'config', 'data', 'state', 'models', 'configs', 'rec'):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)

    script = (
        'import json, os, sys\n'
        'sys.path.insert(0, os.environ["MAGENTA_REPO"])\n'
        'sys.argv = ["server.app", "--device", "gpu"]\n'
        'import uvicorn\n'
        'uvicorn.run = lambda *a, **k: None\n'
        'import server.app as A\n'
        'A.ensure_auth_token = lambda *a, **k: "t"\n'
        'A.manager.load_model = lambda *a, **k: {"status": "sim"}\n'
        'A.main()\n'
        'c = A.manager.runtime_config\n'
        'print(json.dumps({"fraction": c.mem_fraction, '
        '"source": c.mem_fraction_source, "total": c.total_mib}))\n'
    )
    env = {
        'PATH': f'{bindir}:{os.environ.get("PATH", "/usr/bin:/bin")}',
        'HOME': str(tmp_path / 'home'),
        'XDG_CONFIG_HOME': str(tmp_path / 'config'),
        'XDG_DATA_HOME': str(tmp_path / 'data'),
        'XDG_STATE_HOME': str(tmp_path / 'state'),
        'MAGENTA_REPO': str(REPO),
        'MAGENTA_AUTH_TOKEN': 't',
        'MAGENTA_MODELS_DIR': str(tmp_path / 'models'),
        'MAGENTA_CONFIG_DIR': str(tmp_path / 'configs'),
        'MAGENTA_RECORDINGS_DIR': str(tmp_path / 'rec'),
        'PYTHONDONTWRITEBYTECODE': '1',
    }
    r = subprocess.run([sys.executable, '-c', script], env=env,
                       capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.splitlines()[-1])
    # La configuración aplicada (fracción propia) se conserva; una re-resolución
    # perdería la fracción y la procedencia.
    assert out['fraction'] is not None
    assert out['source'] == 'own'
    assert out['total'] == 24576
