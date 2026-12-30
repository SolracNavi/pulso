"""Correcciones posteriores a una validación previa.

Cubre la configuración de memoria de GPU y la recuperación ante errores:

- Abreviaturas de argparse rechazadas (allow_abbrev=False + rechazo
  temprano en ``_scan_argv``) para que la configuración temprana y la tardía
  coincidan.
- ``main()`` conserva la configuración aplicada por ``early_apply()``
  (fracción aplicada y avisos), en lugar de re-resolverla sin aplicar.
- Sin nvidia-smi se emite un aviso explícito (no vuelve al 75 % en
  silencio).
- Presupuestos bajo el mínimo demostrado producen un aviso.
- ``unload_model`` libera referencias (weakref) y limpia el error.
- La recarga no cuenta el pool propio como memoria ocupada.
- Agotamiento de memoria en generación offline → 507 estructurado,
  ``last_error`` actualizado, nunca HTTP 500 vacío.

Todo hermético: motor y memoria simulados, sin GPU real. Una GPU simulada NO es
evidencia de compatibilidad física.
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from server import runtime_config as rc

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Abreviaturas rechazadas
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('argv', [
    ['server.app', '--dev', 'cpu'],
    ['server.app', '--prec', 'bf16'],
    ['server.app', '--vram', '8'],
    ['server.app', '--no-g'],
])
def test_scan_argv_rejects_abbreviations(argv):
    with pytest.raises(SystemExit) as e:
        rc._scan_argv(argv)
    assert e.value.code == 2


def test_scan_argv_accepts_exact_flags():
    cli = rc._scan_argv(['server.app', '--device', 'cpu', '--precision', 'bf16',
                         '--vram-budget', '8', '--no-gpu'])
    assert cli == {'device': 'cpu', 'precision': 'bf16', 'vram_budget_gib': '8'}


def test_scan_argv_accepts_equals_form():
    cli = rc._scan_argv(['server.app', '--device=cpu', '--precision=bf16'])
    assert cli == {'device': 'cpu', 'precision': 'bf16'}


def test_argparse_allow_abbrev_disabled():
    from server.app import _build_arg_parser
    ap = _build_arg_parser()
    with pytest.raises(SystemExit) as e:
        ap.parse_args(['--dev', 'cpu'])
    assert e.value.code == 2


def test_argparse_exact_flags_still_work():
    from server.app import _build_arg_parser
    ap = _build_arg_parser()
    args = ap.parse_args(['--device', 'cpu', '--precision', 'bf16',
                          '--vram-budget', '8'])
    assert args.device == 'cpu'
    assert args.precision == 'bf16'
    assert args.vram_budget == 8.0


def test_abbreviation_exits_2_before_jax_import(tmp_path):
    """El rechazo ocurre en la importación (early_apply), antes de importar JAX."""
    script = (
        'import os, sys\n'
        'sys.path.insert(0, os.environ["MAGENTA_REPO"])\n'
        'sys.argv = ["server.app", "--dev", "cpu"]\n'
        'import server.app\n'
    )
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp_path / 'home'),
        'XDG_CONFIG_HOME': str(tmp_path / 'config'),
        'MAGENTA_REPO': str(REPO),
        'MAGENTA_AUTH_TOKEN': 't',
        'PYTHONDONTWRITEBYTECODE': '1',
    }
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'config').mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, '-c', script], env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 2, r.stderr
    assert 'argumento ambiguo' in r.stderr


# --------------------------------------------------------------------------- #
# Sin telemetría GPU -> rechazo conservador (no 75 % silencioso)
# --------------------------------------------------------------------------- #
def test_no_nvidia_smi_rejects_gpu_init(monkeypatch):
    # Sin nvidia-smi ni NVML no se puede garantizar el presupuesto; se
    # rechaza la inicialización GPU con un diagnóstico accionable.
    monkeypatch.setattr(rc, 'query_gpu_total_mib', lambda: None)
    env: dict = {}
    with pytest.raises(RuntimeError) as e:
        rc.apply_jax_env(rc.RuntimeConfig(device='gpu'), environ=env)
    msg = str(e.value)
    assert 'nvidia-smi' in msg
    assert 'NVML' in msg
    assert 'XLA_CLIENT_MEM_FRACTION' in msg


def test_defective_telemetry_rejects(monkeypatch):
    # nvidia-smi presente pero con salida inválida (no numérica) → None → NVML
    # ausente → rechazo conservador (no se usa un total inválido).
    def bad_run(args, **kwargs):
        return SimpleNamespace(returncode=0, stdout='no-es-un-numero\n', stderr='')
    monkeypatch.setattr(rc.subprocess, 'run', bad_run)
    monkeypatch.setattr(rc, 'query_gpu_total_mib_nvml', lambda: None)
    env: dict = {}
    with pytest.raises(RuntimeError):
        rc.apply_jax_env(rc.RuntimeConfig(device='gpu'), environ=env)


def test_no_telemetry_cpu_does_not_warn(monkeypatch):
    # En CPU no aplica la reserva de GPU: no se consulta telemetría ni se rechaza.
    monkeypatch.setattr(rc, 'query_gpu_total_mib', lambda: None)
    env: dict = {}
    c = rc.apply_jax_env(rc.RuntimeConfig(device='cpu'), environ=env)
    assert c.jax_platform_forced == 'cpu'
    assert not any('75 %' in w for w in c.warnings)


# --------------------------------------------------------------------------- #
# Mínimos de presupuesto
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('precision,budget', [('fp32', '9.0'), ('fp32', '5.0'),
                                               ('bf16', '5.0'), ('bf16', '0.5')])
def test_below_minimum_budget_warns(precision, budget):
    c = rc.resolve_config(cli={'precision': precision, 'vram_budget_gib': budget})
    assert any('por debajo del mínimo' in w for w in c.warnings)


def test_budget_at_or_above_minimum_no_warning():
    c = rc.resolve_config(cli={'precision': 'fp32', 'vram_budget_gib': '10.0'})
    assert not any('por debajo del mínimo' in w for w in c.warnings)
    c = rc.resolve_config(cli={'precision': 'bf16', 'vram_budget_gib': '6.0'})
    assert not any('por debajo del mínimo' in w for w in c.warnings)


# --------------------------------------------------------------------------- #
# Conservar la configuración aplicada
# --------------------------------------------------------------------------- #
def test_final_runtime_config_preserves_applied(monkeypatch):
    from server import app as app_module
    # Configuración aplicada con fracción propia (como devuelve early_apply en GPU).
    applied = rc.RuntimeConfig(
        device='gpu', precision='fp32', vram_budget_gib=None,
        jax_platform_forced=None, mem_fraction=0.4375,
        mem_fraction_source='own', total_mib=24576,
        warnings=('w',),
    )
    args = SimpleNamespace(no_gpu=False, device=None)
    cfg = app_module._final_runtime_config(args, applied)
    assert cfg is applied  # no se re-resuelve: se conserva el objeto aplicado
    assert cfg.mem_fraction == 0.4375
    assert cfg.mem_fraction_source == 'own'
    assert cfg.warnings == ('w',)


def test_final_runtime_config_reconciles_no_gpu_with_device():
    from server import app as app_module
    applied = rc.RuntimeConfig(device='gpu', precision='fp32')
    args = SimpleNamespace(no_gpu=True, device='gpu')
    cfg = app_module._final_runtime_config(args, applied)
    assert cfg.device == 'cpu'
    assert cfg.jax_platform_forced == 'cpu'


# --------------------------------------------------------------------------- #
# Unload libera referencias y limpia el error
# --------------------------------------------------------------------------- #
class _FakeEngine:
    """Motor de doble de prueba (sin JAX ni pesos reales)."""
    cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}

    def __init__(self, checkpoint_path=None, encoder_path=None, precision='fp32'):
        self.precision = precision
        self._precision_stats = {'tensors_converted': 0, 'params_converted': 0,
                                 'dtype': 'float32'}

    def generate(self, **kwargs):
        raise RuntimeError('no implementado en el doble de prueba')


def _fresh_manager():
    from server.app import SessionManager
    return SessionManager()


def test_unload_releases_engine_reference(monkeypatch):
    mgr = _fresh_manager()
    mgr.engine = _FakeEngine()
    mgr.session = None
    ref = weakref.ref(mgr.engine)
    # Sin otras referencias, tras unload + gc el objeto debe ser recolectado.
    mgr.unload_model()
    gc.collect()
    assert ref() is None
    assert mgr.engine is None
    assert mgr.last_error is None


def test_unload_clears_stale_error_and_reports_retention(monkeypatch):
    mgr = _fresh_manager()
    mgr.engine = _FakeEngine()
    mgr.last_error = 'RESOURCE_EXHAUSTED: Out of memory...'
    monkeypatch.setattr(mgr, '_bytes_in_use_gib', lambda: 9.58)
    result = mgr.unload_model()
    assert result['status'] == 'unloaded'
    assert mgr.last_error is None
    assert 'retained_gib' in result
    assert result['retained_gib'] == 9.58
    assert 'bytes_in_use' in result['note']


def test_unload_without_retention_no_retained_field(monkeypatch):
    mgr = _fresh_manager()
    mgr.engine = _FakeEngine()
    monkeypatch.setattr(mgr, '_bytes_in_use_gib', lambda: 0.0)
    result = mgr.unload_model()
    assert 'retained_gib' not in result


def test_load_success_clears_stale_error(monkeypatch):
    mgr = _fresh_manager()
    mgr.last_error = 'RESOURCE_EXHAUSTED: Out of memory...'
    monkeypatch.setattr('server.app.model_readiness',
                        lambda: {'ready': True})
    monkeypatch.setattr('server.app._gpu_info',
                        lambda: {'vram_total_mb': 24576, 'vram_used_mb': 4000})
    monkeypatch.setattr('server.app.MRT3Engine', _FakeEngine)
    result = mgr.load_model(use_gpu=True)
    assert result['status'] == 'loaded'
    assert mgr.last_error is None


# --------------------------------------------------------------------------- #
# La recarga no cuenta el pool propio como ocupado
# --------------------------------------------------------------------------- #
def test_reload_uses_own_pool_not_nvidia_smi(monkeypatch):
    mgr = _fresh_manager()
    mgr._gpu_backend_initialized = True
    # El pool propio ya está reservado (≥ presupuesto): debe proceder.
    monkeypatch.setattr(mgr, '_own_pool_limit_gib', lambda: 10.5)
    # nvidia-smi reporta memoria libre insuficiente; si se consultara, rechazaría.
    monkeypatch.setattr('server.app._gpu_info',
                        lambda: {'vram_total_mb': 24576, 'vram_used_mb': 24000})
    monkeypatch.setattr('server.app.model_readiness', lambda: {'ready': True})
    monkeypatch.setattr('server.app.MRT3Engine', _FakeEngine)
    result = mgr.load_model(use_gpu=True)
    assert result['status'] == 'loaded', result


def test_reload_rejects_when_own_pool_below_budget(monkeypatch):
    mgr = _fresh_manager()
    mgr._gpu_backend_initialized = True
    monkeypatch.setattr(mgr, '_own_pool_limit_gib', lambda: 8.0)
    monkeypatch.setattr('server.app.model_readiness', lambda: {'ready': True})
    monkeypatch.setattr('server.app.MRT3Engine', _FakeEngine)
    result = mgr.load_model(use_gpu=True)
    assert result['status'] == 'error'
    assert result['error'] == 'insufficient_capacity'
    assert 'reiniciá' in mgr.last_error or 'Reiniciá' in mgr.last_error


def test_first_load_still_checks_nvidia_smi(monkeypatch):
    # Primera carga (backend no inicializado): usa nvidia-smi libre.
    mgr = _fresh_manager()
    monkeypatch.setattr('server.app.model_readiness', lambda: {'ready': True})
    monkeypatch.setattr('server.app._gpu_info',
                        lambda: {'vram_total_mb': 24576, 'vram_used_mb': 24000})
    monkeypatch.setattr('server.app.MRT3Engine', _FakeEngine)
    result = mgr.load_model(use_gpu=True)
    assert result['status'] == 'error'
    assert result['error'] == 'insufficient_memory'


# --------------------------------------------------------------------------- #
# Error de memoria estructurado en generación offline
# --------------------------------------------------------------------------- #
def test_generate_offline_oom_sets_last_error_and_raises_structured(monkeypatch):
    from server.app import GenerationMemoryError
    mgr = _fresh_manager()

    class OOMEngine(_FakeEngine):
        def generate(self, **kwargs):
            raise RuntimeError('RESOURCE_EXHAUSTED: Out of memory while trying '
                               'to allocate 48.00MiB (limit 6.42GiB)')

    mgr.engine = OOMEngine()
    mgr.runtime_config = rc.RuntimeConfig(device='gpu', precision='fp32')
    import numpy as np
    import soundfile as sf
    tmp = Path('/tmp') / 'magenta-42812-oom.wav'
    sf.write(str(tmp), np.zeros((48000, 2), np.float32), 48000)
    try:
        with pytest.raises(GenerationMemoryError) as e:
            mgr.generate_offline(tmp, style='bass', role='bass')
        assert e.value.code == 'gpu_memory_exhausted'
        assert 'memoria de GPU insuficiente' in e.value.detail
        # `last_error` es legible y accionable; el volcado técnico queda en
        # `cause` (para los registros), no expuesto al usuario.
        assert mgr.last_error is not None
        assert 'memoria de GPU insuficiente' in mgr.last_error
        assert 'RESOURCE_EXHAUSTED' not in mgr.last_error
        assert e.value.cause is not None
        assert 'RESOURCE_EXHAUSTED' in e.value.cause
    finally:
        tmp.unlink(missing_ok=True)


def test_generate_route_returns_507_on_oom(monkeypatch):
    from fastapi.testclient import TestClient
    from server.app import GenerationMemoryError
    import server.app as app_module
    import numpy as np
    import soundfile as sf

    # Forzar el error estructurado de memoria en generate_offline.
    def boom(*args, **kwargs):
        raise GenerationMemoryError(
            code='gpu_memory_exhausted',
            detail='memoria de GPU insuficiente para generar',
            cause='RESOURCE_EXHAUSTED',
        )
    monkeypatch.setattr(app_module.manager, 'generate_offline', boom)
    # El recover_memory no debe fallar en CPU.
    monkeypatch.setattr(app_module.manager, 'recover_memory', lambda: None)

    token = app_module.AUTH_TOKEN
    client = TestClient(app_module.app)
    tmp = Path('/tmp') / 'magenta-42812-route.wav'
    sf.write(str(tmp), np.zeros((48000, 2), np.float32), 48000)
    try:
        with open(tmp, 'rb') as f:
            r = client.post('/api/generate',
                            files={'file': ('a.wav', f, 'audio/wav')},
                            headers={'Authorization': f'Bearer {token}'})
        assert r.status_code == 507
        body = r.json()
        assert body['error'] == 'gpu_memory_exhausted'
        assert 'recoverable' in body
    finally:
        tmp.unlink(missing_ok=True)


def test_is_oom_detects_jax_and_python():
    from server.app import _is_oom
    assert _is_oom(RuntimeError('RESOURCE_EXHAUSTED: Out of memory'))
    assert _is_oom(MemoryError())
    assert _is_oom(RuntimeError('some out of memory error'))
    assert not _is_oom(RuntimeError('valor inválido'))
