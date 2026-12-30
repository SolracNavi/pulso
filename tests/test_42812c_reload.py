"""Bloque Recarga del modelo.

Cubre la corrección del rechazo falso de la recarga tras ``unload``:
el límite efectivo del asignador JAX (``bytes_limit``) es ≈1,3 % inferior al
presupuesto derivado de nvidia-smi, por lo que una comparación exacta rechazaba
recargas válidas (10,36328 GiB para 10,5; 6,41602 GiB para 6,5). Se usa una
tolerancia del 3 % (≈2× el desvío observado) que no enmascara un presupuesto
realmente incompatible (6,5 vs 10,5 GiB = 38 %).

Motor y memoria simulados, sin GPU real.
"""
from __future__ import annotations

import gc
import weakref

import pytest

from server import runtime_config as rc
from server.app import POOL_BUDGET_TOLERANCE


class _FakeEngine:
    """Motor de doble de prueba (sin JAX ni pesos reales)."""
    cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}

    def __init__(self, checkpoint_path=None, encoder_path=None, precision='fp32'):
        self.precision = precision
        self._precision_stats = {'tensors_converted': 0, 'params_converted': 0,
                                 'dtype': 'float32'}


def _fresh_manager():
    from server.app import SessionManager
    return SessionManager()


def _make_loaded_mgr(monkeypatch, own_pool_gib):
    """Crea un gestor con el backend ya inicializado y un pool propio simulado."""
    from server.app import model_readiness
    mgr = _fresh_manager()
    mgr._gpu_backend_initialized = True
    monkeypatch.setattr(mgr, '_own_pool_limit_gib', lambda: own_pool_gib)
    monkeypatch.setattr('server.app.model_readiness', lambda: {'ready': True})
    monkeypatch.setattr('server.app.MRT3Engine', _FakeEngine)
    return mgr


def test_tolerance_constant_is_3_percent():
    assert POOL_BUDGET_TOLERANCE == pytest.approx(0.03)


def test_pool_covers_budget_with_real_limit_fp32():
    mgr = _fresh_manager()
    # Límite real observado para 10,5 GiB (10,36328) debe considerarse suficiente.
    assert mgr._pool_covers_budget(10.36328, 10.5)


def test_pool_covers_budget_with_real_limit_bf16():
    mgr = _fresh_manager()
    # Límite real observado para 6,5 GiB (6,41602) debe considerarse suficiente.
    assert mgr._pool_covers_budget(6.41602, 6.5)


def test_pool_rejects_genuinely_incompatible_budget():
    mgr = _fresh_manager()
    # 6,41602 GiB para un presupuesto FP32 de 10,5 GiB (38 % menor) se rechaza.
    assert not mgr._pool_covers_budget(6.41602, 10.5)


def test_pool_covers_budget_none_means_unobservable():
    mgr = _fresh_manager()
    # Sin límite observable (CPU o telemetría ausente) no se concluye insuficiencia.
    assert mgr._pool_covers_budget(None, 10.5)


def test_reload_with_real_fp32_limit_loads(monkeypatch):
    mgr = _make_loaded_mgr(monkeypatch, 10.36328)
    result = mgr.load_model(use_gpu=True)
    assert result['status'] == 'loaded', result
    assert mgr.last_error is None


def test_reload_with_real_bf16_limit_loads(monkeypatch):
    mgr = _make_loaded_mgr(monkeypatch, 6.41602)
    mgr.runtime_config = rc.RuntimeConfig(device='gpu', precision='bf16')
    result = mgr.load_model(use_gpu=True)
    assert result['status'] == 'loaded', result


def test_reload_with_incompatible_pool_rejects(monkeypatch):
    mgr = _make_loaded_mgr(monkeypatch, 6.41602)  # presupuesto FP32 10,5
    result = mgr.load_model(use_gpu=True)
    assert result['status'] == 'error'
    assert result['error'] == 'insufficient_capacity'
    assert result['budget_gib'] == pytest.approx(10.5)
    assert result['own_pool_gib'] == pytest.approx(6.42)
    assert 'Reiniciá' in mgr.last_error


def test_consecutive_reload_cycles(monkeypatch):
    mgr = _make_loaded_mgr(monkeypatch, 10.36328)
    for _ in range(3):
        assert mgr.load_model(use_gpu=True)['status'] == 'loaded'
        assert mgr.unload_model()['status'] == 'unloaded'
        # El backend permanece inicializado entre descarga y recarga.
        assert mgr._gpu_backend_initialized is True
    assert mgr.engine is None


def test_reload_unobservable_pool_proceeds(monkeypatch):
    # Sin límite observable (propio del backend CPU) la recarga no se rechaza;
    # cualquier OOM real lo informará la propia carga.
    mgr = _make_loaded_mgr(monkeypatch, None)
    result = mgr.load_model(use_gpu=True)
    assert result['status'] == 'loaded', result


def test_unload_releases_engine_and_clears_error(monkeypatch):
    mgr = _fresh_manager()
    mgr.engine = _FakeEngine()
    mgr.last_error = 'error obsoleto'
    ref = weakref.ref(mgr.engine)
    mgr.unload_model()
    gc.collect()
    assert ref() is None
    assert mgr.engine is None
    assert mgr.last_error is None
