"""Disponibilidad de VRAM en la interfaz.

Una validación previa observó que, tras descargar el
modelo, la web mostraba «VRAM libre 10,03 · requerida ≈ 11 GiB» y parecía que la
recarga no era posible, cuando en realidad sí lo era porque el pool propio del
asignador JAX permanece reservado y es reutilizable.

La corrección añade ``SessionManager.memory_status()``, expuesto en
``/api/status`` como ``memory``, con la misma semántica que la evaluación de
carga (``load_model``): distingue memoria libre externa, reserva propia
reutilizable, modelo descargado, memoria realmente insuficiente y telemetría no
disponible. Sin GPU real: estado y telemetría simulados.
"""
from __future__ import annotations

from server import runtime_config as rc


def _fresh_manager():
    from server.app import SessionManager
    return SessionManager()


def _gpu_config(mgr, *, precision='fp32', budget=None):
    mgr.runtime_config = rc.RuntimeConfig(
        device='gpu', precision=precision, vram_budget_gib=budget)


# --------------------------------------------------------------------------- #
# memory_status: misma semántica que load_model
# --------------------------------------------------------------------------- #
def test_memory_status_reusable_pool_allows_reload():
    # Estado posterior a una descarga: el backend sigue inicializado y el pool
    # propio (~10,36 GiB) es reutilizable aunque la memoria libre externa
    # (nvidia-smi) sea insuficiente.
    mgr = _fresh_manager()
    _gpu_config(mgr)
    mgr._gpu_backend_initialized = True
    mgr._own_pool_limit_gib = lambda: 10.36

    m = mgr.memory_status({'vram_total_mb': 24576, 'vram_used_mb': 24000})

    assert m['reload'] == 'ok'
    assert m['reusable_pool_gib'] == 10.36
    assert 'recarga posible' in m['line']
    # La memoria libre externa (0,56 GiB) es insuficiente pero no decide aquí.
    assert m['external_free_gib'] < m['required_free_gib']


def test_memory_status_reusable_pool_insufficient():
    mgr = _fresh_manager()
    _gpu_config(mgr)
    mgr._gpu_backend_initialized = True
    mgr._own_pool_limit_gib = lambda: 8.0  # inferior al presupuesto de 10,5

    m = mgr.memory_status({'vram_total_mb': 24576, 'vram_used_mb': 4000})

    assert m['reload'] == 'insufficient_pool'
    assert 'reiniciá' in m['line']


def test_memory_status_fresh_load_external_free_sufficient():
    mgr = _fresh_manager()
    _gpu_config(mgr)
    m = mgr.memory_status({'vram_total_mb': 24576, 'vram_used_mb': 0})
    assert m['reload'] == 'ok'
    assert m['reusable_pool_gib'] is None
    assert 'VRAM libre' in m['line']
    assert 'insuficiente' not in m['line']


def test_memory_status_fresh_load_external_free_insufficient():
    mgr = _fresh_manager()
    _gpu_config(mgr)
    m = mgr.memory_status({'vram_total_mb': 24576, 'vram_used_mb': 24000})
    assert m['reload'] == 'insufficient'
    assert 'insuficiente' in m['line']


def test_memory_status_telemetry_unavailable():
    mgr = _fresh_manager()
    _gpu_config(mgr)
    m = mgr.memory_status({})
    assert m['reload'] == 'telemetry_unavailable'
    assert m['external_free_gib'] is None
    assert 'no disponible' in m['line']


def test_memory_status_uses_bf16_budget():
    mgr = _fresh_manager()
    _gpu_config(mgr, precision='bf16')
    m = mgr.memory_status({'vram_total_mb': 24576, 'vram_used_mb': 0})
    assert m['budget_gib'] == 6.5
    assert m['required_free_gib'] == round(6.5 + 0.3 + 0.2, 2)


# --------------------------------------------------------------------------- #
# /api/status expone el campo `memory`
# --------------------------------------------------------------------------- #
def test_status_exposes_memory_field(monkeypatch):
    mgr = _fresh_manager()
    _gpu_config(mgr)
    monkeypatch.setattr('server.app._gpu_info',
                        lambda: {'vram_total_mb': 24576, 'vram_used_mb': 24000})
    monkeypatch.setattr('server.app.model_readiness', lambda: {'ready': True})

    s = mgr.status()
    assert 'memory' in s
    assert s['memory']['reload'] == 'insufficient'  # primera carga, libre insuficiente


def test_status_memory_reusable_after_unload(monkeypatch):
    # Tras una descarga, el backend sigue inicializado y el estado `memory`
    # indica recarga posible (no una insuficiencia engañosa).
    mgr = _fresh_manager()
    _gpu_config(mgr)
    mgr._gpu_backend_initialized = True
    mgr._own_pool_limit_gib = lambda: 10.36
    monkeypatch.setattr('server.app._gpu_info',
                        lambda: {'vram_total_mb': 24576, 'vram_used_mb': 24000})
    monkeypatch.setattr('server.app.model_readiness', lambda: {'ready': True})

    s = mgr.status()
    assert s['memory']['reload'] == 'ok'
    assert 'recarga posible' in s['memory']['line']


# --------------------------------------------------------------------------- #
# Frontend: la interfaz usa el estado del backend, no la lógica antigua
# --------------------------------------------------------------------------- #
def test_frontend_renders_memory_line_from_backend():
    from pathlib import Path
    html = (Path(__file__).resolve().parents[1] / 'frontend' / 'index.html').read_text(encoding='utf-8')
    # La línea de disponibilidad se toma del estado fiable del backend.
    assert 'st.memory && st.memory.line' in html
    # La lógica antigua (comparar vram_free_gib con requerida en el navegador)
    # ya no se usa: evita el aviso engañoso de insuficiencia tras descargar.
    assert 'rt.vram_free_gib' not in html
