"""Consulta de memoria total por NVML.

Una validación previa demostró que ``server.nvml`` usaba
``nvmlDeviceGetMemoryInfo_v2`` con la estructura de la versión 1 (3 campos), lo
que el driver 550.163.01 rechaza: sin ``nvidia-smi`` el servidor no arrancaba.
La corrección usa la API v1 (``nvmlDeviceGetMemoryInfo``) con la estructura v1
(``total/free/used``).

Este módulo ejercita ``query_total_mib`` con una ``libnvidia-ml.so`` **simulada**
que reproduce el comportamiento del driver real: la v2 rechaza la consulta y la
v1 rellena la estructura. No declara comprobación física propia; referencia la
demostración independiente.
"""
from __future__ import annotations

import ctypes

import pytest

from server import runtime_config as rc
from server.nvml import query_total_mib


class _TestNvmlMemory(ctypes.Structure):
    """Misma disposición de memoria que la estructura v1 de ``server.nvml``.

    Se usa para escribir en la estructura que ``query_total_mib`` pasa por
    referencia a la función de consulta simulada.
    """
    _fields_ = [
        ('total', ctypes.c_ulonglong),
        ('free', ctypes.c_ulonglong),
        ('used', ctypes.c_ulonglong),
    ]


class _FakeNvml:
    """Emula ``libnvidia-ml.so`` con el comportamiento del driver 550.163.01.

    ``nvmlDeviceGetMemoryInfo_v2`` **rechaza** la consulta devolviendo un código
    de error (reproduce la incompatibilidad de estructura observada);
    ``nvmlDeviceGetMemoryInfo`` (v1) rellena la estructura v1 y devuelve el
    código configurado. Cada función es una función plana (no un método ligado)
    para que ``query_total_mib`` pueda fijarle ``restype``/``argtypes``.
    """

    def __init__(self, *, total_bytes, free_bytes=None, used_bytes=0,
                 init_rc=0, handle_rc=0, mem_rc=0, absent=()):
        self.total = total_bytes
        self.free = total_bytes if free_bytes is None else free_bytes
        self.used = used_bytes
        self.init_rc = init_rc
        self.handle_rc = handle_rc
        self.mem_rc = mem_rc
        self.calls: list[str] = []
        self.shutdown_calls = 0

        def init_v2():
            self.calls.append('nvmlInit_v2')
            return self.init_rc

        def init():
            self.calls.append('nvmlInit')
            return self.init_rc

        def handle_v2(index, handle_ptr):
            self.calls.append('nvmlDeviceGetHandleByIndex_v2')
            return self.handle_rc

        def handle(index, handle_ptr):
            self.calls.append('nvmlDeviceGetHandleByIndex')
            return self.handle_rc

        def mem_v2(handle, mem_ptr):
            # El driver real rechaza la estructura v1 con la función v2.
            self.calls.append('nvmlDeviceGetMemoryInfo_v2')
            return 3  # NVML_ERROR_NOT_SUPPORTED

        def mem_v1(handle, mem_ptr):
            self.calls.append('nvmlDeviceGetMemoryInfo')
            s = ctypes.cast(mem_ptr, ctypes.POINTER(_TestNvmlMemory)).contents
            s.total = self.total
            s.free = self.free
            s.used = self.used
            return self.mem_rc

        def shutdown():
            self.shutdown_calls += 1
            return 0

        self.nvmlInit_v2 = init_v2
        self.nvmlInit = init
        self.nvmlDeviceGetHandleByIndex_v2 = handle_v2
        self.nvmlDeviceGetHandleByIndex = handle
        self.nvmlDeviceGetMemoryInfo_v2 = mem_v2
        self.nvmlDeviceGetMemoryInfo = mem_v1
        self.nvmlShutdown = shutdown

        for name in absent:
            setattr(self, name, None)


def _patch_cdll(monkeypatch, lib):
    """Hace que ``ctypes.CDLL`` devuelva ``lib`` (o falle si ``lib`` es None)."""
    def fake_cdll(name):
        if lib is None:
            raise OSError('biblioteca no encontrada')
        return lib
    monkeypatch.setattr(ctypes, 'CDLL', fake_cdll)


# --------------------------------------------------------------------------- #
# La consulta de memoria usa la API v1 (no la v2 incompatible)
# --------------------------------------------------------------------------- #
def test_nvml_uses_v1_not_incompatible_v2(monkeypatch):
    """Detecta específicamente el uso de la estructura incompatible: la v2 está
    presente pero rechaza la consulta; solo la v1 devuelve la memoria total."""
    total_mib = 24576
    lib = _FakeNvml(total_bytes=total_mib * 1024 * 1024)
    _patch_cdll(monkeypatch, lib)

    assert query_total_mib() == total_mib
    assert 'nvmlDeviceGetMemoryInfo' in lib.calls
    assert 'nvmlDeviceGetMemoryInfo_v2' not in lib.calls
    # La inicialización y el cierre se ejecutan.
    assert lib.shutdown_calls >= 1


def test_nvml_v2_rejection_makes_query_fail_if_preferred(monkeypatch):
    """Si alguien reintroduce la preferencia por la v2, la consulta falla (None)
    igual que en el hardware real: la v2 con la estructura v1 devuelve error."""
    lib = _FakeNvml(total_bytes=24576 * 1024 * 1024)
    _patch_cdll(monkeypatch, lib)
    # Sin la v1 disponible, un código que prefiera la v2 obtendría error → None.
    lib.nvmlDeviceGetMemoryInfo = None
    assert query_total_mib() is None


def test_nvml_v1_success_and_shutdown(monkeypatch):
    lib = _FakeNvml(total_bytes=10 * 1024 * 1024 * 1024,
                    free_bytes=3 * 1024 * 1024 * 1024,
                    used_bytes=7 * 1024 * 1024 * 1024)
    _patch_cdll(monkeypatch, lib)
    assert query_total_mib() == 10240
    assert lib.shutdown_calls == 1


# --------------------------------------------------------------------------- #
# Escenarios simulados
# --------------------------------------------------------------------------- #
def test_library_absent_returns_none(monkeypatch):
    _patch_cdll(monkeypatch, None)
    assert query_total_mib() is None


@pytest.mark.parametrize('bad_rc', ['init_rc', 'handle_rc', 'mem_rc'])
def test_nvml_error_returns_none(monkeypatch, bad_rc):
    lib = _FakeNvml(total_bytes=24576 * 1024 * 1024, **{bad_rc: 1})
    _patch_cdll(monkeypatch, lib)
    assert query_total_mib() is None


def test_invalid_memory_returns_none(monkeypatch):
    # Memoria total inválida (0 bytes): no se devuelve un total no positivo.
    lib = _FakeNvml(total_bytes=0)
    _patch_cdll(monkeypatch, lib)
    assert query_total_mib() is None


def test_missing_init_functions_return_none(monkeypatch):
    lib = _FakeNvml(total_bytes=24576 * 1024 * 1024,
                    absent=('nvmlInit_v2', 'nvmlInit'))
    _patch_cdll(monkeypatch, lib)
    assert query_total_mib() is None


def test_init_v1_fallback_when_v2_absent(monkeypatch):
    lib = _FakeNvml(total_bytes=24576 * 1024 * 1024, absent=('nvmlInit_v2',))
    _patch_cdll(monkeypatch, lib)
    assert query_total_mib() == 24576
    assert 'nvmlInit' in lib.calls


# --------------------------------------------------------------------------- #
# Precedencia de telemetría en runtime_config (nvidia-smi > NVML) y CPU explícita
# --------------------------------------------------------------------------- #
def test_query_gpu_total_prefers_smi_over_nvml(monkeypatch):
    monkeypatch.setattr(rc, 'query_gpu_total_mib_smi', lambda: 24576)
    nvml_calls: list = []
    monkeypatch.setattr(rc, 'query_gpu_total_mib_nvml',
                        lambda: nvml_calls.append('nvml') or 1024)
    assert rc.query_gpu_total_mib() == 24576
    assert nvml_calls == []  # nvidia-smi disponible: no se consulta NVML


def test_query_gpu_total_falls_back_to_nvml(monkeypatch):
    monkeypatch.setattr(rc, 'query_gpu_total_mib_smi', lambda: None)
    monkeypatch.setattr(rc, 'query_gpu_total_mib_nvml', lambda: 24576)
    assert rc.query_gpu_total_mib() == 24576


def test_cpu_init_does_not_consult_telemetry(monkeypatch):
    def boom():
        raise AssertionError('el backend CPU no debe consultar telemetría GPU')
    monkeypatch.setattr(rc, 'query_gpu_total_mib', boom)
    env: dict = {}
    c = rc.apply_jax_env(rc.RuntimeConfig(device='cpu'), environ=env)
    assert c.jax_platform_forced == 'cpu'
