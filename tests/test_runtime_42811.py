"""Gestión configurable de VRAM y BF16 selectivo.

Cubre la configuración centralizada de dispositivo/precisión/presupuesto, el
cálculo de fracciones, la precedencia CLI > entorno > XDG > defaults, la
aplicación de variables JAX antes de importar JAX, y la conversión BF16 selectiva
del depthformer (sin alterar checkpoints ni el camino FP32).

Todo hermético y sin GPU real: telemetría simulada (nvidia-smi), árboles de
parámetros sintéticos y procesos aislados. Una GPU simulada NO es evidencia de
compatibilidad física.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from server import runtime_config as rc

REPO = Path(__file__).resolve().parents[1]


def _resolved(*, cli=None, env=None, xdg=None) -> rc.RuntimeConfig:
    return rc.resolve_config(cli=cli, environ=env, xdg=xdg)


# --------------------------------------------------------------------------- #
# Modalidades y valores predeterminados
# --------------------------------------------------------------------------- #
def test_default_profile_is_fp32_auto():
    c = rc.resolve_config()
    assert c.device == 'auto'
    assert c.precision == 'fp32'
    assert c.vram_budget_gib is None
    assert c.effective_budget_gib() == rc.POOL_BUDGET_FP32_GIB


def test_bf16_explicit_activation():
    c = rc.resolve_config(cli={'precision': 'bf16'})
    assert c.precision == 'bf16'
    assert c.effective_budget_gib() == rc.POOL_BUDGET_BF16_GIB


def test_cpu_profile_forces_cpu_backend():
    c = rc.apply_jax_env(rc.RuntimeConfig(device='cpu'), environ={})
    assert c.jax_platform_forced == 'cpu'


def test_no_gpu_maps_to_cpu():
    assert rc._scan_argv(['server.app', '--no-gpu']) == {'device': 'cpu'}


# --------------------------------------------------------------------------- #
# Precedencia
# --------------------------------------------------------------------------- #
def test_cli_overrides_env_and_xdg():
    c = rc.resolve_config(
        cli={'precision': 'bf16', 'device': 'cpu'},
        environ={'MAGENTA_PRECISION': 'fp32', 'MAGENTA_DEVICE': 'gpu'},
        xdg={'precision': 'fp32', 'device': 'gpu'},
    )
    assert c.precision == 'bf16'
    assert c.device == 'cpu'


def test_env_overrides_xdg():
    c = rc.resolve_config(
        environ={'MAGENTA_PRECISION': 'bf16'},
        xdg={'precision': 'fp32'},
    )
    assert c.precision == 'bf16'


def test_xdg_config_persistent(tmp_path):
    (tmp_path / 'runtime.toml').write_text(
        '[runtime]\ndevice = "gpu"\nprecision = "bf16"\nvram_budget_gib = 7.0\n',
        encoding='utf-8')
    xdg = rc.load_xdg_config(tmp_path)
    c = rc.resolve_config(xdg=xdg)
    assert c.device == 'gpu'
    assert c.precision == 'bf16'
    assert c.vram_budget_gib == 7.0


def test_custom_budget_explicit():
    c = rc.resolve_config(cli={'vram_budget_gib': '9.0'})
    assert c.vram_budget_gib == 9.0
    assert c.effective_budget_gib() == 9.0


# --------------------------------------------------------------------------- #
# Validación
# --------------------------------------------------------------------------- #
def test_invalid_device_rejected():
    with pytest.raises(ValueError):
        rc.resolve_config(cli={'device': 'nvidia'})


def test_invalid_precision_rejected():
    with pytest.raises(ValueError):
        rc.resolve_config(cli={'precision': 'fp16'})


@pytest.mark.parametrize('bad', ['0', '-1', 'abc'])
def test_invalid_budget_rejected(bad):
    with pytest.raises(ValueError):
        rc.resolve_config(cli={'vram_budget_gib': bad})


def test_cpu_plus_budget_incompatible():
    with pytest.raises(ValueError):
        rc.resolve_config(cli={'device': 'cpu', 'vram_budget_gib': '8'})


# --------------------------------------------------------------------------- #
# Cálculo de fracciones (GPU simulada)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('total_mib,total_gib', [(8192, 8), (12288, 12),
                                                 (16384, 16), (24576, 24)])
def test_fraction_from_total(total_mib, total_gib):
    fraction = rc.compute_mem_fraction(6.5, total_mib)
    assert fraction == pytest.approx(6.5 / total_gib, abs=1e-6)


def test_fraction_uses_total_not_free():
    # La fracción no depende de la memoria libre: 24 GiB con 1 GiB libre.
    assert rc.compute_mem_fraction(10.5, 24576) == pytest.approx(10.5 / 24, abs=1e-6)


def test_budget_exceeding_total_rejected():
    with pytest.raises(ValueError):
        rc.compute_mem_fraction(10.5, 8192)  # 10.5 GiB > 8 GiB


def test_fp32_requires_10_gib_so_8gib_gpu_rejected():
    # En una GPU de 8 GiB el presupuesto FP32 (10,5 GiB) excede la capacidad.
    with pytest.raises(ValueError):
        rc.compute_mem_fraction(rc.POOL_BUDGET_FP32_GIB, 8192)


# --------------------------------------------------------------------------- #
# Aplicación al entorno JAX
# --------------------------------------------------------------------------- #
def _fake_nvidia_smi(monkeypatch, total_mib: int, used_mib: int = 0):
    def fake_run(args, **kwargs):
        if args[0] == 'nvidia-smi' and '--query-gpu=memory.total' in args:
            return SimpleNamespace(returncode=0, stdout=f'{total_mib}\n', stderr='')
        return SimpleNamespace(returncode=1, stdout='', stderr='')
    monkeypatch.setattr(rc.subprocess, 'run', fake_run)


def test_apply_own_fraction(monkeypatch):
    _fake_nvidia_smi(monkeypatch, 24576)
    env: dict = {}
    c = rc.apply_jax_env(rc.RuntimeConfig(device='gpu', precision='fp32'), environ=env)
    assert c.mem_fraction_source == 'own'
    assert c.mem_fraction == pytest.approx(10.5 / 24, abs=1e-6)
    assert env['XLA_CLIENT_MEM_FRACTION'] == f'{10.5 / 24:.6f}'


def test_apply_respects_explicit_env_fraction(monkeypatch):
    _fake_nvidia_smi(monkeypatch, 24576)
    env = {'XLA_CLIENT_MEM_FRACTION': '0.5'}
    c = rc.apply_jax_env(rc.RuntimeConfig(device='gpu'), environ=env)
    assert c.mem_fraction_source == 'env'
    assert env['XLA_CLIENT_MEM_FRACTION'] == '0.5'  # no se sobrescribe
    assert any('se respeta' in w for w in c.warnings)


def test_telemetry_unavailable_rejects_gpu_init(monkeypatch):
    # Sin nvidia-smi ni NVML no se puede garantizar el presupuesto; se
    # rechaza la inicialización GPU (no se acepta el 75 % en silencio).
    monkeypatch.setattr(rc, 'query_gpu_total_mib', lambda: None)
    env: dict = {}
    with pytest.raises(RuntimeError) as e:
        rc.apply_jax_env(rc.RuntimeConfig(device='gpu'), environ=env)
    assert 'XLA_CLIENT_MEM_FRACTION' in str(e.value)
    assert 'XLA_CLIENT_MEM_FRACTION' not in env


def test_telemetry_unavailable_falls_back_to_nvml(monkeypatch):
    # Nvidia-smi ausente → NVML proporciona el total y se aplica la fracción.
    monkeypatch.setattr(rc, 'query_gpu_total_mib_smi', lambda: None)
    monkeypatch.setattr(rc, 'query_gpu_total_mib_nvml', lambda: 24576)
    env: dict = {}
    c = rc.apply_jax_env(rc.RuntimeConfig(device='gpu', precision='fp32'), environ=env)
    assert c.mem_fraction_source == 'own'
    assert c.total_mib == 24576
    assert env['XLA_CLIENT_MEM_FRACTION'] == f'{10.5 / 24:.6f}'


def test_telemetry_unavailable_cpu_not_impeded(monkeypatch):
    # La CPU forzada no se ve afectada por la ausencia de telemetría GPU.
    monkeypatch.setattr(rc, 'query_gpu_total_mib', lambda: None)
    env: dict = {}
    c = rc.apply_jax_env(rc.RuntimeConfig(device='cpu'), environ=env)
    assert c.jax_platform_forced == 'cpu'


def test_env_forcing_cpu_is_respected(monkeypatch):
    # Con JAX_PLATFORMS=cpu ya fijado, no se consulta nvidia-smi ni se fija fracción.
    env = {'JAX_PLATFORMS': 'cpu'}
    c = rc.apply_jax_env(rc.RuntimeConfig(device='auto'), environ=env)
    assert c.jax_platform_forced == 'cpu'
    assert c.mem_fraction_source == 'none'


# --------------------------------------------------------------------------- #
# Diagnóstico y reinicio
# --------------------------------------------------------------------------- #
def test_diagnostic_requested_vs_effective_and_restart():
    c = rc.RuntimeConfig(device='gpu', precision='bf16', vram_budget_gib=6.0)
    diag = rc.runtime_diagnostic(c, effective_device='gpu',
                                 gpu_info={'vram_total_mb': 24576, 'vram_used_mb': 4096})
    assert diag['device_requested'] == 'gpu'
    assert diag['device_effective'] == 'gpu'
    assert diag['precision_requested'] == 'bf16'
    assert diag['required_free_gib'] == pytest.approx(6.0 + 0.3 + 0.2, abs=1e-6)
    assert 'device' in diag['restart_required_for']
    assert 'precision' in diag['restart_required_for']


def test_insufficient_memory_estimate():
    c = rc.RuntimeConfig(device='gpu', precision='fp32')
    # required = 10.5 + 0.3 + 0.2 = 11.0 GiB.
    assert c.required_free_gib() == pytest.approx(11.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Configuración previa a JAX (proceso aislado)
# --------------------------------------------------------------------------- #
def test_config_applied_before_jax_import(tmp_path):
    """La configuración de CPU se fija en el entorno antes de importar JAX."""
    script = (
        'import os, sys\n'
        'sys.path.insert(0, os.environ["MAGENTA_REPO"])\n'
        'from server import runtime_config as rc\n'
        'rc.early_apply(argv=["server.app", "--no-gpu"])\n'
        'import jax\n'
        'print(jax.devices()[0].platform)\n'
    )
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp_path / 'home'),
        'XDG_CONFIG_HOME': str(tmp_path / 'config'),
        'MAGENTA_REPO': str(REPO),
        'PYTHONDONTWRITEBYTECODE': '1',
    }
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    (tmp_path / 'config').mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, '-c', script], env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == 'cpu'


# --------------------------------------------------------------------------- #
# BF16 selectivo del depthformer (árbol de parámetros sintético)
# --------------------------------------------------------------------------- #
def _write_synthetic_checkpoint(path: Path) -> None:
    import safetensors.numpy as st_numpy
    st_numpy.save_file({
        'params/depthformer/encoder/layers/0/kernel': np.ones((4, 4), np.float32),
        'params/depthformer/encoder/layers/0/bias': np.ones((4,), np.float32),
        'params/depthformer/decoder/kernel': np.ones((8, 8), np.float32),
        'params/soundstream/decoder/kernel': np.ones((3, 3), np.float32),
    }, str(path))


def test_bf16_converts_only_depthformer_matrices(tmp_path):
    from inference.engine import _cast_depthformer_bf16
    ckpt = tmp_path / 'ckpt.safetensors'
    _write_synthetic_checkpoint(ckpt)
    params, stats = _cast_depthformer_bf16(ckpt)
    assert stats['tensors_converted'] == 2  # solo las matrices (ndim>=2) del depthformer
    flat = {tuple(k): v for k, v in _flatten(params).items()}

    def dtype_of(*seg):
        for k, v in flat.items():
            if all(s in k for s in seg):
                return str(v.dtype)
        raise AssertionError(f'no encontrado {seg}')

    assert dtype_of('depthformer', 'kernel') == 'bfloat16'
    assert dtype_of('depthformer', 'bias') == 'float32'      # 1-D (sesgo) se preserva
    assert dtype_of('soundstream', 'kernel') == 'float32'    # no depthformer


def _flatten(params):
    import flax.traverse_util as flaxtu
    return flaxtu.flatten_dict(params)


def test_bf16_does_not_alter_checkpoint(tmp_path):
    from inference.engine import _cast_depthformer_bf16
    ckpt = tmp_path / 'ckpt.safetensors'
    _write_synthetic_checkpoint(ckpt)
    before = ckpt.read_bytes()
    _cast_depthformer_bf16(ckpt)
    assert ckpt.read_bytes() == before  # checkpoint intacto


def test_bf16_rejects_unknown_structure(tmp_path):
    import safetensors.numpy as st_numpy
    from inference.engine import _cast_depthformer_bf16
    ckpt = tmp_path / 'ckpt.safetensors'
    st_numpy.save_file({'params/otra/cosa/kernel': np.ones((4, 4), np.float32)}, str(ckpt))
    with pytest.raises(ValueError):
        _cast_depthformer_bf16(ckpt)


def test_engine_default_precision_is_fp32():
    from inference.engine import MRT3Engine
    # Sin instanciar el motor (requiere pesos reales): se comprueba la firma/valor.
    import inspect
    sig = inspect.signature(MRT3Engine.__init__)
    assert sig.parameters['precision'].default == 'fp32'


def test_engine_rejects_unknown_precision():
    from inference.engine import MRT3Engine
    with pytest.raises(ValueError):
        # Se invoca el constructor con precisión inválida y checkpoint inexistente:
        # la validación de precisión ocurre antes de tocar el disco.
        MRT3Engine(checkpoint_path='/tmp/inexistente.safetensors', precision='fp16')


# --------------------------------------------------------------------------- #
# API: protección administrativa y superficie pública mínima
# --------------------------------------------------------------------------- #
def test_admin_status_exposes_runtime_config():
    from fastapi.testclient import TestClient
    import server.app as app_module
    token = app_module.AUTH_TOKEN
    client = TestClient(app_module.app)
    r = client.get('/api/status', headers={'Authorization': f'Bearer {token}'})
    assert r.status_code == 200
    body = r.json()
    assert 'runtime' in body
    assert body['runtime']['device_requested'] in ('auto', 'gpu', 'cpu')
    assert body['runtime']['precision_requested'] in ('fp32', 'bf16')
    assert 'vram_budget_effective_gib' in body['runtime']


def test_public_model_status_does_not_expose_runtime():
    from fastapi.testclient import TestClient
    import server.app as app_module
    client = TestClient(app_module.app)
    r = client.get('/api/v1/model/status')
    assert r.status_code == 200
    assert 'runtime' not in r.json()
    assert 'device_requested' not in r.json()


def test_admin_status_without_token_is_401():
    from fastapi.testclient import TestClient
    import server.app as app_module
    client = TestClient(app_module.app)
    assert client.get('/api/status').status_code == 401
