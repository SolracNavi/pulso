"""Motor fijado, parches verificables, perfiles y cliente independiente.

Verifica (estática y de importación) los invariantes de la instalación
reproducible sin necesidad de GPU, modelos ni del motor clonado:
- el manifiesto del motor fija una revisión inmutable y los hashes de los parches;
- la política de red vive en `transport/` y no arrastra `server/` al cliente;
- el cliente no importa el paquete `server/`;
- `pyproject.toml` declara los perfiles y `uv.lock` fija las versiones críticas.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _read(p: Path) -> str:
    return p.read_text(encoding='utf-8')


# --------------------------------------------------------------------------- #
# Motor externo (Bloque A/B)
# --------------------------------------------------------------------------- #

def test_engine_manifest_fixes_immutable_revision():
    m = tomllib.loads(_read(REPO / 'configs' / 'engine-manifest.toml'))
    rev = m['engine']['revision']
    assert len(rev) == 40 and all(c in '0123456789abcdef' for c in rev), \
        'la revisión debe ser un hash Git completo'
    # Nunca una rama móvil.
    assert rev not in ('main', 'master', 'latest', 'HEAD'), 'revisión móvil no permitida'
    assert m['engine']['repository'].endswith('magenta-realtime.git')
    assert m['engine']['declared_version'] == '3.0.0'


def test_patch_integrity_matches_manifest():
    m = tomllib.loads(_read(REPO / 'configs' / 'engine-manifest.toml'))
    order = m['patches']['order']
    integrity = m['patches']['integrity']
    assert order == ['magenta-realtime-stft.patch', 'magenta-realtime-seed.patch']
    for name in order:
        data = (REPO / 'patches' / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == integrity[name], name


# --------------------------------------------------------------------------- #
# Política de red neutral
# --------------------------------------------------------------------------- #

def test_netpolicy_is_importable_without_server_package():
    code = (
        "import sys\n"
        "import transport.netpolicy as np\n"
        "assert np.resolve_protected_host('localhost','http') == '127.0.0.1'\n"
        "assert 'server' not in sys.modules, 'importar netpolicy no debe importar server'\n"
        "print('ok')\n"
    )
    r = subprocess.run([sys.executable, '-c', code], cwd=str(REPO),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


def test_server_netpolicy_is_a_compat_shim():
    import server.netpolicy as shim
    import transport.netpolicy as real
    for name in ('assert_url_protected', 'is_protected_peer',
                 'protected_networks', 'resolve_protected_host'):
        assert getattr(shim, name) is getattr(real, name), name


def test_client_modules_do_not_import_server():
    offenders = []
    for path in [REPO / 'client', REPO / 'transport']:
        for py in sorted(path.glob('*.py')):
            txt = _read(py)
            for line in txt.splitlines():
                if 'import server' in line or 'from server' in line:
                    offenders.append(f'{py.name}: {line.strip()}')
    assert not offenders, f'el cliente/transporte importa server/: {offenders}'
    # Los guiones de arranque usan la política neutral, no server.netpolicy.
    for script in ('scripts/start-jam.sh', 'scripts/stop-jam.sh'):
        txt = _read(REPO / script)
        assert 'from server.netpolicy' not in txt
        assert 'from transport.netpolicy' in txt


# --------------------------------------------------------------------------- #
# Perfiles y lockfile
# --------------------------------------------------------------------------- #

def test_pyproject_declares_profiles():
    p = tomllib.loads(_read(REPO / 'pyproject.toml'))
    extras = p['project']['optional-dependencies']
    assert set(extras) == {'client', 'server', 'full'}
    assert 'sounddevice' in ' '.join(extras['client'])
    assert 'fastapi' in ' '.join(extras['server'])
    assert 'jax[cuda12]' in ' '.join(extras['server'])
    # El grupo dev no debe mezclarse con producción.
    assert any(d.startswith('pytest') for d in p['dependency-groups']['dev'])
    assert any(d.startswith('playwright') for d in p['dependency-groups']['dev'])
    # El motor es fuente de camino local (no git) y el proyecto es aplicación.
    assert p['tool']['uv']['sources']['magenta-rt']['path'] == 'vendor/magenta-realtime'
    assert p['tool']['uv']['package'] is False


def test_lockfile_pins_critical_versions():
    lock = _read(REPO / 'uv.lock')
    for needle in (
        'name = "jax"', 'version = "0.12.1"',
        'name = "numpy"', 'version = "2.3.5"',
        'name = "fastapi"', 'version = "0.168.0"',
        'name = "magenta-rt"', 'directory = "vendor/magenta-realtime"',
    ):
        assert needle in lock, needle


def test_prepare_engine_script_has_no_silent_fallback():
    txt = _read(REPO / 'scripts' / 'prepare-engine.sh')
    assert 'MAGENTA_ENGINE_DIR' in txt or 'vendor/magenta-realtime' in txt
    # No debe haber un `|| echo "ya aplicado"` que trague fallos de parche.
    assert '|| echo "ya aplicado' not in txt
    # La detección idempotente (parche ya aplicado) usa `git apply --reverse --check`
    # (dentro del verificador Python).
    assert '--reverse' in txt and '--check' in txt
