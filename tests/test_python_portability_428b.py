"""Portabilidad de Python.

El instalador y el gestor de modelos no deben exigir una actualización global del
sistema cuando el Python del sistema es < 3.11 (sin ``tomllib``): deben preferir
el Python administrado por uv cuando esté disponible, y nunca informar que un
manifiesto TOML válido está corrupto por la ausencia de ``tomllib``.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALL_LIB = REPO / "scripts" / "install-lib.sh"
MODELS_SH = REPO / "scripts" / "models.sh"


def _source_lib(tmp_path, snippet: str, *, env_extra=None):
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp_path / 'home'),
        'NO_COLOR': '1',
        'ROOT': str(REPO),
    }
    if env_extra:
        env.update(env_extra)
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        ['bash', '-c', f'. "$ROOT/scripts/install-lib.sh"\n{snippet}'],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        timeout=120,
    )


def _fake_no_tomllib_python(tmp_path: Path) -> Path:
    d = tmp_path / 'bin'
    d.mkdir(parents=True, exist_ok=True)
    for name in ('python3', 'python'):
        py = d / name
        # Simula un Python del sistema sin `tomllib` (p. ej. 3.10): `-c` falla.
        py.write_text('#!/usr/bin/env bash\nif [ "$1" = "-c" ]; then exit 1; fi\nexit 0\n')
        py.chmod(0o755)
    return d


def _fake_uv_with_python(tmp_path: Path, python: str) -> Path:
    d = tmp_path / 'bin'
    d.mkdir(parents=True, exist_ok=True)
    uv = d / 'uv'
    uv.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.6.6"; exit 0; fi\n'
        'if [ "$1" = "python" ]; then printf "%s\\n" "' + python + '"; exit 0; fi\n'
        'exit 1\n'
    )
    uv.chmod(0o755)
    return d


def _fake_uv_install_then_find(tmp_path: Path, python: str) -> tuple[Path, Path]:
    """uv que NO tiene Python: `find` falla hasta que `install` crea un marcador."""
    d = tmp_path / 'bin'
    d.mkdir(parents=True, exist_ok=True)
    marker = tmp_path / 'python-installed'
    uv = d / 'uv'
    uv.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.6.6"; exit 0; fi\n'
        'if [ "$1" = "python" ] && [ "$2" = "install" ]; then '
        'touch "' + str(marker) + '"; exit 0; fi\n'
        'if [ "$1" = "python" ] && [ "$2" = "find" ]; then\n'
        '  if [ -f "' + str(marker) + '" ]; then printf "%s\\n" "' + python + '"; exit 0; fi\n'
        '  exit 1\n'
        'fi\n'
        'exit 1\n'
    )
    uv.chmod(0o755)
    return d, marker


def test_a06_resolve_python_prefers_uv_managed_when_system_lacks_tomllib(tmp_path):
    """Con python3 sin tomllib y un Python administrado por uv, se usa el administrado."""
    binpath = _fake_no_tomllib_python(tmp_path)
    uv = _fake_uv_with_python(tmp_path, sys.executable) / 'uv'
    r = _source_lib(
        tmp_path,
        f'UV_BIN="{uv}" resolve_python && echo "PYTHON_BIN=$PYTHON_BIN"',
        env_extra={'PATH': f'{binpath}:/usr/bin:/bin'},
    )
    assert r.returncode == 0, r.stdout
    assert f'PYTHON_BIN={sys.executable}' in r.stdout


def test_a06_resolve_python_uses_system_when_compatible(tmp_path):
    """Con python3 del sistema compatible (tomllib), se prefiere sobre uv."""
    r = _source_lib(tmp_path, 'resolve_python && echo "PYTHON_BIN=$PYTHON_BIN"')
    assert r.returncode == 0, r.stdout
    assert 'PYTHON_BIN=' in r.stdout


def test_a06_resolve_python_missing_all_fails_with_clear_message(tmp_path):
    """Sin Python compatible ni uv, resolve_python falla (para que el instalador
    emita un mensaje claro, no 'manifiesto corrupto')."""
    binpath = _fake_no_tomllib_python(tmp_path)
    r = _source_lib(
        tmp_path, 'resolve_python; echo "exit=$?"',
        env_extra={'PATH': f'{binpath}:/usr/bin:/bin', 'UV_BIN': ''},
    )
    assert 'exit=1' in r.stdout


def test_d01_resolve_python_installs_uv_python_when_missing(tmp_path):
    """Sin Python compatible, resolve_python instala Python 3.12 con uv.

    `uv python find` falla (no hay intérprete administrado) y `uv python install
    3.12` lo obtiene; no se exige una actualización global del sistema.
    """
    binpath = _fake_no_tomllib_python(tmp_path)
    uvdir, marker = _fake_uv_install_then_find(tmp_path, sys.executable)
    uv = uvdir / 'uv'
    r = _source_lib(
        tmp_path,
        f'UV_BIN="{uv}" resolve_python && echo "PYTHON_BIN=$PYTHON_BIN"',
        env_extra={'PATH': f'{binpath}:/usr/bin:/bin'},
    )
    assert r.returncode == 0, r.stdout
    assert f'PYTHON_BIN={sys.executable}' in r.stdout
    assert marker.exists()  # se instaló el Python administrado


def test_d01_resolve_python_install_failure_is_clear(tmp_path):
    """Si `uv python install` falla (p. ej. sin red), el mensaje identifica
    la causa real y resolve_python termina con código distinto de cero."""
    binpath = _fake_no_tomllib_python(tmp_path)
    d = tmp_path / 'bin2'
    d.mkdir(parents=True, exist_ok=True)
    uv = d / 'uv'
    uv.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.6.6"; exit 0; fi\n'
        'exit 1\n'
    )
    uv.chmod(0o755)
    r = _source_lib(
        tmp_path,
        f'UV_BIN="{uv}" resolve_python; echo "exit=$?"',
        env_extra={'PATH': f'{binpath}:/usr/bin:/bin'},
    )
    assert 'exit=1' in r.stdout
    assert 'no se pudo instalar' in r.stdout


def test_a06_preflight_does_not_report_manifest_corrupt_without_tomllib(tmp_path):
    """`preflight server` no valida el manifiesto TOML (se difiere a después de
    resolver Python), así que no emite 'manifest corrupto' por falta de tomllib."""
    binpath = _fake_no_tomllib_python(tmp_path)
    instalador = tmp_path / 'instalador'
    r = _source_lib(
        tmp_path, 'preflight server && echo PREFLIGHT_OK',
        env_extra={
            'PATH': f'{binpath}:/usr/bin:/bin',
            'MAGENTA_INSTALL_ROOT': str(instalador),
        },
    )
    assert r.returncode == 0, r.stdout
    assert 'PREFLIGHT_OK' in r.stdout
    assert 'no es válido' not in r.stdout


def test_a06_models_sh_uses_uv_managed_python(tmp_path):
    """models.sh usa un Python administrado por uv cuando python3 no tiene tomllib."""
    binpath = _fake_no_tomllib_python(tmp_path)
    uv = _fake_uv_with_python(tmp_path, sys.executable) / 'uv'
    env = dict(os.environ)
    env['PATH'] = f'{binpath}:/usr/bin:/bin'
    env['HOME'] = str(tmp_path / 'home')
    env['MAGENTA_MODELS_MANIFEST'] = str(REPO / 'configs' / 'models-manifest.toml')
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [str(MODELS_SH), '--json', 'list'],
        env=env, capture_output=True, text=True, timeout=120, cwd=str(REPO),
    )
    assert r.returncode == 0, r.stderr
