"""Pruebas del instalador público `install.sh`.

Cubren el análisis de argumentos, las modalidades (`--dry-run`, `--verify`,
`--repair`), las comprobaciones previas y la protección de entornos. La
instalación SERVER completa (6 GB) se ejecuta por separado como prueba de
aceptación; aquí se verifican la lógica y los caminos de error sin descargas.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALL = REPO / 'install.sh'


def _run(args, *, cwd=None, env_extra=None, tmp: Path, path_extra=None, install=None):
    env = {
        'PATH': (path_extra + ':' if path_extra else '') + '/usr/bin:/bin',
        'HOME': str(tmp / 'home'),
        'MAGENTA_INSTALL_ROOT': str(tmp / 'instalador'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'NO_COLOR': '1',
    }
    if env_extra:
        env.update(env_extra)
    for d in (tmp / 'home', tmp / 'instalador'):
        d.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [str(install or INSTALL), *args], cwd=str(cwd or REPO), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
    )


def _minimal_repo(tmp: Path) -> Path:
    """Copia los archivos de instalación a un directorio temporal (repo mínimo)."""
    root = tmp / 'repo'
    for f in ('install.sh', 'scripts/install-lib.sh', 'scripts/prepare-engine.sh',
              'configs/engine-manifest.toml', 'pyproject.toml', 'uv.lock'):
        src, dst = REPO / f, root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    shutil.copytree(REPO / 'patches', root / 'patches')
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _fake_bin(tmp: Path, name: str, body: str) -> str:
    d = tmp / 'bin'
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(f'#!/usr/bin/env bash\n{body}\n')
    p.chmod(0o755)
    return str(d)


# --------------------------------------------------------------------------- #
# Argumentos y modalidades
# --------------------------------------------------------------------------- #

def test_no_args_shows_welcome(tmp_path):
    r = _run([], tmp=tmp_path)
    assert r.returncode == 0
    assert 'instalador multiperfil' in r.stdout


def test_help_shows_usage(tmp_path):
    r = _run(['--help'], tmp=tmp_path)
    assert r.returncode == 0
    assert '--server' in r.stdout and '--client' in r.stdout and '--full' in r.stdout
    assert '--verify' in r.stdout and '--status' in r.stdout and '--rollback' in r.stdout


def test_unknown_option_errors(tmp_path):
    r = _run(['--bogus'], tmp=tmp_path)
    assert r.returncode != 0
    assert 'opción desconocida' in r.stdout


def test_dry_run_reports_plan_without_installing(tmp_path):
    r = _run(['--server', '--dry-run'], tmp=tmp_path)
    assert r.returncode == 0
    assert 'Plan de instalación' in r.stdout
    assert '2adbefa' in r.stdout
    # No debe crear el entorno administrado, el marcador ni el lock.
    root = tmp_path / 'instalador'
    assert not (root / 'magenta-linux').exists()
    assert not (root / '.install.lock').exists()
    assert not list(root.glob('slots/*'))


def test_verify_and_repair_on_empty_error(tmp_path):
    for mode in ('--verify', '--repair'):
        r = _run(['--server', mode], tmp=tmp_path)
        assert r.returncode != 0
        assert 'no hay instalación' in r.stdout


# --------------------------------------------------------------------------- #
# Comprobaciones previas
# --------------------------------------------------------------------------- #

def test_preflight_detects_missing_lockfile(tmp_path):
    repo = _minimal_repo(tmp_path)
    (repo / 'uv.lock').unlink()
    r = _run(['--server', '--dry-run'], cwd=repo, tmp=tmp_path, install=repo / 'install.sh')
    assert r.returncode != 0
    assert 'uv.lock' in r.stdout


def test_preflight_detects_invalid_manifest(tmp_path):
    repo = _minimal_repo(tmp_path)
    (repo / 'configs' / 'engine-manifest.toml').write_text('no es toml [')
    r = _run(['--server', '--dry-run'], cwd=repo, tmp=tmp_path, install=repo / 'install.sh')
    assert r.returncode != 0
    assert 'engine-manifest.toml' in r.stdout and 'no es válido' in r.stdout


def test_missing_uv_attempts_controlled_download(tmp_path):
    # Sin uv en PATH y con un curl que falla: debe terminar con error claro.
    repo = _minimal_repo(tmp_path)
    binpath = _fake_bin(tmp_path, 'curl', 'echo "curl fake falla" >&2; exit 1')
    # Un python3 de verdad para leer el manifiesto.
    r = _run(['--server', '--yes'], cwd=repo, tmp=tmp_path, path_extra=binpath,
             install=repo / 'install.sh')
    assert r.returncode != 0
    assert 'uv' in r.stdout


def test_installer_respects_no_color(tmp_path):
    r = _run(['--server', '--dry-run'], tmp=tmp_path, env_extra={'NO_COLOR': '1'})
    assert '\x1b[' not in r.stdout


# --------------------------------------------------------------------------- #
# Protección de entornos existentes
# --------------------------------------------------------------------------- #

def test_does_not_touch_foreign_dotvenv(tmp_path):
    # Un .venv ajeno en el repo no debe modificarse; solo se menciona.
    repo = _minimal_repo(tmp_path)
    (repo / '.venv').mkdir()
    (repo / '.venv' / 'sentinel.txt').write_text('ajeno')
    r = _run(['--server', '--dry-run'], cwd=repo, tmp=tmp_path)
    assert r.returncode == 0
    assert '.venv' in r.stdout
    assert (repo / '.venv' / 'sentinel.txt').read_text() == 'ajeno'


def test_simultaneous_install_is_blocked_by_lock(tmp_path):
    root = tmp_path / 'instalador' / 'magenta-linux'
    root.mkdir(parents=True)
    import json
    (root / '.owner.json').write_text(json.dumps({'schema': 1, 'product': 'magenta-linux'}))
    lock = root / '.install.lock'
    # Simular otra instalación sosteniendo el lock (sobre la raíz administrada).
    import fcntl
    fd = open(lock, 'w')
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        r = _run(['--server', '--yes'], tmp=tmp_path)
        assert r.returncode != 0
        assert 'instalación en curso' in r.stdout
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        fd.close()
