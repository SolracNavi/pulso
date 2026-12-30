"""Pruebas del instalador multiperfil.

Cubren el análisis de argumentos (perfiles CLIENT/SERVER/FULL, acciones y
rechazo de combinaciones contradictorias), las comprobaciones previas por
perfil, `--dry-run`, `--status`, `--rollback` y la configuración inicial del
cliente. Son pruebas herméticas: usan directorios temporales, repositorios
mínimos y ranuras falsas, sin descargas ni instalaciones reales (estas se
validan aparte).
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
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


def _minimal_repo(tmp: Path, *, with_engine: bool = True) -> Path:
    """Copia los archivos de instalación necesarios a un directorio temporal.

    El perfil CLIENT usa el lockfile derivado (configs/requirements-client.txt)
    y no necesita pyproject.toml/uv.lock ni el motor.
    """
    root = tmp / 'repo'
    if with_engine:
        files = ['install.sh', 'scripts/install-lib.sh', 'pyproject.toml', 'uv.lock',
                 'scripts/prepare-engine.sh', 'configs/engine-manifest.toml']
    else:
        files = ['install.sh', 'scripts/install-lib.sh', 'configs/requirements-client.txt']
    for f in files:
        src, dst = REPO / f, root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    if with_engine:
        shutil.copytree(REPO / 'patches', root / 'patches')
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _managed(tmp: Path) -> Path:
    """Raíz administrada (subdirectorio dedicado) usada por el instalador."""
    return tmp / 'instalador' / 'magenta-linux'


def _write_owner_marker(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / '.owner.json').write_text(json.dumps({
        'schema': 1,
        'product': 'magenta-linux',
        'installer_version': '4.2.8',
    }))


def _fake_slot(root: Path, sid: str, profile: str) -> Path:
    """Crea una ranura administrada falsa (metadatos + intérprete stub)."""
    slot = root / 'slots' / sid
    bin_dir = slot / '.venv' / 'bin'
    bin_dir.mkdir(parents=True)
    py = bin_dir / 'python'
    py.write_text('#!/bin/sh\nexit 0\n')
    py.chmod(0o755)
    (slot / 'install.json').write_text(json.dumps({
        'product': 'magenta-linux',
        'id': sid,
        'profile': profile,
        'status': 'active',
        'verification': 'ok',
        'python': '3.12.9',
        'uv_version': '0.6.6',
        'installer_version': '4.2.8',
        'lockfile_sha256': 'deadbeef',
        'engine_revision': '2adbefaa4d312f8f795deb201d239560e58370eb',
        'engine_version': '3.0.0',
        'installed_at': '2026-12-17T00:00:00+00:00',
        'project_revision': 'test',
    }))
    return slot


def _activate(root: Path, slot: Path) -> None:
    cur = root / 'current'
    if cur.is_symlink() or cur.exists():
        cur.unlink()
    cur.symlink_to(slot)


def _fake_incomplete_slot(root: Path, sid: str, profile: str) -> Path:
    """Ranura incompleta (fallo de ``uv sync``): metadatos ``preparing`` + esqueleto
    de ``.venv/bin/python`` (uv crea el venv antes de fallar)."""
    slot = root / 'slots' / sid
    bin_dir = slot / '.venv' / 'bin'
    bin_dir.mkdir(parents=True)
    py = bin_dir / 'python'
    py.write_text('#!/bin/sh\nexit 0\n')
    py.chmod(0o755)
    (slot / 'install.json').write_text(json.dumps({
        'product': 'magenta-linux',
        'id': sid,
        'profile': profile,
        'status': 'preparing',
        'verification': 'pending',
        'python': '3.12.9',
        'uv_version': '0.6.6',
        'installer_version': '4.2.8',
        'lockfile_sha256': 'deadbeef',
        'engine_revision': '2adbefaa4d312f8f795deb201d239560e58370eb',
        'engine_version': '3.0.0',
        'installed_at': '2026-12-17T00:00:00+00:00',
        'project_revision': 'test',
    }))
    return slot


# --------------------------------------------------------------------------- #
# Perfiles y argumentos
# --------------------------------------------------------------------------- #

def test_client_and_full_dry_run_report_plan(tmp_path):
    for prof in ('client', 'full'):
        r = _run([f'--{prof}', '--dry-run'], tmp=tmp_path)
        assert r.returncode == 0, r.stdout
        assert f'Perfil:   {prof}' in r.stdout
        assert 'Plan de instalación' in r.stdout
        assert not list((tmp_path / 'instalador').glob('slots/*'))


def test_client_does_not_require_engine(tmp_path):
    repo = _minimal_repo(tmp_path, with_engine=False)
    r = _run(['--client', '--dry-run'], cwd=repo, tmp=tmp_path, install=repo / 'install.sh')
    assert r.returncode == 0, r.stdout
    assert 'no se instala (perfil CLIENT ligero' in r.stdout


def test_server_requires_engine_manifest(tmp_path):
    # Repo de servidor con lockfile pero SIN el manifiesto del motor.
    repo = tmp_path / 'repo'
    for f in ('install.sh', 'scripts/install-lib.sh', 'pyproject.toml', 'uv.lock'):
        src, dst = REPO / f, repo / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    repo.joinpath('install.sh').chmod(repo.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    r = _run(['--server', '--dry-run'], cwd=repo, tmp=tmp_path, install=repo / 'install.sh')
    assert r.returncode != 0
    assert 'engine-manifest.toml' in r.stdout


def test_two_profiles_rejected(tmp_path):
    r = _run(['--server', '--client'], tmp=tmp_path)
    assert r.returncode == 2
    assert 'solo se admite un perfil' in r.stdout


def test_dry_run_with_action_rejected(tmp_path):
    for extra in ('--verify', '--repair', '--status', '--rollback'):
        r = _run(['--server', '--dry-run', extra], tmp=tmp_path)
        assert r.returncode == 2, extra


def test_rollback_with_profile_rejected(tmp_path):
    r = _run(['--server', '--rollback'], tmp=tmp_path)
    assert r.returncode == 2
    assert 'no se combina con un perfil' in r.stdout


def test_repair_without_profile_rejected(tmp_path):
    r = _run(['--repair'], tmp=tmp_path)
    assert r.returncode == 2
    assert 'requiere un perfil' in r.stdout


def test_no_args_noninteractive_prints_help(tmp_path):
    r = _run([], tmp=tmp_path)
    assert r.returncode == 0
    assert 'instalador multiperfil' in r.stdout


def test_no_color(tmp_path):
    r = _run(['--client', '--dry-run'], tmp=tmp_path, env_extra={'NO_COLOR': '1'})
    assert '\x1b[' not in r.stdout


# --------------------------------------------------------------------------- #
# Estado, verificación y rollback sobre ranuras falsas
# --------------------------------------------------------------------------- #

def test_status_empty(tmp_path):
    r = _run(['--status'], tmp=tmp_path)
    assert r.returncode == 0
    assert 'No hay instalación administrada activa' in r.stdout


def test_verify_empty(tmp_path):
    r = _run(['--verify'], tmp=tmp_path)
    assert r.returncode != 0
    assert 'no hay instalación administrada que verificar' in r.stdout


def test_rollback_empty(tmp_path):
    r = _run(['--rollback'], tmp=tmp_path)
    assert r.returncode != 0
    assert 'no hay instalación activa que restaurar' in r.stdout


def test_status_reports_profile_and_slots(tmp_path):
    root = _managed(tmp_path)
    s1 = _fake_slot(root, '20261217T010000-1', 'server')
    _activate(root, s1)
    r = _run(['--status'], tmp=tmp_path)
    assert r.returncode == 0
    assert 'Perfil:        server' in r.stdout
    assert 'Ranura:        20261217T010000-1' in r.stdout
    assert 'activa' in r.stdout


def test_verify_with_profile_mismatch(tmp_path):
    root = _managed(tmp_path)
    s1 = _fake_slot(root, '20261217T010000-1', 'client')
    _activate(root, s1)
    r = _run(['--server', '--verify'], tmp=tmp_path)
    assert r.returncode != 0
    assert 'es de perfil client, no server' in r.stdout


def test_rollback_restores_previous_slot(tmp_path):
    root = _managed(tmp_path)
    s1 = _fake_slot(root, '20261217T010000-1', 'server')
    s2 = _fake_slot(root, '20261217T010500-2', 'server')
    _activate(root, s2)  # activa: la más reciente
    r = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r.returncode == 0, r.stdout
    assert 'Restaurada la versión' in r.stdout
    cur = os.path.realpath(root / 'current')
    assert cur == os.path.realpath(s1)


def test_rollback_skips_incomplete_slot(tmp_path):
    """Regresión: una ranura incompleta (``preparing`` con esqueleto de .venv)
    no debe contarse como válida para rollback; se restaura la activa anterior."""
    root = _managed(tmp_path)
    s1 = _fake_slot(root, '20261217T010000-1', 'server')
    bad = _fake_incomplete_slot(root, '20261217T010400-3', 'server')
    s2 = _fake_slot(root, '20261217T010500-2', 'server')
    _activate(root, s2)
    r = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r.returncode == 0, r.stdout
    assert 'Restaurada la versión' in r.stdout
    cur = os.path.realpath(root / 'current')
    assert cur == os.path.realpath(s1)
    assert os.path.realpath(root / 'current') != os.path.realpath(bad)


def test_status_flags_incomplete_slot(tmp_path):
    """Regresión: ``--status`` identifica una ranura ``preparing`` como
    incompleta (antes la esquivaba por tener esqueleto de .venv)."""
    root = _managed(tmp_path)
    s1 = _fake_slot(root, '20261217T010000-1', 'server')
    _fake_incomplete_slot(root, '20261217T010400-3', 'server')
    _activate(root, s1)
    r = _run(['--status'], tmp=tmp_path)
    assert r.returncode == 0, r.stdout
    assert 'incompleta' in r.stdout


def test_uninstall_dry_run_preserves_and_real_removes(tmp_path):
    """``--uninstall --dry-run`` no elimina; ``--uninstall --yes`` elimina solo lo
    administrado (ranuras/current/tools/tmp/caché)."""
    root = _managed(tmp_path)
    _write_owner_marker(root)
    s1 = _fake_slot(root, '20261217T010000-1', 'server')
    _activate(root, s1)
    (root / 'tools').mkdir()
    (root / 'tmp').mkdir()
    (root / 'cache').mkdir()
    (root / '.install.lock').write_text('')
    # Propiedad de grano fino: como en una instalación real, el instalador
    # registra el contenido administrado en el manifiesto .owned.json.
    (root / 'tools' / 'uv').write_text('uv-binario')
    (root / '.owned.json').write_text(
        json.dumps({'schema': 1, 'product': 'magenta-linux', 'files': ['tools/uv']}))
    # dry-run
    r = _run(['--uninstall', '--dry-run'], tmp=tmp_path)
    assert r.returncode == 0, r.stdout
    assert '--dry-run: no se eliminó ningún archivo' in r.stdout
    assert (root / 'slots').exists() and (root / 'current').exists()
    # real
    r = _run(['--uninstall', '--yes'], tmp=tmp_path)
    assert r.returncode == 0, r.stdout
    assert 'Desinstalación completada' in r.stdout
    assert not (root / 'slots').exists()
    assert not (root / 'current').exists()
    assert not (root / 'tools').exists()
    assert not (root / 'tmp').exists()
    assert not (root / 'cache').exists()


# --------------------------------------------------------------------------- #
# Configuración inicial del cliente y transiciones (vía instalador-lib)
# --------------------------------------------------------------------------- #

def _source_lib(tmp: Path, snippet: str, *, env_extra=None) -> subprocess.CompletedProcess:
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp / 'home'),
        'XDG_CONFIG_HOME': str(tmp / 'config'),
        'NO_COLOR': '1',
        'ROOT': str(REPO),
    }
    if env_extra:
        env.update(env_extra)
    (tmp / 'home').mkdir(parents=True, exist_ok=True)
    (tmp / 'config').mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        ['bash', '-c', f'. "$ROOT/scripts/install-lib.sh"\n{snippet}'],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
    )


def test_ensure_client_config_writes_template(tmp_path):
    r = _source_lib(tmp_path, 'ensure_client_config')
    assert r.returncode == 0, r.stdout
    cfg = tmp_path / 'config' / 'magenta-linux' / 'client.toml'
    assert cfg.exists()
    content = cfg.read_text()
    assert 'server = "localhost"' in content and 'port = 7861' in content


def test_ensure_client_config_is_idempotent(tmp_path):
    cfg = tmp_path / 'config' / 'magenta-linux' / 'client.toml'
    cfg.parent.mkdir(parents=True)
    cfg.write_text('# personalizado\n')
    r = _source_lib(tmp_path, 'ensure_client_config')
    assert r.returncode == 0
    assert cfg.read_text() == '# personalizado\n'
    assert 'no se modifica' in r.stdout


def test_describe_transition_messages(tmp_path):
    r = _source_lib(tmp_path, 'describe_transition client full; describe_transition server client')
    assert r.returncode == 0
    assert 'client -> full' in r.stdout and 'server -> client' in r.stdout
    assert 'conserva' in r.stdout
