"""Migración segura de datos heredados.

Herméticas: copias desechables, HOME/XDG aislados y archivos sintéticos con
inventario SHA-256. La migración conserva el origen, no sobrescribe destinos
distintos, es idempotente y funciona en `--dry-run`.
"""
from __future__ import annotations

import hashlib
import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _minimal_repo(tmp_path: Path) -> Path:
    root = tmp_path / 'repo'
    (root / 'scripts').mkdir(parents=True)
    for f in ('install.sh', 'scripts/install-lib.sh'):
        import shutil
        dst = root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f, dst)
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _run(tmp_path, repo, *args, recordings=None):
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp_path / 'home'),
        'NO_COLOR': '1',
    }
    if recordings is not None:
        env['MAGENTA_RECORDINGS_DIR'] = str(recordings)
    else:
        env['XDG_DATA_HOME'] = str(tmp_path / 'xdg')
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    return subprocess.run([str(repo / 'install.sh'), *args], cwd=str(repo),
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=120)


def test_migration_status_and_dry_run(tmp_path):
    repo = _minimal_repo(tmp_path)
    (repo / 'recordings' / 'projects').mkdir(parents=True)
    (repo / 'recordings' / 'projects' / 'p.json').write_text('{"id":"aa11"}')
    dest = tmp_path / 'dest'
    r = _run(tmp_path, repo, '--migration-status', recordings=dest)
    assert r.returncode == 0, r.stdout
    assert '1 archivo(s)' in r.stdout

    r2 = _run(tmp_path, repo, '--migrate-data', '--dry-run', recordings=dest)
    assert r2.returncode == 0, r2.stdout
    assert '[dry-run]' in r2.stdout
    assert not (dest / 'projects' / 'p.json').exists()


def test_migration_copies_preserves_origin_and_idempotent(tmp_path):
    repo = _minimal_repo(tmp_path)
    (repo / 'recordings' / 'projects').mkdir(parents=True)
    src_file = repo / 'recordings' / 'projects' / 'p.json'
    src_file.write_text('{"id":"aa11","data":"sintetico"}')
    src_hash = _sha(src_file)
    dest = tmp_path / 'dest'

    r = _run(tmp_path, repo, '--migrate-data', recordings=dest)
    assert r.returncode == 0, r.stdout
    assert 'Migración completada' in r.stdout
    # Origen conservado intacto.
    assert src_file.exists() and _sha(src_file) == src_hash
    # Destino copiado con el mismo contenido.
    dst_file = dest / 'projects' / 'p.json'
    assert dst_file.exists() and _sha(dst_file) == src_hash

    # Idempotente: segunda migración no copia de nuevo (omite).
    r2 = _run(tmp_path, repo, '--migrate-data', recordings=dest)
    assert r2.returncode == 0, r2.stdout
    assert 'Nada que migrar' in r2.stdout or 'Omitidos' in r2.stdout


def test_migration_does_not_overwrite_conflicting_destination(tmp_path):
    repo = _minimal_repo(tmp_path)
    (repo / 'recordings' / 'projects').mkdir(parents=True)
    (repo / 'recordings' / 'projects' / 'p.json').write_text('{"version":"origen"}')
    dest = tmp_path / 'dest'
    (dest / 'projects').mkdir(parents=True)
    (dest / 'projects' / 'p.json').write_text('{"version":"distinto"}')
    before = _sha(dest / 'projects' / 'p.json')

    r = _run(tmp_path, repo, '--migrate-data', recordings=dest)
    assert r.returncode == 1
    # El destino distinto NO se sobrescribe.
    assert _sha(dest / 'projects' / 'p.json') == before
    assert 'conflictos: 1' in r.stdout
    assert '[conflicto]' in r.stdout
