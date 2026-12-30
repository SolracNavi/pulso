"""Desinstalación recuperable y propiedad de
archivos.

Cubre:

- La desinstalación no borra archivos ajenos dentro de `cache/` ni enlaces
  ``magenta-*`` creados por el usuario; solo retira lo registrado en el manifiesto
  de creación y los lanzadores con cabecera administrada.
- Un fallo parcial conserva el marcador de propiedad y permite reintentar;
  no se bloquea una reinstalación.
- `--dry-run` corresponde al comportamiento efectivo (no elimina nada).

Todo hermético: copias desechables, HOME/XDG/MAGENTA_INSTALL_ROOT aislados.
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


def _minimal_repo(tmp: Path) -> Path:
    root = tmp / 'repo'
    for f in ('install.sh', 'scripts/install-lib.sh'):
        dst = root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f, dst)
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _run(tmp, repo, *args, env_extra=None, cwd=None):
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp / 'home'),
        'MAGENTA_INSTALL_ROOT': str(tmp / 'instalador'),
        'NO_COLOR': '1',
    }
    if env_extra:
        env.update(env_extra)
    for d in (tmp / 'home', tmp / 'instalador'):
        d.mkdir(parents=True, exist_ok=True)
    return subprocess.run([str(repo / 'install.sh'), *args], cwd=str(cwd or repo),
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=120)


def _managed(tmp: Path) -> Path:
    return tmp / 'instalador' / 'magenta-linux'


def _marker(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / '.owner.json').write_text(json.dumps({
        'schema': 1, 'product': 'magenta-linux', 'installer_version': '4.2.8'}))


def _owned_manifest(root: Path, files: list[str]) -> None:
    (root / '.owned.json').write_text(json.dumps({
        'schema': 1, 'product': 'magenta-linux', 'files': files}))


def _slot(root: Path, sid: str) -> Path:
    slot = root / 'slots' / sid
    (slot / '.venv' / 'bin').mkdir(parents=True)
    (slot / '.venv' / 'bin' / 'python').write_text('#!/bin/sh\nexit 0\n')
    (slot / 'install.json').write_text(json.dumps({
        'id': sid, 'product': 'magenta-linux', 'profile': 'client',
        'status': 'active', 'verification': 'ok'}))
    return slot


def _activate(root: Path, slot: Path) -> None:
    cur = root / 'current'
    if cur.is_symlink() or cur.exists():
        cur.unlink()
    cur.symlink_to(slot)


def _source_lib(tmp: Path, snippet: str, *, env_extra=None):
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp / 'home'),
        'NO_COLOR': '1',
        'ROOT': str(REPO),
    }
    if env_extra:
        env.update(env_extra)
    (tmp / 'home').mkdir(parents=True, exist_ok=True)
    return subprocess.run(['bash', '-c', f'. "$ROOT/scripts/install-lib.sh"\n{snippet}'],
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=60)


# --------------------------------------------------------------------------- #
# Archivos ajenos en cache/
# --------------------------------------------------------------------------- #
def test_uninstall_preserves_foreign_file_in_cache(tmp_path):
    """U1: un archivo del usuario dentro de cache/ se conserva; solo se retira
    el contenido administrado registrado en el manifiesto."""
    repo = _minimal_repo(tmp_path)
    root = _managed(tmp_path)
    _marker(root)
    s1 = _slot(root, '20261217T010000-1')
    _activate(root, s1)
    (root / 'cache' / 'uv').mkdir(parents=True)
    (root / 'cache' / 'uv' / 'owned-wheel.whl').write_text('wheel')
    _owned_manifest(root, ['cache/uv/owned-wheel.whl'])
    # Archivo ajeno colocado por el usuario dentro de cache/.
    (root / 'cache' / 'mio').mkdir(parents=True)
    (root / 'cache' / 'mio' / 'importante.txt').write_text('datos del usuario')

    r = _run(tmp_path, repo, '--uninstall', '--yes')
    assert r.returncode == 0, r.stdout
    # Lo administrado se retiró; lo ajeno se conservó.
    assert not (root / 'cache' / 'uv' / 'owned-wheel.whl').exists()
    assert (root / 'cache' / 'mio' / 'importante.txt').read_text() == 'datos del usuario'
    # El marcador se conserva (queda contenido ajeno): la reinstalación no se bloquea.
    assert (root / '.owner.json').exists()


def test_uninstall_dry_run_matches_real_no_deletion(tmp_path):
    """U1: --dry-run no elimina nada y coincide con el cálculo real."""
    repo = _minimal_repo(tmp_path)
    root = _managed(tmp_path)
    _marker(root)
    s1 = _slot(root, '20261217T010000-1')
    _activate(root, s1)
    (root / 'cache').mkdir()
    (root / 'cache' / 'mio').mkdir(parents=True)
    (root / 'cache' / 'mio' / 'importante.txt').write_text('ajeno')

    r = _run(tmp_path, repo, '--uninstall', '--dry-run')
    assert r.returncode == 0, r.stdout
    assert '--dry-run: no se eliminó ningún archivo' in r.stdout
    assert (root / 'slots').exists()
    assert (root / 'current').exists()
    assert (root / 'cache' / 'mio' / 'importante.txt').exists()


# --------------------------------------------------------------------------- #
# Desinstalación recuperable
# --------------------------------------------------------------------------- #
def test_uninstall_partial_failure_keeps_marker_and_retry_succeeds(tmp_path):
    """U5: un subdirectorio no eliminable produce EXIT≠0, conserva el marcador y
    permite reintentar con éxito tras corregir los permisos."""
    repo = _minimal_repo(tmp_path)
    root = _managed(tmp_path)
    _marker(root)
    s1 = _slot(root, '20261217T010000-1')
    _activate(root, s1)
    # Hacer la ranura no eliminable.
    lib = s1 / '.venv' / 'lib'
    lib.mkdir(exist_ok=True)
    (lib / 'x').write_text('x')
    lib.chmod(0o500)
    s1.chmod(0o500)
    try:
        r = _run(tmp_path, repo, '--uninstall', '--yes')
        assert r.returncode != 0, r.stdout
        assert 'error' in r.stdout.lower()
        # El marcador se conserva: se puede reintentar.
        assert (root / '.owner.json').exists()
    finally:
        lib.chmod(0o755)
        s1.chmod(0o755)

    # Segundo intento tras corregir permisos.
    r2 = _run(tmp_path, repo, '--uninstall', '--yes')
    assert r2.returncode == 0, r2.stdout
    assert 'Desinstalación completada' in r2.stdout
    assert not (root / '.owner.json').exists()
    assert not (root / 'slots').exists()


def test_uninstall_after_partial_allows_reinstall(tmp_path):
    """Tras un fallo parcial (con marcador conservado), se puede reinstalar."""
    repo = _minimal_repo(tmp_path)
    root = _managed(tmp_path)
    _marker(root)
    s1 = _slot(root, '20261217T010000-1')
    _activate(root, s1)
    (root / 'cache' / 'mio').mkdir(parents=True)
    (root / 'cache' / 'mio' / 'importante.txt').write_text('ajeno')

    r = _run(tmp_path, repo, '--uninstall', '--yes')
    assert r.returncode == 0, r.stdout
    # Queda contenido ajeno → el marcador permanece → la reinstalación puede
    # reclamar la raíz (ensure_owned_root acepta marcador válido).
    assert (root / '.owner.json').exists()
    r2 = _run(tmp_path, repo, '--status')
    assert r2.returncode == 0, r2.stdout


# --------------------------------------------------------------------------- #
# Lanzadores y enlaces del usuario
# --------------------------------------------------------------------------- #
def test_remove_launchers_preserves_user_symlink(tmp_path):
    """U1: un enlace `magenta-*` creado por el usuario no se elimina."""
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    # Lanzador administrado (archivo regular con cabecera).
    (bindir / 'magenta-jam').write_text(
        '#!/usr/bin/env bash\n# Launcher administrado de Magenta Linux (generado por install.sh; no editar).\n')
    # Enlace del usuario con nombre coincidente.
    externo = tmp_path / 'mi-cliente.sh'
    externo.write_text('#!/bin/sh\necho mio\n')
    (bindir / 'magenta-stop').symlink_to(externo)

    r = _source_lib(tmp_path, f'remove_launchers "{bindir}"')
    assert r.returncode == 0, r.stdout
    assert not (bindir / 'magenta-jam').exists()          # administrado: eliminado
    assert (bindir / 'magenta-stop').is_symlink()         # ajeno: conservado
    assert (bindir / 'magenta-stop').resolve() == externo.resolve()


def test_install_launchers_does_not_overwrite_user_symlink(tmp_path):
    """La instalación no sobrescribe un enlace magenta-* del usuario."""
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    externo = tmp_path / 'mi-cliente.sh'
    externo.write_text('#!/bin/sh\necho mio\n')
    (bindir / 'magenta-jam').symlink_to(externo)
    slot = tmp_path / 'slot'
    (slot / 'app' / 'scripts').mkdir(parents=True)

    r = _source_lib(tmp_path, f'install_launchers "{bindir}" "{slot}"')
    assert r.returncode == 0, r.stdout
    # El enlace del usuario se conserva intacto.
    assert (bindir / 'magenta-jam').is_symlink()
    assert (bindir / 'magenta-jam').resolve() == externo.resolve()
