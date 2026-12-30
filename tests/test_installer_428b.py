"""Integridad del instalador.

Cubre la verificación SHA-256 de uv, el bloqueo de concurrencia y la
comprobación de espacio del instalador, ejercitando las funciones reales con herramientas simuladas.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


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


def test_installer_uv_sha256_verified(tmp_path):
    """Un tarball de uv con hash incorrecto aborta (mutante 'sin verificación SHA-256')."""
    binpath = tmp_path / 'bin'
    binpath.mkdir(parents=True)
    curl = binpath / 'curl'
    curl.write_text('#!/usr/bin/env bash\nprintf "fake-tarball" > "$6"\n')
    curl.chmod(0o755)
    tar = binpath / 'tar'
    tar.write_text('#!/usr/bin/env bash\nexit 0\n')
    tar.chmod(0o755)
    r = _source_lib(
        tmp_path,
        'UV_X86_64_SHA256="incorrect-hash" download_uv "$HOME/uv"',
        env_extra={'PATH': f'{binpath}:/usr/bin:/bin',
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')},
    )
    assert r.returncode == 1
    assert 'verificación de integridad de uv fallida' in r.stdout


def test_installer_concurrency_lock_detected(tmp_path):
    """Dos instalaciones simultáneas no se superponen (mutante 'sin bloqueo')."""
    r = _source_lib(
        tmp_path,
        'ensure_owned_root\n'
        'acquire_lock\n'
        '( acquire_lock ) && echo "BAD: sin bloqueo" || echo "GOOD: bloqueo detectado"\n',
        env_extra={'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')},
    )
    assert r.returncode == 0
    assert 'GOOD: bloqueo detectado' in r.stdout


def test_installer_space_check_detected(tmp_path):
    """Espacio insuficiente en preflight aborta (mutante 'sin comprobación de espacio')."""
    binpath = tmp_path / 'bin'
    binpath.mkdir(parents=True)
    df = binpath / 'df'
    df.write_text('#!/usr/bin/env bash\necho 100\n')
    df.chmod(0o755)
    r = _source_lib(
        tmp_path,
        '( preflight server ) && echo "BAD: sin espacio" || echo "GOOD: espacio detectado"\n',
        env_extra={'PATH': f'{binpath}:/usr/bin:/bin',
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')},
    )
    assert r.returncode == 0
    assert 'GOOD: espacio detectado' in r.stdout
