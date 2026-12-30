"""Experiencia de usuario y
concurrencia de migraciones.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_start_client_server_requires_value(tmp_path):
    """`--server` sin valor da error claro (no `unbound variable`)."""
    r = subprocess.run(
        ['bash', str(REPO / 'scripts' / 'start-client.sh'), '--server'],
        cwd=str(REPO), capture_output=True, text=True, timeout=60,
        env={**os.environ, 'MAGENTA_PYTHON': sys.executable},
    )
    assert r.returncode == 2
    assert 'requiere un valor' in r.stderr
    assert 'unbound variable' not in r.stderr


def test_audio_client_missing_sounddevice_clear_message(tmp_path):
    """Sin sounddevice/PortAudio: mensaje claro, sin traceback."""
    fake = tmp_path / 'fake'
    fake.mkdir()
    (fake / 'sounddevice.py').write_text("raise OSError('PortAudio library not found')\n")
    code = (
        "import sys; sys.path.insert(0, %r); sys.path.insert(0, %r); "
        "sys.argv = ['audio_client', '--server', 'localhost']; "
        "import client.audio_client as c; c.main()"
    ) % (str(fake), str(REPO))
    r = subprocess.run([sys.executable, '-c', code], capture_output=True,
                       text=True, cwd=str(tmp_path), timeout=60)
    assert r.returncode == 1
    assert 'PortAudio' in r.stderr or 'audio' in r.stderr
    assert 'Traceback' not in r.stderr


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


def test_migration_concurrent_rejected(tmp_path):
    """Una segunda migración se rechaza mientras la primera mantiene el lock."""
    rec = tmp_path / 'rec'
    r = _source_lib(
        tmp_path,
        f'mkdir -p "{rec}"\n'
        f'exec 9>"{rec}/.migration.lock"\n'
        'flock -n 9\n'
        '( do_migrate_data 0 ) && echo "BAD: no rechazó" || echo "GOOD: rechazó"\n',
        env_extra={'MAGENTA_RECORDINGS_DIR': str(rec)},
    )
    assert r.returncode == 0, r.stdout
    assert 'GOOD: rechazó' in r.stdout
    assert 'BAD: no rechazó' not in r.stdout


def test_start_jam_takeover_not_propagated_by_default():
    """`--takeover` solo se propaga cuando TAKEOVER=1."""
    txt = (REPO / 'scripts' / 'start-jam.sh').read_text()
    # La propagación debe ser explícita (no `${TAKEOVER:+--takeover}`, que se
    # expande también con TAKEOVER=0).
    assert '${TAKEOVER:+--takeover}' not in txt
    assert '[ "$TAKEOVER" = "1" ] && CLIENT_ARGS+=(--takeover)' in txt
