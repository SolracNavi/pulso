"""Aislamiento de procesos.

Verifica que ninguna operación de parada (`stop-jam.sh`/`stop.sh`) ni la suite
puedan terminar un proceso ajeno. La parada actúa únicamente sobre el proceso
registrado por la misma instalación (archivo PID + ``starttime`` + módulo), sin
patrones globales. Todo en directorios temporales con ``XDG_RUNTIME_DIR``,
``HOME`` y ``MAGENTA_INSTALL_ROOT`` aislados; ningún proceso del anfitrión es
visible ni afectable.

Escenarios cubiertos:
1. Dos clientes de instalaciones independientes.
2. Proceso señuelo con nombre coincidente (no registrado).
3. PID inexistente.
4. Registro obsoleto (``starttime`` no coincide).
5. Registro inválido.
6. Proceso previamente finalizado.
7. Parada repetida.
8. Ejecución de pruebas mientras existe un señuelo (regresión de `97`).
9. Ejecución simultánea de pruebas aisladas (sin colisión de registros).
10. Ausencia de terminación de procesos ajenos.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIB = REPO / 'scripts' / 'lib-process.sh'
STOP_JAM = REPO / 'scripts' / 'stop-jam.sh'
STOP = REPO / 'scripts' / 'stop.sh'


def _env(tmp: Path, *, install_root: str, runtime_dir: str) -> dict:
    home = tmp / 'home'
    home.mkdir(parents=True, exist_ok=True)
    return {
        'PATH': '/usr/bin:/bin',
        'HOME': str(home),
        'MAGENTA_INSTALL_ROOT': install_root,
        'XDG_RUNTIME_DIR': runtime_dir,
        'XDG_DATA_HOME': str(tmp / 'xdg'),
        'NO_COLOR': '1',
        # stop-jam.sh resuelve su intérprete vía resolve-python.sh; en una copia
        # limpia (git archive) no hay .venv, así que se fija el intérprete real.
        'MAGENTA_PYTHON': sys.executable,
    }


def _bash(tmp: Path, script: str, *, install_root: str, runtime_dir: str,
          env_extra=None, timeout: int = 90) -> subprocess.CompletedProcess:
    env = _env(tmp, install_root=install_root, runtime_dir=runtime_dir)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(['bash', '-c', script], env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout)


def _alive(pid: int) -> bool:
    """Vivo y NO zombi.

    ``os.kill(pid, 0)`` devuelve éxito para un **zombi** (hijo no recogido por el
    padre), lo que daba por «vivo» un señuelo que en realidad ya murió (p. ej. si
    un ``pkill`` global lo terminó). Se lee el estado de ``/proc/<pid>/stat`` para
    distinguirlo.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except OSError:
        return False
    # campo 3 de /proc/<pid>/stat = estado ('R'/'S'/'D'/'Z'/…); 'Z' es zombi.
    state = stat.rsplit(')', 1)[1].split()[0]
    return state != 'Z'


# --------------------------------------------------------------------------- #
# Unitarias sobre lib-process.sh (registro/parada confinada)
# --------------------------------------------------------------------------- #
def test_stop_only_own_install_among_two_independent(tmp_path):
    """Escenario 1: parar la instalación A no toca el cliente de la B."""
    a = tmp_path / 'instA'
    b = tmp_path / 'instB'
    run = tmp_path / 'run'
    run.mkdir()
    script = f'''
set -u
. "{LIB}"
bash -c 'exec -a "python -m client.audio_client --server a" sleep 60' &
A=$!
bash -c 'exec -a "python -m client.audio_client --server b" sleep 60' &
B=$!
sleep 0.3
export MAGENTA_INSTALL_ROOT="{a}"
process_register client client.audio_client "$A"
export MAGENTA_INSTALL_ROOT="{b}"
process_register client client.audio_client "$B"
export MAGENTA_INSTALL_ROOT="{a}"
process_stop_registered client client.audio_client
sleep 0.3
kill -0 "$A" 2>/dev/null && echo "A_ALIVE" || echo "A_STOPPED"
kill -0 "$B" 2>/dev/null && echo "B_ALIVE" || echo "B_STOPPED"
kill "$B" 2>/dev/null || true; kill "$A" 2>/dev/null || true
'''
    r = _bash(tmp_path, script, install_root=str(a), runtime_dir=str(run))
    assert r.returncode == 0, r.stdout
    assert 'A_STOPPED' in r.stdout
    assert 'B_ALIVE' in r.stdout


def test_unregistered_decoy_with_matching_name_survives(tmp_path):
    """Escenario 2: señuelo con argv coincidente, sin registro, no se detiene."""
    a = tmp_path / 'instA'
    run = tmp_path / 'run'
    run.mkdir()
    script = f'''
set -u
. "{LIB}"
bash -c 'exec -a "python -m client.audio_client --server señuelo" sleep 60' &
D=$!
sleep 0.3
process_stop_registered client client.audio_client && echo "STOPPED" || echo "NOTHING"
sleep 0.3
kill -0 "$D" 2>/dev/null && echo "DECOY_ALIVE" || echo "DECOY_DEAD"
kill "$D" 2>/dev/null
'''
    r = _bash(tmp_path, script, install_root=str(a), runtime_dir=str(run))
    assert r.returncode == 0, r.stdout
    assert 'NOTHING' in r.stdout
    assert 'DECOY_ALIVE' in r.stdout


def test_nonexistent_pid_is_ignored(tmp_path):
    """Escenario 3: un PID inexistente no produce ninguna señal."""
    a = tmp_path / 'instA'
    run = tmp_path / 'run'
    run.mkdir()
    script = f'''
set -u
. "{LIB}"
pidf="$(process_pidfile client)"
mkdir -p "$(process_runtime_dir)"
printf '999999\\n0\\nclient.audio_client\\n' > "$pidf"
[ -z "$(process_registered_pid client client.audio_client)" ] && echo "IGNORED" || echo "BAD"
'''
    r = _bash(tmp_path, script, install_root=str(a), runtime_dir=str(run))
    assert r.returncode == 0, r.stdout
    assert 'IGNORED' in r.stdout


def test_stale_registration_starttime_mismatch_is_not_stopped(tmp_path):
    """Escenario 4: registro obsoleto (starttime no coincide) no se detiene."""
    a = tmp_path / 'instA'
    run = tmp_path / 'run'
    run.mkdir()
    script = f'''
set -u
. "{LIB}"
bash -c 'exec -a "python -m client.audio_client --server x" sleep 60' &
D=$!
sleep 0.3
pidf="$(process_pidfile client)"
mkdir -p "$(process_runtime_dir)"
printf '%s\\n0\\nclient.audio_client\\n' "$D" > "$pidf"
process_stop_registered client client.audio_client && echo "STOPPED" || echo "NOTHING"
sleep 0.3
kill -0 "$D" 2>/dev/null && echo "DECOY_ALIVE" || echo "DECOY_DEAD"
kill "$D" 2>/dev/null
'''
    r = _bash(tmp_path, script, install_root=str(a), runtime_dir=str(run))
    assert r.returncode == 0, r.stdout
    assert 'DECOY_ALIVE' in r.stdout


def test_invalid_registration_file_is_ignored(tmp_path):
    """Escenario 5: registro inválido no produce ninguna parada."""
    a = tmp_path / 'instA'
    run = tmp_path / 'run'
    run.mkdir()
    script = f'''
set -u
. "{LIB}"
pidf="$(process_pidfile client)"
mkdir -p "$(process_runtime_dir)"
printf 'no-un-pid\\n' > "$pidf"
process_stop_registered client client.audio_client && echo "STOPPED" || echo "NOTHING"
'''
    r = _bash(tmp_path, script, install_root=str(a), runtime_dir=str(run))
    assert r.returncode == 0, r.stdout
    assert 'NOTHING' in r.stdout


def test_previously_finished_process_is_not_signalled(tmp_path):
    """Escenario 6: proceso ya finalizado → se limpia el registro, sin señal."""
    a = tmp_path / 'instA'
    run = tmp_path / 'run'
    run.mkdir()
    script = f'''
set -u
. "{LIB}"
bash -c 'exec -a "python -m client.audio_client --server x" sleep 1' &
D=$!
sleep 0.3
process_register client client.audio_client "$D"
kill "$D" 2>/dev/null; wait "$D" 2>/dev/null
sleep 0.2
process_stop_registered client client.audio_client && echo "STOPPED" || echo "NOTHING"
[ -f "$(process_pidfile client)" ] && echo "PIDFILE_REMAINS" || echo "PIDFILE_CLEANED"
'''
    r = _bash(tmp_path, script, install_root=str(a), runtime_dir=str(run))
    assert r.returncode == 0, r.stdout
    assert 'NOTHING' in r.stdout
    assert 'PIDFILE_CLEANED' in r.stdout


def test_repeated_stop_is_safe(tmp_path):
    """Escenario 7: una segunda parada no afecta a nada."""
    a = tmp_path / 'instA'
    run = tmp_path / 'run'
    run.mkdir()
    script = f'''
set -u
. "{LIB}"
bash -c 'exec -a "python -m client.audio_client --server x" sleep 60' &
D=$!
sleep 0.3
process_register client client.audio_client "$D"
process_stop_registered client client.audio_client && echo "FIRST_OK"
process_stop_registered client client.audio_client && echo "SECOND_STOPPED" || echo "SECOND_NOTHING"
kill "$D" 2>/dev/null || true
'''
    r = _bash(tmp_path, script, install_root=str(a), runtime_dir=str(run))
    assert r.returncode == 0, r.stdout
    assert 'FIRST_OK' in r.stdout
    assert 'SECOND_NOTHING' in r.stdout


# --------------------------------------------------------------------------- #
# Punto de entrada real: stop-jam.sh / stop.sh nunca tocan procesos ajenos
# --------------------------------------------------------------------------- #
def _spawn_decoy(marker: str, env: dict) -> subprocess.Popen:
    return subprocess.Popen(
        ['bash', '-c', f'exec -a "{marker}" sleep 60'],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def test_stop_jam_preserves_unregistered_decoy(tmp_path):
    """Escenario 8 (regresión de `97_suite_mata_procesos`): ejecutar
    `stop-jam.sh` con un señuelo `client.audio_client` vivo NO lo mata."""
    a = tmp_path / 'instA'
    run = tmp_path / 'run'
    run.mkdir()
    env = _env(tmp_path, install_root=str(a), runtime_dir=str(run))
    decoy = _spawn_decoy('python -m client.audio_client --server señuelo', env)
    time.sleep(0.4)
    try:
        # Sin servidor HTTP: la parada local ocurre antes de fallar por la
        # credencial; lo que nos importa es que el señuelo siga vivo.
        r = subprocess.run(
            ['bash', str(STOP_JAM), '--server', '127.0.0.1', '--http-port', '1'],
            env=env, capture_output=True, text=True, timeout=30, cwd=str(REPO),
        )
        assert 'cliente local administrado' in (r.stdout + r.stderr) or 'credencial' in r.stderr
        assert _alive(decoy.pid), 'stop-jam.sh mató un proceso ajeno'
    finally:
        if _alive(decoy.pid):
            decoy.kill()
        decoy.wait(timeout=5)


def test_stop_preserves_foreign_processes(tmp_path):
    """Escenario 10 (regresión de `71_stop_patron`): `stop.sh` no mata el
    servidor de otra copia, el cliente administrado ni una descarga."""
    a = tmp_path / 'instA'
    run = tmp_path / 'run'
    run.mkdir()
    env = _env(tmp_path, install_root=str(a), runtime_dir=str(run))
    decoys = [
        _spawn_decoy('/otra/copia/magenta-linux/.venv/bin/python -m server.app', env),
        _spawn_decoy(f'{a}/magenta-linux/current/.venv/bin/python -m client.audio_client --server x', env),
        _spawn_decoy(f'{a}/magenta-linux/current/.venv/bin/python -m model_management.cli download mrt3_base', env),
    ]
    time.sleep(0.4)
    try:
        r = subprocess.run(['bash', str(STOP)], env=env, capture_output=True,
                           text=True, timeout=30, cwd=str(REPO))
        assert r.returncode == 0, r.stdout
        assert 'ningún proceso ajeno fue tocado' in r.stdout
        for d in decoys:
            assert _alive(d.pid), 'stop.sh mató un proceso ajeno'
    finally:
        for d in decoys:
            if _alive(d.pid):
                d.kill()
        for d in decoys:
            d.wait(timeout=5)


def test_simultaneous_isolated_registrations_do_not_collide(tmp_path):
    """Escenario 9: dos instalaciones registran/paran a la vez sin colisionar."""
    a = tmp_path / 'instA'
    b = tmp_path / 'instB'
    run = tmp_path / 'run'
    run.mkdir()
    script = f'''
set -u
. "{LIB}"
bash -c 'exec -a "python -m client.audio_client --server a" sleep 60' &
A=$!
bash -c 'exec -a "python -m client.audio_client --server b" sleep 60' &
B=$!
sleep 0.3
export MAGENTA_INSTALL_ROOT="{a}"; process_register client client.audio_client "$A"
export MAGENTA_INSTALL_ROOT="{b}"; process_register client client.audio_client "$B"
# paradas simultáneas (cada una sobre su propia instalación)
( export MAGENTA_INSTALL_ROOT="{a}"; process_stop_registered client client.audio_client ) &
( export MAGENTA_INSTALL_ROOT="{b}"; process_stop_registered client client.audio_client ) &
wait
sleep 0.3
kill -0 "$A" 2>/dev/null && echo "A_ALIVE" || echo "A_STOPPED"
kill -0 "$B" 2>/dev/null && echo "B_ALIVE" || echo "B_STOPPED"
kill "$A" "$B" 2>/dev/null || true
'''
    r = _bash(tmp_path, script, install_root=str(a), runtime_dir=str(run))
    assert r.returncode == 0, r.stdout
    assert 'A_STOPPED' in r.stdout
    assert 'B_STOPPED' in r.stdout
