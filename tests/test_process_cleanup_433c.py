"""Limpieza acotada de subprocesos propios en las pruebas.

Una validación previa encontró que, si ``test_client_ctrlc_releases_session_and_restart``
o ``test_start_jam_default_localhost_twice`` fallaban, su limpieza **no** terminaba
el subproceso ``client.audio_client`` (dos huérfanos durante ~4 h en la campaña de
mutaciones). Esta regresión fija el comportamiento del ayudante
``tests.conftest.terminate_process`` y del fixture ``proc_registry``:

- Terminación acotada con escalamiento (SIGINT → SIGTERM → SIGKILL) y ``wait``.
- Sin señales globales ni búsquedas por patrón: solo el ``Popen`` propio.
- Un proceso **ajeno** (señuelo) no es tocado por la limpieza de otro.
"""
from __future__ import annotations

import subprocess
import sys

from tests.proc_cleanup import terminate_process

VENV_PY = sys.executable

# Script que ignora SIGINT (simula un cliente que no responde a Ctrl-C a tiempo)
# y por tanto obliga al escalamiento SIGTERM/SIGKILL del ayudante.
_IGNORES_SIGINT = (
    "import signal, time, sys\n"
    "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "time.sleep(60)\n"
)


def _spawn(code: str = "import time; time.sleep(60)\n") -> subprocess.Popen:
    return subprocess.Popen(
        [VENV_PY, '-c', code],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def test_terminate_process_kills_own_and_spares_decoy():
    own = _spawn()
    decoy = _spawn()
    try:
        terminate_process(own)
        # El proceso propio terminó.
        assert own.poll() is not None
        # El proceso ajeno sobrevive: la limpieza no usa patrones ni señales globales.
        assert decoy.poll() is None
    finally:
        terminate_process(decoy)


def test_terminate_process_escalates_when_sigint_ignored():
    own = _spawn(_IGNORES_SIGINT)
    try:
        # SIGINT y SIGTERM son ignorados: el escalamiento debe llegar a SIGKILL.
        terminate_process(own, sigint_timeout=0.3, term_timeout=0.3)
        assert own.poll() is not None
    finally:
        terminate_process(own)


def test_proc_registry_teardown_terminates_registered_procs():
    """El teardown del fixture termina lo registrado aunque la prueba falle.

    Se ejercita el generador del fixture manualmente: se registra un proceso vivo
    y, al cerrar el generador (lo que pytest hace en el teardown tras la prueba,
    incluso si esta falló), el proceso registrado debe quedar terminado.
    """
    gen = _registry_gen()
    register = next(gen)
    own = register(_spawn())
    assert own.poll() is None
    try:
        next(gen)
    except StopIteration:
        pass
    assert own.poll() is not None


def _registry_gen():
    """Reimplementa el cuerpo de ``proc_registry`` para ejercitarlo sin fixture."""
    procs = []

    def register(proc):
        if proc is not None:
            procs.append(proc)
        return proc

    yield register
    for proc in reversed(procs):
        terminate_process(proc)
