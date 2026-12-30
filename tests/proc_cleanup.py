"""Ayudantes de limpieza de subprocesos propios.

Viven en un módulo aparte (no en ``conftest.py``) para poder importarse sin
re-ejecutar el ``conftest`` de pytest: importar ``tests.conftest`` como módulo
crearía un segundo directorio temporal de sesión y reescribiría las variables
``MAGENTA_*``, rompiendo el aislamiento de la suite.
"""
from __future__ import annotations

import signal
import subprocess


def terminate_process(proc: subprocess.Popen,
                      sigint_timeout: float = 10.0,
                      term_timeout: float = 5.0) -> int | None:
    """Termina un subproceso propio de forma acotada, sin señales globales.

    Solo actúa sobre el objeto ``Popen`` recibido (nunca ``pgrep``/``pkill`` ni
    patrones de proceso). Escala en orden: SIGINT (Ctrl-C, la señal que espera el
    cliente musical), SIGTERM y, como último recurso, SIGKILL. Devuelve el código
    de salida si el proceso terminó, o ``None`` si no pudo confirmarse la salida.
    """
    if proc is None or proc.poll() is not None:
        return proc.poll() if proc is not None else None
    for sig, timeout in ((signal.SIGINT, sigint_timeout),
                         (signal.SIGTERM, term_timeout),
                         (signal.SIGKILL, term_timeout)):
        try:
            proc.send_signal(sig)
        except (ProcessLookupError, OSError):
            break
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
    return None
