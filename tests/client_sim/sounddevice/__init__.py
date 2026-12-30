"""``sounddevice`` simulado para pruebas del cliente musical (sin hardware real).

Sustituye a la biblioteca real mediante ``PYTHONPATH``. Genera bloques de entrada
sintéticos identificables (seno de frecuencia variable por bloque) a ritmo real,
llama al ``callback`` del cliente y registra, para cada bloque, el instante de
captura, el instante de reproducción y el RMS de la salida (para distinguir
silencio de audio). No usa ninguna interfaz de audio física.
"""
from __future__ import annotations

import atexit
import json
import os
import threading
import time

import numpy as np

_LOG = os.environ.get('SIM_SD_LOG', '')
_FREQ_BASE = float(os.environ.get('SIM_SD_FREQ', '440.0'))

_events: list[dict] = []
_lock = threading.Lock()


def _record(ev: dict) -> None:
    with _lock:
        _events.append(ev)


def _flush() -> None:
    if not _LOG:
        return
    with _lock:
        data = list(_events)
    try:
        with open(_LOG, 'w') as f:
            json.dump(data, f)
    except OSError:
        pass


atexit.register(_flush)


def query_devices(device=None, kind=None) -> dict:
    return {'name': 'dispositivo-simulado', 'max_input_channels': 2,
            'max_output_channels': 2}


class Stream:
    def __init__(self, samplerate: int = 48000, blocksize: int = 1920,
                 device=None, channels=(2, 2), dtype='float32', callback=None):
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.channels = channels
        self.callback = callback
        self._running = False
        self._thread: threading.Thread | None = None
        self._n = 0

    def __enter__(self) -> 'Stream':
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> bool:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3)
        _flush()
        return False

    def _loop(self) -> None:
        period = self.blocksize / self.samplerate  # 40 ms a 48 kHz / 1920
        while self._running:
            t_in = time.monotonic()
            n = self._n
            t = np.arange(self.blocksize, dtype=np.float64) / self.samplerate
            # Frecuencia identificable por bloque (misma para ambos canales).
            freq = _FREQ_BASE + (n % 8) * 20.0
            x = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            indata = np.stack([x, x], axis=1)
            outdata = np.zeros((self.blocksize, 2), np.float32)
            try:
                self.callback(indata, outdata, self.blocksize, None, None)
            except Exception:
                pass
            rms_out = float(np.sqrt(np.mean(outdata.astype(np.float64) ** 2)))
            _record({'n': n, 't_in': t_in, 't_out': time.monotonic(),
                     'freq': freq, 'rms_out': round(rms_out, 6)})
            self._n += 1
            elapsed = time.monotonic() - t_in
            time.sleep(max(0.0, period - elapsed))
