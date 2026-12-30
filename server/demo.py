"""Modo demostración sin hardware musical.

Reproduce un WAV como "instrumento virtual" siguiendo el reloj real de audio
(40 ms/trama, sin adelantar muestras futuras), lo procesa por el MISMO pipeline
de sesión y graba el acompañamiento generado. Permite probar todo el sistema sin
un instrumento conectado.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from inference.alignment import align_offline_output, alignment_metadata
from inference.engine import FRAME_SAMPLES, SAMPLE_RATE


class DemoPlayer:
    def __init__(self, manager, out_dir: Path):
        self.manager = manager
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.state: dict = {'status': 'idle', 'progress': 0.0, 'frames': 0,
                            'total': 0, 'elapsed': 0.0, 'output': None, 'error': None}
        self._thread = None
        self._stop = threading.Event()

    def start(self, wav_path: Path, style: str = 'bass', role: str = 'bass',
              cfg: dict | None = None) -> dict:
        if self.state['status'] == 'running':
            return {'status': 'error', 'error': 'already_running'}
        audio, sr = sf.read(str(wav_path), dtype='float32', always_2d=True)
        if sr != SAMPLE_RATE:
            return {'status': 'error', 'error': f'sample_rate_{sr}'}
        total = audio.shape[0] // FRAME_SAMPLES
        self.state = {'status': 'running', 'progress': 0.0, 'frames': 0,
                      'total': total, 'elapsed': 0.0, 'output': None, 'error': None}
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(audio, total, style, role, cfg), daemon=True)
        self._thread.start()
        return {'status': 'running', 'total_frames': total}

    def _run(self, audio, total, style, role, cfg):
        t0 = time.monotonic()
        out_frames = []
        lock = self.manager._lock
        try:
            # El motor (TFLite) no admite dos usos simultáneos. La
            # demo adquiere el mismo candado de inferencia que las generaciones y
            # la sesión en vivo, por trama (como ``process_chunk``), de modo que
            # nunca coincide con una generación dentro del intérprete.
            with lock:
                session = self.manager.engine.new_session(
                    style=style, role=role, cfg_scales=cfg or self.manager.engine.cfg_scales)
            # El demo procesa al reloj real (40 ms/trama), sin adelantar el futuro.
            for i in range(total):
                if self._stop.is_set():
                    break
                frame = audio[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES]
                with lock:
                    out = session.process(frame)
                out_frames.append(out.samples)
                # Ritmo real: esperar hasta el próximo tick de 40 ms.
                target = t0 + (i + 1) * 0.04
                dt = target - time.monotonic()
                if dt > 0:
                    time.sleep(dt)
                self.state.update({'frames': i + 1, 'progress': round((i + 1) / total, 3),
                                   'elapsed': round(time.monotonic() - t0, 1)})
            # El encoder incremental de la sesión de streaming
            # descarta la primera salida (priming) y deja la última trama sin
            # emitir; una trama final de silencio vacía ese estado y recupera la
            # última trama de acompañamiento, de modo que el archivo de la demo
            # conserve la duración de la referencia (antes perdía 40 ms).
            if not self._stop.is_set():
                with lock:
                    out = session.process(np.zeros((FRAME_SAMPLES, 2), dtype=np.float32))
                out_frames.append(out.samples)
            if out_frames:
                samples = np.concatenate(out_frames, axis=0)
                # Compensación temporal offline: la demo guarda un archivo (no es
                # transporte en vivo), así que se retrasa la salida 7 tramas sin
                # pre-roll (silencio) conservando la duración exacta.
                samples = align_offline_output(samples)
                out_path = self.out_dir / 'demo_acompanamiento.wav'
                sf.write(str(out_path), samples, SAMPLE_RATE)
                self.state['output'] = str(out_path)
                self._write_metadata(out_path, style, role, samples)
            self.state['status'] = 'done'
        except Exception as e:
            self.state['status'] = 'error'
            self.state['error'] = str(e)
        finally:
            # Liberar la reserva de la demo (idempotente).
            end_demo = getattr(self.manager, 'end_demo', None)
            if end_demo is not None:
                end_demo()
        self.state['elapsed'] = round(time.monotonic() - t0, 1)

    @staticmethod
    def _write_metadata(out_path: Path, style, role, samples: np.ndarray) -> None:
        """Registra junto a la demo la compensación temporal aplicada."""
        meta = {
            'file': out_path.name,
            'style': style,
            'role': role,
            'duration_sec': round(samples.shape[0] / SAMPLE_RATE, 3),
            'sample_rate': SAMPLE_RATE,
            'alignment': alignment_metadata(),
        }
        (out_path.parent / 'metadata.json').write_text(
            json.dumps(meta, indent=2, ensure_ascii=False))

    def status(self) -> dict:
        return self.state

    def stop(self) -> dict:
        self._stop.set()
        if self.state['status'] == 'running':
            self.state['status'] = 'cancelled'
        return self.state
