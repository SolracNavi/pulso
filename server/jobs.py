"""Cola de trabajos de generación múltiple.

Genera N versiones de acompañamiento para una misma entrada (distintas semillas),
procesando secuencialmente (evita agotar VRAM). Cada trabajo reporta progreso,
tiempo transcurrido, ETA, versiones y una clasificación orientativa por
correlación de chroma.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from audio.analysis import chroma_correlation
from inference.alignment import alignment_metadata
from inference.engine import SAMPLE_RATE
from server.generation_errors import GenerationMemoryError


class JobQueue:
    def __init__(self, manager, out_dir: Path):
        self.manager = manager
        self.out_dir = Path(out_dir)
        self.jobs: dict[str, dict] = {}

    def submit(self, audio, sr, style, role, cfg, temp, topk, n_versions,
               pre_roll_sec: float = 3.0, pre_roll_audio=None,
               tempo_plan: dict | None = None) -> str:
        job_id = uuid.uuid4().hex[:8]
        job = {
            'id': job_id, 'status': 'queued', 'n': n_versions, 'done': 0,
            'progress': 0.0, 'elapsed': 0.0, 'eta': None, 'versions': [],
            'error': None,
            'config': {'style': style, 'role': role, 'cfg': cfg,
                       'temperature': temp, 'top_k': topk,
                       'pre_roll_sec': pre_roll_sec,
                       'tempo': tempo_plan},
        }
        self.jobs[job_id] = job
        threading.Thread(
            target=self._run,
            args=(job, audio, sr, style, role, cfg, temp, topk, n_versions,
                  pre_roll_sec, pre_roll_audio),
            daemon=True,
        ).start()
        return job_id

    def _run(self, job, audio, sr, style, role, cfg, temp, topk, n_versions,
             pre_roll_sec, pre_roll_audio):
        job['status'] = 'running'
        t0 = time.time()
        d = self.out_dir / job['id']
        d.mkdir(parents=True, exist_ok=True)
        sf.write(str(d / 'input.wav'), audio, sr)
        try:
            engine = self.manager.engine
            if engine is None:
                raise RuntimeError('model_not_loaded')
            # El pre-roll llega ya resuelto (en pulsos) desde el
            # endpoint; aquí no se vuelve a analizar ni recortar.
            for i in range(n_versions):
                if job['status'] == 'cancelled':
                    break
                # Mismo manejo común de memoria GPU que `/api/generate`
                # (mensaje legible y `last_error` actualizado, no el volcado técnico).
                wav = self.manager.generate_offline_audio(
                    audio, style=style, role=role, cfg=cfg,
                    temperature=temp, top_k=topk,
                    pre_roll_sec=pre_roll_sec, pre_roll_audio=pre_roll_audio,
                    seed=i,
                )
                vp = d / f'version_{i:02d}.wav'
                sf.write(str(vp), wav.samples, SAMPLE_RATE)
                cc = chroma_correlation(audio, wav.samples, SAMPLE_RATE)
                job['versions'].append({
                    'n': i, 'seed': i, 'file': vp.name,
                    'chroma_corr': round(cc, 4),
                    'peak': round(float(np.abs(wav.samples).max()), 3),
                })
                job['done'] = i + 1
                job['progress'] = round((i + 1) / n_versions, 3)
                job['elapsed'] = round(time.time() - t0, 1)
                job['eta'] = round((job['elapsed'] / (i + 1)) * (n_versions - i - 1), 1)
            # clasificación orientativa (mayor correlación primero)
            job['versions'].sort(key=lambda v: v.get('chroma_corr', -1), reverse=True)
            job['status'] = 'cancelled' if job['status'] == 'cancelled' else 'done'
        except GenerationMemoryError as e:
            # Mensaje legible; el detalle técnico queda en los registros.
            job['status'] = 'error'
            job['error'] = e.detail
            self.manager.recover_memory()
        except Exception as e:
            job['status'] = 'error'
            job['error'] = str(e)
        job['elapsed'] = round(time.time() - t0, 1)
        # La compensación solo se publica si la generación produjo
        # audio real. Un fallo (o una cancelación) no puede afirmar que generó
        # audio compensado.
        meta = {
            'id': job['id'],
            'status': job['status'],
            'n': job['n'],
            'elapsed': job['elapsed'],
            'error': job['error'],
            'config': job['config'],
            'versions': job['versions'],
        }
        if job['status'] == 'done':
            meta['alignment'] = alignment_metadata()
        (d / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    def get(self, job_id: str) -> dict | None:
        return self.jobs.get(job_id)

    def list(self) -> list[dict]:
        return list(self.jobs.values())

    def cancel(self, job_id: str) -> bool:
        j = self.jobs.get(job_id)
        if j and j['status'] in ('queued', 'running'):
            j['status'] = 'cancelled'
            return True
        return False
