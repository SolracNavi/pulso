"""Gestor de generaciones asíncronas de la API pública.

Cada trabajo genera N variaciones de acompañamiento (solo el acompañamiento, sin
mezclar con la referencia) a partir de una referencia WAV, con parámetros
explícitos. Los archivos se aíslan por `client_id` y `job_id`. Devuelve metadatos
estructurados (estado, progreso, ETA, parámetros efectivos, duración, sample
rate, versiones, semillas).
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from inference.alignment import alignment_metadata
from server.export import convert
from server.generation_errors import GenerationMemoryError
from server.paths import config_dir
from server.version import SAMPLE_RATE, SOFTWARE_VERSION, MODEL_VERSION

PROFILES_PATH = config_dir() / 'profiles.json'


def _val(v, default):
    """Devuelve `default` solo si `v` es None (los valores falsy como 0.0 son válidos)."""
    return default if v is None else v


def _load_profiles() -> dict:
    try:
        return json.loads(PROFILES_PATH.read_text()).get('profiles', {})
    except Exception:
        return {}


class GenerationManager:
    def __init__(self, manager, root: Path):
        self.manager = manager  # SessionManager (acceso al motor)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict] = {}

    # ------------------------------------------------------------------ API
    def submit(self, client_id: str, audio: np.ndarray, sr: int, spec: dict) -> str:
        job_id = uuid.uuid4().hex[:12]
        d = self.root / client_id / job_id
        d.mkdir(parents=True, exist_ok=True)
        sf.write(str(d / 'reference.wav'), audio, sr)
        job = {
            'id': job_id, 'client_id': client_id, 'status': 'queued',
            'progress': 0.0, 'done': 0, 'total': 0, 'eta_sec': None,
            'elapsed_sec': 0.0, 'error': None,
            'variations': [], 'spec': spec, 'params': None,
            'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        self.jobs[job_id] = job
        threading.Thread(target=self._run, args=(job, audio, sr, spec), daemon=True).start()
        return job_id

    def get(self, job_id: str) -> dict | None:
        return self.jobs.get(job_id)

    def progress(self, job_id: str) -> dict | None:
        j = self.jobs.get(job_id)
        if j is None:
            return None
        return {'id': j['id'], 'status': j['status'], 'progress': j['progress'],
                'done': j['done'], 'total': j['total'], 'eta_sec': j['eta_sec'],
                'elapsed_sec': j['elapsed_sec'], 'error': j['error']}

    def cancel(self, job_id: str) -> bool:
        j = self.jobs.get(job_id)
        if j and j['status'] in ('queued', 'running'):
            j['status'] = 'cancelled'
            return True
        return False

    def list(self, client_id: str | None = None) -> list[dict]:
        out = []
        for j in self.jobs.values():
            if client_id is None or j['client_id'] == client_id:
                out.append({'id': j['id'], 'status': j['status'],
                            'progress': j['progress'], 'client_id': j['client_id'],
                            'created': j['created']})
        return out

    def has_active_jobs(self) -> bool:
        """True si hay trabajos en ejecución (para coordinar con la sesión en vivo)."""
        return any(j['status'] in ('queued', 'running') for j in self.jobs.values())

    def audio_path(self, job_id: str, variation: int = 0, ext: str = 'wav') -> Path | None:
        j = self.jobs.get(job_id)
        if j is None:
            return None
        d = self.root / j['client_id'] / job_id
        p = d / f'accompaniment_{variation:02d}.{ext}'
        return p if p.is_file() else None

    def metadata_path(self, job_id: str) -> Path | None:
        j = self.jobs.get(job_id)
        if j is None:
            return None
        p = self.root / j['client_id'] / job_id / 'metadata.json'
        return p if p.is_file() else None

    def delete(self, job_id: str) -> bool:
        """Elimina los archivos temporales del trabajo (una vez descargado)."""
        j = self.jobs.get(job_id)
        if j is None:
            return False
        import shutil
        d = self.root / j['client_id'] / job_id
        if d.is_dir():
            shutil.rmtree(d, ignore_errors=True)
        self.jobs.pop(job_id, None)
        return True

    # ------------------------------------------------------------------ ejecución
    def _run(self, job: dict, audio: np.ndarray, sr: int, spec: dict) -> None:
        job['status'] = 'running'
        t0 = time.time()
        d = self.root / job['client_id'] / job['id']
        try:
            engine = self.manager.engine
            if engine is None:
                raise RuntimeError('model_not_loaded')

            # Resolver perfil (si se pidió) -> sobrescribe prompt/rol/parámetros.
            spec = self._apply_profile(spec)
            n_variations = max(1, min(int(spec.get('variations', 1)), 10))
            job['total'] = n_variations

            # Recortar a la duración solicitada (si se pidió).
            duration = spec.get('duration_sec')
            if duration is not None:
                n = int(float(duration) * sr)
                audio = audio[:n]
            if audio.shape[0] == 0:
                raise RuntimeError('referencia vacía')

            params = {
                'prompt': _val(spec.get('prompt'), 'bass'),
                'role': _val(spec.get('role'), 'bass'),
                'temperature': float(_val(spec.get('temperature'), engine.temperature)),
                'top_k': int(_val(spec.get('top_k'), engine.top_k)),
                'cfg': {
                    'musiccoca': float(_val(spec.get('cfg_musiccoca'), 1.4)),
                    'audio': float(_val(spec.get('cfg_audio'), 0.6)),
                    'role': float(_val(spec.get('cfg_role'), 3.6)),
                },
                'pre_roll_sec': float(_val(spec.get('pre_roll_sec'), 0.0)),
                'variations': n_variations,
                'output': {
                    'format': _val(spec.get('output_format'), 'wav'),
                    'sample_rate': int(_val(spec.get('output_sample_rate'), 48000)),
                    'bit_depth': _val(spec.get('output_bit_depth'), 'PCM_16'),
                },
            }
            job['params'] = params

            # El pre-roll puede expresarse en pulsos (parámetros
            # musicales nuevos) o en segundos (contrato v1 histórico). Se resuelve
            # UNA vez aquí y se registran los parámetros solicitados y efectivos.
            use_musical_tempo = (
                spec.get('tempo_mode') not in (None, 'auto')
                or spec.get('bpm') is not None
                or spec.get('pre_roll_beats') not in (None, 'auto')
            )
            if use_musical_tempo:
                from audio.analysis import detect_tempo
                from audio.tempo import build_pre_roll, validate_tempo_request
                tempo_mode = spec.get('tempo_mode', 'auto')
                bpm = spec.get('bpm')
                beats = spec.get('pre_roll_beats', 'auto')
                validate_tempo_request(tempo_mode, bpm, beats)
                detected = detect_tempo(audio, sr) if tempo_mode == 'auto' else None
                pre_roll_sec, pre_roll_audio, tempo_plan = build_pre_roll(
                    audio, mode=tempo_mode, bpm=bpm, pre_roll_beats=beats,
                    detected=detected)
            else:
                pre_roll_sec = params['pre_roll_sec']
                pre_roll_audio = audio[:int(pre_roll_sec * sr)] if pre_roll_sec > 0 else None
                tempo_plan = None
            if tempo_plan is not None:
                params['tempo'] = tempo_plan

            for i in range(n_variations):
                if job['status'] == 'cancelled':
                    break
                seed = int(spec.get('seed', 0)) + i
                # Reutilizar el manejo común de memoria GPU (507 estructurado
                # y `last_error` legible en lugar del volcado técnico en `job.error`).
                wav = self.manager.generate_offline_audio(
                    audio, style=params['prompt'], role=params['role'],
                    cfg=params['cfg'], temperature=params['temperature'],
                    top_k=params['top_k'], seed=seed,
                    pre_roll_sec=pre_roll_sec, pre_roll_audio=pre_roll_audio,
                )
                out_ext = params['output']['format']
                out_name = f'accompaniment_{i:02d}.{out_ext}'
                self._write_output(d / out_name, wav.samples, params['output'])
                job['variations'].append({
                    'index': i, 'seed': seed, 'file': out_name,
                    'duration_sec': round(wav.seconds, 3),
                    'sample_rate': params['output']['sample_rate'],
                })
                job['done'] = i + 1
                job['progress'] = round((i + 1) / n_variations, 3)
                job['elapsed_sec'] = round(time.time() - t0, 1)
                job['eta_sec'] = round((job['elapsed_sec'] / (i + 1)) * (n_variations - i - 1), 1)

            job['status'] = 'cancelled' if job['status'] == 'cancelled' else 'done'
            self._write_metadata(job)
        except GenerationMemoryError as e:
            # Mensaje legible y accionable; el detalle técnico ya quedó
            # en los registros del servidor (generation_errors). Se libera lo
            # parcialmente asignado para permitir la recuperación.
            job['status'] = 'error'
            job['error'] = e.detail
            self.manager.recover_memory()
        except Exception as e:
            job['status'] = 'error'
            job['error'] = str(e)
        job['elapsed_sec'] = round(time.time() - t0, 1)

    def _apply_profile(self, spec: dict) -> dict:
        """Si `profile` está presente, aplica sus parámetros (los explícitos ganan)."""
        profile = spec.get('profile')
        if not profile:
            return spec
        profs = _load_profiles()
        pf = profs.get(profile)
        if not pf:
            raise RuntimeError(f'perfil desconocido: {profile}')
        out = dict(spec)
        for k, v in pf.items():
            if k in ('label', 'description'):
                continue
            if out.get(k) is None:
                out[k] = v
        cfg = pf.get('cfg')
        if cfg:
            for ck in ('musiccoca', 'audio', 'role'):
                key = f'cfg_{ck}'
                if out.get(key) is None:
                    out[key] = cfg.get(ck)
        return out

    def _write_output(self, path: Path, samples: np.ndarray, out: dict) -> None:
        fmt = out['format']
        sample_rate = out['sample_rate']
        bit_depth = out['bit_depth']
        if fmt == 'wav' and sample_rate == SAMPLE_RATE and bit_depth == 'PCM_16':
            sf.write(str(path), samples, sample_rate, subtype='PCM_16')
        else:
            # Convertir vía server.export (remuestreo + bit depth).
            tmp = path.with_suffix('.tmp.wav')
            sf.write(str(tmp), samples, SAMPLE_RATE, subtype='PCM_16')
            convert(tmp, path, fmt, bit_depth, sample_rate)
            tmp.unlink(missing_ok=True)

    def _write_metadata(self, job: dict) -> None:
        d = self.root / job['client_id'] / job['id']
        meta = {
            'id': job['id'],
            'status': job['status'],
            'software_version': SOFTWARE_VERSION,
            'model_version': MODEL_VERSION,
            'sample_rate': SAMPLE_RATE,
            'created': job['created'],
            'elapsed_sec': job['elapsed_sec'],
            'error': job['error'],
            'params': job['params'],
            'variations': job['variations'],
            # Compensación temporal aplicada a esta generación.
            'alignment': alignment_metadata(),
        }
        (d / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))
