"""API pública versionada `/api/v1/`.

Contrato REST documentado en `docs/api.md`. Usa credenciales de API
independientes (`server/api_keys.py`), distintas del token de administración de
la web. El contrato está versionado: los cambios incompatibles irán a `/api/v2/`.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from server.paths import config_dir
from server.resources import resources as system_resources
from server.upload import save_upload
from server.audio_input import load_upload_audio, validate_role
from server.version import CAPABILITIES, SOFTWARE_VERSION, MODEL_VERSION, ROLES


class ApiKeyCreate(BaseModel):
    label: str = ''
    role: str = 'client'


def build_router(manager, generation_manager, api_keys) -> APIRouter:
    router = APIRouter(prefix='/api/v1')

    def require_api_key(
        x_api_key: str | None = Header(default=None, alias='X-API-Key'),
        authorization: str | None = Header(default=None),
    ) -> dict:
        key = x_api_key
        if not key and authorization and authorization.startswith('Bearer '):
            key = authorization[7:]
        entry = api_keys.verify(key)
        if entry is None:
            # 401: credencial ausente o inválida (fallo de autenticación).
            raise HTTPException(status_code=401, detail='clave de API inválida')
        return entry

    def require_admin(entry: dict = Depends(require_api_key)) -> dict:
        """Autoriza operaciones administrativas de la API v1.

        La clave ya fue autenticada por ``require_api_key``; si no tiene rol
        ``admin`` se responde ``403`` (credencial válida sin permiso).
        """
        if entry.get('role') != 'admin':
            raise HTTPException(
                status_code=403, detail='permisos de administrador requeridos')
        return entry

    def _load(name: str) -> dict:
        try:
            return json.loads((config_dir() / name).read_text())
        except Exception:
            return {}

    # ------------------------------------------------------------- info básica
    @router.get('/health')
    def health():
        return {'status': 'ok', 'model_loaded': manager.engine is not None,
                'software_version': SOFTWARE_VERSION}

    @router.get('/version')
    def version():
        return {'software_version': SOFTWARE_VERSION, 'model_version': MODEL_VERSION,
                'api_version': 'v1'}

    @router.get('/capabilities')
    def capabilities():
        return CAPABILITIES

    # ------------------------------------------------------------------- modelo
    @router.get('/model/status')
    def model_status():
        """Estado público mínimo: disponibilidad y versión únicamente.

        Los detalles operativos (métricas, último error, disponibilidad de GPU,
        sesión activa) quedan protegidos y se obtienen por ``/api/status`` (token
        de administración) o ``/api/v1/resources`` (clave de API).
        """
        return {'model': manager.model_status,
                'loaded': manager.engine is not None,
                'software_version': SOFTWARE_VERSION,
                'model_version': MODEL_VERSION}

    @router.post('/model/load')
    def model_load(entry: dict = Depends(require_admin)):
        return manager.load_model()

    @router.post('/model/unload')
    def model_unload(entry: dict = Depends(require_admin)):
        return manager.unload_model()

    @router.get('/resources')
    def resources(entry: dict = Depends(require_api_key)):
        r = system_resources()
        r['gpu_availability'] = _gpu_availability(manager, generation_manager)
        return r

    # -------------------------------------------------------------- catálogos
    @router.get('/profiles')
    def profiles():
        return _load('profiles.json')

    @router.get('/parameters')
    def parameters():
        """Parámetros soportados y sus rangos (para construir una UI externa)."""
        return {
            'prompt': {'type': 'string', 'default': 'bass'},
            'role': {'type': 'enum', 'values': ROLES, 'default': 'bass'},
            'duration_sec': {'type': 'float', 'optional': True,
                             'desc': 'recorta la referencia a esta duración'},
            'seed': {'type': 'int', 'default': 0},
            'temperature': {'type': 'float', 'range': [0.1, 2.0], 'default': 1.0},
            'top_k': {'type': 'int', 'range': [1, 100], 'default': 30},
            'cfg_musiccoca': {'type': 'float', 'range': [-1.0, 4.0], 'default': 1.4},
            'cfg_audio': {'type': 'float', 'range': [0.0, 2.0], 'default': 0.6},
            'cfg_role': {'type': 'float', 'range': [-1.0, 4.0], 'default': 3.6},
            'profile': {'type': 'enum', 'values': list(_load('profiles.json').get('profiles', {})),
                        'optional': True},
            'pre_roll_sec': {'type': 'float', 'range': [0.0, 8.0], 'default': 0.0},
            'variations': {'type': 'int', 'range': [1, 10], 'default': 1},
            'output_format': {'type': 'enum', 'values': ['wav', 'flac'], 'default': 'wav'},
            'output_sample_rate': {'type': 'enum', 'values': [44100, 48000], 'default': 48000},
            'output_bit_depth': {'type': 'enum', 'values': ['PCM_16', 'PCM_24', 'FLOAT'],
                                 'default': 'PCM_16'},
        }

    # ---------------------------------------------------------------- análisis
    @router.post('/analyze')
    def analyze(file: UploadFile = File(...), entry: dict = Depends(require_api_key)):
        from audio.analysis import analyze as analyze_sig
        tmp = save_upload(file)
        try:
            audio, sr = load_upload_audio(tmp)
            r = analyze_sig(audio, sr)
            r['duration_sec'] = round(audio.shape[0] / sr, 2)
            return r
        finally:
            tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------ generaciones
    @router.post('/generations', status_code=202)
    def create_generation(
        file: UploadFile = File(...),
        prompt: str | None = Form(default=None),
        role: str | None = Form(default=None),
        duration_sec: float | None = Form(default=None),
        seed: int = Form(default=0),
        temperature: float | None = Form(default=None),
        top_k: int | None = Form(default=None),
        cfg_musiccoca: float | None = Form(default=None),
        cfg_audio: float | None = Form(default=None),
        cfg_role: float | None = Form(default=None),
        profile: str | None = Form(default=None),
        pre_roll_sec: float = Form(default=0.0),
        tempo_mode: str = Form(default='auto'),
        bpm: float | None = Form(default=None),
        pre_roll_beats: str = Form(default='auto'),
        variations: int = Form(default=1),
        output_format: str = Form(default='wav'),
        output_sample_rate: int = Form(default=48000),
        output_bit_depth: str = Form(default='PCM_16'),
        entry: dict = Depends(require_api_key),
    ):
        if manager.engine is None:
            raise HTTPException(status_code=409, detail='model_not_loaded')
        # Rol inexistente responde 400 (no un fallo interno del motor).
        validate_role(role)
        # Contrato musical centralizado (400 ante valores inválidos).
        from audio.tempo import validate_tempo_request
        try:
            validate_tempo_request(tempo_mode, bpm, pre_roll_beats)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # Política de exclusión GPU: no competir con una sesión en vivo.
        if manager.session is not None:
            raise HTTPException(status_code=409, detail='live_session_active')
        # La demo usa el motor en tiempo real; no competir con ella.
        if getattr(manager, 'demo_active', lambda: False)():
            raise HTTPException(status_code=409, detail='demo_active')
        tmp = save_upload(file)
        try:
            audio, sr = load_upload_audio(tmp)
        finally:
            tmp.unlink(missing_ok=True)
        spec = {
            'prompt': prompt, 'role': role, 'duration_sec': duration_sec,
            'seed': seed, 'temperature': temperature, 'top_k': top_k,
            'cfg_musiccoca': cfg_musiccoca, 'cfg_audio': cfg_audio,
            'cfg_role': cfg_role, 'profile': profile,
            'pre_roll_sec': pre_roll_sec, 'variations': variations,
            'output_format': output_format, 'output_sample_rate': output_sample_rate,
            'output_bit_depth': output_bit_depth,
            'tempo_mode': tempo_mode, 'bpm': bpm, 'pre_roll_beats': pre_roll_beats,
        }
        job_id = generation_manager.submit(entry['client_id'], audio, sr, spec)
        return {'id': job_id, 'status': 'queued'}

    @router.get('/generations/{job_id}')
    def get_generation(job_id: str, entry: dict = Depends(require_api_key)):
        j = generation_manager.get(job_id)
        if j is None or j['client_id'] != entry['client_id']:
            raise HTTPException(status_code=404, detail='not_found')
        return _job_summary(j)

    @router.get('/generations/{job_id}/progress')
    def generation_progress(job_id: str, entry: dict = Depends(require_api_key)):
        j = generation_manager.get(job_id)
        if j is None or j['client_id'] != entry['client_id']:
            raise HTTPException(status_code=404, detail='not_found')
        return generation_manager.progress(job_id)

    @router.get('/generations/{job_id}/audio')
    def generation_audio(job_id: str, variation: int = 0,
                         entry: dict = Depends(require_api_key)):
        j = generation_manager.get(job_id)
        if j is None or j['client_id'] != entry['client_id']:
            raise HTTPException(status_code=404, detail='not_found')
        path = generation_manager.audio_path(job_id, variation, j['params']['output']['format'])
        if path is None:
            raise HTTPException(status_code=404, detail='audio_no_disponible')
        return FileResponse(path, media_type='audio/wav',
                            filename=f'accompaniment_{variation:02d}.wav')

    @router.get('/generations/{job_id}/metadata')
    def generation_metadata(job_id: str, entry: dict = Depends(require_api_key)):
        j = generation_manager.get(job_id)
        if j is None or j['client_id'] != entry['client_id']:
            raise HTTPException(status_code=404, detail='not_found')
        path = generation_manager.metadata_path(job_id)
        if path is None:
            return _job_summary(j)
        return json.loads(path.read_text())

    @router.post('/generations/{job_id}/cancel')
    def generation_cancel(job_id: str, entry: dict = Depends(require_api_key)):
        j = generation_manager.get(job_id)
        if j is None or j['client_id'] != entry['client_id']:
            raise HTTPException(status_code=404, detail='not_found')
        return {'cancelled': generation_manager.cancel(job_id)}

    @router.delete('/generations/{job_id}')
    def generation_delete(job_id: str, entry: dict = Depends(require_api_key)):
        """Elimina los archivos temporales del trabajo (tras descargar)."""
        j = generation_manager.get(job_id)
        if j is None or j['client_id'] != entry['client_id']:
            raise HTTPException(status_code=404, detail='not_found')
        return {'deleted': generation_manager.delete(job_id)}

    @router.get('/queue')
    def queue(entry: dict = Depends(require_api_key)):
        return generation_manager.list(entry['client_id'])

    # --------------------------------------------------------- gestión de claves
    # Solo el rol administrador gestiona las credenciales: listar, crear y
    # revocar claves. Las claves ordinarias no pueden ver ni tocar estas rutas.
    @router.get('/api_keys')
    def api_keys_list(entry: dict = Depends(require_admin)):
        return api_keys.list()

    @router.post('/api_keys', status_code=201)
    def api_keys_create(req: ApiKeyCreate, entry: dict = Depends(require_admin)):
        """Crea una clave de API. La clave completa se devuelve una única vez."""
        if req.role not in ('client', 'admin'):
            raise HTTPException(status_code=400, detail='rol inválido (client|admin)')
        return api_keys.create(req.label, role=req.role)

    @router.delete('/api_keys/{key_id}')
    def api_keys_revoke(key_id: str, entry: dict = Depends(require_admin)):
        ok = api_keys.revoke(key_id) or api_keys.revoke_by_prefix(key_id)
        return {'revoked': ok}

    return router


def _gpu_availability(manager, generation_manager) -> str:
    """Estado de disponibilidad de la GPU para planificar trabajos."""
    if manager.session is not None:
        return 'live_session_active'
    if generation_manager.has_active_jobs():
        return 'offline_generation_active'
    return 'available'


def _job_summary(j: dict) -> dict:
    return {
        'id': j['id'],
        'status': j['status'],
        'progress': j['progress'],
        'done': j['done'],
        'total': j['total'],
        'eta_sec': j['eta_sec'],
        'elapsed_sec': j['elapsed_sec'],
        'error': j['error'],
        'created': j['created'],
        'params': j['params'],
        'variations': j['variations'],
        'software_version': SOFTWARE_VERSION,
        'model_version': MODEL_VERSION,
        'sample_rate': j['params']['output']['sample_rate'] if j.get('params') else None,
    }
