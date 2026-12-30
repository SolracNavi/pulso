"""Servidor de control FastAPI para Magenta RealTime 3 (Linux).

Gestiona el modelo, las sesiones musicales, la generación offline y la
telemetría en tiempo real. Sirve la interfaz web en `frontend/`.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hmac
import ipaddress
import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import soundfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Aplicar la configuración de dispositivo/precisión/presupuesto de
# VRAM ANTES de importar JAX (que ocurre al importar `inference.engine` más
# abajo), de modo que el asignador se configure antes de la inicialización de
# CUDA. `runtime_config` es ligero (sin JAX/NumPy).
from server import runtime_config  # noqa: E402
RUNTIME_CONFIG = runtime_config.early_apply()

from fastapi import (FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect,
                     Header, Depends, HTTPException, Request, Body)
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from starlette.middleware.body_limit import RequestBodyLimitMiddleware

from inference.engine import MRT3Engine, SAMPLE_RATE
from inference.alignment import alignment_metadata
from server.audio_server import AudioServer
from transport.credentials import TransportCredentials, generate_transport_credentials
from server.jobs import JobQueue
from server.paths import api_v1_dir, auth_token_path, config_dir, demo_dir, magenta_models_home, projects_dir, versions_dir
from server.projects import ProjectStore
from server.api_keys import api_keys
from server.generation import GenerationManager
from server.version import SOFTWARE_VERSION
from server.api_v1 import build_router
from server.demo import DemoPlayer
from server.device_sessions import DeviceSessionStore
from server.pairing import PairingManager
from server.secure_storage import atomic_write_text
from transport import netpolicy
from server.upload import save_upload, max_upload_bytes
from server.audio_input import validate_role

logger = logging.getLogger(__name__)


def validate_tempo_params(tempo_mode: str, bpm, pre_roll_beats) -> None:
    """Valida los parámetros musicales y responde 400 si son inválidos.

    Centraliza la comprobación de contrato (modo de tempo, BPM y pre-roll en
    pulsos) para que ningún endpoint duplique la lógica; ``audio.tempo`` es la
    única fuente de verdad de los rangos.
    """
    from audio.tempo import validate_tempo_request
    try:
        validate_tempo_request(tempo_mode, bpm, pre_roll_beats)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

# Token de autenticación para control remoto. Se resuelve de forma **estable**
# en `main()` mediante `ensure_auth_token()`: con `MAGENTA_AUTH_TOKEN` se
# usa ese valor; si no, se reutiliza el archivo persistente (XDG) y solo se
# genera uno nuevo cuando no existe. Al importar no se escribe nada: aquí solo
# se recoge el valor del entorno (que puede ser None).
AUTH_TOKEN: str | None = os.environ.get('MAGENTA_AUTH_TOKEN') or None

# ---------------------------------------------------------------------------
# Política de autenticación centralizada.
# "Denegado por defecto": toda ruta exige el token de administración salvo las
# listadas explícitamente aquí. Las rutas `/api/v1/*` conservan su esquema de
# claves de API; `/ws` se autentica con el primer mensaje (ver handler).
# ---------------------------------------------------------------------------

# Recursos públicos (sin credencial). La superficie pública total es exactamente
# la unión de PUBLIC_PATHS (3) y PUBLIC_API_V1_PATHS (4): siete rutas GET de solo
# lectura. Cualquier otra ruta queda protegida por defecto.
PUBLIC_PATHS = frozenset({
    '/',                # pantalla de acceso (HTML, sin datos)
    '/api/v1/health',   # salud del servicio
    '/api/v1/version',  # versión (descubrimiento)
})

# Rutas de la API v1 conservadas públicas de solo lectura (sin clave) por
# compatibilidad con el contrato v1 documentado en docs/api.md. Se declaran aquí
# (fuente única de la política) para que el test de superficie pública las
# valide. Decisión a revisar (en particular /api/v1/model/status, que
# expone estado operativo: last_error, metrics, gpu_availability, session_active).
PUBLIC_API_V1_PATHS = frozenset({
    '/api/v1/capabilities',
    '/api/v1/model/status',
    '/api/v1/profiles',
    '/api/v1/parameters',
})

# Prefijos con autenticación propia (no gestionada por `require_auth`).
SELF_AUTH_PREFIXES = ('/api/v1/',)

# Ruta de canjeo de vinculación: su credencial es el código de un solo uso que
# viaja en el cuerpo, no el token de administración.
PAIRING_REDEEM_PATH = '/api/pair/redeem'

# Rutas con autenticación propia por otro mecanismo (WebSocket: primer mensaje;
# vinculación: código de un solo uso en el cuerpo).
SELF_AUTH_PATHS = frozenset({'/ws', PAIRING_REDEEM_PATH})

# Rutas que entregan secretos por el plano de control: además de exigir
# credencial válida, requieren un canal protegido (loopback, HTTPS o una red
# declarada en ``MAGENTA_PROTECTED_NETS``) antes de emitir su respuesta.
SECRET_BEARING_PATHS = frozenset({
    '/api/session/start',
    '/api/session/reconnect',
    '/api/session/remember',
    '/api/pair',
    PAIRING_REDEEM_PATH,
})

# Rutas de documentación interactiva (protegidas por el token de administración;
# ver `_protect_docs`). No son recursos públicos.
DOCS_PATHS = frozenset({
    '/docs',
    '/redoc',
    '/openapi.json',
    '/docs/oauth2-redirect',
})

# Tiempo máximo para que un cliente WebSocket envíe el token (segundos).
WS_AUTH_TIMEOUT = 10.0


def _secure_equal(a: str, b: str) -> bool:
    """Comparación en tiempo constante (evita filtraciones por tiempo)."""
    return hmac.compare_digest(a.encode('utf-8'), b.encode('utf-8'))


def _extract_bearer(authorization: str | None) -> str | None:
    if authorization and authorization.startswith('Bearer '):
        return authorization[7:]
    return None


def _verify_admin_token(token: str | None) -> bool:
    """True si ``token`` es una credencial de administración válida.

    Acepta el token de administración activo o una sesión de dispositivo
    recordado. Si ``AUTH_TOKEN`` aún no se resolvió (no hay entorno ni
    arranque), falla cerrado (deniega), en lugar de comparar contra ``None``.
    """
    if not token:
        return False
    if AUTH_TOKEN is not None and _secure_equal(token, AUTH_TOKEN):
        return True
    return device_sessions.verify(token) is not None


def _is_primary_admin(token: str | None) -> bool:
    """True solo si ``token`` es el token administrativo **permanente**.

    Las sesiones de dispositivo (vinculadas o recordadas) equivalen a un
    administrador de la web para el uso musical, pero **no** pueden emitir
    códigos de vinculación ni crear nuevas sesiones: esas operaciones quedan
    reservadas al administrador principal.
    """
    if not token:
        return False
    return AUTH_TOKEN is not None and _secure_equal(token, AUTH_TOKEN)


def require_primary_admin(authorization: str | None = Header(default=None)) -> None:
    """Dependencia que reserva una ruta al administrador principal."""
    if not _is_primary_admin(_extract_bearer(authorization)):
        raise HTTPException(
            status_code=403,
            detail='se requiere el administrador principal (no una sesión de dispositivo)')


def _external_base_url() -> str | None:
    """URL externa configurada por el administrador para enlaces de vinculación.

    Se obtiene exclusivamente de ``MAGENTA_EXTERNAL_URL`` (configuración
    explícita del servidor). Nunca se deduce de cabeceras del navegador
    (``Host``/``X-Forwarded-*``) ni de interfaces de red detectadas
    automáticamente: si no está configurada, el enlace usa el origen de la
    propia petición (loopback en el arranque local).
    """
    raw = os.environ.get('MAGENTA_EXTERNAL_URL', '').strip()
    return raw.rstrip('/') if raw else None


def _url_is_loopback(url: str) -> bool:
    """True si el host de ``url`` es loopback (127.0.0.0/8, ::1 o localhost)."""
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if not host:
        return False
    if host.lower() == 'localhost':
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _ws_token(message: str | None) -> str | None:
    """Extrae el token del primer mensaje de un WebSocket.

    Acepta un objeto JSON ``{"token": "..."}`` o el token como texto plano.
    Devuelve ``None`` si el mensaje no aporta una credencial.
    """
    if not message:
        return None
    try:
        data = json.loads(message)
        if isinstance(data, dict):
            token = data.get('token')
            return token if isinstance(token, str) and token else None
    except ValueError:
        pass
    return message.strip() or None


def require_auth(request: Request = None,
                 authorization: str | None = Header(default=None)) -> None:
    """Exige el token de administración para toda ruta no exceptuada.

    Se aplica a nivel de aplicación (`FastAPI(dependencies=[...])`), de modo que
    cualquier ruta nueva queda protegida por defecto sin acción adicional.
    Devuelve ``None`` (permite) solo para los recursos públicos y para las rutas
    con autenticación propia; en el resto compara la credencial con
    ``hmac.compare_digest``.
    """
    if request is None:
        # Alcance WebSocket: la autenticación se hace con el primer mensaje
        # (ver el handler de `/ws`). No se autentica aquí por cabecera.
        return
    path = request.scope.get('path', '')
    if path in PUBLIC_PATHS:
        return
    if path in SELF_AUTH_PATHS:
        return
    for prefix in SELF_AUTH_PREFIXES:
        if path.startswith(prefix):
            return
    token = _extract_bearer(authorization)
    if not _verify_admin_token(token):
        raise HTTPException(
            status_code=401, detail='credencial requerida',
            headers={'WWW-Authenticate': 'Bearer'},
        )


# ---------------------------------------------------------------------------
# Autenticación y límite tempranos: un middleware ASGI puro (no
# BaseHTTPMiddleware, que no intercepta `receive`) valida la credencial y el
# límite ANTES de que Starlette reciba el cuerpo completo de una subida. El
# límite se delega en el mecanismo nativo de Starlette (RequestBodyLimitMiddleware)
# instanciado por petición con el límite vigente (MAGENTA_MAX_UPLOAD_MB), de modo
# que sigue siendo configurable y comprobable con límites reducidos.
# ---------------------------------------------------------------------------

def _path_auth_kind(path: str) -> str:
    """Tipo de credencial HTTP que exige una ruta.

    Devuelve ``'none'`` (pública o con autenticación propia), ``'token'``
    (administración) o ``'api_key'`` (API v1). Es la misma política que aplican
    ``require_auth`` y ``require_api_key``, centralizada para el middleware.
    """
    if path in PUBLIC_PATHS or path in PUBLIC_API_V1_PATHS or path in SELF_AUTH_PATHS:
        return 'none'
    if path in DOCS_PATHS:
        return 'token'
    if path.startswith('/api/v1/'):
        return 'api_key'
    return 'token'


def _scope_headers(scope_headers) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, value in scope_headers:
        out[name.decode('latin-1').lower()] = value.decode('latin-1')
    return out


def _extract_api_key(headers: dict[str, str]) -> str | None:
    key = headers.get('x-api-key')
    if key:
        return key
    authorization = headers.get('authorization', '')
    if authorization.startswith('Bearer '):
        return authorization[7:]
    return None


def _peer_policy_result(scope) -> tuple[bool, str]:
    """Aplica la política de canal protegido al par de la petición.

    Devuelve ``(permitido, motivo)`` usando el par TCP real (``scope['client']``)
    y el esquema real, sin confiar en cabeceras de proxy.
    """
    client = scope.get('client')
    host = client[0] if isinstance(client, (tuple, list)) and client else None
    scheme = scope.get('scheme')
    ok, reason = netpolicy.is_protected_peer(host, scheme)
    if not ok:
        return False, ('plano de control remoto sin protección: ' + reason +
                       '. Declará MAGENTA_PROTECTED_NETS o usá HTTPS/Tailscale.')
    return True, ''


def _early_auth_result(path: str, headers: dict[str, str],
                       scope: dict | None = None) -> tuple[int | None, str | None]:
    """Valida credencial y canal antes de leer el cuerpo (ver middleware).

    Devuelve ``(status, detalle_del_error)``; ``status`` es ``None`` si la
    petición está autorizada, ``401`` ante fallo de autenticación y ``403`` ante
    un canal remoto no protegido. Reutiliza ``_secure_equal`` y
    ``api_keys.verify`` (misma lógica que las dependencias de FastAPI).
    """
    scope = scope or {}
    kind = _path_auth_kind(path)
    if kind == 'none':
        # Autenticación propia (p. ej. canje de vinculación): solo se protege el
        # canal si la ruta entrega un secreto.
        if path in SECRET_BEARING_PATHS:
            ok, detail = _peer_policy_result(scope)
            if not ok:
                return 403, detail
        return None, None
    if kind == 'token':
        token = _extract_bearer(headers.get('authorization'))
        if not _verify_admin_token(token):
            return 401, 'credencial requerida'
        if path in SECRET_BEARING_PATHS:
            ok, detail = _peer_policy_result(scope)
            if not ok:
                return 403, detail
        return None, None
    if kind == 'api_key':
        if api_keys.verify(_extract_api_key(headers)) is None:
            return 401, 'clave de API inválida'
        return None, None
    return None, None


async def _send_http_json(send, status: int, detail: str,
                          extra_headers=None) -> None:
    body = json.dumps({'detail': detail}).encode('utf-8')
    headers = [(b'content-type', b'application/json'),
               (b'content-length', str(len(body)).encode('ascii'))]
    if extra_headers:
        headers.extend(extra_headers)
    await send({'type': 'http.response.start', 'status': status, 'headers': headers})
    await send({'type': 'http.response.body', 'body': body})


class EarlyAuthLimitMiddleware:
    """Autentica (401) y limita el cuerpo (413) antes de que Starlette lo reciba.

    La autenticación se comprueba primero; a continuación el límite se aplica
    con ``RequestBodyLimitMiddleware`` (mecanismo nativo de Starlette), que corta
    el cuerpo por ``Content-Length`` y por conteo del flujo (chunked) antes de su
    procesamiento completo.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get('type') != 'http':
            await self.app(scope, receive, send)
            return

        path = scope.get('path', '')
        headers = _scope_headers(scope.get('headers', []))
        status, detail = _early_auth_result(path, headers, scope)
        if status is not None:
            extra = ([(b'www-authenticate', b'Bearer')] if status == 401 else [])
            await _send_http_json(send, status, detail, extra)
            return

        limit = max_upload_bytes()
        await RequestBodyLimitMiddleware(self.app, max_body_size=limit)(
            scope, receive, send)

MODELS_ROOT = magenta_models_home()
CHECKPOINT = MODELS_ROOT / 'checkpoints' / 'mrt3_base.safetensors'
ENCODER = MODELS_ROOT / 'resources' / 'spectrostream' / 'encoder.safetensors'
PRESETS_PATH = config_dir() / 'presets.json'


def _legacy_recordings_hint() -> dict:
    """Detecta una biblioteca heredada en ``<repo>/recordings`` sin migrar.

    Solo inspecciona ubicaciones conocidas (el ``recordings/`` del checkout y el
    almacenamiento XDG administrado); no escanea el directorio personal. No migra
    ni copia nada. Devuelve un dict vacío si no hay nada que avisar.
    """
    try:
        from server import paths as sp
        legacy = sp.ROOT / "recordings"
        managed = sp.recordings_dir()
        if legacy.is_dir() and any(legacy.iterdir()) and legacy != managed:
            if not managed.exists() or not any(managed.iterdir()):
                return {
                    "legacy_recordings": str(legacy),
                    "legacy_recordings_hint": (
                        "biblioteca heredada sin migrar; usar "
                        "install.sh --migration-status / --migrate-data"
                    ),
                }
    except Exception:  # noqa: BLE001 — un fallo de detección no debe romper el estado
        pass
    return {}


def model_readiness() -> dict:
    """Estado de preparación del modelo ``mrt3_base`` sin cargarlo.

    Comprobación **rápida** (presencia y tamaño) de los recursos requeridos; la
    verificación criptográfica completa es responsabilidad de
    ``magenta-models verify``. Devuelve ``ready`` y, cuando no está listo,
    ``hint`` con el comando exacto para resolverlo.
    """
    try:
        from model_management import manifest as mm_manifest
        from model_management import paths as mm_paths
        from model_management import verify as mm_verify
        mf = mm_manifest.load_manifest()
        home = mm_paths.resolve_server_magenta_home()
        model_id = 'mrt3_base'
        states = []
        for r in mf.required_resources(model_id):
            st = mm_verify.resource_status(r, home / r.path, full=False)
            states.append({'id': r.id, 'path': r.path, 'status': st['status'],
                           'reason': st.get('reason', '')})
        problems = [s for s in states if s['status'] != mm_verify.VERIFIED
                    and s['status'] != mm_verify.INSTALLED]
        if not problems:
            return {'ready': True, 'models_dir': str(mm_paths.resolve_server_models_dir()),
                    'resources': states}
        # Primer problema determina el mensaje y el comando.
        first = problems[0]
        status = first['status']
        if status == mm_verify.MISSING:
            hint = f'magenta-models download {model_id}'
        elif status == mm_verify.INCOMPLETE:
            hint = f'magenta-models download {model_id} (reanuda la descarga)'
        elif status == mm_verify.INCOMPATIBLE:
            hint = f'magenta-models repair {model_id} (versión incompatible)'
        elif status == mm_verify.CORRUPT:
            hint = f'magenta-models repair {model_id} (integridad incorrecta)'
        else:
            hint = f'magenta-models verify {model_id}'
        return {'ready': False, 'status': status, 'resource': first['id'],
                'path': first['path'], 'reason': first['reason'], 'hint': hint,
                'models_dir': str(mm_paths.resolve_server_models_dir()),
                'resources': states}
    except Exception as exc:  # noqa: BLE001 — no bloquear el arranque por el manifiesto
        return {'ready': False, 'error': str(exc), 'hint': 'revisá configs/models-manifest.toml'}


def _load_presets() -> dict:
    try:
        return json.loads(PRESETS_PATH.read_text())
    except Exception:
        return {'defaults': {}, 'presets': {}}


# Tolerancia para comparar el límite del asignador
# JAX (``bytes_limit``) con el presupuesto solicitado. El límite efectivo es
# ≈1,3 % inferior al presupuesto derivado de nvidia-smi (10,36328 GiB para
# 10,5 GiB; 6,41602 GiB para 6,5 GiB) por el redondeo interno de JAX. Un 3 %
# (≈2× el desvío observado) absorbe ese redondeo sin enmascarar un cambio real
# de presupuesto (p. ej. 6,5 vs 10,5 GiB difieren un 38 %).
POOL_BUDGET_TOLERANCE = 0.03

# Tiempo máximo que una consulta de estado espera el candado de
# inferencia antes de leer la instantánea publicada. Lo bastante corto para no
# bloquear el event loop durante una generación (que retiene el candado decenas de
# segundos) y lo bastante largo para construir una instantánea fresca en reposo.
STATUS_LOCK_TIMEOUT = 0.02

# El análisis musical (librosa, potencialmente costoso) se ejecuta
# fuera del event loop con concurrencia acotada para no agotar el grupo de hilos
# de control ni bloquear health/status/WebSocket.
try:
    MAX_CONCURRENT_ANALYSES = int(os.environ.get('MAGENTA_MAX_CONCURRENT_ANALYSES', '4'))
except ValueError:
    MAX_CONCURRENT_ANALYSES = 4
if MAX_CONCURRENT_ANALYSES < 1:
    MAX_CONCURRENT_ANALYSES = 1
_ANALYSIS_SLOTS = asyncio.Semaphore(MAX_CONCURRENT_ANALYSES)


class SessionManager:
    def __init__(self):
        self._lock = threading.RLock()
        self.engine: MRT3Engine | None = None
        self.session = None
        self.loading = False
        self.model_status = 'unloaded'
        self.last_error: str | None = None
        self.session_info: dict = {}
        self.metrics: dict = {'rtf': None, 'ms_per_frame': None}
        self.audio_server: AudioServer | None = None
        self.last_activity = time.time()
        self.auto_unload_sec = int(os.environ.get('MAGENTA_AUTO_UNLOAD_SEC', '0'))
        # Configuración de tiempo de ejecución: resuelta y aplicada
        # antes de importar JAX. Se conserva para el diagnóstico y la carga.
        self.runtime_config = RUNTIME_CONFIG
        self._precision_stats: dict = {}
        self.effective_device: str | None = None
        # Distingue la primera carga (JAX aún no inicializó CUDA, se
        # compara con nvidia-smi) de las recargas (el pool propio ya está
        # reservado y no debe contarse como memoria ocupada por terceros).
        self._gpu_backend_initialized = False
        # Interfaz de escucha del transporte UDP (por defecto local). Se
        # configura en `main()` según `--host`.
        self.audio_host = '127.0.0.1'
        # Puerto UDP del transporte (efímero en tests con ``MAGENTA_AUDIO_PORT=0``).
        self.audio_port = int(os.environ.get('MAGENTA_AUDIO_PORT', '7861'))
        # Credenciales efímeras de transporte (solo en memoria; no se persisten).
        self._transport: TransportCredentials | None = None
        # Contadores de ciclo de vida de la sesión de transporte.
        self.transport_sessions_started = 0
        self.transport_sessions_stopped = 0
        self.transport_reconnects = 0
        # Estado publicado para las consultas de estado. La
        # instantánea se construye bajo ``self._lock`` y se lee con un candado de
        # corta duración, de modo que ``/api/status`` y el WebSocket no dependan
        # del candado de inferencia retenido durante toda la generación offline.
        self._status_lock = threading.Lock()
        self._status_snapshot = self._build_status_snapshot()
        # Coordinación de acceso al motor. La demo y
        # las generaciones interactivas deben ser mutuamente excluyentes y la
        # admisión de generaciones debe quedar acotada antes de ocupar hilos de
        # control. ``_demo_running`` y ``_offline_active`` se leen/escriben bajo
        # ``self._lock``; el semáforo limita las generaciones concurrentes.
        self._demo_running = False
        self._offline_active = 0
        try:
            max_generations = int(os.environ.get(
                'MAGENTA_MAX_CONCURRENT_GENERATIONS', '8'))
        except ValueError:
            max_generations = 8
        if max_generations < 1:
            max_generations = 1
        self._generation_slots = threading.BoundedSemaphore(max_generations)

    # ------------------------------------------------------------------ model
    def load_model(self, use_gpu: bool = True) -> dict:
        with self._lock:
            if self.engine is not None:
                self.last_activity = time.time()
                return {'status': 'already_loaded'}
            # Comprobación rápida de recursos: sin pesos no se intenta cargar y
            # se indica el comando exacto para resolverlo.
            readiness = model_readiness()
            if not readiness.get('ready'):
                self.model_status = 'error'
                self.last_error = readiness.get('reason') or 'modelo no disponible'
                return {'status': 'error', 'error': 'model_not_ready',
                        'detail': readiness.get('reason', 'modelo no disponible'),
                        'hint': readiness.get('hint'),
                        'models_dir': readiness.get('models_dir')}

            # Evaluación de memoria basada en la modalidad y el
            # presupuesto configurados (sustituye el umbral fijo de 19000 MiB).
            # ``use_gpu`` (legacy --no-gpu) se reconcilia con la configuración.
            cfg = self.runtime_config
            precision = cfg.precision
            budget_gib = cfg.effective_budget_gib()
            use_gpu = use_gpu and cfg.device != 'cpu'

            if use_gpu:
                # Si JAX ya inicializó la GPU, el pool propio está
                # reservado y NO debe contarse como memoria ocupada por terceros.
                # Se evalúa el límite del asignador propio (memory_stats), no la
                # memoria libre de nvidia-smi.
                if self._gpu_backend_initialized:
                    own_pool_gib = self._own_pool_limit_gib()
                    if not self._pool_covers_budget(own_pool_gib, budget_gib):
                        self.model_status = 'error'
                        self.last_error = (
                            f'el asignador propio tiene {own_pool_gib:.2f} GiB reservados, '
                            f'inferior al presupuesto {budget_gib:.2f} GiB ({precision}). '
                            f'Reiniciá el servidor para cambiar el presupuesto.'
                        )
                        return {'status': 'error', 'error': 'insufficient_capacity',
                                'precision': precision,
                                'budget_gib': round(budget_gib, 2),
                                'own_pool_gib': round(own_pool_gib, 2)}
                    # own_pool_gib es None (asignador sin límite observable) o
                    # suficiente: proseguir sin consultar nvidia-smi.
                else:
                    gpu = _gpu_info()
                    total_mib = gpu.get('vram_total_mb')
                    used_mib = gpu.get('vram_used_mb')
                    free_mib = (total_mib - used_mib) if (total_mib is not None and used_mib is not None) else None
                    required_gib = budget_gib + runtime_config.CUDA_CONTEXT_GIB + runtime_config.FREE_MARGIN_GIB
                    if total_mib is not None and free_mib is not None:
                        total_gib = total_mib / 1024.0
                        free_gib = free_mib / 1024.0
                        diag = {
                            'precision': precision,
                            'budget_gib': round(budget_gib, 2),
                            'required_free_gib': round(required_gib, 2),
                            'free_gib': round(free_gib, 2),
                            'total_gib': round(total_gib, 2),
                        }
                        if total_gib < budget_gib:
                            self.model_status = 'error'
                            self.last_error = (
                                f'la GPU tiene {total_gib:.2f} GiB, insuficiente para el presupuesto '
                                f'{budget_gib:.2f} GiB ({precision}). Probá BF16 (presupuesto '
                                f'{runtime_config.POOL_BUDGET_BF16_GIB:.1f} GiB) o el backend CPU.'
                            )
                            return {'status': 'error', 'error': 'insufficient_capacity', **diag}
                        if free_gib < required_gib:
                            self.model_status = 'error'
                            self.last_error = (
                                f'VRAM libre insuficiente: se necesitan ≈ {required_gib:.2f} GiB '
                                f'(presupuesto {budget_gib:.2f} GiB + {runtime_config.CUDA_CONTEXT_GIB:.1f} '
                                f'de contexto + margen) y hay {free_gib:.2f} GiB libres. '
                                f'Alternativas: reducir el presupuesto (--vram-budget), usar BF16 '
                                f'(--precision bf16) o liberar memoria de GPU.'
                            )
                            return {'status': 'error', 'error': 'insufficient_memory', **diag}

            self.loading = True
            self.model_status = 'loading'
            # Publicar el estado de carga de inmediato para que
            # /api/status muestre "loading" sin esperar el candado retenido.
            self._publish_snapshot()
            try:
                import jax
                if use_gpu:
                    try:
                        devs = jax.devices('gpu')
                        jax.config.update('jax_default_device', devs[0])
                        self._gpu_backend_initialized = True
                    except Exception:
                        pass  # cae a CPU (se informa en `device_effective`)
                self.engine = MRT3Engine(
                    checkpoint_path=str(CHECKPOINT),
                    encoder_path=str(ENCODER),
                    precision=precision,
                )
                self._precision_stats = dict(getattr(self.engine, '_precision_stats', {}))
                self.model_status = 'loaded'
                # Una carga con éxito limpia el error anterior (un
                # OOM obsoleto no debe quedar visible con el modelo cargado).
                self.last_error = None
                self.last_activity = time.time()
                self.effective_device = str(jax.devices()[0])
                return {
                    'status': 'loaded',
                    'device': self.effective_device,
                    'precision': precision,
                    'precision_stats': self._precision_stats,
                }
            except Exception as e:
                self.model_status = 'error'
                self.last_error = str(e)
                # Ante un fallo (p. ej. RESOURCE_EXHAUSTED) se liberan
                # cachés y se devuelve un error accionable con la causa real.
                try:
                    import jax
                    jax.clear_caches()
                except Exception:
                    pass
                import gc
                gc.collect()
                return {'status': 'error', 'error': str(e)}
            finally:
                self.loading = False
                self._publish_snapshot()

    def unload_model(self) -> dict:
        with self._lock:
            if self.session is not None:
                self.session = None
            self.session_info = {}
            self._transport = None
            asrv = self.audio_server
            self.audio_server = None
            self.engine = None
            self._precision_stats = {}
            self.effective_device = None
            self.model_status = 'unloaded'
            self.last_error = None
            self._publish_snapshot()
        # Cerrar la sesión de audio (hilos, socket, credenciales efímeras)
        # antes de dar por completada la descarga del modelo. Se detiene FUERA
        # del lock para no bloquear al worker de inferencia.
        if asrv is not None:
            asrv.stop()
        # Liberar de verdad los pesos dentro del proceso. Tras soltar
        # las referencias se recolectan ciclos (gc) y se limpian las cachés de
        # compilación de JAX (que retienen los parámetros en los ejecutables
        # compilados). Fuera del lock: operación potencialmente costosa.
        try:
            import jax
            jax.clear_caches()
        except Exception:
            pass
        import gc
        gc.collect()
        retained_gib = self._bytes_in_use_gib()
        note = ('el modelo se descargó, pero la VRAM puede no devolverse al '
                'sistema mientras el proceso del servidor siga vivo; para '
                'liberarla por completo reiniciá el servidor')
        result: dict = {'status': 'unloaded', 'note': note}
        if retained_gib is not None and retained_gib > 0.5:
            result['retained_gib'] = round(retained_gib, 2)
            result['note'] = (
                f'{note}. Quedan ≈ {retained_gib:.2f} GiB vivos en el asignador '
                f'JAX (bytes_in_use); si la recarga falla por OOM, reiniciá el '
                f'servidor.'
            )
        return result

    # ---------------------------------------------------------------- memoria
    def _pool_covers_budget(self, own_pool_gib: float | None, budget_gib: float) -> bool:
        """¿El límite del asignador JAX propio alcanza para el presupuesto solicitado?

        ``bytes_limit`` es ≈1,3 % inferior al presupuesto derivado de
        nvidia-smi, por lo que una comparación exacta rechaza recargas válidas. Se
        compara contra el presupuesto solicitado con una tolerancia del 3 %. Un
        presupuesto realmente incompatible difiere mucho más (6,5 vs 10,5 GiB =
        38 %), así que no queda enmascarado. Si ``own_pool_gib`` es ``None`` (sin
        límite observable, p. ej. CPU o telemetría ausente) no se puede concluir
        insuficiencia y se permite proceder; la carga real informará cualquier OOM.
        """
        if own_pool_gib is None:
            return True
        return own_pool_gib >= budget_gib * (1 - POOL_BUDGET_TOLERANCE)

    def _own_pool_limit_gib(self) -> float | None:
        """Límite del asignador JAX propio (bytes_limit) en GiB, o None.

        Solo es significativo cuando el backend GPU ya está inicializado (el
        pool propio ya está reservado). Distingue la reserva propia reutilizable
        de la memoria ocupada por terceros.
        """
        try:
            import jax
            devs = jax.devices('gpu')
            if not devs:
                return None
            stats = devs[0].memory_stats()
            limit = stats.get('bytes_limit')
            return limit / (1024 ** 3) if isinstance(limit, (int, float)) else None
        except Exception:
            return None

    def _bytes_in_use_gib(self) -> float | None:
        """Bytes vivos en el asignador JAX (bytes_in_use) en GiB, o None.

        Distingue A (tensores vivos) de B (retención del asignador) y C (NVML).
        No promete devolución de VRAM al sistema operativo (D).
        """
        try:
            import jax
            stats = jax.devices()[0].memory_stats()
            in_use = stats.get('bytes_in_use')
            return in_use / (1024 ** 3) if isinstance(in_use, (int, float)) else None
        except Exception:
            return None

    def _peak_bytes_in_use_gib(self) -> float | None:
        """Pico observado de bytes en uso en el asignador JAX (GiB), o None."""
        try:
            import jax
            stats = jax.devices()[0].memory_stats()
            peak = stats.get('peak_bytes_in_use')
            return peak / (1024 ** 3) if isinstance(peak, (int, float)) else None
        except Exception:
            return None

    def recover_memory(self) -> None:
        """Libera cachés JAX y recolecta basura tras un error de memoria.

        Pensado para llamarse FUERA del candado (operación costosa). Permite la
        recuperación tras un OOM.
        """
        try:
            import jax
            jax.clear_caches()
        except Exception:
            pass
        import gc
        gc.collect()

    def touch(self) -> None:
        self.last_activity = time.time()

    def check_idle(self) -> None:
        """Descarga automática opcional por inactividad."""
        if self.auto_unload_sec > 0 and self.engine is not None and self.session is None:
            if time.time() - self.last_activity > self.auto_unload_sec:
                self.unload_model()

    # ---------------------------------------------------------------- session
    def _has_active_transport(self) -> bool:
        """True si hay una sesión musical con transporte de audio en curso.

        No se considera abandonada una sesión solo por una interrupción breve de
        paquetes: el criterio es la existencia de sesión + transporte vinculado y
        en ejecución, no la actividad reciente.
        """
        return (self.session is not None and self.audio_server is not None
                and self.audio_server.running and self._transport is not None)

    def start_session(self, style=None, role=None, preset=None, cfg=None,
                      temperature=1.0, top_k=30, takeover: bool = False) -> dict:
        with self._lock:
            self.touch()
            if self.engine is None:
                return {'status': 'error', 'error': 'model_not_loaded'}
            # No sustituir por accidente una sesión musical con transporte
            # activo. Sustituir exige una acción deliberada (``takeover``).
            if not takeover and self._has_active_transport():
                return {'status': 'busy',
                        'detail': 'hay una sesión musical activa; '
                                  'para sustituirla usá takeover explícito'}
            presets = _load_presets()['presets']
            if preset and preset in presets:
                style = presets[preset].get('prompt', style)
                role = presets[preset].get('role', role)
            cfg = dict(cfg or self.engine.cfg_scales)
            self.session = self.engine.new_session(
                style=style, role=role, cfg_scales=cfg,
                temperature=temperature, top_k=top_k,
            )
            self.session_info = {
                'style': style, 'role': role, 'cfg': cfg,
                'temperature': temperature, 'top_k': top_k,
            }
            # Generar credenciales efímeras nuevas (identidad + clave de 256 bits)
            # y arrancar el transporte UDP de audio autenticado (v3).
            creds = generate_transport_credentials()
            self._transport = creds
            if self.audio_server is None:
                self.audio_server = AudioServer(
                    self, port=self.audio_port, host=self.audio_host)
            # Vincular la identidad de transporte v3 (nueva o reutilizando socket).
            self.audio_server.bind_transport(creds.stream_id, creds.session_key)
            self.audio_server.start()
            self.transport_sessions_started += 1
            self._publish_snapshot()
            return {'status': 'started', 'session': self.session_info,
                    'transport': creds.to_dict()}

    def reconnect_session(self) -> dict:
        """Reconexión autorizada del transporte: renueva identidad y clave.

        Preserva el motor de inferencia y el contexto musical: **no** recarga el
        modelo ni reinicia ``self.session``. Solo se renueva el plano de datos
        (identidad de transporte, credenciales efímeras, contadores y buffers).
        La socket UDP se reutiliza (el puerto no cambia); el destino de retorno
        se re-aprende del primer datagrama autenticado de la nueva generación.
        """
        with self._lock:
            self.touch()
            if self.engine is None:
                return {'status': 'error', 'error': 'model_not_loaded'}
            if self.session is None:
                # Sin contexto musical previo, una "reconexión" equivale a iniciar.
                return self.start_session()
            creds = generate_transport_credentials()
            self._transport = creds
            if self.audio_server is None:
                self.audio_server = AudioServer(
                    self, port=self.audio_port, host=self.audio_host)
                self.audio_server.bind_transport(creds.stream_id, creds.session_key)
                self.audio_server.start()
                self.transport_sessions_started += 1
            else:
                self.audio_server.reconnect(creds.stream_id, creds.session_key)
                self.transport_reconnects += 1
            self._publish_snapshot()
            return {'status': 'reconnected', 'session': self.session_info,
                    'transport': creds.to_dict()}

    def stop_session(self, stream_id: int | None = None) -> dict:
        """Detiene la sesión musical activa.

        ``stream_id`` (opcional) identifica la sesión que un cliente quiere cerrar
. Si se indica y no coincide con la identidad de transporte vigente,
        la sesión actual **no** se detiene (un cliente antiguo no debe cortar a una
        sesión que ya fue sustituida). La comprobación de identidad y la decisión
        de detener se realizan bajo el mismo candado (coherente frente a
        concurrencia). Sin ``stream_id`` (parada administrativa) se detiene siempre.
        """
        with self._lock:
            if stream_id is not None:
                current = self._transport.stream_id if self._transport is not None else None
                if current is not None and current != stream_id:
                    return {'status': 'not_current'}
            self.session = None
            self.session_info = {}
            self._transport = None
            asrv = self.audio_server
            self.audio_server = None
            self.transport_sessions_stopped += 1
            self._publish_snapshot()
        # No retener ``self._lock`` mientras se unen los hilos del
        # transporte: el worker de inferencia necesita el mismo candado para
        # terminar. Se detiene la instancia capturada (no ``self.audio_server``)
        # para que una sesión antigua no cierre recursos de una nueva.
        if asrv is not None:
            asrv.stop()
        return {'status': 'stopped'}

    def reset_session(self) -> dict:
        with self._lock:
            if self.session is not None:
                self.session.reset()
            return {'status': 'reset'}

    # --------------------------------------------------- coordinación
    def demo_active(self) -> bool:
        """True si la demo está en curso (lectura para rechazo rápido en la ruta).

        Demo y generación no pueden compartir TFLite. La demo retiene
        ``self._lock`` durante toda su ejecución; este flag permite rechazar una
        generación interactiva con 409 **sin bloquear** esperando el candado.
        """
        return self._demo_running

    def begin_demo(self) -> dict:
        """Reserva el motor para la demo de forma atómica y sin bloquear.

        Si una generación retiene el candado (o ya hay sesión/demo), devuelve un
        resultado de conflicto para responder 409 en lugar de esperar.
        """
        acquired = self._lock.acquire(blocking=False)
        if not acquired:
            return {'status': 'busy', 'error': 'offline_generation_active'}
        try:
            if self.engine is None:
                return {'status': 'error', 'error': 'model_not_loaded'}
            if self.session is not None:
                return {'status': 'busy', 'error': 'live_session_active'}
            if self._demo_running:
                return {'status': 'busy', 'error': 'demo_active'}
            self._demo_running = True
            self._publish_snapshot()
            return {'status': 'ok'}
        finally:
            self._lock.release()

    def end_demo(self) -> None:
        """Libera la reserva de la demo (idempotente)."""
        with self._lock:
            self._demo_running = False
            self._publish_snapshot()

    def acquire_generation_slot(self) -> bool:
        """Admite una generación interactiva dentro del límite acotado.

        Sin bloqueo: si se supera ``MAGENTA_MAX_CONCURRENT_GENERATIONS`` se rechaza
        con ``False`` para responder 429 antes de ocupar un hilo de control.
        """
        return self._generation_slots.acquire(blocking=False)

    def release_generation_slot(self) -> None:
        """Devuelve una plaza de generación admitida."""
        try:
            self._generation_slots.release()
        except ValueError:
            # Defensa: nunca liberar más plazas de las adquiridas.
            pass

    # -------------------------------------------------------------- inference
    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        # Medir por separado la espera del lock y la inferencia real.
        t_lock = time.monotonic()
        with self._lock:
            lock_wait = time.monotonic() - t_lock
            if self.session is None:
                return np.zeros((0, 2), np.float32)
            t0 = time.time()
            out = self.session.process(chunk)
            dt = time.time() - t0
            if out.num_samples:
                self.metrics['rtf'] = dt / (out.num_samples / SAMPLE_RATE)
                self.metrics['ms_per_frame'] = dt / (out.num_samples / 1920) * 1000
                self.metrics['lock_wait_ms'] = round(lock_wait * 1000, 3)
            self._publish_snapshot()
            return out.samples

    def generate_offline_audio(self, audio: np.ndarray, *, style=None, role=None,
                               cfg=None, temperature=1.0, top_k=30, seed=None,
                               pre_roll_sec: float = 0.0,
                               pre_roll_audio: np.ndarray | None = None,
                               require_idle: bool = False):
        """Genera acompañamiento offline desde audio ya cargado.

        Tratamiento común de memoria GPU para todas las rutas de generación
        offline: ante agotamiento levanta ``GenerationMemoryError`` con un mensaje
        accionable en español y actualiza ``last_error``; tras el éxito limpia
        ``last_error``. El detalle técnico se conserva en
        ``GenerationMemoryError.cause`` para los registros del servidor.

        ``require_idle=True`` (rutas interactivas) hace **atómica** la comprobación
        de disponibilidad y la reserva del motor, bajo el mismo ``self._lock`` que
        retiene la generación: si hay una sesión en vivo o una demo en curso, se
        rechaza con un conflicto estructurado **antes** de tocar el audio,
        en lugar de bloquear la sesión durante toda la generación.
        """
        with self._lock:
            self.touch()
            if self.engine is None:
                raise ModelNotLoadedError(
                    'el modelo no está cargado; cargalo antes de generar')
            if require_idle and self.session is not None:
                raise LiveSessionActiveError(
                    'hay una sesión musical en vivo; detenela antes de generar offline')
            if require_idle and self._demo_running:
                raise DemoActiveError(
                    'la demo está en curso; esperá a que termine antes de generar')
            self._offline_active += 1
            try:
                cfg = dict(cfg or self.engine.cfg_scales)
                try:
                    wav, _ = self.engine.generate(
                        input_audio=audio, style=style, role=role,
                        cfg_scales=cfg, temperature=temperature, top_k=top_k,
                        seed=seed, pre_roll_sec=pre_roll_sec,
                        pre_roll_audio=pre_roll_audio,
                    )
                except Exception as e:
                    if _is_oom(e):
                        budget_gib = self.runtime_config.effective_budget_gib()
                        precision = self.runtime_config.precision
                        detail = memory_exhausted_detail(budget_gib, precision)
                        # Last_error legible y accionable; el volcado técnico
                        # de XLA queda solo en los registros del servidor.
                        self.last_error = detail
                        self._publish_snapshot()
                        logger.error('generación offline agotó la memoria GPU: %s', e)
                        raise GenerationMemoryError(
                            code='gpu_memory_exhausted',
                            detail=detail,
                            cause=str(e),
                        ) from e
                    raise
                self.last_error = None
                self._publish_snapshot()
                return wav
            finally:
                self._offline_active -= 1

    def generate_offline(self, wav_path: Path, style=None, role=None, cfg=None,
                         temperature=1.0, top_k=30, record: bool = False,
                         require_idle: bool = False,
                         tempo_mode: str = 'auto', bpm=None,
                         pre_roll_beats: str | int = 'auto') -> tuple[np.ndarray, dict]:
        self.touch()
        if self.engine is None:
            raise ModelNotLoadedError(
                'el modelo no está cargado; cargalo antes de generar')
        # Un archivo de subida inválido responde 400 (no un 500 opaco).
        from server.audio_input import load_upload_audio
        audio, sr = load_upload_audio(wav_path)
        cfg = dict(cfg or self.engine.cfg_scales)
        # Tempo de referencia + pre-roll musical en pulsos. El BPM
        # (detectado o manual) solo dimensiona el pre-roll; el motor sigue el
        # pulso real del audio, sin cuantizar ni estirar.
        from audio.analysis import detect_tempo
        from audio.tempo import build_pre_roll
        detected = detect_tempo(audio, sr) if tempo_mode == 'auto' else None
        pre_roll_sec, pre_roll_audio, tempo_plan = build_pre_roll(
            audio, mode=tempo_mode, bpm=bpm, pre_roll_beats=pre_roll_beats,
            detected=detected)
        t0 = time.time()
        wav = self.generate_offline_audio(
            audio, style=style, role=role, cfg=cfg,
            temperature=temperature, top_k=top_k,
            pre_roll_sec=pre_roll_sec, pre_roll_audio=pre_roll_audio,
            require_idle=require_idle,
        )
        dt = time.time() - t0
        rtf = dt / wav.seconds if wav.seconds else float('inf')
        metrics = {'rtf': rtf, 'seconds': wav.seconds, 'tempo': tempo_plan}
        # Observación del pico del asignador (diagnóstico);
        # solo informativo y tolerante a CPU/ausencia de stats.
        peak_gib = self._peak_bytes_in_use_gib()
        if peak_gib is not None:
            metrics['peak_gib'] = round(peak_gib, 2)
        if record:
            from server.recording import record_session
            d = record_session(audio, wav.samples, {
                'model': 'mrt3_base', 'prompt': style, 'role': role,
                'cfg': cfg, 'temperature': temperature, 'top_k': top_k,
                'rtf': round(rtf, 4),
                'tempo': tempo_plan,
            })
            metrics['recording'] = d.name
        return wav.samples, metrics

    # ---------------------------------------------------------- disponibilidad
    def memory_status(self, gpu: dict) -> dict:
        """Vista de disponibilidad de memoria para la interfaz.

        Usa la **misma semántica** que la evaluación de carga en ``load_model``
        para no contradecirla: tras descargar el modelo, el pool propio de JAX
        permanece reservado y es reutilizable, de modo que la memoria libre
        externa (nvidia-smi) puede parecer insuficiente aunque la recarga sea
        posible. Distingue memoria libre externa, reserva propia reutilizable,
        modelo descargado, memoria realmente insuficiente y telemetría no
        disponible. No modifica la reserva ni la lógica de inferencia.
        """
        cfg = self.runtime_config
        budget_gib = cfg.effective_budget_gib()
        required_gib = budget_gib + runtime_config.CUDA_CONTEXT_GIB + runtime_config.FREE_MARGIN_GIB
        total_mib = gpu.get('vram_total_mb')
        used_mib = gpu.get('vram_used_mb')
        external_free_gib = ((total_mib - used_mib) / 1024.0
                             if (total_mib is not None and used_mib is not None) else None)
        reusable_pool_gib = self._own_pool_limit_gib() if self._gpu_backend_initialized else None

        result = {
            'model_loaded': self.model_status == 'loaded',
            'backend_initialized': self._gpu_backend_initialized,
            'budget_gib': round(budget_gib, 2),
            'required_free_gib': round(required_gib, 2),
            'external_free_gib': round(external_free_gib, 2) if external_free_gib is not None else None,
            'reusable_pool_gib': round(reusable_pool_gib, 2) if reusable_pool_gib is not None else None,
        }

        if reusable_pool_gib is not None:
            # Recarga: el pool propio se reutiliza; la memoria libre externa no
            # es la cifra relevante.
            if self._pool_covers_budget(reusable_pool_gib, budget_gib):
                result['reload'] = 'ok'
                result['line'] = (
                    f'VRAM del asignador reutilizable: {reusable_pool_gib:.2f} GiB · '
                    f'presupuesto {budget_gib:.2f} GiB (recarga posible)'
                )
            else:
                result['reload'] = 'insufficient_pool'
                result['line'] = (
                    f'Reserva propia {reusable_pool_gib:.2f} GiB inferior al '
                    f'presupuesto {budget_gib:.2f} GiB (reiniciá el servidor)'
                )
        elif external_free_gib is not None:
            # Primera carga: se compara la memoria libre externa con lo requerido.
            if external_free_gib < required_gib:
                result['reload'] = 'insufficient'
                result['line'] = (
                    f'VRAM libre: {external_free_gib:.2f} GiB · requerida ≈ '
                    f'{required_gib:.2f} GiB (insuficiente)'
                )
            else:
                result['reload'] = 'ok'
                result['line'] = (
                    f'VRAM libre: {external_free_gib:.2f} GiB · requerida ≈ '
                    f'{required_gib:.2f} GiB'
                )
        else:
            result['reload'] = 'telemetry_unavailable'
            result['line'] = 'Telemetría de VRAM no disponible'

        return result

    # ------------------------------------------------------------------ status
    def _build_status_snapshot(self) -> dict:
        """Construye la instantánea coherente del estado (bajo ``self._lock``).

        Los diccionarios se copian (no se exponen referencias mutables). ``audio``
        no forma parte de la instantánea: se lee directamente en ``status`` desde
        el ``AudioServer`` (objeto independiente, no gobernado por el candado de
        inferencia del gestor).
        """
        return {
            'model': self.model_status,
            'loading': self.loading,
            'session_active': self.session is not None,
            'session': dict(self.session_info),
            'metrics': dict(self.metrics),
            'last_error': self.last_error,
            # Ciclo de vida de la sesión de transporte. No se expone la
            # clave efímera ni la identidad completa: solo presencia y contadores.
            'transport_active': self._transport is not None,
            'transport_sessions_started': self.transport_sessions_started,
            'transport_sessions_stopped': self.transport_sessions_stopped,
            'transport_reconnects': self.transport_reconnects,
        }

    def _publish_snapshot(self) -> None:
        """Publica una instantánea fresca del estado (bajo ``self._lock``).

        Los mutadores la invocan al terminar de cambiar el estado, de modo que
        ``status`` nunca necesita esperar el candado de inferencia para obtener
        una vista coherente y actualizada.
        """
        with self._status_lock:
            self._status_snapshot = self._build_status_snapshot()

    def _refresh_snapshot_best_effort(self) -> None:
        """Renueva la instantánea y aplica el auto-unload solo si el candado está libre.

        No espera el candado de inferencia. Durante una generación
        offline (que retiene el candado decenas de segundos) o un streaming con
        cola, devuelve sin tocar el estado y ``status`` usa la última instantánea
        publicada por los mutadores (datos coherentes, potencialmente ligeramente
        antiguos). Nunca se leen campos compartidos sin sincronización.
        """
        got = self._lock.acquire(timeout=STATUS_LOCK_TIMEOUT)
        if got:
            try:
                self.check_idle()
                self._publish_snapshot()
            finally:
                self._lock.release()

    def status(self) -> dict:
        self._refresh_snapshot_best_effort()
        with self._status_lock:
            s = dict(self._status_snapshot)
        # `audio` se lee directamente: el AudioServer es un objeto independiente
        # (su estado lo actualizan sus propios hilos, no el candado del gestor).
        s['audio'] = self.audio_server.status() if self.audio_server else {}
        # Datos complementarios FUERA del candado de inferencia (no deben
        # bloquear ni al worker de inferencia ni a una generación en curso).
        s['model_ready'] = None
        s['model_hint'] = None
        # nvidia-smi FUERA del lock: no bloquear el worker de inferencia.
        s['gpu'] = _gpu_info()
        # Disponibilidad de memoria con la misma semántica que la
        # evaluación de carga, para que la interfaz no muestre un aviso de
        # insuficiencia erróneo tras descargar el modelo.
        s['memory'] = self.memory_status(s['gpu'])
        readiness = model_readiness()
        s['model_ready'] = readiness.get('ready', False)
        s['model_hint'] = readiness.get('hint')
        s['models_dir'] = readiness.get('models_dir')
        s.update(_legacy_recordings_hint())
        # Diagnóstico de configuración solicitada vs. efectiva.
        s['runtime'] = runtime_config.runtime_diagnostic(
            self.runtime_config,
            effective_device=self.effective_device,
            gpu_info=s['gpu'],
        )
        s['precision_stats'] = self._precision_stats
        return s


def _gpu_info() -> dict:
    from server.resources import gpu_info
    return gpu_info()


# Reexportados de ``server.generation_errors`` por compatibilidad con las rutas y
# las pruebas existentes (centralizan el tratamiento de OOM).
from server.generation_errors import (  # noqa: E402
    DemoActiveError,
    GenerationMemoryError,
    LiveSessionActiveError,
    ModelNotLoadedError,
    TooManyGenerationsError,
    memory_exhausted_detail,
    memory_exhausted_hint,
)


def _is_oom(exc: BaseException) -> bool:
    """Detecta agotamiento de memoria de JAX/XLA o del intérprete."""
    from server.generation_errors import is_oom
    return is_oom(exc)


manager = SessionManager()
job_queue = JobQueue(manager, versions_dir())
project_store = ProjectStore(projects_dir())
generation_manager = GenerationManager(manager, api_v1_dir())
demo_player = DemoPlayer(manager, demo_dir())
pairing = PairingManager()
device_sessions = DeviceSessionStore()

# Documentación interactiva desactivable.
_disable_docs = os.environ.get('MAGENTA_DISABLE_DOCS', '') == '1'

app = FastAPI(
    title='Pulso API',
    version=SOFTWARE_VERSION,
    docs_url=None if _disable_docs else '/docs',
    redoc_url=None if _disable_docs else '/redoc',
    openapi_url=None if _disable_docs else '/openapi.json',
    # Denegado por defecto: toda ruta exige el token salvo las listadas arriba.
    dependencies=[Depends(require_auth)],
)
app.include_router(build_router(manager, generation_manager, api_keys))


if not _disable_docs:
    @app.middleware('http')
    async def _protect_docs(request: Request, call_next):
        """Protege la documentación interactiva con el token de administración.

        Las rutas de documentación no heredan las dependencias de la aplicación,
        por lo que se protegen aquí explícitamente (política de acceso explícita:
        requieren el token, como cualquier recurso no listado como público).
        """
        if request.scope.get('path', '') in DOCS_PATHS:
            token = _extract_bearer(request.headers.get('authorization'))
            if not _verify_admin_token(token):
                return JSONResponse(
                    {'detail': 'credencial requerida'}, status_code=401,
                    headers={'WWW-Authenticate': 'Bearer'})
        return await call_next(request)


# Se añade al final para que sea el middleware más externo: la autenticación y el
# límite se deciden antes de leer el cuerpo.
app.add_middleware(EarlyAuthLimitMiddleware)


class LoadRequest(BaseModel):
    use_gpu: bool = True


class SessionRequest(BaseModel):
    style: str | None = None
    role: str | None = None
    preset: str | None = None
    cfg: dict[str, float] | None = None
    temperature: float = 1.0
    top_k: int = 30
    # Sustitución deliberada de una sesión musical activa.
    takeover: bool = False


@app.get('/', response_class=HTMLResponse)
def index():
    return (ROOT / 'frontend' / 'index.html').read_text()


@app.get('/api/status')
def status(authorization: str | None = Header(default=None)):
    """Estado del servidor. Añade ``is_primary_admin`` para que el frontend
    muestre las funciones administrativas solo al administrador principal.
    """
    s = manager.status()
    s['is_primary_admin'] = _is_primary_admin(_extract_bearer(authorization))
    return s


@app.get('/api/presets')
def presets():
    return _load_presets()


@app.get('/api/profiles')
def profiles():
    """Lista los perfiles de interpretación."""
    try:
        return json.loads((config_dir() / 'profiles.json').read_text())
    except Exception:
        return {'profiles': {}}


@app.get('/api/simple_controls')
def simple_controls():
    """Controles simples (modo simple) con mapeo a parámetros reales."""
    try:
        return json.loads((config_dir() / 'simple_controls.json').read_text())
    except Exception:
        return {'controls': {}, 'restore': {}}


@app.post('/api/model/load')
def model_load(req: LoadRequest):
    return manager.load_model(use_gpu=req.use_gpu)


@app.post('/api/model/unload')
def model_unload():
    return manager.unload_model()


@app.post('/api/session/start')
def session_start(req: SessionRequest):
    # Política de exclusión GPU: no iniciar sesión en vivo con generación offline en curso.
    if generation_manager.has_active_jobs():
        return {'status': 'error', 'error': 'offline_generation_active'}
    # La demo usa el motor en tiempo real; no competir con ella.
    if manager.demo_active():
        return {'status': 'error', 'error': 'demo_active'}
    result = manager.start_session(
        style=req.style, role=req.role, preset=req.preset, cfg=req.cfg,
        temperature=req.temperature, top_k=req.top_k, takeover=req.takeover,
    )
    # Sesión musical activa sin sustitución deliberada -> 409.
    if result.get('status') == 'busy':
        raise HTTPException(status_code=409, detail=result.get('detail', 'sesión activa'))
    return result


@app.post('/api/session/stop')
def session_stop(payload: dict | None = Body(default=None)):
    """Detiene la sesión musical.

    El cuerpo es opcional (compatibilidad con la parada administrativa sin cuerpo).
    Si se indica ``stream_id``, la parada solo se aplica si esa identidad coincide
    con la sesión vigente: el flujo de la identidad no sustituye a la
    autorización (la ruta sigue exigiendo el token de administración).
    """
    stream_id = None
    if payload and payload.get('stream_id'):
        try:
            stream_id = int(str(payload['stream_id']), 16)
        except ValueError:
            raise HTTPException(status_code=400, detail='stream_id inválido')
    return manager.stop_session(stream_id=stream_id)


@app.post('/api/session/reset')
def session_reset():
    return manager.reset_session()


@app.post('/api/session/reconnect')
def session_reconnect():
    """Renueva la identidad y credenciales del transporte UDP (reconexión).

    Exige el token de administración (plano de control autenticado). No recarga
    el modelo ni reinicia el contexto musical: solo renueva el transporte.
    """
    return manager.reconnect_session()


@app.post('/api/generate')
def generate(file: UploadFile = File(...), style: str | None = None,
             role: str | None = None, record: bool = False,
             tempo_mode: str = 'auto', bpm: float | None = None,
             pre_roll_beats: str = 'auto'):
    # Rol inexistente responde 400 (no un 500 desde el motor).
    validate_role(role)
    # Contrato musical (400 ante valores fuera de rango).
    validate_tempo_params(tempo_mode, bpm, pre_roll_beats)
    tmp = save_upload(file)
    # Admisión acotada ANTES de ocupar un hilo de control con la generación.
    if not manager.acquire_generation_slot():
        tmp.unlink(missing_ok=True)
        return JSONResponse(status_code=429, content={
            'error': 'too_many_generations',
            'detail': ('demasiadas generaciones concurrentes; '
                       'esperá a que termine alguna y reintentá'),
        })
    try:
        samples, metrics = manager.generate_offline(
            tmp, style=style, role=role, record=record, require_idle=True,
            tempo_mode=tempo_mode, bpm=bpm, pre_roll_beats=pre_roll_beats)
        import io
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, samples, SAMPLE_RATE, format='WAV')
        from fastapi.responses import Response
        align = alignment_metadata()
        headers = {'X-RTF': str(round(metrics['rtf'], 4)),
                   'X-Seconds': str(round(metrics['seconds'], 3)),
                   # Compensación temporal aplicada a la salida.
                   'X-Alignment-Ms': str(align['applied_ms']),
                   'X-Alignment-Frames': str(align['applied_frames'])}
        if metrics.get('recording'):
            headers['X-Recording'] = metrics['recording']
        if metrics.get('tempo'):
            # Parámetros efectivos de tempo/pre-roll (informativo).
            headers['X-Tempo-Mode'] = str(metrics['tempo']['mode'])
            headers['X-Pre-Roll-Beats'] = str(
                metrics['tempo']['pre_roll']['beats_effective'])
            headers['X-Pre-Roll-Seconds'] = str(
                metrics['tempo']['pre_roll']['seconds_effective'])
        return Response(content=buf.getvalue(), media_type='audio/wav', headers=headers)
    except (LiveSessionActiveError, DemoActiveError, ModelNotLoadedError) as e:
        # Conflicto estructurado (409), nunca un 500 ni interferir
        # con el audio en vivo.
        return JSONResponse(status_code=e.http_status, content=e.as_body())
    except GenerationMemoryError as e:
        # Error estructurado de memoria (507), nunca un HTTP 500
        # vacío. `last_error` ya quedó actualizado en `generate_offline_audio`
        # con un mensaje legible; el detalle técnico va a los registros. Se
        # libera lo parcialmente asignado para permitir la recuperación.
        manager.recover_memory()
        return JSONResponse(status_code=507, content={
            'error': 'gpu_memory_exhausted',
            'detail': e.detail,
            'recoverable': True,
            'hint': memory_exhausted_hint(manager.runtime_config.precision),
        })
    finally:
        manager.release_generation_slot()
        tmp.unlink(missing_ok=True)


@app.get('/api/recordings')
def recordings():
    from server.recording import list_recordings
    return list_recordings()


# ------------------------------------------------------------------ modo demo
@app.post('/api/demo/start')
async def demo_start(file: UploadFile = File(...), style: str | None = None,
                     role: str | None = None):
    """Inicia el modo demo: un WAV actúa como instrumento virtual (reloj real).

    Reserva el motor de forma atómica y sin bloquear. Si hay una
    generación o una sesión en curso, responde 409 en lugar de fallar dentro del
    intérprete TFLite o de esperar a que termine la generación.
    """
    tmp = save_upload(file)
    try:
        # Rol inexistente responde 400 (no un fallo interno del motor).
        validate_role(role)
        if manager.engine is None:
            return JSONResponse({'error': 'model_not_loaded',
                                 'detail': 'el modelo no está cargado'}, status_code=409)
        reservation = manager.begin_demo()
        if reservation.get('status') != 'ok':
            status = 409 if reservation.get('status') == 'busy' else 409
            return JSONResponse(
                {'error': reservation.get('error', 'demo_conflict'),
                 'detail': 'no se puede iniciar la demo ahora: hay una generación '
                           'o una sesión en curso'}, status_code=status)
        try:
            return demo_player.start(tmp, style or 'bass', role or 'bass')
        except soundfile.LibsndfileError:
            # Archivo inválido -> 400 sin exponer rutas; liberar la reserva.
            manager.end_demo()
            return JSONResponse(
                {'error': 'invalid_audio',
                 'detail': 'archivo de audio inválido o no reconocido'},
                status_code=400)
    finally:
        tmp.unlink(missing_ok=True)


@app.get('/api/demo/status')
def demo_status():
    return demo_player.status()


@app.post('/api/demo/stop')
def demo_stop():
    return demo_player.stop()


@app.get('/api/export')
def export_list():
    from server.export import list_exportable
    return list_exportable()


@app.get('/api/export/{kind}/{name}')
def export_dir(kind: str, name: str, fmt: str = 'wav', bit_depth: str = 'PCM_16',
               sample_rate: int = 48000):
    import shutil
    from fastapi.responses import FileResponse
    from starlette.background import BackgroundTask
    from server.export import resolve_export_dir, build_export_zip

    fmt = fmt if fmt in ('wav', 'flac') else 'wav'
    bit_depth = bit_depth if bit_depth in ('PCM_16', 'PCM_24', 'FLOAT') else 'PCM_16'
    sample_rate = sample_rate if sample_rate in (44100, 48000) else 48000

    src = resolve_export_dir(kind, name)
    if src is None:
        return JSONResponse({'error': 'not_found'}, status_code=404)

    try:
        zip_path, tmpdir, count = build_export_zip(src, fmt, bit_depth, sample_rate)
    except Exception:
        # Error genérico: sin rutas internas ni detalles de la excepción.
        return JSONResponse({'error': 'export_failed'}, status_code=500)

    if count == 0:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return JSONResponse({'error': 'not_found'}, status_code=404)

    return FileResponse(
        zip_path,
        media_type='application/zip',
        filename=f'{name}.zip',
        background=BackgroundTask(lambda: shutil.rmtree(tmpdir, ignore_errors=True)),
    )


@app.post('/api/generate_versions')
async def generate_versions(file: UploadFile = File(...), style: str | None = None,
                            role: str | None = None, n: int = 3,
                            tempo_mode: str = 'auto', bpm: float | None = None,
                            pre_roll_beats: str = 'auto'):
    """Genera N versiones (semillas 0..n-1) como trabajo en segundo plano."""
    from server.audio_input import load_upload_audio
    # Rol inexistente responde 400 (no un fallo interno del motor).
    validate_role(role)
    validate_tempo_params(tempo_mode, bpm, pre_roll_beats)
    # Un trabajo nuevo no debe admitirse si interferiría con una
    # sesión en vivo o con la demo (que usan el motor en tiempo real).
    if manager.session is not None:
        return JSONResponse(status_code=409, content={
            'error': 'live_session_active',
            'detail': 'hay una sesión musical en vivo; detenela antes de generar versiones',
        })
    if manager.demo_active():
        return JSONResponse(status_code=409, content={
            'error': 'demo_active',
            'detail': 'la demo está en curso; esperá a que termine antes de generar versiones',
        })
    if manager.engine is None:
        return JSONResponse(status_code=409, content={
            'error': 'model_not_loaded',
            'detail': 'el modelo no está cargado; cargalo antes de generar versiones',
        })
    tmp = save_upload(file)
    try:
        audio, sr = load_upload_audio(tmp)
        n = max(1, min(n, 10))
        # Resolver el pre-roll en pulsos UNA vez y pasarlo resuelto
        # al trabajo en segundo plano (sin volver a analizar ni recortar).
        from audio.analysis import detect_tempo
        from audio.tempo import build_pre_roll
        detected = detect_tempo(audio, sr) if tempo_mode == 'auto' else None
        pre_roll_sec, pre_roll_audio, tempo_plan = build_pre_roll(
            audio, mode=tempo_mode, bpm=bpm, pre_roll_beats=pre_roll_beats,
            detected=detected)
        job_id = job_queue.submit(audio, sr, style or 'bass', role or 'bass',
                                  manager.engine.cfg_scales if manager.engine else None,
                                  manager.engine.temperature if manager.engine else 1.0,
                                  manager.engine.top_k if manager.engine else 30,
                                  n, pre_roll_sec=pre_roll_sec,
                                  pre_roll_audio=pre_roll_audio,
                                  tempo_plan=tempo_plan)
        return {'job_id': job_id}
    finally:
        tmp.unlink(missing_ok=True)


@app.get('/api/jobs')
def jobs():
    return job_queue.list()


@app.get('/api/jobs/{job_id}')
def job_status(job_id: str):
    j = job_queue.get(job_id)
    return j if j is not None else JSONResponse({'error': 'not_found'}, status_code=404)


@app.post('/api/jobs/{job_id}/cancel')
def job_cancel(job_id: str):
    return {'cancelled': job_queue.cancel(job_id)}


@app.get('/api/jobs/{job_id}/versions/{n}')
def job_version(job_id: str, n: int):
    from fastapi.responses import FileResponse
    j = job_queue.get(job_id)
    if j is None:
        return JSONResponse({'error': 'not_found'}, status_code=404)
    path = (job_queue.out_dir / job_id / f'version_{n:02d}.wav').resolve()
    if not path.is_file():
        return JSONResponse({'error': 'not_found'}, status_code=404)
    return FileResponse(path)


# ------------------------------------------------------------------ proyectos
class ProjectCreate(BaseModel):
    name: str


class ProjectPatch(BaseModel):
    name: str | None = None
    favorite: bool | None = None


@app.get('/api/projects')
def projects():
    return project_store.list()


@app.post('/api/projects')
def project_create(req: ProjectCreate):
    return project_store.create(req.name or 'proyecto')


@app.get('/api/projects/{pid}')
def project_get(pid: str):
    m = project_store.get(pid)
    return m if m is not None else JSONResponse({'error': 'not_found'}, status_code=404)


@app.patch('/api/projects/{pid}')
def project_patch(pid: str, req: ProjectPatch):
    m = None
    if req.name is not None:
        m = project_store.rename(pid, req.name)
    if req.favorite is not None:
        m = project_store.favorite(pid, req.favorite)
    return m if m is not None else JSONResponse({'error': 'not_found'}, status_code=404)


@app.post('/api/projects/{pid}/duplicate')
def project_duplicate(pid: str):
    try:
        m = project_store.duplicate(pid)
    except Exception:
        # Error controlado: sin detalles internos y sin copia parcial.
        return JSONResponse({'error': 'duplicate_failed'}, status_code=500)
    return m if m is not None else JSONResponse({'error': 'not_found'}, status_code=404)


@app.delete('/api/projects/{pid}')
def project_delete(pid: str):
    if not project_store.valid_id(pid):
        return JSONResponse({'error': 'not_found'}, status_code=404)
    return {'deleted': project_store.delete(pid)}


@app.post('/api/projects/{pid}/original')
async def project_original(pid: str, file: UploadFile = File(...)):
    from server.audio_input import load_upload_audio
    tmp = save_upload(file)
    try:
        audio, sr = load_upload_audio(tmp)
        m = project_store.add_original(pid, audio, sr)
        return m if m is not None else JSONResponse({'error': 'not_found'}, status_code=404)
    finally:
        tmp.unlink(missing_ok=True)


@app.post('/api/projects/{pid}/layers')
def project_add_layer(pid: str, role: str = 'bass', prompt: str | None = None,
                      seed: int = 0, tempo_mode: str = 'auto',
                      bpm: float | None = None, pre_roll_beats: str = 'auto'):
    """Genera una capa (rol) a partir del original y la guarda en el proyecto."""
    from audio.io import load_audio_mono_to_stereo
    validate_tempo_params(tempo_mode, bpm, pre_roll_beats)
    m = project_store.get(pid)
    if m is None:
        return JSONResponse({'error': 'not_found'}, status_code=404)
    if 'original' not in m:
        return JSONResponse({'error': 'proyecto sin original'}, status_code=400)
    if manager.engine is None:
        return JSONResponse({'error': 'model_not_loaded',
                             'detail': 'el modelo no está cargado'}, status_code=409)
    orig_path = project_store.original_path(pid)
    if orig_path is None or not orig_path.is_file():
        return JSONResponse({'error': 'not_found'}, status_code=404)
    audio, sr = load_audio_mono_to_stereo(str(orig_path))
    # Pre-roll musical en pulsos (antes era un fijo de 3 s).
    from audio.analysis import detect_tempo
    from audio.tempo import build_pre_roll
    detected = detect_tempo(audio, sr) if tempo_mode == 'auto' else None
    pre_roll_sec, pre_roll_audio, tempo_plan = build_pre_roll(
        audio, mode=tempo_mode, bpm=bpm, pre_roll_beats=pre_roll_beats,
        detected=detected)
    # Admisión acotada antes de ocupar un hilo con la generación.
    if not manager.acquire_generation_slot():
        return JSONResponse(status_code=429, content={
            'error': 'too_many_generations',
            'detail': ('demasiadas generaciones concurrentes; '
                       'esperá a que termine alguna y reintentá'),
        })
    try:
        # Mismo manejo de memoria GPU que `/api/generate` (507 estructurado,
        # nunca un 500 vacío). Rechazo atómico si hay sesión o demo.
        wav = manager.generate_offline_audio(
            audio, style=prompt or role, role=role, seed=seed,
            pre_roll_sec=pre_roll_sec, pre_roll_audio=pre_roll_audio,
            require_idle=True)
    except (LiveSessionActiveError, DemoActiveError, ModelNotLoadedError) as e:
        return JSONResponse(status_code=e.http_status, content=e.as_body())
    except GenerationMemoryError as e:
        manager.recover_memory()
        return JSONResponse(status_code=507, content={
            'error': 'gpu_memory_exhausted',
            'detail': e.detail,
            'recoverable': True,
            'hint': memory_exhausted_hint(manager.runtime_config.precision),
        })
    finally:
        manager.release_generation_slot()
    m = project_store.add_layer(pid, wav.samples, role, prompt or role, seed,
                                params={'alignment': alignment_metadata(),
                                        'tempo': tempo_plan})
    return m


@app.get('/api/projects/{pid}/files/{filename}')
def project_file(pid: str, filename: str):
    from fastapi.responses import FileResponse
    path = project_store.file_path(pid, filename)
    if path is None or not path.is_file():
        return JSONResponse({'error': 'not_found'}, status_code=404)
    return FileResponse(path)


@app.post('/api/analyze')
async def analyze(file: UploadFile = File(...)):
    """Análisis musical previo de un WAV (BPM, tonalidad, duración, densidad).

    El trabajo pesado (decodificación + análisis con librosa) se
    ejecuta en ``asyncio.to_thread`` con concurrencia acotada, de modo que el
    event loop no se bloquea mientras se analiza un audio largo.
    """
    from server.audio_input import load_upload_audio
    tmp = save_upload(file)
    try:
        async with _ANALYSIS_SLOTS:
            audio, sr = await asyncio.to_thread(load_upload_audio, tmp)
            from audio.analysis import analyze as analyze_sig
            r = await asyncio.to_thread(analyze_sig, audio, sr)
            r['duration_sec'] = round(audio.shape[0] / sr, 2)
            return r
    finally:
        tmp.unlink(missing_ok=True)


@app.get('/api/demos')
def demos():
    """Lista las demostraciones musicales (recordings/demos/)."""
    from server.recording import RECORDINGS_DIR
    demos_dir = RECORDINGS_DIR / 'demos'
    if not demos_dir.exists():
        return []
    out = []
    for d in sorted(demos_dir.iterdir()):
        if not d.is_dir():
            continue
        meta = {}
        mf = d / 'metadata.json'
        if mf.exists():
            try:
                meta = json.loads(mf.read_text())
            except Exception:
                pass
        files = sorted(p.name for p in d.iterdir() if p.suffix == '.wav')
        out.append({'name': d.name, 'metadata': meta, 'files': files})
    return out


@app.get('/api/demos/{name}/{filename}')
def demo_file(name: str, filename: str):
    from fastapi.responses import FileResponse
    from server.recording import RECORDINGS_DIR
    path = (RECORDINGS_DIR / 'demos' / name / filename).resolve()
    base = (RECORDINGS_DIR / 'demos').resolve()
    if not path.is_file() or base not in path.parents:
        return JSONResponse({'error': 'not_found'}, status_code=404)
    return FileResponse(path)


@app.get('/api/demos_corregidas')
def demos_corregidas():
    from server.recording import RECORDINGS_DIR
    d = RECORDINGS_DIR / 'demos_corregidas'
    if not d.exists():
        return []
    out = []
    for sub in sorted(d.iterdir()):
        if sub.is_dir():
            out.append({'name': sub.name,
                        'files': sorted(p.name for p in sub.iterdir() if p.suffix == '.wav')})
    return out


@app.get('/api/demos_corregidas/{name}/{filename}')
def demo_corregida_file(name: str, filename: str):
    from fastapi.responses import FileResponse
    from server.recording import RECORDINGS_DIR
    path = (RECORDINGS_DIR / 'demos_corregidas' / name / filename).resolve()
    base = (RECORDINGS_DIR / 'demos_corregidas').resolve()
    if not path.is_file() or base not in path.parents:
        return JSONResponse({'error': 'not_found'}, status_code=404)
    return FileResponse(path)


@app.get('/api/recordings/{dir}/{filename}')
def recording_file(dir: str, filename: str):
    from fastapi.responses import FileResponse
    from server.recording import RECORDINGS_DIR
    path = (RECORDINGS_DIR / dir / filename).resolve()
    if not path.is_file() or RECORDINGS_DIR.resolve() not in path.parents:
        return JSONResponse({'error': 'not_found'}, status_code=404)
    return FileResponse(path)


# ------------------------------------------------------ vinculación
class PairRedeemRequest(BaseModel):
    code: str


@app.post('/api/pair', dependencies=[Depends(require_primary_admin)])
def pair_issue(request: Request):
    """Genera un enlace de vinculación de un solo uso (solo administrador principal).

    Reservado al token administrativo permanente: un dispositivo vinculado
    o recordado no puede emitir códigos. El código viaja en el fragmento de la URL
    (nunca llega al servidor) y no se registra en logs.
    """
    out = pairing.issue()
    code = out['code']
    # Dirección del enlace: la externa configurada explícitamente o, si
    # no existe, el origen de la propia petición. Nunca se confía en cabeceras
    # del navegador para construir un enlace "remoto" utilizable desde otro equipo.
    external = _external_base_url()
    if external:
        base = external
    else:
        scheme = request.url.scheme
        netloc = request.url.netloc
        base = f'{scheme}://{netloc}'
    pairing_url = f'{base}/#pair={code}'
    return {'pairing_url': pairing_url, 'expires_in': out['expires_in'],
            'loopback': _url_is_loopback(pairing_url),
            'external_configured': external is not None}


@app.post(PAIRING_REDEEM_PATH)
def pair_redeem(req: PairRedeemRequest):
    """Canjea un código de vinculación y produce una sesión de dispositivo.

    El código es la credencial (de un solo uso y corta duración). Se consume
    aunque luego el cliente no use la credencial resultante. **Nunca** se entrega
    el token administrativo permanente: el dispositivo recibe una credencial
    propia, independiente y revocable (``device_sessions``), identificable en
    ``/api/session/devices``. Nunca se registra el código ni la credencial.
    """
    if not pairing.redeem(req.code):
        raise HTTPException(status_code=401, detail='vinculación inválida o vencida')
    out = device_sessions.mint('dispositivo vinculado')
    return {'id': out['id'], 'token': out['token'], 'expires_at': out['expires_at']}


# ------------------------------------------------ dispositivos recordados
class RememberRequest(BaseModel):
    label: str = ''


@app.post('/api/session/remember', dependencies=[Depends(require_primary_admin)])
def session_remember(req: RememberRequest):
    """Crea una sesión de dispositivo recordado (solo administrador principal).

    El token de la sesión se devuelve una vez. Reservada al token administrativo
    permanente: una sesión de dispositivo no puede crear nuevas sesiones.
    """
    out = device_sessions.mint(req.label)
    return {'id': out['id'], 'token': out['token'], 'expires_at': out['expires_at']}


@app.get('/api/session/devices', dependencies=[Depends(require_primary_admin)])
def session_devices():
    """Lista los dispositivos recordados (sin exponer sus tokens).

    Reservada al administrador principal: un dispositivo vinculado o
    recordado no debe recibir funciones administrativas reservadas.
    """
    return device_sessions.list()


@app.delete('/api/session/devices/{session_id}')
def session_device_revoke(session_id: str,
                          authorization: str | None = Header(default=None)):
    """Revoca un dispositivo.

    - El administrador principal puede revocar cualquier dispositivo.
    - Una sesión de dispositivo solo puede revocarse **a sí misma** (cierre de
      sesión/desvinculación); no puede revocar a otros.
    """
    token = _extract_bearer(authorization)
    if not _verify_admin_token(token):
        raise HTTPException(status_code=401, detail='credencial requerida')
    if not _is_primary_admin(token):
        sess = device_sessions.verify(token)
        if sess is None or sess['id'] != session_id:
            raise HTTPException(
                status_code=403,
                detail='solo el administrador principal puede revocar otros dispositivos')
    return {'revoked': device_sessions.revoke(session_id)}


@app.delete('/api/session/devices', dependencies=[Depends(require_primary_admin)])
def session_devices_revoke_all():
    """Revoca todos los dispositivos vinculados/recordados.

    Reservada al administrador principal. No afecta a las claves de API (que son
    independientes del token administrativo).
    """
    device_sessions.revoke_all()
    return {'revoked_all': True}


@app.websocket('/ws')
async def ws(websocket: WebSocket):
    """Telemetría en tiempo real. Autentica con el primer mensaje de la conexión.

    No se envía ningún dato protegido antes de completar la autenticación. Si el
    cliente no envía una credencial válida en ``WS_AUTH_TIMEOUT`` segundos, se
    cierra la conexión (código 1008, violación de política).
    """
    await websocket.accept()
    try:
        try:
            message = await asyncio.wait_for(websocket.receive_text(),
                                             timeout=WS_AUTH_TIMEOUT)
        except asyncio.TimeoutError:
            await websocket.send_json({'type': 'auth_required'})
            await websocket.close(code=1008)
            return
        token = _ws_token(message)
        if not _verify_admin_token(token):
            await websocket.send_json({'type': 'auth_error'})
            await websocket.close(code=1008)
            return
        await websocket.send_json({'type': 'auth_ok'})
        while True:
            # Si la credencial se revoca (dispositivo o token) mientras la
            # conexión sigue abierta, se cierra en la siguiente iteración, de
            # modo que no sigue entregando datos protegidos.
            if not _verify_admin_token(token):
                await websocket.close(code=1008)
                return
            # Consultar el estado en un hilo aparte para no bloquear
            # el event loop mientras una generación retiene el candado de
            # inferencia. `manager.status` ya usa la instantánea publicada.
            ws_status = await asyncio.to_thread(manager.status)
            ws_status['is_primary_admin'] = _is_primary_admin(token)
            await websocket.send_json(ws_status)
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass


def _generate_token() -> str:
    """Genera un token de administración aleatorio de alta entropía."""
    return secrets.token_urlsafe(16)


def _read_token_file() -> str | None:
    """Lee el token persistente (XDG) si existe y no está vacío; si no, None.

    Nunca escribe. No lee el antiguo ``.auth_token`` del repositorio.
    """
    try:
        p = auth_token_path()
        if p.exists():
            value = p.read_text().strip()
            if value:
                return value
    except OSError:
        pass
    return None


def ensure_auth_token(rotate: bool = False) -> str:
    """Resuelve el token de administración de forma **estable**.

    - Con ``MAGENTA_AUTH_TOKEN`` definido (y sin rotación): se usa ese valor.
    - Si no, se reutiliza el token persistente (XDG) cuando existe.
    - Si no existe (primera inicialización), se genera uno nuevo y se persiste.
    - Con ``rotate=True`` se genera y persiste uno nuevo, invalidando el anterior.

    La primera inicialización del almacenamiento nuevo **no** reutiliza el
    ``.auth_token`` antiguo del repositorio: se distingue de una migración
    autorizada (que solo la haría el propietario, ver
    ``docs/authentication.md``).
    """
    global AUTH_TOKEN
    env_token = os.environ.get('MAGENTA_AUTH_TOKEN')
    existing = _read_token_file()

    if env_token and not rotate:
        AUTH_TOKEN = env_token
    elif existing and not rotate:
        AUTH_TOKEN = existing
    else:
        AUTH_TOKEN = _generate_token()

    # Persistir solo si el archivo no refleja ya el token activo (evita
    # reescribir el archivo en cada arranque normal).
    if existing != AUTH_TOKEN:
        write_token_file()

    # Rotar el token administrativo invalida también las credenciales
    # derivadas (dispositivos vinculados/recordados) y los códigos de
    # vinculación pendientes, para que una credencial obtenida antes de la
    # rotación no siga autorizando ni pueda renovarse por sí sola.
    if rotate:
        device_sessions.revoke_all()
        pairing.revoke_all()

    return AUTH_TOKEN


def write_token_file() -> None:
    """Escribe ``AUTH_TOKEN`` en el archivo configurado con permisos ``0600``.

    Escritura atómica con directorio ``0700`` y archivo ``0600`` (ver
    ``server.secure_storage``). La ruta es configurable con
    ``MAGENTA_AUTH_TOKEN_PATH`` (ver ``server.paths``); respetar ese override es
    lo que permite aislar las pruebas y la automatización sin tocar el archivo
    real del usuario.
    """
    atomic_write_text(auth_token_path(), AUTH_TOKEN + '\n')


def _startup_banner(host: str, port: int) -> str:
    """Mensaje de arranque sin credenciales.

    Indica la ruta del archivo del token para que el propietario lo obtenga
    legítimamente desde el equipo local, sin imprimir el valor completo.
    """
    p = auth_token_path()
    return (f'\n  Escuchando en http://{host}:{port}\n'
            f'  Credencial de administración: guardada en {p} (permisos 0600).\n'
            f'  Para verla: cat {p}\n'
            f'  Para rotarla: reiniciá con --rotate-token\n')


def _build_arg_parser():
    import argparse
    # Prohibir abreviaturas (--dev/--prec/--vram/--no-g) para que la
    # configuración temprana (early_apply) y la definitiva coincidan.
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--host', default='127.0.0.1',
                    help='Interfaz de escucha HTTP/UDP. Por defecto 127.0.0.1 '
                         '(solo local); usar 0.0.0.0 o la IP privada para LAN '
                         'o Tailscale.')
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--no-gpu', action='store_true', help='No intentar GPU (CPU).')
    # Configuración de dispositivo/precisión/presupuesto de VRAM.
    ap.add_argument('--device', choices=['auto', 'gpu', 'cpu'], default=None,
                    help='Dispositivo: auto (por defecto), gpu o cpu.')
    ap.add_argument('--precision', choices=['fp32', 'bf16'], default=None,
                    help='Precisión: fp32 (por defecto) o bf16 (memoria reducida, experimental).')
    ap.add_argument('--vram-budget', type=float, default=None, metavar='GIB',
                    help='Presupuesto de VRAM en GiB (por defecto según la modalidad).')
    ap.add_argument('--rotate-token', action='store_true',
                    help='Genera un token de administración nuevo e invalida el anterior.')
    return ap


def _final_runtime_config(args, applied_config):
    """Reconcilia la configuración aplicada con los flags CLI definitivos.

    Devuelve la configuración YA aplicada por `early_apply()` (que
    conserva `mem_fraction`/`mem_fraction_source` y `warnings` reales). El
    análisis temprano y el argparse definitivo coinciden; la única excepción
    es `--no-gpu` combinado con `--device gpu`, que se resuelve a CPU.
    """
    cfg = applied_config
    if args.no_gpu and args.device not in (None, 'cpu'):
        cfg = dataclasses.replace(cfg, device='cpu', jax_platform_forced='cpu')
    return cfg


def main():
    import uvicorn
    args = _build_arg_parser().parse_args()
    # Conservar la configuración YA aplicada por early_apply() (con
    # mem_fraction/mem_fraction_source y avisos reales), en lugar de re-resolverla
    # sin aplicar (lo que perdía la fracción y los avisos en `/api/status`).
    if args.no_gpu and args.device not in (None, 'cpu'):
        print('AVISO: --no-gpu y --device no coinciden; --no-gpu fuerza CPU.', file=sys.stderr)
    manager.runtime_config = _final_runtime_config(args, RUNTIME_CONFIG)
    # El transporte UDP escucha en la misma interfaz que el servidor HTTP.
    manager.audio_host = args.host
    # Resolver (o generar) el token estable antes de servir.
    ensure_auth_token(args.rotate_token)
    # Sin imprimir el token completo: solo la ruta del archivo.
    print(_startup_banner(args.host, args.port), flush=True)
    if not args.no_gpu:
        # Cargar el modelo en segundo plano al arrancar.
        threading.Thread(target=manager.load_model, kwargs={'use_gpu': True}, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')


if __name__ == '__main__':
    main()
