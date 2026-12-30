"""Sesiones de dispositivos recordados.

Credenciales independientes, revocables y con vencimiento definido, para que el
usuario pueda "recordar este dispositivo" sin persistir el token administrativo
principal en el almacenamiento del navegador.

- Se persisten fuera del repositorio (XDG) con permisos ``0600`` y escritura
  atómica (ver ``server.secure_storage``).
- Solo se guarda el **resumen criptográfico** del token de sesión; el token
  completo se devuelve una única vez al crearlo.
- ``verify`` compara por resumen (sin canal lateral sobre el contenido).
- Vencimiento por tiempo y revocación explícita por ``id``.
- Leer/cargar no escribe; las escrituras son explícitas (``mint``/``revoke``).
"""
from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
from pathlib import Path

from server.paths import device_sessions_path
from server.secure_storage import atomic_write_text

FORMAT = 1
ALGORITHM = 'sha256'
DEFAULT_TTL_SEC = 30 * 24 * 3600  # 30 días


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


class DeviceSessionStore:
    def __init__(self, path: Path | None = None, ttl_sec: int = DEFAULT_TTL_SEC):
        self.path = Path(path) if path is not None else device_sessions_path()
        self.ttl_sec = ttl_sec
        self._sessions: dict[str, dict] = {}
        self._load_error: str | None = None
        self._lock = threading.RLock()
        self._load()

    @property
    def load_error(self) -> str | None:
        """Error de lectura del almacén (None si la carga fue correcta)."""
        return self._load_error

    # ------------------------------------------------------------------ carga
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
        except Exception as e:
            self._sessions = {}
            self._load_error = f'JSON inválido: {e}'
            return
        # Validación explícita de tipos y estructura: un valor que no sea
        # objeto, o una tabla de sesiones que no sea un objeto de objetos, se
        # rechaza con error controlado en lugar de provocar AttributeError.
        if not isinstance(data, dict):
            self._sessions = {}
            self._load_error = 'formato no reconocido (se esperaba un objeto)'
            return
        if data.get('format') == FORMAT and data.get('algorithm') == ALGORITHM:
            sessions = data.get('sessions', {})
            if not isinstance(sessions, dict):
                self._sessions = {}
                self._load_error = 'estructura de sesiones no reconocida'
                return
            for sid, e in sessions.items():
                if not isinstance(sid, str) or not isinstance(e, dict):
                    self._sessions = {}
                    self._load_error = 'estructura de sesiones no reconocida'
                    return
            self._sessions = sessions
        else:
            self._sessions = {}
            self._load_error = 'formato no reconocido'

    def _save(self) -> None:
        if self._load_error is not None:
            raise RuntimeError('almacén de sesiones no utilizable: ' + self._load_error)
        text = json.dumps(
            {'format': FORMAT, 'algorithm': ALGORITHM, 'sessions': self._sessions},
            indent=2, ensure_ascii=False)
        atomic_write_text(self.path, text)

    def _prune_expired(self) -> None:
        now = time.time()
        for sid in list(self._sessions):
            if self._sessions[sid].get('expires_at', 0) <= now:
                del self._sessions[sid]

    # ------------------------------------------------------------------- API
    def mint(self, label: str = '') -> dict:
        """Crea una sesión de dispositivo. El token se devuelve UNA sola vez."""
        with self._lock:
            self._prune_expired()
            token = secrets.token_urlsafe(24)
            sid = 'ds_' + secrets.token_hex(6)
            now = time.time()
            self._sessions[sid] = {
                'token_hash': _digest(token),
                'label': label or 'dispositivo',
                'created': time.strftime('%Y-%m-%d %H:%M:%S'),
                'expires_at': now + self.ttl_sec,
                'revoked': False,
            }
            self._save()
            return {'id': sid, 'token': token,
                    'expires_at': self._sessions[sid]['expires_at']}

    def verify(self, token: str | None) -> dict | None:
        """Devuelve la sesión si el token es válido, activo y no vencido."""
        if not token:
            return None
        d = _digest(token)
        with self._lock:
            for sid, e in self._sessions.items():
                if e.get('token_hash') == d:
                    if e.get('revoked') or e.get('expires_at', 0) <= time.time():
                        return None
                    return {'id': sid, 'label': e.get('label', ''),
                            'created': e.get('created', ''),
                            'expires_at': e.get('expires_at')}
        return None

    def revoke(self, session_id: str) -> bool:
        with self._lock:
            e = self._sessions.get(session_id)
            if e is None:
                return False
            e['revoked'] = True
            self._save()
            return True

    def revoke_all(self) -> None:
        """Invalida todas las sesiones de dispositivos (rotación del token).

        Vacía el almacén y persiste el resultado. Si el almacén estaba corrupto
        (``_load_error``), no se fuerza una escritura para no destruir datos: la
        memoria ya quedó vacía al cargar con error.
        """
        with self._lock:
            self._sessions.clear()
            if self._load_error is None:
                self._save()

    def list(self) -> list[dict]:
        """Lista los dispositivos **autorizados** (sin tokens ni resúmenes).

        Solo se devuelven las sesiones activas: se omiten las revocadas y las
        vencidas ("Consultar dispositivos autorizados"). Una revocación
        individual o en bloque hace desaparecer el dispositivo del listado.
        """
        out = []
        now = time.time()
        for sid, e in self._sessions.items():
            if e.get('revoked'):
                continue
            expires_at = e.get('expires_at', 0)
            if expires_at <= now:
                continue
            out.append({
                'id': sid,
                'label': e.get('label', ''),
                'created': e.get('created', ''),
                'expires_at': expires_at,
            })
        return out
