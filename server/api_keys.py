"""Credenciales de API independientes y revocables.

Las claves de API son distintas del token de administración de la web. Se
almacenan **fuera del árbol del repositorio**, según XDG (``server.paths``), con
permisos restrictivos y **solo el resumen criptográfico** de cada clave (nunca la
clave completa). La clave completa se muestra una única vez al crearla.

Formato del almacén (``format: 2``):

.. code-block:: json

    {
      "format": 2,
      "algorithm": "sha256",
      "keys": {
        "<sha256 hex>": {
          "key_id": "k_xxxxxxxx",
          "client_id": "client_xxxxxxxx",
          "label": "...",
          "role": "client",
          "active": true,
          "created": "YYYY-MM-DD HH:MM:SS",
          "revoked": null
        }
      }
    }

Reglas de efectos secundarios (conservadas):

- Importar/leer nunca escribe; la ausencia del almacén no lo crea.
- Un almacén con formato inválido o no reconocido no se reemplaza.
- La persistencia es explícita (``create``/``revoke``/``revoke_by_prefix``) y
  atómica con permisos ``0600`` (ver ``server.secure_storage``).

Coherencia entre procesos:

- ``verify``/``list`` recargan desde disco si el archivo cambió (por inodo,
  tamaño y ``mtime_ns``), de modo que una revocación hecha por ``scripts/
  api-key.py`` es observable por el servidor activo sin reiniciar.
- Toda escritura adquiere un bloqueo de archivo (``flock``) sobre un archivo
  estable y recarga el almacén antes de modificar: una escritura posterior no
  restaura claves revocadas y las modificaciones concurrentes se conservan.
- Las credenciales sembradas desde el entorno (``MAGENTA_API_KEYS``,
  ``MAGENTA_ADMIN_API_KEY``) se mantienen solo en memoria y **no** se persisten.

No se migran ni modifican automáticamente los almacenes heredados (formato 1,
claves en texto plano): se tratan como no reconocidos y la transición la realiza
el propietario (ver ``docs/authentication.md``).
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
from pathlib import Path

from server.paths import api_keys_path
from server.secure_storage import atomic_write_text, ensure_private_dir
from server.lockfile import file_lock

# Ruta por defecto resuelta de forma centralizada (override: MAGENTA_API_KEYS_PATH).
KEYS_PATH = api_keys_path()

# Formato de almacenamiento soportado y algoritmo de resumen.
STORE_FORMAT = 2
DIGEST_ALGORITHM = 'sha256'

# Roles de autorización de las claves de API.
ROLE_CLIENT = 'client'
ROLE_ADMIN = 'admin'
VALID_ROLES = (ROLE_CLIENT, ROLE_ADMIN)


def _new_key() -> str:
    return 'mg_' + secrets.token_urlsafe(24)


def _new_client_id() -> str:
    return 'client_' + secrets.token_hex(6)


def _new_key_id() -> str:
    return 'k_' + secrets.token_hex(6)


def _digest(key: str) -> str:
    """Resumen criptográfico de una clave de API (SHA-256 hex)."""
    return hashlib.sha256(key.encode('utf-8')).hexdigest()


class ApiKeyStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path is not None else api_keys_path()
        self._keys: dict[str, dict] = {}
        self._load_error: str | None = None
        # Resúmenes sembrados desde el entorno (nunca se persisten).
        self._env_hashes: set[str] = set()
        # Entradas estables por resumen: al recargar desde disco, una clave del
        # entorno conserva el mismo ``key_id``/``client_id`` (no se regenera).
        self._env_entries: dict[str, dict] = {}
        # Firma del archivo cargado: (inodo, tamaño, mtime_ns). Se compara para
        # detectar cambios entre procesos sin depender solo del mtime.
        self._file_meta: tuple | None = None
        self._lock = __import__('threading').RLock()
        # Carga (solo lectura) y siembra desde el entorno (en memoria, sin
        # persistir). Ninguna de las dos escribe en disco.
        self._load()
        self._seed_from_env()

    # ------------------------------------------------------------------ carga
    def _stat_meta(self) -> tuple | None:
        """Firma estable del archivo, o ``None`` si no existe / no es legible."""
        try:
            st = self.path.stat()
            return (st.st_ino, st.st_size, st.st_mtime_ns)
        except OSError:
            return None

    def _lock_path(self) -> Path:
        """Archivo de bloqueo estable (independiente del archivo de datos)."""
        return self.path.with_name(self.path.name + '.lock')

    def _load(self) -> None:
        """Lee el almacén existente sin escribirlo jamás.

        - Archivo ausente → almacén vacío, sin crear nada.
        - Formato 2 (sha256) → claves en memoria, sin reescribir el archivo.
        - JSON inválido, estructura no reconocida (p. ej. ``[]``, ``null``,
          ``"keys": [...]``) o formato no reconocido (heredado) → ``_load_error``
          y almacén vacío; el archivo queda intacto.
        """
        meta = self._stat_meta()
        if meta is None:
            self._keys = {}
            self._load_error = None
            self._file_meta = None
            return
        try:
            raw = self.path.read_text()
        except OSError as e:
            self._keys = {}
            self._load_error = f'no se pudo leer: {e}'
            self._file_meta = meta
            return
        try:
            data = json.loads(raw)
        except Exception as e:
            self._keys = {}
            self._load_error = f'JSON inválido: {e}'
            self._file_meta = meta
            return
        # Validación explícita de tipos y estructura: un valor que no sea
        # objeto, o una tabla de claves que no sea un objeto de objetos, se
        # rechaza con error controlado en lugar de provocar AttributeError.
        if not isinstance(data, dict):
            self._keys = {}
            self._load_error = 'formato de almacén no reconocido (se esperaba un objeto)'
            self._file_meta = meta
            return
        if data.get('format') != STORE_FORMAT or data.get('algorithm') != DIGEST_ALGORITHM:
            self._keys = {}
            self._load_error = 'formato de almacén no reconocido (migración manual requerida)'
            self._file_meta = meta
            return
        keys = data.get('keys')
        if not isinstance(keys, dict):
            self._keys = {}
            self._load_error = 'estructura de claves no reconocida'
            self._file_meta = meta
            return
        for d, e in keys.items():
            if not isinstance(d, str) or not isinstance(e, dict):
                self._keys = {}
                self._load_error = 'estructura de claves no reconocida'
                self._file_meta = meta
                return
        self._keys = keys
        self._load_error = None
        self._file_meta = meta

    def _reload_if_changed(self) -> None:
        """Recarga desde disco solo si el archivo cambió."""
        if self._stat_meta() != self._file_meta:
            self._load()
            self._seed_from_env()

    def _seed_from_env(self) -> None:
        """Siembra claves de ``MAGENTA_API_KEYS`` en memoria (sin persistir).

        Se almacenan por su resumen, igual que las persistidas, pero se marcan
        como ``_env_hashes`` para que ``_save`` nunca las escriba en disco. Si se
        define ``MAGENTA_ADMIN_API_KEY``, se siembra además una clave de rol
        ``admin``. Ambas son overrides de ejecución (pruebas/automatización).
        """
        for raw in os.environ.get('MAGENTA_API_KEYS', '').split(','):
            k = raw.strip()
            if not k:
                continue
            d = _digest(k)
            self._env_hashes.add(d)
            self._keys[d] = self._env_entries.setdefault(d, self._entry('entorno', 'client'))
        admin = os.environ.get('MAGENTA_ADMIN_API_KEY', '').strip()
        if admin:
            d = _digest(admin)
            self._env_hashes.add(d)
            self._keys[d] = self._env_entries.setdefault(
                d, self._entry('administrador (entorno)', 'admin'))

    @staticmethod
    def _entry(label: str, role: str) -> dict:
        return {
            'key_id': _new_key_id(),
            'client_id': _new_client_id(),
            'label': label,
            'role': role,
            'active': True,
            'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            'revoked': None,
        }

    @property
    def load_error(self) -> str | None:
        """Error de lectura del almacén (None si la carga fue correcta)."""
        return self._load_error

    # -------------------------------------------------------------- persistencia
    def _assert_writable(self) -> None:
        """Rechaza escribir sobre un almacén corrupto o no reconocido."""
        if self._load_error is not None:
            raise RuntimeError(
                'almacén de claves no utilizable; no se modifica para no '
                'perder datos: ' + self._load_error)

    def _save(self) -> None:
        self._assert_writable()
        # Las claves del entorno no se persisten: solo las persistentes.
        persistent = {d: e for d, e in self._keys.items()
                      if d not in self._env_hashes}
        text = json.dumps(
            {'format': STORE_FORMAT, 'algorithm': DIGEST_ALGORITHM,
             'keys': persistent},
            indent=2, ensure_ascii=False)
        atomic_write_text(self.path, text)
        self._file_meta = self._stat_meta()

    def _reload_for_write(self) -> None:
        """Recarga el estado de disco bajo el bloqueo de escritura.

        Evita que una escritura posterior sobrescriba cambios hechos por otro
        proceso (p. ej. una revocación realizada con ``scripts/api-key.py``).
        """
        self._load()
        self._seed_from_env()
        self._assert_writable()

    # ------------------------------------------------------------------- API
    def create(self, label: str = '', role: str = ROLE_CLIENT) -> dict:
        """Crea una clave nueva. Devuelve la clave completa UNA sola vez.

        ``role`` debe ser ``'client'`` o ``'admin'``.
        """
        if role not in VALID_ROLES:
            raise ValueError(f'rol inválido: {role!r} (esperado {VALID_ROLES})')
        with self._lock:
            # El directorio privado se asegura ANTES de crear el archivo de
            # bloqueo, para que nazca con ``0700`` (y no con permisos laxos).
            ensure_private_dir(self.path.parent)
            with file_lock(self._lock_path()):
                self._reload_for_write()
                key = _new_key()
                entry = self._entry(label, role)
                self._keys[_digest(key)] = entry
                self._save()
                return {'key': key, 'key_id': entry['key_id'],
                        'client_id': entry['client_id'], 'label': label,
                        'role': role, 'active': True}

    def verify(self, key: str | None) -> dict | None:
        """Devuelve la entrada de la clave si es válida y activa, o None.

        Comparación segura: la candidata se reduce a su resumen SHA-256 y se
        busca por ese resumen exacto. La clave nunca se compara byte a byte, de
        modo que no hay canal lateral por tiempo sobre el contenido de la clave.
        """
        if not key:
            return None
        d = _digest(key)
        with self._lock:
            self._reload_if_changed()
            e = self._keys.get(d)
            if e and e.get('active'):
                return {
                    'key_id': e.get('key_id', ''),
                    'client_id': e.get('client_id', ''),
                    'label': e.get('label', ''),
                    'role': e.get('role', 'client'),
                    'active': bool(e.get('active')),
                }
        return None

    def revoke(self, key_or_id: str) -> bool:
        """Revoca por clave completa, ``key_id`` o prefijo de ``key_id``."""
        with self._lock:
            ensure_private_dir(self.path.parent)
            with file_lock(self._lock_path()):
                self._reload_for_write()
                for d, e in self._keys.items():
                    if d == _digest(key_or_id) or e.get('key_id') == key_or_id:
                        e['active'] = False
                        e['revoked'] = time.strftime('%Y-%m-%d %H:%M:%S')
                        self._save()
                        return True
        return False

    def revoke_by_prefix(self, prefix: str) -> bool:
        """Revoca la primera entrada cuyo ``key_id`` comienza con ``prefix``."""
        with self._lock:
            ensure_private_dir(self.path.parent)
            with file_lock(self._lock_path()):
                self._reload_for_write()
                for e in self._keys.values():
                    if str(e.get('key_id', '')).startswith(prefix):
                        e['active'] = False
                        e['revoked'] = time.strftime('%Y-%m-%d %H:%M:%S')
                        self._save()
                        return True
        return False

    def list(self) -> list[dict]:
        """Lista sin exponer claves completas ni resúmenes (solo metadatos)."""
        with self._lock:
            self._reload_if_changed()
            out = []
            for e in self._keys.values():
                out.append({
                    'key_id': e.get('key_id', ''),
                    'client_id': e.get('client_id', ''),
                    'label': e.get('label', ''),
                    'role': e.get('role', 'client'),
                    'active': e.get('active', True),
                    'created': e.get('created', ''),
                })
            return out


# Instancia global reutilizada por el router.
api_keys = ApiKeyStore()
