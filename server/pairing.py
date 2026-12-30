"""Vinculación de dispositivos con código de un solo uso.

Proporciona una credencial temporal de vinculación, independiente del token
administrativo permanente:

- Generada explícitamente por el administrador (``POST /api/pair``).
- Aleatoria (``secrets.token_urlsafe``).
- De corta duración (TTL configurable).
- De un solo uso: al canjearse se consume.
- Revocable en bloque (``revoke_all``).
- No se registra en logs (vive solo en memoria y viaja en el cuerpo de la
  petición o en el fragmento de URL, que nunca llega al servidor).

No introduce dependencias. Los códigos no se persisten: se pierden al reiniciar
el servidor.
"""
from __future__ import annotations

import secrets
import threading
import time

DEFAULT_TTL_SEC = 300
MAX_ACTIVE_CODES = 10


class PairingManager:
    def __init__(self, ttl_sec: float = DEFAULT_TTL_SEC):
        self.ttl_sec = ttl_sec
        self._codes: dict[str, float] = {}  # code -> expires_at (epoch)
        self._lock = threading.RLock()

    def issue(self) -> dict:
        """Genera un código de vinculación y devuelve ``{code, expires_in}``."""
        with self._lock:
            self._prune()
            code = secrets.token_urlsafe(16)
            self._codes[code] = time.time() + self.ttl_sec
            # Tope de códigos activos: descarta el más antiguo (defensa simple).
            if len(self._codes) > MAX_ACTIVE_CODES:
                oldest = min(self._codes, key=self._codes.get)
                self._codes.pop(oldest, None)
            return {'code': code, 'expires_in': self.ttl_sec}

    def redeem(self, code: str | None) -> bool:
        """Canjea un código (de un solo uso). True solo la primera vez y sin vencer."""
        if not code:
            return False
        with self._lock:
            self._prune()
            if code not in self._codes:
                return False
            del self._codes[code]  # consumo inmediato: un solo uso
            return True

    def revoke_all(self) -> None:
        """Invalida todos los códigos activos."""
        with self._lock:
            self._codes.clear()

    def _prune(self) -> None:
        now = time.time()
        for c in list(self._codes):
            if self._codes[c] <= now:
                del self._codes[c]
