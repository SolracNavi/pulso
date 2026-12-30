"""Cliente del plano de control HTTP (obtención de credenciales de transporte).

Los clientes de audio (``audio_client.py`` y los clientes de archivo) obtienen la
identidad y la clave efímera del transporte UDP v3 mediante una operación HTTP
**autorizada** del plano de control (``/api/session/start`` o
``/api/session/reconnect``). No se reinventa el protocolo de transporte en el
cliente: se usa la interfaz compartida ``transport.channel.AudioChannel``.

No se aceptan secretos en la URL ni se registran: la credencial viaja en la
cabecera ``Authorization`` y el cuerpo se envía como JSON.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from transport.credentials import TransportCredentials

# Permite importar los módulos del proyecto al ejecutar el cliente desde
# cualquier directorio (idéntico al patrón de ``scripts/api-key.py``).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transport.netpolicy import assert_url_protected  # noqa: E402


def request_transport_session(base_url: str, token: str, style: str | None = None,
                              role: str | None = None, reconnect: bool = False,
                              takeover: bool = False,
                              timeout: float = 10.0) -> TransportCredentials:
    """Solicita una sesión de transporte al plano de control y devuelve credenciales.

    ``base_url``: p. ej. ``http://127.0.0.1:7860`` (HTTP, protegido por VPN/HTTPS
    en redes remotas). ``token``: token de administración (nunca en la URL).
    ``reconnect=True`` solicita una reconexión (renueva transporte, conserva el
    contexto musical). ``takeover=True`` autoriza explícitamente sustituir una
    sesión musical activa.

    Antes de enviar la credencial se comprueba la política de canal: si
    el destino no es loopback, HTTPS ni una red declarada como protegida, se
    lanza ``RuntimeError`` sin enviar secretos.
    """
    assert_url_protected(base_url)
    path = '/api/session/reconnect' if reconnect else '/api/session/start'
    url = base_url.rstrip('/') + path
    body = json.dumps({'style': style, 'role': role, 'takeover': bool(takeover)}).encode('utf-8')
    req = urllib.request.Request(
        url, data=body, method='POST',
        headers={
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json',
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as e:
        # Traducir los estados de autorización/sesión a mensajes claros para el
        # usuario (start-jam.sh los distingue en la terminal). No se vuelca el
        # cuerpo: podría contener material sensible.
        if e.code == 401:
            raise RuntimeError('credencial inválida o ausente (401)') from e
        if e.code == 403:
            raise RuntimeError(
                'conexión remota no autorizada (403): usá loopback, HTTPS o '
                'declará MAGENTA_PROTECTED_NETS') from e
        if e.code == 409:
            raise RuntimeError(
                'sesión musical ocupada (409): ya hay una sesión activa; '
                'usá --takeover explícito para sustituirla') from e
        raise
    except urllib.error.URLError as e:
        # Fallo de conexión (servidor apagado, DNS sin resolver, timeout o red):
        # mensaje claro en lugar del traceback. El punto de entrada real
        # (client/audio_client.py) ya traduce RuntimeError a «error: …».
        reason = getattr(e, 'reason', None)
        raise RuntimeError(
            f'servidor no disponible en {base_url} '
            f'(no se pudo conectar: {reason})'
        ) from e
    if data.get('status') not in ('started', 'reconnected'):
        # No se vuelca el cuerpo completo: podría contener material sensible.
        detail = data.get('error') or data.get('detail') or 'estado inesperado'
        raise RuntimeError(f'sesión de transporte no iniciada: {detail}')
    return TransportCredentials.from_dict(data['transport'])


def request_session_stop(base_url: str, token: str, stream_id: int,
                         timeout: float = 5.0) -> None:
    """Solicita detener la sesión de transporte identificada por ``stream_id``.

    Es el cierre explícito del cliente. La identidad de flujo no sustituye a
    la autorización: la petición sigue exigiendo el token de administración, y el
    servidor ignora la petición si la sesión ya fue sustituida por otra. El cierre
    es de mejor esfuerzo e idempotente: cualquier error de red o estado del
    servidor se absorbe (nunca debe impedir la liberación de los recursos locales
    ni abortar la salida del cliente).
    """
    url = base_url.rstrip('/') + '/api/session/stop'
    body = json.dumps({'stream_id': f'{stream_id:016x}'}).encode('utf-8')
    req = urllib.request.Request(
        url, data=body, method='POST',
        headers={
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json',
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
    except (urllib.error.HTTPError, urllib.error.URLError, OSError):
        # Cierre de mejor esfuerzo: no propagar errores al terminar.
        return
