# Autenticación y acceso de red

Documenta la política de autenticación y cómo configurar el acceso local, en LAN privada o mediante una red privada como
Tailscale. Todo el contenido es genérico: no incluye credenciales ni direcciones
reales.

## 1. Modelo de autenticación

Hay **dos credenciales independientes**:

| Credencial | Protege | Cómo se comunica |
| :--- | :--- | :--- |
| **Token de administración** | La interfaz web (`/`) y las rutas `/api/*`, el WebSocket `/ws` y la documentación interactiva. | Se resuelve de forma **estable**: `MAGENTA_AUTH_TOKEN` si está fijado; si no, se reutiliza el archivo persistente (XDG) y solo se genera si no existe. Se rota con `--rotate-token`. |
| **Clave de API** (`mg_…`) | La API pública `/api/v1/*` (salvo sus endpoints públicos). | Se gestiona con `scripts/api-key.py` o, con rol `admin`, por `POST/DELETE /api/v1/api_keys`. |

El token de administración vive en `~/.local/state/magenta-linux/credentials/auth_token`
(permisos `0600`); las claves de API, en
`~/.local/state/magenta-linux/credentials/api_keys.json` (solo su resumen
criptográfico). El directorio se crea con permisos `0700`; las rutas pueden
cambiarse con `MAGENTA_STATE_DIR` o `MAGENTA_CREDENTIALS_DIR`.

Una clave de cliente ordinaria **no** otorga acceso administrativo (ni a la web
ni a las rutas administrativas de la API v1), y el token de administración **no**
autoriza la API v1.

### Recursos públicos (sin credencial)

Son exactamente **siete** rutas `GET` de solo lectura, cada una con una
justificación explícita:

| Ruta | Contenido público | Justificación |
| :--- | :--- | :--- |
| `/` | Pantalla de acceso (HTML). | Es necesaria para que el navegador pueda mostrar el formulario de acceso. |
| `/api/v1/health` | `status`, `model_loaded`, `software_version`. | Sondeo de vida del servicio; no expone detalles operativos. |
| `/api/v1/version` | Versiones de software, modelo y API. | Descubrimiento de versión para clientes. |
| `/api/v1/capabilities` | Capacidades y limitaciones declaradas. | Contrato de integración (estático, sin estado del servidor). |
| `/api/v1/model/status` | Solo disponibilidad (`model`, `loaded`) y versión. | Comprobar si el modelo está cargado sin exponer métricas ni errores. |
| `/api/v1/profiles` | Perfiles de interpretación. | Catálogo estático de configuración. |
| `/api/v1/parameters` | Parámetros y rangos soportados. | Contrato para construir una UI externa. |

Los **detalles operativos** (`metrics`, `last_error`, `gpu_availability`,
`session_active`) ya no son públicos: se obtienen por `/api/status` (token de
administración) o `/api/v1/resources` (clave de API). Un test independiente
detecta ampliaciones accidentales de la superficie pública.

Todo lo demás exige credencial válida. La política es **denegada por defecto** a
nivel de aplicación: cualquier ruta nueva queda protegida automáticamente.

### Roles en la API v1

Cada clave de API tiene un rol:

| Rol | Operaciones en `/api/v1/*` |
| :--- | :--- |
| `client` | Análisis, generaciones, cola y recursos. |
| `admin` | Todo lo del cliente, más la gestión de claves (`/api_keys`) y el ciclo de vida del modelo (`/model/load`, `/model/unload`). |

### Validación

- Comparación en tiempo constante (`hmac.compare_digest` para el token; las
  claves se verifican por su resumen SHA-256).
- `401` ante credencial ausente o inválida (fallo de autenticación).
- `403` ante credencial válida sin autorización suficiente (clave de cliente en
  una ruta administrativa).
- No se aceptan tokens en la URL (`?token=`). El token **no se imprime** al
  arrancar: se indica la ruta del archivo. No se registran tokens, claves
  ni cabeceras de autorización en logs, mensajes de error ni respuestas.

### Vinculación de dispositivos

Para acceder desde otra computadora, teléfono o tableta sin teclear el token
largo a mano, el administrador puede generar un **código de vinculación** de un
solo uso (no el token permanente):

```bash
curl -X POST -H "Authorization: Bearer <token>" http://<servidor>:7860/api/pair
```

También puede generarse desde la propia web, en la pestaña **Dispositivos
vinculados** (visible solo para el administrador principal), con botón de copia.

Devuelve `pairing_url` (un enlace con fragmento `/#pair=<código>`). Al abrirlo
en el dispositivo, el frontend canjea el código y obtiene una **credencial de
dispositivo propia, independiente y revocable** (una sesión de dispositivo
identificable en `GET /api/session/devices`), **nunca el token administrativo
permanente**. El fragmento se retira de la barra de direcciones de
inmediato. Propiedades del código: aleatorio, de corta duración (~5 min), de un
solo uso, revocable en bloque, independiente del token permanente y **no
registrado en logs**. El token permanente nunca aparece en enlaces ni códigos QR.
Requiere una conexión privada protegida (loopback, HTTPS o una red declarada en
`MAGENTA_PROTECTED_NETS`); no amplía la exposición de red por sí solo.

**Dirección externa del enlace**: por defecto, el enlace se construye con
el origen de la propia petición; si el administrador genera la vinculación desde
`127.0.0.1`, el enlace apuntará a `127.0.0.1` y no será útil en otro equipo. Para
generar enlaces utilizables desde un teléfono u otra computadora, configurá en el
servidor la URL externa explícitamente autorizada:

```bash
MAGENTA_EXTERNAL_URL=https://jam.example.com ./scripts/start-server.sh --host 0.0.0.0
# o, en una red privada protegida:
MAGENTA_EXTERNAL_URL=http://<ip-tailscale>:7860 MAGENTA_PROTECTED_NETS=100.64.0.0/10 \
  ./scripts/start-server.sh --host <ip-tailscale>
```

La URL externa **solo** se toma de `MAGENTA_EXTERNAL_URL` (configuración del
servidor); nunca se deduce de cabeceras del navegador ni de interfaces de red
detectadas automáticamente. Si no está configurada, la web muestra instrucciones
claras para configurarla. La representación del enlace como **código QR** queda
documentada como mejora futura (no se introdujo un codificador con dependencias).

**Emitir códigos de vinculación y crear sesiones de dispositivo está reservado
al administrador principal** (el token permanente): un dispositivo vinculado o
recordado puede usar las funciones musicales de la web, pero no puede emitir
códigos ni crear nuevas sesiones.

### Dispositivos recordados

La pantalla de acceso ofrece **"Recordar este dispositivo"**, desactivado por
defecto. Si se marca, el servidor crea una **sesión de dispositivo independiente**
(revocable, con vencimiento ~30 días) y el navegador guarda solo el token de esa
sesión en `localStorage` — **nunca** el token administrativo principal. Así, al
reabrir el navegador no hay que teclear el token; al pulsar **Salir** se revoca
la sesión y se limpia el almacenamiento. El acceso temporal (sin marcar) sigue
exactamente como antes, en `sessionStorage`.

"Recordar este dispositivo" exige el **token administrativo principal**:
una sesión de dispositivo no puede crear nuevas sesiones.

### Rotación y revocación de dispositivos

- **Revocar un dispositivo**: `DELETE /api/session/devices/{id}`, el botón
  **Salir** en ese dispositivo, o el botón **Revocar** de la pestaña
  **Dispositivos vinculados**. Invalida su credencial de inmediato: las
  peticiones HTTP devuelven `401`, los WebSocket activos se cierran y el frontend
  vuelve a la pantalla de acceso en el siguiente sondeo. Un dispositivo revocado
  deja de aparecer en el listado.
- **Revocar todos los dispositivos**: `DELETE /api/session/devices` o el botón
  **Revocar todos** de la pestaña (solo el administrador principal).
- **Rotar el token administrativo** (`--rotate-token`): invalida el token
  anterior, **todas** las sesiones de dispositivos (vinculados y recordados) y
  los códigos de vinculación pendientes. Las claves de API son independientes del
  token administrativo y **no** se ven afectadas por la rotación.

## 2. WebSocket `/ws`

La conexión se autentica con el **primer mensaje**:

```json
{"type": "auth", "token": "<token>"}
```

o enviando el token como texto plano. El servidor no transmite ningún dato
protegido antes de autenticar y cierra la conexión (código 1008) si no recibe una
credencial válida en 10 segundos.

## 3. Reproducción y descargas

El frontend obtiene audio y descargas con `fetch` + cabecera `Authorization` y
los sirve como `blob:` URLs temporales. La credencial principal nunca aparece en
una URL. **Carga diferida**: al iniciar sesión no se descarga ningún contenido de
audio (solo metadatos); el contenido se obtiene únicamente cuando el usuario
pulsa reproducir o descargar. Una caché pequeña (`Map` con promesas compartidas)
evita pedir dos veces el mismo archivo durante una operación o sesión y se vacía
al sustituir secciones, al cerrar sesión o al invalidarse la sesión. Las URLs de
descarga se revocan acto seguido de usarlas. Limitación: los archivos se
almacenan completos en memoria del navegador mientras se reproducen (adecuado
para los audios típicos; no optimizado para archivos muy grandes).

## 4. Configuración de red

El valor predeterminado de escucha es **`127.0.0.1`** (solo local), tanto para el
servidor HTTP como para el servidor de audio UDP.

### Uso local (predeterminado)

```bash
./scripts/start-server.sh            # escucha en 127.0.0.1:7860
# o bien:
python -m server.app --host 127.0.0.1 --port 7860
```

### Uso en LAN privada

```bash
python -m server.app --host 0.0.0.0 --port 7860
```

`0.0.0.0` escucha en todas las interfaces de la máquina; úsalo solo en una red
privada de confianza.

### Uso mediante Tailscale

```bash
python -m server.app --host <ip-tailscale-de-esta-maquina> --port 7860
```

Sustituí `<ip-tailscale-de-esta-maquina>` por la dirección `100.x.y.z` de la
interfaz Tailscale de **esta** máquina (visible con `tailscale ip -4`). El
cliente se conecta a esa misma dirección. Tailscale aporta el túnel cifrado; no
es una dependencia obligatoria del proyecto.

> No se modifica la configuración real de red del usuario, no se cambian reglas
> de firewall y no se instala ni configura Tailscale.

### Plantilla systemd

`configs/systemd/magenta-server.service` usa `--host 127.0.0.1` por defecto.
Para uso distribuido, editar esa línea y cambiar a `--host 0.0.0.0` o a la IP
privada correspondiente.

### Protección del plano de control remoto

El plano de control HTTP entrega **secretos** (credenciales efímeras de transporte
UDP, sesiones de dispositivo y códigos de vinculación). Para no exponerlos, tanto
el **servidor** como el **cliente** aplican una política centralizada antes de
emitirlos o enviarlos. Un canal se considera protegido **solo** si se cumple una
de estas condiciones:

1. **Loopback** (`127.0.0.0/8`, `::1`): modalidad predeterminada, sin cambios.
2. **HTTPS** (el transporte está cifrado).
3. **Red protegida declarada explícitamente** con `MAGENTA_PROTECTED_NETS`:
   lista de rangos CIDR separada por comas, p. ej. `100.64.0.0/10` (Tailscale).

En cualquier otro caso (HTTP remoto convencional, aunque sea una dirección
privada), la entrega se rechaza con `403` y un mensaje que indica cómo
configurarlo. `--host` **no** es autorización suficiente, y no se confía en
cabeceras de proxy (`X-Forwarded-For`/`X-Forwarded-Proto`). No hay una excepción
global que desactive la protección: la única forma de permitir un par remoto por
HTTP es declarar su red explícitamente.

El **cliente** también aplica esta política **antes de enviar credenciales**.
Además, resuelve el nombre del servidor una sola vez: si el nombre resuelve
a varias direcciones, todas deben estar protegidas; la dirección elegida se
reutiliza de forma coherente para el plano de control HTTP y para el transporte
UDP. Un nombre que no resuelve se rechaza con un mensaje claro, y la validación
de red se completa antes de transmitir cualquier secreto (también desde
`start-jam.sh` y `stop-jam.sh`, que reutilizan `server/netpolicy.py`).

```bash
# Acceso distribuido por Tailscale (declarando la red protegida):
MAGENTA_PROTECTED_NETS=100.64.0.0/10 python -m server.app --host <ip-tailscale> --port 7860
```

La protección del **plano de control** es independiente del cifrado del **audio
UDP**: v3 autentica e integra el datagrama, pero no lo cifra (la
confidencialidad la aporta la VPN/HTTPS, fuera del protocolo UDP).

## 5. Transporte UDP

El transporte de audio UDP usa el **protocolo v3**: identidad
de flujo de 64 bits + credencial efímera de 256 bits y autenticación
HMAC-SHA256 bidireccional (etiqueta de 128 bits). La clave efímera se genera por
sesión en el plano de control HTTP autenticado (`POST /api/session/start`,
`POST /api/session/reconnect`) y se entrega **una vez** al cliente autorizado; no
se persiste ni aparece en URLs, logs o estadísticas. El servidor solo procesa el
flujo de la sesión autorizada y fija el destino de retorno al primer datagrama
autenticado. Especificación completa en `docs/transporte-udp-v3.md`.

> El HMAC autentica e íntegra el datagrama, pero **no cifra** el audio: la
> confidencialidad la aporta la VPN (Tailscale) o HTTPS, fuera del protocolo UDP.
> No se presenta el transporte UDP como cifrado.

## 6. Límite de subidas

`MAX_UPLOAD_MB = 200` por defecto (configurable con `MAGENTA_MAX_UPLOAD_MB`).
El límite se aplica **antes de recibir el cuerpo completo**: la autenticación se
comprueba primero (`401` sin credencial) y el tamaño se rechaza con `413` en
cuanto el volumen declarado (`Content-Length`) o efectivamente recibido supera el
límite, sin materializar un temporal mayor que el permitido. `save_upload`
conserva la lectura por bloques y la limpieza de parciales como defensa
adicional.

## 7. Documentación interactiva

`/docs`, `/redoc` y `/openapi.json` requieren el token de administración (no son
recursos públicos) y se desactivan por completo con:

```bash
MAGENTA_DISABLE_DOCS=1 python -m server.app --host 127.0.0.1
```
