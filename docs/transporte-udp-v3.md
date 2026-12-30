# Transporte UDP v3 — protocolo implementado

> Documento **normativo** del protocolo de transporte UDP v3: identidad de sesión,
> autenticidad e integridad HMAC-SHA256, protección contra repetición y reconexión
> autorizada.

## 1. Objetivo y alcance

El servidor de audio UDP (``server/audio_server.py``) solo debe procesar el
flujo correspondiente a la sesión autorizada y responder únicamente al cliente
que la inició. v3 resuelve:

- **Secuestro del par**: un tercero ya no puede redirigir la
  salida ni inyectar tramas válidas.
- **Reinicio de cliente**: una reconexión **autorizada** reinicia
  limpiamente el plano de datos sin perder el contexto musical.

**No es cifrado.** La autenticidad e integridad se garantizan con HMAC-SHA256;
la confidencialidad del audio queda fuera de este protocolo (la aporta la VPN,
p. ej. Tailscale). El audio PCM viaja en claro dentro del datagrama.

## 2. Restricciones y decisiones aprobadas

| Parámetro | Valor |
| :-- | :-- |
| Versión de protocolo | 3 |
| Identificador de flujo | 64 bits (``stream_id``, no secreto) |
| Credencial efímera | 256 bits (``session_key``, ``secrets.token_bytes``) |
| MAC | HMAC-SHA256 |
| Etiqueta de autenticación | 128 bits (16 bytes, truncada) |
| Autenticación | Bidireccional (cliente↔servidor) |
| Protección contra repetición | Ventana monotónica ``frame_id`` + deduplicación de fragmentos |
| Reconexión | Explícitamente autorizada por el plano de control |
| Tamaño máximo total de datagrama | 1 200 bytes |

Primitivas estándar únicamente (``secrets``, ``hmac``/``hashlib``). **Sin
criptografía propia, sin cifrado propio.**

## 3. Formato binario del datagrama v3

Little-endian. Cabecera de **49 bytes** + carga (PCM int16):

| Campo | Tipo | Bytes | Offset | Descripción |
| :-- | :-- | --: | --: | :-- |
| ``magic`` | uint16 | 2 | 0 | ``0x4D54`` (``"MT"``) |
| ``version`` | uint8 | 1 | 2 | ``3`` |
| ``type`` | uint8 | 1 | 3 | 0=audio, 1=control, 2=stats, 3=ack |
| ``stream_id`` | uint64 | 8 | 4 | Identificador de flujo (no secreto) |
| ``direction`` | uint8 | 1 | 12 | 0=cliente→servidor, 1=servidor→cliente |
| ``frame_id`` | uint32 | 4 | 13 | Número de trama (monótono por sesión) |
| ``frag_index`` | uint16 | 2 | 17 | Índice de fragmento (0-based) |
| ``frag_total`` | uint16 | 2 | 19 | Total de fragmentos de la trama |
| ``timestamp`` | uint64 | 8 | 21 | Muestras acumuladas desde el inicio del flujo |
| ``payload_size`` | uint32 | 4 | 29 | Bytes de carga (== len real) |
| ``auth_tag`` | bytes | 16 | 33 | HMAC-SHA256 truncado a 128 bits |

Carga: PCM **int16** interleaved (40 ms @ 48 kHz; estéreo = 7 680 bytes). La
cabecera v3 aporta 49 bytes, por lo que la carga máxima por fragmento es
**1 150 bytes** (par, para mantener muestras int16 completas); el datagrama
completo nunca supera **1 200 bytes**. Una trama estéreo viaja en **7
fragmentos**.

La representación canónica es inequívoca: ``datagrama = cabecera_sin_etiqueta
(33 bytes) + auth_tag (16 bytes) + payload``.

## 4. Autenticación (HMAC-SHA256)

La etiqueta cubre **toda la cabecera (sin la propia etiqueta) y la carga
completa**:

```
authenticated = header_prefix(33 bytes) + payload
auth_tag      = HMAC-SHA256(direction_key, authenticated)[:16]
```

La verificación usa ``hmac.compare_digest`` (tiempo constante). Un fallo de
etiqueta es indistinguible de un fallo estructural para quien no posee la clave:
ambos se rechazan con ``None`` y cuentan como ``invalid``.

### 4.1 Separación de direcciones

A partir de la clave maestra efímera (``session_key``, 256 bits) se derivan dos
claves de dirección con **HMAC-SHA256 como PRF** (patrón HKDF-Expand con
``info`` fijo), usando etiquetas de dominio públicas distintas:

```
c2s = HMAC-SHA256(session_key, "magenta-linux/udp-v3/client-to-server\x00")
s2c = HMAC-SHA256(session_key, "magenta-linux/udp-v3/server-to-client\x00")
```

- El cliente firma su audio entrante con ``c2s`` y verifica el audio saliente
  con ``s2c``.
- El servidor firma su audio saliente con ``s2c`` y verifica el entrante con
  ``c2s``.

Esto da **autenticación bidireccional** y aislamiento criptográfico entre las
dos direcciones. El campo ``direction`` hace explícita la dirección en la
representación canónica (defensa en profundidad; la clave ya la liga).

## 5. Identidad, autenticidad, integridad y confidencialidad

| Propiedad | Mecanismo |
| :-- | :-- |
| Identidad de sesión | ``stream_id`` (64 bits, no secreto) |
| Autenticidad + integridad | Etiqueta HMAC-SHA256 (128 bits) por fragmento |
| Confidencialidad | **No** la aporta v3; la aporta la VPN (Tailscale/HTTPS) |
| Protección contra repetición | Ventana monotónica ``frame_id`` + deduplicación de ``frag_index`` |
| Separación de direcciones | Dos claves derivadas (c2s / s2c) |

**HMAC no cifra**: no se presenta como mecanismo de cifrado.

## 6. Ciclo de vida de sesión

- **Inicio**: una operación HTTP autorizada (``POST /api/session/start``, token
  de administración) crea la sesión del motor, genera ``(stream_id,
  session_key)`` y los devuelve **una vez** al cliente autorizado. Nunca en URLs,
  logs, estadísticas ni archivos del proyecto.
- **Sesión ocupada**: si ya existe una sesión musical con transporte
  activo, ``start`` **no** la sustituye por accidente: devuelve **409** (HTTP) o
  ``{'status': 'busy'}`` (gestor). La sustitución deliberada exige
  ``takeover: true``, que renueva el transporte de forma ordenada aplicando las
  garantías de separación de generaciones.
- **Funcionamiento**: el servidor solo acepta datagramas cuyo HMAC sea válido,
  cuyo ``stream_id`` coincida y cuya dirección/origen sean los esperados. El
  destino de retorno se fija al **primer** datagrama autenticado y permanece
  estable (no lo cambia tráfico de otro origen).
- **Reconexión**: ``POST /api/session/reconnect`` (autorizado) renueva identidad
  y credenciales, invalida la generación anterior, limpia el reensamblado,
  reinicia contadores y conserva el motor/contexto musical (no se recarga el
  modelo). La socket UDP se reutiliza (el puerto no cambia).
- **Cierre/revocación**: ``POST /api/session/stop`` **y** ``POST /api/model/unload``
  invalidan la autorización de transporte y liberan hilos, buffers y socket
  (``unload`` cierra la sesión de audio antes de completar la descarga).

### 6.1 Política de expiración

- **Clave efímera**: vive solo en memoria durante la sesión; se descarta al
  cerrar/reconectar. No hay persistencia ni reutilización entre sesiones.
- **Tramas incompletas**: expiran a los 2 s (``FRAME_TTL_SEC``).
- **Ventana de reensamblado**: 32 tramas pendientes (≈1,28 s).

### 6.2 Agotamiento del espacio de numeración

``frame_id`` es uint32 (4 bytes). A 25 tramas/s, 2³² tramas ≈ **5,4 años** de
operación continua. Si se alcanzara el límite, el comportamiento definido es:
el contador se reinicia mediante una **reconexión autorizada** (que renueva
``stream_id`` y reinicia el plano de datos). No hay reinicio implícito por
retroceso de numeración.

### 6.3 Recuperación tras discontinuidades de numeración

Cuando un fragmento **ya autenticado y verificado en origen** llega con un
``frame_id`` por delante de la ventana de reensamblado (≥ 32 tramas ≈ 1,28 s),
el receptor **resincroniza** la ventana hasta él en lugar de quedarse sordo:

- cuenta las tramas perdidas (``stats.lost``),
- descarta los estados obsoletos de reensamblado (``_frame_buf``),
- registra la discontinuidad (``stats_frag.frags_out_of_window``),
- continúa recibiendo audio nuevo, sin reconstruir las tramas perdidas.

La memoria permanece acotada (la ventana no crece) y no se introduce retraso
acumulativo reproduciendo audio obsoleto. Un paquete **atrasado** (``frame_id``
anterior al esperado) se descarta como ``late`` y nunca autoriza un reinicio.

### 6.4 Separación de generaciones

Cada trama conserva una **generación interna de transporte** (distinta del
``stream_id`` de red) durante todo su recorrido: recepción, reensamblado,
encolado, inferencia, cola de salida y transmisión. Al cambiar de generación
(``bind_transport``/``reconnect``):

- se invalida la generación anterior,
- se vacían las colas de entrada y salida,
- se descarta, en el momento de firmar, cualquier trama cuya generación no
  coincida con la actual (``send_frame(..., generation=...)``), bajo el mismo
  candado que protege destino, clave e identidad.

Con esto una trama de la generación anterior **nunca** se firma con las
credenciales de la nueva ni se entrega al cliente nuevo, incluso si su
inferencia termina después del cambio de generación. La lectura de destino,
clave, identidad, contadores y generación para el envío se realiza bajo el mismo
candado (sección crítica breve; no se mantiene candado durante la inferencia).

## 7. Reconexión frente a reinicio del motor

La reconexión es un evento **solo de transporte**:

- Renueva ``stream_id`` y credenciales, limpia reensamblado y contadores.
- **No** reinicia el motor de inferencia ni recarga el modelo.
- **Conserva** el contexto musical (``StreamSession``). Razón documentada: el
  estado incremental del modelo es independiente del plano de datos; una
  interrupción de transporte no invalida el contexto. Un reinicio musical
  deliberado sigue disponible con ``POST /api/session/reset``.

No se implementa el reinicio implícito por retroceso sostenido de ``frame_id``: la reconexión exige autorización del
plano de control.

## 8. Validación de entrada

Cada datagrama, antes de tocar el estado de la sesión:

1. Cabecera íntegra y desempaquetable.
2. ``magic``/``version``/``type`` exactos.
3. ``direction`` válida.
4. ``payload_size == len(resto)`` exacto.
5. Carga no vacía y par (int16).
6. ``1 <= frag_total <= 64`` y ``0 <= frag_index < frag_total``.
7. Etiqueta HMAC válida para la clave de dirección.

Después, se comprueba identidad (``stream_id``), dirección y origen. Solo
entonces se incorporan datos a los buffers de la sesión. Un rechazo no altera
``remote``, la sesión ni las colas.

## 9. Observabilidad

Métricas nuevas (sin registrar claves, etiquetas completas, audio ni datos
privados):

- ``stats.invalid``: rechazos por validación estructural o etiqueta.
- ``stats.unauthorized``: rechazos por identidad/dirección/origen incorrectos.
- ``stats.stale``: tramas descartadas en el envío por pertenecer a una
  generación anterior.
- ``stats_frag.*``: duplicados, fuera de ventana (discontinuidad recuperada), inconsistentes, expiración, ocupación máxima.
- ``AudioServer.status()``: ``transport_bound``, ``stream_id`` (id, no clave),
  ``transport_generation`` (generación interna, no clave),
  ``session_binds``, ``reconnects``.
- ``SessionManager.status()``: ``transport_active``,
  ``transport_sessions_started/stopped/reconnects``.

## 10. Compatibilidad y migración

- Servidor y cliente deben actualizarse **conjuntamente**: el servidor de
  producción solo acepta v3 autenticado (no hay ruta v1/v2 sin autenticación).
- Los lectores v1/v2 se conservan únicamente como utilidades de prueba aislada
  de compatibilidad histórica (``pack_packet``/``unpack_packet`` y
  ``pack_fragment``/``unpack_fragment``); el plano de datos no los usa.
