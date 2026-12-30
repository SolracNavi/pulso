# API pública de Pulso (v1)

Contrato definitivo de la API REST versionada. Base: `http://<host>:7860/api/v1`.

La API pública es **independiente** de la interfaz web: usa sus propias
credenciales (claves de API revocables), no el token de administración de la web.

## Autenticación

Cada petición lleva una clave de API en la cabecera:

```
X-API-Key: mg_<clave>
```

o bien `Authorization: Bearer mg_<clave>`. Los endpoints de solo lectura
(`/health`, `/version`, `/capabilities`, `/model/status`, `/profiles`,
`/parameters`) no requieren clave; el resto sí.

Las claves se gestionan con `scripts/api-key.py` (create/list/revoke) o, para el
rol administrador, mediante `POST/DELETE /api_keys`. Cada clave tiene un
`client_id` que **aísla los archivos de sus trabajos**: un cliente no puede leer
los trabajos de otro.

### Roles

Cada clave tiene un rol:

| Rol | Operaciones |
| :--- | :--- |
| `client` | Operaciones musicales: análisis, generaciones, cola y recursos. |
| `admin` | Todo lo del cliente, más la gestión de claves (`/api_keys`) y el ciclo de vida del modelo (`/model/load`, `/model/unload`). |

Códigos de error: **`401`** cuando la credencial está ausente o es inválida
(autenticación); **`403`** cuando la credencial es válida pero el rol no tiene
permiso (autorización).

La API v1 es **independiente** del token de administración que protege la
interfaz web y las rutas `/api/*` (ver `docs/authentication.md`). El token de
administración **no** autoriza las rutas de la API v1, y una clave de API
(incluso de rol `admin`) **no** autoriza las rutas web `/api/*`. La
documentación interactiva (`/docs`, `/redoc`, `/openapi.json`) requiere el token
de administración y puede desactivarse con `MAGENTA_DISABLE_DOCS=1`.

## Convenciones

- Formato de entrada de audio: **WAV** (PCM o float), cualquier frecuencia de
  muestreo; se remuestrea a 48 kHz mono→estéreo.
- Formato de salida: WAV o FLAC (ver `/parameters`).
- Los trabajos son **asíncronos**: `POST /generations` devuelve `202` con un
  `id`; se consulta el progreso por separado.
- Errores: códigos HTTP estándar (`400` petición inválida, `401` sin clave,
  `404` no encontrado, `409` modelo no cargado, `500` interno). El cuerpo de
  error es `{"detail": "..."}`.

## Endpoints

### Información

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| GET | `/health` | Estado de vida (`model_loaded`, versión). Sin clave. |
| GET | `/version` | Versiones de software, modelo y API. Sin clave. |
| GET | `/capabilities` | Capacidades y limitaciones declaradas. Sin clave. |
| GET | `/model/status` | Disponibilidad y versión del modelo (mínimo). Sin clave. |
| GET | `/resources` | GPU y disco. Requiere clave (rol `client` o `admin`). |
| GET | `/profiles` | Perfiles de interpretación. Sin clave. |
| GET | `/parameters` | Parámetros soportados y rangos. Sin clave. |

### Modelo

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| POST | `/model/load` | Carga el modelo en VRAM. Requiere rol `admin`. |
| POST | `/model/unload` | Descarga el modelo. Requiere rol `admin`. |

### Análisis

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| POST | `/analyze` | Multipart con `file` (WAV) → BPM, tonalidad, duración, densidad. Requiere clave. |

### Generaciones (asíncronas)

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| POST | `/generations` | Crea un trabajo (multipart). Requiere clave. |
| GET | `/generations/{id}` | Resumen del trabajo. Requiere clave. |
| GET | `/generations/{id}/progress` | Progreso/ETA. Requiere clave. |
| GET | `/generations/{id}/audio?variation=0` | Descarga el acompañamiento (solo acompañamiento, sin la referencia). Requiere clave. |
| GET | `/generations/{id}/metadata` | Metadatos completos. Requiere clave. |
| POST | `/generations/{id}/cancel` | Cancela el trabajo. Requiere clave. |
| DELETE | `/generations/{id}` | Elimina los archivos temporales. Requiere clave. |
| GET | `/queue` | Trabajos del cliente. Requiere clave. |

### Claves (solo rol `admin`)

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| GET | `/api_keys` | Lista las claves (solo metadatos, sin la clave completa). Requiere rol `admin`. |
| POST | `/api_keys` | Crea una clave (`{"label": "...", "role": "client"|"admin"}`). La clave completa se devuelve una única vez. Requiere rol `admin`. |
| DELETE | `/api_keys/{key_id}` | Revoca una clave por su `key_id`. Requiere rol `admin`. |

## Especificación de generación (`POST /generations`)

Multipart/form-data:

| Campo | Tipo | Requerido | Descripción |
| :--- | :--- | :--- | :--- |
| `file` | WAV | sí | Audio de referencia. |
| `prompt` | string | no | Prompt musical (MusicCoCa). Por defecto `"bass"`. |
| `role` | string | no | Rol instrumental (`bass`, `drums`, `other`, `bass+drums`, …). |
| `duration_sec` | float | no | Recorta la referencia a esta duración. |
| `seed` | int | no | Semilla base (por defecto 0). |
| `temperature` | float | no | 0.1–2.0 (por defecto 1.0). |
| `top_k` | int | no | 1–100 (por defecto 30). |
| `cfg_musiccoca` | float | no | −1.0–4.0 (por defecto 1.4). |
| `cfg_audio` | float | no | 0.0–2.0 (por defecto 0.6). |
| `cfg_role` | float | no | −1.0–4.0 (por defecto 3.6). |
| `profile` | string | no | Perfil que sobrescribe prompt/rol/parámetros (los explícitos ganan). |
| `pre_roll_sec` | float | no | Pre-roll de contexto en segundos (0–8 s). Contrato histórico; se conserva para compatibilidad. |
| `tempo_mode` | string | no | Modo de tempo de referencia: `auto`, `manual` o `libre`. Por defecto `auto` (solo aplica si se envía alguno de los parámetros musicales nuevos). |
| `bpm` | float | no | BPM manual (30–300, finito). Requerido en `tempo_mode=manual`. |
| `pre_roll_beats` | string | no | Pre-roll en pulsos: `0`, `4`, `8`, `16` o `auto`. |
| `variations` | int | no | 1–10 variaciones (semillas consecutivas). |
| `output_format` | string | no | `wav` o `flac`. |
| `output_sample_rate` | int | no | 44100 o 48000. |
| `output_bit_depth` | string | no | `PCM_16`, `PCM_24` o `FLOAT`. |

### Respuesta de `POST /generations`

```json
{ "id": "a1b2c3d4e5f6", "status": "queued" }
```

### Respuesta de `GET /generations/{id}`

```json
{
  "id": "a1b2c3d4e5f6",
  "status": "running",
  "progress": 0.5,
  "done": 1,
  "total": 2,
  "eta_sec": 30.0,
  "elapsed_sec": 30.0,
  "error": null,
  "params": { "prompt": "bass", "role": "bass", "temperature": 1.0, "top_k": 30,
              "cfg": {"musiccoca": 1.4, "audio": 0.6, "role": 3.6},
              "pre_roll_sec": 3.0, "variations": 2,
              "output": {"format": "wav", "sample_rate": 48000, "bit_depth": "PCM_16"} },
  "variations": [{"index": 0, "seed": 0, "file": "accompaniment_00.wav",
                  "duration_sec": 12.0, "sample_rate": 48000}],
  "software_version": "0.5.0-beta.1",
  "model_version": "mrt3_base"
}
```

`status` ∈ `queued | running | done | error | cancelled`.

## Alineación temporal

El acompañamiento generado se entrega **compensado temporalmente**: se retrasa
7 tramas (280 ms a 48 kHz) para corregir el adelanto sistemático del modelo. La
compensación es automática y fija; **no** hay que desplazar manualmente las
generaciones nuevas. Los metadatos de cada trabajo registran:

```json
{
  "alignment": {
    "strategy": "offline_frame_shift_v1",
    "applied_ms": 280,
    "applied_samples": 13440,
    "applied_frames": 7,
    "sample_rate": 48000
  }
}
```

El contrato de la API **no cambia** (mismos campos y formatos); solo se añade el
campo `alignment` a los metadatos. Ver `docs/offline-alignment.md`. Quien antes
compensaba 280 ms a mano debe dejar de hacerlo en las generaciones nuevas.

## Tempo de referencia y pre-roll

El BPM (detectado o manual) es una **referencia** que solo dimensiona el pre-roll
(`segundos = pulsos × 60 / BPM`, redondeado a tramas de 40 ms). **No** es un
control de tempo del motor: MRT3 sigue el pulso real del audio, sin cuantizar ni
estirar. Los metadatos de cada generación registran los parámetros **solicitados
y efectivos**:

```json
{
  "tempo": {
    "mode": "auto",
    "bpm_requested": null,
    "reference_bpm": 120.0,
    "source": "detected",
    "reliable": true,
    "warning": null,
    "pre_roll": {
      "beats_requested": "auto",
      "beats_effective": 8,
      "seconds_theoretical": 4.0,
      "frames": 100,
      "samples": 192000,
      "seconds_effective": 4.0,
      "frames_effective": 100
    }
  }
}
```

- `tempo_mode=auto`: usa el análisis disponible; si no es fiable no impone un
  tempo arbitrario y el pre-roll en pulsos se desactiva.
- `tempo_mode=manual`: el BPM manual prevalece (validación 30–300, finito).
- `tempo_mode=libre`: sin imposición de BPM.
- `pre_roll_beats=auto`: 8 pulsos con referencia fiable, 0 en caso contrario.

Ver `docs/tempo-y-preroll.md`. El contrato histórico `pre_roll_sec` (segundos)
sigue soportado sin cambios.

## Análisis

`POST /analyze` devuelve `bpm` (número, 0.0 cuando no es analizable) y además
`tempo` con el estado distinguido:

```json
{
  "bpm": 120.0,
  "tempo": {"bpm": 120.0, "status": "detected"}
}
```

`tempo.status` ∈ `detected | uncertain | silence | insufficient | no_pulse | error`.
- `detected`: tempo con periodicidad clara (el único estado con `bpm`).
- `uncertain`: pulso incierto (ruido, un golpe único, rubato, acorde sostenido);
  no se informa un tempo fiable (`bpm` es `null`).
- `silence` / `insufficient` / `no_pulse`: sin señal, demasiado corta o sin
  transitorios identificables.
- `error`: error interno del analizador (no se oculta devolviendo 0).

El campo `detail` (texto legible del estado) solo aparece en los estados
distintos de `detected`; no se emite `"detail": null` en la respuesta.

## Versión y evolución

- La API está versionada en la ruta (`/api/v1/`). Los cambios incompatibles
  irán a `/api/v2/`.
- `GET /version` devuelve `api_version: "v1"` para que el cliente verifique.
- El contrato completo en OpenAPI está en `/openapi.json` y en
  `docs/openapi.json`.
