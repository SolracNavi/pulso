# Ejemplos de uso de la API v1

Base: `http://localhost:7860/api/v1`. Clave de API: `mg_<clave>`.

## Crear una clave

```bash
python3 scripts/api-key.py create --label "mi app"
# clave creada (guárdala, no se volverá a mostrar):
#   key: mg_...
```

## curl

```bash
BASE=http://localhost:7860/api/v1
KEY=mg_<clave>

# Salud y capacidades (sin clave)
curl -s $BASE/health
curl -s $BASE/capabilities

# Parámetros y perfiles (sin clave)
curl -s $BASE/parameters
curl -s $BASE/profiles

# Cargar el modelo (requiere clave)
curl -s -X POST -H "X-API-Key: $KEY" $BASE/model/load

# Analizar un WAV
curl -s -X POST -H "X-API-Key: $KEY" -F "file=@referencia.wav" $BASE/analyze

# Crear una generación (asíncrona)
curl -s -X POST -H "X-API-Key: $KEY" \
  -F "file=@referencia.wav" \
  -F "prompt=bass" -F "role=bass" \
  -F "variations=2" -F "pre_roll_sec=3" -F "output_format=wav" \
  $BASE/generations
# -> {"id":"a1b2c3d4e5f6","status":"queued"}

# Consultar progreso
curl -s -H "X-API-Key: $KEY" $BASE/generations/a1b2c3d4e5f6/progress

# Estado completo
curl -s -H "X-API-Key: $KEY" $BASE/generations/a1b2c3d4e5f6

# Descargar el acompañamiento (variación 0)
curl -s -H "X-API-Key: $KEY" \
  "$BASE/generations/a1b2c3d4e5f6/audio?variation=0" -o acompanamiento.wav

# Descargar metadatos
curl -s -H "X-API-Key: $KEY" $BASE/generations/a1b2c3d4e5f6/metadata -o meta.json

# Cancelar
curl -s -X POST -H "X-API-Key: $KEY" $BASE/generations/a1b2c3d4e5f6/cancel

# Eliminar temporales tras descargar
curl -s -X DELETE -H "X-API-Key: $KEY" $BASE/generations/a1b2c3d4e5f6
```

## Python (con el cliente incluido)

```python
from examples.api_client import MagentaClient

c = MagentaClient('http://localhost:7860', 'mg_<clave>')

print(c.health())

job_id = c.generate('referencia.wav', prompt='bass', role='bass',
                    variations=2, pre_roll_sec=3.0)

final = c.wait_done(job_id)          # sondea hasta done/error/cancelled
print(final['status'], final['error'])

for v in final['variations']:
    out = c.download_audio(job_id, f'acomp_{v["index"]}.wav', v['index'])
    print('descargado', out)

meta = c.metadata(job_id)
c.delete(job_id)                      # limpia los temporales
```

## Python (solo biblioteca estándar, sin `requests`)

El cliente `MagentaClient` usa `requests` si está disponible y, si no, cae a
`urllib`, de modo que funciona sin dependencias externas.

## Manejo de errores

- `401` — clave inválida o ausente.
- `409` — `model_not_loaded`: cargar el modelo con `POST /model/load`.
- `404` — `not_found` o `audio_no_disponible` (aún no generado).
- `400` — petición inválida (parámetro fuera de rango, WAV ilegible).

El cliente lanza `RuntimeError` con el código y el cuerpo del error.
