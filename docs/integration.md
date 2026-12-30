# Guía de integración (aplicaciones externas)

Cómo construir una aplicación independiente sobre Pulso sin acoplar tu
código al proyecto. La única interfaz es la **API REST v1** (`docs/api.md`).

## 1. Requisitos

- Un servidor Pulso corriendo (`magenta-server`), con el modelo
  cargado (`POST /api/v1/model/load`) o cargándolo bajo demanda.
- Una clave de API (ver `docs/authentication.md`).
- El servidor alcanzable por red (no se expone a Internet por defecto; ver
  `docs/authentication.md`).

## 2. Flujo típico

1. **Descubrir capacidades**: `GET /api/v1/capabilities` y `GET /api/v1/parameters`.
2. **Analizar** la referencia (opcional): `POST /api/v1/analyze` → BPM/tonalidad.
3. **Crear generación**: `POST /api/v1/generations` con el WAV + parámetros → `id`.
4. **Sondear** `GET /api/v1/generations/{id}/progress` hasta `done|error|cancelled`.
5. **Descargar** `GET /api/v1/generations/{id}/audio` (solo el acompañamiento) y
   `.../metadata`.
6. **Limpiar** `DELETE /api/v1/generations/{id}` cuando ya no haga falta.

## 3. Aislamiento de datos

- Cada clave tiene un `client_id`; los trabajos y sus archivos quedan aislados
  por `client_id`/`job_id`. Una aplicación no puede leer los trabajos de otra.
- Los trabajos de la API **no aparecen** en el historial musical de la web
  (`recordings/api_v1/` es independiente de `recordings/projects/` y `demos/`).
- No se aceptan rutas arbitrarias del filesystem: todos los parámetros de archivo
  son identificadores de trabajo o nombres validados internamente.

## 4. Autenticación en tu aplicación

- Guarda la clave en un secreto de tu app (no en el código fuente).
- Rota las claves con `scripts/api-key.py revoke` y crea una nueva; tu app solo
  cambia la clave.
- No uses el token de administración de la web (`MAGENTA_AUTH_TOKEN`) para
  aplicaciones consumidoras.

## 5. Consideraciones de rendimiento

- Las generaciones son secuenciales (una variación tras otra) para no agotar la
  VRAM; el servidor encola los trabajos.
- RTF ~0.85: una referencia de 60 s tarda ~51 s por variación. Usa `duration_sec`
  para limitar el cómputo si solo necesitas un fragmento.
- La descarga es el **acompañamiento solo**; mezcla en tu lado si lo necesitas.

## 6. Robustez

- Trata `409 model_not_loaded` intentando `POST /model/load` (o avisando al
  usuario de que el modelo no está disponible).
- Los trabajos `error` incluyen `error` con el motivo.
- Los trabajos son temporales: si no los eliminas, quedan en disco bajo
  `recordings/api_v1/<client_id>/<job_id>/`.

## 7. Contrato

El contrato completo está en `docs/api.md`, `docs/api-examples.md` y el OpenAPI
exportable en `docs/openapi.json` (también servido en `/openapi.json`). La API es
versionada: los cambios incompatibles irán a `/api/v2/`.
