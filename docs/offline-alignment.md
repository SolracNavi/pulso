# Compensación temporal offline

Este documento describe la compensación temporal de **7 tramas (280 ms)** que se
aplica a la generación de archivos offline para corregir el adelanto sistemático
del acompañamiento.

## Origen del adelanto

El modelo MRT3 está entrenado para anticipar el audio:

| Concepto | Valor |
| :-- | --: |
| Anticipación entrenada | 8 tramas (320 ms) |
| Retardo del decodificador | −1 trama (−40 ms) |
| Retardo del codificador incremental | 0 (ya compensado en `encode()`) |
| **Adelanto neto de la salida guardada** | **7 tramas (280 ms = 13.440 muestras a 48 kHz)** |

En vivo, esa anticipación cubre la latencia de captura, cálculo y reproducción;
en un archivo esas demoras no existen y el adelanto queda audible (a 107 BPM
equivale exactamente a una corchea, lo que lo disimuló durante mucho tiempo).

## Qué hace la compensación

La compensación **retrasa** la salida 7 tramas y conserva la duración exacta
prevista (el número de muestras no cambia):

- **Sin pre-roll**: se antepone silencio de 7 tramas y se descartan las últimas
  7 tramas de la salida.
- **Con pre-roll**: se recuperan las últimas 7 tramas generadas durante el
  pre-roll y se usan como comienzo de la salida compensada. Si el pre-roll
  generó menos de 7 tramas (`P < 7`), la salida combina `7 − P` tramas de
  silencio seguidas de las `P` tramas disponibles.
- **Sin wrap circular**: nunca se traslada el final de la canción al comienzo.
- **Sin time-stretch, sin cuantización, sin correlación adaptativa por clip**:
  solo se reordenan/descartan tramas completas, sin alterar el tempo ni las
  muestras originales.

## Dónde se aplica

| Capa | Ubicación | Observación |
| :-- | :-- | :-- |
| Motor | `MRT3Engine.generate()` | Al final, en el dominio temporal nativo (int16 → float32), antes de cualquier remuestreo de exportación. Captura la cola de pre-roll. |
| Demo | `server/demo.py` | La demo usa la sesión de streaming (que no compensa) y aplica `align_offline_output` explícitamente, además de recuperar la trama perdida por el priming del encoder. |
| Rutas offline heredadas | `server/app.py`, `server/generation.py`, `server/jobs.py`, `server/recording.py`, `server/projects.py` | Estudio, `POST /api/generate`, API v1, versiones, capas de proyecto, mezclas y grabaciones, exportaciones WAV/FLAC. |

**No** se compensa:

- El transporte en vivo (`AudioServer` → `StreamSession.process`), donde la
  anticipación del modelo es parte de la latencia del sistema.
- `MRT3Engine.generate_streaming()` (ruta de streaming, sin compensación).

## Definición centralizada

Las constantes viven en `audio/constants.py` (fuente única, sin constantes
mágicas dispersas):

- `OFFLINE_ALIGNMENT_FRAMES = 7`
- `OFFLINE_ALIGNMENT_SAMPLES = 13.440`
- `OFFLINE_ALIGNMENT_MS = 280`

La función pura `inference.alignment.align_offline_output(output, *,
pre_roll_tail=None, alignment_frames=OFFLINE_ALIGNMENT_FRAMES,
frame_samples=FRAME_SAMPLES)` implementa la transformación y
`inference.alignment.alignment_metadata()` devuelve los metadatos registrados.

## Metadatos

Las generaciones nuevas registran la compensación aplicada:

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

Se escribe en los metadatos de la API v1 (`generation.py`), versiones
(`jobs.py`), capas de proyecto (`projects.py`, campo `params.alignment`),
grabaciones (`recording.py`) y demo (`demo.py`). La respuesta de
`POST /api/generate` añade las cabeceras `X-Alignment-Ms` y `X-Alignment-Frames`.

## Compatibilidad con material existente

- **No se aplica compensación retroactiva**: los proyectos y grabaciones antiguos
  se abren y reproducen tal cual. No hay migración automática.
- **Reproducir un archivo no vuelve a compensarlo**: la compensación ocurre solo
  al generar, nunca al leer/exportar un WAV ya guardado.
- **Exportar una generación compensada no la desplaza de nuevo**: la exportación
  solo remuestrea/codifica, no vuelve a alinear.
- **Duplicar un proyecto no altera su sincronización**: `ProjectStore.duplicate`
  copia archivos y metadatos sin recalcular alineación.
- **Añadir una capa nueva no modifica las anteriores**: cada capa es un archivo
  independiente; las antiguas no se reescriben.
- **Proyectos mixtos (capas antiguas sin compensar + nuevas compensadas)**: se
  abren y reproducen; las capas antiguas conservan su contenido histórico y no se
  re-alinean. La compensación se distingue por la presencia del campo
  `alignment` en los metadatos de cada capa.

### Aviso para quien compensaba a mano

Quienes venían desplazando manualmente 280 ms en su editor **deben dejar de
hacerlo** en las generaciones nuevas, que ya salen corregidas. Las grabaciones
históricas no cambian.

## Semántica temporal exacta

Dado un acompañamiento de `N` tramas (siempre un múltiplo entero de 40 ms, porque
el motor recorta la referencia a tramas completas) y `K = 7`:

- `keep = max(0, N − K)` tramas conservadas de la salida (las primeras).
- `head = min(N, K)` tramas de cabecera: silencio o cola de pre-roll.
- Resultado = `[head] + [salida[:keep]]`, con exactamente `N` tramas.

Para entradas que no son múltiplos de 40 ms, el motor ya trunca la referencia a
tramas completas antes de generar; la compensación conserva esa duración exacta
prevista.

## Verificación

- `tests/test_432_alignment.py`: función pura y motor simulado (señales
  deterministas, duraciones límite, pre-roll, ausencia de wrap/duplicación/doble
  compensación).
- `tests/test_432_demo.py`: la demo recupera la trama perdida y compensa una vez.
- La validación física en GPU real (desfase antes/después) está **pendiente**.
