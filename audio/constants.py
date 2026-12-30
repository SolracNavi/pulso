"""Constantes de audio compartidas (sin dependencias del motor de inferencia).

El cliente de audio importa estas constantes sin necesitar
magenta-rt/jax, que solo se instalan en el servidor.
"""

SAMPLE_RATE = 48_000
FRAME_SAMPLES = 1920  # 40 ms @ 48 kHz
FRAMES_PER_SEC = 25

# Compensación temporal offline de la salida generada.
#
# El motor MRT3 está entrenado para anticipar 8 tramas (320 ms) y el decodificador
# introduce 1 trama de retardo (40 ms). El retardo del codificador incremental ya
# queda compensado en `encode()` (ver `inference/engine.py`). Por tanto, el
# acompañamiento generado queda **7 tramas (280 ms) adelantado** respecto de la
# referencia. Para archivos offline ese adelanto debe deshacerse retrasando la
# salida 7 tramas y conservando la duración exacta (ver `inference/alignment.py`).
#
# No se aplica al transporte en vivo: allí la anticipación del modelo cubre la
# latencia de captura, cálculo y reproducción.
OFFLINE_ALIGNMENT_FRAMES = 7
OFFLINE_ALIGNMENT_SAMPLES = OFFLINE_ALIGNMENT_FRAMES * FRAME_SAMPLES  # 13.440
OFFLINE_ALIGNMENT_MS = int(round(OFFLINE_ALIGNMENT_SAMPLES / SAMPLE_RATE * 1000))  # 280
