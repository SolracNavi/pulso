# Resolución de problemas (troubleshooting)

## El modelo no carga

- **"VRAM libre insuficiente"**: la GPU está ocupada por otro proceso o el
  presupuesto configurado no cabe en la memoria libre. La evaluación de memoria se
  basa ahora en el presupuesto de la modalidad (FP32 ≈ 10,5 GiB de pool + 0,3 GiB
  de contexto; BF16 ≈ 6,5 GiB), no en un umbral fijo. Esperá a que se libere, reducí
  el presupuesto (`--vram-budget`), usá BF16 (`--precision bf16`) o cerrá los
  procesos que la usen. Ver `docs/gpu-memory.md`.
- **Error de CUDA/JAX**: verificá que `nvidia-smi` funcione y que `jax[cuda12]`
  esté instalado (`python -c "import jax; print(jax.devices())"`).
- La primera carga tarda ~1 minuto (compilación JIT + encoder). No es un cuelgue.

## Sin audio en la sesión en vivo

- Verificá que el **cliente de audio** esté corriendo y conectado al servidor
  (UDP, puerto 7861).
- Verificá que la sesión esté **iniciada** y el modelo **cargado** (web →
  Monitoreo).
- Revisá el **dispositivo de entrada** (interfaz/canal) en el cliente.

## Latencia alta

- Usá la **conexión directa** (Tailscale directo, no relay). Evitá WiFi
  congestionado.
- Elegí el perfil de jitter **"Baja latencia"** (menos amortiguación).
- La latencia típica de inferencia es ~33 ms; el resto es red y buffers.

## Cortes o clics en el acompañamiento

- El transporte usa **fragmentación + ocultación de pérdidas**: la mayoría de las
  pérdidas se recuperan sin silencios. Si hay cortes, revisá la red (pérdida de
  paquetes alta).
- Si la GPU está ocupada por otro proceso, la inferencia se ralentiza y el
  servidor descarta tramas (ver "Descartes internos" en Monitoreo).

## El acompañamiento no "sigue" mi armonía

- Es una **limitación conocida del modelo** (fidelidad armónica débil, chroma ≈ 0).
  Subir "CFG audio" no mejora esto. Probar con más variaciones ("3 versiones") y
  elegir la mejor, o ajustar el **rol** y el **prompt**.

## Sincronización y BPM

- **El acompañamiento offline ya sale alineado**: el servidor retrasa la salida
  7 tramas (280 ms) automáticamente. **No lo desplaces a mano** en las
  generaciones nuevas; las grabaciones y proyectos antiguos no se modifican.
  Ver `docs/offline-alignment.md`.
- **`/api/analyze` devuelve `bpm: 0`**: ahora es un valor legítimo solo para
  silencio, señal demasiado corta o sin pulso identificable; consultá
  `tempo.status` para distinguir la causa. Un `status: "error"` es un error
  interno del analizador (revisá los registros del servidor).
- **El servidor parece "colgado" al generar**: ya no se congela; la web y el
  WebSocket siguen respondiendo durante la generación offline.

## Errores de la API

- `401` — clave de API inválida/ausente (usá `X-API-Key`).
- `409 model_not_loaded` — cargá el modelo (`POST /api/v1/model/load`).
- `409 live_session_active` — hay una sesión en vivo activa; detenela antes de
  generar offline.
- `507 gpu_memory_exhausted` — al generar offline se agotó la memoria de GPU. La
  respuesta incluye `detail` (mensaje legible en español) y `hint` (acción
  sugerida, sin recomendar BF16 si ya estás en BF16). El error se refleja en
  `last_error` y en la web. Aumentá el presupuesto (`--vram-budget`), usá BF16
  (`--precision bf16`) o reducí la duración de la referencia, y reintentá.
- Ver `docs/api.md`.

## Errores de memoria (generación offline y recarga)

- **`Out of memory` al generar offline (modo Estudio)**: el presupuesto de VRAM
  no alcanza para la ruta de generación. Subí el presupuesto (`--vram-budget`) o
  usá BF16 (`--precision bf16`); si ya estás en BF16, liberá memoria de GPU. El
  servidor devuelve `507` con un mensaje legible (`gpu_memory_exhausted`); el
  detalle técnico queda en los registros, no en la respuesta. No es un fallo
  interno genérico.
- **No puedo recargar el modelo tras descargarlo**: la recarga dentro del mismo
  proceso compara el límite del asignador JAX (`bytes_limit`) con el presupuesto
  con una tolerancia del 3 % (JAX reserva ≈1,3 % menos de lo pedido). Si pedís un
  presupuesto mayor que el pool reservado (cambio real de presupuesto), debés
  **reiniciar el servidor** (no se puede ampliar el pool de JAX en caliente).
- **`VRAM libre insuficiente` en la recarga**: si el servidor ya inicializó la
  GPU, la comprobación no debería contar el pool propio como ocupado; si persiste,
  reiniciá el servidor. Ver `docs/gpu-memory.md`.
- **Tras descargar el modelo, la web muestra «VRAM libre < requerida»**: la
  interfaz usa la misma semántica que la evaluación de carga: con el
  backend ya inicializado muestra la **reserva propia reutilizable** (y la recarga
  es posible), en lugar de comparar la memoria libre externa de `nvidia-smi` con
  lo requerido. Si en su lugar muestra una insuficiencia real, es porque la
  reserva propia no alcanza el presupuesto o no hay telemetría fiable.
- **Presupuesto bajo el mínimo (FP32 10 GiB / BF16 6 GiB)**: se acepta con un
  aviso, pero puede fallar con OOM. Usá el mínimo o más.
- **«no se pudo determinar la memoria total de la GPU»**: `nvidia-smi` y NVML no
  están disponibles, así que no se puede aplicar el presupuesto de forma segura.
  Fijá `XLA_CLIENT_MEM_FRACTION` explícitamente o usá `--device cpu` (`--no-gpu`).
  Si falta solo `nvidia-smi`, el fallback NVML usa la API v1
  (`nvmlDeviceGetMemoryInfo`).

## Verificación

```bash
./scripts/run-tests.sh            # tests (entorno de desarrollo)
./scripts/check-hardware.sh       # GPU/CUDA
.venv/bin/python scripts/latency_diag.py <server>  # latencia de red
```
