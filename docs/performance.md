# Rendimiento (benchmarks)

Mediciones reales en una RTX 3090 (driver 550.163.01, CUDA 12.4, JAX 0.12.1).
Los benchmarks de GPU pueden gestionar la VRAM con los ganchos opcionales
`MAGENTA_PRE_START_CMD` / `MAGENTA_POST_STOP_CMD`.

> **Metodología**: los benchmarks de abajo
> (`benchmark.sh`) miden solo el bucle del Depthformer+decodificador (LLM).
> El **pipeline completo** (encoder SpectroStream + LLM + decodificador, con
> transferencias CPU↔GPU) se mide con `scripts/benchmark_full.py` y da
> **RTF ≈ 0.84–0.85** (33.7 ms/trama, p99 34.4 ms). Sigue siendo tiempo real
> (RTF < 1), con ~6 ms de margen por trama, pero no alcanza el 0.75 deseable.

## Benchmark pipeline completo (encoder + LLM + decoder)

Comando: `.venv/bin/python scripts/benchmark_full.py --duration 60`

| Métrica | Valor |
| :--- | :--- |
| **RTF** | **0.84** |
| ms/trama (media / p50 / p95 / p99) | 33.7 / 33.7 / 34.2 / 34.4 |
| Utilización GPU | 81 % |
| VRAM / RAM | 21.3 / 4.7 GB |

## Streaming en tiempo real

La inferencia **incremental** (encoder paso a paso + Depthformer, vía
`StreamSession`) era ~65 ms/trama por un `concatenate_sequences` que sincronizaba
la GPU. Tras eliminarlo:

| Etapa (por trama) | ms |
| :--- | :--- |
| encoder submit | 2.3 |
| device_get(codes) | 1.5 |
| build block | 0.4 |
| LLM submit | 6.2 |
| device_get(salida) | 45.8 → **~23** (tras el fix) |

**Streaming local: p50 33.4 ms, p95 33.9 ms, p99 34.3 ms (~30 tramas/s)** a
1920 MHz. Con la GPU ocupada por otro proceso se midieron
~63 ms/trama (~18 tramas/s), por debajo de tiempo real.

## Profiling del pipeline completo (por trama)

Medido en GPU (50 tramas calientes), separando etapas:

| Etapa | ms/trama |
| :--- | :--- |
| Encoder SpectroStream (submit + sync) | ~3.3 |
| device_get(codes) | 0.4 |
| Construcción del condicionamiento (block) | 0.5 |
| **LLM + decoder (cómputo GPU)** | **~28** |
| device_get(salida) | ~1–2 |

Total ~33–35 ms/trama (**RTF ~0.85–0.89**). El **cómputo GPU del LLM+decoder
domina (~28 ms)**; el encoder y las transferencias son secundarios (~5 ms).

### Conclusión sobre RTF < 0.75

Alcanzar 0.75 (30 ms/trama) exige reducir ~4–5 ms del cómputo del LLM+decoder, lo
que requiere **cuantización (int8/GPTQ)** o kernels optimizados (TensorRT/Triton),
fuera del alcance actual del backend JAX. Las micro-optimizaciones del encoder y
de las transferencias (~3 ms) no alcanzan por sí solas. Se conserva la calidad
musical (no se cuantiza sin validar).

## Benchmark LLM+decodificador (referencia, sin encoder)

Comando: `./scripts/benchmark.sh --duration 60`

| Métrica | Valor |
| :--- | :--- |
| Frames generados | 1500 (25 Hz) |
| Tiempo total | 42.14 s |
| **RTF** | **0.7024** |
| ms/trama (media) | 28.09 |
| ms/trama **p50** | 28.05 |
| ms/trama **p95** | 28.38 |
| ms/trama **p99** | 28.60 |
| ms/trama (máx) | 62.83 (un outlier de arranque) |
| Utilización GPU | 91 % |
| VRAM usada | 21.33 / 24 GiB |
| RAM del proceso | 4.27 GB |
| Carga del modelo | 57.8 s |

## Benchmark sostenido — 300 s (estabilidad)

Comando: `./scripts/benchmark.sh --duration 300`

| Métrica | Valor |
| :--- | :--- |
| Frames generados | 7500 |
| Tiempo total | 213.23 s |
| **RTF** | **0.7108** |
| ms/trama p50 / p95 / p99 | 28.41 / 28.88 / 29.08 |
| ms/trama (máx) | 60.29 |
| Utilización GPU | 90 % |
| RAM del proceso | 4.30 GB (estable, sin fuga) |

## Benchmark sostenido — 900 s (15 min)

Comando: `./scripts/benchmark.sh --duration 900`

| Métrica | Valor |
| :--- | :--- |
| Frames generados | 22500 |
| Tiempo total | 647.96 s |
| **RTF** | **0.720** |
| ms/trama p50 / p95 / p99 | 28.85 / 29.22 / 29.39 |
| ms/trama (máx) | 61.13 |
| Utilización GPU | 91 % |
| RAM del proceso | 4.27 GB (sin fuga) |

## Resumen de estabilidad (matriz completa 1/5/15 min)

| Duración | RTF | RAM | p99 |
| :--- | :--- | :--- | :--- |
| 60 s | 0.702 | 4.27 GB | 28.60 ms |
| 300 s | 0.711 | 4.30 GB | 29.08 ms |
| 900 s | 0.720 | 4.27 GB | 29.39 ms |

### Conclusiones

- **RTF estable ~0.70–0.72** en toda la matriz (1/5/15 min) — sin degradación.
- **Sin fuga de memoria** (RAM 4.27–4.30 GB constante).
- **Sin acumulación de latencia** (p99 ≈ 28.6–29.4 ms, sin deriva).
- El pico de ~60–63 ms es un único frame de arranque, no recurrente.

### Alcance de la medición

Este benchmark mide el bucle del Depthformer (un paso por trama, con KV-cache
persistente). El encoder SpectroStream (incremental) y el decodificador a audio
son rápidos (~1–2 ms/trama); el transporte de red añade latencia fija aparte. El
RTF de extremo a extremo estimado sigue estando por debajo de 1.

## Carga y precisión

- Carga del modelo: ~50–58 s (lectura del checkpoint FP32 de 9.47 GB + compilación
  XLA ~21 s + encoder ~20 s).
- Precisión: pesos FP32, cómputo BF16 (`compute_dtype=bfloat16` del modelo).
- VRAM: la cifra de ~21 GiB corresponde a la reserva por defecto de JAX. Con el
  presupuesto configurado por el servidor son ≈ 10,5 GiB (FP32); ver
  `docs/gpu-memory.md`.

## Comparación CPU vs GPU

| Backend | RTF |
| :--- | :--- |
| CPU (Ryzen 7 PRO 4750G) | ~59.8 |
| **GPU (RTX 3090)** | **0.70** |

La GPU es necesaria para tiempo real; la CPU sirve para verificación funcional.
