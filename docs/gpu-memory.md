# Gestión de memoria GPU y VRAM

> La reserva de «~19 GB» que se observa con JAX sin configurar es su preasignación
> por defecto, no la necesidad del modelo. El servidor fija el presupuesto antes de
> inicializar CUDA.

## Mediciones de referencia (RTX 3090, 24 GiB)

| Magnitud | Valor |
| :-- | :-- |
| Reserva por defecto de JAX (75 %) | 18.446 MiB al iniciar CUDA |
| Consumo efectivo FP32 en régimen | 9,5–9,7 GiB |
| Presupuesto mínimo FP32 demostrado | **10 GiB** (9,5 GiB falla) |
| Presupuesto mínimo BF16 depthformer | **6 GiB** (5 GiB falla) |
| Sobrecoste fuera del pool (contexto CUDA) | ≈ 0,30 GiB |
| Configuración eficaz | `XLA_CLIENT_MEM_FRACTION` |
| BF16 selectivo | −4,3 GiB de VRAM en uso; **sin mejora de latencia** en la 3090 |
| Salida BF16 vs FP32 en GPU | **distinta** (diverge desde la 1.ª trama) |

## Modalidades

| Perfil | Precisión | Presupuesto (pool) | Activación |
| :-- | :-- | :-- | :-- |
| **Estándar** | FP32 | 10,5 GiB (recomendado) | Predeterminado |
| **Memoria reducida** | BF16 (solo matrices del depthformer) | 6,5 GiB | Explícita (experimental) |
| **CPU** | FP32/BF16 (backend CPU) | — (sin GPU) | Explícita (offline) |

El presupuesto de la modalidad se convierte en una fracción
`XLA_CLIENT_MEM_FRACTION = presupuesto / memoria_total` (unidades binarias, nunca
a partir de la memoria libre). La huella real del proceso es ≈ presupuesto + 0,3 GiB.

## Configuración

Precedencia inequívoca: **argumentos CLI > variables de entorno > `runtime.toml`
XDG > valores predeterminados**.

| Variable de entorno | Valores | Predeterminado |
| :-- | :-- | :-- |
| `MAGENTA_DEVICE` | `auto` · `gpu` · `cpu` | `auto` |
| `MAGENTA_PRECISION` | `fp32` · `bf16` | `fp32` |
| `MAGENTA_VRAM_BUDGET_GIB` | `auto` o un número > 0 | `auto` (10,5 fp32 / 6,5 bf16) |

Argumentos CLI equivalentes (compatibles con `--no-gpu`):

```bash
magenta-server                                   # FP32, presupuesto automático
magenta-server --precision bf16                   # BF16 experimental
magenta-server --device cpu                       # CPU forzada (offline)
magenta-server --vram-budget 10.5                 # presupuesto explícito en GiB
magenta-server --no-gpu                           # sinónimo de --device cpu
```

> **Los argumentos no admiten abreviaturas** (`--dev`, `--prec`, `--vram`,
> `--no-g` se rechazan con código de salida 2). Escribí la opción completa para
> que la configuración aplicada a JAX coincida con la que informa la API.
> Presupuestos por debajo del mínimo demostrado (FP32 10 GiB / BF16 6 GiB) se
> aceptan con un aviso, pero pueden fallar con `Out of memory`.

Configuración persistente XDG: `~/.config/magenta-linux/runtime.toml`:

```toml
[runtime]
device = "gpu"
precision = "fp32"
vram_budget_gib = 10.5
```

## Consulta desde la web

En la interfaz, la sección **Modelo** muestra dispositivo/precisión/presupuesto
(solicitado y efectivo) y la sección **Monitoreo** añade precisión y presupuesto.
La web **solo consulta** la configuración: no permite editarla ni guardarla en
`runtime.toml` (la edición dinámica está pendiente y exigirá reiniciar el
servidor, porque JAX configura el asignador al inicializar CUDA). La
configuración administrativa está protegida por el token de administración (no
es una ruta pública).

## Diagnóstico

El endpoint administrativo `/api/status` (token de administración) expone
`runtime` con: dispositivo solicitado/efectivo, precisión solicitada/efectiva,
presupuesto, fracción aplicada, memoria total/libre y avisos. La ruta pública
`/api/v1/model/status` **no** expone estos detalles.

- **GPU ausente**: `device_effective` queda `cpu` (o `unknown` sin JAX).
- **Memoria insuficiente**: la carga devuelve un error con el presupuesto, la
  memoria libre y las alternativas (BF16, presupuesto menor o liberar memoria).
  Al recargar dentro del mismo proceso, la comprobación usa el límite del
  asignador propio (`memory_stats()['bytes_limit']`) y no cuenta el pool propio
  como memoria ocupada por terceros.
- **Presupuesto inválido / backend incompatible / precisión no soportada**: error
  claro (no se modifica silenciosamente la precisión elegida).
- **Sin nvidia-smi ni NVML**: no se puede calcular ni garantizar la
  fracción solicitada antes de inicializar JAX. Para no introducir una reserva
  superior a la solicitada, la inicialización GPU se **rechaza** con un
  diagnóstico accionable («fijá `XLA_CLIENT_MEM_FRACTION` explícitamente o usá
  `--device cpu`»). Si `nvidia-smi` falta pero NVML (`libnvidia-ml.so`) está
  disponible, se usa NVML para leer la memoria total mediante la API v1
  (`nvmlDeviceGetMemoryInfo`). Una fracción `XLA_*_MEM_FRACTION`
  explícita en el entorno **prevalece** y se respeta (con aviso). La CPU forzada
  (`--device cpu`/`--no-gpu`) no se ve afectada.

## Descarga del modelo y VRAM

`unload_model` descarga el modelo, libera las referencias internas, limpia las
cachés de compilación de JAX (`jax.clear_caches()`) y recolecta ciclos
(`gc.collect()`), de modo que los pesos dejan de estar vivos dentro del proceso
(`bytes_in_use` ≈ 0). Aun así, la VRAM **puede no devolverse al sistema** mientras
el proceso JAX siga vivo: el asignador conserva su pool reservado. Distinguimos:

- **A. Tensores vivos** (`bytes_in_use`): se liberan al descargar.
- **B. Retención del asignador** (pool BFC reservado, `bytes_limit`): no se
  devuelve al sistema.
- **C. Memoria observada por NVML**: sigue mostrando el pool reservado.
- **D. Memoria devuelta al SO**: solo al terminar el proceso.

El mensaje de descarga informa `retained_gib` si quedan más de 0,5 GiB vivos. La
alternativa de un proceso de inferencia independiente (que sí devolvería la VRAM
al sistema) no está implementada.

### Recarga tras descargar

Al recargar dentro del mismo proceso, el pool propio ya está reservado y **no**
se cuenta como memoria ocupada por terceros. Se compara el límite del asignador
(`bytes_limit`) con el presupuesto solicitado con una **tolerancia del 3 %**,
porque JAX reserva ≈1,3 % menos de lo pedido (10,36328 GiB para 10,5 GiB y
6,41602 GiB para 6,5 GiB). Una comparación exacta rechazaba recargas válidas
(6 de 6); un presupuesto realmente incompatible (p. ej. 6,5 vs 10,5 GiB = 38 %)
sigue detectándose. La configuración distingue **presupuesto solicitado**
(`effective_budget_gib`), **presupuesto aplicado** (`vram_budget_applied_gib`,
fracción × memoria total), **fracción efectiva** (`mem_fraction`) y **límite del
asignador** (`bytes_limit`).

## Generación offline (modo Estudio) y memoria

`POST /api/generate` usa el codificador **incremental** trama a trama (el mismo
que el modo en vivo), con una trama final de ceros y descartando la primera
salida para compensar el retardo causal de 1 trama. La memoria GPU deja de crecer
con la duración. Se comprobaron **600 s** de audio en
ambas precisiones con los presupuestos originales y memoria GPU **constante**
entre 60 y 600 s (ver tabla al final). La salida se transfiere a RAM del
anfitrión en grupos de tramas (constante interna, sin acumular la canción en GPU).
Si aun así se agota la memoria, el servidor responde **507**
(`gpu_memory_exhausted`) con un mensaje legible en español, actualiza `last_error`
y permite reintentar; no emite un HTTP 500 vacío.

En CPU, el codificador incremental coincide al 100 % con el de lote completo; en
GPU pueden aparecer diferencias de redondeo que cambian un pequeño porcentaje de
tokens (hasta ~4 % de las tramas), igual que entre duraciones distintas del lote
completo. No se declara equivalencia musical basándose solo en igualdad numérica.

## Validación física (RTX 3090, driver 550.163.01)

Entrada
sintética, interfaz local, hasta 600 s comprobados.

| Magnitud | FP32 | BF16 |
| :-- | --: | --: |
| Presupuesto del asignador (pool) | 10,5 GiB | 6,5 GiB |
| Memoria de tensores en uso durante la generación | 9,6 GiB | 5,4 GiB |
| 600 s de audio generados en | 409 s | 376 s |
| Latencia p99 de inferencia en vivo | 32,4 ms | 30,0 ms |
| Recargas correctas | 8/8 (mismo proceso) | 8/8 (mismo proceso) |
| Memoria GPU entre 60 y 600 s | constante | constante |

Otros resultados: sin desplazamiento temporal del codificador (desfase 0, sin
deriva). Se distinguen el
**presupuesto del asignador** (pool BFC, 10,5/6,5 GiB), la **memoria de tensores
en uso** (9,6/5,4 GiB durante la generación), la **memoria total del proceso**
(NVML ≈ 10,9/6,9 GiB, incluye el contexto CUDA) y la **RAM del anfitrión**
(≈ 4,3 GiB en régimen, con pico transitorio mayor durante la carga).

## Limitaciones y hardware pendiente

- Solo la **RTX 3090** está probada físicamente. No se
  declara compatibilidad demostrada con otra GPU, ni universal con GPUs de 8 o
  12 GiB.
- Una GPU simulada en las pruebas **no** equivale a validación física.
- Los presupuestos (10,5 / 6,5 GiB) son los valores validados y **no se aumentan**.
- **Diez minutos (600 s) es la duración máxima comprobada**; no se declara
  duración ilimitada ni se extrapola más allá de ese valor.
- **BF16 es experimental y voluntario**: cambia la salida en GPU; no se declara
  equivalencia musical.
- La **guitarra real**, la **latencia acústica**, la **sincronización musical** y
  el **funcionamiento en vivo** real siguen pendientes; el funcionamiento en vivo
  validado es con entrada sintética (experimental).
- No hay presupuestos separados para Estudio y vivo (cambiarlos exige reiniciar el
  servidor).
