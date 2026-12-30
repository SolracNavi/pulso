# System requirements — measured

> Valores **medidos** sobre Debian 13 (x86_64) con una NVIDIA RTX 3090 (24 GiB). **El
> hardware de pruebas no es un requisito mínimo universal**; la instalación y el
> arranque sin modelo no requieren GPU.

Unidades: **GB** (decimal, ×10⁹) y **GiB** (binario, ×2³⁰), indicadas explícitamente.

## Resumen por perfil

| Magnitud | CLIENT | SERVER | FULL |
| :--- | ---: | ---: | ---: |
| Descarga de dependencias (caché uv) | ~4.4 MiB | ~6.3 GiB | ~6.3 GiB (reutilizada) |
| Tamaño final del entorno (venv) | ~65 MiB | ~6.4 GiB | ~6.4 GiB |
| Espacio real en disco (fría, Δ `df`) | ~103 MB | ~6.39 GiB | ~6.5 GiB |
| Motor `magenta-rt` (vendor clonado) | — (no se instala) | ~tens of MB | ~tens of MB |
| Modelos (mínimo, 8 recursos `required`) | — | **9.75 GiB** (10.47 GB) | 9.75 GiB |
| Modelos (auxiliares, 2 recursos) | — | +0.26 GiB | +0.26 GiB |
| Modelos (total, 10 recursos) | — | **10.01 GiB** (10.74 GB) | 10.01 GiB |
| Caché uv (si se conserva aparte) | ~4.4 MiB | ~6.3 GiB | ~6.3 GiB |
| Espacio temporal máximo (descarga) | — | ~12.01 GiB (con margen 20 %) | ~12.01 GiB |
| Espacio máximo durante actualización | ~0.2 GiB | ~13 GiB (2 ranuras) | ~13 GiB |
| RAM (arranque sin modelo) | < 200 MB | ~2–3 GB (JAX) | ~2–3 GB |
| RAM (inferencia en régimen) | — | ~4.3 GB observada | ~4.3 GB |
| RAM (pico transitorio de carga FP32) | — | ≈ 10,1 GiB | ≈ 10,1 GiB |
| RAM (pico transitorio de carga BF16) | — | ≈ 18,7 GiB (hasta 22,6 GiB en recargas) | ≈ 18,7 GiB |
| VRAM (inferencia FP32) | — | ≈ 10,5 GiB de presupuesto (pool) + 0,3 GiB de contexto | ≈ 10,5 GiB |
| GPU | no requerida | NVIDIA CUDA 12 (para inferencia) | NVIDIA CUDA 12 |
| Audio | PortAudio + ALSA/PipeWire/Pulse/JACK | — | PortAudio + audio server |
| Duración instalación (caché fría) | ~8 s | ~3 min | ~15 s (caché caliente) |
| Duración instalación (caché caliente) | < 1 s (idempotente) | ~15 s | ~15 s |
| Descarga de modelos (aria2c, 4 conexiones) | — | ~8–9 min | ~8–9 min |

## Notas de interpretación

- **CLIENT** no instala `vendor/`, JAX, CUDA ni el motor; solo 6 paquetes
  (`numpy`, `sounddevice`, `soundfile`, `cffi`, `pycparser`, `typing-extensions`).
- **SERVER** instala 148 paquetes resueltos por `uv.lock` (136 instalados), con
  `jax[cuda12]` y las bibliotecas CUDA 12 (`cudnn`, `cublas`, `cufft`, …). El
  entorno y la caché uv comparten bloques por enlaces duros (uv), de modo que el
  consumo real en disco es ~6.4 GiB y no la suma de ambos.
- **FULL** reutiliza SERVER+CLIENT: un único motor y una única GPU. El delta real
  sobre SERVER es solo `sounddevice`.
- **Modelos**: el mínimo de descarga para inferencia es **9.75 GiB** (10 467 463 272
  bytes); los 2 recursos auxiliares (`decoder`/`quantizer` SpectroStream
  independientes) suman 0.26 GiB y no son necesarios para el backend JAX.
- **Actualización**: cada nueva ranura ocupa ~6.4 GiB; se conserva la anterior
  hasta activar la nueva (pico ~13 GiB con dos ranuras). `--uninstall` libera las
  ranuras administradas sin tocar pesos ni datos.
- **RAM/VRAM**: probado en **RTX 3090 (24 GiB)**. El modelo necesita ≈ 10,2 GiB de
  proceso en FP32 (≈ 6,2 GiB con el depthformer en BF16); el servidor configura el
  asignador según la modalidad. Otras GPU están **sin verificar** (ver
  `docs/gpu-memory.md`).
- **RAM vs VRAM vs reserva vs consumo**: la **VRAM** es la memoria de la GPU; el
  **presupuesto** (pool BFC) es cuánta VRAM pre-reserva JAX; el **consumo
  efectivo** es lo que el modelo usa dentro de ese pool; la **RAM del anfitrión**
  es aparte y tiene un pico transitorio durante la **carga** (mayor en BF16 porque
  se lee el checkpoint FP32 completo en RAM antes de convertir). En régimen la RAM
  vuelve a ~4,3 GiB; el pico de carga no se mantiene.

### Memoria para inferencia

Con el presupuesto del asignador fijado por `XLA_CLIENT_MEM_FRACTION`, se
distinguen (unidades binarias):

| Concepto | FP32 | BF16 | Nota |
| :--- | ---: | ---: | :--- |
| Mínimo para **cargar** el modelo | 10 GiB | 6 GiB | bajo este valor se avisa y puede fallar |
| Presupuesto del pool (predeterminado) | 10,5 GiB | 6,5 GiB | no se aumenta |
| Memoria para **streaming en vivo** | ≈ pool (constante) | ≈ pool (constante) | no crece con la duración |
| Memoria para **generación offline** | ≈ pool (codificador incremental) | ≈ pool | no crece con la duración |
| Reserva del asignador (`bytes_limit`) | ≈ 10,363 GiB | ≈ 6,416 GiB | ≈1,3 % bajo el presupuesto |
| Consumo total observado (NVML, proceso) | ≈ 10,9 GiB | ≈ 6,9 GiB | presupuesto + contexto CUDA |
| RAM del anfitrión (régimen) | ~4,3 GB | ~4,3 GB | pico transitorio mayor durante la carga |

La duración máxima **efectivamente comprobada** en el producto es **600 s** en
ambas precisiones (RTX 3090, driver
550.163.01): FP32 600 s en 409 s con ≈ 9,6 GiB en uso; BF16 600 s en 376 s con
≈ 5,4 GiB en uso, con memoria GPU constante entre 60 y 600 s. No se declara
duración ilimitada: **diez minutos es el máximo comprobado**, con entrada
sintética e interfaz local.

## Categorías de confianza

| Categoría | Detalle |
| :--- | :--- |
| **Comprobado** (medido aquí) | tamaño de venv/caché, espacio real en disco, tiempo de instalación fría/caliente, tamaño y hash de los 10 modelos, descarga reanudable, inferencia GPU offline (duración, VRAM, validez del audio). |
| **Estimado** (documentado, no re-medido) | RAM de inferencia (~4.3 GB), RTF sostenido (~0.85). |
| **No verificado** (plataformas) | otras GPUs, aarch64, otras distribuciones que no sean Debian 13. |
