# Guía de uso

## Requisitos

- **Servidor**: Linux x86_64 con GPU NVIDIA y CUDA 12 (probado: Debian 13, RTX 3090).
  ~10.7 GB de disco para pesos. La VRAM necesaria es ≈ 10,5 GiB de presupuesto en
  FP32 (≈ 6,5 GiB con BF16 de memoria reducida); la reserva por defecto de JAX
  (75 %) ya no rige porque el servidor configura el asignador. Ver
  `docs/gpu-memory.md` y `docs/system-requirements.md`.
- **Cliente**: Linux con PipeWire/JACK/ALSA y una interfaz de audio (PortAudio).
- Red local (o Tailscale) entre ambos.

## Instalación

La vía pública es el instalador por perfiles (`./install.sh`); tras instalar, usá
los **lanzadores** (`magenta-*`). Los scripts del checkout (`install-server.sh`,
`install-client.sh`, `download-models.sh`) son equivalentes de **desarrollo** y no
deben usarse como procedimiento público.

```bash
./install.sh --server --yes       # servidor (inferencia + web)
./install.sh --client --yes       # cliente de audio ligero (sin GPU)
./install.sh --full   --yes       # servidor + cliente
```

Los pesos se descargan/registran aparte (no se descargan al instalar salvo
`--with-models`):

```bash
magenta-models download mrt3_base    # ~10 GiB, reanudable + SHA-256
magenta-models import mrt3_base /ruta/a/los/pesos   # registrar sin copiar
```

## Arrancar el servidor

```bash
magenta-server
```

- Si la GPU es compartida, configurá los ganchos opcionales
  `MAGENTA_PRE_START_CMD` / `MAGENTA_POST_STOP_CMD` para liberar y restaurar la
  VRAM.
- Carga el modelo en GPU (~1 min) y sirve la web en **http://servidor:7860**.
- El **token de administración** es estable y se guarda (permisos `0600`) en
  `~/.local/state/magenta-linux/credentials/auth_token`. Para verlo:
  `cat ~/.local/state/magenta-linux/credentials/auth_token`; para rotarlo,
  arrancá con `--rotate-token` (o fijá `MAGENTA_AUTH_TOKEN`).

Opciones: `--host`, `--port`, `--no-gpu` (pruebas en CPU), `--rotate-token`. Por
defecto el servidor escucha solo en `127.0.0.1`; para usarlo desde otra máquina
(LAN o Tailscale) arrancá con `--host 0.0.0.0` o con la IP privada de esta
máquina.

> **Acceso remoto protegido**: los secretos del plano de control solo se
> entregan por loopback, HTTPS o una red declarada en `MAGENTA_PROTECTED_NETS`.
> Para controlar el servidor desde otro equipo por HTTP, declará la red protegida
> (p. ej. Tailscale):
>
> ```bash
> MAGENTA_PROTECTED_NETS=100.64.0.0/10 magenta-server --host <ip-tailscale>
> ```
>
> `--host` por sí solo no autoriza la entrega de secretos a un par remoto.

## Arrancar el cliente (en otra máquina)

```bash
export MAGENTA_PROTECTED_NETS=<red>          # misma red protegida que el servidor
export MAGENTA_AUTH_TOKEN=<token>            # nunca como argumento (aparece en ps)
magenta-client --server servidor --prompt bass --role bass
```

`MAGENTA_PROTECTED_NETS` (CIDR separadas por comas) debe estar en el entorno del
proceso del cliente **antes** de arrancarlo: el cliente valida la política de red
protegida y se niega a enviar credenciales a una red no declarada.

Opciones útiles: `--input-device`, `--output-device`, `--input-gain-db`,
`--monitor` (monitoreo directo). Usá **auriculares** para no realimentar el
acompañamiento al instrumento.

`--server` acepta tanto una dirección IP como un **nombre de servidor** (p. ej.
`localhost` o `servidor`). El nombre se resuelve una sola vez, se valida
contra la política de red protegida y la dirección resultante se reutiliza
de forma coherente para HTTP y UDP. Si el nombre resuelve a varias direcciones,
todas deben estar protegidas; en otro caso el cliente rechaza la conexión antes
de enviar credenciales.

### Arranque completo con un comando (`magenta-jam`)

```bash
magenta-jam                    # servidor en localhost (predeterminado)
magenta-jam --server servidor
```

Comprueba la disponibilidad del servidor y del modelo, valida la política de red
antes de enviar la credencial y lanza el cliente de audio. **No arranca el
servidor ni carga el modelo**: hacelo antes con `magenta-server` y la web. Si ya
hay una sesión musical activa, el arranque normal se rechaza; para sustituirla
deliberadamente (por ejemplo, tras un cierre forzado del cliente) usá
`--takeover`:

```bash
magenta-jam --takeover
```

Al cerrar el cliente con Ctrl-C, la sesión se libera automáticamente en el
servidor. Para detener la sesión desde fuera del cliente, usá `magenta-stop`.

## Interfaz web

1. Abrí `http://servidor:7860` (o `http://<ip-tailscale>:7860` desde el iPhone).
2. Ingresá el token de administración cuando lo pida. Podés marcar **"Recordar
   este dispositivo"** para no teclearlo de nuevo: se guarda una sesión
   independiente y revocable (no el token principal). Sin marcar, la credencial
   queda **solo en esta pestaña** (`sessionStorage`) y se pierde al cerrarla.
   Para **vincular un teléfono/tableta** sin teclear el token, generá un enlace
   con `curl -X POST -H "Authorization: Bearer <token>" http://<servidor>:7860/api/pair`
   y abrilo en el dispositivo; la vinculación crea una credencial propia y
   revocable (nunca el token principal).
3. **Cargar modelo** → **Iniciar** sesión (prompt + rol + CFG).
4. Elegí un **preset** (blues, jazz, rock, funk, reggae, bossa, folklore, chacarera,
   zamba, tango, ambiental, bajo+batería, piano, percusión, contrabajo, power trio).
5. Ajustá temperatura / top-k / CFG en vivo.
6. **Prueba offline**: subí un WAV y descargá el acompañamiento.

El audio en vivo va por **UDP** (puerto 7861), no por HTTP; la web es solo control
y monitoreo.

## Alineación temporal de las generaciones offline

El acompañamiento que descargás de **Estudio, versiones, capas, API v1, mezclas,
exportaciones y demo** ya sale **alineado** con la referencia: el servidor retrasa
la salida 7 tramas (280 ms) automáticamente. **No desplaces a mano** las
generaciones nuevas. Las grabaciones y proyectos antiguos no se modifican. Ver
`docs/offline-alignment.md`.

El servidor permanece **responsive** durante una generación (podés seguir usando
la web y el WebSocket), y el análisis de BPM informa el tempo real o su estado
(`silencio`, `señal insuficiente`, `sin pulso`, `error`) en lugar de 0.

## Grabación

- Endpoint `POST /api/generate?record=true` guarda instrumento, acompañamiento y
  mezcla (+ metadatos) en `recordings/<fecha>/`.
- `GET /api/recordings` lista; `GET /api/recordings/<dir>/<archivo>` descarga.
- Formato WAV (PCM_16) por defecto; FLAC disponible en `record_session(fmt='flac')`.

## Benchmarks

```bash
./scripts/benchmark.sh --duration 60    # RTF + percentiles (modelo real, GPU)
./scripts/benchmark.sh --duration 300   # estabilidad
```

Resultados en `benchmarks/*.json` y `docs/performance.md`. Puede gestionar la
VRAM con los ganchos opcionales `MAGENTA_PRE_START_CMD` / `MAGENTA_POST_STOP_CMD`.

## Verificación reproducible (transporte y cliente)

Todos usan motor simulado, audio sintético y loopback local; no requieren GPU ni
audio físico.

**Benchmark estéreo de referencia** (PCM int16, 48 kHz, 2 canales, 1920 muestras
por canal, 7680 bytes por trama, 40 ms, 7 fragmentos autenticados):

```bash
.venv/bin/python benchmarks/benchmark_transport_stereo.py --seconds 60 --repeats 3 --out /tmp/stereo.json
.venv/bin/python benchmarks/benchmark_transport.py --seconds 60 --repeats 3 --out /tmp/bench.json
```

**Pruebas prolongadas y de recuperación/reconexión:**

```bash
.venv/bin/python benchmarks/soak_transport.py --seconds 600 --out /tmp/soak.json
.venv/bin/python benchmarks/soak_418a.py --seconds 900 --out /tmp/soak_418a.json
.venv/bin/python benchmarks/soak_reconnect.py --reconnects 20 --out /tmp/reconnect.json
.venv/bin/python benchmarks/cut_recovery.py --out /tmp/cortes.json
.venv/bin/python benchmarks/generation_leak.py --cycles 40 --out /tmp/fuga.json
```

**Suite de tests** (CPU; no requiere GPU ni modelo real):

```bash
./scripts/run-tests.sh
# o directamente:
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests -q
```

**Pruebas del cliente musical simulado** (punto de entrada real + dispositivo
`sounddevice` simulado):

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests/test_client_sim.py -q
```

**Pruebas de navegador** (Playwright + Chromium headless; se omiten si Playwright
no está instalado):

```bash
.venv/bin/python tests/browser/run_browser_tests.py
```

**Pruebas de credenciales/autorización y arranque:**

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m pytest \
  tests/test_auth.py tests/test_api_keys_coherence.py tests/test_device_panel.py \
  tests/test_start_jam.py -q
```

## Parar

```bash
magenta-stop        # detiene la sesión musical (cliente local + sesión en el servidor)
```

Para detener el servidor por completo, `Ctrl-C` sobre `magenta-server` (o el
gancho de GPU si lo configuraste).

## Solución de problemas

- **`nvidia-smi` falla / "couldn't communicate"**: sin acceso a `/dev/nvidia*`
  (sandbox) o driver no cargado.
- **VRAM insuficiente**: el servidor evalúa la memoria contra el presupuesto de la
  modalidad (no contra un umbral fijo) y devuelve un diagnóstico con las
  alternativas (reducir `--vram-budget`, usar `--precision bf16` o liberar
  memoria). Ver `docs/gpu-memory.md`.
- **Salida silenciosa al inicio**: normal; el modelo hace warm-up durante las
  primeras tramas (~0.3 s).
- **Segfault al cerrar el proceso con threads**: problema conocido de teardown de
  XLA; no afecta al trabajo en vivo.
