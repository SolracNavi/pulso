# Pulso

**Tocá tu instrumento. Dejá que la inteligencia artificial te acompañe.**

[![CI](https://github.com/SolracNavi/pulso/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SolracNavi/pulso/actions/workflows/ci.yml)

[Read this in English](README.md)

Pulso es una aplicación de código abierto para Linux que genera acompañamientos
musicales. Grabá tu guitarra, piano u otro instrumento y generá líneas de bajo,
baterías y otros instrumentos directamente en tu computadora.

Sin procesamiento en la nube. Sin suscripciones. Tus grabaciones permanecen en tu
equipo.

Basado en [Magenta RealTime 3](https://github.com/magenta/magenta-realtime) de
Google DeepMind.

> **Estado: beta experimental.** Generar acompañamiento a partir de un archivo de
> audio funciona y está verificado en hardware real. El acompañamiento en vivo está
> implementado, pero todavía **no** se validó con un instrumento físico.
>
> Pulso es un proyecto comunitario independiente. No está afiliado a Google ni
> cuenta con su patrocinio o respaldo.

![Pestaña Estudio de Pulso: estilo, rol y presets](docs/images/studio.png)

## Contenido

[Qué podés hacer](#qué-podés-hacer) ·
[Qué funciona hoy](#qué-funciona-hoy) ·
[Requisitos](#requisitos) ·
[Inicio rápido](#inicio-rápido) ·
[Tu primer acompañamiento](#tu-primer-acompañamiento) ·
[Uso local y distribuido](#uso-local-y-distribuido) ·
[GPU y memoria](#gpu-y-memoria) ·
[API](#api) ·
[Limitaciones conocidas](#limitaciones-conocidas) ·
[Hoja de ruta](#hoja-de-ruta) ·
[Contribuir](#contribuir) ·
[Licencia](#licencia) ·
[Créditos](#créditos)

## Qué podés hacer

- Subir un WAV de tu instrumento y obtener un acompañamiento alineado con él.
- Elegir el rol (`bass`, `drums`, `other` o combinaciones), un estilo o un preset, y
  generar varias versiones para comparar.
- Definir un tempo de referencia de forma automática, a mano o con Tap Tempo. Con él se
  calcula un pre-roll de 4, 8 o 16 pulsos que le da contexto al modelo antes de tu toma.
- Armar proyectos con pistas en capas y exportar en WAV o FLAC.
- Manejar todo lo anterior desde tu propio software con una API REST versionada.
- Experimentar con sesiones en vivo: un cliente de audio captura tu interfaz e
  intercambia audio con el servidor por UDP autenticado.

La interfaz web, los mensajes de la línea de comandos y los comentarios del código
están en español.

**Proyectos** guarda tu toma y las capas generadas para ella:

![Proyectos con capas](docs/images/projects.png)

**Comienzo y tempo**, con Tap Tempo y pre-roll medido en pulsos:

<img src="docs/images/tempo.png" alt="Modo de tempo, Tap Tempo y pre-roll" width="640">

**En el teléfono**, desde la misma red:

<img src="docs/images/mobile.png" alt="Pulso en una pantalla de teléfono" width="280">

Las capturas muestran la interfaz real con proyectos sintéticos y sin modelo
cargado. Todavía no hay una demostración sonora pública.

## Qué funciona hoy

| Área | Estado |
| :--- | :--- |
| Generación offline a partir de un archivo de audio | Verificada en una RTX 3090, con tomas de hasta 10 minutos |
| Interfaz web, proyectos, exportación y API | Verificadas con pruebas automáticas, incluido un navegador real |
| Instalador (cliente, servidor y completo) | Verificado en Debian 13 |
| Servidor y cliente en dos máquinas | Verificado con archivos de audio como fuente, no con un instrumento |
| Acompañamiento en vivo | Experimental: verificado solo con motor y dispositivo de audio simulados, y entrada sintética |
| Tocar en vivo con un instrumento físico, latencia acústica | **Sin verificar** |
| GPU distintas de la RTX 3090, otras distribuciones | **Sin verificar** |

## Requisitos

**Servidor** (ejecuta el modelo)

- Linux x86_64. Probado en Debian 13.
- GPU NVIDIA con driver compatible con CUDA 12. El modelo ocupa unos 10,5 GiB de
  VRAM por defecto, o unos 6,5 GiB en el modo experimental de memoria reducida.
  Solo se probó la RTX 3090 (24 GiB).
- Unos 6,5 GiB de disco para el software y 10 GiB para los pesos del modelo.

**Cliente de audio** (solo para sesiones en vivo): cualquier Linux con PortAudio y
ALSA, PipeWire, PulseAudio o JACK. No necesita GPU.

También hacen falta `git`, `curl`, `tar` y Python 3. El instalador obtiene `uv` y
Python 3.12 si faltan. Nunca pide `sudo`.

## Inicio rápido

En una máquina con GPU NVIDIA:

```bash
git clone https://github.com/SolracNavi/pulso.git
cd pulso
./install.sh --server --yes            # instala en tu directorio personal
magenta-models download mrt3_base      # unos 10 GiB, reanudable y verificado
magenta-server                         # sirve http://127.0.0.1:7860
```

Abrí <http://127.0.0.1:7860> y pegá el token de administración, que está en
`~/.local/state/magenta-linux/credentials/auth_token`.

Si no se encuentra `magenta-models`, agregá `~/.local/bin` a tu `PATH`.

> Los comandos, las variables de entorno y los directorios de datos conservan el
> prefijo técnico original del proyecto (`magenta-*`, `MAGENTA_*`,
> `~/.local/share/magenta-linux`).

### Perfiles de instalación

| Comando | Instala |
| :--- | :--- |
| `./install.sh --server` | Servidor de inferencia, interfaz web y API |
| `./install.sh --client` | Cliente de audio liviano, sin paquetes de GPU |
| `./install.sh --full` | Ambos, en una sola máquina |

Con `--dry-run` ves el plan sin cambiar nada. Después, `magenta-install` se ocupa de
`--status`, `--verify`, `--rollback` y `--uninstall`. Desinstalar conserva tus
grabaciones, proyectos, credenciales y pesos. Más detalles en la
[guía de instalación](docs/guia-instalacion.md).

### Pesos del modelo

Los pesos no forman parte de este repositorio. `magenta-models download mrt3_base`
los obtiene del repositorio oficial de Google en Hugging Face, en una revisión fija,
y comprueba el SHA-256 de cada archivo. Si ya los tenés,
`magenta-models import mrt3_base /ruta/a/los/pesos` los registra sin copiarlos.
Tienen su propia licencia: ver [MODEL_LICENSES.md](MODEL_LICENSES.md) y la
[guía de modelos](docs/model-management.es.md).

![Pestaña Configuración con los controles del modelo](docs/images/model.png)

## Tu primer acompañamiento

1. Iniciá `magenta-server`, abrí la web e ingresá con el token.
2. Tocá **Cargar modelo (GPU)**. La primera carga tarda alrededor de un minuto.
3. Abrí la pestaña **Estudio** y elegí un rol y un estilo. Para empezar conviene una
   grabación con un pulso claro y estable.
4. En **Prueba offline (WAV → acompañamiento)**, elegí un WAV de tu instrumento y
   tocá **Generar**.
5. Escuchá, descargá el resultado o usá **3 versiones** para comparar alternativas.

Recorrido más largo: [manual para músicos](docs/manual-musico.md).

## Uso local y distribuido

Por defecto el servidor escucha solo en `127.0.0.1`. Para usarlo desde otra máquina,
hacelo escuchar en una dirección privada **y** declará la red en la que confiás; el
servidor se niega a entregar credenciales por HTTP simple a cualquier otra red:

```bash
MAGENTA_PROTECTED_NETS=192.168.1.0/24 magenta-server --host 192.168.1.10
```

Para una sesión en vivo, en la máquina con la interfaz de audio:

```bash
export MAGENTA_PROTECTED_NETS=192.168.1.0/24
export MAGENTA_AUTH_TOKEN=...          # el token del servidor
magenta-client --server 192.168.1.10 --prompt bass --role bass
```

Los paquetes de audio en vivo están autenticados pero **no cifrados**. Usá una red
local de confianza o una VPN y nunca expongas el servidor a Internet. Ver
[autenticación y política de red](docs/authentication.md).

## GPU y memoria

```bash
magenta-server                                   # FP32, unos 10,5 GiB
magenta-server --precision bf16                  # experimental, unos 6,5 GiB
```

`--vram-budget` cambia la memoria reservada para el modelo. `--no-gpu` inicia la
interfaz y la API sin GPU: sirve para desarrollar, pero es demasiado lento para
inferencia en tiempo real. Ver [memoria de GPU](docs/gpu-memory.md).

## API

La API REST está bajo `/api/v1/` y usa claves de API. Desde la carpeta del repositorio, creá
una. La clave completa se muestra una sola vez:

```bash
python3 scripts/api-key.py create --label mi-app
```

Cargala en una variable para esta terminal. `read -s` oculta lo que pegás y no lo deja en
el historial del shell:

```bash
read -rsp 'Clave de API: ' PULSO_KEY; echo
```

Después, con el modelo cargado, pedí una generación:

```bash
curl http://127.0.0.1:7860/api/v1/capabilities
curl -X POST http://127.0.0.1:7860/api/v1/generations \
  -H "X-API-Key: $PULSO_KEY" \
  -F file=@guitarra.wav -F prompt=bass -F role=bass
unset PULSO_KEY                                       # al terminar
```

La respuesta incluye el `id` para consultar el progreso y descargar el resultado.

[Referencia](docs/api.md) · [Ejemplos](docs/api-examples.md) ·
[Cliente en Python](examples/api_client.py) · [OpenAPI](docs/openapi.json)

## Limitaciones conocidas

- El modelo sigue la armonía de forma aproximada y puede tocar notas que choquen con
  las tuyas; ayuda generar varias versiones.
- El rol es una guía, no una separación de pistas: una pista de "bajo" puede
  contener otros sonidos.
- Pulso está pensado para acompañar audio existente, no para crear música solo a partir
  de texto. El modelo no necesariamente se detiene cuando vos parás: puede seguir tocando
  durante silencios y pausas, o entrar durante un comienzo en silencio.
- El BPM manual y el Tap Tempo son una referencia para la preparación inicial. No fijan el
  tempo del motor durante el resto de la interpretación.
- La detección de tempo puede fallar con rubato, material escaso o compases
  complejos. En esos casos, definí la referencia a mano.
- En las sesiones en vivo, una pausa del motor deja alrededor de medio segundo de
  latencia adicional que no se recupera hasta reiniciar la sesión.

Lista completa: [capacidades y limitaciones](docs/capabilities.md).

## Hoja de ruta

Lo próximo es la validación en vivo con instrumentos reales, un mejor seguimiento
musical, la recuperación de latencia e informes de otras GPU. Ver
[ROADMAP.md](ROADMAP.md) (en inglés).

## Contribuir

Son bienvenidos los informes de errores y de hardware, las traducciones y el código;
la mayor parte se puede desarrollar sin GPU. Empezá por
[CONTRIBUTING.md](CONTRIBUTING.md) y el [índice de documentación](docs/README.md).
Para vulnerabilidades, seguí [SECURITY.md](SECURITY.md). Podés escribir en español
o en inglés.

## Licencia

El código propio de Pulso está bajo la [licencia Apache 2.0](LICENSE). Copyright 2026 Carlos Ponticelli.

Los parches de [`patches/`](patches/) modifican Magenta RealTime y están bajo
Apache-2.0. Los pesos del modelo no se distribuyen aquí y están bajo CC BY 4.0. Ver
[MODEL_LICENSES.md](MODEL_LICENSES.md) y
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Créditos

- Creado por Carlos Ponticelli.
- [Magenta RealTime 3](https://github.com/magenta/magenta-realtime), de
  Google DeepMind, aporta el modelo generativo y su biblioteca de inferencia.
- Construido con JAX, FastAPI, NumPy, librosa, PortAudio y otros proyectos de código
  abierto, listados en [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

"Magenta" y "Google" son marcas de sus respectivos titulares y se usan aquí solo
para identificar la tecnología subyacente.
