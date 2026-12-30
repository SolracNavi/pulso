# Quick guide for musicians

Pulso generates an accompaniment (bass, drums, etc.) for what you play, running
locally on your computer. The web interface is in Spanish, so the labels below are
quoted as they appear.

There are two ways to use it. **From a recording** is the verified one and the best
place to start. **Live** is experimental and has not been validated with a physical
instrument yet.

## What you need

- A computer with a supported NVIDIA GPU running Pulso (see the
  [README](../README.md#requirements)).
- A WAV recording of your instrument. For live sessions, an audio interface and the
  audio client.
- A browser (phone or PC) to control the session.

## Getting started

1. **Start the server**: `magenta-server`.
2. **Open the web UI** at `http://<server>:7860` (you'll be asked for a token).
3. **Load the model** ("Cargar modelo (GPU)") — takes ~1 minute.
4. **Pick a style** (prompt) and **role** (bass, drums, other…), or a **profile**
   (Discreet accompanist, Session musician, Band, …).
5. **From a recording**: in the "Estudio" tab, under "Prueba offline", choose your WAV
   and press "Generar".
6. **Live (experimental)**: run `magenta-client --server <server>` on the computer with
   the audio interface and start the session ("Iniciar").

## Simple controls

- **Instrument fidelity**: how much it follows your harmony (limited by the model).
- **Creative freedom**: how much it improvises.
- **Instrumental density**: how much it plays.

## Tips

- **Start with a clear tempo**: the model follows a steady pulse better.
- **Leave space**: the "Acompañante discreto" (discreet accompanist) profile plays less,
  but the model can still play during your rests.
- **Tempo is a reference**: manual BPM and Tap Tempo size the preparation before your take.
  They do not hold the accompaniment to that tempo afterwards.
- **Weird start**: the model needs ~3 seconds of context; play a couple of bars
  before the take, or use pre-roll.
- **Compare versions**: use "3 versiones" (different seeds) and pick the best.

## Recording

In the web UI, **Proyectos**: create a project, upload your instrument
("+original") and generate layers ("+capa") per role. Download as WAV/FLAC.

## If something fails

- **"VRAM insuficiente"**: the GPU is busy; wait or free it.
- **"model_not_loaded"**: load the model first.
- **High latency or dropouts**: use a direct connection and avoid congested WiFi.

> Latency profiles (Low latency / Balanced / Max stability) trade buffering for
> stability: less latency = more sensitive to dropouts; more stability = a bit
> more delay.
