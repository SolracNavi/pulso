# Pulso

**Play your instrument. Let AI play along.**

[![CI](https://github.com/SolracNavi/pulso/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SolracNavi/pulso/actions/workflows/ci.yml)

[Leer en español](README.es.md)

Pulso is an open-source musical accompaniment application for Linux. Record your
guitar, piano or another instrument and generate bass lines, drums and additional
instrumental parts directly on your own computer.

No cloud processing. No subscriptions. Your recordings stay on your machine.

Powered by Google DeepMind's
[Magenta RealTime 3](https://github.com/magenta/magenta-realtime).

> **Status: experimental beta.** Generating accompaniment from an audio file works
> and has been verified on real hardware. Live, play-along accompaniment is
> implemented but has **not** been validated with a physical instrument yet.
>
> Pulso is an independent community project. It is not affiliated with, sponsored
> by or endorsed by Google.

![Pulso's Studio tab: style, role and presets](docs/images/studio.png)

## Contents

[What you can do](#what-you-can-do) ·
[What works today](#what-works-today) ·
[Requirements](#requirements) ·
[Quick start](#quick-start) ·
[Your first accompaniment](#your-first-accompaniment) ·
[Local and distributed use](#local-and-distributed-use) ·
[GPU and memory](#gpu-and-memory) ·
[API](#api) ·
[Known limitations](#known-limitations) ·
[Roadmap](#roadmap) ·
[Contributing](#contributing) ·
[License](#license) ·
[Credits](#credits)

## What you can do

- Upload a WAV of your instrument and get an accompaniment aligned with it.
- Choose the role (`bass`, `drums`, `other` or combinations), a style prompt or a
  preset, and generate several versions to compare.
- Set a reference tempo automatically, by hand or with Tap Tempo. It sizes a pre-roll
  of 4, 8 or 16 beats that gives the model context before your take starts.
- Build projects with layered tracks and export WAV or FLAC.
- Drive all of the above from your own software through a versioned REST API.
- Experiment with live sessions: an audio client captures your interface and
  exchanges audio with the server over authenticated UDP.

The web interface, the command-line messages and the code comments are currently in
**Spanish**. This documentation quotes the labels as they appear on screen.
Translations are welcome.

**Projects** keep your take and the layers generated for it:

![Projects with generated layers](docs/images/projects.png)

**Start and tempo**, with Tap Tempo and a pre-roll measured in beats:

<img src="docs/images/tempo.png" alt="Tempo mode, Tap Tempo and pre-roll controls" width="640">

**On a phone**, from the same network:

<img src="docs/images/mobile.png" alt="Pulso on a phone-sized screen" width="280">

The screenshots show the real interface with synthetic projects and no model
loaded. There is no public audio demo yet.

## What works today

| Area | Status |
| :--- | :--- |
| Offline generation from an audio file | Verified on an RTX 3090, takes of up to 10 minutes |
| Web interface, projects, export, API | Verified with automated tests, including a real browser |
| Installer (client, server, full) | Verified on Debian 13 |
| Server and client on two machines | Verified with audio files as the source, not with an instrument |
| Live accompaniment | Experimental: verified only with a simulated engine, simulated audio device and synthetic input |
| Playing live with a physical instrument, acoustic latency | **Not verified** |
| GPUs other than the RTX 3090, other distributions | **Not verified** |

## Requirements

**Server** (runs the model)

- Linux x86_64. Tested on Debian 13.
- An NVIDIA GPU with a CUDA 12 driver. The model takes about 10.5 GiB of VRAM by
  default, or about 6.5 GiB in the experimental reduced-memory mode. Only the
  RTX 3090 (24 GiB) has been tested.
- About 6.5 GiB of disk for the software and 10 GiB for the model weights.

**Audio client** (only for live sessions): any Linux machine with PortAudio and
ALSA, PipeWire, PulseAudio or JACK. No GPU.

You also need `git`, `curl`, `tar` and Python 3. The installer fetches `uv` and
Python 3.12 if they are missing. It never asks for `sudo`.

## Quick start

On a machine with an NVIDIA GPU:

```bash
git clone https://github.com/SolracNavi/pulso.git
cd pulso
./install.sh --server --yes            # installs into your home directory
magenta-models download mrt3_base      # about 10 GiB, resumable, checksummed
magenta-server                         # serves http://127.0.0.1:7860
```

Open <http://127.0.0.1:7860> and paste the administration token, which is stored in
`~/.local/state/magenta-linux/credentials/auth_token`.

If `magenta-models` is not found, add `~/.local/bin` to your `PATH`.

> Commands, environment variables and data directories keep the project's original
> technical prefix (`magenta-*`, `MAGENTA_*`, `~/.local/share/magenta-linux`).

### Installation profiles

| Command | Installs |
| :--- | :--- |
| `./install.sh --server` | Inference server, web interface and API |
| `./install.sh --client` | Lightweight audio client, no GPU packages |
| `./install.sh --full` | Both, on one machine |

Add `--dry-run` to see the plan without changing anything. Afterwards,
`magenta-install` handles `--status`, `--verify`, `--rollback` and `--uninstall`.
Uninstalling keeps your recordings, projects, credentials and model weights.
Details: [installation guide](docs/installation.md).

### Model weights

Weights are not part of this repository. `magenta-models download mrt3_base` gets
them from Google's official Hugging Face repository at a pinned revision and
checks every file's SHA-256. If you already have them,
`magenta-models import mrt3_base /path/to/weights` registers them without copying.
They have their own license: see [MODEL_LICENSES.md](MODEL_LICENSES.md) and the
[model guide](docs/model-management.md).

![Configuration tab with the model controls](docs/images/model.png)

## Your first accompaniment

1. Start `magenta-server`, open the web page and sign in with the token.
2. Press **Cargar modelo (GPU)** (load model). The first load takes about a minute.
3. Open the **Estudio** (studio) tab and pick a role and a style. For a first try,
   use a recording with a steady, clear pulse.
4. In **Prueba offline (WAV → acompañamiento)**, choose a WAV of your instrument
   and press **Generar**.
5. Listen, download the result, or press **3 versiones** to compare alternatives.

Longer walkthrough: [musician's guide](docs/musician-guide.md).

## Local and distributed use

By default the server only listens on `127.0.0.1`. To use it from another machine,
listen on a private address **and** declare the network you trust; the server
refuses to hand credentials to any other network over plain HTTP:

```bash
MAGENTA_PROTECTED_NETS=192.168.1.0/24 magenta-server --host 192.168.1.10
```

For a live session, on the machine with the audio interface:

```bash
export MAGENTA_PROTECTED_NETS=192.168.1.0/24
export MAGENTA_AUTH_TOKEN=...          # the server's token
magenta-client --server 192.168.1.10 --prompt bass --role bass
```

Live audio packets are authenticated but **not encrypted**. Use a trusted LAN or a
VPN and never expose the server to the Internet. See
[authentication and network policy](docs/authentication.md).

## GPU and memory

```bash
magenta-server                                   # FP32, about 10.5 GiB
magenta-server --precision bf16                  # experimental, about 6.5 GiB
```

`--vram-budget` changes the memory reserved for the model. `--no-gpu` starts the
interface and API without a GPU, which is useful for development but far too slow
for real-time inference. See [GPU memory](docs/gpu-memory.md).

## API

The REST API lives under `/api/v1/` and uses API keys. From the repository folder, create
one. The full key is shown only once:

```bash
python3 scripts/api-key.py create --label my-app
```

Load it into a variable for this terminal. `read -s` hides what you paste and keeps it
out of your shell history:

```bash
read -rsp 'API key: ' PULSO_KEY; echo
```

Then, with the model loaded, request a generation:

```bash
curl http://127.0.0.1:7860/api/v1/capabilities
curl -X POST http://127.0.0.1:7860/api/v1/generations \
  -H "X-API-Key: $PULSO_KEY" \
  -F file=@guitar.wav -F prompt=bass -F role=bass
unset PULSO_KEY                                       # when you finish
```

The answer includes the `id` used to check progress and download the result.

[Reference](docs/api.md) · [Examples](docs/api-examples.md) ·
[Python client](examples/api_client.py) · [OpenAPI](docs/openapi.json)

## Known limitations

- The model follows harmony loosely. It may play notes that clash with yours;
  generating several versions helps.
- A role is a hint, not stem separation: a "bass" track can contain other sounds.
- Pulso is designed to accompany existing audio, not to create music from text alone.
  The model does not necessarily stop when you do: it can keep playing during rests and
  pauses, or come in during a silent beginning.
- Manual BPM and Tap Tempo are a reference for the initial pre-roll. They do not lock the
  engine to that tempo for the rest of the performance.
- Tempo detection can be wrong on rubato, sparse or complex-meter material. Set the
  reference by hand in those cases.
- In live sessions, a pause in the engine leaves about half a second of extra
  latency that is not recovered until the session restarts.

Full list: [capabilities and limitations](docs/capabilities.md).

## Roadmap

Next up are live validation with real instruments, better musical tracking, latency
recovery and reports from other GPUs. See [ROADMAP.md](ROADMAP.md).

## Contributing

Bug reports, hardware reports, translations and code are welcome, and most of the
code can be developed without a GPU. Start with
[CONTRIBUTING.md](CONTRIBUTING.md) and the [documentation index](docs/README.md).
For vulnerabilities, follow [SECURITY.md](SECURITY.md).

## License

Pulso's own code is under the [Apache License 2.0](LICENSE). Copyright 2026 Carlos Ponticelli.

The patches in [`patches/`](patches/) modify Magenta RealTime and are under
Apache-2.0. The model weights are not distributed here and are under CC BY 4.0.
See [MODEL_LICENSES.md](MODEL_LICENSES.md) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Credits

- Created by Carlos Ponticelli.
- [Magenta RealTime 3](https://github.com/magenta/magenta-realtime) by
  Google DeepMind provides the generative model and its inference library.
- Built with JAX, FastAPI, NumPy, librosa, PortAudio and other open source
  projects, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

"Magenta" and "Google" are trademarks of their respective owners and are used here
only to identify the underlying technology.
