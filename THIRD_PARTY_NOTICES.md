# Third-party notices

This repository contains Pulso's own code plus the patches described below. It does
not include the engine, the model weights or any dependency: the installer downloads
them from their official sources onto your machine, each under its own license.

## Magenta RealTime (engine)

- Source: <https://github.com/magenta/magenta-realtime>, revision
  `2adbefaa4d312f8f795deb201d239560e58370eb`
- Copyright 2026 Google LLC. Licensed under the Apache License, Version 2.0.
- Pulso modifies it with the two patches in [`patches/`](patches/), which contain
  excerpts of the original code and are distributed under the same license
  ([`patches/LICENSE`](patches/LICENSE)). What they change is described in
  [`patches/README.md`](patches/README.md).

## Magenta RealTime 3 (model weights)

Not included. See [MODEL_LICENSES.md](MODEL_LICENSES.md).

## Main direct dependencies

| Package | License |
| :--- | :--- |
| JAX, jaxlib | Apache-2.0 |
| NumPy | BSD-3-Clause |
| FastAPI | MIT |
| Uvicorn, websockets, python-dotenv, psutil | BSD-3-Clause |
| python-multipart, aiofiles | Apache-2.0 |
| librosa | ISC |
| soundfile (python-soundfile) | BSD-3-Clause |
| sounddevice (python-sounddevice) | MIT |
| pytest (development) | MIT |
| Playwright for Python (development) | Apache-2.0 |

The exact versions of these and of all transitive dependencies are in
[`uv.lock`](uv.lock).

Some transitive packages have conditions worth knowing if you redistribute a complete
environment, for example as a container image:

- `soxr` (LGPL-2.1-or-later), and the `libsndfile` library inside the `soundfile`
  wheels (LGPL-2.1-or-later).
- `certifi` (MPL-2.0) and `tqdm` (MPL-2.0 and MIT).
- `nvidia-*-cu12` packages: proprietary, under NVIDIA's license agreements. They are
  downloaded from PyPI during the server installation.

The web interface has no third-party JavaScript, fonts or styles.
