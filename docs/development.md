# Development

## Environment

```bash
./scripts/prepare-engine.sh          # clones and patches the engine into vendor/
uv sync --locked --extra full        # everything, including the CUDA packages
```

The full environment takes about 6.4 GiB, mostly NVIDIA libraries. They are not needed
to run the tests on a CPU, so you can leave them out:

```bash
skip=$(grep -oE '^name = "(nvidia-[^"]+|jax-cuda12-[^"]+)"' uv.lock | cut -d'"' -f2 | sed 's/^/--no-install-package /')
uv sync --locked --extra full $skip
```

`uv` downloads Python 3.12 if your system does not have it.

## Tests

```bash
./scripts/run-tests.sh                          # whole CPU suite
./scripts/run-tests.sh -k tempo                 # a subset
.venv/bin/python tests/browser/run_browser_tests.py   # needs Chromium
```

The suite takes a few minutes. It does not need a GPU, model weights or Internet
access. It redirects all storage to temporary directories and uses synthetic
credentials.

The browser checks look for Chromium in `/usr/bin/chromium`; set `CHROMIUM_PATH` to use
another one. They exit without running anything if Playwright is not installed.

Scripts named `scripts/test_*_gpu.py` and `scripts/run_gpu_test.sh` need the real model
and a free GPU. They are not part of the suite.

## Running from the checkout

```bash
MAGENTA_DEV=1 ./scripts/start-server.sh --no-gpu
```

`MAGENTA_DEV=1` uses the checkout even if Pulso is also installed. With `--no-gpu` you
can work on the interface and the API without loading a model.

To avoid touching your real data while developing, set `MAGENTA_RECORDINGS_DIR`,
`MAGENTA_STATE_DIR`, `MAGENTA_CONFIG_DIR` and `MAGENTA_MODELS_DIR` to temporary
directories.

## Changing dependencies

Edit `pyproject.toml`, run `uv lock`, and regenerate the client lockfile with the
command recorded at the top of `configs/requirements-client.txt`. Check with
`uv lock --check`. The engine must be prepared first, because `uv.lock` refers to
`vendor/magenta-realtime`.

## Changing the engine

Do not edit `vendor/` directly in a contribution. Update the patch, then its SHA-256 and
the expected checksums of the patched files in `configs/engine-manifest.toml`.

## Continuous integration

`.github/workflows/ci.yml` runs without a GPU, model weights or secrets. A quick job
checks syntax, the client tests and the client installation; a second job checks the
lockfile and runs the complete CPU suite.
