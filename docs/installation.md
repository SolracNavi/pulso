# Installation & configuration (EN)

> Public installer: `./install.sh`. Three profiles — **SERVER**,
> **CLIENT** and **FULL** — installed into isolated slots with atomic activation,
> persistent metadata, profile transitions and rollback. No sudo, no system-wide
> or global changes.

## Profile matrix

| Profile | For | Includes | Needs |
| :--- | :--- | :--- | :--- |
| **SERVER** | a GPU machine that runs inference + web | engine (`magenta-rt`), `jax[cuda12]`, FastAPI/uvicorn, web UI, UDP transport | NVIDIA GPU (CUDA 12) for inference |
| **CLIENT** | a machine (no GPU) that captures/plays audio | `numpy`, `sounddevice`, `soundfile`, UDP transport, control client | PortAudio + audio server (ALSA/PipeWire/PulseAudio/JACK) |
| **FULL** | one machine doing everything | SERVER + CLIENT | GPU + audio interface |

The model weights are **never** downloaded during installation by default
; use `--with-models` to download them in the same step, or
`./scripts/models.sh` afterwards. A missing model is reported as pending
configuration, not a broken install.

## Requirements

- Linux x86_64 (tested on Debian 13; other distributions are unverified), `git`, `curl`,
  `tar`, Python 3. `uv` (≥ 0.6.6) is obtained automatically if missing.
- Python: the installer needs a Python with `tomllib` (≥ 3.11) to read its TOML
  manifests. If the system Python is older (e.g. 3.10 on Ubuntu 22.04), the
  installer obtains the **uv-managed Python 3.12** automatically with
  `uv python install 3.12` — no system-wide upgrade required. Without network, it
  reports the real cause (connectivity/space), never a fake "corrupt manifest".
- SERVER/FULL: NVIDIA GPU for inference (installation works without it).
- CLIENT: system PortAudio (`libportaudio2` on Debian/Ubuntu) + an audio server.

## Commands

```bash
./install.sh                     # interactive menu (help if no terminal)
./install.sh --server|--client|--full
./install.sh --server --yes      # non-interactive
./install.sh --server --dry-run  # plan only, no install
./install.sh --server --with-models   # install + download weights (~10.7 GB / 10.0 GiB)
./install.sh --server --skip-models   # install without weights (default)
./install.sh --verify            # verify the active install
./install.sh --status            # state + storage report
./install.sh --server --repair   # rebuild into a new slot, activate on success
./install.sh --rollback          # restore the previous slot
./install.sh --list-versions     # list installed versions (id, profile, …)
./install.sh --rollback <id>     # restore a specific version by id
./install.sh --uninstall --dry-run   # plan: uninstall only managed resources
./install.sh --uninstall [--yes]     # uninstall managed slots (keep data/weights)
./install.sh --help
```

`--verify`, `--status`, `--rollback` and `--list-versions` auto-detect the active
profile. Contradictory arguments are rejected with exit code 2.

After installation, a self-contained administration entry point
`magenta-install` is created in `~/.local/bin` (or `XDG_BIN_HOME`): it supports
`--status`, `--verify`, `--repair` (together with `--server/--client/--full`),
`--rollback [id]`, `--list-versions`, `--uninstall [--dry-run]` and `--help`,
from any directory and **without the source checkout** (see `docs/upgrade.md`
and `docs/recovery.md`).

## Install the server

```bash
./install.sh --server --with-models   # install + download weights (~10.7 GB / 10.0 GiB)
# or install first, download later:
./install.sh --server
magenta-models download mrt3_base     # resumable + verified (SHA-256)
magenta-server                        # server on :7860 (then load the model in the web UI)
```

## Install the client

```bash
./install.sh --client
magenta-client --server <HOST>          # or edit ~/.config/magenta-linux/client.toml
```

The client installs only 6 packages (~65 MB) and no GPU/CUDA/engine. Missing
audio *hardware* does not block the install; missing system *libraries* are
reported with distro-specific instructions (e.g. `sudo apt install libportaudio2
libsndfile1`).

To deploy/update the client on another machine over SSH:

```bash
MAGENTA_CLIENT_HOST='user@host' ./scripts/deploy-client.sh
# optional: MAGENTA_CLIENT_ROOT (remote dir, default ~/magenta-linux),
#           MAGENTA_CLIENT_SSH (ssh options).
```

`deploy-client.sh` packages the versioned code with `git archive` and runs the
same reproducible `install.sh --client` on the remote (no separate client
install mechanism).

## Install everything on one machine

```bash
./install.sh --full
magenta-server                      # start the server first (and load the model in the web)
magenta-jam                         # then start a live client session (local)
```

## Model weights (mrt3_base)

```bash
magenta-models list                 # models and quick status
magenta-models status               # full integrity status (SHA-256)
magenta-models info mrt3_base       # source, revision, license
magenta-models plan mrt3_base       # space needed + free space
magenta-models download mrt3_base   # download missing (resumable)
magenta-models verify mrt3_base     # verify integrity
magenta-models repair mrt3_base     # re-download corrupt/incomplete
magenta-models import mrt3_base /path   # register existing weights in place
```

(`./scripts/models.sh …` from the checkout delegates to `magenta-models` when a
managed install exists; use `MAGENTA_DEV=1` to force the checkout code.)

Weights live under `$XDG_DATA_HOME/magenta-linux/models/` (override with
`MAGENTA_MODELS_DIR`, `--models-dir`, or the persistent config
`~/.config/magenta-linux/models.toml`). They are independent of the repo,
`.venv`, `vendor/` and installer slots. The server falls back to the legacy
`<repo>/models` for backward compatibility. See `docs/model-management.md`.

## How it works

Installs live under `$MAGENTA_INSTALL_ROOT` (default
`$XDG_DATA_HOME/magenta-linux/install`, independent of the checkout):

```
magenta-linux/                     # managed subdirectory (ownership marker)
  .owner.json                      # versioned ownership marker
  admin/                           # self-contained administration bundle
  slots/<id>/.venv                 # isolated virtual environment
  slots/<id>/app                   # the version's own code copy
  slots/<id>/install.json          # metadata (profile, python, uv, revision, …)
  current -> slots/<id>            # atomic activation (symlink)
```

A new install is built in a **new** slot, verified, and only then activated by
flipping `current`. The previous slot is preserved; `--rollback` restores it
atomically (code **and** dependencies). Profile changes (CLIENT↔SERVER↔FULL) build
a new slot and report what is added or removed, preserving data, recordings,
credentials and weights. The developer `.venv` and the productive `vendor/` are
never touched.

## Verify / repair / rollback / uninstall

```bash
./install.sh --verify
./install.sh --server --repair
./install.sh --rollback        # restores the previous slot (code + deps)
./install.sh --rollback <id>   # restores a specific version
./install.sh --uninstall --dry-run   # plan removal of managed resources only
```

`--rollback` restores the managed **code + dependency environment** of the chosen
slot (each slot is self-contained). `--uninstall` removes only
installer-managed slots/admin/tools/cache; weights, recordings, projects, XDG
config and credentials are preserved. The same administrative operations are
available via `magenta-install` without the checkout. See `docs/upgrade.md`,
`docs/recovery.md` and `docs/uninstallation.md`.

## Configuration

- **Web token**: stable; stored at `~/.local/state/magenta-linux/credentials/auth_token`
  (`0600`). Override with `MAGENTA_AUTH_TOKEN`; rotate with `--rotate-token`.
- **API keys** (external apps): `python3 scripts/api-key.py create [--admin]`,
  from a copy of the repository. It works with any installation profile.
  See `docs/api.md` and `docs/authentication.md`.
- **Client defaults**: `~/.config/magenta-linux/client.toml` (server, port,
  http_port, transport_profile, device preferences) — created by the installer.
- **Idle model unload**: `MAGENTA_AUTO_UNLOAD_SEC`.
- **Remote pairing / protected nets**: `MAGENTA_EXTERNAL_URL`,
  `MAGENTA_PROTECTED_NETS`. See `docs/authentication.md`.

## Low-level equivalents (developers)

```bash
./scripts/prepare-engine.sh                 # clone/patch magenta-rt @ pinned rev
uv sync --locked --extra server --no-dev    # SERVER
uv sync --locked --extra full   --no-dev    # FULL
uv pip install -r configs/requirements-client.txt   # CLIENT (no vendor/)
```

## Verify

```bash
python -m pytest tests/ -q        # tests
./scripts/check-hardware.sh       # GPU/CUDA check
```

## Shared GPU

If the GPU is shared, manage VRAM with the optional hooks
`MAGENTA_PRE_START_CMD` / `MAGENTA_POST_STOP_CMD`: commands that
`./scripts/start-server.sh` runs before the server starts and after it stops.
