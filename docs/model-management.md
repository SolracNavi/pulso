# Model management — English

> A reproducible, verifiable and recoverable manager for the MRT3 (`mrt3_base`)
> weights. The weights are **not** included in the repository; they are
> downloaded from immutable official sources and stored outside the checkout.

## Command summary

```bash
./scripts/models.sh list                # models and quick resource status
./scripts/models.sh status              # full status with integrity (SHA-256)
./scripts/models.sh info mrt3_base      # metadata, source, license and resources
./scripts/models.sh plan mrt3_base      # what's missing, size and space needed
./scripts/models.sh download mrt3_base  # download what's missing (resumable)
./scripts/models.sh verify mrt3_base    # verify integrity (size + SHA-256 + format)
./scripts/models.sh repair mrt3_base    # re-download corrupt/incomplete resources
./scripts/models.sh import mrt3_base /path   # register existing weights (in place)
```

Common flags: `--dry-run` (creates nothing), `--yes` (skip confirmation),
`--offline` (forbid network), `--json` (stable output for scripts),
`--models-dir DIR` (highest precedence), `--connections N`, `--timeout SEC`,
`--retries N`.

## Where weights are stored

```text
$XDG_DATA_HOME/magenta-linux/models/          (default)
~/.local/share/magenta-linux/models/           (fallback)
  └── magenta-rt-v3/
      ├── checkpoints/mrt3_base.safetensors
      └── resources/{spectrostream,musiccoca}/…
```

**Precedence** for choosing the models directory (highest to lowest):

1. `--models-dir DIR` flag.
2. `MAGENTA_MODELS_DIR` environment variable.
3. Persistent config `~/.config/magenta-linux/models.toml`
   (`[storage] models_dir`).
4. XDG default.

Storage is independent of the repository, `.venv`, `vendor/`, installer slots
and the working directory. A dependency rollback **never** deletes weights.

## First-time install

```bash
./install.sh --server --with-models     # install and download weights (~10.7 GB / 10.0 GiB)
# or in two steps:
./install.sh --server
./scripts/models.sh download mrt3_base
./scripts/start-server.sh
```

`--with-models` first shows the source, license, size, required space and
already-available/pending resources, then asks for confirmation. `--yes` skips
the prompt (but does **not** accept any contract on your behalf: the download is
public, CC-BY-4.0, with no click-through gate).

## User with existing weights

If you already have working weights (e.g. in `models/magenta-rt-v3/` of the
checkout, or on another disk), they are **never moved or copied**:

```bash
./scripts/models.sh import mrt3_base /path/to/models      # register a directory
./scripts/models.sh import mrt3_base /path/to/file.safetensors   # import one file
```

`import` verifies integrity (SHA-256), detects incompatible versions and, when
compatible, registers the location in the persistent config so the server uses
it in place (reuses ~10.7 GB / 10.0 GiB without duplication). The source is never modified,
moved or overwritten.

## Slow or intermittent connection

- Downloads are **resumable**: an interrupted file is kept as `<file>.part` and
  resumed on the next run (a valid final file always takes precedence over a
  residual `.part`).
- A `.part` that reaches the expected size but has a wrong SHA-256 is
  **discarded and restarted** (no infinite loop); a `.part` from another revision
  or downloader is restarted cleanly.
- Retries with progressive backoff (`--retries`, default 3).
- More parallel connections with `--connections` (default 4; reasonable
  per-server limits).
- `aria2c` is preferred and recommended (resume + integrity); `curl` remains a
  fully functional alternative and has **no arbitrary total-time limit** (only
  `--speed-limit`/`--speed-time` to abort genuinely stalled transfers).
- If the server does not support HTTP Range, the manager restarts from scratch
  automatically.

```bash
./scripts/models.sh download mrt3_base --connections 8 --retries 5
```

## Low disk or a secondary disk

Store the weights on another disk:

```bash
./scripts/models.sh --models-dir /mnt/big-disk/models download mrt3_base
# or persistently:
export MAGENTA_MODELS_DIR=/mnt/big-disk/models
./scripts/models.sh download mrt3_base
```

`plan` computes required space (with a safety margin) and free space on the
target filesystem before downloading, shown in GiB.

## Offline operation

Once all resources are downloaded and verified, Pulso starts and
generates audio **without** Internet: the engine loads the checkpoint and
resources from disk (no hidden downloads during load, tokenization or
inference).

To operate without network:

```bash
./scripts/models.sh --offline status      # local, no network
./scripts/models.sh --offline verify mrt3_base
```

`download` and `repair` require network and are rejected with `--offline`.

## Integrity diagnosis

```bash
./scripts/models.sh status          # SHA-256 + size + format of each resource
./scripts/models.sh verify mrt3_base
./scripts/models.sh --json status   # for external scripts
```

Resource states:

| State | Meaning |
| :--- | :--- |
| `available` | defined in the manifest |
| `missing` / pending | not downloaded |
| `incomplete` | incomplete download (`.part` or truncated) |
| `installed` | correct size (hash not yet verified) |
| `verified` | size + SHA-256 + format all correct |
| `corrupt` | correct size but wrong hash/format |
| `incompatible` | different size (another version) |
| auxiliary resource missing | optional resource absent |

## Repair

```bash
./scripts/models.sh repair mrt3_base
```

`repair` re-downloads `missing`/`incomplete`/`corrupt`/`incompatible` resources
**conservatively**: downloads to a temporary file, verifies SHA-256, and only then
activates (atomic replacement). The previous working version is preserved if the
new download turns out corrupt or incomplete. It never deletes valid files or
old models automatically. Before downloading, `download` and `repair` check free
space (counting only the bytes still needed, not double-counting complete
resources) and abort with a clear message and a non-zero exit code if it is
insufficient; `ENOSPC` during a write is reported clearly.

When `verify` detects corruption, it suggests `repair` (not `download`). `download` also verifies SHA-256 (not just size) before
declaring resources "already available": a file of the correct size but wrong
content is reported as `corrupt` and `repair` is recommended (non-zero exit). The
quick status checks (e.g. `/api/status`) do **not** hash the full weights; deep
verification remains explicit (`status`/`verify`/`download`).

## Server integration

The server, the model commands, the installer, verification, diagnostics and
repair all share one resolution (`model_management/paths.py`), with an
unambiguous precedence:

1. `MAGENTA_MODELS_DIR` (explicit; never silently ignored).
2. Location registered with `models.sh import` (`models.toml`), if it still
   contains the layout.
3. Managed XDG **vs.** legacy `<repo>/models`: the one with **more required
   resources present** (correct size) wins — a `.lock` or a partial download in
   XDG does not hide complete weights in `<repo>/models`.
4. Managed XDG by default.

The presence of a directory or a `.lock` file does not prove the weights are
usable. Imported weights are treated as external: reused in place, never moved,
copied or deleted automatically. Deep SHA-256 verification remains explicit
(`status`/`verify`); quick status checks do not hash 10 GiB.

When weights are missing, `/api/model/load` returns a clear message
(`model_not_ready`) and the exact command:

- model not downloaded yet → `./scripts/models.sh download mrt3_base`
- incomplete download → resume with `download`
- incorrect integrity → `./scripts/models.sh repair mrt3_base`
- incompatible version → `./scripts/models.sh repair mrt3_base`

The public API never downloads models and adds no administrative operations.

## JSON output (external scripts)

```bash
./scripts/models.sh --json status
./scripts/models.sh --json verify mrt3_base   # exit 0 = verified, 1 = not
./scripts/models.sh --json plan mrt3_base
```

Exit codes: `0` success, `1` operational error (failed download, failed
verification, insufficient space), `2` usage error.

## License

- Engine code: Apache-2.0 (Google). Weights: **CC-BY-4.0**. See
  `MODEL_LICENSES.md`.
- No weights are redistributed here; they are downloaded from official sources.
