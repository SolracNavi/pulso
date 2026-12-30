# Architecture

Pulso separates the machine that runs the model from the one that handles audio. Both
roles can share one computer.

```text
 Browser ──── HTTP / WebSocket (7860) ────┐
                                          ▼
 Your software ──── REST /api/v1 ────► Server ──► Engine (JAX, NVIDIA GPU)
                                          ▲
 Audio client ── HTTP control + UDP audio (7861)
 (audio interface)
```

## Two paths

**Offline.** The web interface or the API uploads a WAV. The server resamples it to
48 kHz, optionally adds a pre-roll, runs the model over the whole signal, corrects the
model's fixed 280 ms anticipation and stores the result. This is the verified path.

**Live (experimental).** The audio client captures 40 ms frames (48 kHz, stereo,
16-bit), signs them and sends them over UDP. The server feeds them to the model and
returns accompaniment frames. A jitter buffer on the client absorbs network variation.
No timing compensation is applied, because the anticipation offsets part of the
latency.

## Directories

| Path | Contents |
| :--- | :--- |
| `inference/` | Engine wrapper, streaming session, offline generation, alignment |
| `audio/` | Constants, buffers, analysis, tempo and pre-roll |
| `transport/` | UDP protocol: packets, authentication, reassembly, loss concealment |
| `server/` | FastAPI application, REST API, sessions, projects, credentials, GPU memory |
| `client/` | Audio client and control-plane client |
| `frontend/` | Web interface, a single dependency-free HTML file |
| `model_management/` | Download, verify, repair and import weights (standard library only) |
| `patches/` | Changes applied to the upstream engine |
| `configs/` | Engine and model manifests, presets, client lockfile, systemd unit |
| `scripts/`, `install.sh` | Installer and operating scripts |
| `benchmarks/` | Reproducible transport benchmarks, with a simulated engine |
| `tests/` | CPU test suite and browser checks |

## Design decisions

- **The engine is pinned.** `configs/engine-manifest.toml` fixes the upstream
  revision, the patches and the checksums of the patched files.
- **Installations are isolated.** Each version lives in its own slot with its code and
  environment. A `current` link selects one, which makes rollback possible.
- **User data is separate.** Recordings, projects, credentials and weights live in XDG
  directories outside the installation. See [storage layout](storage-layout.md).
- **Secrets stay on trusted networks.** See [authentication](authentication.md).
- **One GPU, one job.** A live session and an offline generation do not run together,
  and API jobs are queued.

The wire format is specified in [UDP transport v3](transporte-udp-v3.md).
