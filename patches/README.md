# Engine patches

These patches modify [Magenta RealTime](https://github.com/magenta/magenta-realtime)
(Copyright 2026 Google LLC) at the revision pinned in
[`configs/engine-manifest.toml`](../configs/engine-manifest.toml).
`scripts/prepare-engine.sh` checks their SHA-256 and applies them in order.

| Patch | File changed | Purpose |
| :--- | :--- | :--- |
| `magenta-realtime-stft.patch` | `magenta_rt/jax/spectrostream.py` | Skips an input-shape check that rejected stereo audio in the JAX encoder, as the MLX version already does |
| `magenta-realtime-seed.patch` | `magenta_rt/jax/system.py` | Lets the caller choose the random seed, so versions differ and can be reproduced |

They contain excerpts of the original code and are distributed under the
[Apache License 2.0](LICENSE), whatever license the rest of Pulso uses.
