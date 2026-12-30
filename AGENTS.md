# Instructions for coding agents

Pulso is an accompaniment server and audio client for Linux, built on Google
DeepMind's Magenta RealTime 3. Read [docs/architecture.md](docs/architecture.md) and
[docs/development.md](docs/development.md) before making changes.

## Commands

```bash
./scripts/prepare-engine.sh       # engine at a pinned revision, with local patches
uv sync --locked --extra full
./scripts/run-tests.sh            # CPU only; no GPU, weights or network needed
.venv/bin/python tests/browser/run_browser_tests.py
```

## Rules

- The brand is **Pulso**. Technical identifiers keep their original names
  (`magenta-*` commands, `MAGENTA_*` variables, `magenta-linux` directories). Do not
  rename them.
- Do not edit `vendor/`. Engine changes are patches in `patches/`, with checksums in
  `configs/engine-manifest.toml`.
- Do not download weights in tests or commit weights, recordings or credentials.
- Tests use temporary directories and synthetic credentials. Set the `MAGENTA_*`
  variables before importing server modules, and pass them to every subprocess.
- Never read, print or hash a user's real credential files.
- Never kill processes by name pattern. Scripts only stop processes they registered.
- Fix flaky tests at the cause. Do not add retries, `xfail` or longer sleeps.
- The 280 ms timing compensation applies only to offline generation, never to the
  live path, and only once.
- The live transport must keep its reconnection and recovery tests passing:
  `tests/test_transport_v3.py` and `tests/test_recovery_418a.py`.
- Uninstall and rollback only touch resources whose ownership is recorded.
- State whether a result comes from a simulation, a unit test or real hardware.
- User-facing text and existing comments are in Spanish; the main documentation is in
  English, with Spanish guides for musicians.
