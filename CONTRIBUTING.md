# Contributing to Pulso

Thank you for helping. You can write issues and pull requests in English or Spanish.

## Useful ways to help

- **Test it on your hardware** and fill in the hardware report form. Reports from GPUs
  other than the RTX 3090 and from other distributions are especially valuable.
- **Report bugs** with steps to reproduce. See [SUPPORT.md](SUPPORT.md) for what to
  include and how to clean your logs.
- **Improve the documentation or translate** the interface.
- **Write code.** Issues labeled `good first issue` do not need a GPU.

For a large change, open an issue first so we can agree on the approach.

## Setting up

You need Linux x86_64, `git`, `curl` and
[uv](https://docs.astral.sh/uv/) 0.6.6 or newer. A GPU and the model weights are not
needed for the test suite.

```bash
./scripts/prepare-engine.sh          # clones the engine at a pinned revision and patches it
uv sync --locked --extra full        # development environment, about 6.4 GiB
./scripts/run-tests.sh               # CPU test suite
```

The [development guide](docs/development.md) covers a lighter environment, browser
tests and running from the checkout. [Architecture](docs/architecture.md) explains
where things live.

## Pull requests

- Keep each pull request to one topic, and explain what changed and why.
- Add a regression test for bug fixes when it is technically possible.
- Run the test suite and say how you tested. Be explicit about what was simulated and
  what ran on real hardware.
- Do not weaken a test to make it pass. Investigate flaky tests instead of retrying.
- Do not edit `vendor/`. Changes to the engine go in `patches/`, with their checksums
  in `configs/engine-manifest.toml`.
- If you change dependencies, update `uv.lock` and `configs/requirements-client.txt`.
- Match the surrounding code. Existing comments and user-facing messages are in
  Spanish; new comments may be in either language.

## Never commit

Model weights, recordings, tokens, API keys, personal paths, IP addresses or music
you do not have the right to share. Tests must use synthetic credentials and audio,
and temporary directories.

## Licensing of contributions

By contributing, you agree that your contribution is licensed under the [Apache License 2.0](LICENSE), like the rest of Pulso.
Changes to files in `patches/` are contributed under Apache-2.0, the license of the
code they modify.
