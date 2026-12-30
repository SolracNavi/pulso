# Security policy

## Supported versions

Pulso is in beta. Only the latest release and the `main` branch receive fixes.

## Reporting a vulnerability

Please do **not** open a public issue. Use GitHub's private reporting: go to the
repository's **Security** tab and choose **Report a vulnerability**. If that option
is not available, open an issue that only asks for a private channel, without any
technical detail.

Include the version or commit, the installation profile, the steps to reproduce and
the impact you expect. Use synthetic credentials, and remove tokens, API keys, IP
addresses and personal paths. Reports are handled on a best-effort basis; there is
no guaranteed response time.

## What to know when running Pulso

- The server listens on `127.0.0.1` by default. **Do not expose it to the Internet.**
- Over plain HTTP, credentials are only delivered to loopback or to the networks you
  declare in `MAGENTA_PROTECTED_NETS`. HTTPS is always accepted.
- Live audio over UDP is authenticated (HMAC-SHA256) but not encrypted. Anyone who
  can capture traffic on your network can listen to it.
- Credentials live in `~/.local/state/magenta-linux/credentials/` with `0600`
  permissions. API keys are stored only as hashes.
- To invalidate a leaked administration token, linked devices and pending pairing
  codes, restart with `magenta-server --rotate-token`.

Details: [authentication and network policy](docs/authentication.md).
