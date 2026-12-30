# Changelog

Notable changes to Pulso. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.5.0-beta.1] - 2026-12-29

First public beta.

### Added

- Offline accompaniment from an audio file, with roles, style prompts, presets,
  several versions per request and automatic timing alignment.
- Reference tempo (automatic, manual or free), Tap Tempo and beat-based pre-roll.
- Projects with layered tracks and WAV/FLAC export.
- Web interface (in Spanish) for desktop and phone, with revocable device pairing.
- Versioned REST API (`/api/v1/`) with API keys and an OpenAPI description.
- Experimental live sessions over an authenticated UDP transport, with reconnection
  and packet loss concealment.
- Client, server and full installation profiles with verification, rollback and
  uninstallation, all without administrator privileges.
- Resumable, checksummed model downloads from the official source.
- Configurable GPU memory budget and an experimental reduced-memory mode.

### Known issues

- Live accompaniment has not been validated with a physical instrument.
- A pause in the engine during a live session leaves about 0.5 s of extra latency.
- See [capabilities and limitations](docs/capabilities.md) for the rest.
