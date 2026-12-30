# Guía de instalación

Resumen en español. La referencia completa está en
[`installation.md`](installation.md) (en inglés).

## Requisitos

- Linux x86_64, `git`, `curl`, `tar`, Python 3. `uv` (≥ 0.6.6) se obtiene
  automáticamente si falta; si el Python del sistema es anterior a 3.12, el
  instalador obtiene el Python 3.12 administrado por uv (`uv python install`).
- **SERVER/FULL**: GPU NVIDIA con CUDA 12 para inferencia (la instalación y el
  arranque sin modelo funcionan sin GPU). **CLIENT**: PortAudio + un servidor de
  audio (ALSA/PipeWire/PulseAudio/JACK); no requiere GPU.

## Instalación pública (perfiles)

```bash
./install.sh --server --yes       # servidor de inferencia + web
./install.sh --client --yes       # cliente de audio ligero (sin GPU)
./install.sh --full   --yes       # servidor + cliente en una máquina
./install.sh --server --with-models   # instala y descarga los pesos en un paso
```

Tras instalar, usá los **lanzadores** (no los scripts del checkout):

```bash
magenta-server       # arranca el servidor (http://127.0.0.1:7860)
magenta-client --server <HOST>
magenta-jam          # sesión completa local (servidor ya arrancado)
magenta-stop         # detiene la sesión musical
magenta-models download mrt3_base   # pesos (~10 GiB, reanudable + SHA-256)
magenta-install --status            # estado; --verify/--repair/--rollback/--uninstall
```

## Próximos pasos

- **Primer sonido** (4 escenarios A/B/C/D): [`docs/first-sound.md`](first-sound.md).
- **Pesos y modelos**: [`docs/model-management.md`](model-management.md).
- **Estado/verificación/reparación/rollback**: `magenta-install --help` y
  [`docs/upgrade.md`](upgrade.md) / [`docs/recovery.md`](recovery.md).
- **Desinstalación**: [`docs/uninstallation.md`](uninstallation.md).

## Modo desarrollo (solo si trabajás sobre el código)

```bash
./scripts/prepare-engine.sh                 # clona/aplica parches de magenta-rt (vendored)
uv sync --locked --extra server --no-dev    # entorno de desarrollo SERVER
uv sync --locked --extra full   --no-dev    # FULL
uv pip install -r configs/requirements-client.txt   # CLIENT (sin vendor/)
```

Los scripts del checkout `start-server.sh`/`start-client.sh`/`start-jam.sh`/
`models.sh` delegan automáticamente en los lanzadores cuando hay una instalación
administrada; para forzar el código del checkout usá `MAGENTA_DEV=1`.
