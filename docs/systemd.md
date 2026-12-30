# Servicio systemd de usuario

> Unidad de usuario para arrancar el servidor desde la instalación administrada,
> independiente del directorio del código. El arranque automático es **opcional** y
> nunca se habilita automáticamente durante una instalación normal.

## Plantilla

`configs/systemd/magenta-server.service`. Usa el lanzador administrado
`%h/.local/bin/magenta-server`, que resuelve la ranura activa (código + entorno)
en XDG. De este modo:

- Funciona después de mover o eliminar el directorio original del código.
- Sigue la ranura activa tras una actualización o un `--rollback`.
- No depende de herramientas privadas ni lleva tokens en la línea de comandos.

## Instalación manual y opcional

```bash
mkdir -p ~/.config/systemd/user
cp configs/systemd/magenta-server.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start magenta-server.service          # arranque manual
systemctl --user enable --now magenta-server.service   # opcional: arranque automático
systemctl --user status magenta-server.service
systemctl --user stop magenta-server.service
```

## Configuración personalizada

Variables de entorno en la unidad (opcional):

```ini
[Service]
Environment=MAGENTA_INSTALL_ROOT=/otro/disco/magenta-linux/install
Environment=MAGENTA_RECORDINGS_DIR=/otro/disco/magenta-linux/recordings
Environment=MAGENTA_MODELS_DIR=/otro/disco/magenta-linux/models
Environment=MAGENTA_PROTECTED_NETS=100.64.0.0/10
```

Por defecto escucha solo en local (`--host 127.0.0.1`). Para LAN/Tailscale,
cambiá a `--host 0.0.0.0` o la IP privada correspondiente (ver
`docs/authentication.md`).

## Niveles de validación

- **Sintaxis**: `systemd-analyze verify` sobre la plantilla (regresión
  `tests/test_systemd_428c.py`).
- **Ruta `ExecStart` comprobada**: apunta al lanzador `%h/.local/bin/magenta-server`.
- **Servicio real en entorno aislado**: **no verificado** (requiere
  un entorno systemd de usuario aislado); no se instala ni activa ningún servicio
  real.

## Límites

El inicio automático y la activación de servicios reales quedan fuera del
instalador: el usuario los hace explícitamente.
