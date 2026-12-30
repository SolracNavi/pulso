# Gestión de modelos — Español

> Gestor reproducible, verificable y recuperable de los pesos de MRT3
> (`mrt3_base`). Los pesos **no** se incluyen en el repositorio; se descargan
> desde las fuentes oficiales inmutables y se guardan fuera del checkout.

## Resumen de comandos

```bash
./scripts/models.sh list                # modelos y estado rápido de sus recursos
./scripts/models.sh status              # estado completo con verificación (SHA-256)
./scripts/models.sh info mrt3_base      # metadatos, fuente, licencia y recursos
./scripts/models.sh plan mrt3_base      # qué falta, tamaño y espacio necesario
./scripts/models.sh download mrt3_base  # descarga lo que falta (reanudable)
./scripts/models.sh verify mrt3_base    # verifica integridad (tamaño + SHA-256 + formato)
./scripts/models.sh repair mrt3_base    # re-descarga recursos corruptos/incompletos
./scripts/models.sh import mrt3_base /ruta   # registra pesos existentes (sin moverlos)
```

Banderas comunes: `--dry-run` (no crea nada), `--yes` (no pide confirmación),
`--offline` (prohíbe red), `--json` (salida estable para scripts),
`--models-dir DIR` (máxima prioridad), `--connections N`, `--timeout SEC`,
`--retries N`.

## Dónde se guardan los pesos

```text
$XDG_DATA_HOME/magenta-linux/models/          (por defecto)
~/.local/share/magenta-linux/models/           (fallback)
  └── magenta-rt-v3/
      ├── checkpoints/mrt3_base.safetensors
      └── resources/{spectrostream,musiccoca}/…
```

**Precedencia** para elegir el directorio de modelos (de mayor a menor):

1. Parámetro `--models-dir DIR`.
2. Variable de entorno `MAGENTA_MODELS_DIR`.
3. Configuración persistente `~/.config/magenta-linux/models.toml`
   (clave `[storage] models_dir`).
4. Ubicación XDG por defecto.

El almacenamiento es independiente del repositorio, del `.venv`, de `vendor/`,
de las ranuras del instalador y del directorio de trabajo. Un rollback de
dependencias **no** elimina pesos.

## Instalación por primera vez

```bash
./install.sh --server --with-models     # instala y descarga los pesos (~10,7 GB / 10,0 GiB)
# o, en dos pasos:
./install.sh --server
./scripts/models.sh download mrt3_base
./scripts/start-server.sh
```

`--with-models` muestra antes la fuente, la licencia, el tamaño, el espacio
necesario y los recursos ya disponibles/pendientes, y pide confirmación. Con
`--yes` omite la confirmación (pero **no** acepta ningún contrato en tu nombre:
la descarga es pública, bajo CC-BY-4.0, sin puerta de aceptación).

## Usuario con pesos existentes

Si ya tenés pesos funcionales (por ejemplo en `models/magenta-rt-v3/` del
checkout, o en otro disco), **no se mueven ni se copian**:

```bash
./scripts/models.sh import mrt3_base /ruta/a/models      # registra el directorio
./scripts/models.sh import mrt3_base /ruta/al/archivo.safetensors   # importa un archivo
```

`import` verifica integridad (SHA-256), detecta versiones incompatibles y, si es
compatible, registra la ubicación en la configuración persistente para que el
servidor la use tal cual (reutilización sin duplicar ~10,7 GB / 10,0 GiB). El origen nunca se
modifica, mueve ni sobrescribe.

## Conexión lenta o intermitente

- La descarga es **reanudable**: un archivo interrumpido se conserva como
  `<archivo>.part` y se reanuda en la siguiente ejecución.
- Reintentos con espera progresiva (`--retries`, por defecto 3).
- Más conexiones paralelas con `--connections` (por defecto 4; respeta límites
  razonables por servidor).
- Si el servidor no admite HTTP Range, el gestor reinicia la descarga desde cero
  automáticamente.

```bash
./scripts/models.sh download mrt3_base --connections 8 --retries 5
```

## Poco espacio o disco secundario

Guardá los pesos en otro disco:

```bash
./scripts/models.sh --models-dir /mnt/disco-grande/models download mrt3_base
# o de forma persistente:
export MAGENTA_MODELS_DIR=/mnt/disco-grande/models
./scripts/models.sh download mrt3_base
```

`plan` calcula el espacio necesario (con margen de seguridad) y el espacio libre
del sistema de archivos destino antes de descargar. Se muestra en GiB.

## Entorno sin conexión (offline)

Una vez descargados y verificados todos los recursos, Pulso arranca y
genera audio **sin** Internet: el motor carga el checkpoint y los recursos
desde disco (no hay descargas ocultas durante la carga, la tokenización ni la
inferencia).

Para operar sin red:

```bash
./scripts/models.sh --offline status      # local, no toca la red
./scripts/models.sh --offline verify mrt3_base
```

`download` y `repair` requieren red y se rechazan con `--offline`.

## Diagnóstico de integridad

```bash
./scripts/models.sh status          # SHA-256 + tamaño + formato de cada recurso
./scripts/models.sh verify mrt3_base
./scripts/models.sh --json status   # para scripts externos
```

Estados por recurso:

| Estado | Significado |
| :--- | :--- |
| `available` | definido en el manifiesto |
| `missing` / pendiente | no descargado |
| `incomplete` | descarga incompleta (`.part` o truncado) |
| `installed` | tamaño correcto (hash aún no verificado) |
| `verified` | tamaño + SHA-256 + formato correctos |
| `corrupt` | tamaño correcto pero hash/formato incorrectos |
| `incompatible` | tamaño distinto (otra versión) |
| recurso auxiliar faltante | recurso opcional no presente |

## Reparación

```bash
./scripts/models.sh repair mrt3_base
```

`repair` re-descarga los recursos `missing`/`incomplete`/`corrupt`/`incompatible`
de forma **conservadora**: descarga a un archivo temporal, verifica, y solo
entonces activa (reemplazo atómico). La versión funcional anterior se conserva
si la nueva descarga resulta corrupta o incompleta. Nunca elimina archivos
válidos ni modelos anteriores automáticamente.

## Integración con el servidor

El servidor resuelve los modelos en orden: `MAGENTA_MODELS_DIR` → XDG
administrado → ubicación heredada `<repo>/models` → XDG por defecto. Si faltan
pesos, `/api/model/load` responde con un mensaje claro (`model_not_ready`) e
indica el comando exacto:

- modelo todavía no descargado → `./scripts/models.sh download mrt3_base`
- descarga incompleta → reanuda con `download`
- integridad incorrecta → `./scripts/models.sh repair mrt3_base`
- versión incompatible → `./scripts/models.sh repair mrt3_base`

La API pública no descarga modelos ni añade operaciones administrativas.

## Salida JSON (scripts externos)

```bash
./scripts/models.sh --json status
./scripts/models.sh --json verify mrt3_base   # exit 0 = verificado, 1 = no
./scripts/models.sh --json plan mrt3_base
```

Los códigos de salida son: `0` éxito, `1` error operativo (descarga fallida,
verificación no satisfactoria, sin espacio), `2` error de uso.

## Licencia

- Código del motor: Apache-2.0 (Google). Pesos: **CC-BY-4.0**. Ver
  `MODEL_LICENSES.md`.
- No se redistribuyen pesos en este repositorio; se descargan de las fuentes
  oficiales.
