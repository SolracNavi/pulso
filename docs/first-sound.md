# Primer sonido — Guía para empezar

> Guía pública para producir la primera experiencia musical con Pulso.
> Pensada para personas con un nivel intermedio de Linux, sin requerir
> conocimientos de JAX, uv, Python o ranuras de instalación.

## Qué es Pulso

Acompañamiento musical con IA para Linux, basado en Google Magenta RealTime 3: un **servidor** ejecuta el
modelo generativo (GPU NVIDIA) y un **cliente** captura tu instrumento y reproduce
el acompañamiento generado en tiempo real. El estado es **experimental**: el
acompañamiento en vivo está verificado con motor/dispositivo simulados; el
funcionamiento físico real sigue pendiente.

Tres ideas importantes para no confundirse:

- **Instalar no descarga necesariamente los modelos.** Con `--skip-models` (lo
  normal) se instala el software y los pesos se descargan/registran aparte.
- **Iniciar el servidor no carga el modelo.** El modelo se carga en la web
  ("Cargar modelo") o por la API; el servidor arranca y responde sin él.
- **Iniciar el cliente no inicia el servidor.** El cliente se conecta a un
  servidor que ya debe estar en marcha.

## Elegir el escenario

| Escenario | Situación | Perfil |
| :--- | :--- | :--- |
| **A** | Una computadora Linux con GPU NVIDIA | `FULL` |
| **B** | Servidor con GPU + cliente en otra máquina | `SERVER` + `CLIENT` |
| **C** | Solo cliente; ya hay un servidor configurado | `CLIENT` |
| **D** | Generar acompañamiento offline desde un archivo de audio | `SERVER`/`FULL` + API |

Los requisitos detallados están en `docs/system-requirements.md`; la instalación
canónica en `docs/installation.md`.

> Los ejemplos usan los **lanzadores públicos** (`magenta-*`) que crea el
> instalador. Tras instalar, usá siempre los lanzadores, no los scripts del
> checkout (`./scripts/start-*.sh`), para no mezclar el código del checkout con el
> entorno de una versión instalada.

---

## ESCENARIO A — Una computadora con GPU NVIDIA (FULL)

1. **Qué necesitás**: Linux x86_64, GPU NVIDIA con CUDA 12, PortAudio + servidor
   de audio, ~10 GB para los pesos (opcionales al instalar).
2. **Perfil**: `FULL`.

3. **Comandos** (todos en esta misma computadora):

   ```bash
   ./install.sh --full --yes --skip-models        # instala sin pesos
   magenta-models download mrt3_base              # pesos (~10 GiB, reanudable + SHA-256)
   ```

   Si ya tenés pesos en otra ubicación, registralos sin copiarlos:
   `magenta-models import mrt3_base /ruta/a/los/pesos`.

4. **Arrancar el servidor**:

   ```bash
   magenta-server
   ```

   Queda en `http://127.0.0.1:7860`. Abrí esa URL en el navegador.

5. **Autenticación**: el token de administración se crea en
   `~/.local/state/magenta-linux/credentials/auth_token` (permisos 0600). No lo
   imprimas en pantalla ni lo pases como argumento de comandos; úsalo solo en el
   formulario de la web (o, para scripts, por la variable de entorno
   `MAGENTA_AUTH_TOKEN`).

6. **Cargar el modelo**: en la web, "Cargar modelo". La primera carga tarda ~1
   minuto (compilación JIT). Podés comprobar antes la integridad con
   `magenta-models verify mrt3_base`.

7. **Sesión completa local** (el servidor ya debe estar arrancado y con el modelo
   cargado; `start-jam` **no** arranca el servidor ni carga el modelo):

   ```bash
   magenta-jam --server localhost
   ```

8. **Resultado esperado**: el cliente captura tu instrumento, el servidor genera
   el acompañamiento y lo reproduce.

9. **Verificar estado**:

   ```bash
   magenta-install --status       # instalación
   magenta-models status          # pesos
   ```

10. **Parada**: `Ctrl-C` en el cliente (magenta-jam); para detener el servidor,
    `magenta-stop` detiene la sesión musical y `magenta-server` se detiene con
    `Ctrl-C` (o con el gancho de GPU si lo configuraste).

**Errores frecuentes**: ver `docs/troubleshooting.md` y `docs/usage.md`.

---

## ESCENARIO B — Servidor con GPU + cliente en otra máquina

1. **Qué necesitás**: una máquina con GPU (servidor) y otra con interfaz de audio
   (cliente), en la misma LAN o por Tailscale.

2. **En el servidor** (con GPU) — perfil `SERVER`:

   ```bash
   ./install.sh --server --yes --skip-models
   magenta-models download mrt3_base          # o import
   ```

   Configurá la **red protegida antes de arrancar** (el servidor solo entrega
   secretos por loopback, HTTPS o una red declarada):

   ```bash
   export MAGENTA_PROTECTED_NETS=100.64.0.0/10   # ejemplo Tailscale; ajustá a tu red
   magenta-server --host <ip-privada-o-tailscale>
   ```

   `--host` por sí solo **no** autoriza el control remoto; la red protegida es la
   que lo hace. No expongas el servidor directamente a Internet ni desactives la
   autenticación.

3. **En el cliente** (sin GPU) — perfil `CLIENT`:

   ```bash
   ./install.sh --client --yes
   ```

   Configurá la **misma red protegida antes de arrancar** y arrancá con el token
   por **entorno** (nunca como argumento visible, porque aparece en `ps`):

   ```bash
   export MAGENTA_PROTECTED_NETS=100.64.0.0/10
   export MAGENTA_AUTH_TOKEN=<token-del-servidor>
   magenta-client --server <IP-o-nombre-del-servidor> --prompt bass --role bass
   ```

4. **Orden correcto**: primero el servidor (y cargá el modelo en la web), después
   el cliente. Si el cliente no puede alcanzar el servidor, el mensaje lo indica
   claramente ("servidor no disponible").

5. **Resultado esperado**: el cliente del equipo musical captura y reproduce; la
   inferencia ocurre en el servidor.

6. **Parada**: `Ctrl-C` en el cliente; en el servidor, `magenta-stop` (sesión) y
   luego `Ctrl-C` sobre `magenta-server`.

---

## ESCENARIO C — Solo cliente (servidor ya configurado)

1. **Qué necesitás**: solo la máquina cliente (Linux con interfaz de audio) y los
   datos del servidor existente (dirección, token y red protegida).
2. **Perfil**: `CLIENT`.

3. **Comandos** (en esta máquina, en este orden):

   ```bash
   ./install.sh --client --yes
   export MAGENTA_PROTECTED_NETS=<red-del-servidor>   # ANTES de arrancar
   export MAGENTA_AUTH_TOKEN=<token>
   magenta-client --server <IP-del-servidor>
   ```

   El cliente no requiere GPU, CUDA ni pesos. `MAGENTA_PROTECTED_NETS` debe
   estar en el entorno **del proceso del cliente** antes de arrancarlo; si se
   define después, el cliente rechaza enviar credenciales a una red no declarada.

4. **Resultado esperado**: el cliente se conecta al servidor y participa de la
   sesión.

5. **Parada**: `Ctrl-C` en el cliente.

---

## ESCENARIO D — Acompañamiento offline desde un archivo

1. **Qué necesitás**: una máquina con GPU (SERVER/FULL) con pesos; no se necesita
   instrumento ni interfaz de audio.
2. **Perfil**: `SERVER` o `FULL`.

3. **Comandos** (en la máquina con GPU):

   ```bash
   ./install.sh --server --yes --skip-models
   magenta-models download mrt3_base
   magenta-server
   ```

4. **Generar**: usá **Prueba offline** en la pestaña Estudio de la web (subís un WAV y descargás el
   acompañamiento) o la API (`docs/api.md` y `docs/api-examples.md`; ejemplo en
   `examples/api_client.py`). La generación offline no requiere red.

5. **Resultado esperado**: un WAV con el acompañamiento generado a partir del
   archivo de entrada.

> La generación offline y el acompañamiento en vivo son **funciones diferentes**:
> el escenario D no valida el acompañamiento con instrumento real en vivo.

---

## Diagnóstico básico

```bash
magenta-install --status                 # perfil, versión y compatibilidad
magenta-install --verify                 # verifica la instalación activa
magenta-install --list-versions          # versiones instaladas
magenta-models status                    # estado e integridad de los pesos
magenta-models verify mrt3_base          # verificación criptográfica completa
```

Actualización: `docs/upgrade.md`. Recuperación: `docs/recovery.md`.
Desinstalación: `docs/uninstallation.md`.

> **Estado experimental**: no se declara el acompañamiento en vivo como
> funcionamiento físico verificado; la generación offline y la sesión musical
> simulada sí están verificadas. No apto todavía para uso profesional en directo.
