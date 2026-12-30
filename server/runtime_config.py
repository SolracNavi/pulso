"""Configuración centralizada de dispositivo, precisión y presupuesto de VRAM.

Se basa en mediciones realizadas en una RTX 3090 (ver ``docs/gpu-memory.md``):

- La reserva ``~19 GB`` atribuida al modelo era la preasignación por defecto de
  JAX (75 % del total), no la necesidad real.
- ``XLA_CLIENT_MEM_FRACTION`` es la palanca eficaz: huella ≈ límite + 0,3 GiB, sin
  coste de rendimiento. El presupuesto se calcula a partir de la memoria **total**
  del dispositivo (nunca de la libre) y en unidades binarias.
- El almacenamiento BF16 del depthformer reduce la VRAM en uso (≈ 4,3 GiB) pero no
  cambia la latencia en la RTX 3090 y **sí** cambia la salida en GPU. Por eso es
  una modalidad voluntaria y experimental, nunca el valor predeterminado.

Este módulo es **ligero y sin dependencias de JAX/NumPy**: debe poder importarse y
aplicar las variables de entorno *antes* de que se importe ``jax`` (ver
``server/app.py``), de modo que el asignador se configure antes de la
inicialización de CUDA.

Precedencia inequívoca: argumentos CLI > variables de entorno > configuración
persistente XDG > valores predeterminados.
"""
from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import sys
from pathlib import Path

# --------------------------------------------------------------------------- #
# Constantes (unidades binarias; GiB = 1024^3, MiB = 1024^2)
# --------------------------------------------------------------------------- #
GIB = 1024 ** 3
MIB = 1024 ** 2

DEFAULT_DEVICE = 'auto'
DEFAULT_PRECISION = 'fp32'

# Presupuesto del asignador (pool BFC) por modalidad. Valores iniciales basados en
# los mínimos medidos (FP32: 10 GiB; BF16 depthformer: 6 GiB) más un
# margen de seguridad.
POOL_BUDGET_FP32_GIB = 10.5
POOL_BUDGET_BF16_GIB = 6.5
MIN_BUDGET_FP32_GIB = 10.0
MIN_BUDGET_BF16_GIB = 6.0

# Sobrecoste fuera del pool BFC (contexto CUDA + bibliotecas), medido ≈ 0,30 GiB.
# No forma parte del límite del asignador, pero sí de la huella real.
CUDA_CONTEXT_GIB = 0.3

# Margen de seguridad adicional sobre la huella estimada para el arranque en frío
# (autotuning/construcción del encoder). Documentado y conservador.
FREE_MARGIN_GIB = 0.2

VALID_DEVICES = ('auto', 'gpu', 'cpu')
VALID_PRECISIONS = ('fp32', 'bf16')

ENV_DEVICE = 'MAGENTA_DEVICE'
ENV_PRECISION = 'MAGENTA_PRECISION'
ENV_BUDGET = 'MAGENTA_VRAM_BUDGET_GIB'

# Variables de JAX con las que esta configuración puede entrar en conflicto.
JAX_MEM_FRACTION_VARS = ('XLA_CLIENT_MEM_FRACTION', 'XLA_PYTHON_CLIENT_MEM_FRACTION')

# Opciones CLI de tiempo de ejecución (fuente única compartida con el argparse
# definitivo de `server/app.py`). Se usan en `_scan_argv` para el análisis
# temprano y para rechazar abreviaturas (argparse las aceptaría por defecto, lo
# que produciría una configuración temprana distinta de la tardía).
RUNTIME_FLAG_NAMES: tuple[str, ...] = (
    '--no-gpu',
    '--device',
    '--precision',
    '--vram-budget',
)


# --------------------------------------------------------------------------- #
# Modelo de datos
# --------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True)
class RuntimeConfig:
    """Configuración de tiempo de ejecución resuelta (requested + aplicación)."""

    device: str = DEFAULT_DEVICE
    precision: str = DEFAULT_PRECISION
    vram_budget_gib: float | None = None  # None = automático por modalidad

    # Aplicación efectiva de la configuración al entorno JAX.
    jax_platform_forced: str | None = None       # 'cpu' cuando se fuerza CPU
    mem_fraction: float | None = None            # fracción aplicada (None = sin aplicar)
    mem_fraction_source: str = 'none'            # 'own' | 'env' | 'none'
    total_mib: int | None = None                 # memoria total del dispositivo (MiB)
    warnings: tuple[str, ...] = ()

    def effective_budget_gib(self) -> float:
        """Presupuesto de pool efectivo según la modalidad (o el valor explícito)."""
        if self.vram_budget_gib is not None:
            return self.vram_budget_gib
        return POOL_BUDGET_BF16_GIB if self.precision == 'bf16' else POOL_BUDGET_FP32_GIB

    def required_free_gib(self) -> float:
        """Memoria libre mínima recomendada (presupuesto + contexto + margen)."""
        return self.effective_budget_gib() + CUDA_CONTEXT_GIB + FREE_MARGIN_GIB

    def applied_budget_gib(self) -> float | None:
        """Presupuesto efectivamente aplicado al asignador JAX (GiB), o None.

        A diferencia de ``effective_budget_gib()`` (el presupuesto **solicitado**,
        ya sea explícito o el valor por modalidad), este es el límite real que se
        configuró al inicializar JAX, derivado de la fracción aplicada y de la
        memoria total del dispositivo. Devuelve ``None`` cuando la fracción no se
        aplicó desde el presupuesto propio (por ejemplo, ``XLA_*_MEM_FRACTION``
        preexistente en el entorno o ausencia de telemetría), porque en esos casos
        no es representativo del presupuesto solicitado.
        """
        if self.mem_fraction is None or self.total_mib is None:
            return None
        return self.mem_fraction * (self.total_mib / 1024.0)

    def as_dict(self) -> dict:
        applied = self.applied_budget_gib()
        return {
            'device_requested': self.device,
            'precision_requested': self.precision,
            'vram_budget_gib': self.vram_budget_gib,
            'vram_budget_effective_gib': round(self.effective_budget_gib(), 2),
            'vram_budget_applied_gib': round(applied, 2) if applied is not None else None,
            'jax_platform_forced': self.jax_platform_forced,
            'mem_fraction': self.mem_fraction,
            'mem_fraction_source': self.mem_fraction_source,
            'vram_total_mib': self.total_mib,
            'warnings': list(self.warnings),
        }


# --------------------------------------------------------------------------- #
# Resolución con precedencia
# --------------------------------------------------------------------------- #
def _clean(v: str | None) -> str:
    return (v or '').strip()


def _parse_budget(raw: str | None) -> float | None:
    """Interpreta ``auto``/vacío como None; un número positivo como GiB; el resto
    como error."""
    s = _clean(raw)
    if not s or s.lower() == 'auto':
        return None
    try:
        value = float(s)
    except ValueError:
        raise ValueError(f'presupuesto de VRAM inválido: {s!r} (esperado un número en GiB o "auto")')
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'presupuesto de VRAM inválido: {s!r} (debe ser > 0 GiB)')
    return value


def resolve_config(
    *,
    cli: dict | None = None,
    environ: dict | None = None,
    xdg: dict | None = None,
) -> RuntimeConfig:
    """Resuelve la configuración con precedencia CLI > entorno > XDG > defaults."""
    cli = cli or {}
    environ = os.environ if environ is None else environ
    xdg = xdg or {}

    device = _clean(cli.get('device')) or _clean(environ.get(ENV_DEVICE)) or _clean(xdg.get('device')) or DEFAULT_DEVICE
    precision = _clean(cli.get('precision')) or _clean(environ.get(ENV_PRECISION)) or _clean(xdg.get('precision')) or DEFAULT_PRECISION
    budget_raw = cli.get('vram_budget_gib')
    if budget_raw is None:
        budget_raw = environ.get(ENV_BUDGET)
    if budget_raw is None or _clean(str(budget_raw)).lower() == 'auto':
        budget_raw = xdg.get('vram_budget_gib')

    if device not in VALID_DEVICES:
        raise ValueError(f"dispositivo inválido: {device!r} (esperado {', '.join(VALID_DEVICES)})")
    if precision not in VALID_PRECISIONS:
        raise ValueError(f"precisión inválida: {precision!r} (esperado {', '.join(VALID_PRECISIONS)})")
    vram_budget_gib = _parse_budget(str(budget_raw) if budget_raw is not None else None)

    # Validación de incompatibilidades.
    if device == 'cpu' and vram_budget_gib is not None:
        raise ValueError('el presupuesto de VRAM no aplica al backend CPU (usá device=gpu o quitá el presupuesto)')

    # Advertir presupuestos inferiores a los mínimos experimentales
    # demostrados de streaming (FP32 10 GiB / BF16 6 GiB).
    warnings: list[str] = []
    min_budget = MIN_BUDGET_BF16_GIB if precision == 'bf16' else MIN_BUDGET_FP32_GIB
    if vram_budget_gib is not None and vram_budget_gib < min_budget:
        warnings.append(
            f'presupuesto {vram_budget_gib} GiB por debajo del mínimo demostrado '
            f'({min_budget} GiB) para {precision}; puede fallar con OOM'
        )

    return RuntimeConfig(
        device=device, precision=precision, vram_budget_gib=vram_budget_gib,
        warnings=tuple(warnings),
    )


# --------------------------------------------------------------------------- #
# Telemetría ligera (nvidia-smi y NVML, sin importar JAX)
# --------------------------------------------------------------------------- #
def query_gpu_total_mib_smi() -> int | None:
    """Memoria total (MiB) de la GPU 0 vía nvidia-smi, o None si no está disponible."""
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode != 0:
            return None
        line = out.stdout.strip().splitlines()[0].strip()
        total = int(line)
        return total if total > 0 else None
    except Exception:
        return None


def query_gpu_total_mib_nvml() -> int | None:
    """Memoria total (MiB) de la GPU 0 vía NVML (sin ejecutable nvidia-smi)."""
    from server.nvml import query_total_mib as _nvml_total_mib
    return _nvml_total_mib()


def query_gpu_total_mib() -> int | None:
    """Memoria total (MiB) de la GPU 0, o None si no hay telemetría fiable.

    Preferencia nvidia-smi; en su ausencia se usa NVML
    (``libnvidia-ml.so``), que no necesita el ejecutable. Devuelve ``None`` solo
    cuando ninguna de las dos vías ofrece un total válido (> 0).
    """
    total = query_gpu_total_mib_smi()
    if total is not None:
        return total
    return query_gpu_total_mib_nvml()


def compute_mem_fraction(budget_gib: float, total_mib: int) -> float:
    """Fracción del asignador a partir del presupuesto y la memoria TOTAL.

    Nunca se calcula a partir de la memoria libre. Unidades binarias.
    """
    total_gib = total_mib / 1024.0
    if total_gib <= 0:
        raise ValueError('memoria total del dispositivo no válida')
    fraction = budget_gib / total_gib
    if fraction <= 0 or fraction > 1.0:
        raise ValueError(
            f'presupuesto {budget_gib:.2f} GiB excede la memoria total del dispositivo ({total_gib:.2f} GiB)'
        )
    return fraction


def _env_forces_cpu(env: dict) -> bool:
    name = _clean(env.get('JAX_PLATFORM_NAME'))
    platforms = _clean(env.get('JAX_PLATFORMS'))
    if name == 'cpu':
        return True
    if platforms:
        first = platforms.split(',')[0].strip()
        return first == 'cpu'
    return False


def apply_jax_env(config: RuntimeConfig, environ: dict | None = None) -> RuntimeConfig:
    """Aplica la configuración al entorno JAX **antes** de importar JAX.

    - ``device=cpu`` fuerza ``JAX_PLATFORM_NAME=cpu`` y anula CUDA.
    - Si el entorno ya fuerza CPU (``JAX_PLATFORM_NAME/JAX_PLATFORMS=cpu``), se
      respeta y no se consulta ni configura el asignador GPU.
    - Si hay una fracción de JAX explícita en el entorno, se **respeta** y se
      registra el conflicto (no se sobrescribe silenciosamente).
    - Si no, se fija ``XLA_CLIENT_MEM_FRACTION`` a partir del presupuesto y la
      memoria total (cuando nvidia-smi está disponible).
    """
    env = os.environ if environ is None else environ
    warnings = list(config.warnings)
    jax_platform_forced = config.jax_platform_forced
    mem_fraction = config.mem_fraction
    mem_fraction_source = config.mem_fraction_source
    total_mib = config.total_mib

    if config.device == 'cpu':
        env['JAX_PLATFORM_NAME'] = 'cpu'
        env['CUDA_VISIBLE_DEVICES'] = ''
        jax_platform_forced = 'cpu'
    elif _env_forces_cpu(env):
        jax_platform_forced = 'cpu'
        # El entorno ya fuerza CPU: no se consulta nvidia-smi ni se fija fracción.
    else:
        total_mib = query_gpu_total_mib()
        explicit = next((k for k in JAX_MEM_FRACTION_VARS if _clean(env.get(k))), None)
        if explicit is not None:
            mem_fraction_source = 'env'
            warnings.append(
                f'se detectó {explicit} en el entorno; se respeta y no se aplica el presupuesto propio '
                f'(para usar el presupuesto configurado, quitá {explicit} del entorno)'
            )
        elif total_mib is not None:
            fraction = compute_mem_fraction(config.effective_budget_gib(), total_mib)
            env['XLA_CLIENT_MEM_FRACTION'] = f'{fraction:.6f}'
            mem_fraction = round(fraction, 6)
            mem_fraction_source = 'own'
        else:
            # Sin telemetría fiable (nvidia-smi ni NVML) no se puede
            # calcular ni garantizar la fracción solicitada. No se acepta el 75 %
            # como respaldo silencioso: se rechaza la inicialización GPU con un
            # diagnóstico accionable. La CPU forzada (device=cpu o entorno
            # JAX_PLATFORM*=cpu) retorna antes y no se ve afectada.
            raise RuntimeError(
                'no se pudo determinar la memoria total de la GPU (nvidia-smi y '
                'NVML no disponibles); el presupuesto de VRAM no puede aplicarse '
                'de forma segura. Fijá XLA_CLIENT_MEM_FRACTION explícitamente en '
                'el entorno o usá --device cpu (--no-gpu) para forzar CPU.'
            )

    return dataclasses.replace(
        config,
        jax_platform_forced=jax_platform_forced,
        mem_fraction=mem_fraction,
        mem_fraction_source=mem_fraction_source,
        total_mib=total_mib,
        warnings=tuple(warnings),
    )


# --------------------------------------------------------------------------- #
# Configuración persistente XDG (tomllib; Python ≥ 3.11)
# --------------------------------------------------------------------------- #
def xdg_runtime_toml(config_dir: str | Path | None = None) -> Path:
    base = Path(config_dir) if config_dir else Path(
        os.environ.get('XDG_CONFIG_HOME', Path.home() / '.config')
    ) / 'magenta-linux'
    return base / 'runtime.toml'


def load_xdg_config(config_dir: str | Path | None = None) -> dict:
    """Lee ``runtime.toml`` (sección ``[runtime]``). Nunca lanza ante ausencia."""
    import tomllib  # noqa: PLC0415 — solo se importa al leer configuración
    path = xdg_runtime_toml(config_dir)
    try:
        if not path.is_file():
            return {}
        with open(path, 'rb') as f:
            data = tomllib.load(f)
        section = data.get('runtime', {})
        out: dict = {}
        for key in ('device', 'precision'):
            if key in section:
                out[key] = str(section[key])
        if 'vram_budget_gib' in section:
            out['vram_budget_gib'] = section['vram_budget_gib']
        return out
    except Exception:
        return {}


def save_xdg_config(config: RuntimeConfig, config_dir: str | Path | None = None) -> Path:
    """Escribe ``runtime.toml`` con la configuración solicitada (para la web)."""
    path = xdg_runtime_toml(config_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['# Configuración de tiempo de ejecución de Pulso (generada).\n',
             '# No editar a mano salvo que sepas qué hace: los cambios exigen\n',
             '# reiniciar el servidor para aplicarse.\n\n', '[runtime]\n',
             f'device = "{config.device}"\n', f'precision = "{config.precision}"\n']
    if config.vram_budget_gib is not None:
        lines.append(f'vram_budget_gib = {config.vram_budget_gib}\n')
    path.write_text(''.join(lines), encoding='utf-8')
    return path


# --------------------------------------------------------------------------- #
# Entrada temprana (pre-JAX): CLI parcial + entorno + XDG
# --------------------------------------------------------------------------- #
def _reject_abbreviations(argv: list[str], known: tuple[str, ...]) -> None:
    """Rechaza abreviaturas de opciones CLI conocidas.

    ``argparse`` acepta prefijos por defecto (``allow_abbrev=True``); si el
    análisis temprano no rechazara ``--dev``/``--prec``/``--vram``/``--no-g``,
    la configuración aplicada a JAX divergiría de la definitiva. Se replica el
    comportamiento de ``allow_abbrev=False`` con código de salida 2.
    """
    for a in argv:
        if not isinstance(a, str) or not a.startswith('--'):
            continue
        name = a.split('=', 1)[0]
        if name in known:
            continue
        matches = [f for f in known if f.startswith(name)]
        if matches:
            sys.stderr.write(
                f'error: argumento ambiguo {name!r} (las abreviaturas no están '
                f'permitidas); usá {matches[0]}\n'
            )
            raise SystemExit(2)


def _scan_argv(argv: list[str]) -> dict:
    """Extrae los flags de tiempo de ejecución de ``sys.argv`` sin argparse pesado.

    Compatible con ``--no-gpu`` y los nuevos ``--device``/``--precision``/
    ``--vram-budget`` (con o sin ``=``). Rechaza abreviaturas para que el
    análisis temprano y el definitivo (argparse ``allow_abbrev=False``) coincidan.

    ``--no-gpu`` prevalece **siempre** sobre ``--device``,
    independientemente del orden de los argumentos. Se aplica al final del
    análisis para que la configuración temprana (pre-JAX) fuerce CPU de forma
    coherente con la configuración definitiva.
    """
    _reject_abbreviations(argv, RUNTIME_FLAG_NAMES)
    cli: dict = {}
    no_gpu = False
    i = 0
    while i < len(argv):
        a = argv[i]
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        if a == '--no-gpu':
            no_gpu = True
        elif a in ('--device', '--precision'):
            if nxt is not None:
                cli[a[2:]] = nxt
                i += 1
        elif a.startswith('--device=') or a.startswith('--precision='):
            k, v = a.split('=', 1)
            cli[k[2:]] = v
        elif a == '--vram-budget':
            if nxt is not None:
                cli['vram_budget_gib'] = nxt
                i += 1
        elif a.startswith('--vram-budget='):
            cli['vram_budget_gib'] = a.split('=', 1)[1]
        i += 1
    if no_gpu:
        cli['device'] = 'cpu'
    return cli


def early_apply(argv: list[str] | None = None, environ: dict | None = None) -> RuntimeConfig:
    """Resuelve y aplica la configuración antes de importar JAX.

    Devuelve el ``RuntimeConfig`` resuelto (para usarlo como fuente de diagnóstico
    y para no volver a resolverlo).
    """
    env = os.environ if environ is None else environ
    cli = _scan_argv(list(sys.argv if argv is None else argv))
    xdg = load_xdg_config()
    config = resolve_config(cli=cli, environ=env, xdg=xdg)
    return apply_jax_env(config, environ=env)


# --------------------------------------------------------------------------- #
# Diagnóstico
# --------------------------------------------------------------------------- #
def effective_device_after_jax() -> str:
    """Dispositivo efectivo observado tras importar JAX (sin importar aquí)."""
    try:
        import jax  # noqa: PLC0415 — import diferido
        devs = jax.devices()
        if devs:
            return devs[0].platform
    except Exception:
        pass
    return 'unknown'


def runtime_diagnostic(config: RuntimeConfig, *, effective_device: str | None = None,
                       gpu_info: dict | None = None) -> dict:
    """Diagnóstico de configuración solicitada vs. efectiva (para la API)."""
    gpu = gpu_info or {}
    free_mib = gpu.get('vram_total_mb', 0) - gpu.get('vram_used_mb', 0) if gpu else 0
    free_gib = free_mib / 1024.0 if free_mib else None
    return {
        **config.as_dict(),
        'device_effective': effective_device or 'unknown',
        'precision_effective': config.precision,
        'vram_total_mib': gpu.get('vram_total_mb'),
        'vram_used_mib': gpu.get('vram_used_mb'),
        'vram_free_gib': round(free_gib, 2) if free_gib is not None else None,
        'required_free_gib': round(config.required_free_gib(), 2),
        'restart_required_for': ['device', 'precision', 'vram_budget_gib'],
    }
