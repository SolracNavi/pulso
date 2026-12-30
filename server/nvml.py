"""Constantes NVML de throttling.

Fuente oficial: NVIDIA NVML API, `nvmlClocksThrottleReason_t`.
https://docs.nvidia.com/deploy/archive/R510/nvml-api/group__nvmlClocksThrottleReasons.html

Mapeo verificado contra los campos nombrados de `nvidia-smi` del driver 550.163.01
(`clocks_throttle_reasons.<nombre>`), que son la fuente autoritativa del driver
instalado. No se decodifica con valores hexadecimales manuales sin contrastar.

Orden (bit → motivo):
  0x01 gpu_idle
  0x02 applications_clocks_setting
  0x04 sw_power_cap
  0x08 hw_slowdown
  0x10 sync_boost
  0x20 sw_thermal_slowdown
  0x40 hw_thermal_slowdown
  0x80 hw_power_brake_slowdown
"""
from __future__ import annotations

THROTTLE_REASONS: list[tuple[int, str]] = [
    (0x01, 'gpu_idle'),
    (0x02, 'applications_clocks_setting'),
    (0x04, 'sw_power_cap'),
    (0x08, 'hw_slowdown'),
    (0x10, 'sync_boost'),
    (0x20, 'sw_thermal_slowdown'),
    (0x40, 'hw_thermal_slowdown'),
    (0x80, 'hw_power_brake_slowdown'),
]

# Alias cortos para uso directo.
SW_POWER_CAP = 0x04
HW_SLOWDOWN = 0x08
SYNC_BOOST = 0x10
SW_THERMAL_SLOWDOWN = 0x20
HW_THERMAL_SLOWDOWN = 0x40
HW_POWER_BRAKE_SLOWDOWN = 0x80


def decode_throttle(mask: int) -> list[str]:
    """Devuelve los motivos activos de una máscara (bitmask NVML)."""
    return [name for bit, name in THROTTLE_REASONS if mask & bit]


def is_active(mask: int, bit: int) -> bool:
    return bool(mask & bit)


def query_total_mib() -> int | None:
    """Memoria total (MiB) de la GPU 0 mediante NVML (``libnvidia-ml.so``).

    Alternativa a ``nvidia-smi`` que no depende del
    ejecutable. Usa ``ctypes`` contra la biblioteca del driver; si la biblioteca
    no está presente, el driver no carga o la consulta falla, devuelve ``None``.
    No lanza excepciones.

    Se usa la API de memoria **v1** (``nvmlDeviceGetMemoryInfo``
    con la estructura ``nvmlMemory_t`` de 3 campos ``total/free/used``). La
    variante v2 (``nvmlDeviceGetMemoryInfo_v2``) exige la estructura
    ``nvmlMemory_v2_t`` (4 campos, con ``version`` al inicio); pasarle la
    estructura v1 hace que el driver 550.163.01 rechace la consulta. Una
    prueba en GPU física demostró que la v1 devuelve
    correctamente la memoria total y preserva el presupuesto. Las firmas ctypes
    (``argtypes``/``restype``) se fijan para comprobar correctamente los códigos
    de retorno y la conversión de unidades es binaria (bytes → MiB).
    """
    import ctypes

    # Estructura v1 `nvmlMemory_t` (unidades en bytes, ``unsigned long long``).
    # Es la que espera ``nvmlDeviceGetMemoryInfo``. No es intercambiable con
    # ``nvmlMemory_v2_t`` (que añade un campo ``version`` de 4 bytes al inicio).
    class NvmlMemory(ctypes.Structure):
        _fields_ = [
            ('total', ctypes.c_ulonglong),
            ('free', ctypes.c_ulonglong),
            ('used', ctypes.c_ulonglong),
        ]

    # Carga de la biblioteca del driver (con o sin sufijo de soname).
    nvml = None
    for soname in ('libnvidia-ml.so.1', 'libnvidia-ml.so'):
        try:
            nvml = ctypes.CDLL(soname)
            break
        except OSError:
            continue
    if nvml is None:
        return None

    def _shutdown():
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass

    try:
        init = getattr(nvml, 'nvmlInit_v2', None) or getattr(nvml, 'nvmlInit', None)
        get_handle = (getattr(nvml, 'nvmlDeviceGetHandleByIndex_v2', None)
                      or getattr(nvml, 'nvmlDeviceGetHandleByIndex', None))
        # Consulta de memoria por la API v1. No se usa
        # ``nvmlDeviceGetMemoryInfo_v2`` (estructura incompatible con la v1).
        get_mem = getattr(nvml, 'nvmlDeviceGetMemoryInfo', None)
        if init is None or get_handle is None or get_mem is None:
            _shutdown()
            return None

        # Firmas ctypes: los códigos de retorno se comparan como enteros y la
        # estructura se pasa por referencia con su tipo exacto.
        init.restype = ctypes.c_int
        init.argtypes = []
        get_handle.restype = ctypes.c_int
        get_handle.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        get_mem.restype = ctypes.c_int
        get_mem.argtypes = [ctypes.c_void_p, ctypes.POINTER(NvmlMemory)]

        if init() != 0:
            _shutdown()
            return None
        handle = ctypes.c_void_p()
        if get_handle(0, ctypes.byref(handle)) != 0:
            _shutdown()
            return None
        mem = NvmlMemory()
        if get_mem(handle, ctypes.byref(mem)) != 0:
            _shutdown()
            return None
        _shutdown()
        total_mib = int(mem.total // (1024 * 1024))
        return total_mib if total_mib > 0 else None
    except Exception:
        _shutdown()
        return None
