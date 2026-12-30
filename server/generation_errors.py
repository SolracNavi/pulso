"""Tratamiento centralizado de errores de generación por memoria GPU .

Compartido por todas las rutas de generación offline — ``POST /api/generate``,
generación de capas de proyectos y ``generate_versions`` — para que el
agotamiento de memoria produzca siempre un error estructurado con un mensaje
corto y accionable en español, dejando el detalle técnico (traza de XLA, rutas,
etc.) fuera de la respuesta HTTP.

Este módulo es neutro (sin dependencias de FastAPI, JAX ni NumPy) para poder
importarse tanto desde ``server/app.py`` como desde ``server/generation.py`` sin
circularidad.
"""
from __future__ import annotations


class GenerationMemoryError(Exception):
    """Error estructurado de agotamiento de memoria durante la generación."""

    def __init__(self, code: str, detail: str, cause: str | None = None):
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.cause = cause


def is_oom(exc: BaseException) -> bool:
    """Detecta agotamiento de memoria de JAX/XLA o del intérprete."""
    msg = str(exc)
    return (isinstance(exc, MemoryError)
            or 'RESOURCE_EXHAUSTED' in msg
            or 'Out of memory' in msg
            or 'out of memory' in msg)


def memory_exhausted_hint(precision: str) -> str:
    """Sugerencia accionable según la precisión activa."""
    if precision == 'bf16':
        return ('Aumentá el presupuesto (--vram-budget) o liberá memoria de GPU '
                'y reintentá.')
    return ('Aumentá el presupuesto (--vram-budget) o usá BF16 '
            '(--precision bf16) y reintentá.')


def memory_exhausted_detail(budget_gib: float, precision: str) -> str:
    """Mensaje accionable en español para un agotamiento del presupuesto GPU."""
    return (f'memoria de GPU insuficiente para generar: se agotó el presupuesto '
            f'{budget_gib:.2f} GiB ({precision}). {memory_exhausted_hint(precision)}')


class GenerationConflictError(Exception):
    """Conflicto de acceso al motor que debe traducirse a un HTTP estructurado.

    Centraliza los rechazos que no son fallos internos
    (modelo no cargado, sesión viva incompatible, demo en curso, exceso de
    generaciones concurrentes) para que las rutas respondan 409/429 con un cuerpo
    JSON útil en lugar de un 500 o de bloquear el audio.
    """

    http_status = 409
    code = 'generation_conflict'

    def __init__(self, detail: str, *, code: str | None = None,
                 http_status: int | None = None):
        super().__init__(detail)
        self.detail = detail
        if code is not None:
            self.code = code
        if http_status is not None:
            self.http_status = http_status

    def as_body(self) -> dict:
        return {'error': self.code, 'detail': self.detail}


class ModelNotLoadedError(GenerationConflictError):
    """El motor no está cargado (no es un fallo interno; es un estado esperado)."""

    code = 'model_not_loaded'


class LiveSessionActiveError(GenerationConflictError):
    """Hay una sesión musical en vivo; la generación offline no debe interferirla."""

    code = 'live_session_active'


class DemoActiveError(GenerationConflictError):
    """La demo está en curso; demo y generación no pueden compartir el motor."""

    code = 'demo_active'


class TooManyGenerationsError(GenerationConflictError):
    """Se superó el límite de generaciones concurrentes admitidas."""

    code = 'too_many_generations'
    http_status = 429
