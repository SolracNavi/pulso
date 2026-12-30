"""Validación de entradas de audio subido y de rol.

Centraliza dos contratos de error que antes derivaban en un HTTP 500 opaco:

- Un archivo de audio inválido (no decodificable) responde 400 con un mensaje
  útil, sin exponer rutas internas.
- Un rol de condicionamiento inexistente responde 400 con los roles válidos.

Solo se traduce el fallo específico de decodificación (``soundfile.LibsndfileError``);
cualquier otro error se propaga para no ocultar fallos internos.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import HTTPException

from audio.io import load_audio_mono_to_stereo
from server.version import ROLES


def load_upload_audio(path: Path) -> tuple[np.ndarray, int]:
    """Carga un audio subido y traduce un archivo inválido a HTTP 400.

    El mensaje no incluye la ruta temporal (no se filtran rutas internas).
    """
    try:
        return load_audio_mono_to_stereo(str(path))
    except sf.LibsndfileError as exc:
        raise HTTPException(
            status_code=400,
            detail='archivo de audio inválido o no reconocido',
        ) from exc


def validate_role(role: str | None) -> None:
    """Rechaza un rol inexistente con HTTP 400.

    ``role=None`` es válido (condicionamiento enmascarado, semántica del motor).
    """
    if role is not None and role not in ROLES:
        raise HTTPException(
            status_code=400,
            detail=f'rol inválido: {role!r} (roles válidos: {", ".join(ROLES)})',
        )
