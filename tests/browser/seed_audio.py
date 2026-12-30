#!/usr/bin/env python3
"""Siembra una biblioteca musical sintética (senos) para las pruebas de navegador.

Crea demostraciones (``demos/`` y ``demos_corregidas/``) con tres pistas cada
una — ``instrumento.wav``, ``acompanamiento.wav`` y ``mezcla.wav`` — y unas
``versions/`` de ejemplo. Todo el contenido es determinista y sintético: no se
usan grabaciones ni datos reales del usuario.

Uso:
    .venv/bin/python tests/browser/seed_audio.py <recordings_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000


def _tone(freq: float, seconds: float, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / SR
    x = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.stack([x, x], axis=1)


def seed(recordings_dir: Path) -> dict:
    """Crea la biblioteca sintética y devuelve un resumen (no credenciales)."""
    recordings_dir = Path(recordings_dir)
    demos = ['blues_sintetico', 'bossa_sintetica', 'zamba_sintetica']
    for i, name in enumerate(demos):
        for kind in ('demos', 'demos_corregidas'):
            d = recordings_dir / kind / name
            d.mkdir(parents=True, exist_ok=True)
            for track, freq in (('instrumento', 220 + 20 * i),
                                ('acompanamiento', 330 + 20 * i),
                                ('mezcla', 440 + 20 * i)):
                sf.write(str(d / f'{track}.wav'), _tone(freq, 30), SR, subtype='PCM_16')
            (d / 'metadata.json').write_text(
                json.dumps({'title': name, 'prompt': 'bass', 'role': 'bass',
                            'sintetico': True}))

    # Versiones de ejemplo (el flujo de "3 versiones" con modelo no se ejercita).
    g = recordings_dir / 'versions' / 'grande'
    g.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    ruido = (rng.standard_normal((SR * 120, 2)) * 0.1).astype(np.float32)
    for i in range(3):
        sf.write(str(g / f'version_{i:02d}.wav'), ruido, SR, subtype='PCM_16')

    (recordings_dir / 'demo').mkdir(exist_ok=True)
    total_mb = round(sum(p.stat().st_size for p in recordings_dir.rglob('*')
                         if p.is_file()) / 1e6, 1)
    return {'demos': len(demos) * 2, 'total_mb': total_mb}


if __name__ == '__main__':
    out = Path(sys.argv[1])
    summary = seed(out)
    print(f"ok {summary['demos']} demos, {summary['total_mb']} MB sinteticos en {out}")
