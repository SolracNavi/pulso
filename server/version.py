"""Versión del software y capacidades declaradas.

Solo se declaran capacidades REALMENTE soportadas (no capacidades inexistentes).
"""
from __future__ import annotations

SOFTWARE_VERSION = '0.5.0-beta.1'
MODEL_VERSION = 'mrt3_base'
SAMPLE_RATE = 48000
FRAME_RATE = 25  # tramas/s
FRAME_SAMPLES = 1920  # muestras/trama (40 ms)

# Roles realmente soportados por el condicionamiento del modelo.
ROLES = ['bass', 'drums', 'other', 'bass+drums', 'bass+other', 'drums+other',
         'bass+drums+other']

# Formatos de salida realmente soportados (server/export.py).
OUTPUT = {
    'formats': ['wav', 'flac'],
    'sample_rates': [44100, 48000],
    'bit_depths': {'wav': ['PCM_16', 'PCM_24', 'FLOAT'], 'flac': ['PCM_16', 'PCM_24']},
}

CAPABILITIES = {
    'software_version': SOFTWARE_VERSION,
    'model_version': MODEL_VERSION,
    'sample_rate': SAMPLE_RATE,
    'frame_rate': FRAME_RATE,
    'roles': ROLES,
    'output': OUTPUT,
    'realtime': {
        'supported': True,
        'rtf': 0.85,  # pipeline completo (docs/performance.md)
        'note': 'RTF < 0.75 requiere cuantización (no implementada por ahora).',
    },
    'generation': {
        'input_formats': ['wav'],
        'async': True,
        'variations': {'min': 1, 'max': 10},
        'pre_roll': {'supported': True, 'types': ['silence', 'musical']},
        # Tempo de referencia y pre-roll musical en pulsos.
        'tempo': {
            'modes': ['auto', 'manual', 'libre'],
            'bpm_range': [30.0, 300.0],
            'pre_roll_beats': [0, 4, 8, 16, 'auto'],
        },
    },
    'analysis': {'supported': True, 'fields': ['bpm', 'key', 'duration_sec',
                                               'onset_density', 'rms_db', 'clip_ratio']},
    'limitations': [
        'Fidelidad armónica débil del modelo (chroma ~0); CFG audio no la mejora.',
        'La separación de instrumentos no está garantizada: una capa por rol no es un stem puro.',
        'Sin cuantización: RTF ~0.85 (no 0.75).',
        'Generación a partir de silencio/referencia neutra: no garantizada (ver docs/capabilities.md).',
    ],
}
