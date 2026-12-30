#!/usr/bin/env python3
"""Test de integración REAL de la API v1 — requiere GPU.

Flujo completo: cargar modelo → crear generación → consultar progreso → descargar
audio + metadatos → cancelar un segundo trabajo → eliminar temporales.
"""
from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import soundfile as sf

os.environ.setdefault('MAGENTA_API_KEYS', 'mg_integration')
import jax  # noqa: E402

jax.config.update('jax_default_device', jax.devices('gpu')[0])

from fastapi.testclient import TestClient  # noqa: E402
import server.app as app_module  # noqa: E402

client = TestClient(app_module.app)
KEY = {'X-API-Key': 'mg_integration'}


def wav_bytes(seconds: float = 4.0) -> io.BytesIO:
    t = np.arange(int(48000 * seconds)) / 48000
    L = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 330 * t)
    x = np.stack([L, L], -1).astype(np.float32)
    x = x / np.abs(x).max() * 0.6
    buf = io.BytesIO()
    sf.write(buf, x, 48000, format='WAV')
    buf.seek(0)
    return buf


def main():
    print('cargando modelo (GPU)...', flush=True)
    r = client.post('/api/v1/model/load', headers=KEY)
    print('model/load:', r.status_code, r.json(), flush=True)
    assert r.status_code in (200, 200), r.text

    # 1. Crear generación
    files = {'file': ('ref.wav', wav_bytes(4.0), 'audio/wav')}
    r = client.post('/api/v1/generations', headers=KEY, files=files,
                    data={'prompt': 'bass', 'role': 'bass', 'variations': 2,
                          'pre_roll_sec': 2.0})
    print('generations:', r.status_code, r.json(), flush=True)
    assert r.status_code == 202, r.text
    job_id = r.json()['id']

    # 2. Progreso
    r = client.get(f'/api/v1/generations/{job_id}/progress', headers=KEY)
    print('progress:', r.status_code, r.json(), flush=True)
    assert r.status_code == 200

    # 3. Esperar a done
    for _ in range(120):
        s = client.get(f'/api/v1/generations/{job_id}', headers=KEY).json()
        if s['status'] in ('done', 'error', 'cancelled'):
            break
        time.sleep(2)
    print('estado final:', s['status'], 'error:', s.get('error'), flush=True)
    assert s['status'] == 'done', s

    # 4. Metadatos
    m = client.get(f'/api/v1/generations/{job_id}/metadata', headers=KEY).json()
    print('metadatos: variaciones=', len(m['variations']),
          'params=', m['params']['role'], flush=True)
    assert m['model_version'] == 'mrt3_base'
    assert len(m['variations']) == 2

    # 5. Descargar audio (acompañamiento solo)
    r = client.get(f'/api/v1/generations/{job_id}/audio?variation=0', headers=KEY)
    print('audio:', r.status_code, len(r.content), 'bytes', flush=True)
    assert r.status_code == 200 and len(r.content) > 1000

    # 6. Cancelar un segundo trabajo
    files2 = {'file': ('ref.wav', wav_bytes(4.0), 'audio/wav')}
    r = client.post('/api/v1/generations', headers=KEY, files=files2,
                    data={'prompt': 'drums', 'role': 'drums', 'variations': 5})
    job2 = r.json()['id']
    time.sleep(1)
    r = client.post(f'/api/v1/generations/{job2}/cancel', headers=KEY)
    print('cancel:', r.status_code, r.json(), flush=True)
    assert r.status_code == 200 and r.json()['cancelled'] is True

    # 7. Eliminar temporales
    r = client.delete(f'/api/v1/generations/{job_id}', headers=KEY)
    print('delete:', r.status_code, r.json(), flush=True)
    assert r.json()['deleted'] is True
    assert client.get(f'/api/v1/generations/{job_id}', headers=KEY).status_code == 404

    # 8. Liberar recursos
    r = client.post('/api/v1/model/unload', headers=KEY)
    print('model/unload:', r.status_code, r.json(), flush=True)

    print('\n=== Integración API v1 OK ===')


if __name__ == '__main__':
    main()
