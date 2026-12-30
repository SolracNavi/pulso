#!/usr/bin/env python3
"""Lanza las pruebas de navegador de forma reproducible y aislada.

- Siembra una biblioteca musical sintética.
- Arranca una instancia temporal del servidor (``--no-gpu``) en un puerto
  efímero, con credenciales sintéticas y todos los directorios de estado
  redirigidos a un temporal.
- Ejecuta las comprobaciones de Playwright (Chromium headless del sistema).
- Imprime los resultados y una tabla de métricas de descarga.

Requisitos opcionales:
  - Playwright (``pip install playwright``). Si no está instalado, se omite.
  - Chromium en ``/usr/bin/chromium`` (o ``CHROMIUM_PATH``).

Uso:
    .venv/bin/python tests/browser/run_browser_tests.py
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _print_table(result: dict) -> None:
    m = result.get('metricas', {})
    print('\n=== Métricas de descarga de audio ===')
    print(f"  Peticiones HTTP totales:            {m.get('peticiones_http_totales')}")
    print(f"  Peticiones de audio:                {m.get('peticiones_audio_totales')}")
    print(f"  Bytes de audio descargados:         {m.get('bytes_audio_descargados')}")
    print(f"  Recursos antes de reproducir:       {m.get('recursos_antes_de_reproducir')}")
    print(f"  Recursos después de reproducir:     {m.get('recursos_despues_de_reproducir')}")
    print(f"  Archivos pedidos más de una vez:    {m.get('archivos_pedidos_mas_de_una_vez')}")


def main() -> int:
    try:
        import playwright  # noqa: F401
    except ImportError:
        print('OMITIDO: Playwright no está instalado. '
              'Instalá con `pip install playwright` y volvé a ejecutar.')
        return 0

    token = 'token-admin-sintetico-browser'
    st = Path(tempfile.mkdtemp(prefix='magenta-browser-'))
    rec = st / 'rec'
    for d in ('home', 'tmp', 'configs', 'models'):
        (st / d).mkdir(parents=True)

    sys.path.insert(0, str(REPO / 'tests' / 'browser'))
    from seed_audio import seed
    seed(rec)

    port = _free_port()
    env = dict(os.environ)
    env.update({
        'HOME': str(st / 'home'),
        'TMPDIR': str(st / 'tmp'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
        'JAX_PLATFORMS': 'cpu',
        'MAGENTA_AUTH_TOKEN': token,
        'MAGENTA_API_KEYS': 'mg_testkey_browser',
        'MAGENTA_API_KEYS_PATH': str(st / 'configs' / 'api_keys.json'),
        'MAGENTA_RECORDINGS_DIR': str(rec),
        'MAGENTA_AUTH_TOKEN_PATH': str(st / 'auth_token'),
        'MAGENTA_CONFIG_DIR': str(st / 'configs'),
        # Sin pesos: la carga del modelo responde model_not_ready de inmediato.
        'MAGENTA_MODELS_DIR': str(st / 'models'),
    })

    proc = subprocess.Popen(
        [sys.executable, '-m', 'server.app', '--no-gpu',
         '--host', '127.0.0.1', '--port', str(port)],
        cwd=str(REPO), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f'http://127.0.0.1:{port}'
    try:
        for _ in range(150):
            try:
                urllib.request.urlopen(base + '/api/v1/health', timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        else:
            print('ERROR: el servidor temporal no arrancó.')
            return 2

        from check_frontend import (run, run_auth_ux, run_device_cycle,
                                    run_device_panel, run_generation_error_ux,
                                    run_tempo_ux, run_vram_info_ux)
        chromium = os.environ.get('CHROMIUM_PATH', '/usr/bin/chromium')
        result = run(base, token, str(rec), str(st / 'result.json'), chromium)
        ux = run_auth_ux(base, token, str(st / 'auth_ux.json'), chromium)
        dev = run_device_cycle(base, token, str(st / 'device_cycle.json'), chromium)
        panel = run_device_panel(base, token, str(st / 'device_panel.json'), chromium)
        gerr = run_generation_error_ux(base, token, str(st / 'generation_error_ux.json'), chromium)
        vram = run_vram_info_ux(base, token, str(st / 'vram_info_ux.json'), chromium)
        tempo = run_tempo_ux(base, token, str(st / 'tempo_ux.json'), chromium)

        print(json.dumps(result, indent=1, ensure_ascii=False))
        _print_table(result)
        print(json.dumps(ux, indent=1, ensure_ascii=False))
        print(json.dumps(dev, indent=1, ensure_ascii=False))
        print(json.dumps(panel, indent=1, ensure_ascii=False))
        print(json.dumps(gerr, indent=1, ensure_ascii=False))
        print(json.dumps(vram, indent=1, ensure_ascii=False))
        print(json.dumps(tempo, indent=1, ensure_ascii=False))
        return 0 if (result.get('ok') and ux.get('ok') and dev.get('ok')
                     and panel.get('ok') and gerr.get('ok') and vram.get('ok')
                     and tempo.get('ok')) else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(st, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(main())
