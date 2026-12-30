#!/usr/bin/env python3
"""Cliente Python de ejemplo para la API pública de Pulso (v1).

Demuestra el flujo completo: análisis → generación asíncrona → consulta de
progreso → descarga de audio/metadatos → limpieza. No depende de nada más que la
biblioteca estándar + `requests` (opcional; usa `urllib` si `requests` no está).

Uso:
    python examples/api_client.py http://<host>:7860 mg_<clave> referencia.wav \
        --prompt bass --role bass --variations 2

También se puede importar `MagentaClient` desde otra aplicación.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

try:
    import requests
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False


class MagentaClient:
    """Cliente genérico de la API v1 de Pulso."""

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip('/') + '/api/v1'
        self.api_key = api_key

    def _headers(self) -> dict:
        return {'X-API-Key': self.api_key}

    # ------------------------------------------------------------- básico
    def health(self) -> dict:
        return self._get('/health', auth=False)

    def capabilities(self) -> dict:
        return self._get('/capabilities', auth=False)

    def parameters(self) -> dict:
        return self._get('/parameters', auth=False)

    def profiles(self) -> dict:
        return self._get('/profiles', auth=False)

    def load_model(self) -> dict:
        return self._post('/model/load')

    def unload_model(self) -> dict:
        return self._post('/model/unload')

    # ------------------------------------------------------------- análisis
    def analyze(self, wav_path: str | Path) -> dict:
        with open(wav_path, 'rb') as f:
            return self._post('/analyze', files={'file': (Path(wav_path).name, f, 'audio/wav')})

    # ---------------------------------------------------------- generación
    def generate(self, wav_path: str | Path, **params) -> str:
        """Crea un trabajo. Devuelve el id. `params` son los campos del spec."""
        data = {k: v for k, v in params.items() if v is not None}
        with open(wav_path, 'rb') as f:
            r = self._post('/generations', data=data,
                           files={'file': (Path(wav_path).name, f, 'audio/wav')})
        return r['id']

    def progress(self, job_id: str) -> dict:
        return self._get(f'/generations/{job_id}/progress')

    def status(self, job_id: str) -> dict:
        return self._get(f'/generations/{job_id}')

    def metadata(self, job_id: str) -> dict:
        return self._get(f'/generations/{job_id}/metadata')

    def cancel(self, job_id: str) -> dict:
        return self._post(f'/generations/{job_id}/cancel')

    def delete(self, job_id: str) -> dict:
        return self._request('DELETE', f'/generations/{job_id}')

    def download_audio(self, job_id: str, out_path: str | Path, variation: int = 0,
                       ext: str = 'wav') -> Path:
        out = Path(out_path)
        r = self._request_raw('GET', f'/generations/{job_id}/audio',
                              params={'variation': variation})
        if r.status_code != 200:
            raise RuntimeError(f'download error: {r.status_code} {r.text}')
        out = out if out.suffix else out.with_suffix('.' + ext)
        out.write_bytes(r.content)
        return out

    def wait_done(self, job_id: str, poll_sec: float = 2.0, timeout_sec: float = 3600.0):
        """Espera a que el trabajo termine. Devuelve el resumen final."""
        t0 = time.time()
        while time.time() - t0 < timeout_sec:
            s = self.status(job_id)
            if s['status'] in ('done', 'error', 'cancelled'):
                return s
            time.sleep(poll_sec)
        raise TimeoutError(f'trabajo {job_id} no terminó en {timeout_sec}s')

    # ------------------------------------------------------------- HTTP
    def _get(self, path, auth=True, **kw):
        return self._request('GET', path, auth=auth, **kw).json()

    def _post(self, path, auth=True, **kw):
        return self._request('POST', path, auth=auth, **kw).json()

    def _request(self, method, path, auth=True, **kw):
        r = self._request_raw(method, path, auth=auth, **kw)
        if r.status_code >= 400:
            raise RuntimeError(f'{method} {path}: {r.status_code} {r.text}')
        return r

    def _request_raw(self, method, path, auth=True, **kw):
        if _HAS_REQUESTS:
            headers = self._headers() if auth else {}
            return requests.request(method, self.base_url + path, headers=headers, **kw)
        import urllib.request
        req = urllib.request.Request(self.base_url + path, method=method)
        if auth:
            req.add_header('X-API-Key', self.api_key)
        return _UrllibResponse(req)


class _UrllibResponse:
    def __init__(self, req):
        import urllib.request, urllib.error
        try:
            self._resp = urllib.request.urlopen(req)
            self.status_code = 200
            self.content = self._resp.read()
        except urllib.error.HTTPError as e:
            self.status_code = e.code
            self.content = e.read()

    def json(self):
        return json.loads(self.content.decode())

    @property
    def text(self):
        return self.content.decode()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('base_url')
    ap.add_argument('api_key')
    ap.add_argument('wav')
    ap.add_argument('--prompt', default='bass')
    ap.add_argument('--role', default='bass')
    ap.add_argument('--variations', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--temperature', type=float, default=None)
    ap.add_argument('--top_k', type=int, default=None)
    ap.add_argument('--pre-roll-sec', dest='pre_roll_sec', type=float, default=3.0)
    ap.add_argument('--out', default='acompanamiento.wav')
    args = ap.parse_args()

    c = MagentaClient(args.base_url, args.api_key)
    print('health:', c.health())

    job_id = c.generate(args.wav, prompt=args.prompt, role=args.role,
                        variations=args.variations, seed=args.seed,
                        temperature=args.temperature, top_k=args.top_k,
                        pre_roll_sec=args.pre_roll_sec)
    print('trabajo:', job_id)
    final = c.wait_done(job_id)
    print('estado final:', final['status'], '| error:', final.get('error'))
    if final['status'] == 'done':
        for v in final['variations']:
            out = c.download_audio(job_id, f'acompanamiento_{v["index"]:02d}.wav', v['index'])
            print('descargado:', out, f'({v["duration_sec"]}s)')
        print('metadatos:', json.dumps(c.metadata(job_id), indent=2)[:400])


if __name__ == '__main__':
    main()
