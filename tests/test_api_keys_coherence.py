"""Coherencia del almacén de claves de API entre procesos.

Regresión: ``scripts/api-key.py`` y el servidor mantenían
copias independientes del almacén, de modo que una revocación por CLI no surtía
efecto en el servidor activo y una escritura posterior podía reactivar la clave.

Estas pruebas usan **procesos independientes** y almacenes sintéticos temporales
para demostrar que:

- Una revocación confirmada por CLI es observable por un servidor activo.
- Una escritura posterior no restaura claves revocadas.
- Las modificaciones concurrentes (varios procesos) se conservan.
- El almacén permanece íntegro (JSON válido, sin pérdidas de actualizaciones).
- Las credenciales del entorno no se persisten.

Ningún test lee o escribe credenciales reales.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from server.api_keys import ApiKeyStore, _digest

REPO = Path(__file__).resolve().parent.parent


def _proc_env(tmp_path: Path, store_path: Path) -> dict:
    """Entorno limpio y aislado para un subproceso que usa el almacén sintético."""
    env = {
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'HOME': str(tmp_path / 'home'),
        'XDG_STATE_HOME': str(tmp_path / 'xdg-state'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
        'JAX_PLATFORMS': 'cpu',
        'MAGENTA_API_KEYS_PATH': str(store_path),
        'MAGENTA_STATE_DIR': str(tmp_path / 'state'),
        'MAGENTA_CREDENTIALS_DIR': str(tmp_path / 'state' / 'credentials'),
        'MAGENTA_AUTH_TOKEN': 'token-sintetico-a04',
        'MAGENTA_API_KEYS': '',
        'MAGENTA_ADMIN_API_KEY': '',
    }
    for d in ('home', 'xdg-state'):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    return env


def _run(code: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, '-c', code], cwd=str(REPO), env=env,
                          capture_output=True, text=True, timeout=120)


def test_cli_revoke_observed_by_active_server(tmp_path):
    """El servidor activo observa una revocación CLI y no la reactiva al escribir."""
    p = tmp_path / 'creds' / 'api_keys.json'
    env = _proc_env(tmp_path, p)

    server = ApiKeyStore(p)
    created = server.create('clave-servidor')
    key, kid = created['key'], created['key_id']
    assert server.verify(key) is not None

    # La herramienta CLI (proceso independiente) revoca la clave por key_id.
    code = (
        'from server.api_keys import ApiKeyStore\n'
        f's = ApiKeyStore({str(p)!r})\n'
        f'print(s.revoke({kid!r}))\n'
    )
    r = _run(code, env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == 'True'

    # El servidor activo, sin reiniciarse, la observa revocada.
    assert server.verify(key) is None

    # Una escritura posterior del servidor NO restaura la clave revocada.
    created2 = server.create('clave-nueva')
    assert server.verify(key) is None
    assert server.verify(created2['key']) is not None

    # Tras un "reinicio" (instancia nueva), la revocación sigue vigente.
    code2 = (
        'from server.api_keys import ApiKeyStore\n'
        f's = ApiKeyStore({str(p)!r})\n'
        f'print(s.verify({key!r}))\n'
    )
    r2 = _run(code2, env)
    assert r2.returncode == 0, r2.stderr
    assert r2.stdout.strip() == 'None'


def test_eight_processes_create_concurrently(tmp_path):
    """Ocho procesos creando claves sintéticas a la vez: se conservan las 8."""
    p = tmp_path / 'creds' / 'api_keys.json'
    env = _proc_env(tmp_path, p)
    n = 8
    code = (
        'import sys\n'
        'from server.api_keys import ApiKeyStore\n'
        's = ApiKeyStore(sys.argv[1])\n'
        'out = s.create(sys.argv[2])\n'
        'print(out["key_id"])\n'
    )
    procs = [subprocess.Popen(
        [sys.executable, '-c', code, str(p), f'proceso-{i}'],
        cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True) for i in range(n)]
    outs, errs = [], []
    for pr in procs:
        o, e = pr.communicate(timeout=120)
        outs.append(o.strip())
        errs.append(e)

    assert all(pr.returncode == 0 for pr in procs), errs
    assert len(set(outs)) == n, 'se perdieron actualizaciones concurrentes'

    data = json.loads(p.read_text())
    assert data['format'] == 2 and data['algorithm'] == 'sha256'
    assert isinstance(data['keys'], dict)
    assert len(data['keys']) == n


def test_concurrent_create_and_revoke_preserve_both(tmp_path):
    """Creaciones y revocación concurrentes: la revocación persiste y las
    creaciones no se pierden."""
    p = tmp_path / 'creds' / 'api_keys.json'
    env = _proc_env(tmp_path, p)

    server = ApiKeyStore(p)
    victim = server.create('a-revocar')
    vkey, vkid = victim['key'], victim['key_id']

    create_code = (
        'import sys\n'
        'from server.api_keys import ApiKeyStore\n'
        's = ApiKeyStore(sys.argv[1])\n'
        'print(s.create(sys.argv[2])["key_id"])\n'
    )
    revoke_code = (
        'import sys\n'
        'from server.api_keys import ApiKeyStore\n'
        's = ApiKeyStore(sys.argv[1])\n'
        'print(s.revoke(sys.argv[2]))\n'
    )
    procs = [subprocess.Popen(
        [sys.executable, '-c', create_code, str(p), f'paralela-{i}'],
        cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True) for i in range(3)]
    procs.append(subprocess.Popen(
        [sys.executable, '-c', revoke_code, str(p), vkid],
        cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True))

    for pr in procs:
        pr.communicate(timeout=120)
    assert all(pr.returncode == 0 for pr in procs)

    data = json.loads(p.read_text())
    assert isinstance(data['keys'], dict)
    # 1 clave revocada (conservada con active=False) + 3 nuevas = 4 entradas.
    assert len(data['keys']) == 4
    assert data['keys'][_digest(vkey)]['active'] is False
    active = [e for e in data['keys'].values() if e.get('active') is True]
    assert len(active) == 3


def test_env_keys_not_persisted_on_create(tmp_path, monkeypatch):
    """Las credenciales del entorno se diferencian y no se persisten."""
    monkeypatch.setenv('MAGENTA_API_KEYS', 'mg_env_solo_memoria')
    monkeypatch.setenv('MAGENTA_ADMIN_API_KEY', 'mg_admin_solo_memoria')
    p = tmp_path / 'env' / 'keys.json'
    store = ApiKeyStore(p)

    assert store.verify('mg_env_solo_memoria') is not None
    assert store.verify('mg_admin_solo_memoria') is not None

    # Crear una clave persistente no debe arrastrar las del entorno.
    store.create('persistente')
    raw = p.read_text()
    assert _digest('mg_env_solo_memoria') not in raw
    assert _digest('mg_admin_solo_memoria') not in raw

    # Sin la variable de entorno, una instancia nueva ya no las reconoce.
    monkeypatch.delenv('MAGENTA_API_KEYS')
    monkeypatch.delenv('MAGENTA_ADMIN_API_KEY')
    fresh = ApiKeyStore(p)
    assert fresh.verify('mg_env_solo_memoria') is None
    assert fresh.verify('mg_admin_solo_memoria') is None


def test_invalid_structures_rejected_controlled(tmp_path):
    """Estructuras inesperadas se rechazan con error controlado."""
    cases = ['[]', 'null', '"texto"', '{"keys": []}', '{"format": 2, "keys": null}']
    for i, raw in enumerate(cases):
        p = tmp_path / f'bad{i}.json'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(raw)
        store = ApiKeyStore(p)
        assert store.load_error is not None, f'caso no rechazado: {raw}'
        assert store.verify('mg_x') is None
        # El archivo inválido no se reemplaza al intentar escribir.
        try:
            store.create('x')
            replaced = True
        except RuntimeError:
            replaced = False
        assert replaced is False, f'caso sobrescribió el almacén: {raw}'
        assert p.read_text() == raw
