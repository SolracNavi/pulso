"""Pruebas de `ProjectStore` y de las rutas HTTP de proyectos.

Cubren el funcionamiento normal, la integridad del almacenamiento (rechazo de
identificadores inválidos, confinamiento de rutas, enlaces simbólicos) y la
integración HTTP defensiva. Todo opera sobre directorios temporales sintéticos
proporcionados por el aislamiento; no se tocan datos reales.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from server.projects import ProjectStore


def _wav_samples(n: int = 480, sr: int = 48000) -> np.ndarray:
    return np.zeros((n, 2), dtype=np.float32)


def _inventory(root: Path) -> dict:
    """Inventario de archivos: ruta relativa -> (tamaño, sha256).

    No sigue enlaces simbólicos, de modo que no lee nada fuera de `root`.
    """
    inv: dict[str, tuple[int, str]] = {}
    if not root.exists():
        return inv
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.is_symlink():
                continue
            rel = p.relative_to(root).as_posix()
            inv[rel] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
    return inv


@pytest.fixture
def store(tmp_path: Path) -> ProjectStore:
    return ProjectStore(tmp_path / 'projects')


# ===================================================================
# Funcionamiento normal
# ===================================================================
def test_create_project_has_valid_id(store):
    p = store.create('proyecto')
    assert re.fullmatch(r'[0-9a-f]{8}', p['id'])
    assert (store.root / p['id'] / 'project.json').is_file()


def test_list_and_get(store):
    a = store.create('a')
    b = store.create('b')
    ids = {m['id'] for m in store.list()}
    assert {a['id'], b['id']} <= ids
    assert store.get(a['id'])['name'] == 'a'


def test_rename_and_favorite(store):
    p = store.create('orig')
    assert store.rename(p['id'], 'renombrado')['name'] == 'renombrado'
    assert store.favorite(p['id'], True)['favorite'] is True
    assert store.get(p['id'])['favorite'] is True


def test_add_original_and_layer(store):
    p = store.create('con original')
    m = store.add_original(p['id'], _wav_samples(), 48000)
    assert m is not None and 'original' in m
    assert (store.root / p['id'] / 'original.wav').is_file()
    m2 = store.add_layer(p['id'], _wav_samples(), 'bass', 'prompt bass', 0)
    assert len(m2['layers']) == 1
    assert (store.root / p['id'] / m2['layers'][0]['file']).is_file()


def test_duplicate_project(store):
    p = store.create('original')
    store.add_original(p['id'], _wav_samples(), 48000)
    d = store.duplicate(p['id'])
    assert d is not None and d['id'] != p['id']
    assert (store.root / d['id'] / 'original.wav').is_file()
    assert store.get(p['id']) is not None  # el original sigue intacto


def test_delete_legitimate_project_keeps_others(store):
    a = store.create('a')
    b = store.create('b')
    assert store.delete(a['id']) is True
    assert store.get(a['id']) is None
    assert store.get(b['id']) is not None


def test_existing_project_json_compatible(tmp_path):
    d = tmp_path / 'projects' / 'abcdef12'
    d.mkdir(parents=True)
    legacy = {
        'id': 'abcdef12', 'name': 'legado', 'created': '2026-01-01 00:00:00',
        'favorite': False,
        'layers': [{'id': 'bass_01', 'file': 'layer_bass_01.wav', 'role': 'bass',
                    'prompt': 'bass', 'seed': 0, 'params': {}}],
    }
    (d / 'project.json').write_text(json.dumps(legacy))
    s = ProjectStore(tmp_path / 'projects')
    assert s.get('abcdef12') == legacy
    assert s.rename('abcdef12', 'renamed')['name'] == 'renamed'
    assert s.list()[0]['id'] == 'abcdef12'


# ===================================================================
# Integridad del almacenamiento
# ===================================================================
def test_reject_invalid_ids_delete(store, tmp_path):
    sentinel = tmp_path / 'sentinel.txt'
    sentinel.write_text('intacto')
    for bad in ['..', '.', '../x', '', 'abcd123', 'ABCD1234', 'abcd12345', 'zzzzzzzz', None]:
        assert store.delete(bad) is False
    assert sentinel.read_text() == 'intacto'


def test_reject_invalid_ids_mutations_leave_no_trace(store):
    for bad in ['..', '.', '../x', '', 'ABCD1234']:
        assert store.get(bad) is None
        assert store.rename(bad, 'x') is None
        assert store.duplicate(bad) is None
        assert store.add_original(bad, _wav_samples(), 48000) is None
        assert store.add_layer(bad, _wav_samples(), 'bass', 'x', 0) is None
        assert store.file_path(bad, 'original.wav') is None
    assert sorted(p.name for p in store.root.iterdir()) == []


def test_root_directory_protected(store):
    parent = store.root.parent
    sentinel = parent / 'grabacion_valiosa.wav'
    sentinel.write_bytes(b'VALIOSA')
    assert store.delete('..') is False
    assert sentinel.read_bytes() == b'VALIOSA'


def test_projects_independent(store):
    a = store.create('a')
    b = store.create('b')
    store.add_original(a['id'], _wav_samples(), 48000)
    inv_before = _inventory(store.root / b['id'])
    assert store.delete(a['id']) is True
    assert not (store.root / a['id']).exists()
    assert _inventory(store.root / b['id']) == inv_before


def test_symlink_project_rejected(store, tmp_path):
    target = tmp_path / 'outside'
    target.mkdir()
    link = store.root / 'abcdef12'
    link.symlink_to(target, target_is_directory=True)
    assert store.get('abcdef12') is None
    assert store.delete('abcdef12') is False
    assert store.list() == []
    assert target.is_dir()  # el destino no fue tocado


def test_file_path_confined(store):
    p = store.create('p')
    store.add_original(p['id'], _wav_samples(), 48000)
    fp = store.file_path(p['id'], 'original.wav')
    assert fp is not None and fp.is_file()
    for bad in ['../x', '..', '', '.', 'a/b', 'a\\b']:
        assert store.file_path(p['id'], bad) is None
    assert store.file_path('..', 'original.wav') is None


def test_add_layer_role_neutralized(store):
    p = store.create('p')
    m = store.add_layer(p['id'], _wav_samples(), '../evil', 'x', 0)
    assert m is not None
    fname = m['layers'][0]['file']
    assert '/' not in fname and '\\' not in fname and '..' not in fname
    assert (store.root / p['id'] / fname).is_file()
    assert m['layers'][0]['role'] == '../evil'  # el rol original se conserva en metadatos


def test_integrity_inventory_unchanged_after_rejected_operations(store):
    a = store.create('a')
    b = store.create('b')
    store.add_original(a['id'], _wav_samples(), 48000)
    store.add_original(b['id'], _wav_samples(), 48000)
    store.add_layer(a['id'], _wav_samples(), 'bass', 'x', 0)
    store.add_layer(b['id'], _wav_samples(), 'drums', 'y', 0)
    parent = store.root.parent
    sentinel = parent / 'centinela_externo.wav'
    sentinel.write_bytes(b'CENTINELA')
    before = _inventory(parent)

    # Operaciones que deben rechazarse sin efectos.
    for bad in ['..', '.', '../x', '', 'ABCD1234']:
        store.delete(bad)
        store.get(bad)
        store.add_original(bad, _wav_samples(), 48000)
        store.add_layer(bad, _wav_samples(), 'bass', 'x', 0)
        store.file_path(bad, 'original.wav')
    store.file_path(a['id'], '../sentinel.txt')

    assert _inventory(parent) == before
    assert sentinel.read_bytes() == b'CENTINELA'


# ===================================================================
# Integración HTTP
# ===================================================================
@pytest.fixture
def http_env(tmp_path: Path, monkeypatch, admin_headers):
    import server.app as app_module
    from fastapi.testclient import TestClient
    s = ProjectStore(tmp_path / 'projects')
    monkeypatch.setattr(app_module, 'project_store', s)
    return TestClient(app_module.app, headers=admin_headers), s


def test_http_create_list_get(http_env):
    client, store = http_env
    r = client.post('/api/projects', json={'name': 'proyecto'})
    assert r.status_code == 200
    pid = r.json()['id']
    assert re.fullmatch(r'[0-9a-f]{8}', pid)
    assert client.get('/api/projects').status_code == 200
    assert client.get(f'/api/projects/{pid}').status_code == 200


def test_http_delete_traversal_rejected(http_env):
    client, store = http_env
    sentinel = store.root.parent / 'grabacion_valiosa.wav'
    sentinel.write_bytes(b'VALIOSA')
    p = store.create('proyecto')

    r = client.delete('/api/projects/%2e%2e')
    assert r.status_code == 404
    assert sentinel.read_bytes() == b'VALIOSA'
    assert store.get(p['id']) is not None


def test_http_invalid_ids_rejected_controlled(http_env):
    client, store = http_env
    assert client.get('/api/projects/%2e%2e').status_code == 404
    assert client.delete('/api/projects/XYZ').status_code == 404
    assert client.get('/api/projects/ABCD1234').status_code == 404
    assert client.post('/api/projects/%2e%2e/original').status_code in (404, 422)
    assert store.list() == []


def test_http_delete_nonexistent_valid_id(http_env):
    client, store = http_env
    r = client.delete('/api/projects/abcdef12')
    assert r.status_code == 200
    assert r.json() == {'deleted': False}


def test_http_add_original_and_serve_file(http_env):
    client, store = http_env
    pid = client.post('/api/projects', json={'name': 'p'}).json()['id']

    buf = io.BytesIO()
    sf.write(buf, _wav_samples(), 48000, format='WAV')
    buf.seek(0)
    r = client.post(f'/api/projects/{pid}/original',
                    files={'file': ('t.wav', buf, 'audio/wav')})
    assert r.status_code == 200
    assert (store.root / pid / 'original.wav').is_file()

    assert client.get(f'/api/projects/{pid}/files/original.wav').status_code == 200
    assert client.get(f'/api/projects/{pid}/files/inexistente.wav').status_code == 404


def test_http_layers_rejects_invalid_project(http_env):
    client, store = http_env
    assert client.post('/api/projects/%2e%2e/layers', data={'role': 'bass'}).status_code == 404
