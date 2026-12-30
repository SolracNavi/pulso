"""Integridad concurrente de proyectos musicales.

Regresión: varias operaciones simultáneas sobre un
mismo proyecto podían dejar ``project.json`` corrupto y hacer que el proyecto
desapareciera del listado. Estas pruebas verifican, sobre directorios temporales
sintéticos, que:

- El JSON permanece estructuralmente válido tras escrituras concurrentes.
- El proyecto sigue apareciendo en el listado.
- No se pierden actualizaciones independientes (capas, renombrados, favoritos).
- No se generan referencias inconsistentes a archivos.
- Los archivos de audio sintéticos permanecen íntegros.
- Ante un fallo de persistencia se conserva la última versión válida.
- Los proyectos independientes no se bloquean ni se corrompen entre sí.

Todo usa audio sintético y directorios temporales; no se tocan datos reales.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest

import server.projects as projects_module
from server.projects import ProjectStore


def _wav(n: int = 480) -> np.ndarray:
    return np.zeros((n, 2), dtype=np.float32)


@pytest.fixture
def store(tmp_path: Path) -> ProjectStore:
    return ProjectStore(tmp_path / 'projects')


def _run_threads(fns: list) -> list[BaseException]:
    """Ejecuta ``fns`` una por hilo y devuelve las excepciones capturadas."""
    errors: list = []
    barrier = threading.Barrier(len(fns))

    def wrap(fn):
        try:
            barrier.wait()
            fn()
        except BaseException as e:  # noqa: BLE001 - recogido y devuelto
            errors.append(e)

    threads = [threading.Thread(target=wrap, args=(fn,)) for fn in fns]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return errors


# ---------------------------------------------------------------------------
# Escrituras concurrentes sobre un mismo proyecto
# ---------------------------------------------------------------------------
def test_eight_threads_modify_one_project(store):
    p = store.create('original')
    pid = p['id']

    def worker(i):
        store.rename(pid, f'nombre-{i}')
        store.favorite(pid, i % 2 == 0)

    errors = _run_threads([lambda i=i: worker(i) for i in range(8)])
    assert errors == []

    meta = store.get(pid)
    assert meta is not None
    assert meta['name'] in {f'nombre-{i}' for i in range(8)}
    assert isinstance(meta['favorite'], bool)
    # El proyecto sigue apareciendo en el listado y el JSON es válido.
    ids = {m['id'] for m in store.list()}
    assert pid in ids
    raw = (store.root / pid / 'project.json').read_text()
    assert json.loads(raw)['id'] == pid


def test_concurrent_rename_never_corrupts(store):
    p = store.create('a')
    pid = p['id']

    def worker(i):
        for _ in range(50):
            store.rename(pid, f'r{i}')

    errors = _run_threads([lambda i=i: worker(i) for i in range(8)])
    assert errors == []
    assert store.get(pid) is not None
    assert json.loads((store.root / pid / 'project.json').read_text())['id'] == pid
    assert any(m['id'] == pid for m in store.list())


def test_concurrent_independent_fields_both_preserved(store):
    p = store.create('a')
    pid = p['id']
    # Renombrado y favorito en paralelo: campos independientes del mismo objeto.
    errors = _run_threads([
        lambda: store.rename(pid, 'renombrado'),
        lambda: store.favorite(pid, True),
        lambda: store.rename(pid, 'renombrado-2'),
        lambda: store.favorite(pid, False),
    ])
    assert errors == []
    meta = store.get(pid)
    assert meta is not None
    assert meta['name'] in ('renombrado', 'renombrado-2')
    assert meta['favorite'] in (True, False)
    assert json.loads((store.root / pid / 'project.json').read_text()) is not None


def test_concurrent_add_layer_no_collision(store):
    p = store.create('a')
    pid = p['id']
    roles = ['bass', 'drums', 'piano', 'guitar', 'voz', 'bajo', 'percu', 'cuerdas']

    def worker(role):
        store.add_layer(pid, _wav(), role, f'prompt {role}', 0)

    errors = _run_threads([lambda r=r: worker(r) for r in roles])
    assert errors == []

    meta = store.get(pid)
    assert meta is not None
    layers = meta['layers']
    assert len(layers) == len(roles)
    files = [l['file'] for l in layers]
    assert len(set(files)) == len(files), 'colisión de nombres de capa'
    for l in layers:
        assert (store.root / pid / l['file']).is_file()
        assert l['role'] in roles
    # Sin referencias inconsistentes: cada capa apunta a un archivo existente.
    assert all(l['file'] in files for l in layers)


def test_read_during_write_never_partial(store):
    p = store.create('a')
    pid = p['id']
    stop = threading.Event()
    seen_bad: list = []

    def writer():
        i = 0
        while not stop.is_set():
            store.rename(pid, f'w{i}')
            i += 1

    def reader():
        for _ in range(300):
            m = store.get(pid)
            if m is None:
                continue
            if not isinstance(m, dict) or 'id' not in m or m['id'] != pid:
                seen_bad.append(m)

    w = threading.Thread(target=writer)
    w.start()
    try:
        reader()
    finally:
        stop.set()
        w.join()
    assert seen_bad == []
    assert store.get(pid) is not None


def test_simulated_persist_failure_preserves_last_valid(tmp_path, monkeypatch):
    """Ante un fallo en el reemplazo, la última versión válida queda intacta."""
    p = tmp_path / 'project.json'
    p.write_text(json.dumps({'id': 'abcdef12', 'v': 1}))
    real_replace = projects_module.os.replace

    def boom(src, dst):
        raise OSError('fallo simulado de persistencia')

    monkeypatch.setattr(projects_module.os, 'replace', boom)
    with pytest.raises(OSError):
        ProjectStore._atomic_write(p, json.dumps({'id': 'abcdef12', 'v': 2}))

    assert json.loads(p.read_text()) == {'id': 'abcdef12', 'v': 1}
    # Sin temporales residuales.
    assert sorted(x.name for x in p.parent.iterdir()) == ['project.json']


def test_store_methods_write_via_atomic_write(store, monkeypatch):
    """Las operaciones del almacén persisten por la vía atómica (M16).

    Si una mutación reemplaza ``_save`` por una escritura directa (no atómica),
    ``_atomic_write`` deja de invocarse y esta prueba falla: garantiza que los
    métodos públicos no eluden la escritura atómica de ``project.json``.
    """
    p = store.create('x')
    pid = p['id']
    calls: list[str] = []
    real = ProjectStore._atomic_write

    def spy(path: Path, text: str) -> None:
        calls.append(path.name)
        return real(path, text)

    monkeypatch.setattr(ProjectStore, '_atomic_write', staticmethod(spy))
    store.rename(pid, 'renombrado')
    store.favorite(pid, True)
    assert calls == ['project.json', 'project.json']


def test_independent_projects_run_in_parallel(store):
    a = store.create('a')
    b = store.create('b')
    store.add_original(a['id'], _wav(), 48000)
    store.add_original(b['id'], _wav(), 48000)
    a_orig = (store.root / a['id'] / 'original.wav').read_bytes()
    b_orig = (store.root / b['id'] / 'original.wav').read_bytes()

    def work_a():
        for i in range(100):
            store.rename(a['id'], f'a{i}')

    def work_b():
        for i in range(100):
            store.rename(b['id'], f'b{i}')

    errors = _run_threads([work_a, work_b])
    assert errors == []
    assert store.get(a['id']) is not None
    assert store.get(b['id']) is not None
    # Los archivos de audio no se modifican.
    assert (store.root / a['id'] / 'original.wav').read_bytes() == a_orig
    assert (store.root / b['id'] / 'original.wav').read_bytes() == b_orig


def test_legacy_project_compatible_and_concurrent(tmp_path):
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

    errors = _run_threads([
        lambda: s.rename('abcdef12', 'legado-1'),
        lambda: s.favorite('abcdef12', True),
        lambda: s.rename('abcdef12', 'legado-2'),
    ])
    assert errors == []
    meta = s.get('abcdef12')
    assert meta is not None
    assert meta['id'] == 'abcdef12'
    assert meta['layers'][0]['file'] == 'layer_bass_01.wav'
    assert json.loads((d / 'project.json').read_text())['id'] == 'abcdef12'
