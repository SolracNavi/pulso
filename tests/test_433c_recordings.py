"""Integridad de grabaciones.

Dos finalizaciones en el mismo segundo (reloj idéntico) reservan directorios
únicos de forma atómica, sin sobrescribir contenido; los nombres históricos se
conservan (``YYYYMMDD_HHMMSS`` y sufijo ``_N`` para los siguientes).
El listado de grabaciones excluye ``projects`` y las carpetas internas sin
ocultar grabaciones legítimas.
"""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import pytest

import server.recording as recording


def _signal(value: float, n: int = 4800) -> np.ndarray:
    arr = np.zeros((n, 2), dtype=np.float32)
    arr[:, 0] = value
    arr[:, 1] = value / 2.0
    return arr


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_record_session_reserves_unique_dirs_same_second(monkeypatch, tmp_path):
    """Reloj idéntico + dos señales distintas -> dos directorios sin pisarse."""
    monkeypatch.setattr(recording, 'RECORDINGS_DIR', tmp_path)
    fixed_ts = '20260101_120000'
    monkeypatch.setattr(recording.time, 'strftime', lambda fmt: fixed_ts)

    a = _signal(0.25)
    b = _signal(0.75)
    d1 = recording.record_session(a, a, {'señal': 'a'})
    d2 = recording.record_session(b, b, {'señal': 'b'})

    assert d1.name == fixed_ts
    assert d2.name == f'{fixed_ts}_2'
    assert d1 != d2

    # Contenido distinto (dos señales), sin sobrescritura entre directorios.
    assert _sha256(d1 / 'instrumento.wav') != _sha256(d2 / 'instrumento.wav')
    assert (d1 / 'instrumento.wav').is_file()
    assert (d2 / 'instrumento.wav').is_file()
    # Metadatos independientes.
    assert json.loads((d1 / 'metadata.json').read_text())['señal'] == 'a'
    assert json.loads((d2 / 'metadata.json').read_text())['señal'] == 'b'


def test_record_session_concurrent_same_second(tmp_path, monkeypatch):
    """Escrituras concurrentes (dos hilos) con reloj idéntico no se pisan."""
    monkeypatch.setattr(recording, 'RECORDINGS_DIR', tmp_path)
    monkeypatch.setattr(recording.time, 'strftime', lambda fmt: '20260101_130000')

    results: list[Path] = []
    lock = threading.Lock()

    def write(value: float):
        d = recording.record_session(_signal(value), _signal(value), {'v': value})
        with lock:
            results.append(d)

    threads = [threading.Thread(target=write, args=(v,)) for v in (0.1, 0.9)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)

    assert len(results) == 2
    assert len({d.name for d in results}) == 2  # dos directorios únicos
    hashes = {_sha256(d / 'acompanamiento.wav') for d in results}
    assert len(hashes) == 2  # contenido distinto, sin sobrescritura


def test_list_recordings_excludes_internal_dirs(tmp_path, monkeypatch):
    """Projects y carpetas internas no aparecen; las grabaciones sí."""
    monkeypatch.setattr(recording, 'RECORDINGS_DIR', tmp_path)

    # Carpetas internas (no son grabaciones).
    for name in ('projects', 'versions', 'api_v1', 'demo', 'demos', 'demos_corregidas'):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'x.json').write_text('{}')

    # Grabaciones legítimas (base y con sufijo).
    rec1 = tmp_path / '20240101_120000'
    rec1.mkdir()
    (rec1 / 'metadata.json').write_text(json.dumps({'fecha': '20240101_120000'}))
    rec2 = tmp_path / '20240101_120000_2'
    rec2.mkdir()
    (rec2 / 'metadata.json').write_text(json.dumps({'fecha': '20240101_120000'}))

    listed = recording.list_recordings()
    names = {r['dir'] for r in listed}
    assert names == {'20240101_120000', '20240101_120000_2'}
    # Ninguna carpeta interna se cuela como grabación.
    assert not names.intersection({'projects', 'versions', 'api_v1', 'demo',
                                   'demos', 'demos_corregidas'})


def test_list_recordings_empty_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(recording, 'RECORDINGS_DIR', tmp_path / 'no-existe')
    assert recording.list_recordings() == []
