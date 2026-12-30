"""Pruebas de integridad de la duplicación de proyectos.

Verifican que ``ProjectStore.duplicate``:

- Copia correctamente los proyectos legítimos (archivos regulares).
- Garantiza independencia entre original y duplicado.
- Trata con seguridad los enlaces simbólicos internos (no los sigue ni los
  copia, evitando copiar o modificar archivos ajenos al proyecto).
- No deja una copia parcial utilizable ante errores.
- Mantiene compatibilidad con proyectos anteriores.

Todo opera sobre proyectos sintéticos y ``tmp_path``; la integridad se verifica
con inventarios SHA-256.
"""
from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from server.projects import ProjectStore


def _wav_samples(n: int = 480, sr: int = 48000) -> np.ndarray:
    t = np.arange(n) / sr
    data = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    return np.stack([data, data], axis=1)


def _write_wav(path: Path, n: int = 480) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), _wav_samples(n), 48000)
    return path


def _inventory(root: Path) -> dict:
    """Inventario de archivos regulares: ruta relativa -> sha256."""
    inv: dict[str, str] = {}
    if not root.exists():
        return inv
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.is_symlink() or not p.is_file():
                continue
            inv[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return inv


@pytest.fixture
def store(tmp_path: Path) -> ProjectStore:
    return ProjectStore(tmp_path / 'projects')


# ===================================================================
# Duplicación normal e independencia
# ===================================================================
def test_duplicate_normal_preserves_content(store):
    p = store.create('original')
    store.add_original(p['id'], _wav_samples(), 48000)
    store.add_layer(p['id'], _wav_samples(), 'bass', 'prompt bass', 0)

    src_inv = _inventory(store.root / p['id'])
    d = store.duplicate(p['id'])
    assert d is not None and d['id'] != p['id']
    assert d['name'] == 'original (copia)'

    # Mismo contenido (por SHA-256) en el duplicado, salvo project.json.
    dup_inv = {k: v for k, v in _inventory(store.root / d['id']).items()
               if k != 'project.json'}
    src_files = {k: v for k, v in src_inv.items() if k != 'project.json'}
    assert dup_inv == src_files
    assert (store.root / d['id'] / 'original.wav').is_file()


def test_duplicate_independent_from_original(store):
    p = store.create('original')
    store.add_original(p['id'], _wav_samples(), 48000)
    orig_hash = hashlib.sha256(
        (store.root / p['id'] / 'original.wav').read_bytes()).hexdigest()

    d = store.duplicate(p['id'])
    # Modificar el duplicado no debe afectar al original.
    dup_file = store.root / d['id'] / 'original.wav'
    _write_wav(dup_file, n=960)
    assert hashlib.sha256(
        (store.root / p['id'] / 'original.wav').read_bytes()).hexdigest() == orig_hash


# ===================================================================
# Enlaces simbólicos internos
# ===================================================================
def test_duplicate_skips_internal_file_symlink(store, tmp_path):
    p = store.create('con enlace')
    store.add_original(p['id'], _wav_samples(), 48000)

    outside = tmp_path / 'fuera_del_proyecto.wav'
    outside.write_bytes(b'CONTENIDO-EXTERNO-UNICO')
    outside_hash = hashlib.sha256(outside.read_bytes()).hexdigest()

    link = store.root / p['id'] / 'layer_bass_01.wav'
    link.symlink_to(outside)
    # Registrar la capa enlazada en metadatos (proyecto con referencia interna).
    meta = store.get(p['id'])
    meta['layers'].append({'id': 'bass_01', 'file': 'layer_bass_01.wav',
                           'role': 'bass', 'prompt': 'x', 'seed': 0, 'params': {}})
    store._save(p['id'], meta)

    d = store.duplicate(p['id'])
    assert d is not None
    dup_dir = store.root / d['id']

    # El archivo regular se copió; el enlace NO se copió ni se siguió.
    assert (dup_dir / 'original.wav').is_file()
    assert not (dup_dir / 'layer_bass_01.wav').exists()
    assert not (dup_dir / 'layer_bass_01.wav').is_symlink()
    # El duplicado no referencia en metadatos la capa no copiada.
    assert all(l['file'] != 'layer_bass_01.wav' for l in d['layers'])
    # El archivo externo no fue copiado ni modificado.
    assert hashlib.sha256(outside.read_bytes()).hexdigest() == outside_hash
    assert outside.read_bytes() == b'CONTENIDO-EXTERNO-UNICO'
    # El proyecto original conserva su enlace intacto.
    assert (store.root / p['id'] / 'layer_bass_01.wav').is_symlink()


def test_duplicate_skips_internal_directory_symlink(store, tmp_path):
    p = store.create('con dir enlazado')
    store.add_original(p['id'], _wav_samples(), 48000)

    target = tmp_path / 'directorio_externo'
    target.mkdir()
    (target / 'privado.wav').write_bytes(b'PRIVADO')
    (store.root / p['id'] / 'subdir').symlink_to(target, target_is_directory=True)

    d = store.duplicate(p['id'])
    assert d is not None
    dup_dir = store.root / d['id']
    assert (dup_dir / 'original.wav').is_file()
    assert not (dup_dir / 'subdir').exists()
    assert (target / 'privado.wav').read_bytes() == b'PRIVADO'


# ===================================================================
# Ausencia de copias parciales ante errores
# ===================================================================
def test_duplicate_no_partial_copy_on_error(store, monkeypatch):
    p = store.create('original')
    store.add_original(p['id'], _wav_samples(), 48000)
    store.add_layer(p['id'], _wav_samples(), 'bass', 'x', 0)
    src_inv = _inventory(store.root / p['id'])
    ids_before = {m['id'] for m in store.list()}

    real_copy2 = shutil.copy2
    calls = {'n': 0}

    def flaky(src, dst, *a, **k):
        calls['n'] += 1
        if calls['n'] >= 2:
            raise OSError('fallo simulado durante la copia')
        return real_copy2(src, dst, *a, **k)

    monkeypatch.setattr(shutil, 'copy2', flaky)

    with pytest.raises(OSError):
        store.duplicate(p['id'])

    # No queda una copia parcial: la lista no ganó proyectos nuevos.
    assert {m['id'] for m in store.list()} == ids_before
    # El proyecto original permanece íntegro.
    assert _inventory(store.root / p['id']) == src_inv


# ===================================================================
# Compatibilidad con proyectos anteriores
# ===================================================================
def test_duplicate_legacy_project(tmp_path):
    d = tmp_path / 'projects' / 'abcdef12'
    d.mkdir(parents=True)
    legacy = {
        'id': 'abcdef12', 'name': 'legado', 'created': '2026-01-01 00:00:00',
        'favorite': False,
        'layers': [{'id': 'bass_01', 'file': 'layer_bass_01.wav', 'role': 'bass',
                    'prompt': 'bass', 'seed': 0, 'params': {}}],
    }
    (d / 'project.json').write_text(
        __import__('json').dumps(legacy, ensure_ascii=False))
    _write_wav(d / 'layer_bass_01.wav')

    s = ProjectStore(tmp_path / 'projects')
    dup = s.duplicate('abcdef12')
    assert dup is not None and dup['id'] != 'abcdef12'
    assert dup['name'] == 'legado (copia)'
    assert (s.root / dup['id'] / 'layer_bass_01.wav').is_file()
    # El legado sigue intacto.
    assert s.get('abcdef12') == legacy
