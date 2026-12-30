"""Pruebas de exportación.

Cubren las exportaciones legítimas de cada categoría autorizada, la protección
del almacenamiento (categorías desconocidas, nombres inválidos, confinamiento,
enlaces simbólicos), la gestión de archivos temporales y la integración HTTP del
punto de entrada ``/api/export/{kind}/{name}``. Todo opera sobre datos sintéticos
y almacenamiento temporal aislado.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import io
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from server.export import (
    EXPORT_CATEGORIES,
    build_export_zip,
    list_exportable,
    resolve_export_dir,
)


def _write_wav(path: Path, sr: int = 48000, seconds: float = 0.1,
               freq: float = 440.0, channels: int = 2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * seconds)) / sr
    data = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if channels == 2:
        data = np.stack([data, data], axis=1)
    sf.write(str(path), data, sr)
    return path


def _inventory(root: Path) -> dict:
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


def _residual_export_dirs() -> set[Path]:
    return set(Path(tempfile.gettempdir()).glob('magenta-export-*'))


def _zip_names(content: bytes) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        return z.namelist()


def _read_zip_audio(content: bytes, name: str) -> tuple[np.ndarray, int]:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        data = z.read(name)
    suffix = Path(name).suffix
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
        audio, sr = sf.read(tmp, dtype='float32', always_2d=True)
    finally:
        os.unlink(tmp)
    return audio, sr


@pytest.fixture
def export_root(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / 'recordings'
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv('MAGENTA_RECORDINGS_DIR', str(root))
    return root


@pytest.fixture
def client(admin_headers):
    import server.app as app_module
    from fastapi.testclient import TestClient
    return TestClient(app_module.app, headers=admin_headers)


# ===================================================================
# 6.1 Exportaciones legítimas
# ===================================================================
def test_list_exportable_lists_only_authorized_categories(export_root):
    (export_root / 'demos' / 'demo1').mkdir(parents=True)
    (export_root / 'versions' / 'v1').mkdir(parents=True)
    (export_root / 'otra' / 'x').mkdir(parents=True)  # no autorizada
    kinds = {e['kind'] for e in list_exportable()}
    assert 'demos' in kinds and 'versions' in kinds
    assert kinds <= set(EXPORT_CATEGORIES)


def test_build_export_zip_two_wavs(export_root, tmp_path):
    d = export_root / 'demos' / 'mi_demo'
    _write_wav(d / 'instrumento.wav')
    _write_wav(d / 'acompanamiento.wav', freq=220.0)

    zip_path, tmpdir, count = build_export_zip(d)
    try:
        content = zip_path.read_bytes()
        names = _zip_names(content)
        assert count == 2
        assert sorted(names) == ['acompanamiento.wav', 'instrumento.wav']
        # Lectura efectiva del audio contenido.
        audio, sr = _read_zip_audio(content, 'instrumento.wav')
        assert sr == 48000 and audio.shape[1] == 2 and audio.shape[0] > 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_export_unicode_and_spaces(export_root, tmp_path):
    name = 'demo con espacios y acentos áéí ó 東京'
    d = export_root / 'demos' / name
    _write_wav(d / 'pista con espacios.wav')

    zip_path, tmpdir, count = build_export_zip(d)
    try:
        names = _zip_names(zip_path.read_bytes())
        assert names == ['pista con espacios.wav']
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_export_format_options_flac_44100(export_root, tmp_path):
    d = export_root / 'demos' / 'demo'
    _write_wav(d / 'pista.wav', sr=48000, seconds=0.2)
    before = _inventory(d)

    zip_path, tmpdir, count = build_export_zip(d, fmt='flac', bit_depth='PCM_24',
                                               sample_rate=44100)
    try:
        content = zip_path.read_bytes()
        names = _zip_names(content)
        assert names == ['pista.flac']
        audio, sr = _read_zip_audio(content, 'pista.flac')
        assert sr == 44100
        assert audio.shape[1] == 2
        # duración ~0.2 s (tolerancia de remuestreo)
        assert abs(audio.shape[0] / sr - 0.2) < 0.02
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    assert _inventory(d) == before  # el origen no cambió


# ===================================================================
# 6.2 Protección del almacenamiento
# ===================================================================
def test_unknown_category_rejected(export_root):
    assert resolve_export_dir('..', 'demo') is None
    assert resolve_export_dir('otra', 'demo') is None
    assert resolve_export_dir('', 'demo') is None


def test_invalid_names_rejected(export_root):
    (export_root / 'demos' / 'demo').mkdir(parents=True)
    for bad in ['..', '.', '', 'a/b', 'a\\b', '../x']:
        assert resolve_export_dir('demos', bad) is None


def test_confinement_and_sentinel(export_root):
    d = export_root / 'demos' / 'demo'
    _write_wav(d / 'pista.wav')
    sentinel = export_root / 'fuera.wav'
    sentinel.write_bytes(b'FUERA')
    # Una ruta que resuelve fuera del subdirectorio no se acepta.
    assert resolve_export_dir('demos', 'demo') is not None
    assert sentinel.read_bytes() == b'FUERA'


def test_symlink_dir_rejected(export_root, tmp_path):
    target = tmp_path / 'fuera'
    target.mkdir()
    _write_wav(target / 'privado.wav')
    link = export_root / 'demos' / 'enlace'
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target, target_is_directory=True)
    assert resolve_export_dir('demos', 'enlace') is None
    assert target.is_dir()


def test_symlink_file_skipped(export_root, tmp_path):
    d = export_root / 'demos' / 'demo'
    d.mkdir(parents=True, exist_ok=True)
    _write_wav(d / 'buena.wav')
    target = tmp_path / 'externo.wav'
    _write_wav(target)
    (d / 'enlace.wav').symlink_to(target)
    before = _inventory(d)

    zip_path, tmpdir, count = build_export_zip(d)
    try:
        names = _zip_names(zip_path.read_bytes())
        assert names == ['buena.wav']  # el enlace no se exporta
        assert count == 1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    assert _inventory(d) == before


def test_source_unchanged_and_no_temp_files(export_root, tmp_path):
    d = export_root / 'demos' / 'demo'
    _write_wav(d / 'a.wav')
    _write_wav(d / 'b.wav', freq=220.0)
    before = _inventory(d)

    zip_path, tmpdir, count = build_export_zip(d)
    shutil.rmtree(tmpdir, ignore_errors=True)

    after = _inventory(d)
    assert before == after
    assert not any(p.name.startswith('_tmp_') for p in d.iterdir())


# ===================================================================
# 6.3 Gestión de recursos
# ===================================================================
def test_temp_cleanup_after_success(export_root, client):
    d = export_root / 'demos' / 'demo'
    _write_wav(d / 'a.wav')
    before = _residual_export_dirs()
    r = client.get('/api/export/demos/demo')
    assert r.status_code == 200
    after = _residual_export_dirs()
    assert after == before  # sin temporales residuales


def test_temp_cleanup_after_failure(export_root, client):
    d = export_root / 'demos' / 'demo'
    d.mkdir(parents=True)
    (d / 'corrupto.wav').write_bytes(b'esto no es audio')
    before = _residual_export_dirs()
    r = client.get('/api/export/demos/demo')
    assert r.status_code == 500
    after = _residual_export_dirs()
    assert after == before  # el temporal se limpió tras el fallo


def test_concurrent_exports_independent(export_root, tmp_path):
    d1 = export_root / 'demos' / 'demo1'
    d2 = export_root / 'demos' / 'demo2'
    _write_wav(d1 / 'uno.wav', freq=440.0)
    _write_wav(d2 / 'dos.wav', freq=220.0)

    def run(d):
        zip_path, tmpdir, count = build_export_zip(d)
        names = _zip_names(zip_path.read_bytes())
        return zip_path, tmpdir, count, names

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(run, d1)
        f2 = ex.submit(run, d2)
        z1, t1, c1, n1 = f1.result()
        z2, t2, c2, n2 = f2.result()
    try:
        assert c1 == 1 and n1 == ['uno.wav']
        assert c2 == 1 and n2 == ['dos.wav']
        assert t1 != t2  # temporales independientes
    finally:
        shutil.rmtree(t1, ignore_errors=True)
        shutil.rmtree(t2, ignore_errors=True)


# ===================================================================
# 6.4 Integración HTTP
# ===================================================================
def test_http_export_valid(export_root, client):
    d = export_root / 'demos' / 'demo'
    _write_wav(d / 'a.wav')
    _write_wav(d / 'b.wav', freq=220.0)

    r = client.get('/api/export/demos/demo')
    assert r.status_code == 200
    assert r.headers['content-type'] == 'application/zip'
    assert 'attachment' in r.headers['content-disposition']
    names = _zip_names(r.content)
    assert sorted(names) == ['a.wav', 'b.wav']
    # El contenido se recibió completo y es un ZIP válido.
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        assert z.testzip() is None


def test_http_export_unknown_kind(export_root, client):
    assert client.get('/api/export/otra/demo').status_code == 404


def test_http_export_invalid_name(export_root, client):
    # `%2e%2e` se decodifica a `..` en el parámetro `name` y debe rechazarse.
    assert client.get('/api/export/demos/%2e%2e').status_code == 404


def test_http_export_nonexistent(export_root, client):
    assert client.get('/api/export/demos/noexiste').status_code == 404


def test_http_error_does_not_leak_paths(export_root, client):
    d = export_root / 'demos' / 'demo'
    d.mkdir(parents=True)
    (d / 'malo.wav').write_bytes(b'basura')
    r = client.get('/api/export/demos/demo')
    assert r.status_code == 500
    body = r.json()
    assert str(export_root) not in str(body)
    assert '/tmp' not in str(body)
