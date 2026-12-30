"""Pruebas del gestor de modelos.

Herméticas: usan archivos sintéticos pequeños y un servidor HTTP local. No
requieren red externa, GPU ni descargar modelos reales. Ningún test modifica
recursos productivos: todo se redirige a directorios temporales mediante
``MAGENTA_MODELS_DIR`` / ``MAGENTA_MODELS_MANIFEST`` / ``MAGENTA_MODELS_CONFIG_PATH``
(ver ``tests/conftest.py``).
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import model_management.cli as mcli
import model_management.download as mdown
import model_management.lock as mlock
import model_management.manifest as mman
import model_management.paths as mpaths
import model_management.verify as mverify

ROOT = Path(__file__).resolve().parent.parent
MODELS_SH = ROOT / "scripts" / "models.sh"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safetensors_bytes(n: int) -> bytes:
    """Archivo sintético con cabecera safetensors válida (JSON vacío)."""
    header = b"{}"
    return struct.pack("<Q", len(header)) + header + b"s" * n


def tflite_bytes(n: int) -> bytes:
    """Archivo sintético con magia TFLite (bytes 4..8)."""
    return b"\x00\x00\x00\x00TFL3" + b"t" * n


def make_resource(resource_id="mrt3_base.checkpoint",
                  path="checkpoints/model.safetensors",
                  fmt="safetensors", role="required",
                  data: bytes | None = None) -> mman.Resource:
    data = data if data is not None else safetensors_bytes(64)
    return mman.Resource(
        id=resource_id, model="mrt3_base", description="",
        path=path, filename=Path(path).name,
        size_bytes=len(data), sha256=sha256_bytes(data),
        hash_source="test", format=fmt, role=role, depends_on=()
    )


def manifest_toml(repository="https://example.invalid/mrt3",
                  revision="test-1.0.0",
                  resources=()) -> str:
    """Genera un manifiesto TOML sintético válido."""
    lines = [
        '[manifest]\nschema_version = 1',
        '',
        '[[models]]',
        'id = "mrt3_base"',
        'name = "Test model"',
        'description = ""',
        'provider = "Test"',
        f'repository = "{repository}"',
        f'revision = "{revision}"',
        'revision_commit = "0123456789abcdef0123456789abcdef01234567"',
        'engine_compat = "test"',
        'license = "CC-BY-4.0"',
        'license_url = "https://example.invalid/license"',
        'license_note = ""',
        'auth = "public"',
        'auth_note = ""',
        'license_requires_acceptance = false',
    ]
    for r in resources:
        deps = ", ".join(f'"{d}"' for d in r.depends_on)
        lines += [
            '',
            '[[resources]]',
            f'id = "{r.id}"',
            f'model = "{r.model}"',
            f'description = ""',
            f'path = "{r.path}"',
            f'filename = "{r.filename}"',
            f'size_bytes = {r.size_bytes}',
            f'sha256 = "{r.sha256}"',
            f'hash_source = "test"',
            f'format = "{r.format}"',
            f'role = "{r.role}"',
            f'depends_on = [{deps}]',
        ]
    return "\n".join(lines) + "\n"


def write_manifest(tmp_path: Path, repository="https://example.invalid/mrt3",
                   resources=(), revision="test-1.0.0") -> Path:
    p = tmp_path / "models-manifest.toml"
    p.write_text(manifest_toml(repository, revision, resources), encoding="utf-8")
    return p


class TestServer:
    """Servidor HTTP local para pruebas de descarga.

    ``files`` mapea la ruta solicitada (p. ej. ``/resolve/test-1.0.0/...``) a
    bytes. Admite Range (para reanudación) y puede simular errores/HTML.
    """

    __test__ = False

    def __init__(self, files: dict[str, bytes], *, range_support=True,
                 status=None, body=b"", delay=0.0):
        self.files = files
        self.range_support = range_support
        self.status = status
        self.body = body
        self.delay = delay
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if server.delay:
                    time.sleep(server.delay)
                name = self.path
                if server.status is not None:
                    body = server.body
                    self.send_response(server.status)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    if body:
                        self.wfile.write(body)
                    return
                data = server.files.get(name)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                rng = self.headers.get("Range", "")
                if rng and server.range_support and rng.startswith("bytes="):
                    start = int(rng[len("bytes="):].split("-")[0])
                    chunk = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range",
                                     f"bytes {start}-{len(data)-1}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                elif rng and not server.range_support:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(data)}")
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"


def resolve_url(server: TestServer, resource: mman.Resource, rev="test-1.0.0") -> str:
    return f"{server.base}/resolve/{rev}/{resource.path}"


@pytest.fixture
def env_models(monkeypatch, tmp_path):
    """Aísla el almacenamiento y la configuración persistente en un temporal."""
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "config" / "models.toml"))
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(tmp_path / "manifest.toml"))
    return tmp_path


# ---------------------------------------------------------------------------
# Manifiesto
# ---------------------------------------------------------------------------

def test_default_manifest_is_valid_and_immutable():
    mf = mman.load_manifest(mman.DEFAULT_MANIFEST)
    assert "mrt3_base" in mf.model_ids
    model = mf.model("mrt3_base")
    assert model.revision == "mrt3-3.0.0"
    assert model.license == "CC-BY-4.0"
    resources = mf.resources_for("mrt3_base")
    assert len(resources) == 10
    for r in resources:
        assert r.size_bytes > 0
        assert len(r.sha256) == 64
        assert r.sha256 == r.sha256.lower()
    # Ningún recurso usa revisión móvil.
    assert model.revision.lower() not in {"main", "master", "latest", "head"}
    # URL de descarga inmutable.
    url = mf.resolve_url(resources[0])
    assert "mrt3-3.0.0" in url and "main" not in url


def test_manifest_incomplete_missing_field(tmp_path):
    p = tmp_path / "m.toml"
    p.write_text("[manifest]\nschema_version = 1\n[[models]]\nid = 'x'\n", encoding="utf-8")
    with pytest.raises(mman.ManifestError):
        mman.load_manifest(p)


def test_manifest_mutable_revision_rejected(tmp_path):
    p = write_manifest(tmp_path, revision="main",
                       resources=[make_resource()])
    with pytest.raises(mman.ManifestError) as exc:
        mman.load_manifest(p)
    assert "móvil" in str(exc.value) or "main" in str(exc.value)


def test_manifest_wrong_hash_rejected(tmp_path):
    r = make_resource()
    lines = manifest_toml(resources=[r]).replace(
        f'sha256 = "{r.sha256}"', 'sha256 = "abcd"')
    p = tmp_path / "m.toml"
    p.write_text(lines, encoding="utf-8")
    with pytest.raises(mman.ManifestError):
        mman.load_manifest(p)


def test_manifest_wrong_size_rejected(tmp_path):
    r = make_resource()
    lines = manifest_toml(resources=[r]).replace(
        f"size_bytes = {r.size_bytes}", "size_bytes = 0")
    p = tmp_path / "m.toml"
    p.write_text(lines, encoding="utf-8")
    with pytest.raises(mman.ManifestError):
        mman.load_manifest(p)


# ---------------------------------------------------------------------------
# Verificación
# ---------------------------------------------------------------------------

def test_verify_correct_file(tmp_path):
    data = safetensors_bytes(128)
    r = make_resource(data=data)
    f = tmp_path / "m.safetensors"
    f.write_bytes(data)
    st = mverify.verify_resource(r, f)
    assert st["status"] == mverify.VERIFIED


def test_verify_truncated_file(tmp_path):
    r = make_resource(data=safetensors_bytes(128))
    f = tmp_path / "m.safetensors"
    f.write_bytes(safetensors_bytes(64))
    assert mverify.verify_resource(r, f)["status"] == mverify.INCOMPLETE


def test_verify_corrupt_hash(tmp_path):
    r = make_resource(data=safetensors_bytes(128))
    f = tmp_path / "m.safetensors"
    # Mismo tamaño, contenido distinto (hash incorrecto).
    f.write_bytes(b"x" * r.size_bytes)
    st = mverify.verify_resource(r, f)
    assert st["status"] == mverify.CORRUPT


def test_verify_incompatible_size(tmp_path):
    r = make_resource(data=safetensors_bytes(128))
    f = tmp_path / "m.safetensors"
    f.write_bytes(safetensors_bytes(1024))
    assert mverify.verify_resource(r, f)["status"] == mverify.INCOMPATIBLE


def test_verify_tflite_format(tmp_path):
    data = tflite_bytes(64)
    r = make_resource(path="r/x.tflite", fmt="tflite", data=data)
    f = tmp_path / "x.tflite"
    f.write_bytes(data)
    assert mverify.verify_resource(r, f)["status"] == mverify.VERIFIED


def test_verify_partial_file(tmp_path):
    r = make_resource(data=safetensors_bytes(128))
    f = tmp_path / "m.safetensors"
    f.write_bytes(b"partial")
    # un .part marca descarga incompleta aunque el final exista
    (tmp_path / "m.safetensors.part").write_bytes(b"partial")
    assert mverify.verify_resource(r, f)["status"] == mverify.INCOMPLETE


# ---------------------------------------------------------------------------
# Descarga (servidor local)
# ---------------------------------------------------------------------------

def test_download_success(tmp_path, monkeypatch):
    data = safetensors_bytes(256)
    r = make_resource(data=data)
    files = {f"/resolve/test-1.0.0/{r.path}": data}
    with TestServer(files) as srv:
        dest = tmp_path / "out" / r.path
        res = mdown.download_resource(r, resolve_url(srv, r), dest,
                                      show_progress=False)
        assert res["status"] == "downloaded"
        assert mverify.verify_resource(r, dest)["status"] == mverify.VERIFIED


def test_download_resume(tmp_path):
    data = safetensors_bytes(4096)
    r = make_resource(data=data)
    files = {f"/resolve/test-1.0.0/{r.path}": data}
    with TestServer(files) as srv:
        dest = tmp_path / "out" / r.path
        part = mverify.partial_path(dest)
        part.parent.mkdir(parents=True)
        # Simular descarga interrumpida a la mitad.
        part.write_bytes(data[: len(data) // 2])
        res = mdown.download_resource(r, resolve_url(srv, r), dest,
                                      show_progress=False)
        assert res["status"] == "downloaded"
        assert mverify.verify_resource(r, dest)["status"] == mverify.VERIFIED
        assert not part.exists()


def test_download_no_range_server_restarts(tmp_path):
    data = safetensors_bytes(2048)
    r = make_resource(data=data)
    files = {f"/resolve/test-1.0.0/{r.path}": data}
    with TestServer(files, range_support=False) as srv:
        dest = tmp_path / "out" / r.path
        part = mverify.partial_path(dest)
        part.parent.mkdir(parents=True)
        part.write_bytes(data[:16])  # parcial que no se puede reanudar
        res = mdown.download_resource(r, resolve_url(srv, r), dest,
                                      show_progress=False, retries=2)
        assert res["status"] == "downloaded"
        assert mverify.verify_resource(r, dest)["status"] == mverify.VERIFIED


def test_download_http_error(tmp_path):
    r = make_resource()
    with TestServer({}, status=404, body=b"not found") as srv:
        dest = tmp_path / "out" / r.path
        with pytest.raises(mdown.DownloadError):
            mdown.download_resource(r, resolve_url(srv, r), dest,
                                    show_progress=False, retries=1)


def test_download_auth_required(tmp_path):
    r = make_resource()
    with TestServer({}, status=401, body=b"unauthorized") as srv:
        dest = tmp_path / "out" / r.path
        with pytest.raises(mdown.DownloadError):
            mdown.download_resource(r, resolve_url(srv, r), dest,
                                    show_progress=False, retries=1)


def test_download_html_response_rejected(tmp_path):
    data = safetensors_bytes(256)
    r = make_resource(data=data)
    html = b"<!doctype html><html>not a model</html>"
    with TestServer({}, status=200, body=html) as srv:
        dest = tmp_path / "out" / r.path
        with pytest.raises(mdown.DownloadError):
            mdown.download_resource(r, resolve_url(srv, r), dest,
                                    show_progress=False, retries=1)
        # No se activó ningún archivo final.
        assert not dest.exists()


def test_download_dry_run_no_side_effects(tmp_path):
    r = make_resource()
    dest = tmp_path / "out" / r.path
    res = mdown.download_resource(r, "http://127.0.0.1:1/x", dest,
                                  dry_run=True, show_progress=False)
    assert res["status"] == "dry_run"
    assert not dest.exists()
    assert not dest.parent.exists()
    assert not mlock.lock_path_for(dest).exists()


def test_download_reuse_existing_verified(tmp_path):
    data = safetensors_bytes(128)
    r = make_resource(data=data)
    dest = tmp_path / "out" / r.path
    dest.parent.mkdir(parents=True)
    dest.write_bytes(data)
    # Sin servidor: no debe intentar descargar porque ya está verificado.
    res = mdown.download_resource(r, "http://127.0.0.1:1/x", dest,
                                  show_progress=False)
    assert res["status"] == "already_verified"


def test_download_no_downloader(monkeypatch, tmp_path):
    r = make_resource()
    dest = tmp_path / "out" / r.path
    monkeypatch.setattr(mdown, "_which", lambda name: None)
    with pytest.raises(mdown.DownloadError):
        mdown.download_resource(r, "http://127.0.0.1:1/x", dest,
                                show_progress=False)


# ---------------------------------------------------------------------------
# Concurrencia / lock
# ---------------------------------------------------------------------------

def test_lock_mutual_exclusion(tmp_path):
    dest = tmp_path / "m.safetensors"
    acquired = []

    def worker(name):
        with mlock.resource_lock(dest, timeout=2):
            acquired.append(name)
            time.sleep(0.15)

    t1 = threading.Thread(target=worker, args=("a",))
    t2 = threading.Thread(target=worker, args=("b",))
    t1.start()
    time.sleep(0.05)
    t2.start()
    t1.join()
    t2.join()
    assert acquired == ["a", "b"]


def test_lock_timeout(tmp_path):
    dest = tmp_path / "m.safetensors"
    with mlock.resource_lock(dest):
        with pytest.raises(TimeoutError):
            with mlock.resource_lock(dest, timeout=0.05):
                pass


def test_lock_released_after_exception(tmp_path):
    dest = tmp_path / "m.safetensors"
    with pytest.raises(RuntimeError):
        with mlock.resource_lock(dest):
            raise RuntimeError("boom")
    # El lock debe estar libre tras la excepción.
    with mlock.resource_lock(dest, timeout=0.2):
        pass


def test_concurrent_download_same_file(tmp_path):
    data = safetensors_bytes(2048)
    r = make_resource(data=data)
    files = {f"/resolve/test-1.0.0/{r.path}": data}
    results = []
    with TestServer(files, delay=0.05) as srv:
        dest = tmp_path / "out" / r.path

        def run():
            results.append(mdown.download_resource(
                r, resolve_url(srv, r), dest, show_progress=False))

        threads = [threading.Thread(target=run) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert all(x["status"] in ("downloaded", "already_verified") for x in results)
    assert mverify.verify_resource(r, dest)["status"] == mverify.VERIFIED


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _run_cli(argv, monkeypatch, tmp_path):
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "config" / "models.toml"))
    manifest = write_manifest(tmp_path, resources=[make_resource()])
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(manifest))
    return mcli.main(argv)


def test_cli_list_json(monkeypatch, tmp_path, capsys):
    code = _run_cli(["--json", "list"], monkeypatch, tmp_path)
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["models"][0]["id"] == "mrt3_base"
    assert out["models"][0]["resources"][0]["status"] == "missing"


def test_cli_info_unknown_model(monkeypatch, tmp_path, capsys):
    code = _run_cli(["info", "nope"], monkeypatch, tmp_path)
    assert code == 2


def test_cli_offline_download_rejected(monkeypatch, tmp_path, capsys):
    code = _run_cli(["--offline", "download", "mrt3_base"], monkeypatch, tmp_path)
    assert code == 2
    assert "offline" in capsys.readouterr().err


def test_cli_plan_insufficient_space(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(tmp_path / "models"))
    manifest = write_manifest(tmp_path, resources=[make_resource(data=safetensors_bytes(1024))])
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(manifest))
    monkeypatch.setattr(mcli, "_disk_free", lambda path: 0)
    code = mcli.main(["--json", "plan", "mrt3_base"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["sufficient_space"] is False


def test_cli_dry_run_no_side_effects(monkeypatch, tmp_path):
    models_dir = tmp_path / "models"
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "config" / "models.toml"))
    manifest = write_manifest(tmp_path, resources=[make_resource(data=safetensors_bytes(512))])
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(manifest))
    code = mcli.main(["--dry-run", "download", "mrt3_base"])
    assert code == 0
    assert not models_dir.exists()


def test_cli_import_dir_register(monkeypatch, tmp_path, capsys):
    data = safetensors_bytes(256)
    r = make_resource(data=data)
    src_root = tmp_path / "existing"
    home = src_root / "magenta-rt-v3"
    (home / Path(r.path).parent).mkdir(parents=True)
    (home / r.path).write_bytes(data)
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(tmp_path / "models"))
    cfg = tmp_path / "config" / "models.toml"
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(cfg))
    manifest = write_manifest(tmp_path, resources=[r])
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(manifest))
    code = mcli.main(["--json", "import", "mrt3_base", str(src_root)])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["registered"] is True
    # No se copió ni movió el origen.
    assert (home / r.path).read_bytes() == data
    # Configuración persistente escrita.
    assert cfg.exists()
    assert "models_dir" in cfg.read_text()


def test_cli_import_file_copies(monkeypatch, tmp_path, capsys):
    data = safetensors_bytes(128)
    r = make_resource(data=data)
    src_file = tmp_path / r.filename
    src_file.write_bytes(data)
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "config" / "models.toml"))
    manifest = write_manifest(tmp_path, resources=[r])
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(manifest))
    code = mcli.main(["--json", "import", "mrt3_base", str(src_file)])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["imported"] is True
    assert src_file.exists()  # origen intacto
    dest = tmp_path / "models" / "magenta-rt-v3" / r.path
    assert dest.read_bytes() == data


def test_cli_import_incompatible(monkeypatch, tmp_path, capsys):
    r = make_resource(data=safetensors_bytes(256))
    src_file = tmp_path / r.filename
    src_file.write_bytes(b"completely different content")  # incompatible
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "config" / "models.toml"))
    manifest = write_manifest(tmp_path, resources=[r])
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(manifest))
    code = mcli.main(["--json", "import", "mrt3_base", str(src_file)])
    out = json.loads(capsys.readouterr().out)
    assert code == 1
    assert out["imported"] is False


def test_cli_paths_with_spaces(monkeypatch, tmp_path):
    data = safetensors_bytes(64)
    r = make_resource(data=data)
    models_dir = tmp_path / "dir with spaces" / "models"
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "c fg" / "models.toml"))
    manifest = write_manifest(tmp_path, resources=[r])
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(manifest))
    # download dry-run no debe fallar por espacios en la ruta
    assert mcli.main(["--dry-run", "download", "mrt3_base"]) == 0


def test_cli_verify_end_to_end(monkeypatch, tmp_path, capsys):
    data = safetensors_bytes(256)
    r = make_resource(data=data)
    models_dir = tmp_path / "models"
    home = models_dir / "magenta-rt-v3"
    (home / Path(r.path).parent).mkdir(parents=True)
    (home / r.path).write_bytes(data)
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "config" / "models.toml"))
    manifest = write_manifest(tmp_path, resources=[r])
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(manifest))
    code = mcli.main(["--json", "verify", "mrt3_base"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["verified"] is True


# ---------------------------------------------------------------------------
# Punto de entrada real (scripts/models.sh)
# ---------------------------------------------------------------------------

def test_models_sh_entrypoint_list(monkeypatch, tmp_path):
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "config" / "models.toml"))
    manifest = write_manifest(tmp_path, resources=[make_resource()])
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(manifest))
    env = dict(os.environ)
    proc = subprocess.run([str(MODELS_SH), "--json", "list"],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0
    data = json.loads(proc.stdout)
    assert data["models"][0]["id"] == "mrt3_base"


def test_models_sh_entrypoint_verify(tmp_path, monkeypatch):
    data = safetensors_bytes(128)
    r = make_resource(data=data)
    models_dir = tmp_path / "models"
    home = models_dir / "magenta-rt-v3"
    (home / Path(r.path).parent).mkdir(parents=True)
    (home / r.path).write_bytes(data)
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "config" / "models.toml"))
    manifest = write_manifest(tmp_path, resources=[r])
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(manifest))
    env = dict(os.environ)
    proc = subprocess.run([str(MODELS_SH), "--json", "verify", "mrt3_base"],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["verified"] is True


# ---------------------------------------------------------------------------
# Precedencia y almacenamiento
# ---------------------------------------------------------------------------

def test_models_dir_precedence_cli_over_env(monkeypatch, tmp_path):
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(tmp_path / "env"))
    cli = tmp_path / "cli"
    assert mpaths.resolve_models_dir(cli) == cli
    assert mpaths.resolve_models_dir(None) == tmp_path / "env"


def test_models_dir_precedence_config_over_default(monkeypatch, tmp_path):
    """Una ubicación registrada/importada (con layout + recursos) gana sobre XDG.

    La precedencia es única: la configuración persistente solo es
    autoritativa cuando contiene el layout, igual que para el servidor.
    """
    monkeypatch.delenv("MAGENTA_MODELS_DIR", raising=False)
    cfg = tmp_path / "config" / "models.toml"
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(cfg))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    # Aislar la ubicación heredada para no leer <repo>/models real.
    monkeypatch.setattr(mpaths, "legacy_models_dir", lambda: tmp_path / "legacy-empty")
    data = safetensors_bytes(64)
    r = make_resource(data=data)
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, resources=[r])))
    configured = tmp_path / "secondary-disk" / "models"
    home = configured / "magenta-rt-v3"
    (home / Path(r.path).parent).mkdir(parents=True)
    (home / r.path).write_bytes(data)
    mpaths.write_persistent_models_dir(configured)
    assert mpaths.resolve_models_dir() == configured
    assert mpaths.resolve_server_models_dir() == configured


def test_models_dir_default_xdg(monkeypatch, tmp_path):
    monkeypatch.delenv("MAGENTA_MODELS_DIR", raising=False)
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "nope.toml"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    # Aislar la ubicación heredada para no leer <repo>/models real.
    monkeypatch.setattr(mpaths, "legacy_models_dir", lambda: tmp_path / "legacy-empty")
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, resources=[make_resource(data=safetensors_bytes(64))])))
    assert mpaths.resolve_models_dir() == tmp_path / "xdg" / "magenta-linux" / "models"


def test_server_models_dir_legacy_fallback(monkeypatch, tmp_path):
    """Sin configuración explícita ni recursos completos, el servidor prefiere XDG.

    La preferencia por la heredada exige **recursos requeridos presentes** (no la
    mera existencia del directorio). Un directorio vacío (solo el layout) no
    demuestra disponibilidad y no oculta otra ubicación.
    """
    managed = tmp_path / "xdg" / "magenta-linux" / "models"
    legacy = tmp_path / "legacy"
    monkeypatch.delenv("MAGENTA_MODELS_DIR", raising=False)
    monkeypatch.setattr(mpaths, "default_models_dir", lambda: managed)
    monkeypatch.setattr(mpaths, "legacy_models_dir", lambda: legacy)
    # Sin XDG ni heredada -> XDG por defecto.
    assert mpaths.resolve_server_models_dir() == managed
    # Heredada con solo el layout vacío -> NO demuestra pesos; se conserva XDG.
    (legacy / mpaths.ENGINE_SUBDIR).mkdir(parents=True)
    assert mpaths.resolve_server_models_dir() == managed


def test_server_models_dir_env_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(tmp_path / "custom"))
    assert mpaths.resolve_server_models_dir() == tmp_path / "custom"
