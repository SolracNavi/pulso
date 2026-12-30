"""Gestión de modelos.

Herméticas: archivos sintéticos pequeños, servidor HTTP local y HOME/XDG
aislados. No requieren red externa, GPU ni descargar modelos reales.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

import model_management.cli as mcli
import model_management.download as mdown
import model_management.manifest as mman
import model_management.paths as mpaths
import model_management.verify as mverify

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Helpers (sintéticos)
# ---------------------------------------------------------------------------

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safetensors_bytes(n: int) -> bytes:
    header = b"{}"
    return struct.pack("<Q", len(header)) + header + b"s" * n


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


def manifest_toml(resources=(), repository="https://example.invalid/mrt3") -> str:
    lines = [
        '[manifest]\nschema_version = 1',
        '',
        '[[models]]',
        'id = "mrt3_base"',
        'name = "Test model"',
        'description = ""',
        'provider = "Test"',
        f'repository = "{repository}"',
        'revision = "test-1.0.0"',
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


def write_manifest(tmp_path: Path, resources=(), repository="https://example.invalid/mrt3") -> Path:
    p = tmp_path / "manifest.toml"
    p.write_text(manifest_toml(resources, repository), encoding="utf-8")
    return p


def place_resource(home: Path, resource: mman.Resource, data: bytes) -> None:
    (home / Path(resource.path).parent).mkdir(parents=True, exist_ok=True)
    (home / resource.path).write_bytes(data)


# ---------------------------------------------------------------------------
# Resolución única de modelos
# ---------------------------------------------------------------------------

@pytest.fixture
def res_env(monkeypatch, tmp_path):
    """Entorno aislado para la resolución del servidor/gestor.

    Fija un manifiesto sintético con un único recurso requerido (tamaño conocido)
    para que la comprobación de "recursos requeridos presentes" sea determinista.
    """
    monkeypatch.delenv("MAGENTA_MODELS_DIR", raising=False)
    managed = tmp_path / "xdg" / "magenta-linux" / "models"
    legacy = tmp_path / "repo" / "models"
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "config" / "models.toml"))
    data = safetensors_bytes(128)
    resource = make_resource(data=data)
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, [resource])))
    monkeypatch.setattr(mpaths, "default_models_dir", lambda: managed)
    monkeypatch.setattr(mpaths, "legacy_models_dir", lambda: legacy)
    return {"tmp": tmp_path, "managed": managed, "legacy": legacy,
            "resource": resource, "data": data}


def test_a03_imported_location_reaches_server(monkeypatch, tmp_path):
    """Una ubicación externa válida registrada con import es usada por el servidor."""
    data = safetensors_bytes(256)
    r = make_resource(data=data)
    ext = tmp_path / "disco2" / "models"
    home = ext / "magenta-rt-v3"
    place_resource(home, r, data)

    monkeypatch.delenv("MAGENTA_MODELS_DIR", raising=False)
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "config" / "models.toml"))
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, [r])))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))

    # import de un directorio registra models_root = disco2/models
    code = mcli.main(["--json", "import", "mrt3_base", str(ext)])
    assert code == 0
    # El servidor resuelve exactamente la ubicación registrada.
    assert mpaths.resolve_server_models_dir() == ext
    assert mpaths.resolve_server_magenta_home() == home
    # El origen (externo) sigue intacto.
    assert (home / r.path).read_bytes() == data


def test_a03_registered_location_survives_restart(monkeypatch, tmp_path):
    """La resolución registrada se conserva tras recrear el proceso (config persistente)."""
    data = safetensors_bytes(128)
    r = make_resource(data=data)
    ext = tmp_path / "ext" / "models"
    home = ext / "magenta-rt-v3"
    place_resource(home, r, data)
    monkeypatch.delenv("MAGENTA_MODELS_DIR", raising=False)
    cfg = tmp_path / "config" / "models.toml"
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(cfg))
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, [r])))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert mcli.main(["--json", "import", "mrt3_base", str(ext)]) == 0

    # Simular un reinicio: leer de nuevo la configuración persistente desde disco.
    persisted = mpaths.read_persistent_models_dir()
    assert persisted == ext
    assert mpaths.resolve_server_models_dir() == ext


def test_a03_xdg_empty_does_not_hide_legacy_complete(res_env):
    """XDG vacío (solo layout vacío) no oculta la heredada completa."""
    r = res_env["resource"]
    data = res_env["data"]
    place_resource(res_env["legacy"] / "magenta-rt-v3", r, data)
    (res_env["managed"] / "magenta-rt-v3").mkdir(parents=True)  # XDG vacío
    assert mpaths.resolve_server_models_dir() == res_env["legacy"]


def test_a03_xdg_lock_residual_does_not_hide_legacy(res_env):
    """Un .lock residual en XDG no demuestra disponibilidad; la heredada gana."""
    r = res_env["resource"]
    data = res_env["data"]
    place_resource(res_env["legacy"] / "magenta-rt-v3", r, data)
    xdg_home = res_env["managed"] / "magenta-rt-v3"
    (xdg_home / "checkpoints").mkdir(parents=True)
    (xdg_home / "checkpoints" / "model.safetensors.lock").write_bytes(b"")
    assert mpaths.resolve_server_models_dir() == res_env["legacy"]


def test_a03_xdg_partial_does_not_hide_legacy(res_env):
    """XDG parcialmente descargado no oculta la heredada completa."""
    r = res_env["resource"]
    data = res_env["data"]
    place_resource(res_env["legacy"] / "magenta-rt-v3", r, data)
    xdg_home = res_env["managed"] / "magenta-rt-v3"
    (xdg_home / Path(r.path).parent).mkdir(parents=True)
    (xdg_home / r.path).write_bytes(data[: 40])  # parcial
    assert mpaths.resolve_server_models_dir() == res_env["legacy"]


def test_a03_env_explicit_wins(res_env):
    """MAGENTA_MODELS_DIR explícito gana (aunque no exista)."""
    custom = res_env["tmp"] / "custom"
    import os
    os.environ["MAGENTA_MODELS_DIR"] = str(custom)
    assert mpaths.resolve_server_models_dir() == custom


def test_a03_paths_with_spaces_and_unicode(monkeypatch, tmp_path):
    data = safetensors_bytes(64)
    r = make_resource(data=data)
    ext = tmp_path / "Músicá con espacios ñ" / "models"
    home = ext / "magenta-rt-v3"
    place_resource(home, r, data)
    monkeypatch.delenv("MAGENTA_MODELS_DIR", raising=False)
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "c" / "models.toml"))
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, [r])))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert mcli.main(["--json", "import", "mrt3_base", str(ext)]) == 0
    assert mpaths.resolve_server_models_dir() == ext


def test_a03_imported_location_later_deleted_falls_back(res_env):
    """Si la ubicación registrada fue eliminada, se cae a la siguiente candidata."""
    r = res_env["resource"]
    data = res_env["data"]
    place_resource(res_env["legacy"] / "magenta-rt-v3", r, data)
    gone = res_env["tmp"] / "gone"
    mpaths.write_persistent_models_dir(gone)  # registrada pero inexistente
    assert mpaths.resolve_server_models_dir() == res_env["legacy"]


def test_a03_multiple_locations_prefer_most_complete(res_env):
    """Entre XDG y heredada, gana la que tenga más recursos requeridos presentes."""
    r = res_env["resource"]
    data = res_env["data"]
    # XDG completa (1 recurso), heredada vacía.
    place_resource(res_env["managed"] / "magenta-rt-v3", r, data)
    (res_env["legacy"] / "magenta-rt-v3").mkdir(parents=True)
    assert mpaths.resolve_server_models_dir() == res_env["managed"]
    # Heredada completa, XDG solo parcial.
    import shutil
    shutil.rmtree(res_env["managed"])
    (res_env["managed"] / "magenta-rt-v3" / Path(r.path).parent).mkdir(parents=True)
    (res_env["managed"] / "magenta-rt-v3" / r.path).write_bytes(data[: 10])
    place_resource(res_env["legacy"] / "magenta-rt-v3", r, data)
    assert mpaths.resolve_server_models_dir() == res_env["legacy"]


def test_a03_external_files_never_modified(monkeypatch, tmp_path):
    """La resolución/import no modifica ni elimina archivos externos."""
    data = safetensors_bytes(256)
    r = make_resource(data=data)
    ext = tmp_path / "ext"
    home = ext / "magenta-rt-v3"
    place_resource(home, r, data)
    before = sha256_bytes(data)
    monkeypatch.delenv("MAGENTA_MODELS_DIR", raising=False)
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "c" / "models.toml"))
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, [r])))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    mcli.main(["--json", "import", "mrt3_base", str(ext)])
    mpaths.resolve_server_models_dir()
    mpaths.resolve_server_magenta_home()
    assert (home / r.path).read_bytes() == data
    assert sha256_bytes((home / r.path).read_bytes()) == before


def test_a03_cli_and_server_match_after_import(monkeypatch, tmp_path):
    """Tras import, el gestor y el servidor coinciden en la misma ubicación."""
    data = safetensors_bytes(128)
    r = make_resource(data=data)
    ext = tmp_path / "ext" / "models"
    home = ext / "magenta-rt-v3"
    place_resource(home, r, data)
    monkeypatch.delenv("MAGENTA_MODELS_DIR", raising=False)
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "c" / "models.toml"))
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, [r])))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert mcli.main(["--json", "import", "mrt3_base", str(ext)]) == 0
    assert mpaths.resolve_models_dir() == ext       # gestor
    assert mpaths.resolve_server_models_dir() == ext  # servidor


def test_d02_cli_resolves_legacy_like_server(res_env):
    """Resolve_models_dir (CLI) coincide con resolve_server_models_dir
    también para la ubicación heredada (no solo tras `import`)."""
    r = res_env["resource"]
    data = res_env["data"]
    place_resource(res_env["legacy"] / "magenta-rt-v3", r, data)
    assert mpaths.resolve_models_dir() == res_env["legacy"]
    assert mpaths.resolve_server_models_dir() == res_env["legacy"]


def test_d02_register_legacy_when_resolved(res_env):
    """Al instalar desde un checkout con pesos heredados, se registra la
    ubicación heredada de forma persistente (sin copiar ni mover pesos)."""
    r = res_env["resource"]
    data = res_env["data"]
    place_resource(res_env["legacy"] / "magenta-rt-v3", r, data)
    registered = mpaths.register_legacy_models_if_appropriate()
    assert registered == res_env["legacy"]
    assert mpaths.read_persistent_models_dir() == res_env["legacy"]
    # Los pesos no se movieron ni copiaron.
    assert (res_env["legacy"] / "magenta-rt-v3" / r.path).read_bytes() == data


def test_d02_register_does_not_overwrite_existing_config(res_env):
    """El registro automático no sobrescribe una configuración existente."""
    r = res_env["resource"]
    data = res_env["data"]
    place_resource(res_env["legacy"] / "magenta-rt-v3", r, data)
    existing = res_env["tmp"] / "existing-models"
    mpaths.write_persistent_models_dir(existing)
    assert mpaths.register_legacy_models_if_appropriate() is None
    assert mpaths.read_persistent_models_dir() == existing


def test_d02_register_skips_when_env_explicit(res_env):
    """Una variable MAGENTA_MODELS_DIR explícita prevalece y no se registra."""
    r = res_env["resource"]
    data = res_env["data"]
    place_resource(res_env["legacy"] / "magenta-rt-v3", r, data)
    import os
    os.environ["MAGENTA_MODELS_DIR"] = str(res_env["tmp"] / "env-models")
    assert mpaths.register_legacy_models_if_appropriate() is None
    assert mpaths.read_persistent_models_dir() is None


# ---------------------------------------------------------------------------
# Descarga, reparación y espacio
# ---------------------------------------------------------------------------

class _SlowServer:
    """Servidor HTTP local con Range y límite de velocidad (bytes/s)."""

    def __init__(self, files: dict[str, bytes], *, bps: int = 0,
                 range_support: bool = True):
        import http.server
        import threading

        self.files = files
        self.bps = bps
        self.range_support = range_support
        self.range_requests = 0
        self.full_requests = 0
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                name = self.path.split("?", 1)[0]
                data = server.files.get(name)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                rng = self.headers.get("Range", "")
                if rng and server.range_support and rng.startswith("bytes="):
                    server.range_requests += 1
                    start = int(rng[len("bytes="):].split("-")[0])
                    chunk = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range",
                                     f"bytes {start}-{len(data)-1}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    server.full_requests += 1
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    sent = 0
                    while sent < len(data):
                        step = min(16384, len(data) - sent)
                        self.wfile.write(data[sent:sent + step])
                        sent += step
                        if server.bps:
                            time.sleep(step / server.bps)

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


def _url(srv: _SlowServer, r: mman.Resource) -> str:
    return f"{srv.base}/resolve/test-1.0.0/{r.path}"


def test_a04_part_corrupt_full_size_recovers(monkeypatch, tmp_path):
    """Un .part a tamaño final con SHA incorrecto se reinicia (sin bucle infinito)."""
    data = safetensors_bytes(4096)
    r = make_resource(data=data)
    files = {f"/resolve/test-1.0.0/{r.path}": data}
    with _SlowServer(files) as srv:
        dest = tmp_path / "out" / r.path
        part = mverify.partial_path(dest)
        part.parent.mkdir(parents=True)
        part.write_bytes(b"\x00" * r.size_bytes)  # tamaño final, contenido corrupto
        res = mdown.download_resource(r, _url(srv, r), dest,
                                      show_progress=False, retries=2)
        assert res["status"] == "downloaded"
        assert mverify.verify_resource(r, dest)["status"] == mverify.VERIFIED
        assert not part.exists()


def test_a04_valid_final_beats_partial(monkeypatch, tmp_path):
    """Un archivo final válido tiene prioridad sobre un .part residual."""
    data = safetensors_bytes(256)
    r = make_resource(data=data)
    dest = tmp_path / "out" / r.path
    dest.parent.mkdir(parents=True)
    dest.write_bytes(data)
    mverify.partial_path(dest).write_bytes(b"residual")
    assert mverify.verify_resource(r, dest)["status"] == mverify.VERIFIED
    # download no debe re-descargar (no hay servidor): ya está verificado.
    res = mdown.download_resource(r, "http://127.0.0.1:1/x", dest,
                                  show_progress=False)
    assert res["status"] == "already_verified"


def test_a04_partial_other_revision_discarded(monkeypatch, tmp_path):
    """Un .part de otra revisión (metadatos distintos) se reinicia, no se reanuda."""
    data = safetensors_bytes(4096)
    r = make_resource(data=data)
    files = {f"/resolve/test-1.0.0/{r.path}": data}
    with _SlowServer(files) as srv:
        dest = tmp_path / "out" / r.path
        part = mverify.partial_path(dest)
        part.parent.mkdir(parents=True)
        part.write_bytes(data[: 2000])
        mdown._write_part_meta(part, make_resource(data=safetensors_bytes(999)),
                               "curl")  # otra revisión
        res = mdown.download_resource(r, _url(srv, r), dest,
                                      show_progress=False, retries=2)
        assert res["status"] == "downloaded"
        assert mverify.verify_resource(r, dest)["status"] == mverify.VERIFIED


def test_a04_partial_preserved_after_download_failure(monkeypatch, tmp_path):
    """Un fallo de descarga conserva el .part (progreso útil reanudable)."""
    data = safetensors_bytes(4096)
    r = make_resource(data=data)
    dest = tmp_path / "out" / r.path
    part = mverify.partial_path(dest)
    part.parent.mkdir(parents=True)
    part.write_bytes(data[: 2048])
    mdown._write_part_meta(part, r, "curl")
    monkeypatch.setattr(mdown, "downloader_info", lambda: ("curl", "/usr/bin/curl"))
    with pytest.raises(mdown.DownloadError):
        # Servidor inexistente: la conexión falla y el parcial debe conservarse.
        mdown.download_resource(r, "http://127.0.0.1:1/x", dest,
                                show_progress=False, retries=1)
    assert part.exists()
    assert part.read_bytes() == data[: 2048]


def test_a04_partial_resume_issues_range(monkeypatch, tmp_path):
    """Un parcial incompleto válido se reanuda (el servidor recibe Range)."""
    data = safetensors_bytes(8192)
    r = make_resource(data=data)
    files = {f"/resolve/test-1.0.0/{r.path}": data}
    monkeypatch.setattr(mdown, "downloader_info", lambda: ("curl", "/usr/bin/curl"))
    with _SlowServer(files) as srv:
        dest = tmp_path / "out" / r.path
        part = mverify.partial_path(dest)
        part.parent.mkdir(parents=True)
        part.write_bytes(data[: 4096])
        mdown._write_part_meta(part, r, "curl")
        res = mdown.download_resource(r, _url(srv, r), dest,
                                      show_progress=False, retries=2)
        assert res["status"] == "downloaded"
        assert srv.range_requests >= 1
        assert mverify.verify_resource(r, dest)["status"] == mverify.VERIFIED


def test_a15_curl_has_no_arbitrary_max_time():
    cmd = mdown._curl_cmd("https://x/y", Path("/tmp/out.part"), resume=True, timeout=30)
    assert "--max-time" not in cmd
    assert "--speed-limit" in cmd and "--speed-time" in cmd


def test_a15_slow_download_completes_with_curl(monkeypatch, tmp_path):
    """Una descarga lenta con curl termina (sin corte por duración total)."""
    data = safetensors_bytes(256 * 1024)
    r = make_resource(data=data)
    files = {f"/resolve/test-1.0.0/{r.path}": data}
    monkeypatch.setattr(mdown, "downloader_info", lambda: ("curl", "/usr/bin/curl"))
    with _SlowServer(files, bps=256 * 1024) as srv:  # ~1 s
        dest = tmp_path / "out" / r.path
        res = mdown.download_resource(r, _url(srv, r), dest,
                                      show_progress=False, retries=1)
        assert res["status"] == "downloaded"
        assert mverify.verify_resource(r, dest)["status"] == mverify.VERIFIED


def test_a16_download_insufficient_space_aborts(monkeypatch, tmp_path, capsys):
    """Espacio insuficiente: no descarga, mensaje claro y código distinto de cero."""
    r = make_resource(data=safetensors_bytes(1024))
    models_dir = tmp_path / "models"
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "c" / "models.toml"))
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, [r])))
    monkeypatch.setattr(mcli, "_disk_free", lambda path: 0)
    code = mcli.main(["--json", "download", "mrt3_base"])
    out = json.loads(capsys.readouterr().out)
    assert code == 1
    assert out["exit_code"] == 1
    assert "espacio insuficiente" in out["error"]
    assert not models_dir.exists()


def test_a16_verify_suggests_repair_for_corrupt(monkeypatch, tmp_path, capsys):
    """Ante corrupción, verify recomienda repair (no download, que ignora corruptos)."""
    data = safetensors_bytes(256)
    r = make_resource(data=data)
    models_dir = tmp_path / "models"
    home = models_dir / "magenta-rt-v3"
    (home / Path(r.path).parent).mkdir(parents=True)
    (home / r.path).write_bytes(b"x" * r.size_bytes)  # mismo tamaño, corrupto
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "c" / "models.toml"))
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, [r])))
    code = mcli.main(["verify", "mrt3_base"])
    out = capsys.readouterr().out
    assert code == 1
    assert "repair mrt3_base" in out
    assert "download mrt3_base" not in out


def test_d27_download_detects_same_size_corrupt(monkeypatch, tmp_path, capsys):
    """Un archivo del mismo tamaño pero corrupto no se declara disponible.

    `download` verifica SHA-256 (no solo el tamaño): ante corrupción informa y
    sugiere `repair`, con código distinto de cero (no "ya están disponibles").
    """
    data = safetensors_bytes(256)
    r = make_resource(data=data)
    models_dir = tmp_path / "models"
    home = models_dir / "magenta-rt-v3"
    place_resource(home, r, b"x" * r.size_bytes)  # mismo tamaño, contenido distinto
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "c" / "models.toml"))
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, [r])))
    code = mcli.main(["download", "mrt3_base"])
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert code != 0
    assert "repair" in out
    assert "ya están disponibles" not in out
    assert "ya están verificados" not in out
    # El archivo corrupto no fue modificado ni eliminado.
    assert (home / r.path).read_bytes() == b"x" * r.size_bytes


def test_d27_download_verified_is_noop(monkeypatch, tmp_path, capsys):
    """Un recurso verificado se declara 'nada que descargar' con éxito."""
    data = safetensors_bytes(256)
    r = make_resource(data=data)
    models_dir = tmp_path / "models"
    home = models_dir / "magenta-rt-v3"
    place_resource(home, r, data)  # contenido correcto
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "c" / "models.toml"))
    monkeypatch.setenv("MAGENTA_MODELS_MANIFEST", str(write_manifest(tmp_path, [r])))
    code = mcli.main(["download", "mrt3_base"])
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert code == 0
    assert "ya están verificados" in out


def test_a16_pending_bytes_accounts_partial(tmp_path):
    """pending_bytes descuenta lo ya recibido de un parcial."""
    data = safetensors_bytes(1000)
    r = make_resource(data=data)
    dest = tmp_path / "m.safetensors"
    dest.write_bytes(data[: 400])  # truncado (400 bytes presentes)
    st = mverify.resource_status(r, dest, full=False)
    assert st["status"] == mverify.INCOMPLETE
    mgr = mcli.Manager(None)
    assert mgr.pending_bytes([(r, st)]) == r.size_bytes - 400


def test_a04_verify_hash_mismatch_with_valid_format(tmp_path):
    """El SHA-256 se comprueba incluso cuando el formato es válido."""
    data_good = safetensors_bytes(128)
    r = make_resource(data=data_good)
    # Mismo tamaño y cabecera safetensors válida, pero contenido distinto.
    data_bad = struct.pack("<Q", 2) + b"{}" + b"t" * 128
    assert len(data_bad) == r.size_bytes
    f = tmp_path / "m.safetensors"
    f.write_bytes(data_bad)
    st = mverify.verify_resource(r, f)
    assert st["status"] == mverify.CORRUPT
    assert "SHA-256" in st["reason"]


def test_a16_repair_single_resource(monkeypatch, tmp_path):
    """repair re-descarga únicamente el recurso afectado (no los válidos)."""
    good = safetensors_bytes(256)
    bad_data = b"z" * 256
    r1 = make_resource(resource_id="mrt3_base.checkpoint", path="checkpoints/a.safetensors",
                       data=good)
    r2 = make_resource(resource_id="mrt3_base.encoder", path="checkpoints/b.safetensors",
                       data=safetensors_bytes(256))
    files = {
        f"/resolve/test-1.0.0/{r1.path}": good,
        f"/resolve/test-1.0.0/{r2.path}": safetensors_bytes(256),
    }
    models_dir = tmp_path / "models"
    home = models_dir / "magenta-rt-v3"
    place_resource(home, r1, good)         # válido (no se re-descarga)
    place_resource(home, r2, bad_data)     # corrupto (mismo tamaño)
    monkeypatch.setenv("MAGENTA_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("MAGENTA_MODELS_CONFIG_PATH", str(tmp_path / "c" / "models.toml"))
    with _SlowServer(files) as srv:
        monkeypatch.setenv("MAGENTA_MODELS_MANIFEST",
                           str(write_manifest(tmp_path, [r1, r2], repository=srv.base)))
        code = mcli.main(["--json", "--yes", "repair", "mrt3_base"])
        assert code == 0
        # r1 (válido) intacto byte a byte.
        assert (home / r1.path).read_bytes() == good
        assert mverify.verify_resource(r2, home / r2.path)["status"] == mverify.VERIFIED

