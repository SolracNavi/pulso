"""Motor externo.

Herméticas: usan un repositorio Git local (sin red) y archivos/parches
sintéticos. No tocan `vendor/magenta-realtime` productivo.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PREPARE = REPO / "scripts" / "prepare-engine.sh"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def _init_repo(repo: Path, path: str, content: str) -> str:
    """Crea un repo Git local con un archivo y devuelve su revisión."""
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    f = repo / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    return _git(repo, "rev-parse", "HEAD")


def _make_patch(root: Path, repo: Path, path: str, old: str, new: str) -> str:
    """Escribe la modificación y devuelve el patch como texto (git diff)."""
    f = repo / path
    f.write_text(new, encoding="utf-8")
    _git(repo, "add", path)
    patch = subprocess.run(["git", "-C", str(repo), "diff", "--cached"],
                           capture_output=True, text=True).stdout
    # restaurar el árbol al estado previo (HEAD)
    _git(repo, "reset", "-q", "--hard", "HEAD")
    return patch


def _write_manifest(root: Path, repository: str, revision: str, *,
                    patches: list[tuple[str, str, str]]):
    """Escribe manifest.toml + patches/. `patches` = [(nombre, patch_texto, sha_resultante)]."""
    (root / "patches").mkdir(parents=True, exist_ok=True)
    order = []
    integrity = {}
    expected = {}
    for name, patch_text, result_text in patches:
        (root / "patches" / name).write_text(patch_text, encoding="utf-8")
        order.append(name)
        integrity[name] = _sha(patch_text.encode())
        # el "path" del archivo se infiere del nombre del parche: usamos un dict
        # global abajo.
    return order, integrity


def _write_manifest_file(root: Path, repository: str, revision: str,
                         patch_name: str, patch_text: str,
                         expected_content: str) -> Path:
    """Escribe un manifiesto con un único parche y devuelve su ruta."""
    manifest = root / "manifest.toml"
    manifest.write_text(
        "[engine]\nname = \"test\"\n"
        f"repository = \"{repository}\"\nrevision = \"{revision}\"\n"
        "declared_version = \"1.0.0\"\n\n"
        "[patches]\norder = [\"" + patch_name + "\"]\n\n"
        "[patches.integrity]\n\"" + patch_name + "\" = \""
        + _sha(patch_text.encode()) + "\"\n\n"
        "[patches.expected_files]\n\"magenta_rt/jax/system.py\" = \""
        + _sha(expected_content.encode()) + "\"\n",
        encoding="utf-8",
    )
    return manifest


def _run_prepare(monkeypatch, root: Path, target: Path,
                 manifest: Path, patches_dir: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["MAGENTA_ENGINE_MANIFEST"] = str(manifest)
    env["MAGENTA_PATCHES_DIR"] = str(patches_dir)
    env["PYTHON"] = sys.executable
    env["NO_COLOR"] = "1"
    return subprocess.run([str(PREPARE), str(target)],
                          capture_output=True, text=True, env=env, timeout=120)


# ---------------------------------------------------------------------------
# Manifiesto (estructura)
# ---------------------------------------------------------------------------

def test_engine_manifest_declares_expected_files():
    m = tomllib.loads((REPO / "configs" / "engine-manifest.toml").read_text())
    expected = m["patches"]["expected_files"]
    assert set(expected) == {"magenta_rt/jax/spectrostream.py",
                             "magenta_rt/jax/system.py"}
    for path, h in expected.items():
        assert len(h) == 64 and all(c in "0123456789abcdef" for c in h), path


def test_engine_manifest_identity_covers_patches():
    m = tomllib.loads((REPO / "configs" / "engine-manifest.toml").read_text())
    order = m["patches"]["order"]
    integrity = m["patches"]["integrity"]
    assert order == ["magenta-realtime-stft.patch", "magenta-realtime-seed.patch"]
    assert set(order) == set(integrity)


# ---------------------------------------------------------------------------
# Directorios de motor no reconocidos
# ---------------------------------------------------------------------------

def _synthetic_engine(tmp_path, monkeypatch):
    """Prepara un motor sintético (repo local + manifiesto + parche) y devuelve
    un dict con rutas para las pruebas."""
    root = tmp_path / "engine"
    root.mkdir()
    content_v1 = (
        "def system():\n"
        "    a = 1\n"
        "    b = 2\n"
        "    return \"v1\"\n"
        "    c = 3\n"
        "    d = 4\n"
        "    e = 5\n"
        "    f = 6\n"
    )
    content_patched = content_v1.replace('    return "v1"', '    return "v1 patched"')
    repo = root / "src"
    revision = _init_repo(repo, "magenta_rt/jax/system.py", content_v1)
    patch_text = _make_patch(root, repo, "magenta_rt/jax/system.py",
                             content_v1, content_patched)
    (root / "patches").mkdir(parents=True, exist_ok=True)
    (root / "patches" / "sys.patch").write_text(patch_text, encoding="utf-8")
    patch_sha = _sha(patch_text.encode())
    expected = _sha(content_patched.encode())
    manifest = root / "manifest.toml"
    manifest.write_text(
        "[engine]\n"
        f"name = \"test\"\nrepository = \"{repo}\"\nrevision = \"{revision}\"\n"
        "declared_version = \"1.0.0\"\n\n"
        "[patches]\norder = [\"sys.patch\"]\n\n"
        "[patches.integrity]\n\"sys.patch\" = \""
        + patch_sha + "\"\n\n"
        "[patches.expected_files]\n\"magenta_rt/jax/system.py\" = \""
        + expected + "\"\n",
        encoding="utf-8",
    )
    return {
        "root": root, "manifest": manifest, "patches": root / "patches",
        "revision": revision, "patch_text": patch_text,
        "content_v1": content_v1, "content_patched": content_patched,
    }


def test_a17_foreign_dir_refused(monkeypatch, tmp_path):
    eng = _synthetic_engine(tmp_path, monkeypatch)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "pyproject.toml").write_text("viejo\n", encoding="utf-8")
    r = _run_prepare(monkeypatch, tmp_path, foreign, eng["manifest"], eng["patches"])
    assert r.returncode == 1
    assert "no es un motor magenta-rt reconocido" in r.stderr
    assert (foreign / "pyproject.toml").read_text() == "viejo\n"


def test_a17_empty_dir_prepares_without_nesting(monkeypatch, tmp_path):
    eng = _synthetic_engine(tmp_path, monkeypatch)
    target = tmp_path / "empty" / "motor"
    target.mkdir(parents=True)
    r = _run_prepare(monkeypatch, tmp_path, target, eng["manifest"], eng["patches"])
    assert r.returncode == 0, r.stderr
    # El motor debe quedar directamente en `target`, no anidado.
    assert (target / "magenta_rt" / "jax" / "system.py").is_file()
    assert not list(target.glob("*.tmp.*"))
    assert (target / ".magenta-engine-identity").is_file()


# ---------------------------------------------------------------------------
# Verificación del contenido parcheado
# ---------------------------------------------------------------------------

def test_a18_tampered_patched_file_detected(monkeypatch, tmp_path):
    eng = _synthetic_engine(tmp_path, monkeypatch)
    target = tmp_path / "motor"
    r = _run_prepare(monkeypatch, tmp_path, target, eng["manifest"], eng["patches"])
    assert r.returncode == 0, r.stderr
    # Edición manual DENTRO de un archivo parcheado, en una línea ajena al hunk
    # (el `git apply --reverse --check` sigue pasando; solo el SHA-256 lo detecta).
    f = target / "magenta_rt" / "jax" / "system.py"
    f.write_text(f.read_text().replace("    f = 6", "    f = 999"), encoding="utf-8")
    r2 = _run_prepare(monkeypatch, tmp_path, target, eng["manifest"], eng["patches"])
    assert r2.returncode == 1
    assert "no coincide" in r2.stderr


def test_a18_idempotent_verify_ok(monkeypatch, tmp_path):
    eng = _synthetic_engine(tmp_path, monkeypatch)
    target = tmp_path / "motor"
    r = _run_prepare(monkeypatch, tmp_path, target, eng["manifest"], eng["patches"])
    assert r.returncode == 0, r.stderr
    # Segunda ejecución: verifica sin re-clonar (no duplica ni corrompe).
    r2 = _run_prepare(monkeypatch, tmp_path, target, eng["manifest"], eng["patches"])
    assert r2.returncode == 0, r2.stderr
    assert "identidad correctas" in r2.stdout or "correcta" in r2.stdout


# ---------------------------------------------------------------------------
# Cambio de parches
# ---------------------------------------------------------------------------

def test_a08_patch_change_rebuilds(monkeypatch, tmp_path):
    eng = _synthetic_engine(tmp_path, monkeypatch)
    target = tmp_path / "motor"
    r = _run_prepare(monkeypatch, tmp_path, target, eng["manifest"], eng["patches"])
    assert r.returncode == 0, r.stderr
    assert (target / "magenta_rt" / "jax" / "system.py").read_text() == \
        eng["content_patched"]

    # Cambio controlado a "parche v2": mismo commit, mismo árbol, contenido nuevo.
    repo = eng["root"] / "src"
    _git(repo, "checkout", "-q", eng["revision"])
    content_v2 = 'def system():\n    return "v2 patched"\n'
    patch2 = _make_patch(eng["root"], repo, "magenta_rt/jax/system.py",
                         eng["content_v1"], content_v2)
    (eng["patches"] / "sys.patch").write_text(patch2, encoding="utf-8")
    expected2 = _sha(content_v2.encode())
    manifest2 = eng["root"] / "manifest2.toml"
    manifest2.write_text(
        "[engine]\n"
        f"name = \"test\"\nrepository = \"{repo}\"\nrevision = \"{eng['revision']}\"\n"
        "declared_version = \"1.0.0\"\n\n"
        "[patches]\norder = [\"sys.patch\"]\n\n"
        "[patches.integrity]\n\"sys.patch\" = \""
        + _sha(patch2.encode()) + "\"\n\n"
        "[patches.expected_files]\n\"magenta_rt/jax/system.py\" = \""
        + expected2 + "\"\n",
        encoding="utf-8",
    )
    r2 = _run_prepare(monkeypatch, tmp_path, target, manifest2, eng["patches"])
    assert r2.returncode == 0, r2.stderr
    assert (target / "magenta_rt" / "jax" / "system.py").read_text() == content_v2
    # Identidad actualizada (ya no la v1).
    assert (target / ".magenta-engine-identity").read_text() != \
        _sha(eng["manifest"].read_bytes())


def test_a08_previous_version_preserved_on_failure(monkeypatch, tmp_path):
    eng = _synthetic_engine(tmp_path, monkeypatch)
    target = tmp_path / "motor"
    r = _run_prepare(monkeypatch, tmp_path, target, eng["manifest"], eng["patches"])
    assert r.returncode == 0, r.stderr
    before = (target / "magenta_rt" / "jax" / "system.py").read_text()
    # Apuntar el repositorio a una ruta inexistente y cambiar la identidad:
    # el fetch fallará y la versión anterior debe conservarse.
    bad_manifest = eng["root"] / "bad.toml"
    bad_manifest.write_text(
        "[engine]\nname = \"test\"\nrepository = \"/nonexistent/repo\"\n"
        f"revision = \"{eng['revision']}\"\ndeclared_version = \"1.0.0\"\n\n"
        "[patches]\norder = [\"sys.patch\"]\n\n"
        "[patches.integrity]\n\"sys.patch\" = \""
        + _sha(eng["patch_text"].encode()) + "\"\n\n"
        "[patches.expected_files]\n\"magenta_rt/jax/system.py\" = \""
        + _sha(eng["content_patched"].encode()) + "\"\n",
        encoding="utf-8",
    )
    r2 = _run_prepare(monkeypatch, tmp_path, target, bad_manifest, eng["patches"])
    assert r2.returncode == 1
    assert (target / "magenta_rt" / "jax" / "system.py").read_text() == before


# ---------------------------------------------------------------------------
# Mutaciones detectables
# ---------------------------------------------------------------------------

def test_a08_altered_patch_integrity_detected(monkeypatch, tmp_path):
    """Un parche alterado (cambia su sha256) se detecta antes de aplicarlo."""
    eng = _synthetic_engine(tmp_path, monkeypatch)
    p = eng["patches"] / "sys.patch"
    p.write_text(p.read_text() + "\n", encoding="utf-8")  # cambia sha256, no el diff
    target = tmp_path / "motor"
    r = _run_prepare(monkeypatch, tmp_path, target, eng["manifest"], eng["patches"])
    assert r.returncode == 1
    assert "integridad del parche" in r.stderr


def test_a08_wrong_revision_target_refused(monkeypatch, tmp_path):
    """Un destino git en otra revisión se conserva y se rechaza."""
    eng = _synthetic_engine(tmp_path, monkeypatch)
    other = tmp_path / "other"
    _init_repo(other, "magenta_rt/jax/system.py",
               'def system():\n    return "other"\n')
    r = _run_prepare(monkeypatch, tmp_path, other, eng["manifest"], eng["patches"])
    assert r.returncode == 1
    assert "distinta de la esperada" in r.stderr or "distinta de la esperada" in r.stdout
    assert (other / "magenta_rt" / "jax" / "system.py").read_text().startswith(
        'def system():\n    return "other"')


def test_a08_non_applying_patch_detected(monkeypatch, tmp_path):
    """Un parche que no aplica limpamente aborta con mensaje claro."""
    eng = _synthetic_engine(tmp_path, monkeypatch)
    broken = eng["patch_text"].replace('return "v1"', 'return "CAMBIADO"')
    (eng["patches"] / "sys.patch").write_text(broken, encoding="utf-8")
    manifest = _write_manifest_file(eng["root"], str(eng["root"] / "src"),
                                    eng["revision"], "sys.patch", broken,
                                    eng["content_patched"])
    target = tmp_path / "motor"
    r = _run_prepare(monkeypatch, tmp_path, target, manifest, eng["patches"])
    assert r.returncode == 1
    assert "no aplica limpiamente" in r.stderr


def test_d20_fetch_failure_reports_real_cause(monkeypatch, tmp_path):
    """Un fallo de obtención (repositorio inaccesible) no se anuncia como
    'el parche no aplica'; la causa real (obtención del motor) se identifica."""
    eng = _synthetic_engine(tmp_path, monkeypatch)
    target = tmp_path / "motor"
    bad_manifest = eng["root"] / "bad-fetch.toml"
    bad_manifest.write_text(
        "[engine]\nname = \"test\"\nrepository = \"/nonexistent/repo\"\n"
        f"revision = \"{eng['revision']}\"\ndeclared_version = \"1.0.0\"\n\n"
        "[patches]\norder = [\"sys.patch\"]\n\n"
        "[patches.integrity]\n\"sys.patch\" = \""
        + _sha(eng["patch_text"].encode()) + "\"\n\n"
        "[patches.expected_files]\n\"magenta_rt/jax/system.py\" = \""
        + _sha(eng["content_patched"].encode()) + "\"\n",
        encoding="utf-8",
    )
    r = _run_prepare(monkeypatch, tmp_path, target, bad_manifest, eng["patches"])
    assert r.returncode == 1
    assert "obtener el motor" in r.stderr
    assert "no aplica" not in r.stderr
    # No se anuncia una preparación correcta ni se crea un motor parcial.
    assert not target.exists()
