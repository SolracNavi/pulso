"""Despliegue del cliente ligero.

Simula `ssh` y `rsync` localmente (ninguna conexión a equipos reales). Verifica
que `deploy-client.sh` usa la instalación CLIENT reproducible, expande `~` en el
equipo remoto, sincroniza `configs/` y soporta rutas con espacios.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _fake_ssh(remote_home: Path) -> Path:
    d = remote_home.parent / "bin"
    d.mkdir(parents=True, exist_ok=True)
    ssh = d / "ssh-falso"
    ssh.write_text(
        '#!/usr/bin/env bash\n'
        '# ssh falso: ejecuta en local dentro del HOME remoto simulado. Usa un\n'
        '# shell (bash -c "$*") para que rsync y `~` se expandan como en un ssh real.\n'
        '[ "${1:-}" = "-l" ] && shift 2\n'
        'host="$1"; shift\n'
        'cd "$FAKE_HOME" || exit 1\n'
        'exec env -i PATH=/usr/bin:/bin HOME="$FAKE_HOME" /bin/bash -c "$*"\n'
    )
    ssh.chmod(0o755)
    return ssh


def _deploy_repo(tmp_path: Path) -> Path:
    """Repositorio mínimo con `install.sh` simulado (sin uv/red) y el deploy real."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "configs").mkdir()
    (repo / "client").mkdir()
    (repo / "transport").mkdir()
    (repo / "audio").mkdir()
    # install.sh simulado: registra que fue invocado y termina bien.
    (repo / "install.sh").write_text(
        '#!/usr/bin/env bash\n'
        'echo "invocado: $*" >> "$PWD/.deploy-invocado"\n'
        'exit 0\n'
    )
    (repo / "install.sh").chmod(0o755)
    # resolve-python.sh simulado: devuelve /bin/true (la verificación no importa módulos).
    (repo / "scripts" / "resolve-python.sh").write_text(
        '#!/usr/bin/env bash\necho /bin/true\n'
    )
    (repo / "scripts" / "resolve-python.sh").chmod(0o755)
    # deploy-client.sh real (objeto de la prueba).
    (repo / "scripts" / "deploy-client.sh").write_text(
        (REPO / "scripts" / "deploy-client.sh").read_text()
    )
    (repo / "scripts" / "deploy-client.sh").chmod(0o755)
    # Marcadores que deben llegar al remoto.
    (repo / "configs" / "requirements-client.txt").write_text("# client\nnumpy==2.3.5\n")
    for pkg in ("client", "transport", "audio"):
        (repo / pkg / "__init__.py").write_text("")
    # Commit para que `git archive HEAD` funcione.
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t",
                    "-c", "user.name=t", "commit", "-qm", "init"], check=True)
    return repo


def _run_deploy(repo: Path, ssh: Path, remote_home: Path, *, root=None, cwd=None):
    env = dict(os.environ)
    env["PATH"] = "/usr/bin:/bin"
    env["HOME"] = str(remote_home.parent / "local-home")
    env["FAKE_HOME"] = str(remote_home)
    env["MAGENTA_CLIENT_SSH"] = str(ssh)
    env["MAGENTA_CLIENT_HOST"] = "u@falso"
    if root is not None:
        env["MAGENTA_CLIENT_ROOT"] = root
    env["NO_COLOR"] = "1"
    (remote_home.parent / "local-home").mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [str(repo / "scripts" / "deploy-client.sh")],
        cwd=str(cwd or repo), env=env, capture_output=True, text=True, timeout=120,
    )


def test_a09_deploy_default_remote_home(monkeypatch, tmp_path):
    """Ruta por defecto (~/magenta-linux) se expande en el HOME remoto (no local)."""
    remote_home = tmp_path / "remoto"
    remote_home.mkdir(parents=True)
    repo = _deploy_repo(tmp_path)
    ssh = _fake_ssh(remote_home)
    # El fake ssh usa FAKE_HOME; hay que pasarlo por entorno en el comando real.
    env = dict(os.environ)
    env["PATH"] = "/usr/bin:/bin"
    env["HOME"] = str(tmp_path / "local-home")
    env["FAKE_HOME"] = str(remote_home)
    env["MAGENTA_CLIENT_SSH"] = str(ssh)
    env["MAGENTA_CLIENT_HOST"] = "u@falso"
    env["NO_COLOR"] = "1"
    (tmp_path / "local-home").mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(repo / "scripts" / "deploy-client.sh")],
                       cwd=str(repo), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    target = remote_home / "magenta-linux"
    assert (target / "configs" / "requirements-client.txt").exists()
    assert (target / ".deploy-invocado").exists()
    assert "--client --yes" in (target / ".deploy-invocado").read_text()
    # No debe crear nada en el HOME local.
    assert not (tmp_path / "local-home" / "magenta-linux").exists()


def test_a09_deploy_absolute_path_with_spaces(tmp_path):
    """Ruta absoluta con espacios se despliega correctamente."""
    remote_home = tmp_path / "remoto"
    remote_home.mkdir(parents=True)
    repo = _deploy_repo(tmp_path)
    ssh = _fake_ssh(remote_home)
    root = str(remote_home / "dir con espacios")
    env = dict(os.environ)
    env["PATH"] = "/usr/bin:/bin"
    env["HOME"] = str(tmp_path / "local-home")
    env["FAKE_HOME"] = str(remote_home)
    env["MAGENTA_CLIENT_SSH"] = str(ssh)
    env["MAGENTA_CLIENT_HOST"] = "u@falso"
    env["MAGENTA_CLIENT_ROOT"] = root
    env["NO_COLOR"] = "1"
    (tmp_path / "local-home").mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(repo / "scripts" / "deploy-client.sh")],
                       cwd=str(repo), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    target = Path(root)
    assert (target / "configs" / "requirements-client.txt").exists()
    assert (target / ".deploy-invocado").exists()


def test_a09_deploy_error_host_missing(tmp_path):
    """Sin MAGENTA_CLIENT_HOST, el script falla con mensaje claro."""
    repo = _deploy_repo(tmp_path)
    env = dict(os.environ)
    env["PATH"] = "/usr/bin:/bin"
    env.pop("MAGENTA_CLIENT_HOST", None)
    env["MAGENTA_CLIENT_SSH"] = str(tmp_path / "ssh-falso")
    env["NO_COLOR"] = "1"
    r = subprocess.run([str(repo / "scripts" / "deploy-client.sh")],
                       cwd=str(repo), env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 1
    assert "MAGENTA_CLIENT_HOST" in r.stderr
