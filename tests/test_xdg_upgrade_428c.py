"""Arquitectura XDG, código por ranura y
actualización real.

Herméticas: HOME/XDG/tmp aislados, `uv` simulado y copias desechables. Verifican
que el código se copia a cada ranura (independencia del checkout), que el directorio
de instalación por defecto es XDG, y que un cambio de solo código produce una
ranura nueva y el rollback restaura efectivamente el código anterior.
"""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _source_lib(tmp_path, snippet: str, *, env_extra=None):
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp_path / 'home'),
        'NO_COLOR': '1',
        'ROOT': str(REPO),
    }
    if env_extra:
        env.update(env_extra)
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        ['bash', '-c', f'. "$ROOT/scripts/install-lib.sh"\n{snippet}'],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        timeout=120,
    )


def _fake_uv(tmp_path: Path) -> Path:
    d = tmp_path / 'bin'
    d.mkdir(parents=True, exist_ok=True)
    uv = d / 'uv'
    uv.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.6.6"; exit 0; fi\n'
        'if [ "$1" = "venv" ]; then\n'
        '  p=""; for a in "$@"; do p="$a"; done\n'
        '  mkdir -p "$p/bin"\n'
        '  printf "#!/bin/sh\\\\nexit 0\\\\n" > "$p/bin/python"\n'
        '  chmod +x "$p/bin/python"\n'
        '  exit 0\n'
        'fi\n'
        'if [ "$1" = "pip" ]; then exit 0; fi\n'
        'if [ "$1" = "sync" ]; then exit 0; fi\n'
        'exit 1\n'
    )
    uv.chmod(0o755)
    return d


def _client_repo(tmp_path: Path, marker: str) -> Path:
    """Repositorio mínimo con código CLIENT distribuible distinguible."""
    root = tmp_path / 'repo'
    (root / 'scripts').mkdir(parents=True)
    (root / 'configs').mkdir()
    (root / 'client').mkdir()
    for f in ('install.sh', 'scripts/install-lib.sh', 'configs/requirements-client.txt'):
        src, dst = REPO / f, root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy(src, dst)
    (root / 'client' / '__init__.py').write_text('')
    (root / 'client' / 'marker.txt').write_text(marker)
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _run(tmp_path, repo, *args):
    env = {
        'PATH': str(_fake_uv(tmp_path)) + ':/usr/bin:/bin',
        'HOME': str(tmp_path / 'home'),
        'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'NO_COLOR': '1',
    }
    for d in (tmp_path / 'home', tmp_path / 'instalador'):
        d.mkdir(parents=True, exist_ok=True)
    return subprocess.run([str(repo / 'install.sh'), *args], cwd=str(repo),
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=180)


def _realpath(root: Path, name='current') -> str:
    return os.path.realpath(root / name)


# ---------------------------------------------------------------------------
# Código por ranura (independencia del checkout)
# ---------------------------------------------------------------------------

def test_install_code_copies_self_contained_code(tmp_path):
    slot = tmp_path / 'slot'
    r = _source_lib(tmp_path, f'install_code "{slot}"')
    assert r.returncode == 0, r.stdout
    app = slot / 'app'
    for rel in ('server/app.py', 'client/control.py', 'transport/channel.py',
                'model_management/paths.py', 'frontend/index.html',
                'configs/models-manifest.toml', 'scripts/start-server.sh'):
        assert (app / rel).exists(), rel
    # Importación funcional desde la COPIA (no desde el checkout).
    code = (f"import sys; sys.path.insert(0, {str(app)!r}); "
            "import transport.channel, client.control, model_management.paths; "
            "print('OK')")
    r2 = subprocess.run([sys.executable, '-c', code], capture_output=True,
                        text=True, timeout=60, cwd=str(tmp_path))
    assert r2.returncode == 0, r2.stderr
    assert 'OK' in r2.stdout


def test_xdg_install_root_default(tmp_path):
    home = tmp_path / 'home'
    xdg = tmp_path / 'xdg-data'
    r = _source_lib(
        tmp_path, 'echo "MG_ROOT=$MG_ROOT"',
        env_extra={'HOME': str(home), 'XDG_DATA_HOME': str(xdg)},
    )
    assert r.returncode == 0, r.stdout
    assert f'MG_ROOT={xdg}/magenta-linux/install/magenta-linux' in r.stdout


def test_xdg_recordings_default(monkeypatch, tmp_path):
    import server.paths as sp
    monkeypatch.delenv('MAGENTA_RECORDINGS_DIR', raising=False)
    monkeypatch.delenv('XDG_DATA_HOME', raising=False)
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    expected = tmp_path / 'home' / '.local' / 'share' / 'magenta-linux' / 'recordings'
    assert sp.recordings_dir() == expected


def test_x11b_recordings_honors_xdg_data_home(monkeypatch, tmp_path):
    """X11b: el servidor respeta XDG_DATA_HOME para las grabaciones (no lo ignora)."""
    import server.paths as sp
    monkeypatch.delenv('MAGENTA_RECORDINGS_DIR', raising=False)
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'xdg'))
    expected = tmp_path / 'xdg' / 'magenta-linux' / 'recordings'
    assert sp.recordings_dir() == expected


# ---------------------------------------------------------------------------
# Actualización real entre versiones (código por ranura + rollback)
# ---------------------------------------------------------------------------

def test_code_only_change_detected_and_rollback_restores_code(tmp_path):
    repo = _client_repo(tmp_path, 'A')
    r1 = _run(tmp_path, repo, '--client', '--yes')
    assert r1.returncode == 0, r1.stdout
    mg = tmp_path / 'instalador' / 'magenta-linux'
    slot1 = Path(_realpath(mg))
    assert (slot1 / 'app' / 'client' / 'marker.txt').read_text() == 'A'
    meta1 = json.loads((slot1 / 'install.json').read_text())
    assert meta1.get('code_identity')

    # Cambio de SOLO código (sin dependencias ni motor): marker A -> B.
    (repo / 'client' / 'marker.txt').write_text('B')
    r2 = _run(tmp_path, repo, '--client', '--yes')
    assert r2.returncode == 0, r2.stdout
    assert 'Nada que hacer' not in r2.stdout
    slot2 = Path(_realpath(mg))
    assert slot2 != slot1
    assert (slot2 / 'app' / 'client' / 'marker.txt').read_text() == 'B'

    # Rollback: activa la ranura anterior y restaura el código A.
    r3 = _run(tmp_path, repo, '--rollback', '--yes')
    assert r3.returncode == 0, r3.stdout
    assert Path(_realpath(mg)) == slot1
    assert (Path(_realpath(mg)) / 'app' / 'client' / 'marker.txt').read_text() == 'A'


def test_rollback_three_slots_restores_previous(tmp_path):
    """Con tres ranuras, el rollback restaura la ANTERIOR (no la más antigua)."""
    repo = _client_repo(tmp_path, 'A')
    _run(tmp_path, repo, '--client', '--yes')           # slot1 = A
    (repo / 'client' / 'marker.txt').write_text('B')
    _run(tmp_path, repo, '--client', '--yes')           # slot2 = B
    (repo / 'client' / 'marker.txt').write_text('C')
    _run(tmp_path, repo, '--client', '--yes')           # slot3 = C
    mg = tmp_path / 'instalador' / 'magenta-linux'
    slot3 = Path(_realpath(mg))
    r = _run(tmp_path, repo, '--rollback', '--yes')
    assert r.returncode == 0, r.stdout
    now = Path(_realpath(mg))
    assert now != slot3
    # La ranura restaurada es B (la anterior), no A (la más antigua).
    assert (now / 'app' / 'client' / 'marker.txt').read_text() == 'B'


def test_launcher_resolves_current_dynamically(tmp_path):
    """el lanzador ejecuta el script de la ranura ACTIVA, no
    una fija: re-apuntar `current` cambia efectivamente lo que ejecuta."""
    mg = tmp_path / 'instalador' / 'magenta-linux'
    for name in ('A', 'B'):
        slot = mg / 'slots' / name
        (slot / 'app' / 'scripts').mkdir(parents=True)
        (slot / 'app' / 'scripts' / 'start-client.sh').write_text(
            f'#!/usr/bin/env bash\necho "RAN-{name}"\n', encoding='utf-8')
        (slot / 'app' / 'scripts' / 'start-client.sh').chmod(0o755)
    os.symlink(mg / 'slots' / 'A', mg / 'current')
    bindir = tmp_path / 'bin'
    r = _source_lib(
        tmp_path,
        f'install_launchers "{bindir}" "dummy"',
        env_extra={'HOME': str(tmp_path / 'home'),
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')},
    )
    assert r.returncode == 0, r.stdout
    launcher = bindir / 'magenta-client'
    assert launcher.exists()
    env = {'HOME': str(tmp_path / 'home'), 'PATH': '/usr/bin:/bin',
           'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'), 'NO_COLOR': '1'}
    r1 = subprocess.run([str(launcher)], env=env, capture_output=True, text=True,
                        timeout=60)
    assert r1.returncode == 0, r1.stdout + r1.stderr
    assert 'RAN-A' in r1.stdout
    # Re-apuntar `current` a B y volver a ejecutar: debe ejecutar B.
    os.unlink(mg / 'current')
    os.symlink(mg / 'slots' / 'B', mg / 'current')
    r2 = subprocess.run([str(launcher)], env=env, capture_output=True, text=True,
                        timeout=60)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert 'RAN-B' in r2.stdout
    assert 'RAN-A' not in r2.stdout


def test_uninstall_preserves_xdg_recordings(tmp_path):
    """La desinstalación conserva las grabaciones XDG (MAGENTA_RECORDINGS_DIR)."""
    repo = _client_repo(tmp_path, 'A')
    rec = tmp_path / 'xdg-recordings'
    (rec / 'projects').mkdir(parents=True)
    (rec / 'projects' / 'p.json').write_text('{"id":"aa11"}')
    env = {
        'PATH': str(_fake_uv(tmp_path)) + ':/usr/bin:/bin',
        'HOME': str(tmp_path / 'home'),
        'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
        'MAGENTA_RECORDINGS_DIR': str(rec),
        'PYTHONDONTWRITEBYTECODE': '1',
        'NO_COLOR': '1',
    }
    for d in (tmp_path / 'home', tmp_path / 'instalador'):
        d.mkdir(parents=True, exist_ok=True)
    r1 = subprocess.run([str(repo / 'install.sh'), '--client', '--yes'],
                        cwd=str(repo), env=env, capture_output=True, text=True,
                        timeout=180)
    assert r1.returncode == 0, r1.stdout
    r2 = subprocess.run([str(repo / 'install.sh'), '--uninstall', '--yes'],
                        cwd=str(repo), env=env, capture_output=True, text=True,
                        timeout=180)
    assert r2.returncode == 0, r2.stdout
    assert (rec / 'projects' / 'p.json').read_text() == '{"id":"aa11"}'


# ---------------------------------------------------------------------------
# Rollback por identificador y listado de versiones
# ---------------------------------------------------------------------------

def _slot_marker(mg: Path, slot_name: str) -> str:
    return (mg / 'slots' / slot_name / 'app' / 'client' / 'marker.txt').read_text()


def test_d09_rollback_by_id_selects_arbitrary_version(tmp_path):
    """Con tres versiones A/B/C se puede seleccionar cualquiera por id."""
    repo = _client_repo(tmp_path, 'A')
    _run(tmp_path, repo, '--client', '--yes')           # slot A
    (repo / 'client' / 'marker.txt').write_text('B')
    _run(tmp_path, repo, '--client', '--yes')           # slot B
    (repo / 'client' / 'marker.txt').write_text('C')
    _run(tmp_path, repo, '--client', '--yes')           # slot C
    mg = tmp_path / 'instalador' / 'magenta-linux'

    slots = {}
    for d in (mg / 'slots').iterdir():
        if (d / 'app' / 'client' / 'marker.txt').exists():
            slots[(d / 'app' / 'client' / 'marker.txt').read_text()] = d.name
    assert set(slots) == {'A', 'B', 'C'}

    # C -> A (salto no contiguo), A -> B, B -> C.
    for target in ('A', 'B', 'C'):
        r = _run(tmp_path, repo, '--rollback', slots[target], '--yes')
        assert r.returncode == 0, r.stdout
        assert (Path(_realpath(mg)) / 'app' / 'client' / 'marker.txt').read_text() == target


def test_d09_rollback_unknown_id_fails(tmp_path):
    """Un identificador inexistente no activa nada y termina con error."""
    repo = _client_repo(tmp_path, 'A')
    _run(tmp_path, repo, '--client', '--yes')
    r = _run(tmp_path, repo, '--rollback', 'NOEXISTE-1', '--yes')
    assert r.returncode != 0
    assert 'no existe la versión' in r.stdout


def test_d09_rollback_active_id_fails(tmp_path):
    """Restaurar la versión ya activa se rechaza."""
    repo = _client_repo(tmp_path, 'A')
    _run(tmp_path, repo, '--client', '--yes')
    mg = tmp_path / 'instalador' / 'magenta-linux'
    active = os.path.realpath(mg / 'current')
    active_id = os.path.basename(active)
    r = _run(tmp_path, repo, '--rollback', active_id, '--yes')
    assert r.returncode != 0
    assert 'ya es la activa' in r.stdout


def test_d09_list_versions(tmp_path):
    """--list-versions muestra perfil y la versión activa."""
    repo = _client_repo(tmp_path, 'A')
    _run(tmp_path, repo, '--client', '--yes')
    (repo / 'client' / 'marker.txt').write_text('B')
    _run(tmp_path, repo, '--client', '--yes')
    r = _run(tmp_path, repo, '--list-versions')
    assert r.returncode == 0, r.stdout
    assert 'perfil=client' in r.stdout
    assert 'activa' in r.stdout


# ---------------------------------------------------------------------------
# Administración independiente (magenta-install sin checkout)
# ---------------------------------------------------------------------------

def test_d19_magenta_install_without_checkout(tmp_path):
    """Magenta-install administra (status/verify/repair/uninstall) sin el
    checkout original."""
    repo = _client_repo(tmp_path, 'A')
    rec = tmp_path / 'xdg-recordings'
    (rec / 'projects').mkdir(parents=True)
    (rec / 'projects' / 'p.json').write_text('{"id":"aa11"}')
    env = {
        'PATH': str(_fake_uv(tmp_path)) + ':/usr/bin:/bin',
        'HOME': str(tmp_path / 'home'),
        'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
        'MAGENTA_RECORDINGS_DIR': str(rec),
        'PYTHONDONTWRITEBYTECODE': '1',
        'NO_COLOR': '1',
    }
    for d in (tmp_path / 'home', tmp_path / 'instalador'):
        d.mkdir(parents=True, exist_ok=True)
    r1 = subprocess.run([str(repo / 'install.sh'), '--client', '--yes'],
                        cwd=str(repo), env=env, capture_output=True, text=True,
                        timeout=180)
    assert r1.returncode == 0, r1.stdout

    # Retirar el checkout original: la administración debe seguir funcionando.
    import shutil
    shutil.rmtree(repo)

    mg = tmp_path / 'instalador' / 'magenta-linux'
    bin = tmp_path / 'home' / '.local' / 'bin'
    mg_install = bin / 'magenta-install'
    assert mg_install.exists()
    # El paquete de administración es independiente de las ranuras.
    assert (mg / 'admin' / 'install.sh').exists()

    r = subprocess.run([str(mg_install), '--status'],
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout
    assert 'Perfil:' in r.stdout and 'client' in r.stdout

    r = subprocess.run([str(mg_install), '--verify'],
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout

    # Dañar controladamente el intérprete de la ranura activa.
    cur = Path(os.path.realpath(mg / 'current'))
    venv_py = cur / '.venv' / 'bin' / 'python'
    venv_py.write_text('#!/bin/sh\nexit 1\n', encoding='utf-8')
    venv_py.chmod(0o755)

    # Reparar mediante magenta-install (sin checkout).
    r = subprocess.run([str(mg_install), '--client', '--repair', '--yes'],
                       env=env, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout

    # Desinstalar (dry-run y real) sin checkout.
    r = subprocess.run([str(mg_install), '--uninstall', '--dry-run'],
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout
    r = subprocess.run([str(mg_install), '--uninstall', '--yes'],
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout
    # Datos personales conservados.
    assert (rec / 'projects' / 'p.json').read_text() == '{"id":"aa11"}'
    assert not (tmp_path / 'home' / '.local' / 'bin' / 'magenta-install').exists()


def test_d19_admin_bundle_includes_dist_scripts(tmp_path):
    """El paquete de administración copia los scripts distribuibles, de modo
    que `code_identity` coincida con la instalada y un repair desde admin copie
    todo el código (no deje la ranura sin start-server.sh, etc.)."""
    r = _source_lib(
        tmp_path, 'install_admin_bundle',
        env_extra={
            'HOME': str(tmp_path / 'home'),
            'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
            'ROOT': str(REPO),
        },
    )
    assert r.returncode == 0, r.stdout
    admin = tmp_path / 'instalador' / 'magenta-linux' / 'admin'
    for s in ('start-server.sh', 'start-client.sh', 'start-jam.sh', 'stop-jam.sh',
              'stop.sh', 'status-jam.sh', 'resolve-python.sh', 'models.sh',
              'lib-process.sh'):
        assert (admin / 'scripts' / s).exists(), s
    assert (admin / 'install.sh').exists()
    assert (admin / 'scripts' / 'install-lib.sh').exists()
    assert (admin / 'scripts' / 'prepare-engine.sh').exists()


# ---------------------------------------------------------------------------
# Separación MODO USUARIO / MODO DESARROLLO
# ---------------------------------------------------------------------------

def test_d10_should_delegate_with_managed_install(tmp_path):
    """Con instalación administrada y ejecutando desde el checkout, se delega."""
    mg = tmp_path / 'instalador' / 'magenta-linux'
    (mg / 'slots' / 'A').mkdir(parents=True)
    os.symlink(mg / 'slots' / 'A', mg / 'current')
    r = _source_lib(
        tmp_path, 'should_delegate && echo DELEGA || echo NO_DELEGA',
        env_extra={'HOME': str(tmp_path / 'home'),
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')},
    )
    assert r.returncode == 0, r.stdout
    assert 'DELEGA' in r.stdout


def test_d10_no_delegate_inside_slot(tmp_path):
    """Ejecutando desde una ranura administrada no se delega."""
    mg = tmp_path / 'instalador' / 'magenta-linux'
    slot_app = mg / 'slots' / 'A' / 'app'
    slot_app.mkdir(parents=True)
    os.symlink(mg / 'slots' / 'A', mg / 'current')
    r = _source_lib(
        tmp_path, 'should_delegate && echo DELEGA || echo NO_DELEGA',
        env_extra={'HOME': str(tmp_path / 'home'),
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
                   'ROOT': str(slot_app)},
    )
    assert r.returncode == 0, r.stdout
    assert 'NO_DELEGA' in r.stdout


def test_d10_dev_mode_disables_delegation(tmp_path):
    """MAGENTA_DEV=1 fuerza el modo desarrollo (sin delegación)."""
    mg = tmp_path / 'instalador' / 'magenta-linux'
    (mg / 'slots' / 'A').mkdir(parents=True)
    os.symlink(mg / 'slots' / 'A', mg / 'current')
    r = _source_lib(
        tmp_path, 'should_delegate && echo DELEGA || echo NO_DELEGA',
        env_extra={'HOME': str(tmp_path / 'home'),
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
                   'MAGENTA_DEV': '1'},
    )
    assert r.returncode == 0, r.stdout
    assert 'NO_DELEGA' in r.stdout


def test_d10_start_client_delegates_to_launcher(tmp_path):
    """./scripts/start-client.sh desde el checkout delega en el
    lanzador público (magenta-client) cuando hay una instalación administrada."""
    mg = tmp_path / 'instalador' / 'magenta-linux'
    slot = mg / 'slots' / 'A'
    (slot / 'app' / 'scripts').mkdir(parents=True)
    os.symlink(slot, mg / 'current')
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    marker = tmp_path / 'delegated'
    launcher = bindir / 'magenta-client'
    launcher.write_text('#!/usr/bin/env bash\ntouch "' + str(marker) + '"\nexit 0\n',
                        encoding='utf-8')
    launcher.chmod(0o755)
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path / 'home'),
           'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
           'MAGENTA_BIN_DIR': str(bindir), 'NO_COLOR': '1'}
    r = subprocess.run([str(REPO / 'scripts' / 'start-client.sh')],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert marker.exists()  # delegó al lanzador, no ejecutó el checkout
    assert 'delegando en magenta-client' in (r.stdout + r.stderr)


# ---------------------------------------------------------------------------
# Dry-run sin efectos persistentes y engine_version
# ---------------------------------------------------------------------------

def test_d26_dry_run_does_not_create_install_root(tmp_path):
    """`--dry-run` de instalación no crea la raíz administrada."""
    repo = _client_repo(tmp_path, 'A')
    instalador = tmp_path / 'instalador'
    r = _run(tmp_path, repo, '--client', '--dry-run')
    assert r.returncode == 0, r.stdout
    assert not (instalador / 'magenta-linux').exists()
    assert not (instalador / 'magenta-linux' / '.owner.json').exists()


def test_d26_engine_version_read_correctly(tmp_path):
    """Engine_version se lee como tercera línea (declared_version), no vacío."""
    r = _source_lib(
        tmp_path,
        '{ read -r rev; read -r repo; read -r ver; } < <(read_toml "$ROOT/configs/engine-manifest.toml"); echo "rev=$rev ver=$ver"',
        env_extra={'HOME': str(tmp_path / 'home'), 'ROOT': str(REPO)},
    )
    assert r.returncode == 0, r.stdout
    assert 'ver=3.0.0' in r.stdout
    assert 'rev=2adbefaa' in r.stdout


def test_d26_write_metadata_sets_engine_version(tmp_path):
    """Write_metadata escribe engine_version (declared_version del motor)."""
    slot = tmp_path / 'slot'
    (slot / '.venv' / 'bin').mkdir(parents=True)
    (slot / '.venv' / 'bin' / 'python').write_text('#!/bin/sh\necho "Python 3.12.9"\n',
                                                   encoding='utf-8')
    (slot / '.venv' / 'bin' / 'python').chmod(0o755)
    snippet = (
        f'UV_BIN=/bin/true write_metadata "{slot}" active server\n'
        f'run_py "{slot}/install.json" <<\'PY\'\n'
        'import json,sys\nprint(json.load(open(sys.argv[1])).get("engine_version","EMPTY"))\n'
        'PY'
    )
    r = _source_lib(
        tmp_path, snippet,
        env_extra={'HOME': str(tmp_path / 'home'), 'ROOT': str(REPO),
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'inst')},
    )
    assert r.returncode == 0, r.stdout
    assert '3.0.0' in r.stdout
    assert 'EMPTY' not in r.stdout


# ---------------------------------------------------------------------------
# Regresiones de mutantes supervivientes (X15/X17/P-11b)
# ---------------------------------------------------------------------------

def test_x15_resolve_python_prefers_managed_over_checkout(tmp_path):
    """X15: resolve-python.sh prefiere el entorno ADMINISTRADO al .venv del
    checkout (el rollback no se invalida mezclando el código del checkout)."""
    repo = tmp_path / 'repo'
    (repo / '.venv' / 'bin').mkdir(parents=True)
    (repo / '.venv' / 'bin' / 'python').write_text('#!/bin/sh\necho "checkout-venv"\n',
                                                   encoding='utf-8')
    (repo / '.venv' / 'bin' / 'python').chmod(0o755)
    mg = tmp_path / 'instalador' / 'magenta-linux'
    (mg / 'current' / '.venv' / 'bin').mkdir(parents=True)
    (mg / 'current' / '.venv' / 'bin' / 'python').write_text('#!/bin/sh\necho "managed-venv"\n',
                                                             encoding='utf-8')
    (mg / 'current' / '.venv' / 'bin' / 'python').chmod(0o755)
    (mg / 'current' / 'install.json').write_text('{"profile":"client"}')
    import shutil
    (repo / 'scripts').mkdir()
    shutil.copy(REPO / 'scripts' / 'resolve-python.sh', repo / 'scripts' / 'resolve-python.sh')
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    env = {'HOME': str(tmp_path / 'home'), 'PATH': '/usr/bin:/bin',
           'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
           'PYTHON': 'python3'}
    r = subprocess.run([str(repo / 'scripts' / 'resolve-python.sh'), 'client'],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'magenta-linux/current/.venv/bin/python' in r.stdout
    assert 'repo/.venv' not in r.stdout


def test_x17_ensure_owned_root_refuses_foreign_content(tmp_path):
    """X17: ensure_owned_root no reclama un directorio con contenido ajeno."""
    mg = tmp_path / 'instalador' / 'magenta-linux'
    mg.mkdir(parents=True)
    (mg / 'ajeno.txt').write_text('ajeno', encoding='utf-8')
    r = _source_lib(
        tmp_path, 'ensure_owned_root; echo "EXIT=$?"',
        env_extra={'HOME': str(tmp_path / 'home'),
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')},
    )
    assert r.returncode != 0
    assert ('contenido' in r.stdout) or ('no se reclamará' in r.stdout)
    assert (mg / 'ajeno.txt').read_text() == 'ajeno'
    assert not (mg / '.owner.json').exists()


def test_p11b_repair_uses_fresh_cache(tmp_path):
    """P-11b: `install_deps` en modo repair usa la caché de reparación (no la
    compartida), de modo que una caché dañada no se reutiliza."""
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    log = tmp_path / 'uv-cache.log'
    uv = bindir / 'uv'
    uv.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.6.6"; exit 0; fi\n'
        'if [ "$1" = "venv" ]; then\n'
        '  p=""; for a in "$@"; do p="$a"; done\n'
        '  mkdir -p "$p/bin"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$p/bin/python"\n'
        '  chmod +x "$p/bin/python"\n'
        '  exit 0\n'
        'fi\n'
        'if [ "$1" = "pip" ] || [ "$1" = "sync" ]; then echo "${UV_CACHE_DIR:-NONE}" >> "'
        + str(log) + '"; exit 0; fi\n'
        'exit 1\n',
        encoding='utf-8')
    uv.chmod(0o755)
    slot = tmp_path / 'slot'
    snippet = f'UV_BIN="{uv}" install_deps "{slot}" client repair'
    r = _source_lib(
        tmp_path, snippet,
        env_extra={'HOME': str(tmp_path / 'home'), 'PATH': f'{bindir}:/usr/bin:/bin',
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')},
    )
    assert r.returncode == 0, r.stdout
    assert log.exists()
    assert 'cache-repair' in log.read_text()


def test_x21_status_flags_engine_identity_mismatch(tmp_path):
    """X21: `do_status` marca DIFIERE cuando engine_identity difiere (misma
    revisión): la identidad del motor participa en la comprobación de vigencia."""
    snippet = (
        'lock="$(lockfile_sha server)"\n'
        'code="$(code_identity)"\n'
        'mkdir -p "$MG_ROOT/slots/S/.venv/bin"\n'
        'printf \'#!/bin/sh\\nexit 0\\n\' > "$MG_ROOT/slots/S/.venv/bin/python"\n'
        'chmod +x "$MG_ROOT/slots/S/.venv/bin/python"\n'
        'run_py "$MG_ROOT/slots/S/install.json" "$lock" "$code" <<\'PY\'\n'
        'import json, sys\n'
        'json.dump({"product":"magenta-linux","id":"S","profile":"server",'
        '"status":"active","verification":"ok","lockfile_sha256":sys.argv[2],'
        '"code_identity":sys.argv[3],"engine_revision":"2adbefaa4d312f8f795deb201d239560e58370eb",'
        '"engine_identity":"0"*64,"installed_at":"2026-12-17T00:00:00+00:00",'
        '"project_revision":"test"}, open(sys.argv[1],"w"))\n'
        'PY\n'
        'ln -sfn "$MG_ROOT/slots/S" "$MG_ROOT/current"\n'
        'do_status'
    )
    r = _source_lib(
        tmp_path, snippet,
        env_extra={'HOME': str(tmp_path / 'home'), 'ROOT': str(REPO),
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')},
    )
    assert r.returncode == 0, r.stdout
    assert 'DIFIERE' in r.stdout


def test_x21_do_install_engine_identity_mismatch_builds_new_slot(tmp_path):
    """X21 (do_install): una ranura SERVER activa con la MISMA revisión y el
    MISMO lockfile pero ``engine_identity`` distinta NO se declara «Nada que
    hacer»: se reconstruye. El mutante elimina la comparación de engine_identity
    en ``do_install`` (:1333), no en ``do_status``."""
    snippet = (
        'mkdir -p "$MG_ROOT"\n'
        'write_owner_marker\n'
        'lock="$(lockfile_sha server)"\n'
        'code="$(code_identity)"\n'
        'mkdir -p "$MG_ROOT/slots/S/.venv/bin"\n'
        'printf \'#!/bin/sh\\nexit 0\\n\' > "$MG_ROOT/slots/S/.venv/bin/python"\n'
        'chmod +x "$MG_ROOT/slots/S/.venv/bin/python"\n'
        'run_py "$MG_ROOT/slots/S/install.json" "$lock" "$code" <<\'PY\'\n'
        'import json, sys\n'
        'json.dump({"product":"magenta-linux","id":"S","profile":"server",'
        '"status":"active","verification":"ok","lockfile_sha256":sys.argv[2],'
        '"code_identity":sys.argv[3],'
        '"engine_revision":"2adbefaa4d312f8f795deb201d239560e58370eb",'
        '"engine_identity":"0"*64,"installed_at":"2026-12-17T00:00:00+00:00",'
        '"project_revision":"test"}, open(sys.argv[1],"w"))\n'
        'PY\n'
        'ln -sfn "$MG_ROOT/slots/S" "$MG_ROOT/current"\n'
        'slot_functional() { return 0; }\n'
        'install_deps() { echo "BUILDING_NEW_SLOT"; }\n'
        'install_code() { :; }\n'
        'verify_slot() { :; }\n'
        'activate() { :; }\n'
        'ensure_uv() { UV_BIN=/bin/true; }\n'
        'resolve_python() { PYTHON_BIN=python3; PYTHON=python3; return 0; }\n'
        'prepare_engine() { :; }\n'
        'register_legacy_models() { :; }\n'
        'ensure_client_config() { :; }\n'
        'do_install server 0 1 ""\n'
    )
    r = _source_lib(
        tmp_path, snippet,
        env_extra={'HOME': str(tmp_path / 'home'), 'ROOT': str(REPO),
                   'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')},
    )
    assert r.returncode == 0, r.stdout
    assert 'Nada que hacer' not in r.stdout
    assert 'BUILDING_NEW_SLOT' in r.stdout


def test_p11b_do_repair_uses_fresh_cache(tmp_path):
    """P-11b (do_repair): ``./install.sh --client --repair`` reconstruye usando la
    caché de reparación (``cache-repair``), no la compartida. El mutante elimina
    el argumento ``repair`` en ``do_repair`` (:1438)."""
    repo = _client_repo(tmp_path, 'A')
    log = tmp_path / 'uv-cache.log'
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    uv = bindir / 'uv'
    uv.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.6.6"; exit 0; fi\n'
        'if [ "$1" = "venv" ]; then\n'
        '  p=""; for a in "$@"; do p="$a"; done\n'
        '  mkdir -p "$p/bin"\n'
        '  printf "#!/bin/sh\\nexit 0\\n" > "$p/bin/python"\n'
        '  chmod +x "$p/bin/python"\n'
        '  exit 0\n'
        'fi\n'
        'if [ "$1" = "pip" ] || [ "$1" = "sync" ]; then echo "${UV_CACHE_DIR:-NONE}" >> "'
        + str(log) + '"; exit 0; fi\n'
        'exit 1\n',
        encoding='utf-8')
    uv.chmod(0o755)
    instalador = tmp_path / 'instalador'
    env = {'PATH': str(bindir) + ':/usr/bin:/bin', 'HOME': str(tmp_path / 'home'),
           'MAGENTA_INSTALL_ROOT': str(instalador), 'PYTHONDONTWRITEBYTECODE': '1',
           'NO_COLOR': '1'}
    for d in (tmp_path / 'home', instalador):
        d.mkdir(parents=True, exist_ok=True)
    r1 = subprocess.run([str(repo / 'install.sh'), '--client', '--yes'],
                        cwd=str(repo), env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, timeout=180)
    assert r1.returncode == 0, r1.stdout
    r2 = subprocess.run([str(repo / 'install.sh'), '--client', '--repair'],
                        cwd=str(repo), env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, timeout=180)
    assert r2.returncode == 0, r2.stdout
    lines = log.read_text().splitlines()
    assert lines, 'uv no registró ninguna caché'
    assert any('cache-repair' in ln for ln in lines), lines


# ---------------------------------------------------------------------------
# Recuperación de caché administrada dañada
# ---------------------------------------------------------------------------

def test_d11_repair_replaces_managed_cache(tmp_path):
    """Tras un repair, la caché administrada dañada se sustituye por la
    reparada (una actualización posterior no reutiliza artefactos corruptos)."""
    mg = tmp_path / 'instalador' / 'magenta-linux'
    (mg / 'cache').mkdir(parents=True)
    (mg / 'cache-repair').mkdir(parents=True)
    (mg / 'cache' / 'corrupto.bin').write_text('CORRUPTO', encoding='utf-8')
    (mg / 'cache-repair' / 'integro.bin').write_text('INTEGRO', encoding='utf-8')
    # El archivo dañado es un recurso PROPIO registrado (propiedad de grano fino).
    (mg / '.owned.json').write_text(json.dumps({
        'schema': 1, 'product': 'magenta-linux', 'files': ['cache/corrupto.bin']}))
    r = _source_lib(
        tmp_path, 'replace_managed_cache_after_repair',
        env_extra={
            'HOME': str(tmp_path / 'home'),
            'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
        },
    )
    assert r.returncode == 0, r.stdout
    assert (mg / 'cache' / 'integro.bin').read_text() == 'INTEGRO'
    assert not (mg / 'cache' / 'corrupto.bin').exists()
    assert not (mg / 'cache-repair').exists()


def test_d11_repair_preserves_foreign_file_in_cache(tmp_path):
    """Al reparar la caché, un archivo AJENO en cache/ (no registrado
    como propio) se conserva; solo se sustituye lo propio."""
    mg = tmp_path / 'instalador' / 'magenta-linux'
    (mg / 'cache').mkdir(parents=True)
    (mg / 'cache-repair').mkdir(parents=True)
    (mg / 'cache' / 'corrupto.bin').write_text('CORRUPTO', encoding='utf-8')
    (mg / 'cache' / 'mio').mkdir(parents=True)
    (mg / 'cache' / 'mio' / 'importante.txt').write_text('ajeno', encoding='utf-8')
    (mg / 'cache-repair' / 'integro.bin').write_text('INTEGRO', encoding='utf-8')
    (mg / '.owned.json').write_text(json.dumps({
        'schema': 1, 'product': 'magenta-linux', 'files': ['cache/corrupto.bin']}))
    r = _source_lib(
        tmp_path, 'replace_managed_cache_after_repair',
        env_extra={
            'HOME': str(tmp_path / 'home'),
            'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
        },
    )
    assert r.returncode == 0, r.stdout
    assert (mg / 'cache' / 'integro.bin').read_text() == 'INTEGRO'
    assert not (mg / 'cache' / 'corrupto.bin').exists()
    assert (mg / 'cache' / 'mio' / 'importante.txt').read_text() == 'ajeno'
    assert not (mg / 'cache-repair').exists()


def test_d11_repair_does_not_touch_external_cache(tmp_path):
    """Una caché externa (UV_CACHE_DIR) no se toca; solo se limpia cache-repair."""
    mg = tmp_path / 'instalador' / 'magenta-linux'
    (mg / 'cache').mkdir(parents=True)
    (mg / 'cache-repair').mkdir(parents=True)
    (mg / 'cache' / 'corrupto.bin').write_text('CORRUPTO', encoding='utf-8')
    (mg / 'cache-repair' / 'integro.bin').write_text('INTEGRO', encoding='utf-8')
    external = tmp_path / 'external-cache'
    external.mkdir(parents=True)
    r = _source_lib(
        tmp_path, 'replace_managed_cache_after_repair',
        env_extra={
            'HOME': str(tmp_path / 'home'),
            'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
            'UV_CACHE_DIR': str(external),
        },
    )
    assert r.returncode == 0, r.stdout
    assert (mg / 'cache' / 'corrupto.bin').read_text() == 'CORRUPTO'  # intacta
    assert not (mg / 'cache-repair').exists()  # limpiada
    assert 'UV_CACHE_DIR' in r.stdout  # aviso explícito


# ---------------------------------------------------------------------------
# Avisos de recursos heredados
# ---------------------------------------------------------------------------

def test_d18_status_warns_legacy_library(tmp_path):
    """--status avisa de una biblioteca heredada sin migrar (sin copiarla)."""
    repo = _client_repo(tmp_path, 'A')
    (repo / 'recordings').mkdir()
    (repo / 'recordings' / 'p.wav').write_bytes(b'RIFF0000')
    r = _source_lib(
        tmp_path, 'report_legacy_resources',
        env_extra={
            'HOME': str(tmp_path / 'home'),
            'ROOT': str(repo),
            'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
            'MAGENTA_RECORDINGS_DIR': str(tmp_path / 'xdg-empty'),
        },
    )
    assert r.returncode == 0, r.stdout
    assert 'biblioteca heredada' in r.stdout
    assert '--migration-status' in r.stdout


def test_d18_status_warns_legacy_magenta(tmp_path):
    """--status avisa de una instalación .magenta antigua."""
    repo = _client_repo(tmp_path, 'A')
    (repo / '.magenta').mkdir()
    r = _source_lib(
        tmp_path, 'report_legacy_resources',
        env_extra={
            'HOME': str(tmp_path / 'home'),
            'ROOT': str(repo),
            'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
        },
    )
    assert r.returncode == 0, r.stdout
    assert 'instalación antigua' in r.stdout
    assert '.magenta' in r.stdout


def test_d18_status_no_legacy_when_clean(tmp_path):
    """Sin recursos heredados, no se emiten avisos (y no se crean directorios)."""
    repo = _client_repo(tmp_path, 'A')
    r = _source_lib(
        tmp_path, 'report_legacy_resources',
        env_extra={
            'HOME': str(tmp_path / 'home'),
            'ROOT': str(repo),
            'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
            'MAGENTA_RECORDINGS_DIR': str(tmp_path / 'xdg-empty'),
        },
    )
    assert r.returncode == 0, r.stdout
    assert 'biblioteca heredada' not in r.stdout
    assert 'instalación antigua' not in r.stdout
