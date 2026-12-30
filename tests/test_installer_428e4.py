"""Correcciones finales del instalador.

Cubre los cuatro defectos prioritarios de una revisión interna y las
correcciones complementarias autorizadas:

- Resolución consistente del intérprete de ``models.sh`` (venv de la ranura
  en Ubuntu 22.04, sin depender de uv global ni del PATH personal).
- ``--repair`` conserva la versión ACTIVA tras un rollback (no reinstala la
  última versión en silencio).
- Normalización de rutas y guardián anti-recursión en ``lib-mode.sh``.
- Las comprobaciones de imports usan el código de la ranura (``-P``), no el
  directorio de trabajo.
- El informe de desinstalación distingue completa / residuos ajenos / error.
- ``record_owned_assets`` registra solo lo creado por el instalador.

Todo hermético: directorios temporales, HOME/XDG/MAGENTA_INSTALL_ROOT aislados y
herramientas simuladas. Ninguna prueba toca la instalación productiva.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _fake_uv(tmp: Path) -> Path:
    d = tmp / 'bin'
    d.mkdir(parents=True, exist_ok=True)
    uv = d / 'uv'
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
        'if [ "$1" = "pip" ]; then exit 0; fi\n'
        'if [ "$1" = "sync" ]; then exit 0; fi\n'
        'exit 1\n',
        encoding='utf-8')
    uv.chmod(0o755)
    return d


def _client_repo(tmp: Path, marker: str) -> Path:
    root = tmp / f'repo-{marker}'
    for f in ('install.sh', 'scripts/install-lib.sh', 'configs/requirements-client.txt'):
        dst = root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f, dst)
    (root / 'client').mkdir()
    (root / 'client' / '__init__.py').write_text('')
    (root / 'client' / 'marker.txt').write_text(marker)
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _minimal_install_repo(tmp: Path) -> Path:
    root = tmp / 'repo-install'
    for f in ('install.sh', 'scripts/install-lib.sh'):
        dst = root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f, dst)
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _run(tmp, repo, *args, root=None, env_extra=None, cwd=None, timeout=300):
    _fake_uv(tmp)
    instalador = Path(root) if root else tmp / 'instalador'
    env = {
        'PATH': str(tmp / 'bin') + ':/usr/bin:/bin',
        'HOME': str(tmp / 'home'),
        'MAGENTA_INSTALL_ROOT': str(instalador),
        'PYTHONDONTWRITEBYTECODE': '1',
        'NO_COLOR': '1',
    }
    if env_extra:
        env.update(env_extra)
    for d in (tmp / 'home', instalador):
        d.mkdir(parents=True, exist_ok=True)
    return subprocess.run([str(repo / 'install.sh'), *args], cwd=str(cwd or repo),
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout)


def _managed(tmp: Path, root=None) -> Path:
    return (Path(root) if root else tmp / 'instalador') / 'magenta-linux'


def _marker(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / '.owner.json').write_text(json.dumps({
        'schema': 1, 'product': 'magenta-linux', 'installer_version': '4.2.8'}))


def _source_lib(tmp, snippet, *, env_extra=None):
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp / 'home'),
        'NO_COLOR': '1',
        'ROOT': str(REPO),
    }
    if env_extra:
        env.update(env_extra)
    (tmp / 'home').mkdir(parents=True, exist_ok=True)
    return subprocess.run(['bash', '-c', f'. "$ROOT/scripts/install-lib.sh"\n{snippet}'],
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=120)


# --------------------------------------------------------------------------- #
# Resolución del intérprete de models.sh
# --------------------------------------------------------------------------- #
def test_f01_models_uses_slot_venv_when_system_python_lacks_tomllib(tmp_path):
    """Con un ``python3`` del sistema SIN ``tomllib`` y una ranura con
    Python compatible, ``models.sh`` usa el venv de la propia ranura."""
    install = tmp_path / 'install'
    slot = install / 'magenta-linux' / 'slots' / 'S'
    app = slot / 'app'
    (app / 'scripts').mkdir(parents=True)
    (app / 'model_management').mkdir()
    (app / 'model_management' / '__init__.py').write_text('')
    (app / 'model_management' / 'cli.py').write_text(
        "import sys\nprint('MODELS_USING_SLOT_PYTHON:' + sys.executable)\n")
    venv = slot / '.venv' / 'bin'
    venv.mkdir(parents=True)
    slot_py = venv / 'python'
    slot_py.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n', encoding='utf-8')
    slot_py.chmod(0o755)
    # python3 del sistema "sin tomllib" (cualquier uso devuelve error).
    fakebin = tmp_path / 'fakebin'
    fakebin.mkdir()
    fake_py3 = fakebin / 'python3'
    fake_py3.write_text('#!/bin/sh\necho "no tomllib" >&2\nexit 1\n', encoding='utf-8')
    fake_py3.chmod(0o755)
    shutil.copy(REPO / 'scripts' / 'models.sh', app / 'scripts' / 'models.sh')
    shutil.copy(REPO / 'scripts' / 'lib-mode.sh', app / 'scripts' / 'lib-mode.sh')
    (app / 'scripts' / 'models.sh').chmod(0o755)
    env = {'PATH': str(fakebin) + ':/usr/bin:/bin', 'HOME': str(tmp_path / 'home'),
           'MAGENTA_INSTALL_ROOT': str(install), 'NO_COLOR': '1'}
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    r = subprocess.run([str(app / 'scripts' / 'models.sh'), 'status'],
                       cwd=str(tmp_path), env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=60)
    assert r.returncode == 0, r.stdout
    assert 'MODELS_USING_SLOT_PYTHON' in r.stdout


# --------------------------------------------------------------------------- #
# Normalización de rutas y guardián anti-recursión
# --------------------------------------------------------------------------- #
def _should_delegate(tmp, root, env_extra=None):
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(tmp / 'home'), 'NO_COLOR': '1',
           'ROOT': str(root)}
    if env_extra:
        env.update(env_extra)
    (tmp / 'home').mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        ['bash', '-c', f'. "{REPO / "scripts" / "lib-mode.sh"}"\nshould_delegate && echo DELEGA || echo NO_DELEGA'],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)


def test_f03_no_delegate_inside_slot_trailing_slash(tmp_path):
    mg = tmp_path / 'instalador' / 'magenta-linux'
    app = mg / 'slots' / 'A' / 'app'
    app.mkdir(parents=True)
    r = _should_delegate(tmp_path, app, env_extra={
        'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador') + '/'})
    assert r.returncode == 0, r.stdout
    assert 'NO_DELEGA' in r.stdout


def test_f03_no_delegate_inside_slot_xdg_trailing_slash(tmp_path):
    xdg = tmp_path / 'xdg'
    app = xdg / 'magenta-linux' / 'install' / 'magenta-linux' / 'slots' / 'A' / 'app'
    app.mkdir(parents=True)
    r = _should_delegate(tmp_path, app, env_extra={'XDG_DATA_HOME': str(xdg) + '/'})
    assert r.returncode == 0, r.stdout
    assert 'NO_DELEGA' in r.stdout


def test_f03_no_delegate_inside_slot_xdg_symlink(tmp_path):
    real = tmp_path / 'real'
    app = real / 'magenta-linux' / 'install' / 'magenta-linux' / 'slots' / 'A' / 'app'
    app.mkdir(parents=True)
    link = tmp_path / 'xdg-link'
    link.symlink_to(real, target_is_directory=True)
    r = _should_delegate(tmp_path, app, env_extra={'XDG_DATA_HOME': str(link)})
    assert r.returncode == 0, r.stdout
    assert 'NO_DELEGA' in r.stdout


def test_f03_delegated_guard_prevents_recursion(tmp_path):
    mg = tmp_path / 'instalador' / 'magenta-linux'
    (mg / 'slots' / 'A').mkdir(parents=True)
    os.symlink(mg / 'slots' / 'A', mg / 'current')
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    r = _should_delegate(tmp_path, checkout, env_extra={
        'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador'),
        'MAGENTA_DELEGATED': '1'})
    assert r.returncode == 0, r.stdout
    assert 'NO_DELEGA' in r.stdout


# --------------------------------------------------------------------------- #
# Verificación independiente del directorio de trabajo
# --------------------------------------------------------------------------- #
def test_f06_slot_py_isolated_from_cwd_and_pythonpath(tmp_path):
    """(mecanismo): ``-P`` + ``PYTHONPATH`` hacen que el paquete del
    directorio de trabajo (señuelo) y un ``PYTHONPATH`` heredado no ganen al
    código de la ranura."""
    app = tmp_path / 'app'
    (app / 'client').mkdir(parents=True)
    (app / 'client' / '__init__.py').write_text('')
    (app / 'client' / 'marker.py').write_text('ORIGEN = "ranura"\n')
    cwd = tmp_path / 'cwd'
    (cwd / 'client').mkdir(parents=True)
    (cwd / 'client' / '__init__.py').write_text('raise RuntimeError("señuelo importado")\n')
    code = 'import client.marker as m; print("ORIGEN=" + m.ORIGEN)'
    env = dict(os.environ)
    env['PYTHONPATH'] = str(app)
    r = subprocess.run([sys.executable, '-P', '-c', code],
                       cwd=str(cwd), env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert 'ORIGEN=ranura' in r.stdout


def test_f06_verify_client_ignores_cwd_decoy(tmp_path):
    """la verificación del cliente usa el código de la ranura
    aunque el directorio de trabajo contenga un paquete ``client/`` señuelo."""
    slot = tmp_path / 'slot'
    app = slot / 'app'
    for d in ('client', 'transport', 'audio'):
        shutil.copytree(REPO / d, app / d)
    (slot / '.venv' / 'bin').mkdir(parents=True)
    (slot / '.venv' / 'bin' / 'python').write_text(
        f'#!/bin/sh\nexec {sys.executable} "$@"\n', encoding='utf-8')
    (slot / '.venv' / 'bin' / 'python').chmod(0o755)
    # Directorio de trabajo con un paquete `client/` señuelo que falla al importar.
    cwd = tmp_path / 'cwd-senuelo'
    (cwd / 'client').mkdir(parents=True)
    (cwd / 'client' / '__init__.py').write_text('raise RuntimeError("señuelo importado")\n')
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path / 'home'), 'NO_COLOR': '1',
           'ROOT': str(REPO)}
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    snippet = f'verify_slot_client "{slot}" full'
    r = subprocess.run(
        ['bash', '-c', f'. "{REPO / "scripts" / "install-lib.sh"}"\n{snippet}'],
        cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=120)
    assert r.returncode == 0, r.stdout
    assert 'señuelo' not in r.stdout
    assert 'cliente verificado' in r.stdout


# --------------------------------------------------------------------------- #
# Repair conserva la versión activa tras un rollback
# --------------------------------------------------------------------------- #
def test_f02_repair_after_rollback_preserves_active_version(tmp_path):
    """Instalar A, B y C; rollback a A; dañar una dependencia de A; repair.
    El repair reconstruye A (código de la ranura activa), no C."""
    root = tmp_path / 'instalador'
    mg = _managed(tmp_path, root)
    repoA = _client_repo(tmp_path, 'A')
    repoB = _client_repo(tmp_path, 'B')
    repoC = _client_repo(tmp_path, 'C')
    rA = _run(tmp_path, repoA, '--client', '--yes', root=root)
    assert rA.returncode == 0, rA.stdout
    idA = Path(os.path.realpath(mg / 'current')).name
    rB = _run(tmp_path, repoB, '--client', '--yes', root=root)
    assert rB.returncode == 0, rB.stdout
    rC = _run(tmp_path, repoC, '--client', '--yes', root=root)
    assert rC.returncode == 0, rC.stdout
    rr = _run(tmp_path, repoC, '--rollback', idA, '--yes', root=root)
    assert rr.returncode == 0, rr.stdout
    slotA = Path(os.path.realpath(mg / 'current'))
    assert (slotA / 'app' / 'client' / 'marker.txt').read_text() == 'A'
    # Dañar una dependencia (venv) de A; el código de A permanece íntegro.
    py = slotA / '.venv' / 'bin' / 'python'
    py.write_text('#!/bin/sh\nexit 1\n', encoding='utf-8')
    py.chmod(0o755)
    rr2 = _run(tmp_path, repoC, '--client', '--repair', root=root)
    assert rr2.returncode == 0, rr2.stdout
    new_slot = Path(os.path.realpath(mg / 'current'))
    assert new_slot != slotA
    assert (new_slot / 'app' / 'client' / 'marker.txt').read_text() == 'A'


def test_f02_repair_refuses_when_active_slot_resources_missing(tmp_path):
    """Si la ranura activa no tiene recursos de recuperación íntegros, el
    repair se niega sin cambiar de versión (EXIT ≠ 0)."""
    root = tmp_path / 'instalador'
    mg = _managed(tmp_path, root)
    repo = _client_repo(tmp_path, 'A')
    r = _run(tmp_path, repo, '--client', '--yes', root=root)
    assert r.returncode == 0, r.stdout
    slot = Path(os.path.realpath(mg / 'current'))
    # Romper el lockfile de la ranura (recurso de recuperación).
    (slot / 'app' / 'configs' / 'requirements-client.txt').write_text('# roto\n')
    r2 = _run(tmp_path, repo, '--client', '--repair', root=root)
    assert r2.returncode != 0, r2.stdout
    assert 'no se puede reparar la versión activa' in r2.stdout


# --------------------------------------------------------------------------- #
# Informe de desinstalación
# --------------------------------------------------------------------------- #
def test_f07_uninstall_retry_reports_foreign_residues(tmp_path):
    """Cuando la desinstalación conserva residuos ajenos y el marcador, el
    informe lo declara (no un éxito genérico)."""
    root = tmp_path / 'instalador'
    mg = _managed(tmp_path, root)
    _marker(mg)
    slot = mg / 'slots' / 'S'
    (slot / '.venv' / 'bin').mkdir(parents=True)
    (slot / '.venv' / 'bin' / 'python').write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
    (slot / '.venv' / 'bin' / 'python').chmod(0o755)
    (slot / 'install.json').write_text(json.dumps({
        'product': 'magenta-linux', 'id': 'S', 'profile': 'client',
        'status': 'active', 'verification': 'ok'}))
    (mg / 'slots' / 'residuo-ajeno').mkdir(parents=True)
    (mg / 'slots' / 'residuo-ajeno' / 'dato.txt').write_text('ajeno')
    os.symlink(slot, mg / 'current')
    repo = _minimal_install_repo(tmp_path)
    r = _run(tmp_path, repo, '--uninstall', '--yes', root=root)
    assert r.returncode == 0, r.stdout
    assert 'componentes del programa retirados' in r.stdout
    assert 'residuos AJENOS' in r.stdout
    assert 'desinstalación COMPLETA' not in r.stdout
    assert (mg / 'slots' / 'residuo-ajeno' / 'dato.txt').read_text() == 'ajeno'
    assert (mg / '.owner.json').exists()


# --------------------------------------------------------------------------- #
# Record_owned_assets por diferencia de inventarios
# --------------------------------------------------------------------------- #
def test_f08_record_owned_assets_excludes_preexisting_user_files(tmp_path):
    """Los archivos ajenos que ya estaban en cache/ o tools/ antes de la
    instalación/reparación NO se inscriben como propios; solo lo creado ahora."""
    mg = tmp_path / 'instalador' / 'magenta-linux'
    (mg / 'cache' / 'mio').mkdir(parents=True)
    (mg / 'tools' / 'mio').mkdir(parents=True)
    (mg / 'cache' / 'mio' / 'importante.txt').write_text('ajeno')
    (mg / 'tools' / 'mio' / 'script.sh').write_text('ajeno')
    snippet = (
        'snapshot_owned_inventory\n'
        'mkdir -p "$MG_ROOT/cache/uv"\n'
        'echo wheel > "$MG_ROOT/cache/uv/owned-wheel.whl"\n'
        'record_owned_assets\n'
        'run_py "$(owned_manifest_path)" <<\'PY\'\n'
        'import json,sys\n'
        'd=json.load(open(sys.argv[1]))\n'
        'print("\\n".join(sorted(d.get("files", []))))\n'
        'PY\n'
    )
    r = _source_lib(tmp_path, snippet,
                    env_extra={'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')})
    assert r.returncode == 0, r.stdout
    files = r.stdout.splitlines()
    assert 'cache/uv/owned-wheel.whl' in files
    assert 'cache/mio/importante.txt' not in files
    assert 'tools/mio/script.sh' not in files
