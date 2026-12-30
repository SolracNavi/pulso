"""Integridad del instalador, recuperación y
protección de datos.

Cubre los hallazgos de una revisión interna dentro del alcance de
esta fase:

- rollback: selección inequívoca del destino; nunca sustituir una
  instalación sana por una inválida.
- desinstalación: marcador de propiedad + subdirectorio dedicado;
  conservar archivos ajenos.
- estado/verificación: registrar el fallo y no declarar "vigente" una
  instalación dañada.
- desinstalación transparente: informar eliminados/conservados.
- cobertura: `do_install` completo con `uv` simulado (sin red).

Todo es hermético: directorios temporales, HOME/XDG aislados y herramientas
simuladas. Ninguna prueba toca la instalación productiva ni datos reales.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
INSTALL = REPO / 'install.sh'


# --------------------------------------------------------------------------- #
# Utilidades de ejecución aislada
# --------------------------------------------------------------------------- #
def _run(args, *, tmp: Path, env_extra=None, path_extra=None, install=None, cwd=None):
    env = {
        'PATH': (path_extra + ':' if path_extra else '') + '/usr/bin:/bin',
        'HOME': str(tmp / 'home'),
        'MAGENTA_INSTALL_ROOT': str(tmp / 'instalador'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'NO_COLOR': '1',
    }
    if env_extra:
        env.update(env_extra)
    for d in (tmp / 'home', tmp / 'instalador'):
        d.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [str(install or INSTALL), *args], cwd=str(cwd or REPO), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
    )


def _managed(tmp: Path) -> Path:
    return tmp / 'instalador' / 'magenta-linux'


def _marker(root: Path, *, schema=1, product='magenta-linux') -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / '.owner.json').write_text(json.dumps({'schema': schema, 'product': product}))


def _slot(root: Path, sid: str, profile: str, *, status='active', verification='ok',
          py_exit=0, product='magenta-linux') -> Path:
    slot = root / 'slots' / sid
    bin_dir = slot / '.venv' / 'bin'
    bin_dir.mkdir(parents=True)
    py = bin_dir / 'python'
    py.write_text(f'#!/bin/sh\nexit {py_exit}\n')
    py.chmod(0o755)
    (slot / 'install.json').write_text(json.dumps({
        'product': product,
        'id': sid,
        'profile': profile,
        'status': status,
        'verification': verification,
        'python': '3.12.9',
        'uv_version': '0.6.6',
        'installer_version': '4.2.8',
        'lockfile_sha256': 'deadbeef',
        'engine_revision': '2adbefaa4d312f8f795deb201d239560e58370eb',
        'engine_version': '3.0.0',
        'installed_at': '2026-12-17T00:00:00+00:00',
        'project_revision': 'test',
    }))
    return slot


def _activate(root: Path, slot: Path) -> None:
    cur = root / 'current'
    if cur.is_symlink() or cur.exists():
        cur.unlink()
    cur.symlink_to(slot)


def _realpath(root: Path, name='current') -> str:
    return os.path.realpath(root / name)


def _sha256_of(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# rollback seguro
# --------------------------------------------------------------------------- #
def test_rollback_single_slot_fails_cleanly(tmp_path):
    """Con una sola ranura no hay `tpath: unbound variable`; EXIT≠0 y sin cambios."""
    root = _managed(tmp_path)
    s1 = _slot(root, '20261217T010000-1', 'server')
    _activate(root, s1)
    r = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r.returncode != 0
    assert 'unbound variable' not in r.stdout
    assert 'no hay una ranura anterior válida' in r.stdout
    assert _realpath(root) == os.path.realpath(s1)


def test_rollback_broken_newer_is_not_activated(tmp_path):
    """Escenario: activa buena (antigua) + actualización fallida (nueva).
    El rollback NO debe activar la rota; conserva `current` y devuelve EXIT≠0."""
    root = _managed(tmp_path)
    good = _slot(root, '20261217T010000-1', 'client')
    broken = _slot(root, '20261217T010400-3', 'client', status='preparing',
                   verification='pending')
    _activate(root, good)
    r = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r.returncode != 0
    assert _realpath(root) == os.path.realpath(good)
    assert _realpath(root) != os.path.realpath(broken)


def test_rollback_announced_target_matches_activated(tmp_path):
    """El destino anunciado coincide exactamente con el destino activado."""
    root = _managed(tmp_path)
    s1 = _slot(root, '20261217T010000-1', 'server')
    s2 = _slot(root, '20261217T010500-2', 'server')
    _activate(root, s2)
    r = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r.returncode == 0, r.stdout
    assert 'Se restaurará la versión: 20261217T010000-1' in r.stdout
    assert 'Restaurada la versión: 20261217T010000-1' in r.stdout
    assert _realpath(root) == os.path.realpath(s1)


def test_rollback_skips_damaged_candidate_keeps_current(tmp_path):
    """Una alternativa estructuralmente activa pero funcionalmente dañada se
    descarta; si no queda ninguna válida, se conserva `current` (EXIT≠0)."""
    root = _managed(tmp_path)
    good = _slot(root, '20261217T010000-1', 'client')
    damaged = _slot(root, '20261217T010500-2', 'client', py_exit=1)
    _activate(root, good)
    r = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r.returncode != 0
    assert 'no superó la comprobación funcional' in r.stdout
    assert _realpath(root) == os.path.realpath(good)


def test_rollback_picks_valid_over_damaged(tmp_path):
    """Con una alternativa dañada y otra válida, se restaura la válida."""
    root = _managed(tmp_path)
    s1 = _slot(root, '20261217T010000-1', 'server')
    damaged = _slot(root, '20261217T010300-3', 'server', py_exit=1)
    s2 = _slot(root, '20261217T010500-2', 'server')
    _activate(root, s2)
    r = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r.returncode == 0, r.stdout
    assert _realpath(root) == os.path.realpath(s1)


def test_rollback_ignores_missing_and_corrupt_metadata(tmp_path):
    """Entradas sin install.json o con install.json corrupto no son candidatas."""
    root = _managed(tmp_path)
    s1 = _slot(root, '20261217T010000-1', 'server')
    # directorio sin metadatos
    (root / 'slots' / '20261217T010400-4').mkdir(parents=True)
    # metadatos corruptos
    bad = root / 'slots' / '20261217T010300-3'
    (bad / '.venv' / 'bin').mkdir(parents=True)
    (bad / '.venv' / 'bin' / 'python').write_text('#!/bin/sh\nexit 0\n')
    (bad / '.venv' / 'bin' / 'python').chmod(0o755)
    (bad / 'install.json').write_text('{ no es json [')
    _activate(root, s1)
    r = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r.returncode != 0
    assert _realpath(root) == os.path.realpath(s1)


def test_rollback_ignores_venv_without_interpreter(tmp_path):
    """Una ranura activa pero sin intérprete no es candidata."""
    root = _managed(tmp_path)
    s1 = _slot(root, '20261217T010000-1', 'server')
    noint = _slot(root, '20261217T010300-3', 'server')
    shutil.rmtree(noint / '.venv')
    _activate(root, s1)
    r = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r.returncode != 0
    assert _realpath(root) == os.path.realpath(s1)


def test_rollback_repeated_always_lands_on_valid_slot(tmp_path):
    root = _managed(tmp_path)
    s1 = _slot(root, '20261217T010000-1', 'server')
    s2 = _slot(root, '20261217T010500-2', 'server')
    _activate(root, s2)
    r1 = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r1.returncode == 0 and _realpath(root) == os.path.realpath(s1)
    r2 = _run(['--rollback', '--yes'], tmp=tmp_path)
    assert r2.returncode == 0 and _realpath(root) == os.path.realpath(s2)


# --------------------------------------------------------------------------- #
# estado y verificación realistas
# --------------------------------------------------------------------------- #
def test_verify_failure_is_recorded_and_status_reflects_it(tmp_path):
    root = _managed(tmp_path)
    broken = _slot(root, '20261217T010000-1', 'client', py_exit=1)
    _activate(root, broken)
    r = _run(['--verify'], tmp=tmp_path)
    assert r.returncode != 0
    assert 'verificación fallida' in r.stdout or 'fallida' in r.stdout
    # install.json registra el fallo.
    meta = json.loads((broken / 'install.json').read_text())
    assert meta['verification'] == 'failed'
    # --status ya no presenta la última verificación como exitosa.
    s = _run(['--status'], tmp=tmp_path)
    assert s.returncode == 0
    assert 'Verificación:  failed' in s.stdout
    assert 'dañada' in s.stdout


# --------------------------------------------------------------------------- #
# desinstalación segura (propiedad + conservación de datos ajenos)
# --------------------------------------------------------------------------- #
def _foreign_shared(tmp: Path) -> Path:
    d = tmp / 'disco'
    for rel in ('cache/fotos/boda.jpg', 'tmp/trabajo.odt',
                'tools/mis-scripts/backup.sh', 'slots/ruleta/partitura.pdf',
                'proyectos/a.txt'):
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f'dato personal {rel}')
    return d


def _inventory(files) -> dict:
    return {str(p): _sha256_of(p) for p in files}


def test_uninstall_shared_root_preserves_foreign_files(tmp_path):
    """Escenario: `MAGENTA_INSTALL_ROOT` apunta a un
    directorio compartido con `cache/`, `tmp/`, `tools/`, `slots/` ajenos."""
    d = _foreign_shared(tmp_path)
    root = d / 'magenta-linux'
    _marker(root)
    s1 = _slot(root, '20261217T010000-1', 'client')
    _activate(root, s1)
    (root / 'tools').mkdir()
    (root / 'tmp').mkdir()
    (root / 'cache').mkdir()

    foreign = [d / 'cache/fotos/boda.jpg', d / 'tmp/trabajo.odt',
               d / 'tools/mis-scripts/backup.sh', d / 'slots/ruleta/partitura.pdf',
               d / 'proyectos/a.txt']
    before = _inventory(foreign)

    r = _run(['--uninstall', '--yes'], tmp=tmp_path,
             env_extra={'MAGENTA_INSTALL_ROOT': str(d)})
    assert r.returncode == 0, r.stdout

    after = _inventory(foreign)
    assert after == before
    for f in foreign:
        assert f.exists(), f


def test_uninstall_without_install_preserves_foreign_dirs(tmp_path):
    """Sin instalación previa: `--uninstall` no borra `tmp/`/`cache/` ajenos."""
    d = tmp_path / 'personal'
    (d / 'tmp').mkdir(parents=True)
    (d / 'cache').mkdir()
    (d / 'tmp' / 'tesis.txt').write_text('tesis')
    (d / 'cache' / 'notas.txt').write_text('notas')
    r = _run(['--uninstall', '--yes'], tmp=tmp_path,
             env_extra={'MAGENTA_INSTALL_ROOT': str(d)})
    assert r.returncode == 0
    assert (d / 'tmp' / 'tesis.txt').read_text() == 'tesis'
    assert (d / 'cache' / 'notas.txt').read_text() == 'notas'


def test_uninstall_unmarked_managed_root_refuses(tmp_path):
    """Raíz administrada sin marcador → EXIT≠0 y nada se elimina."""
    d = tmp_path / 'disco'
    root = d / 'magenta-linux'
    root.mkdir(parents=True)
    (root / 'slots').mkdir()
    (root / 'slots' / 'ajeno.txt').write_text('ajeno')
    r = _run(['--uninstall', '--yes'], tmp=tmp_path,
             env_extra={'MAGENTA_INSTALL_ROOT': str(d)})
    assert r.returncode != 0
    assert 'marcador de propiedad' in r.stdout
    assert (root / 'slots' / 'ajeno.txt').read_text() == 'ajeno'


def test_uninstall_corrupt_marker_refuses(tmp_path):
    d = tmp_path / 'disco'
    root = d / 'magenta-linux'
    _marker(root, schema=999, product='otro')
    (root / 'slots').mkdir()
    r = _run(['--uninstall', '--yes'], tmp=tmp_path,
             env_extra={'MAGENTA_INSTALL_ROOT': str(d)})
    assert r.returncode != 0
    assert (root / 'slots').exists()


def test_uninstall_keeps_foreign_entries_inside_slots(tmp_path):
    """Dentro de `slots/`, solo se eliminan ranuras con install.json válido."""
    root = _managed(tmp_path)
    _marker(root)
    s1 = _slot(root, '20261217T010000-1', 'client')
    _activate(root, s1)
    # entrada ajena (sin install.json válido) y archivo suelto
    (root / 'slots' / 'ruleta').mkdir()
    (root / 'slots' / 'ruleta' / 'partitura.pdf').write_text('ajeno')
    (root / 'slots' / 'suelto.txt').write_text('ajeno')
    r = _run(['--uninstall', '--yes'], tmp=tmp_path)
    assert r.returncode == 0, r.stdout
    assert not (root / 'slots' / s1.name).exists()
    assert (root / 'slots' / 'ruleta' / 'partitura.pdf').read_text() == 'ajeno'
    assert (root / 'slots' / 'suelto.txt').read_text() == 'ajeno'


def test_uninstall_does_not_follow_symlinks(tmp_path):
    """Enlaces simbólicos (current/tools/tmp/cache) se eliminan, no sus destinos."""
    d = tmp_path / 'disco'
    root = d / 'magenta-linux'
    _marker(root)
    s1 = _slot(root, '20261217T010000-1', 'client')
    _activate(root, s1)
    externo = d / 'externo'
    externo.mkdir()
    (externo / 'k.txt').write_text('ajeno')
    for name in ('tools', 'tmp', 'cache'):
        (root / name).symlink_to(externo, target_is_directory=True)
    r = _run(['--uninstall', '--yes'], tmp=tmp_path,
             env_extra={'MAGENTA_INSTALL_ROOT': str(d)})
    assert r.returncode == 0, r.stdout
    assert (externo / 'k.txt').read_text() == 'ajeno'


def test_uninstall_repeated_is_idempotent(tmp_path):
    root = _managed(tmp_path)
    _marker(root)
    s1 = _slot(root, '20261217T010000-1', 'client')
    _activate(root, s1)
    r1 = _run(['--uninstall', '--yes'], tmp=tmp_path)
    assert r1.returncode == 0
    r2 = _run(['--uninstall', '--yes'], tmp=tmp_path)
    assert r2.returncode == 0
    assert 'No hay instalación administrada' in r2.stdout


def test_uninstall_dry_run_matches_real_calculation(tmp_path):
    root = _managed(tmp_path)
    _marker(root)
    s1 = _slot(root, '20261217T010000-1', 'client')
    _activate(root, s1)
    (root / 'tools').mkdir()
    (root / 'cache').mkdir()
    r = _run(['--uninstall', '--dry-run'], tmp=tmp_path)
    assert r.returncode == 0
    assert 'ranura 20261217T010000-1' in r.stdout
    assert 'tools/' in r.stdout and 'cache/' in r.stdout
    # dry-run no elimina nada.
    assert (root / 'slots').exists() and (root / 'tools').exists()


def test_uninstall_reports_conserved_components(tmp_path):
    root = _managed(tmp_path)
    _marker(root)
    s1 = _slot(root, '20261217T010000-1', 'client')
    _activate(root, s1)
    r = _run(['--uninstall', '--yes'], tmp=tmp_path)
    assert r.returncode == 0, r.stdout
    for needle in ('client.toml', 'vendor/', 'Python administrado por uv',
                   'pesos/modelos', 'grabaciones', 'credenciales'):
        assert needle in r.stdout, needle


# --------------------------------------------------------------------------- #
# `do_install` completo con `uv` simulado (sin red)
# --------------------------------------------------------------------------- #
def _minimal_client_repo(tmp: Path) -> Path:
    root = tmp / 'repo'
    for f in ('install.sh', 'scripts/install-lib.sh', 'configs/requirements-client.txt'):
        src, dst = REPO / f, root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _minimal_install_repo(tmp: Path) -> Path:
    """Repositorio mínimo (solo install.sh + install-lib.sh) para probar
    `--uninstall` sin depender del contenido del repositorio real."""
    root = tmp / 'repo'
    for f in ('install.sh', 'scripts/install-lib.sh'):
        src, dst = REPO / f, root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _minimal_server_repo(tmp: Path) -> Path:
    """Repositorio mínimo SERVER con `prepare-engine.sh` simulado (sin red)."""
    root = tmp / 'repo'
    for f in ('install.sh', 'scripts/install-lib.sh', 'pyproject.toml', 'uv.lock',
              'configs/engine-manifest.toml'):
        src, dst = REPO / f, root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
    shutil.copytree(REPO / 'patches', root / 'patches')
    # prepare-engine.sh simulado: no clona el motor.
    pe = root / 'scripts' / 'prepare-engine.sh'
    pe.write_text('#!/usr/bin/env bash\nexit 0\n')
    pe.chmod(0o755)
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _fake_uv(tmp: Path, *, py_exit=0, pip_exit=0, sync_exit=0) -> str:
    d = tmp / 'bin'
    d.mkdir(parents=True, exist_ok=True)
    uv = d / 'uv'
    uv.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = "--version" ]; then echo "uv 0.6.6"; exit 0; fi\n'
        'if [ "$1" = "venv" ]; then\n'
        '  p=""\n'
        '  for a in "$@"; do p="$a"; done\n'
        '  mkdir -p "$p/bin"\n'
        f'  printf "#!/bin/sh\\\\nexit {py_exit}\\\\n" > "$p/bin/python"\n'
        '  chmod +x "$p/bin/python"\n'
        '  exit 0\n'
        'fi\n'
        f'if [ "$1" = "pip" ]; then exit {pip_exit}; fi\n'
        f'if [ "$1" = "sync" ]; then exit {sync_exit}; fi\n'
        'exit 1\n'
    )
    uv.chmod(0o755)
    return str(d)


def test_do_install_client_success_activates_and_marks_product(tmp_path):
    repo = _minimal_client_repo(tmp_path)
    binpath = _fake_uv(tmp_path)
    r = _run(['--client', '--yes'], tmp=tmp_path, path_extra=binpath, install=repo / 'install.sh', cwd=repo)
    assert r.returncode == 0, r.stdout
    root = _managed(tmp_path)
    assert (root / '.owner.json').exists()
    cur = _realpath(root)
    meta = json.loads(Path(cur, 'install.json').read_text())
    assert meta['product'] == 'magenta-linux'
    assert meta['status'] == 'active'
    assert meta['verification'] == 'ok'


def test_do_install_client_idempotent_when_functional(tmp_path):
    repo = _minimal_client_repo(tmp_path)
    binpath = _fake_uv(tmp_path)
    r1 = _run(['--client', '--yes'], tmp=tmp_path, path_extra=binpath, install=repo / 'install.sh', cwd=repo)
    assert r1.returncode == 0, r1.stdout
    first = _realpath(_managed(tmp_path))
    r2 = _run(['--client', '--yes'], tmp=tmp_path, path_extra=binpath, install=repo / 'install.sh', cwd=repo)
    assert r2.returncode == 0
    assert 'Nada que hacer' in r2.stdout
    assert _realpath(_managed(tmp_path)) == first


def test_do_install_detects_damage_and_reinstalls(tmp_path):
    """Una instalación activa dañada no se declara 'vigente y coherente';
    se reconstruye una ranura nueva."""
    repo = _minimal_client_repo(tmp_path)
    # Primera instalación buena (python stub exit 0).
    binpath = _fake_uv(tmp_path)
    r1 = _run(['--client', '--yes'], tmp=tmp_path, path_extra=binpath, install=repo / 'install.sh', cwd=repo)
    assert r1.returncode == 0, r1.stdout
    old = _realpath(_managed(tmp_path))
    # Dañar la ranura: su intérprete pasa a fallar (simula numpy roto).
    py = Path(old, '.venv', 'bin', 'python')
    py.write_text('#!/bin/sh\nexit 1\n')
    py.chmod(0o755)
    # Reinstalar: debe detectar el daño y crear una ranura nueva (sin "nada que hacer").
    r2 = _run(['--client', '--yes'], tmp=tmp_path, path_extra=binpath, install=repo / 'install.sh', cwd=repo)
    assert r2.returncode == 0, r2.stdout
    assert 'Nada que hacer' not in r2.stdout
    new = _realpath(_managed(tmp_path))
    assert new != old


def test_do_install_verify_failure_does_not_activate(tmp_path):
    """Si la verificación falla, no se activa la ranura (protege ante el mutante
    'activar sin verificar')."""
    repo = _minimal_client_repo(tmp_path)
    binpath = _fake_uv(tmp_path, py_exit=1)
    r = _run(['--client', '--yes'], tmp=tmp_path, path_extra=binpath, install=repo / 'install.sh', cwd=repo)
    assert r.returncode != 0
    root = _managed(tmp_path)
    assert not (root / 'current').exists()
    # La ranura fallida queda `preparing`, no `active`.
    metas = list((root / 'slots').glob('*/install.json')) if (root / 'slots').exists() else []
    if metas:
        assert all(json.loads(m.read_text())['status'] == 'preparing' for m in metas)


def test_do_install_dependency_failure_does_not_activate(tmp_path):
    """Si `uv pip install` falla, no se activa nada (protege ante el mutante
    'fallo de dependencias del cliente no aborta')."""
    repo = _minimal_client_repo(tmp_path)
    binpath = _fake_uv(tmp_path, pip_exit=1)
    r = _run(['--client', '--yes'], tmp=tmp_path, path_extra=binpath,
             env_extra={'FAKE_PIP_EXIT': '1'}, install=repo / 'install.sh', cwd=repo)
    assert r.returncode != 0
    root = _managed(tmp_path)
    assert not (root / 'current').exists()


def _source_lib(tmp: Path, snippet: str, *, env_extra=None) -> subprocess.CompletedProcess:
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp / 'home'),
        'NO_COLOR': '1',
        'ROOT': str(REPO),
    }
    if env_extra:
        env.update(env_extra)
    (tmp / 'home').mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        ['bash', '-c', f'. "$ROOT/scripts/install-lib.sh"\n{snippet}'],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120,
    )


def test_install_deps_server_sync_failure_aborts(tmp_path):
    """Si `uv sync` falla en SERVER, `install_deps` aborta con error (mutante
    'fallo de uv sync no aborta'). Se comprueba a nivel de `install_deps` para
    que el fallo no quede enmascarado por la verificación posterior."""
    binpath = _fake_uv(tmp_path, sync_exit=1)
    slot = tmp_path / 'slot'
    snippet = f'UV_BIN="{binpath}/uv" install_deps "{slot}" server'
    r = _source_lib(tmp_path, snippet,
                    env_extra={'MAGENTA_INSTALL_ROOT': str(tmp_path / 'instalador')})
    assert r.returncode != 0
    assert 'falló la instalación de dependencias (uv sync)' in r.stdout


def test_do_install_server_sync_failure_does_not_activate(tmp_path):
    """Si `uv sync` falla en SERVER, no se activa nada."""
    repo = _minimal_server_repo(tmp_path)
    binpath = _fake_uv(tmp_path, sync_exit=1)
    r = _run(['--server', '--yes'], tmp=tmp_path, path_extra=binpath,
             install=repo / 'install.sh', cwd=repo)
    assert r.returncode != 0
    root = _managed(tmp_path)
    assert not (root / 'current').exists()


def test_do_install_lockfile_change_detected(tmp_path):
    """Un cambio de lockfile debe producir una ranura nueva (mutante
    'actualización no detecta cambio de lockfile')."""
    repo = _minimal_client_repo(tmp_path)
    binpath = _fake_uv(tmp_path)
    r1 = _run(['--client', '--yes'], tmp=tmp_path, path_extra=binpath,
              install=repo / 'install.sh', cwd=repo)
    assert r1.returncode == 0, r1.stdout
    old = _realpath(_managed(tmp_path))
    (repo / 'configs' / 'requirements-client.txt').write_text('# v2\nnumpy==2.3.5\n')
    r2 = _run(['--client', '--yes'], tmp=tmp_path, path_extra=binpath,
              install=repo / 'install.sh', cwd=repo)
    assert r2.returncode == 0, r2.stdout
    assert 'Nada que hacer' not in r2.stdout
    assert _realpath(_managed(tmp_path)) != old


def test_do_repair_rebuilds_new_slot(tmp_path):
    """`--repair` reconstruye en una ranura nueva y la activa (mutante 'repair no
    reconstruye')."""
    repo = _minimal_client_repo(tmp_path)
    binpath = _fake_uv(tmp_path)
    r1 = _run(['--client', '--yes'], tmp=tmp_path, path_extra=binpath,
              install=repo / 'install.sh', cwd=repo)
    assert r1.returncode == 0, r1.stdout
    old = _realpath(_managed(tmp_path))
    r2 = _run(['--client', '--repair'], tmp=tmp_path, path_extra=binpath,
              install=repo / 'install.sh', cwd=repo)
    assert r2.returncode == 0, r2.stdout
    new = _realpath(_managed(tmp_path))
    assert new != old


def test_uninstall_does_not_delete_recordings(tmp_path):
    """El desinstalador nunca borra grabaciones/proyectos del repositorio
    (mutante 'uninstall borra también grabaciones')."""
    repo = _minimal_install_repo(tmp_path)
    (repo / 'recordings' / 'projects').mkdir(parents=True)
    (repo / 'recordings' / 'projects' / 'p.json').write_text('proyecto')
    root = _managed(tmp_path)
    _marker(root)
    s1 = _slot(root, '20261217T010000-1', 'client')
    _activate(root, s1)
    r = _run(['--uninstall', '--yes'], tmp=tmp_path, install=repo / 'install.sh', cwd=repo)
    assert r.returncode == 0, r.stdout
    assert (repo / 'recordings' / 'projects' / 'p.json').read_text() == 'proyecto'


def test_uninstall_slots_symlink_not_followed(tmp_path):
    """Un enlace dentro de `slots/` se elimina como enlace, no se sigue su
    destino (mutante 'uninstall sigue enlaces de slots/')."""
    d = tmp_path / 'disco'
    root = d / 'magenta-linux'
    _marker(root)
    s1 = _slot(root, '20261217T010000-1', 'client')
    _activate(root, s1)
    externo = d / 'externo'
    externo.mkdir()
    (externo / 'partitura.pdf').write_text('ajeno')
    (root / 'slots' / 'ruleta').symlink_to(externo, target_is_directory=True)
    repo = _minimal_install_repo(tmp_path)
    r = _run(['--uninstall', '--yes'], tmp=tmp_path,
             env_extra={'MAGENTA_INSTALL_ROOT': str(d)},
             install=repo / 'install.sh', cwd=repo)
    assert r.returncode == 0, r.stdout
    assert (externo / 'partitura.pdf').read_text() == 'ajeno'


def test_uninstall_without_yes_refuses_noninteractive(tmp_path):
    """Sin `--yes` y sin terminal, la desinstalación no borra (mutante
    'uninstall sin --yes ni terminal borra igual')."""
    repo = _minimal_install_repo(tmp_path)
    root = _managed(tmp_path)
    _marker(root)
    s1 = _slot(root, '20261217T010000-1', 'client')
    _activate(root, s1)
    r = _run(['--uninstall'], tmp=tmp_path, install=repo / 'install.sh', cwd=repo)
    assert r.returncode != 0
    assert (root / 'slots').exists() and (root / 'current').exists()
