"""Migración conservadora y coherente
.

Cubre:

- Errores visibles (sin ``2>/dev/null``), EXIT ≠ 0 y mensaje claro.
- Bibliotecas grandes (plan por archivo, no por argv); 10 000 archivos.
- Coherencia ante escritores concurrentes (C1 destino cambiado, C2 origen
  cambiado) mediante procesos independientes y sincronización determinista.
- ``--migration-status`` sin directorio XDG de destino.
- Rutas anidadas (origen/destino) rechazadas antes de copiar.
- Enlaces simbólicos del origen excluidos con diagnóstico; limpieza de
  temporales ``.migrating``.

Todo hermético: copias desechables, HOME/XDG aislados y datos sintéticos.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def _minimal_repo(tmp_path: Path) -> Path:
    root = tmp_path / 'repo'
    for f in ('install.sh', 'scripts/install-lib.sh'):
        dst = root / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / f, dst)
    root.joinpath('install.sh').chmod(root.joinpath('install.sh').stat().st_mode | stat.S_IXUSR)
    return root


def _run(tmp_path, repo, *args, recordings=None, env_extra=None, timeout=120,
         cwd=None):
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(tmp_path / 'home'),
        'NO_COLOR': '1',
    }
    if recordings is not None:
        env['MAGENTA_RECORDINGS_DIR'] = str(recordings)
    else:
        env['XDG_DATA_HOME'] = str(tmp_path / 'xdg')
    if env_extra:
        env.update(env_extra)
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    return subprocess.run([str(repo / 'install.sh'), *args], cwd=str(cwd or repo),
                          env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout)


def _seed_project(repo: Path, pid: str = 'aa11', name: str = 'origen') -> Path:
    d = repo / 'recordings' / 'projects' / pid
    d.mkdir(parents=True)
    (d / 'project.json').write_text('{"id":"%s","name":"%s","layers":[]}' % (pid, name))
    return d


# --------------------------------------------------------------------------- #
# Errores visibles
# --------------------------------------------------------------------------- #
def test_migration_unwritable_destination_reports_error(tmp_path):
    """M9: subdirectorio de destino sin permisos → EXIT ≠ 0 con mensaje visible."""
    repo = _minimal_repo(tmp_path)
    _seed_project(repo)
    dest = tmp_path / 'dest'
    (dest / 'projects').mkdir(parents=True)
    (dest / 'projects').chmod(0o555)
    try:
        r = _run(tmp_path, repo, '--migrate-data', recordings=dest)
    finally:
        (dest / 'projects').chmod(0o755)
    assert r.returncode != 0, r.stdout
    assert 'ERROR' in r.stdout
    assert 'Traceback' not in r.stdout


def test_migration_conflict_message_visible(tmp_path):
    """M5: colisión con destino distinto produce un mensaje de conflicto claro."""
    repo = _minimal_repo(tmp_path)
    d = _seed_project(repo, pid='aa11', name='origen')
    dest = tmp_path / 'dest'
    (dest / 'projects' / 'aa11').mkdir(parents=True)
    (dest / 'projects' / 'aa11' / 'project.json').write_text(
        '{"id":"aa11","name":"VERSION DESTINO","layers":[]}')
    before = _sha(dest / 'projects' / 'aa11' / 'project.json')
    r = _run(tmp_path, repo, '--migrate-data', recordings=dest)
    assert r.returncode == 1, r.stdout
    assert 'conflictos: 1' in r.stdout
    assert '[conflicto]' in r.stdout
    assert _sha(dest / 'projects' / 'aa11' / 'project.json') == before


# --------------------------------------------------------------------------- #
# Estado sin directorio XDG
# --------------------------------------------------------------------------- #
def test_migration_status_without_any_xdg_dir(tmp_path):
    """M1b: `--migration-status` funciona aunque no exista el árbol XDG."""
    repo = _minimal_repo(tmp_path)
    _seed_project(repo)
    # HOME recién creado: ~/.local/share/magenta-linux/recordings no existe.
    home = tmp_path / 'home'
    home.mkdir()
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(home), 'NO_COLOR': '1'}
    r = subprocess.run([str(repo / 'install.sh'), '--migration-status'],
                       cwd=str(repo), env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=60)
    assert r.returncode == 0, r.stdout
    assert 'Por migrar' in r.stdout
    assert '1 archivo(s)' in r.stdout


# --------------------------------------------------------------------------- #
# Rutas anidadas
# --------------------------------------------------------------------------- #
def test_migration_nested_destination_rejected(tmp_path):
    """M8b: destino dentro del origen se rechaza sin recursión."""
    repo = _minimal_repo(tmp_path)
    _seed_project(repo)
    nested = repo / 'recordings' / 'xdg'
    r = _run(tmp_path, repo, '--migrate-data', recordings=nested)
    assert r.returncode != 0, r.stdout
    assert 'dentro del origen' in r.stdout
    # No se creó recursión xdg/xdg/…
    assert not (repo / 'recordings' / 'xdg' / 'xdg').exists()


def test_migration_origin_inside_destination_rejected(tmp_path):
    repo = _minimal_repo(tmp_path)
    _seed_project(repo)
    r = _run(tmp_path, repo, '--migrate-data', recordings=repo)
    assert r.returncode != 0, r.stdout
    assert 'dentro del destino' in r.stdout


def test_migration_same_origin_destination_rejected(tmp_path):
    repo = _minimal_repo(tmp_path)
    _seed_project(repo)
    r = _run(tmp_path, repo, '--migrate-data', recordings=repo / 'recordings')
    assert r.returncode != 0, r.stdout
    assert 'mismo directorio' in r.stdout


def test_migration_symlink_equivalence_rejected(tmp_path):
    """Equivalencia introducida por enlace simbólico se rechaza."""
    repo = _minimal_repo(tmp_path)
    _seed_project(repo)
    link = tmp_path / 'enlace-a-recordings'
    link.symlink_to(repo / 'recordings', target_is_directory=True)
    r = _run(tmp_path, repo, '--migrate-data', recordings=link)
    assert r.returncode != 0, r.stdout
    assert 'mismo directorio' in r.stdout


# --------------------------------------------------------------------------- #
# Enlaces simbólicos del origen
# --------------------------------------------------------------------------- #
def test_migration_origin_symlink_excluded_with_diagnostic(tmp_path):
    """M12: un enlace en el origen se excluye (no se sigue ni copia el externo)."""
    repo = _minimal_repo(tmp_path)
    _seed_project(repo)
    externo = tmp_path / 'externo.txt'
    externo.write_text('contenido externo sintético')
    (repo / 'recordings' / 'enlace.txt').symlink_to(externo)
    dest = tmp_path / 'dest'
    r = _run(tmp_path, repo, '--migrate-data', recordings=dest)
    assert r.returncode == 1, r.stdout
    assert 'enlace simbólico en el origen' in r.stdout
    # El destino no contiene el contenido externo ni un enlace seguido.
    assert not (dest / 'enlace.txt').exists()
    # El resto sí se copió.
    assert (dest / 'projects' / 'aa11' / 'project.json').exists()


# --------------------------------------------------------------------------- #
# Bibliotecas grandes (plan por archivo, no por argv)
# --------------------------------------------------------------------------- #
def test_migration_10000_files_works(tmp_path):
    """10 000 archivos sintéticos (nombres largos, espacios, Unicode)."""
    repo = _minimal_repo(tmp_path)
    root = repo / 'recordings'
    for i in range(10000):
        rel = root / 'versions' / f'v_{i:05d}_capa_batería_ñandú_espacio archivo.wav'
        rel.parent.mkdir(parents=True, exist_ok=True)
        rel.write_bytes(b'x')
    dest = tmp_path / 'dest'

    r = _run(tmp_path, repo, '--migration-status', recordings=dest, timeout=300)
    assert r.returncode == 0, r.stdout
    assert '10000 archivo(s)' in r.stdout

    r = _run(tmp_path, repo, '--migrate-data', '--dry-run', recordings=dest, timeout=300)
    assert r.returncode == 0, r.stdout
    assert '[dry-run]' in r.stdout
    # El dry-run no copia archivos (solo crea el lock de migración).
    assert not (dest / 'versions').exists()

    r = _run(tmp_path, repo, '--migrate-data', recordings=dest, timeout=300)
    assert r.returncode == 0, r.stdout
    assert 'Migración completada' in r.stdout
    assert len(list(dest.rglob('*.wav'))) == 10000

    # Idempotente.
    r = _run(tmp_path, repo, '--migrate-data', recordings=dest, timeout=300)
    assert r.returncode == 0, r.stdout
    assert 'Nada que migrar' in r.stdout


# --------------------------------------------------------------------------- #
# Coherencia ante escritores concurrentes
# --------------------------------------------------------------------------- #
def _big_first_file(repo: Path, size_mb: int = 256) -> Path:
    # `aaa_grande.bin` ordena antes que `projects/`, reteniendo la copia.
    big = repo / 'recordings' / 'aaa_grande.bin'
    big.parent.mkdir(parents=True, exist_ok=True)
    big.write_bytes(b'\0' * (size_mb << 20))
    return big


def _wait_for(path: Path, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if path.exists():
            return True
        time.sleep(0.005)
    return False


def test_migration_c1_destination_changed_not_overwritten(tmp_path):
    """C1: un archivo escrito en el destino tras el plan no se sobrescribe."""
    repo = _minimal_repo(tmp_path)
    _big_first_file(repo, 256)
    d = _seed_project(repo, pid='aa11', name='origen')
    dest = tmp_path / 'dest'
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path / 'home'),
           'NO_COLOR': '1', 'MAGENTA_RECORDINGS_DIR': str(dest)}
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([str(repo / 'install.sh'), '--migrate-data'],
                            cwd=str(repo), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        # Esperar a que la copia del archivo grande esté en curso.
        assert _wait_for(dest / 'aaa_grande.bin.migrating'), 'no se detectó la copia en curso'
        # Escritor concurrente: crea un project.json DISTINTO en el destino.
        pd = dest / 'projects' / 'aa11'
        pd.mkdir(parents=True, exist_ok=True)
        (pd / 'project.json').write_text(
            '{"id":"aa11","name":"ESCRITO POR OTRO PROCESO","layers":[]}')
        out, _ = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode != 0, out
    assert 'creado o modificado por otro proceso' in out
    # El destino concurrente se conserva; no hay restos .migrating.
    assert 'ESCRITO POR OTRO PROCESO' in (dest / 'projects' / 'aa11' / 'project.json').read_text()
    assert not list(dest.rglob('*.migrating'))


def test_migration_c2_origin_changed_not_declared_success(tmp_path):
    """C2: una capa nueva + project.json en el origen durante la copia no dan éxito."""
    repo = _minimal_repo(tmp_path)
    _big_first_file(repo, 256)
    d = _seed_project(repo, pid='aa11', name='origen')
    dest = tmp_path / 'dest'
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path / 'home'),
           'NO_COLOR': '1', 'MAGENTA_RECORDINGS_DIR': str(dest)}
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([str(repo / 'install.sh'), '--migrate-data'],
                            cwd=str(repo), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        assert _wait_for(dest / 'aaa_grande.bin.migrating'), 'no se detectó la copia en curso'
        # Grabación activa en el origen: capa nueva + project.json actualizado.
        (d / 'layer_nueva_09.wav').write_bytes(b'audio sintetico')
        meta = d / 'project.json'
        import json
        data = json.loads(meta.read_text())
        data['layers'].append({'id': 'nueva_09', 'file': 'layer_nueva_09.wav',
                               'role': 'nueva', 'prompt': 'x', 'seed': 9,
                               'params': {}})
        meta.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        out, _ = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode != 0, out
    assert 'cambió durante la migración' in out or 'SHA-256' in out
    # El origen se conserva (la capa nueva sigue en el origen).
    assert (d / 'layer_nueva_09.wav').exists()


# --------------------------------------------------------------------------- #
# Defensas X09 y REV de la migración, probadas de forma aislada
# --------------------------------------------------------------------------- #
# X09 (SHA-256 de la copia) y REV (revalidación del origen) protegen defectos
# distintos y no son redundantes. Se aíslan con inyección de fallo controlada y
# con una modificación del origen que solo la revalidación puede detectar.
def _injection_dir(tmp_path: Path) -> Path:
    d = tmp_path / 'inyeccion'
    d.mkdir()
    (d / 'sitecustomize.py').write_text(
        "import os, shutil\n"
        "_orig = shutil.copy2\n"
        "def copy2(src, dst, *a, **k):\n"
        "    r = _orig(src, dst, *a, **k)\n"
        "    objetivo = os.environ.get('INYECTA_CORRUPCION')\n"
        "    if objetivo and str(dst).endswith(objetivo + '.migrating'):\n"
        "        with open(dst, 'r+b') as f:\n"
        "            f.seek(10); b = f.read(1); f.seek(10); f.write(bytes([b[0] ^ 0xFF]))\n"
        "    return r\n"
        "shutil.copy2 = copy2\n",
        encoding='utf-8')
    return d


def test_migration_x09_copy_corruption_detected(tmp_path):
    """X09 (aislado): una corrupción silenciosa de la COPIA temporal (origen
    intacto) debe detectarse por el SHA-256 de la copia. Sin X09 se publicaría un
    destino corrupto con 'Migración completada' y EXIT 0."""
    repo = _minimal_repo(tmp_path)
    toma = repo / 'recordings' / 'toma.wav'
    toma.parent.mkdir(parents=True, exist_ok=True)
    toma.write_bytes(b'\x00' * 64)
    dest = tmp_path / 'dest'
    inj = _injection_dir(tmp_path)
    r = _run(tmp_path, repo, '--migrate-data', recordings=dest,
             env_extra={'PYTHONPATH': str(inj), 'INYECTA_CORRUPCION': 'toma.wav'})
    assert r.returncode != 0, r.stdout
    assert 'SHA-256' in r.stdout
    assert 'Migración completada' not in r.stdout
    # El temporal corrupto se limpia y el destino no publica nada.
    assert not (dest / 'toma.wav').exists()


def test_migration_rev_origin_new_take_detected(tmp_path):
    """REV (aislado): una toma NUEVA + un archivo ya copiado modificado durante
    la copia de un archivo grande solo los detecta la revalidación del origen
    (X09 ya validó la copia de ese archivo). Sin REV se declararía éxito con la
    toma nueva ausente en el destino."""
    repo = _minimal_repo(tmp_path)
    small = repo / 'recordings' / 'aaa_pequeno.txt'
    small.parent.mkdir(parents=True, exist_ok=True)
    small.write_text('version 1')
    big = repo / 'recordings' / 'zzz_grande.bin'
    big.write_bytes(b'\0' * (256 << 20))  # ordena después; crea la ventana
    dest = tmp_path / 'dest'
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(tmp_path / 'home'),
           'NO_COLOR': '1', 'MAGENTA_RECORDINGS_DIR': str(dest)}
    (tmp_path / 'home').mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([str(repo / 'install.sh'), '--migrate-data'],
                            cwd=str(repo), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    try:
        assert _wait_for(dest / 'zzz_grande.bin.migrating'), 'no se detectó la copia en curso'
        # `aaa_pequeno.txt` ya fue copiado (X09 lo validó). Se modifica y aparece
        # una toma nueva: solo la revalidación del origen lo detecta.
        small.write_text('version 2 (grabada durante la migración)')
        exports = repo / 'recordings' / 'exports'
        exports.mkdir(parents=True, exist_ok=True)
        (exports / 'toma_nueva.wav').write_bytes(b'audio nuevo')
        out, _ = proc.communicate(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode != 0, out
    assert 'cambió durante la migración' in out
    assert 'Migración completada' not in out
    assert not (dest / 'exports' / 'toma_nueva.wav').exists()
