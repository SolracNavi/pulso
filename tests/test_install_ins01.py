"""El arranque no depende de herramientas ni de infraestructura privadas.

Verifica que los puntos de entrada públicos (scripts de arranque, plantilla
systemd y servidor) no contengan rutas personales, claves SSH ni direcciones IP
particulares. La gestión de una GPU compartida se delega en ganchos opcionales
configurables (``MAGENTA_PRE_START_CMD`` / ``MAGENTA_POST_STOP_CMD``).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / 'scripts'

# Rutas personales, claves SSH y direcciones IPv4 que no sean loopback, comodín,
# rangos de ejemplo CIDR o direcciones reservadas para documentación (RFC 5737).
PRIVATE_PATTERNS = (
    re.compile(r'/home/[a-z]'),
    re.compile(r'\.ssh/id_|_ed25519\b|_rsa\b'),
)
IPV4 = re.compile(r'(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])')
ALLOWED_IP = re.compile(
    r'^(127\.|0\.0\.0\.0$|100\.64\.0\.0$|192\.0\.2\.|198\.51\.100\.|203\.0\.113\.)')

# Puntos de entrada públicos del recorrido ordinario de instalación/arranque.
PUBLIC_STARTUP_FILES = [
    SCRIPTS / 'start-server.sh',
    SCRIPTS / 'start-jam.sh',
    SCRIPTS / 'stop-jam.sh',
    SCRIPTS / 'status-jam.sh',
    SCRIPTS / 'start-client.sh',
    SCRIPTS / 'deploy-client.sh',
    SCRIPTS / 'run_gpu_test.sh',
    SCRIPTS / 'benchmark.sh',
    REPO / 'configs' / 'systemd' / 'magenta-server.service',
    REPO / 'server' / 'app.py',
]


def _read(path: Path) -> str:
    return path.read_text(encoding='utf-8')


def test_public_startup_does_not_reference_private_tool():
    """Los ganchos de GPU no traen un comando predeterminado: los fija el usuario."""
    for name in ('start-server.sh', 'run_gpu_test.sh', 'benchmark.sh'):
        text = _read(SCRIPTS / name)
        for hook in ('MAGENTA_PRE_START_CMD', 'MAGENTA_POST_STOP_CMD'):
            for default in re.findall(r'\$\{' + hook + r':-([^}]*)\}', text):
                assert default == '', f'{name} define un comando por defecto: {default!r}'


def test_public_startup_has_no_private_infrastructure():
    for path in PUBLIC_STARTUP_FILES:
        text = _read(path)
        for pattern in PRIVATE_PATTERNS:
            assert not pattern.search(text), (
                f'{path.name} contiene un dato privado ({pattern.pattern})')
        for ip in IPV4.findall(text):
            assert ALLOWED_IP.match(ip), f'{path.name} contiene la dirección {ip}'


def test_start_server_offers_optional_gpu_hooks():
    text = _read(SCRIPTS / 'start-server.sh')
    assert 'MAGENTA_PRE_START_CMD' in text
    assert 'MAGENTA_POST_STOP_CMD' in text


def test_start_server_help_without_private_tool(tmp_path):
    """El arranque documentado responde a ``--help`` sin la herramienta ``mt``
    ni un entorno personal: solo PATH mínimo, HOME temporal y el intérprete del
    proyecto (MAGENTA_PYTHON). Ejercita el punto de entrada real del usuario.
    """
    home = tmp_path / 'home'
    state = tmp_path / 'state'
    for d in (home, state, tmp_path / 'tmp', tmp_path / 'jax-cache'):
        d.mkdir(parents=True, exist_ok=True)
    env = {
        'PATH': '/usr/bin:/bin',
        'HOME': str(home),
        'TMPDIR': str(tmp_path / 'tmp'),
        'JAX_PLATFORMS': 'cpu',
        'JAX_COMPILATION_CACHE_DIR': str(tmp_path / 'jax-cache'),
        'MAGENTA_PYTHON': sys.executable,
        'MAGENTA_STATE_DIR': str(state),
        'MAGENTA_CREDENTIALS_DIR': str(state / 'credentials'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
    }
    r = subprocess.run(
        ['bash', str(SCRIPTS / 'start-server.sh'), '--help'],
        cwd=str(REPO), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
    )
    assert r.returncode == 0, f'start-server.sh --help falló:\n{r.stdout}'
    assert '--host' in r.stdout
