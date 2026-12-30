"""Unidad systemd compatible.

Verifica que la plantilla use el lanzador administrado (no `.venv` del repositorio)
y, si `systemd-analyze` está disponible, valida su sintaxis. No instala ni activa
ningún servicio real.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
UNIT = REPO / 'configs' / 'systemd' / 'magenta-server.service'


def test_systemd_unit_uses_managed_launcher():
    txt = UNIT.read_text()
    # La unidad debe usar el lanzador administrado (resuelve la ranura activa),
    # no el `.venv` del repositorio.
    assert 'magenta-server' in txt
    assert '.venv/bin/python' not in txt
    assert '%h/.local/bin/magenta-server' in txt
    # El inicio automático es opcional y documentado (no se habilita solo).
    assert 'WantedBy=default.target' in txt


def test_systemd_unit_syntax_when_analyze_available():
    analyze = shutil.which('systemd-analyze')
    if analyze is None:
        pytest.skip('systemd-analyze no disponible')
    # Validación de sintaxis (no arranca ni activa nada).
    r = subprocess.run([analyze, 'verify', str(UNIT)],
                       capture_output=True, text=True, timeout=120)
    # `verify` puede avisar de rutas inexistentes (ExecStart=%h/...); la sintaxis
    # de la unidad es lo que validamos: no debe haber errores de parseo.
    assert 'Failed to parse' not in r.stderr
