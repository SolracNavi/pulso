"""Pruebas de presets musicales."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRESETS = ROOT / 'configs' / 'presets.json'


def test_presets_load():
    d = json.loads(PRESETS.read_text())
    assert 'presets' in d
    assert len(d['presets']) >= 16
    # Roles válidos.
    valid_roles = {'bass', 'drums', 'other', 'bass+drums', 'bass+other',
                   'drums+other', 'bass+drums+other'}
    for name, cfg in d['presets'].items():
        assert 'prompt' in cfg, name
        assert cfg['role'] in valid_roles, name
