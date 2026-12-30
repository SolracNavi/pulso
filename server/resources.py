"""Información de recursos del sistema (GPU/CPU/almacenamiento) para la API."""
from __future__ import annotations

import shutil
import subprocess


def gpu_info() -> dict:
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            line = out.stdout.strip().splitlines()[0]
            util, used, total = [x.strip() for x in line.split(',')]
            return {'utilization': float(util), 'vram_used_mb': int(used),
                    'vram_total_mb': int(total)}
    except Exception:
        pass
    return {}


def disk_info(path: str = '.') -> dict:
    try:
        u = shutil.disk_usage(path)
        return {'total_gb': round(u.total / 1e9, 1), 'used_gb': round(u.used / 1e9, 1),
                'free_gb': round(u.free / 1e9, 1)}
    except Exception:
        return {}


def resources() -> dict:
    return {'gpu': gpu_info(), 'disk': disk_info()}
