#!/usr/bin/env python3
"""Monitor de telemetría térmica/energética de la GPU.

Muestrea vía `nvidia-smi` a una frecuencia configurable y escribe CSV + JSON.
Registra temperaturas, potencia, frecuencias (núcleo/memoria), utilización,
VRAM, ventiladores, P-State y Clock Event Reasons (throttling). Los sensores no
disponibles se registran como `N/A` (no se inventan).

Uso:
    python scripts/gpu_monitor.py --rate 1 --seconds 60 --out gpu_telemetry.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from server.nvml import THROTTLE_REASONS, decode_throttle

FIELDS = [
    'timestamp', 'temp_gpu', 'temp_mem', 'power_w', 'clk_sm', 'clk_mem',
    'util_gpu', 'util_mem', 'vram_used_mb', 'fan', 'pstate',
    'throttle_active', 'throttle_decoded', 'sw_thermal', 'hw_thermal',
    'sw_power_cap', 'hw_power_brake',
]


def sample() -> dict | None:
    """Una muestra vía nvidia-smi. Devuelve None si la GPU no responde.

    Los motivos se decodifican con las constantes oficiales (`server.nvml`),
    contrastadas con los campos nombrados de `nvidia-smi` (autoritativos del
    driver instalado). No se usan valores hexadecimales manuales.
    """
    q = ('--query-gpu=temperature.gpu,temperature.memory,power.draw,'
         'clocks.sm,clocks.mem,utilization.gpu,utilization.memory,'
         'memory.used,fan.speed,pstate,clocks_throttle_reasons.active,'
         'clocks_throttle_reasons.sw_thermal_slowdown,'
         'clocks_throttle_reasons.hw_thermal_slowdown,'
         'clocks_throttle_reasons.sw_power_cap,'
         'clocks_throttle_reasons.hw_power_brake_slowdown'
         ' --format=csv,noheader,nounits')
    try:
        out = subprocess.run(['nvidia-smi', *q.split()], capture_output=True,
                             text=True, timeout=5)
        if out.returncode != 0:
            return None
        parts = [p.strip() for p in out.stdout.strip().split(',')]
        active_hex = parts[10] if len(parts) > 10 else '0x0'
        active = 0
        try:
            active = int(active_hex, 16)
        except ValueError:
            active = 0
        reasons = decode_throttle(active)

        def val(i):
            return parts[i] if len(parts) > i else 'N/A'

        # Los campos nombrados (parts 11..14) son autoritativos del driver.
        return {
            'timestamp': time.time(),
            'temp_gpu': val(0), 'temp_mem': val(1), 'power_w': val(2),
            'clk_sm': val(3), 'clk_mem': val(4), 'util_gpu': val(5),
            'util_mem': val(6), 'vram_used_mb': val(7), 'fan': val(8),
            'pstate': val(9),
            'throttle_active': hex(active),
            'throttle_decoded': '+'.join(reasons) if reasons else 'none',
            'sw_thermal': val(11),
            'hw_thermal': val(12),
            'sw_power_cap': val(13),
            'hw_power_brake': val(14),
        }
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rate', type=float, default=1.0, help='muestras/segundo')
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--out', default='gpu_telemetry.csv')
    args = ap.parse_args()

    interval = 1.0 / args.rate
    rows = []
    t0 = time.monotonic()
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        while time.monotonic() - t0 < args.seconds:
            s = sample()
            if s is not None:
                w.writerow({k: s.get(k, '') for k in FIELDS})
                rows.append(s)
            time.sleep(interval)
    # Resumen JSON (sensores disponibles / no disponibles).
    avail = {k: (rows[0][k] != 'N/A' and rows[0][k] != '') for k in FIELDS if rows}
    summary = {'samples': len(rows), 'fields_available': avail,
               'sensors_unavailable': [k for k, v in avail.items() if not v]}
    json_out = args.out.rsplit('.', 1)[0] + '.json'
    with open(json_out, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'muestras: {len(rows)} -> {args.out} (+ {json_out})')
    if summary['sensors_unavailable']:
        print('sensores no disponibles:', summary['sensors_unavailable'])


if __name__ == '__main__':
    main()
