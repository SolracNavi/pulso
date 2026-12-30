#!/usr/bin/env python3
"""Benchmark de inferencia (Etapa G): RTF, percentiles por trama, VRAM/RAM."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import json
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import psutil
import sequence_layers.jax as sl

from inference.engine import MRT3Engine, FRAME_SAMPLES, SAMPLE_RATE
from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE


def gpu_vram() -> dict:
    import subprocess
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5)
        used, total, util = out.stdout.strip().split(', ')
        return {'vram_used_gb': round(int(used) / 1024, 2),
                'vram_total_gb': round(int(total) / 1024, 2),
                'gpu_util': float(util)}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--duration', type=float, default=60.0, help='Duración de audio a generar (s).')
    ap.add_argument('--output', default='benchmarks/benchmark.json')
    ap.add_argument('--prompt', default='bass')
    ap.add_argument('--role', default='bass')
    args = ap.parse_args()

    gpu = jax.devices('gpu')[0]
    jax.config.update('jax_default_device', gpu)
    print('GPU:', gpu, flush=True)

    t0 = time.time()
    engine = MRT3Engine(checkpoint_path='models/magenta-rt-v3/checkpoints/mrt3_base.safetensors')
    load_sec = time.time() - t0
    print(f'Carga: {load_sec:.1f}s', flush=True)

    # Condicionamiento fijo (entrada silenciosa).
    style_tokens = engine.style_tokens(args.prompt)
    style_tokens[6:] = [-1] * 6
    role_token = [engine_role(args.role)]
    silent = [int(t) for t in [681, 886, 404, 457, 991, 119, 1023, 35][:8]]

    conditioning = {
        MUSICCOCA.key: style_tokens,
        INPUT_SPECTROSTREAM.key: silent,
        ROLE.key: role_token,
    }
    block, constants = engine._system._build_conditioning(
        conditioning, engine.cfg_scales, engine.temperature, engine.top_k)

    state = engine._system._jit_init_state(engine._params, {})

    frames = int(args.duration * 25)
    latencies = []
    t_start = time.time()
    for i in range(frames):
        t0 = time.time()
        _, state, _ = engine._system._jit_streaming_step(engine._params, block, constants, state)
        jax.block_until_ready(state)
        latencies.append((time.time() - t0) * 1000)
    total = time.time() - t_start

    lat = np.array(latencies)
    rtf = total / args.duration
    metrics = {
        'duration_s': args.duration,
        'frames': frames,
        'load_sec': round(load_sec, 1),
        'total_sec': round(total, 2),
        'rtf': round(rtf, 4),
        'ms_frame_mean': round(float(lat.mean()), 2),
        'ms_frame_p50': round(float(np.percentile(lat, 50)), 2),
        'ms_frame_p95': round(float(np.percentile(lat, 95)), 2),
        'ms_frame_p99': round(float(np.percentile(lat, 99)), 2),
        'ms_frame_max': round(float(lat.max()), 2),
        'ram_gb': round(psutil.Process().memory_info().rss / 1e9, 2),
        **gpu_vram(),
        'prompt': args.prompt, 'role': args.role,
    }
    print(json.dumps(metrics, indent=2))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(metrics, indent=2))
    print(f'-> {args.output}')


def engine_role(role):
    from magenta_rt.config import ROLE_NAMES
    return ROLE_NAMES.index(role)


if __name__ == '__main__':
    main()
