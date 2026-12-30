#!/usr/bin/env python3
"""Prueba de inferencia en GPU (mrt3_base) — verifica VRAM y mide RTF."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import logging
import numpy as np
import jax

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)

from inference.engine import MRT3Engine, FRAME_SAMPLES


def gpu_vram_mib() -> tuple[int, int]:
    import subprocess
    out = subprocess.run(
        ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=10)
    used, total = out.stdout.strip().split(', ')
    return int(used), int(total)


def main():
    gpu = jax.devices('gpu')[0]
    jax.config.update('jax_default_device', gpu)
    print('GPU:', gpu, flush=True)

    used0, total = gpu_vram_mib()
    print(f'VRAM antes de cargar: {used0}/{total} MiB', flush=True)

    t0 = time.time()
    engine = MRT3Engine(
        checkpoint_path='models/magenta-rt-v3/checkpoints/mrt3_base.safetensors',
    )
    print(f'ENGINE LOADED in {time.time()-t0:.1f}s', flush=True)

    used1, _ = gpu_vram_mib()
    print(f'VRAM tras cargar modelo: {used1}/{total} MiB (+{used1-used0} MiB)', flush=True)

    # Generar 3 tramas con entrada silenciosa
    silent = np.zeros((FRAME_SAMPLES * 3, 2), dtype=np.float32)
    t0 = time.time()
    wav, state = engine.generate(input_audio=silent, style='drums', role='drums')
    dt = time.time() - t0
    print(f'3 tramas en {dt:.2f}s ({dt/3*1000:.1f} ms/trama)', flush=True)

    # Medir RTF sostenido con 50 tramas (2 s)
    silent2 = np.zeros((FRAME_SAMPLES * 50, 2), dtype=np.float32)
    t0 = time.time()
    wav2, _ = engine.generate(input_audio=silent2, style='drums', role='drums')
    dt = time.time() - t0
    ms = dt / 50 * 1000
    rtf = dt / 2.0
    print(f'50 tramas (2s) en {dt:.2f}s = {ms:.1f} ms/trama, RTF={rtf:.3f}', flush=True)

    used2, _ = gpu_vram_mib()
    print(f'VRAM final: {used2}/{total} MiB', flush=True)
    print('OK', flush=True)


if __name__ == '__main__':
    main()
