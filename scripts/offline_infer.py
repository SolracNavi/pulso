#!/usr/bin/env python3
"""Inferencia offline A2A: WAV de entrada -> acompañamiento WAV (Etapa A).

Uso:
    python scripts/offline_infer.py entrada.wav salida.wav \
        --prompt "flute" --role bass
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import psutil
import jax

from audio.io import load_audio_mono_to_stereo, write_audio
from inference.engine import MRT3Engine, FRAME_SAMPLES, SAMPLE_RATE

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
log = logging.getLogger('offline_infer')

MODELS_ROOT = Path(__file__).resolve().parent.parent / 'models' / 'magenta-rt-v3'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input', help='WAV de entrada (instrumento).')
    ap.add_argument('output', help='WAV de salida (acompañamiento).')
    ap.add_argument('--prompt', default='flute', help='Prompt de estilo (MusicCoCa).')
    ap.add_argument('--role', default='bass', choices=[None, *__import__('magenta_rt.config', fromlist=['ROLE_NAMES']).ROLE_NAMES],
                    help='Rol objetivo.')
    ap.add_argument('--checkpoint', default=str(MODELS_ROOT / 'checkpoints' / 'mrt3_base.safetensors'))
    ap.add_argument('--encoder', default=str(MODELS_ROOT / 'resources' / 'spectrostream' / 'encoder.safetensors'))
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--top-k', type=int, default=30)
    ap.add_argument('--cfg-musiccoca', type=float, default=1.4)
    ap.add_argument('--cfg-audio', type=float, default=0.6)
    ap.add_argument('--cfg-role', type=float, default=3.6)
    ap.add_argument('--metrics', default=None, help='Archivo JSON donde guardar métricas.')
    ap.add_argument('--use-gpu', action='store_true', help='Forzar backend GPU (si hay VRAM).')
    args = ap.parse_args()

    if args.use_gpu:
        try:
            devs = jax.devices('gpu')
            jax.config.update('jax_default_device', devs[0])
            log.info('GPU: %s', devs)
        except Exception as e:
            log.warning('GPU no disponible (%s); usando CPU.', e)

    t0 = time.time()
    engine = MRT3Engine(
        checkpoint_path=args.checkpoint,
        encoder_path=args.encoder,
        temperature=args.temperature,
        top_k=args.top_k,
        cfg_scales={'musiccoca': args.cfg_musiccoca, 'audio': args.cfg_audio, 'role': args.cfg_role},
    )
    load_sec = time.time() - t0
    log.info('Carga del modelo: %.1f s', load_sec)

    input_audio, sr = load_audio_mono_to_stereo(args.input)
    input_sec = input_audio.shape[0] / sr
    log.info('Entrada: %.2f s (%d muestras, %d Hz)', input_sec, input_audio.shape[0], sr)

    t0 = time.time()
    waveform, _ = engine.generate(
        input_audio=input_audio,
        style=args.prompt,
        role=args.role,
    )
    gen_sec = time.time() - t0
    out_sec = waveform.num_samples / SAMPLE_RATE
    rtf = gen_sec / out_sec if out_sec > 0 else float('inf')

    write_audio(args.output, waveform.samples, SAMPLE_RATE)
    log.info('Salida: %.2f s -> %s', out_sec, args.output)

    proc = psutil.Process()
    metrics = {
        'load_sec': round(load_sec, 3),
        'input_sec': round(input_sec, 3),
        'output_sec': round(out_sec, 3),
        'gen_sec': round(gen_sec, 3),
        'rtf': round(rtf, 4),
        'ram_gb': round(proc.memory_info().rss / 1e9, 2),
        'backend': str(jax.devices()[0]),
        'prompt': args.prompt,
        'role': args.role,
    }
    try:
        import subprocess
        smi = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=5)
        if smi.returncode == 0:
            used, total = smi.stdout.strip().split(', ')
            metrics['vram_used_gb'] = round(float(used) / 1024, 2)
            metrics['vram_total_gb'] = round(float(total) / 1024, 2)
    except Exception:
        pass

    print(json.dumps(metrics, indent=2))
    if args.metrics:
        Path(args.metrics).write_text(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
