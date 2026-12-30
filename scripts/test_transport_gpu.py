#!/usr/bin/env python3
"""Test loopback completo: transporte UDP + streaming + inferencia (GPU).

Envía 2 s de audio a ritmo real (40 ms/trama) por UDP, recibe el acompañamiento
y verifica que sea no-silencio tras el warm-up.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import threading
import time
import logging
import numpy as np
import jax

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

from inference.engine import MRT3Engine, FRAME_SAMPLES, SAMPLE_RATE
from transport.channel import AudioChannel


def main():
    gpu = jax.devices('gpu')[0]
    jax.config.update('jax_default_device', gpu)
    print('GPU:', gpu, flush=True)

    engine = MRT3Engine(checkpoint_path='models/magenta-rt-v3/checkpoints/mrt3_base.safetensors')
    print('ENGINE LOADED', flush=True)
    session = engine.new_session(style='bass', role='bass')

    server = AudioChannel(local_port=7861)
    running = [True]
    server_sent_peaks = []

    def server_loop():
        while running[0]:
            frame = server.recv(FRAME_SAMPLES)
            out = session.process(frame)
            if out.num_samples:
                server_sent_peaks.append(float(np.abs(out.samples).max()))
                server.send(out.samples)

    threading.Thread(target=server_loop, daemon=True).start()

    # 2 s de tono (50 tramas).
    t = np.arange(FRAME_SAMPLES * 50) / SAMPLE_RATE
    tone = 0.4 * np.sin(2 * np.pi * 220 * t)
    audio = np.stack([tone, tone * 0.9], axis=-1).astype(np.float32)

    client = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=7861)
    t0 = time.time()
    received = []
    for i in range(50):
        client.send(audio[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES])
        if i > 0:  # el encoder tiene 1 trama de retardo
            out = client.recv(FRAME_SAMPLES)
            received.append(out)
    wall = time.time() - t0

    received = np.concatenate(received, axis=0)
    peak = float(np.abs(received).max())
    # RTF real de transporte+inferencia (49 tramas de audio = 1.96 s).
    rtf = wall / 1.96
    print(f'recibidas {received.shape[0]} muestras, peak {peak:.3f}', flush=True)
    print(f'wall {wall:.2f}s, RTF extremo-a-extremo (transporte+inferencia): {rtf:.3f}', flush=True)
    print(f'server outputs (primeros 3 peaks): {[round(p,3) for p in server_sent_peaks[:3]]}', flush=True)
    print(f'server stats: {server.stats}', flush=True)
    print('OK' if peak > 0.01 else 'ERROR (silencio)', flush=True)

    running[0] = False
    server.close()
    client.close()


if __name__ == '__main__':
    main()
