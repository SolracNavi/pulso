#!/usr/bin/env python3
"""Cliente de audio basado en archivo (prueba de transporte sin hardware).

Envía un WAV por UDP (v3) al servidor y recibe el acompañamiento generado,
guardándolo en un WAV. Útil para pruebas loopback. El cliente de audio real
(sounddevice) está en `client/audio_client.py`.

La identidad de transporte v3 se obtiene del plano de control HTTP autenticado
(``--token``) o se pasa explícitamente (``--stream-id``/``--session-key``).

Uso:
    python client/file_client.py entrada.wav salida.wav --server 127.0.0.1 --token <token>
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from audio.io import load_audio_mono_to_stereo, write_audio
from audio.constants import FRAME_SAMPLES
from transport.channel import AudioChannel, DEFAULT_SERVER_PORT
from transport.credentials import TransportCredentials


def _creds(args) -> TransportCredentials:
    if args.stream_id is not None and args.session_key is not None:
        return TransportCredentials(stream_id=int(args.stream_id, 16),
                                    session_key=bytes.fromhex(args.session_key))
    if args.token:
        from client.control import request_transport_session
        return request_transport_session(
            f'http://{args.server}:{args.http_port}', args.token)
    raise SystemExit('error: se requiere --token o bien --stream-id y --session-key')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('--server', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=DEFAULT_SERVER_PORT)
    ap.add_argument('--http-port', type=int, default=7860)
    ap.add_argument('--token', default=None)
    ap.add_argument('--stream-id', default=None)
    ap.add_argument('--session-key', default=None)
    ap.add_argument('--pace', action='store_true', help='Enviar a ritmo real (40 ms/trama).')
    args = ap.parse_args()

    creds = _creds(args)
    audio, sr = load_audio_mono_to_stereo(args.input)
    num_frames = audio.shape[0] // FRAME_SAMPLES
    audio = audio[: num_frames * FRAME_SAMPLES]
    print(f'entrada: {num_frames} tramas ({audio.shape[0]} muestras)')

    channel = AudioChannel(local_port=0, remote_host=args.server, remote_port=args.port,
                           role='client', stream_id=creds.stream_id,
                           session_key=creds.session_key)

    outputs = []
    t0 = time.time()
    for i in range(num_frames):
        frame = audio[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES]
        channel.send_frame(frame)
        if args.pace:
            time.sleep(0.04)
        # Recibir salida correspondiente (excepto la primera trama, retardo del encoder).
        if i > 0:
            out = channel.recv_frame_frag(timeout=0.05)
            if out is not None:
                outputs.append(out)
    dt = time.time() - t0

    if outputs:
        samples = np.concatenate(outputs, axis=0)
        write_audio(args.output, samples, sr)
        print(f'salida: {len(outputs)} tramas ({samples.shape[0]} muestras) -> {args.output}')
    else:
        print('sin salida')
    print(f'transporte: {dt:.2f}s; stats={channel.stats}')
    channel.close()


if __name__ == '__main__':
    main()
