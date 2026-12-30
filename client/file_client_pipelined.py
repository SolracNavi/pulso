#!/usr/bin/env python3
"""Cliente de archivo PIPELINED.

Corrige el problema metodológico de `file_client.py --pace`, que serializaba
`send → sleep → recv` y añadía RTT + latencia de inferencia a cada trama. Aquí
el envío (a ritmo fijo de 40 ms, reloj monotónico) y la recepción (independiente,
bloqueante) corren en hilos separados: enviar una trama NO depende de recibir la
respuesta de la anterior.

Mide por separado: paquetes enviados/recibidos, perdidos (gap de secuencia),
tardíos (fuera de orden), desfase de reloj y duración.
"""
from __future__ import annotations

import argparse
import sys
import threading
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
    ap.add_argument('--frame-ms', type=float, default=40.0, help='Intervalo de envío en ms.')
    args = ap.parse_args()

    creds = _creds(args)
    audio, sr = load_audio_mono_to_stereo(args.input)
    num_frames = audio.shape[0] // FRAME_SAMPLES
    audio = audio[: num_frames * FRAME_SAMPLES]
    print(f'entrada: {num_frames} tramas ({audio.shape[0]} muestras)')

    channel = AudioChannel(local_port=0, remote_host=args.server, remote_port=args.port,
                           role='client', stream_id=creds.stream_id,
                           session_key=creds.session_key)
    interval = args.frame_ms / 1000.0
    outputs: list[np.ndarray | None] = [None] * max(0, num_frames - 1)
    t0 = time.monotonic()
    errors: list[str] = []

    def send_loop():
        for i in range(num_frames):
            frame = audio[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES]
            channel.send_frame(frame)
            # Ritmo fijo: el próximo envío se programa contra el reloj de inicio.
            target = t0 + (i + 1) * interval
            dt = target - time.monotonic()
            if dt > 0:
                time.sleep(dt)

    def recv_loop():
        # La primera trama se descarta (retardo del encoder); se esperan n-1.
        # Timeout total para no colgarse si el servidor descarta tramas.
        deadline = time.monotonic() + (num_frames * interval) + 60
        for i in range(num_frames - 1):
            while True:
                out = channel.recv_frame_frag(timeout=0.05)
                if out is not None:
                    break
                if time.monotonic() > deadline:
                    return  # abandona (servidor sin más respuestas)
            outputs[i] = out

    sender = threading.Thread(target=send_loop, daemon=True)
    receiver = threading.Thread(target=recv_loop, daemon=True)
    sender.start()
    receiver.start()
    sender.join()
    receiver.join()
    dt = time.monotonic() - t0

    valid = [o for o in outputs if o is not None]
    if valid:
        samples = np.concatenate(valid, axis=0)
        write_audio(args.output, samples, sr)
        print(f'salida: {len(valid)} tramas -> {args.output}')
    else:
        print('sin salida')

    st = channel.stats
    drift = dt - num_frames * interval
    print(f'transporte: {dt:.2f}s (ideal {num_frames * interval:.1f}s, '
          f'desfase {drift:+.2f}s); stats={st}')
    print(f'pérdida: {st["lost"]}/{st["sent"]} '
          f'({100 * st["lost"] / max(st["sent"], 1):.2f}%), tardías: {st["late"]}')
    if errors:
        print('errores:', errors)
    channel.close()


if __name__ == '__main__':
    main()
