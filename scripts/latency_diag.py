#!/usr/bin/env python3
"""Diagnóstico de latencia extremo a extremo.

Mide el RTT de red (echo UDP) y reporta el desglose de latencia del servidor
(medido por la instrumentación) + la estimación de extremo a extremo. No asume
sincronización de relojes entre máquinas: el RTT se mide por round-trip, y los
demás tiempos son del lado del servidor.

Uso: python scripts/latency_diag.py <server_ip> [udp_port]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transport.channel import AudioChannel, DEFAULT_SERVER_PORT
from audio.constants import FRAME_SAMPLES
import numpy as np


def measure_rtt(server_ip, port, attempts=5):
    """Mide el RTT con un eco UDP (el AudioServer devuelve el audio procesado).

    En ausencia de un modo eco puro, se envía una trama de silencio y se mide el
    tiempo hasta recibir una respuesta (incluye inferencia; se resta después).
    """
    ch = AudioChannel(local_port=0, remote_host=server_ip, remote_port=port)
    frame = np.zeros((FRAME_SAMPLES, 2), np.float32)
    rtts = []
    for _ in range(attempts):
        t0 = time.monotonic()
        ch.send_frame(frame)
        # esperar respuesta (la respuesta a la trama anterior, por el retardo del encoder)
        while True:
            out = ch.recv_frame_frag(timeout=0.2)
            if out is not None:
                break
        rtts.append(time.monotonic() - t0)
    ch.close()
    return sorted(rtts)[len(rtts) // 2]


def main():
    server_ip = sys.argv[1] if len(sys.argv) > 1 else '127.0.0.1'
    port = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_SERVER_PORT

    rtt = measure_rtt(server_ip, port)
    print(f'RTT (round-trip, eco UDP): {rtt*1000:.1f} ms (id a {rtt*500:.1f} ms)')

    # Latencia del servidor (desde la API si está disponible).
    try:
        import urllib.request
        import json
        with urllib.request.urlopen(f'http://{server_ip}:7860/api/status', timeout=5) as r:
            st = json.load(r)['audio']
        lat = st.get('latency_ms', {})
        print(f'Desglose servidor (p50, ms):')
        print(f'  recepción UDP: {lat.get("recv_ms", 0)}')
        print(f'  cola de entrada: {lat.get("in_queue_ms", 0)}')
        print(f'  inferencia: {lat.get("inference_ms", 0)}')
        print(f'  cola de salida: {lat.get("out_queue_ms", 0)}')
        print(f'  envío UDP: {lat.get("send_ms", 0)}')
        print(f'  total servidor: {lat.get("server_total_ms", 0)} ms')
        total = rtt * 500 + lat.get('server_total_ms', 0) + rtt * 500
        print(f'\nExtremo a extremo ESTIMADO: {total:.0f} ms '
              f'(ida {rtt*500:.0f} + servidor {lat.get("server_total_ms", 0):.0f} + vuelta {rtt*500:.0f})')
        print('Nota: RTT medido por round-trip; los demás tiempos son del lado del servidor '
              '(no se asume sincronización de relojes).')
    except Exception as e:
        print(f'(no se pudo consultar la API del servidor: {e})')


if __name__ == '__main__':
    main()
