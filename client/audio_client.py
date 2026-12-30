#!/usr/bin/env python3
"""Cliente de audio en vivo: captura → UDP v3 → reproduce acompañamiento.

Uso:
    python client/audio_client.py --server 127.0.0.1 --token "$(cat ~/.local/state/magenta-linux/credentials/auth_token)" --prompt bass --role bass

Usa sounddevice (PipeWire/JACK/ALSA). Monitoreo directo del instrumento y
reproducción del acompañamiento sin realimentar (usar auriculares).

El transporte es **UDP v3**: la identidad de flujo y la clave
efímera se obtienen del plano de control HTTP autenticado
(``/api/session/start``) mediante ``--token``, o se pasan explícitamente con
``--stream-id``/``--session-key`` (diagnóstico). No se duplica el protocolo:
se usa ``transport.channel.AudioChannel``.

El cliente en vivo es experimental (ver ``docs/capabilities.md``).
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

try:
    import sounddevice as sd
except Exception as exc:  # ImportError (sin sounddevice) u OSError (sin PortAudio)
    sd = None
    _AUDIO_IMPORT_ERROR = (
        'no se pudo cargar la biblioteca de audio (PortAudio/sounddevice): '
        f'{exc}. Instalá PortAudio y libsndfile con el gestor de paquetes de tu '
        'distribución (p. ej. `sudo apt install libportaudio2 libsndfile1`) y '
        'reintentá.'
    )

from audio.constants import FRAME_SAMPLES, SAMPLE_RATE
from transport.channel import AudioChannel, DEFAULT_SERVER_PORT
from transport.credentials import TransportCredentials
from audio import monitor


def _dbfs(x: np.ndarray) -> float:
    return monitor.rms_dbfs(x)


def _resolve_token(args) -> str | None:
    """Resuelve la credencial de administración: ``--token`` o el entorno.

    Se admite ``MAGENTA_AUTH_TOKEN`` como mecanismo para que los guiones de
    arranque entreguen la credencial al cliente **sin exponerla** como argumento
    visible de la línea de comandos (ni en ``ps`` ni en registros). ``--token``
    tiene prioridad sobre el entorno.
    """
    if args.token:
        return args.token
    return os.environ.get('MAGENTA_AUTH_TOKEN') or None


def _resolve_target(args):
    """Resuelve el destino de conexión una sola vez.

    Devuelve ``(base_url, resolved_host)``. El nombre se resuelve a una dirección
    IP coherente y validada por la política de red **antes** de transmitir
    credenciales; esa misma dirección se reutiliza para HTTP y UDP, evitando
    resoluciones posteriores independientes que pudieran divergir.
    """
    from transport.netpolicy import resolve_protected_host
    resolved_host = resolve_protected_host(args.server, scheme='http')
    base_url = f'http://{resolved_host}:{args.http_port}'
    return base_url, resolved_host


def _resolve_credentials(args, base_url: str) -> TransportCredentials:
    """Obtiene credenciales de transporte desde HTTP o desde argumentos explícitos."""
    if args.stream_id is not None and args.session_key is not None:
        return TransportCredentials(
            stream_id=int(args.stream_id, 16),
            session_key=bytes.fromhex(args.session_key),
        )
    token = _resolve_token(args)
    if token:
        from client.control import request_transport_session
        return request_transport_session(base_url, token, style=args.prompt,
                                         role=args.role, takeover=args.takeover)
    print('error: se requiere --token, MAGENTA_AUTH_TOKEN o bien '
          '--stream-id y --session-key', file=sys.stderr)
    raise SystemExit(2)


def _stop_own_session(base_url: str, args, stream_id: int) -> None:
    """Solicita al servidor detener la propia sesión identificada por ``stream_id``.

    Cierre explícito y de mejor esfuerzo: identifica la sesión por su
    identidad de transporte vigente y delega en el servidor la comprobación de
    autorización e identidad. No hace nada en modo diagnóstico
    (``--stream-id``/``--session-key``), donde no hay sesión HTTP que liberar.
    """
    token = _resolve_token(args)
    if not token:
        return
    try:
        from client.control import request_session_stop
        request_session_stop(base_url, token, stream_id)
    except Exception:
        # Nunca impedir la salida del cliente por un error de cierre.
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--server', required=True,
                    help='Host del servidor de control/inferencia (HTTP y UDP).')
    ap.add_argument('--port', type=int, default=DEFAULT_SERVER_PORT,
                    help='Puerto UDP del transporte de audio.')
    ap.add_argument('--http-port', type=int, default=7860,
                    help='Puerto HTTP del plano de control.')
    ap.add_argument('--token', default=None,
                    help='Token de administración para obtener la sesión de transporte.')
    ap.add_argument('--stream-id', default=None,
                    help='Identidad de flujo v3 en hex (diagnóstico, sin HTTP).')
    ap.add_argument('--session-key', default=None,
                    help='Clave efímera v3 en hex (diagnóstico, sin HTTP).')
    ap.add_argument('--prompt', default='bass')
    ap.add_argument('--role', default='bass')
    ap.add_argument('--input-device', default=None, help='Índice o subcadena del dispositivo.')
    ap.add_argument('--output-device', default=None)
    ap.add_argument('--input-gain-db', type=float, default=15.0)
    ap.add_argument('--monitor', action='store_true', help='Monitoreo directo del instrumento.')
    ap.add_argument('--takeover', action='store_true',
                    help='Sustituir explícitamente una sesión musical activa.')
    args = ap.parse_args()

    if sd is None:
        print(f'error: {_AUDIO_IMPORT_ERROR}', file=sys.stderr)
        raise SystemExit(1)

    if args.input_device is not None and args.input_device.isdigit():
        args.input_device = int(args.input_device)
    if args.output_device is not None and args.output_device.isdigit():
        args.output_device = int(args.output_device)

    try:
        # Resolver el destino una sola vez (y validar la política) antes de
        # transmitir credenciales; reutilizar la misma dirección para HTTP y UDP.
        base_url, resolved_host = _resolve_target(args)
        creds = _resolve_credentials(args, base_url)
    except RuntimeError as e:
        # Sesión ocupada (409), credencial inválida (401), canal remoto no
        # protegido (403) o nombre sin resolver: terminar con mensaje claro.
        print(f'error: {e}', file=sys.stderr)
        raise SystemExit(1)

    channel = None
    try:
        try:
            in_ch = min(2, sd.query_devices(args.input_device, kind='input')['max_input_channels'])
            out_ch = min(2, sd.query_devices(args.output_device, kind='output')['max_output_channels'])
        except Exception as exc:
            print(f'error: no se pudieron enumerar los dispositivos de audio: {exc}. '
                  'Revisá que haya una interfaz de audio conectada y que PortAudio '
                  'pueda acceder al servidor de sonido (ALSA/PipeWire/PulseAudio/JACK).',
                  file=sys.stderr)
            raise SystemExit(1)

        gain = 10 ** (args.input_gain_db / 20)

        channel = AudioChannel(local_port=0, remote_host=resolved_host,
                               remote_port=args.port,
                               role='client', stream_id=creds.stream_id,
                               session_key=creds.session_key)

        inputs: queue.Queue[np.ndarray] = queue.Queue()
        outputs: queue.Queue[np.ndarray] = queue.Queue()

        def callback(indata, outdata, frames, time_info, status):
            del frames, time_info
            if status:
                print(status, file=sys.stderr)
            inputs.put(indata.copy())
            try:
                outdata[:] = outputs.get_nowait()
            except queue.Empty:
                outdata.fill(0)

        try:
            stream = sd.Stream(
                samplerate=SAMPLE_RATE, blocksize=FRAME_SAMPLES,
                device=(args.input_device, args.output_device),
                channels=(in_ch, out_ch), dtype='float32', callback=callback,
            )
        except Exception as exc:
            print(f'error: no se pudo abrir el dispositivo de audio: {exc}. '
                  'Revisá que el dispositivo no esté ocupado por otra aplicación, '
                  'que la frecuencia de muestreo sea compatible y que el dispositivo '
                  'seleccionado exista (--input-device/--output-device).',
                  file=sys.stderr)
            raise SystemExit(1)
        print(f'Jamming: prompt={args.prompt!r} role={args.role!r} server={args.server} '
              f'ganancia {args.input_gain_db:+.1f} dB. Ctrl-C para salir.')
        last = 0.0
        last_out = np.zeros((FRAME_SAMPLES, 2), dtype=np.float32)
        with stream:
            try:
                while True:
                    block = np.clip(inputs.get() * gain, -1.0, 1.0)
                    if block.shape[1] == 1:
                        block = np.concatenate([block, block], axis=1)
                    channel.send_frame(block)
                    out = channel.recv_frame_frag(timeout=0.05)
                    if out is not None and out.shape[0]:
                        samples = out if out_ch == 2 else out[:, :1]
                        outputs.put(samples.astype(np.float32))
                        last_out = out
                    if time.time() - last >= 1.0:
                        last = time.time()
                        clip = monitor.clipping_count(block)
                        leak = monitor.output_leakage(block, last_out)
                        flag = ' [SATURACIÓN]' if clip else ''
                        fb = ' [REALIMENTACIÓN]' if leak > 0.3 else ''
                        print(f'input {_dbfs(block):6.1f} dBFS | clip {clip}{flag}{fb} '
                              f'| leak {leak:.2f} | stats {channel.stats}')
            except KeyboardInterrupt:
                pass
    finally:
        # Liberar recursos locales y solicitar la detención de la propia
        # sesión en cualquier salida (Ctrl-C, error de dispositivo, excepción
        # recuperable), incluso si la sesión ya se obtuvo y falla la inicialización.
        if channel is not None:
            channel.close()
        _stop_own_session(base_url, args, creds.stream_id)


if __name__ == '__main__':
    main()
