"""Motor de inferencia A2A (audio-to-audio) de MRT3 sobre el backend JAX.

Reutiliza el backend oficial `magenta-rt` (vendored) y añade la pieza que falta
en el backend JAX: la codificación del audio de entrada a tokens SpectroStream
y el bucle de generación A2A con condicionamiento por trama.

Estrategia (ver docs/architecture.md):
- El checkpoint `mrt3_base.safetensors` contiene el Depthformer + el decodificador
  SpectroStream + el cuantizador (params.soundstream.{decoder,quantizer}).
- El *encodificador* de entrada está en `encoder.safetensors` (params.encoder),
  un recurso separado. Aquí se carga e inyecta en el SpectroStream.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import safetensors.flax as safetensors_flax
import safetensors.numpy as safetensors_numpy
import flax.traverse_util as flaxtu
import sequence_layers.jax as sl

from magenta_rt import audio as mrt_audio
from magenta_rt import paths as mrt_paths
from magenta_rt.config import (
    INPUT_SPECTROSTREAM,
    MUSICCOCA,
    ROLE,
    ROLE_NAMES,
)
from magenta_rt.jax import spectrostream as ss_mod
from magenta_rt.jax import system as mrt_system
from magenta_rt.jax.system import MagentaRTSystem

from audio.constants import SAMPLE_RATE, FRAME_SAMPLES, FRAMES_PER_SEC, OFFLINE_ALIGNMENT_FRAMES  # re-export
from inference.alignment import align_offline_output

logger = logging.getLogger(__name__)

AUDIO_RVQ = INPUT_SPECTROSTREAM.rvq_truncation_level  # 8
OUTPUT_RVQ = 12  # SPECTROSTREAM.rvq_truncation_level

# Tamaño del grupo para la transferencia de la salida
# generada desde GPU a RAM del anfitrión. La transferencia individual (1 trama)
# obliga a ``jax.device_get`` a esperar a la GPU en cada paso (≈23 % más lenta en
# FP32 según una validación previa). Agrupar varias tramas mantiene la memoria
# GPU acotada (cada trama son ≈15 KiB) y evita sincronizaciones innecesarias. El
# valor 1 reproduce la transferencia individual (referencia para comparar
# rendimiento). La elección definitiva queda sujeta a la medición física en GPU
#; no se expone como opción pública.
OUTPUT_TRANSFER_GROUP_FRAMES = 50


# Corregir la pérdida accidental de una trama por coma flotante.
# ``1.16 * 25`` es exactamente 29 en decimal, pero en float64 da ≈28.999999…;
# ``int()`` truncaba a 28. Un epsilon de 1e-6 absorbe el error de representación
# (del orden de 1e-13 para duraciones ≤ 8 s) sin cambiar la política de
# truncamiento para duraciones verdaderamente fraccionarias (p. ej. 1.14 s = 28.5
# tramas sigue siendo 28).
_FRAME_EPSILON = 1e-6


def _frames_for_seconds(seconds: float, frames_per_sec: int) -> int:
    """Tramas enteras para una duración en segundos, sin perder tramas por FP."""
    return int(seconds * frames_per_sec + _FRAME_EPSILON)


def load_nested_safetensors(path: Path | str) -> dict:
    """Carga un .safetensors como dict anidado estilo Flax (params -> ...)."""
    flat = safetensors_flax.load_file(str(path))
    nested = {tuple(k.split('/')): v for k, v in flat.items()}
    return flaxtu.unflatten_dict(nested)


def _cast_depthformer_bf16(path: Path | str) -> tuple[dict, dict]:
    """Carga el checkpoint y convierte SOLO las matrices del depthformer a BF16.

    El almacenamiento BF16 **exclusivamente de
    las matrices (tensores de ≥ 2 dimensiones) del depthformer** reduce la VRAM en
    uso ≈ 4,3 GiB sin tocar encoder, decodificador SpectroStream, normalizaciones,
    sesgos, estados ni parámetros auxiliares (que permanecen en FP32). La selección
    se hace por la estructura real de parámetros (la clave ``depthformer``) y por la
    dimensionalidad, igual que la sonda experimental ``probe_mrt3.py --params
    bf16_depth``.

    Se lee en RAM del anfitrión y se convierte **antes** de subir a GPU, de modo que
    no se mantienen simultáneamente en GPU los pesos FP32 y BF16 (equipos de menor
    memoria). El checkpoint original no se modifica ni se guarda una segunda copia
    permanente.

    Devuelve ``(params, stats)``. Si no se convierte ningún tensor del depthformer,
    la estructura del motor no coincide con la esperada y se rechaza explícitamente.
    """
    flat = safetensors_numpy.load_file(str(path))  # numpy en RAM (FP32)
    nested = flaxtu.unflatten_dict({tuple(k.split('/')): v for k, v in flat.items()})
    del flat
    flattened = flaxtu.flatten_dict(nested)
    out: dict = {}
    tensors_converted = 0
    params_converted = 0
    for k, v in flattened.items():
        is_depthformer_matrix = 'depthformer' in k and v.ndim >= 2
        if v.dtype == np.float32 and is_depthformer_matrix:
            out[k] = v.astype(jnp.bfloat16)
            tensors_converted += 1
            params_converted += int(v.size)
        else:
            out[k] = v
    del nested, flattened
    if tensors_converted == 0:
        raise ValueError(
            'conversión BF16 rechazada: no se encontraron matrices del depthformer '
            '(estructura del motor distinta de la esperada); no se realiza una '
            'transformación parcial silenciosa'
        )
    params = jax.tree.map(jnp.asarray, flaxtu.unflatten_dict(out))
    del out
    stats = {
        'tensors_converted': tensors_converted,
        'params_converted': params_converted,
        'dtype': 'bfloat16',
    }
    return params, stats


class MRT3Engine:
    """Acompañamiento MRT3: audio de entrada -> audio de acompañamiento."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        encoder_path: Path | str | None = None,
        temperature: float = 1.0,
        top_k: int = 30,
        cfg_scales: dict[str, float] | None = None,
        style_model=None,
        seed: int = 0,
        precision: str = 'fp32',
    ):
        if precision not in ('fp32', 'bf16'):
            raise ValueError(f"precisión no soportada: {precision!r} (esperado 'fp32' o 'bf16')")
        self.precision = precision
        self._precision_stats: dict = {'tensors_converted': 0, 'params_converted': 0,
                                       'dtype': 'float32' if precision == 'fp32' else 'bfloat16'}
        self.cfg_scales = cfg_scales or {
            'musiccoca': 1.4,
            'audio': 0.6,
            'role': 3.6,
        }
        self.temperature = temperature
        self.top_k = top_k
        self._seed = seed

        # Los recursos (checkpoints, SpectroStream, MusicCoCa) viven en
        # <checkpoint>/../../  (p.ej. models/magenta-rt-v3/). Fijamos MAGENTA_HOME
        # para que `magenta_rt.paths` los resuelva ahí y no en ~/Documents (ro).
        mrt_paths.set_magenta_home(Path(checkpoint_path).resolve().parent.parent)

        # Conversión BF16 selectiva durante la carga, sin tocar
        # vendor/ ni los checkpoints. Se parchea temporalmente `_load_jax_weights`
        # (punto único de lectura del checkpoint) y se restaura al terminar, de
        # modo que la ruta FP32 original permanezca intacta.
        if precision == 'bf16':
            original_load = mrt_system._load_jax_weights

            def _load_selective(path):
                params, stats = _cast_depthformer_bf16(path)
                self._precision_stats.update(stats)
                return params

            mrt_system._load_jax_weights = _load_selective
        try:
            # Depthformer + decodificador SpectroStream (backend oficial JAX).
            logger.info('Cargando checkpoint %s (precision=%s) ...', checkpoint_path, precision)
            self._system = MagentaRTSystem(
                size='mrt3_base',
                checkpoint=str(Path(checkpoint_path).resolve()),
                temperature=temperature,
                top_k=top_k,
                cfg_scales=dict(self.cfg_scales),
                style_model=style_model,
                seed=seed,
            )
        finally:
            if precision == 'bf16':
                mrt_system._load_jax_weights = original_load
        self._params = self._system._params

        if precision == 'bf16':
            logger.info(
                'BF16 selectivo: %d tensores del depthformer convertidos (%d parámetros).',
                self._precision_stats['tensors_converted'],
                self._precision_stats['params_converted'],
            )

        # Encodificador de entrada (audio -> tokens SpectroStream).
        self._build_encoder(encoder_path)

    # ------------------------------------------------------------------ encoder
    def _build_encoder(self, encoder_path: Path | str | None) -> None:
        """Construye y compila la función waveform -> codes (8 niveles RVQ).

        El encodificador SpectroStream viene incluido en el checkpoint
        (`params.soundstream.encoder`); `encoder_path` es un override opcional.
        """
        ss_config = ss_mod.stft_spectrostream_40ms_generic_48khz_stereo_config(
            rvq_truncation_level=OUTPUT_RVQ,
            encoded_truncation_level=AUDIO_RVQ,
            use_unique_codes=False,
        )
        ss = ss_mod.SpectroStream(ss_config)

        dummy = sl.Sequence(
            jnp.zeros((1, FRAME_SAMPLES, 2), dtype=jnp.float32),
            jnp.ones((1, FRAME_SAMPLES), dtype=jnp.bool_),
        )
        variables = ss.init(jax.random.PRNGKey(0), dummy, training=False)
        params = variables['params']

        # Pesos del encoder.
        if encoder_path is not None:
            logger.info('Cargando encodificador desde %s ...', encoder_path)
            enc_nested = load_nested_safetensors(encoder_path)
            params['encoder'] = enc_nested['params']['encoder']
        else:
            params['encoder'] = self._params['params']['soundstream']['encoder']

        # Pesos del cuantizador (vienen del checkpoint).
        q_embed = self._params['params']['soundstream']['quantizer']['embedding']
        params['quantizer']['embedding'] = q_embed

        self._ss = ss
        self._encoder_params = params

        def _encode_fn(waveform: jax.Array) -> jax.Array:
            # waveform: [B, T, 2] float32 en [-1, 1]
            mask = jnp.ones((waveform.shape[0], waveform.shape[1]), dtype=jnp.bool_)
            seq = sl.Sequence(waveform, mask)
            codes = ss.apply(
                {'params': params}, seq, training=False, method=ss.waveform_to_codes
            )
            return codes.values.astype(jnp.int32)  # [B, F, 8]

        self._encode_fn = jax.jit(_encode_fn)

        # Encoder incremental (step) para streaming: una trama (1920 muestras)
        # por paso, con estado persistente. Nota: el encoder causal introduce un
        # retardo de 1 trama (la salida del paso N corresponde a la trama).
        def _init_method(module, batch_size, input_spec):
            return module.waveform_to_codes_layer.get_initial_state(
                batch_size, input_spec, training=False
            )

        def _step_method(module, x_values, state):
            mask = jnp.ones((1, x_values.shape[1]), dtype=jnp.bool_)
            x = sl.Sequence(x_values, mask)
            codes, new_state = module.waveform_to_codes_layer.step(x, state, training=False)
            return codes.values.astype(jnp.int32), new_state

        self._encoder_init_state = ss.apply(
            {'params': params}, 1, dummy.channel_spec, method=_init_method
        )
        self._encode_step_fn = jax.jit(
            lambda x, s: ss.apply({'params': params}, x, s, method=_step_method)
        )
        # Pre-warm: compila el paso del encoder (evita latencia en el primer chunk).
        self._encode_step_fn(
            jnp.zeros((1, FRAME_SAMPLES, 2), dtype=jnp.float32), self._encoder_init_state
        )
        logger.info('Encodificador listo.')

    def encode(self, waveform: np.ndarray) -> np.ndarray:
        """Codifica audio [T, 2] (o [B,T,2]) a tokens SpectroStream [F, 8].

        Usa el codificador **incremental**
        trama a trama (``_encode_step_fn``), conservando el estado entre pasos, en
        lugar del lote completo (``encode_batch``). La memoria GPU deja de crecer
        con la duración (validado experimentalmente hasta 600 s en ambas
        precisiones con los presupuestos originales).

        El encoder causal introduce un retardo de 1 trama: se compensa añadiendo
        una trama final de ceros (flush) y descartando la primera salida, de modo
        que el número de tokens y la alineación temporal coinciden con el lote
        completo (100 % de coincidencia en CPU). En GPU pueden aparecer
        diferencias de redondeo que alteran un pequeño porcentaje de tokens, igual
        que ocurre entre duraciones distintas del lote completo; el modo en vivo
        ya usa este codificador.

        Returns:
            tokens int32 de shape (num_frames, 8).
        """
        samples = np.asarray(waveform, dtype=np.float32)
        if samples.ndim == 3:
            samples = samples[0]
        if samples.ndim == 1:
            samples = np.stack([samples, samples], axis=-1)
        if samples.ndim != 2:
            raise ValueError(
                f'audio de entrada con {samples.ndim} dimensiones '
                f'(esperado [T, 2] o [B, T, 2])'
            )
        num_frames = samples.shape[0] // FRAME_SAMPLES
        if num_frames == 0:
            return np.zeros((0, AUDIO_RVQ), np.int32)
        state = self._encoder_init_state
        out: list[np.ndarray] = []
        for i in range(num_frames + 1):
            if i < num_frames:
                frame = samples[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES]
            else:
                # Trama final de ceros (flush) para obtener la salida de la última
                # trama real (el encoder causal tiene 1 trama de retardo).
                frame = np.zeros((FRAME_SAMPLES, 2), np.float32)
            codes, state = self._encode_step_fn(
                jnp.asarray(frame[None], dtype=jnp.float32), state
            )
            if i:
                # La primera salida corresponde a la trama anterior (retardo) y se
                # descarta; las siguientes quedan alineadas con la entrada.
                out.append(np.asarray(jax.device_get(codes))[0, 0])
        return np.stack(out)

    def encode_batch(self, waveform: np.ndarray) -> np.ndarray:
        """Codificador de **lote completo** (referencia aislada, no usado en la
        ruta de generación).

        Se conserva para comparaciones de equivalencia/alineación con el
        codificador incremental (``encode``). Procesa todo el audio de una vez, por
        lo que su memoria GPU crece con la duración; no debe usarse para la
        generación offline de audios largos.
        """
        if waveform.ndim == 2:
            waveform = waveform[np.newaxis]
        codes = self._encode_fn(jnp.asarray(waveform, dtype=jnp.float32))
        return np.asarray(jax.device_get(codes))[0]

    def new_session(self, style=None, role=None, **kwargs) -> 'StreamSession':
        """Crea una sesión de streaming (estilo embebido una vez)."""
        from inference.streaming import StreamSession
        return StreamSession(self, style=style, role=role, **kwargs)

    def generate_streaming(
        self,
        input_audio: np.ndarray | mrt_audio.Waveform,
        style=None,
        role: str | None = None,
        seed: int = 0,
        pre_roll_sec: float = 0.0,
        pre_roll_audio: np.ndarray | None = None,
        **kwargs,
    ):
        """Genera acompañamiento con el encoder INCREMENTAL (memoria constante).

        Adecuado para archivos largos (varios minutos), a diferencia de
        `generate()` que codifica el archivo completo de una vez. Usa el encoder
        paso a paso (causal), por lo que la salida es 1 trama (40 ms) más corta,
        igual que el comportamiento oficial.
        """
        from inference.streaming import StreamSession
        session = StreamSession(self, style=style, role=role, seed=seed, **kwargs)

        if isinstance(input_audio, mrt_audio.Waveform):
            samples = input_audio.as_stereo().samples.astype(np.float32)
        else:
            samples = np.asarray(input_audio, dtype=np.float32)
        if samples.ndim == 1:
            samples = np.stack([samples, samples], axis=-1)

        # Pre-roll: calentar encoder + depthformer, descartando la salida.
        if pre_roll_sec > 0:
            if pre_roll_audio is not None:
                pre = np.asarray(pre_roll_audio, dtype=np.float32)
                if pre.ndim == 1:
                    pre = np.stack([pre, pre], axis=-1)
            else:
                pre = np.zeros((int(pre_roll_sec * SAMPLE_RATE), 2), dtype=np.float32)
            session.process(pre)

        out = session.process(samples)
        return out, session

    # -------------------------------------------------------------------- style
    def _transfer_output_group(self, group: list[jax.Array]) -> np.ndarray:
        """Transfiere un grupo de tramas de salida de GPU a RAM como int16.

        ``jax.device_get`` se invoca una vez por grupo (no por trama),
        apilando las tramas en el dispositivo (lote de ``OUTPUT_TRANSFER_GROUP_FRAMES``
        tramas como máximo). Devuelve un ndarray int16 de shape ``[G*1920, 2]`` con
        el mismo contenido y orden que la transferencia individual.
        """
        stacked = jnp.stack(group) if len(group) > 1 else group[0][None]
        return np.asarray(jax.device_get(stacked)).astype(np.int16).reshape(-1, 2)

    def style_tokens(self, style) -> list[int]:
        """Convierte un prompt/estilo a tokens MusicCoCa (12), con máscara."""
        num_rvq = MUSICCOCA.rvq_truncation_level  # 12
        if style is None:
            return [-1] * num_rvq
        if isinstance(style, (list, tuple, np.ndarray)) and not (
            isinstance(style, np.ndarray) and np.issubdtype(style.dtype, np.floating)
        ):
            tokens = [int(t) for t in style]
        else:
            # Texto -> embedding -> tokens; o embedding float directo.
            if isinstance(style, str):
                embedding = self._system.embed_style(style, use_mapper=True)
            else:
                embedding = style
            tokens = self._system.tokenize_style(embedding).tolist()
        tokens = (tokens + [-1] * num_rvq)[:num_rvq]
        return tokens

    # ---------------------------------------------------------------- generation
    def generate(
        self,
        input_audio: mrt_audio.Waveform | np.ndarray | None = None,
        input_tokens: np.ndarray | None = None,
        style=None,
        role: str | None = None,
        style_rvq_levels: int | None = 6,
        state=None,
        forced_silence_sec: float = 0.0,
        cfg_scales: dict[str, float] | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        pre_roll_sec: float = 0.0,
        pre_roll_audio: np.ndarray | None = None,
        seed: int | None = None,
    ):
        """Genera acompañamiento (una trama de 40 ms por trama de entrada).

        Args:
            input_audio: `magenta_rt.audio.Waveform` 48 kHz stereo, o ndarray
                [T, 2] float32. Se codifica en el momento.
            input_tokens: tokens SpectroStream pre-codificados (F, 8).
            style: prompt de texto, embedding o tokens MusicCoCa.
            role: uno de `config.ROLE_NAMES` o None (enmascarado).
            style_rvq_levels: niveles de estilo a conservar (resto enmascarado).
            state: estado de streaming previo (None inicia un flujo nuevo).
            forced_silence_sec: (obsoleto) forzar silencio al inicio.
            pre_roll_sec: segundos de contexto previo (silencio o `pre_roll_audio`)
                para calentar el modelo antes del audio real; la salida del
                pre-roll no se entrega, salvo sus últimas 7 tramas, que se
                reutilizan para rellenar el comienzo de la salida compensada
. Útil para evitar el "warm-up" inicial.
            pre_roll_audio: audio de pre-roll [T, 2] float32 48 kHz (si None,
                se usa silencio).

        Returns:
            (waveform, state).
        """
        if input_tokens is None:
            if input_audio is None:
                raise ValueError('Pasa input_audio o input_tokens.')
            if isinstance(input_audio, mrt_audio.Waveform):
                wav = input_audio
                if wav.sample_rate != SAMPLE_RATE:
                    raise ValueError(
                        f'input_audio debe ser {SAMPLE_RATE} Hz, no {wav.sample_rate}.'
                    )
                samples = wav.as_stereo().samples.astype(np.float32)
            else:
                samples = np.asarray(input_audio, dtype=np.float32)
            num_frames = samples.shape[0] // FRAME_SAMPLES
            samples = samples[: num_frames * FRAME_SAMPLES]
            input_tokens = self.encode(samples) if num_frames else np.zeros((0, AUDIO_RVQ), np.int32)
        else:
            input_tokens = np.asarray(input_tokens)

        style_tokens = self.style_tokens(style)
        if style_rvq_levels is not None:
            style_tokens[style_rvq_levels:] = [-1] * (len(style_tokens) - style_rvq_levels)
        role_token = [-1] if role is None else [ROLE_NAMES.index(role)]

        if state is None:
            state = self._system.init_state(self._seed if seed is None else seed)

        _cfg = dict(self.cfg_scales) if cfg_scales is None else dict(cfg_scales)
        _temp = self.temperature if temperature is None else temperature
        _topk = self.top_k if top_k is None else top_k

        def _run_step(tokens):
            nonlocal state
            conditioning = {
                MUSICCOCA.key: style_tokens,
                INPUT_SPECTROSTREAM.key: [int(t) for t in tokens[:AUDIO_RVQ]],
                ROLE.key: role_token,
            }
            block, constants = self._system._build_conditioning(
                conditioning, _cfg, _temp, _topk
            )
            step_output, state, _ = self._system._jit_streaming_step(
                self._params, block, constants, state
            )
            return step_output

        # Pre-roll: calentar el contexto del modelo (silencio o audio musical),
        # descartando la salida, para evitar el warm-up audible al inicio.
        # Se conservan las últimas ``OFFLINE_ALIGNMENT_FRAMES``
        # tramas de salida del pre-roll para rellenar el comienzo de la salida
        # compensada (en lugar de silencio). Se mantienen en el dispositivo hasta
        # el final (solo 7 tramas ≈ 105 KiB) y se transfieren una única vez.
        pre_roll_tail: list[jax.Array] = []
        if pre_roll_sec > 0:
            pre_frames = _frames_for_seconds(pre_roll_sec, FRAMES_PER_SEC)
            if pre_roll_audio is not None:
                pre_tokens = self.encode(np.asarray(pre_roll_audio, dtype=np.float32))
            else:
                pre_tokens = np.full((pre_frames, AUDIO_RVQ), -1, dtype=np.int32)
            for tok in pre_tokens[:pre_frames]:
                step_output = _run_step(tok)
                pre_roll_tail.append(step_output.values[0])
                if len(pre_roll_tail) > OFFLINE_ALIGNMENT_FRAMES:
                    pre_roll_tail = pre_roll_tail[-OFFLINE_ALIGNMENT_FRAMES:]

        # Transferencia progresiva de
        # resultados a RAM del anfitrión, en grupos de tramas. Los tensores se
        # acumulan en GPU solo hasta ``OUTPUT_TRANSFER_GROUP_FRAMES`` tramas y
        # luego se pasan a int16 numpy en RAM (no se acumula la secuencia completa
        # en GPU ni se concatena en el dispositivo). La salida es idéntica en
        # contenido: la conversión float32→int16 es por muestra, y concatenar en
        # RAM int16 equivale a concatenar en GPU y luego convertir. La agrupación
        # evita que ``jax.device_get`` espere a la GPU en cada trama.
        outputs: list[np.ndarray] = []
        device_group: list[jax.Array] = []
        t0 = time.time()
        for tokens in input_tokens:
            step_output = _run_step(tokens)
            # `step_output.values` es [1, 1920, 2] float32 en el dispositivo;
            # [0] quita la dimensión de lote. Se difiere la transferencia a RAM
            # hasta completar el grupo.
            device_group.append(step_output.values[0])
            if len(device_group) >= OUTPUT_TRANSFER_GROUP_FRAMES:
                outputs.append(self._transfer_output_group(device_group))
                device_group = []
        if device_group:
            outputs.append(self._transfer_output_group(device_group))

        elapsed = time.time() - t0
        # Contar las tramas realmente generadas (una por token de
        # entrada), no los grupos de transferencia. ``len(outputs)`` contaba
        # grupos (p. ej. 4 grupos para 157 tramas en grupos de 50).
        n_frames = len(input_tokens)
        if n_frames:
            logger.info(
                'Generadas %d tramas en %.2fs (%.1f ms/trama, %.1f tramas/s)',
                n_frames, elapsed, elapsed / n_frames * 1000, n_frames / elapsed,
            )
            if len(outputs) > 1:
                logger.info(
                    'Transferencia en %d grupos de %d tramas',
                    len(outputs), OUTPUT_TRANSFER_GROUP_FRAMES,
                )
        if outputs:
            samples = np.concatenate(outputs, axis=0)
            # Compensación temporal offline centralizada. Se
            # retrasa la salida 7 tramas (280 ms) conservando la duración exacta;
            # sin pre-roll se antepone silencio y con pre-roll se reutilizan las
            # últimas 7 tramas generadas durante el pre-roll. Nunca wrap circular.
            pre_roll_tail_int16 = None
            if pre_roll_tail:
                pre_roll_tail_int16 = self._transfer_output_group(pre_roll_tail)
            samples = align_offline_output(samples, pre_roll_tail=pre_roll_tail_int16)
            waveform = mrt_audio.Waveform(
                samples.astype(np.float32) / 32768.0, sample_rate=SAMPLE_RATE
            )
        else:
            waveform = mrt_audio.Waveform(np.zeros((0, 2), np.float32), SAMPLE_RATE)
        return waveform, state
