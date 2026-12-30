"""Sesión de streaming A2A (Etapa B).

Encapsula el estado persistente del encoder y del Depthformer para procesar
audio incrementalmente, trama a trama (40 ms), sin recalcular el contexto.

El estilo (MusicCoCa) se embebe una sola vez por sesión.
"""
from __future__ import annotations

import logging

import numpy as np
import jax
import jax.numpy as jnp
import sequence_layers.jax as sl

from magenta_rt import audio as mrt_audio
from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE, ROLE_NAMES

from inference.engine import FRAME_SAMPLES, SAMPLE_RATE, MRT3Engine

logger = logging.getLogger(__name__)


class StreamSession:
    """Procesa audio de entrada incrementalmente y devuelve acompañamiento.

    Uso:
        engine = MRT3Engine(...)
        session = engine.new_session(style="bass", role="bass")
        out = session.process(chunk)  # chunk: float32 [T, 2] a 48 kHz
    """

    def __init__(
        self,
        engine: MRT3Engine,
        style=None,
        role: str | None = None,
        cfg_scales: dict[str, float] | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        style_rvq_levels: int | None = 6,
        seed: int = 0,
    ):
        self.engine = engine
        self.cfg_scales = dict(cfg_scales or engine.cfg_scales)
        self.temperature = engine.temperature if temperature is None else temperature
        self.top_k = engine.top_k if top_k is None else top_k
        self._seed = seed

        # Estilo embebido una sola vez.
        self.style_tokens = engine.style_tokens(style)
        if style_rvq_levels is not None:
            self.style_tokens[style_rvq_levels:] = [-1] * (len(self.style_tokens) - style_rvq_levels)
        self.role_token = [-1] if role is None else [ROLE_NAMES.index(role)]

        # Estado persistente.
        self.depthformer_state = None
        self.encoder_state = None
        self.encoder_primed = False  # el encoder tiene 1 trama de retardo
        self.pending = np.zeros((0, 2), dtype=np.float32)
        self.frames_in = 0
        self.frames_out = 0

        # Pre-compilar el condicionamiento estático (estilo + rol + CFG): solo se
        # actualizan los 8 tokens de entrada por trama (evita reconstruirlo).
        engine = self.engine
        pos = 0
        self._input_slice = slice(0, 0)
        self._input_offset = 0
        for cfg in engine._system._model.input_configs:
            n = cfg.rvq_truncation_level
            if cfg.key == INPUT_SPECTROSTREAM.key:
                self._input_slice = slice(pos, pos + n)
                self._input_offset = cfg.token_offset
                break
            pos += n
        placeholder = {
            MUSICCOCA.key: self.style_tokens,
            INPUT_SPECTROSTREAM.key: [-1] * INPUT_SPECTROSTREAM.rvq_truncation_level,
            ROLE.key: self.role_token,
        }
        block, self._constants = engine._system._build_conditioning(
            placeholder, self.cfg_scales, self.temperature, self.top_k
        )
        self._block_values = np.asarray(block.values[0, 0]).copy()

    def reset(self) -> None:
        """Reinicia el contexto musical (encoder + Depthformer)."""
        self.depthformer_state = None
        self.encoder_state = None
        self.encoder_primed = False
        self.pending = np.zeros((0, 2), dtype=np.float32)
        self.frames_in = 0
        self.frames_out = 0

    def process(self, chunk: np.ndarray) -> mrt_audio.Waveform:
        """Procesa un chunk de audio float32 [T, 2] a 48 kHz.

        Las muestras sobrantes (no múltiplo de 1920) se acumulan para el
        siguiente chunk. Devuelve el audio de acompañamiento generado.
        """
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.ndim == 1:
            chunk = np.stack([chunk, chunk], axis=-1)
        samples = np.concatenate([self.pending, chunk], axis=0) if self.pending.shape[0] else chunk
        num_frames = samples.shape[0] // FRAME_SAMPLES
        self.pending = samples[num_frames * FRAME_SAMPLES:]

        engine = self.engine
        outputs = []
        for i in range(num_frames):
            frame = samples[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES]

            # 1) Encoder incremental.
            if self.encoder_state is None:
                self.encoder_state = engine._encoder_init_state
            codes, self.encoder_state = engine._encode_step_fn(
                jnp.asarray(frame[None], dtype=jnp.float32), self.encoder_state
            )
            codes = np.asarray(jax.device_get(codes))[0, 0]  # [8]
            self.frames_in += 1

            # El encoder tiene 1 trama de retardo: descartar la primera salida.
            if not self.encoder_primed:
                self.encoder_primed = True
                continue

            # 2) Depthformer (1 paso, estado persistente).
            cond = self._block_values.copy()
            cond[self._input_slice] = codes + self._input_offset
            block = sl.Sequence.from_values(cond.reshape(1, 1, -1))
            if self.depthformer_state is None:
                self.depthformer_state = engine._system.init_state(self._seed)
            step_output, self.depthformer_state, _ = engine._system._jit_streaming_step(
                engine._params, block, self._constants, self.depthformer_state
            )
            outputs.append(step_output)
            self.frames_out += 1

        if not outputs:
            return mrt_audio.Waveform(np.zeros((0, 2), dtype=np.float32), SAMPLE_RATE)
        if len(outputs) == 1:
            # Evitar concatenate_sequences (costoso ~8ms) para una sola trama.
            samples_out = outputs[0].values[0]
        else:
            samples_out = sl.Sequence.concatenate_sequences(outputs).values[0]
        samples_out = np.asarray(jax.device_get(samples_out)).astype(np.int16)
        return mrt_audio.Waveform(samples_out.astype(np.float32) / 32768.0, SAMPLE_RATE)
