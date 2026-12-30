"""El registro «Generadas N tramas».

El registro contaba grupos de transferencia en lugar de tramas: 157 tramas en
grupos de 50 se registraban como «4 tramas». Se corrige para contar las tramas
reales y, si hay más de un grupo, informar los grupos como métrica independiente.
"""
from __future__ import annotations

import logging

import numpy as np

from inference.engine import AUDIO_RVQ, FRAME_SAMPLES, MRT3Engine


class _StepOutput:
    def __init__(self, values):
        self.values = values


class _System:
    def init_state(self, seed):
        return object()

    def _build_conditioning(self, *a, **k):
        return object(), object()

    def _jit_streaming_step(self, *a, **k):
        return _StepOutput(np.zeros((1, FRAME_SAMPLES, 2), np.float32)), object(), None


def _make_engine() -> MRT3Engine:
    e = MRT3Engine.__new__(MRT3Engine)
    e.cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}
    e.temperature = 1.0
    e.top_k = 30
    e._seed = 0
    e._params = {}
    e._system = _System()
    return e


def test_generate_logs_frame_count_not_groups(caplog):
    e = _make_engine()
    tokens = np.zeros((157, AUDIO_RVQ), np.int32)  # 157 tramas -> 4 grupos de 50

    with caplog.at_level(logging.INFO, logger='inference.engine'):
        wav, _ = e.generate(input_tokens=tokens, role=None)

    assert wav.num_samples == 157 * FRAME_SAMPLES
    tramas = [r.message for r in caplog.records if 'tramas en' in r.message]
    assert tramas, 'no se registró el contador de tramas'
    assert 'Generadas 157 tramas' in tramas[0]
    assert 'Generadas 4 tramas' not in tramas[0]
    # Los grupos se informan como métrica independiente.
    grupos = [r.message for r in caplog.records if 'grupos de' in r.message]
    assert any('4 grupos de 50' in g for g in grupos)


def test_generate_single_group_logs_no_group_metric(caplog):
    e = _make_engine()
    tokens = np.zeros((40, AUDIO_RVQ), np.int32)  # un único grupo (< 50)

    with caplog.at_level(logging.INFO, logger='inference.engine'):
        wav, _ = e.generate(input_tokens=tokens, role=None)

    assert wav.num_samples == 40 * FRAME_SAMPLES
    tramas = [r.message for r in caplog.records if 'tramas en' in r.message]
    assert any('Generadas 40 tramas' in t for t in tramas)
    # Un solo grupo: no se informa una métrica de grupos redundante.
    assert not any('grupos de' in r.message for r in caplog.records)
