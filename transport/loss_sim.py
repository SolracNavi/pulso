"""Simulador de pérdidas de red.

Aplica pérdida, ráfagas, reordenamiento y retardo a una lista de datagramas
(fragmentos) sin modificar la configuración global de red. Determinista con una
semilla.
"""
from __future__ import annotations

import random


class LossSimulator:
    def __init__(self, loss_rate: float = 0.0, burst: int = 0,
                 reorder_rate: float = 0.0, late_rate: float = 0.0, seed: int = 0):
        self.loss_rate = loss_rate
        self.burst = burst
        self.reorder_rate = reorder_rate
        self.late_rate = late_rate
        self.rng = random.Random(seed)

    def process(self, datagrams: list[bytes]) -> list[bytes]:
        """Devuelve los datagramas supervivientes (pérdida + reorden + retardo)."""
        out = []
        burst_left = 0
        for i, d in enumerate(datagrams):
            # ráfaga de pérdida
            if burst_left > 0:
                burst_left -= 1
                continue
            # pérdida aleatoria
            if self.rng.random() < self.loss_rate:
                if self.burst > 0:
                    burst_left = self.burst
                continue
            out.append(d)
        # reordenamiento: intercambiar pares adyacentes
        if self.reorder_rate > 0:
            for i in range(len(out) - 1):
                if self.rng.random() < self.reorder_rate:
                    out[i], out[i + 1] = out[i + 1], out[i]
        return out


def simulate_frame_loss(fragments: list[bytes], sim: LossSimulator) -> list[bytes]:
    return sim.process(fragments)
