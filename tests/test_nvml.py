"""Tests de regresión para la decodificación de máscaras NVML.

Verifica la corrección del mapeo bit→motivo contra la documentación oficial de
NVIDIA (los valores 0x04, 0x20, 0x40, 0x80, 0x24, 0x84 se contrastan).
"""
from __future__ import annotations

from server.nvml import (
    decode_throttle, SW_POWER_CAP, SW_THERMAL_SLOWDOWN,
    HW_THERMAL_SLOWDOWN, HW_POWER_BRAKE_SLOWDOWN, HW_SLOWDOWN, SYNC_BOOST,
)


def test_single_bits():
    assert decode_throttle(0x01) == ['gpu_idle']
    assert decode_throttle(0x04) == ['sw_power_cap']
    assert decode_throttle(0x08) == ['hw_slowdown']
    assert decode_throttle(0x10) == ['sync_boost']
    # Correcciones clave: 0x20/0x40/0x80.
    assert decode_throttle(0x20) == ['sw_thermal_slowdown']
    assert decode_throttle(0x40) == ['hw_thermal_slowdown']
    assert decode_throttle(0x80) == ['hw_power_brake_slowdown']


def test_combined_masks():
    # 0x24 = sw_power_cap (0x4) + sw_thermal_slowdown (0x20).
    assert set(decode_throttle(0x24)) == {'sw_power_cap', 'sw_thermal_slowdown'}
    # 0x84 = hw_power_brake_slowdown (0x80) + sw_power_cap (0x4).
    assert set(decode_throttle(0x84)) == {'hw_power_brake_slowdown', 'sw_power_cap'}
    # 0x64 = hw_thermal_slowdown (0x40) + sw_power_cap (0x4) + ... 0x20? no.
    # 0x64 = 0x40 + 0x20 + 0x4 -> hw_thermal + sw_thermal + sw_power_cap.
    assert set(decode_throttle(0x64)) == {
        'hw_thermal_slowdown', 'sw_thermal_slowdown', 'sw_power_cap'}


def test_old_wrong_interpretation_rejected():
    """0x20 NO es hw_power_brake (era el error anterior)."""
    assert 'hw_power_brake_slowdown' not in decode_throttle(0x20)
    assert 'sw_thermal_slowdown' not in decode_throttle(0x80)
    assert 'sync_boost' not in decode_throttle(0x80)


def test_constants():
    assert SW_POWER_CAP == 0x04
    assert SW_THERMAL_SLOWDOWN == 0x20
    assert HW_THERMAL_SLOWDOWN == 0x40
    assert HW_POWER_BRAKE_SLOWDOWN == 0x80
    assert HW_SLOWDOWN == 0x08
    assert SYNC_BOOST == 0x10
