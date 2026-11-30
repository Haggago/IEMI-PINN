import numpy as np
import pytest
from scipy.integrate import trapezoid

from iemi_pinn.physics import (
    Z0,
    cm_characteristic_impedance,
    coupling_length,
    worst_case_voltage,
)
from iemi_pinn.transmission_line import telegrapher_residual


def test_characteristic_impedance_is_positive():
    zc = cm_characteristic_impedance(0.01, 0.002)
    assert np.isfinite(zc)
    assert zc == pytest.approx(179.7, rel=2e-3)


def test_worst_case_spectrum_has_requested_energy_and_peak():
    omega = 2 * np.pi * np.linspace(300e6, 1.5e9, 41)
    coupling = np.exp(1j * np.linspace(0.2, 1.3, omega.size))
    energy_density = 1e-3
    t0_s = 16.7e-9
    peak, field = worst_case_voltage(
        coupling, omega, energy_density, t0_s=t0_s
    )
    recovered_energy = trapezoid(np.abs(field) ** 2, omega) / (np.pi * Z0)
    recovered_peak = abs(
        trapezoid(
            coupling * field * np.exp(1j * omega * t0_s), omega
        ) / np.pi
    )
    assert recovered_energy == pytest.approx(energy_density, rel=1e-12)
    assert recovered_peak == pytest.approx(peak, rel=1e-12)


def test_worst_case_voltage_rejects_zero_coupling():
    omega = 2 * np.pi * np.linspace(300e6, 1.5e9, 5)
    with pytest.raises(ValueError, match="nonzero energy"):
        worst_case_voltage(np.zeros_like(omega), omega)


def test_coupling_length_is_finite_for_both_cables():
    omega = 2 * np.pi * np.linspace(300e6, 1.5e9, 20)
    for cable in ("unshielded", "shielded"):
        value = coupling_length(
            omega, np.pi / 6, 0.0, np.pi / 4, 1.0, 0.01, 50.0, 50.0, cable
        )
        assert np.all(np.isfinite(value))
        assert np.max(np.abs(value)) >= 0


def test_telegrapher_residual_accepts_complex_fields():
    r1, r2 = telegrapher_residual(
        1 + 0.1j, 0.02 + 0.01j, 0.0, 0.0,
        2 * np.pi * 1e9, 179.0, 299792458.0,
    )
    assert np.isfinite(r1)
    assert np.isfinite(r2)
