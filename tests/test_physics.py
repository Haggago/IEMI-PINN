import numpy as np

from iemi_pinn.physics import cm_characteristic_impedance, coupling_length
from iemi_pinn.transmission_line import telegrapher_residual


def test_characteristic_impedance_is_positive():
    zc = cm_characteristic_impedance(0.01, 0.002)
    assert np.isfinite(zc)
    assert zc > 0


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
