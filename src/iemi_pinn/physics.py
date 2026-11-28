"""Electromagnetic baseline and reciprocity equations."""

import numpy as np

C0 = 299792458.0
Z0 = 376.730313668
MU0 = 4 * np.pi * 1e-7
EPS0 = 1.0 / (MU0 * C0**2)


def cm_characteristic_impedance(height_m, diameter_m):
    """Approximate common-mode impedance of a wire above ground."""
    ratio = max(height_m * 2.0 / diameter_m, 1.0001)
    return Z0 / (2 * np.pi) * np.log(ratio)


def plane_wave_angles(n, seed=2026):
    rng = np.random.default_rng(seed)
    return (
        rng.uniform(0, np.pi / 2, n),
        rng.uniform(0, 2 * np.pi, n),
        rng.uniform(0, 2 * np.pi, n),
    )


def coupling_length(omega, theta, phi, eta, length_m, height_m, zl, zr,
                    cable="unshielded"):
    """Repository synthetic reciprocity-inspired coupling transfer function.

    This is not extracted from the paper.  It provides a transparent baseline
    for length, height, terminal, and shielding sensitivity experiments.
    """
    omega = np.asarray(omega)
    k = omega / C0
    dw = 2e-3 if cable == "unshielded" else 0.9e-3
    zc = cm_characteristic_impedance(height_m, dw)
    broadside = np.abs(np.cos(eta) * np.sin(phi) + np.sin(eta) * np.cos(theta))
    aperture = np.exp(-0.3 * height_m) * height_m
    mismatch = 1.0 + 0.004 * abs(complex(zl).real - zc) * abs(zr - zc) / max(zc, 1.0)
    argument = k * length_m * np.cos(theta) / 2.0
    sinc = np.where(np.abs(argument) > 1e-12, np.sin(argument) / argument, 1.0)
    base = 0.5 * aperture * broadside * sinc * mismatch
    if cable == "shielded":
        shield_resonance = (
            0.18 / (1 + (np.abs(omega - 2*np.pi*0.9e9)/(2*np.pi*30e6))**2)
            + 0.12 / (1 + (np.abs(omega - 2*np.pi*1.2e9)/(2*np.pi*20e6))**2)
        )
        return 1e-3 * base * (0.06 + shield_resonance)
    return 1e-3 * base


def worst_case_voltage(coupling_length, omega, energy_density=1e-3):
    """Equation 5, with conjugate matching equivalent to Equation 4."""
    coupling = np.asarray(coupling_length)
    omega = np.asarray(omega)
    domega = np.gradient(omega)
    peak = Z0 * np.sqrt(
        energy_density * np.sum(np.abs(coupling)**2 * domega) / np.pi
    )
    spectrum = Z0 * np.sqrt(energy_density / np.pi) * np.conjugate(coupling)
    return float(peak), spectrum
