import numpy as np


def telegrapher_residual(v, i, dv_dz, di_dz, omega, zc, vp,
                         source_v_re=0.0, source_v_im=0.0):
    """Complex lossless telegrapher residual pair."""
    beta = omega / vp
    source_v = source_v_re + 1j * source_v_im
    r1 = dv_dz + 1j * beta * zc * i - source_v
    r2 = di_dz + 1j * beta / zc * v
    return r1, r2
