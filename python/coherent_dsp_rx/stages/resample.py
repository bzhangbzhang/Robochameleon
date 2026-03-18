"""
resample.py  –  Stage 4
========================
Rational resample a complex polarisation signal to exactly 2 Sa/sym.

Uses scipy.signal.resample_poly with an anti-aliasing FIR filter.

Function
--------
resample(Ex, Ey, Fs_in, Rs) -> (Ex_out, Ey_out, Fs_out)
"""

import numpy as np
import scipy.signal as sp
from math import gcd


def resample(Ex: np.ndarray, Ey: np.ndarray,
             Fs_in: float, Rs: float):
    """Resample both polarisations to 2 samples per symbol.

    Parameters
    ----------
    Ex, Ey  : 1-D complex arrays
    Fs_in   : float  –  current sample rate [Hz]
    Rs      : float  –  symbol rate [Baud]

    Returns
    -------
    Ex_out, Ey_out : resampled complex arrays
    Fs_out         : float  –  output sample rate (= 2*Rs)
    ratio          : tuple (up, dn)  –  resampling ratio after GCD reduction
    """
    Fs_out = 2.0 * Rs
    if abs(Fs_in - Fs_out) < 1.0:
        # Already at target rate – no-op
        return Ex.copy(), Ey.copy(), Fs_out, (1, 1)

    # Express ratio as integers (work in MHz for numerical stability)
    up = int(round(Fs_out / 1e6))
    dn = int(round(Fs_in / 1e6))
    g = gcd(up, dn)
    up //= g
    dn //= g

    Ex_out = sp.resample_poly(Ex, up, dn)
    Ey_out = sp.resample_poly(Ey, up, dn)
    return Ex_out, Ey_out, Fs_out, (up, dn)
