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

    # Express ratio as integers.
    # Work in kHz (not MHz) so that fractional-GHz rates like 118.2 GBaud
    # (Fs_out = 236.4 GHz) survive integer rounding without precision loss.
    # Cap the unreduced ratio at 10 000 to keep the polyphase filter short;
    # any residual rate error after capping is < 0.01 % and harmless.
    up_raw = int(round(Fs_out / 1e3))   # kHz units
    dn_raw = int(round(Fs_in  / 1e3))
    g = gcd(up_raw, dn_raw)
    up = up_raw // g
    dn = dn_raw // g

    # If the reduced ratio is still large (e.g. Fs_in not a round number),
    # approximate with the nearest fraction whose denominator ≤ 10 000.
    MAX_DN = 10_000
    if dn > MAX_DN:
        # Stern-Brocot / Farey approximation
        ratio = Fs_out / Fs_in
        best_up, best_dn = 1, 1
        best_err = abs(ratio - 1.0)
        for d in range(1, MAX_DN + 1):
            u = int(round(ratio * d))
            err = abs(ratio - u / d)
            if err < best_err:
                best_err = err
                best_up, best_dn = u, d
        g2 = gcd(best_up, best_dn)
        up, dn = best_up // g2, best_dn // g2

    Ex_out = sp.resample_poly(Ex, up, dn)
    Ey_out = sp.resample_poly(Ey, up, dn)
    return Ex_out, Ey_out, Fs_out, (up, dn)
