"""
cfo.py  –  Stage 7
===================
Carrier frequency offset (CFO) estimation and compensation.

Algorithm:  4th-power FFT method
---------------------------------
1. Raise the signal to the 4th power  →  removes QAM modulation
   (all M-QAM constellations have 4-fold rotational symmetry).
2. Compute a high-resolution FFT and find the dominant spectral peak
   within a configurable search band.
3. Divide the peak frequency by 4 to recover the CFO estimate.
4. Average estimates over both polarisations.
5. Apply a corrective phase ramp  exp(−j·2π·CFO·n/Rs).

Functions
---------
estimate_cfo(Ex, Ey, Rs, Nfft, search_Hz) -> cfo_est, diagnostics
compensate_cfo(Ex, Ey, cfo_est, Rs) -> Ex_corr, Ey_corr
"""

import numpy as np


def estimate_cfo(
    Ex: np.ndarray,
    Ey: np.ndarray,
    Rs: float,
    Nfft: int = 2 ** 20,
    search_Hz: float = None,
):
    """Estimate CFO using the 4th-power FFT method.

    Parameters
    ----------
    Ex, Ey     : 1-D complex  –  equalised symbols at 1 Sa/sym
    Rs         : float  –  symbol rate [Hz]
    Nfft       : int  –  FFT size for frequency resolution
    search_Hz  : float  –  search range [Hz], default Rs/8

    Returns
    -------
    cfo_est    : float  –  estimated CFO [Hz]
    diag       : dict  –  {'cfo_X', 'cfo_Y', 'f', 'S_X', 'S_Y'}
    """
    if search_Hz is None:
        search_Hz = Rs / 8

    def _single(E):
        E4 = E ** 4
        S = np.abs(np.fft.fft(E4, Nfft))
        f = np.fft.fftfreq(Nfft, d=1.0 / Rs)
        mask = np.abs(f) <= search_Hz
        S_win = np.where(mask, S, 0.0)
        peak = np.argmax(S_win)
        return f[peak] / 4, f, S

    cfo_X, f, S_X = _single(Ex)
    cfo_Y, _, S_Y = _single(Ey)
    cfo_est = (cfo_X + cfo_Y) / 2.0

    diag = {'cfo_X': cfo_X, 'cfo_Y': cfo_Y, 'f': f, 'S_X': S_X, 'S_Y': S_Y}
    return cfo_est, diag


def compensate_cfo(
    Ex: np.ndarray,
    Ey: np.ndarray,
    cfo_est: float,
    Rs: float,
):
    """Apply CFO correction by multiplying with a de-rotation ramp.

    Parameters
    ----------
    Ex, Ey   : 1-D complex  –  symbols at 1 Sa/sym (post-equaliser)
    cfo_est  : float  –  CFO estimate [Hz]
    Rs       : float  –  symbol rate [Hz]

    Returns
    -------
    Ex_c, Ey_c : CFO-corrected symbols
    """
    n = np.arange(len(Ex))
    ramp = np.exp(-1j * 2 * np.pi * cfo_est * n / Rs)
    return Ex * ramp, Ey * ramp
