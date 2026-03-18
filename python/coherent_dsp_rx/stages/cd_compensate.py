"""
cd_compensate.py  –  Stage 5
==============================
Bulk chromatic dispersion (CD) compensation via frequency-domain
all-pass equaliser.

Transfer function (single-mode fibre dispersion):
    H(f) = exp(+j · D·L·λ²/(4πc) · (2πf)²)

Function
--------
cd_compensate(E, D_ps_nm_km, L_km, Fs, lambda_m) -> E_out
"""

import numpy as np


def cd_compensate(
    E: np.ndarray,
    D_ps_nm_km: float,
    L_km: float,
    Fs: float,
    lambda_m: float = 1550e-9,
) -> np.ndarray:
    """Apply bulk CD compensation in the frequency domain.

    Parameters
    ----------
    E          : 1-D complex array  –  input signal
    D_ps_nm_km : float  –  dispersion coefficient [ps/nm/km]
                           (e.g. –17 for standard SMF at 1550 nm)
    L_km       : float  –  fibre length [km]
    Fs         : float  –  sample rate [Hz]
    lambda_m   : float  –  wavelength [m]  (default 1550 nm)

    Returns
    -------
    E_out : 1-D complex array  –  CD-compensated signal

    Notes
    -----
    If |D·L| < 1e-6 ps/nm the function is a no-op (returns a copy).
    """
    if abs(D_ps_nm_km * L_km) < 1e-6:
        return E.copy()

    c = 3e8   # m/s
    # Convert ps/nm/km → s/m²  (multiply by 1e-12/1e-9/1e3 = 1e-3 net)
    DL = D_ps_nm_km * L_km * 1e-3

    N = len(E)
    f = np.fft.fftfreq(N, d=1.0 / Fs)        # [Hz]
    w = 2 * np.pi * f                          # [rad/s]
    phi = DL * lambda_m ** 2 / (4 * np.pi * c) * w ** 2
    H = np.exp(1j * phi)
    return np.fft.ifft(H * np.fft.fft(E))
