"""
iq_compensate.py  –  Stage 3
=============================
Gram-Schmidt IQ orthogonalisation of raw hardware I/Q channels.

Must be applied to the raw I and Q channels BEFORE forming the complex
baseband signal.  Physically corrects mixer amplitude imbalance and
quadrature phase skew.

Function
--------
iq_compensate(I, Q) -> (I_out, Q_out, rho_n)
"""

import numpy as np


def iq_compensate(I: np.ndarray, Q: np.ndarray):
    """Gram-Schmidt IQ orthogonalisation.

    Algorithm
    ---------
    1. Estimate cross-correlation:  ρ = mean(I·Q)
    2. Orthogonalise Q:             Q_orth = Q – (ρ / P_I) · I
    3. Normalise both channels to unit variance.

    Parameters
    ----------
    I, Q : 1-D float arrays  –  raw hardware I and Q channels (DC removed)

    Returns
    -------
    I_out   : 1-D float  –  orthogonalised, unit-variance I channel
    Q_out   : 1-D float  –  orthogonalised, unit-variance Q channel
    rho_n   : float  –  normalised correlation coefficient ∈ [-1, 1]
                        (arcsin(rho_n) in degrees ≈ phase imbalance)
    """
    P_I = np.mean(I ** 2)
    P_Q = np.mean(Q ** 2)
    rho = np.mean(I * Q)
    rho_n = rho / np.sqrt(P_I * P_Q)   # normalised, bounded to [-1, 1]

    Q_orth = Q - rho / P_I * I

    I_out = I / np.sqrt(np.mean(I ** 2))
    Q_out = Q_orth / np.sqrt(np.mean(Q_orth ** 2))
    return I_out, Q_out, float(np.clip(rho_n, -1, 1))
