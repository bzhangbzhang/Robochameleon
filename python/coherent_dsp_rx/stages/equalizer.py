"""
equalizer.py  –  Stage 6
=========================
2×2 butterfly MIMO adaptive equaliser.

Algorithm
---------
Phase 1 – CMA (Constant Modulus Algorithm):
    Minimises (|y|² – R²)²  where R² is the median constellation radius.
    Phase-blind; drives taps to separate polarisations.

Phase 2 – MMA (Multi-Modulus Algorithm):
    Replaces the single CMA radius with the nearest of the M-QAM radii.
    Refines tap weights after CMA pre-convergence.

Singularity avoidance:
    After CMA convergence, force  hxy = –conj(hyx),  hyy = conj(hxx)
    (orthogonal butterfly constraint) before switching to MMA.

Function
--------
butterfly_equalizer(Ex, Ey, const, Nss, ...) -> (Ex_out, Ey_out, taps, mse_log)
"""

import numpy as np


def butterfly_equalizer(
    Ex: np.ndarray,
    Ey: np.ndarray,
    const: np.ndarray,
    Nss: int = 2,
    Ntaps: int = 11,
    mu: float = 5e-4,
    cma_pre: int = 2000,
    n_train: int = 10000,
    n_iter: int = 2,
):
    """2×2 butterfly CMA→MMA equaliser.

    Parameters
    ----------
    Ex, Ey   : 1-D complex  –  input signals at Nss Sa/sym (after CD comp)
    const    : (M,) complex  –  reference constellation (normalised)
    Nss      : int  –  samples per symbol (usually 2)
    Ntaps    : int  –  FIR filter length  (odd recommended)
    mu       : float  –  LMS step size
    cma_pre  : int  –  number of CMA symbols before switching to MMA
    n_train  : int  –  total training symbols for convergence
    n_iter   : int  –  number of training passes over the data

    Returns
    -------
    Ex_out, Ey_out : (L_out,) complex  –  equalised symbols at 1 Sa/sym
    taps : dict  –  {'hxx','hxy','hyx','hyy'} each (Ntaps,) complex
    mse_log : (n_iter * L_train, 2) float  –  per-symbol MSE [X, Y]
    """
    # MMA radii: distinct |c| values in the constellation
    R_mma = np.unique(np.round(np.abs(const), 6))
    R2_cma = np.array([np.median(np.abs(const)) ** 2])

    mid = Ntaps // 2
    hxx = np.zeros(Ntaps, dtype=complex); hxx[mid] = 1.0
    hxy = np.zeros(Ntaps, dtype=complex)
    hyx = np.zeros(Ntaps, dtype=complex)
    hyy = np.zeros(Ntaps, dtype=complex); hyy[mid] = 1.0

    E_in = np.stack([Ex, Ey], axis=1)   # (N, 2)

    L_train = (n_train - Ntaps) // Nss + 1
    mse_log = np.zeros((L_train * n_iter, 2))
    ptr = 0

    def _nearest_r(A, R):
        A = np.atleast_1d(A)
        idx = np.argmin(np.abs(A[:, None] - R[None, :]), axis=1)
        return R[idx]

    for it in range(n_iter):
        for n in range(L_train):
            sl = slice(n * Nss, n * Nss + Ntaps)
            blk = E_in[sl, :]

            xhat = np.dot(hxx, blk[:, 0]) + np.dot(hxy, blk[:, 1])
            yhat = np.dot(hyx, blk[:, 0]) + np.dot(hyy, blk[:, 1])

            Ax, Ay = abs(xhat), abs(yhat)

            if n < cma_pre and it == 0:
                r2x = R2_cma[0]
                r2y = R2_cma[0]
            else:
                r2x = _nearest_r(np.array([Ax]), R_mma)[0] ** 2
                r2y = _nearest_r(np.array([Ay]), R_mma)[0] ** 2

            ex = r2x - Ax ** 2
            ey = r2y - Ay ** 2

            hxx += mu * ex * xhat * np.conj(blk[:, 0])
            hxy += mu * ex * xhat * np.conj(blk[:, 1])
            hyx += mu * ey * yhat * np.conj(blk[:, 0])
            hyy += mu * ey * yhat * np.conj(blk[:, 1])

            # Singularity avoidance at CMA→MMA switch
            if n == cma_pre and it == 0:
                hxy = -np.conj(hyx)
                hyy = np.conj(hxx)

            mse_log[ptr, :] = [ex ** 2, ey ** 2]
            ptr += 1

    # Apply converged taps to whole sequence (vectorised – no Python loop)
    # Build a (L_out, Ntaps) Toeplitz view using stride_tricks, then matmul.
    L_out = (len(Ex) - Ntaps) // Nss + 1
    # Decimated sample indices: rows of the input buffer for each output symbol
    idx = np.arange(L_out)[:, None] * Nss + np.arange(Ntaps)[None, :]  # (L_out, Ntaps)
    Bx = E_in[idx, 0]   # (L_out, Ntaps)
    By = E_in[idx, 1]
    Ex_out = Bx @ hxx + By @ hxy
    Ey_out = Bx @ hyx + By @ hyy

    taps = {'hxx': hxx, 'hxy': hxy, 'hyx': hyx, 'hyy': hyy}
    return Ex_out, Ey_out, taps, mse_log[:ptr, :]
