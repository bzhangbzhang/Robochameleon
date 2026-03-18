"""
cpr.py  –  Stage 8
===================
Carrier phase recovery (CPR) for M-QAM.

Algorithm:  Viterbi-Viterbi 4th-power with QAM16 bias correction
-----------------------------------------------------------------
Standard V-V raises E to the 4th power, sliding-window averages, then
estimates the phase as angle(sum(E^4)) / 4.

For QAM16:  mean(CONST^4) = -0.68  (real, negative)
            → angle(mean(CONST^4)) = π
            → constant bias = π/4 in every phase estimate

This bias is subtracted analytically:
    phi_est = angle(sum(E^4)) / 4  –  angle(mean(CONST^4)) / 4

After V-V a one-shot decision-directed coarse estimator removes any
residual constant phase offset introduced by the CMA-blind equaliser.

Functions
---------
vv_cpr(E, const, N_filter) -> (E_out, phi_est)
coarse_phase_correct(E, const, n_train) -> (E_out, theta)
"""

import numpy as np


def vv_cpr(
    E: np.ndarray,
    const: np.ndarray,
    N_filter: int = 40,
):
    """Viterbi-Viterbi 4th-power CPR with automatic QAM bias correction.

    Parameters
    ----------
    E        : 1-D complex  –  signal at 1 Sa/sym (post CFO compensation)
    const    : (M,) complex  –  reference constellation (normalised)
    N_filter : int  –  half-window length in symbols (total window = 2N+1)

    Returns
    -------
    E_out    : 1-D complex  –  phase-corrected signal
    phi_est  : 1-D float    –  per-symbol phase estimate [rad]
    bias     : float        –  constellation-specific bias [rad]
                               (= π/4 for QAM16)

    Notes
    -----
    A π/2 ambiguity remains after V-V (because (2π/4) = π/2).
    Call coarse_phase_correct() afterwards, then resolve the remaining
    π/2 label ambiguity using pilot bits or differential decoding.
    """
    # QAM-specific bias  (= π/4 for QAM16)
    bias = np.angle(np.mean(const ** 4)) / 4.0

    E4 = E ** 4
    win = np.ones(2 * N_filter + 1)
    S4 = np.convolve(E4, win, 'same')
    phi4_uw = np.unwrap(np.angle(S4))
    phi_est = phi4_uw / 4.0 - bias
    E_out = E * np.exp(-1j * phi_est)
    return E_out, phi_est, bias


def coarse_phase_correct(
    E: np.ndarray,
    const: np.ndarray,
    n_train: int = 2000,
):
    """Decision-directed one-shot constant phase offset estimator.

    After V-V the slow phase noise is tracked, but the CMA equaliser can
    converge to any absolute phase rotation θ_eq.  This function estimates
    θ_eq from the hard decisions and removes it.

    Parameters
    ----------
    E       : 1-D complex  –  V-V output
    const   : (M,) complex  –  reference constellation
    n_train : int  –  number of symbols used for estimation

    Returns
    -------
    E_out : 1-D complex  –  phase-corrected signal
    theta : float  –  estimated offset [rad]
    """
    E_t = E[:n_train]
    idx = np.argmin(np.abs(E_t[:, None] - const[None, :]) ** 2, axis=1)
    theta = float(np.mean(np.angle(E_t * np.conj(const[idx]))))
    return E * np.exp(-1j * theta), theta


def resolve_pi2_ambiguity(
    E: np.ndarray,
    const: np.ndarray,
    bits_tx: np.ndarray,
    bit_labels: np.ndarray,
    m: int,
    n_probe: int = 1000,
    max_offset: int = 20,
):
    """Resolve the π/2 phase ambiguity using a short block of known Tx bits.

    Tries all four rotations {0°, 90°, 180°, 270°} and selects the one
    with minimum BER on the first n_probe symbols.

    Parameters
    ----------
    E          : 1-D complex
    const      : (M,) complex
    bits_tx    : 1-D uint8  –  transmitted bit sequence (training block)
    bit_labels : (M, m) uint8
    m          : bits per symbol
    n_probe    : symbols used for BER probe
    max_offset : symbol timing offset search range

    Returns
    -------
    E_out   : 1-D complex  –  rotation-corrected signal
    k_best  : int  –  rotation index (0/1/2/3 → 0°/90°/180°/270°)
    ber_best: float  –  BER at the selected rotation
    """
    L = min(len(E), n_probe)
    best_E = E.copy()
    best_ber = 1.0
    k_best = 0

    for k in range(4):
        Er = E * np.exp(1j * k * np.pi / 2)
        idx = np.argmin(np.abs(Er[:L, None] - const[None, :]) ** 2, axis=1)
        rx = bit_labels[idx].flatten()
        for off in range(min(max_offset, len(bits_tx) // m - L) + 1):
            tx = bits_tx[off * m:(off + L) * m]
            if len(tx) < L * m:
                break
            ber = float(np.mean(rx[:len(tx)] != tx))
            if ber < best_ber:
                best_ber = ber
                best_E = Er
                k_best = k

    return best_E, k_best, best_ber
