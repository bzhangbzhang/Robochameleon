"""
metrics.py  –  Stage 9
=======================
BER, EVM, SNR, Q-factor and SD-FEC performance estimation.

Functions
---------
nearest_neighbor(E, const)          → symbol indices
count_ber(E_rx, const, …)           → (ber, n_errors, n_bits)
compute_evm(E_rx, const)            → (evm_pct, snr_dB, q_dB)
fec_performance(ber_pre, snr_dB, …) → list of FEC result dicts
"""

import numpy as np
from scipy.special import erfc, erfcinv


# ── Hard-decision helpers ─────────────────────────────────────────────────────

def nearest_neighbor(E: np.ndarray, const: np.ndarray) -> np.ndarray:
    """Return index of nearest constellation point for each symbol.

    Parameters
    ----------
    E     : (N,) complex
    const : (M,) complex

    Returns
    -------
    idx : (N,) int
    """
    return np.argmin(np.abs(E[:, None] - const[None, :]) ** 2, axis=1)


# ── BER counting ──────────────────────────────────────────────────────────────

def count_ber(
    E_rx: np.ndarray,
    const: np.ndarray,
    bits_tx: np.ndarray,
    bit_labels: np.ndarray,
    m: int,
    search_offset: bool = True,
    max_offset: int = 20,
):
    """Count bit errors with optional symbol-timing offset search.

    The equaliser introduces a group delay of ~Ntaps//2 symbols.  If
    search_offset=True the function scans offsets 0..max_offset in the
    Tx bit sequence and reports the minimum BER.

    Parameters
    ----------
    E_rx       : (N,) complex  –  received symbols after CPR
    const      : (M,) complex  –  reference constellation
    bits_tx    : 1-D uint8  –  transmitted bit sequence
    bit_labels : (M, m) uint8
    m          : bits per symbol
    search_offset : bool
    max_offset : int  –  maximum symbol offset to try

    Returns
    -------
    ber      : float
    n_errors : int
    n_bits   : int
    offset   : int  –  best symbol offset found
    """
    L_rx = len(E_rx)
    L_tx = len(bits_tx) // m
    L = min(L_rx, L_tx)

    idx_rx = nearest_neighbor(E_rx[:L], const)
    rx_bits = bit_labels[idx_rx].flatten()[:L * m]

    if not search_offset:
        tx_bits = bits_tx[:L * m]
        errors = int(np.sum(rx_bits != tx_bits))
        return errors / (L * m), errors, L * m, 0

    best_ber, best_offset = 1.0, 0
    for off in range(min(max_offset, L_tx - L) + 1):
        tx = bits_tx[off * m:(off + L) * m]
        if len(tx) < L * m:
            break
        ber = float(np.mean(rx_bits[:len(tx)] != tx))
        if ber < best_ber:
            best_ber = ber
            best_offset = off

    tx_best = bits_tx[best_offset * m:(best_offset + L) * m]
    n_errors = int(np.sum(rx_bits[:len(tx_best)] != tx_best))
    n_bits = L * m
    return best_ber, n_errors, n_bits, best_offset


# ── EVM / SNR / Q ─────────────────────────────────────────────────────────────

def compute_evm(E_rx: np.ndarray, const: np.ndarray, M: int = 16):
    """Compute RMS EVM, estimated SNR and Q-factor.

    Parameters
    ----------
    E_rx  : (N,) complex  –  received symbols (normalised)
    const : (M,) complex
    M     : constellation order

    Returns
    -------
    evm_pct : float  –  RMS EVM [%]
    snr_dB  : float  –  estimated SNR [dB]
    q_dB    : float  –  Q-factor [dB]  (AWGN approximation for M-QAM)
    """
    idx = nearest_neighbor(E_rx, const)
    err = E_rx - const[idx]
    evm_rms = np.sqrt(np.mean(np.abs(err) ** 2) / np.mean(np.abs(const) ** 2))
    snr_dB = -20 * np.log10(max(evm_rms, 1e-12))
    snr_lin = 10 ** (snr_dB / 10)
    Qval = np.sqrt(3 * snr_lin / (M - 1))
    q_dB = 20 * np.log10(max(Qval, 1e-12))
    return float(evm_rms * 100), float(snr_dB), float(q_dB)


# ── Theoretical BER ───────────────────────────────────────────────────────────

def ber_awgn_qam(snr_lin: float, M: int = 16) -> float:
    """Theoretical BER for Gray-coded square M-QAM over AWGN.

    BER = (4/m) · (1 – 1/√M) · Q(√(3·SNR/(M–1))) / 2
    where Q(x) = erfc(x/√2)/2.
    """
    m = int(np.log2(M))
    arg = np.sqrt(3 * np.asarray(snr_lin) / (M - 1))
    return float(np.squeeze((4 / m) * (1 - 1 / np.sqrt(M)) * erfc(arg / np.sqrt(2)) / 2))


# ── SD-FEC performance model ──────────────────────────────────────────────────

def fec_performance(
    ber_pre: float,
    snr_dB: float,
    M: int = 16,
    configs: list = None,
):
    """Estimate post-FEC BER using a threshold/waterfall model.

    Parameters
    ----------
    ber_pre : float  –  measured pre-FEC BER
    snr_dB  : float  –  measured SNR [dB]
    M       : int    –  constellation order
    configs : list of (name, rate, mode) tuples
        mode ∈ {'HD', 'SD'}
        Default: HD-FEC 7%, SD-FEC 20%, SD-FEC 25%

    Returns
    -------
    results : list of dicts, each with keys:
        'name', 'rate', 'OH_pct', 'pre_ber', 'post_ber', 'coding_gain_dB'
    """
    if configs is None:
        configs = [
            ('HD-FEC 7% OH',  0.9346, 'HD'),
            ('SD-FEC 20% OH', 0.8333, 'SD'),
            ('SD-FEC 25% OH', 0.8000, 'SD'),
        ]

    snr_lin = 10 ** (snr_dB / 10)
    results = []

    for name, rate, mode in configs:
        post = _postfec_model(ber_pre, rate, mode, snr_lin, M)
        OH = (1 / rate - 1) * 100
        if ber_pre > 0 and post > 0:
            try:
                gain = max(0.0, 20 * np.log10(
                    erfcinv(2 * ber_pre) / max(erfcinv(2 * post), 1e-12)))
            except Exception:
                gain = 0.0
        else:
            gain = 0.0
        results.append({
            'name': name, 'rate': rate, 'OH_pct': OH,
            'pre_ber': ber_pre, 'post_ber': post,
            'coding_gain_dB': float(gain),
        })

    return results


def _postfec_model(pre_ber, rate, mode, snr_lin, M):
    """Simple threshold-based post-FEC model."""
    if mode == 'HD':
        n = round(256 / rate)
        return min(pre_ber, pre_ber ** 2 * n)
    else:
        # Shannon-limit + 2 dB implementation margin
        snr_req = (2 ** (rate * np.log2(M)) - 1) * 10 ** (2.0 / 10)
        margin_dB = 10 * np.log10(max(snr_lin / snr_req, 1e-12))
        if margin_dB > 3:
            return max(pre_ber * 1e-10, 1e-18)
        elif margin_dB > 0:
            return pre_ber * 10 ** (-margin_dB * 4)
        else:
            return pre_ber * 10 ** margin_dB
