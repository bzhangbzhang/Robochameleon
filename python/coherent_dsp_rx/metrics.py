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


# ── ETCC: OMA receiver noise floor correction ────────────────────────────────

def compute_noise_floor(noise_adc: dict, Rs: float, const: np.ndarray,
                        Nss_out: int = 2) -> dict:
    """Characterise the OMA receiver noise floor from a no-Tx capture.

    Implements the receiver noise correction described in
    IEEE 802.3dj D2.4 Cl. 185A.2.2.1.2 (ETCC).

    The noise capture contains only OMA electronic noise (no signal).
    We compute its power spectral density and derive an equivalent
    EVM contribution so it can be subtracted from measured signal EVM.

    Parameters
    ----------
    noise_adc : dict  –  output of load_oif_mat() on Rx_noise_capture*.mat
    Rs        : float –  symbol rate [Baud]
    const     : (M,) complex  –  reference constellation
    Nss_out   : int   –  output Sa/sym after resampling (should be 2)

    Returns
    -------
    noise_floor : dict with keys
        'evm_pct'    – noise RMS EVM [%]  (over constellation power)
        'snr_dB'     – equivalent noise SNR [dB]
        'psd_X'      – noise PSD (X-pol), shape (Nfft//2+1,) [V²/Hz]
        'psd_Y'      – noise PSD (Y-pol)
        'freqs'      – frequency axis [Hz]
        'noise_var'  – complex noise variance per sample (X + Y average)
    """
    from .stages.dc_remove import dc_remove
    from .stages.resample import resample

    Fs = noise_adc['Fs']
    XI = noise_adc['XI']; XQ = noise_adc['XQ']
    YI = noise_adc['YI']; YQ = noise_adc['YQ']

    # DC remove
    XI, XQ, YI, YQ, _ = dc_remove(XI, XQ, YI, YQ)

    # Resample to 2 Sa/sym (same as signal path)
    En_X = XI + 1j * XQ
    En_Y = YI + 1j * YQ
    En_X, En_Y, _, _ = resample(En_X, En_Y, Fs, Rs)

    # Noise variance (per complex sample)
    var_X = float(np.var(En_X))
    var_Y = float(np.var(En_Y))
    noise_var = (var_X + var_Y) / 2.0

    # PSD via Welch
    from scipy.signal import welch
    Fs_rs = 2 * Rs
    f_X, P_X = welch(En_X, fs=Fs_rs, nperseg=min(4096, len(En_X)//4),
                     return_onesided=False)
    _, P_Y    = welch(En_Y, fs=Fs_rs, nperseg=min(4096, len(En_Y)//4),
                     return_onesided=False)

    # EVM equivalent: noise_var / mean(|const|²)
    const_pwr = float(np.mean(np.abs(const) ** 2))
    evm_noise = np.sqrt(noise_var / const_pwr)
    snr_noise_dB = -20 * np.log10(max(evm_noise, 1e-12))

    return {
        'evm_pct':   float(evm_noise * 100),
        'snr_dB':    snr_noise_dB,
        'psd_X':     P_X,
        'psd_Y':     P_Y,
        'freqs':     f_X,
        'noise_var': noise_var,
        'var_X':     var_X,
        'var_Y':     var_Y,
    }


def etcc_correct_evm(evm_meas_pct: float, noise_floor: dict) -> dict:
    """Subtract OMA receiver noise from measured EVM (ETCC correction).

    IEEE 802.3dj Cl. 185A formula:
        EVM²_tx = EVM²_measured − EVM²_rx_noise

    If EVM²_measured < EVM²_rx_noise the correction is clamped at a
    minimum EVM of 0.01 % (avoids negative values in noisy measurements).

    Parameters
    ----------
    evm_meas_pct : float  –  raw measured RMS EVM [%]
    noise_floor  : dict   –  output of compute_noise_floor()

    Returns
    -------
    dict with keys:
        'evm_raw_pct'       – uncorrected EVM [%]
        'evm_noise_pct'     – OMA noise EVM [%]
        'evm_corrected_pct' – Tx-only EVM after ETCC [%]
        'snr_corrected_dB'  – Tx-only SNR [dB]
        'correction_valid'  – False if signal was too close to noise floor
    """
    evm_n = noise_floor['evm_pct']
    evm2_tx = evm_meas_pct ** 2 - evm_n ** 2
    valid = evm2_tx > 0
    evm_tx = float(np.sqrt(max(evm2_tx, 1e-4)))   # clamp at 0.01 %
    snr_tx = float(-20 * np.log10(evm_tx / 100))

    return {
        'evm_raw_pct':       evm_meas_pct,
        'evm_noise_pct':     evm_n,
        'evm_corrected_pct': evm_tx,
        'snr_corrected_dB':  snr_tx,
        'correction_valid':  bool(valid),
    }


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
