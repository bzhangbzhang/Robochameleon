"""
data_loader.py
==============
Load raw ADC data from lab instruments and return a 4-channel dict
ready for the DSP pipeline.

Supported formats
-----------------
.mat   – MATLAB v5/v7.3 files (scipy.io.loadmat or h5py)
.csv   – plain CSV with 4 columns (XI, XQ, YI, YQ)
.bin   – raw int16 little-endian binary, interleaved XIQIYIYI or separate files
.npy / .npz – NumPy arrays

Usage
-----
>>> from coherent_dsp_rx.data_loader import load_adc_data
>>> data = load_adc_data("capture.mat", Fs=80e9, Rs=32e9)
>>> data.keys()
dict_keys(['XI', 'XQ', 'YI', 'YQ', 'Fs', 'Rs', 'Fc', 'n_samples'])
"""

import numpy as np
from pathlib import Path
from typing import Optional


def load_adc_data(
    filepath: str,
    Fs: float,
    Rs: float,
    Fc: float = 193.4e12,
    var_names: Optional[dict] = None,
    max_samples: Optional[int] = None,
    normalize: bool = True,
) -> dict:
    """Load 4-channel (XI, XQ, YI, YQ) ADC data from a file.

    Parameters
    ----------
    filepath : str or Path
        Path to the data file.
    Fs : float
        ADC sample rate [Hz].
    Rs : float
        Symbol rate [Baud].
    Fc : float
        Optical carrier frequency [Hz].  Default 193.4 THz (C-band).
    var_names : dict, optional
        Mapping {'XI': name_in_file, 'XQ': …, 'YI': …, 'YQ': …}.
        Defaults to {'XI':'ch1','XQ':'ch2','YI':'ch3','YQ':'ch4'}.
    max_samples : int, optional
        Truncate each channel to this many samples.
    normalize : bool
        Normalise each channel to unit RMS amplitude.

    Returns
    -------
    dict with keys: 'XI','XQ','YI','YQ','Fs','Rs','Fc','n_samples'
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"ADC data file not found: {filepath}")

    default_vars = {'XI': 'ch1', 'XQ': 'ch2', 'YI': 'ch3', 'YQ': 'ch4'}
    if var_names:
        default_vars.update(var_names)
    vn = default_vars

    ext = path.suffix.lower()

    if ext == '.mat':
        raw = _load_mat(path, vn)
    elif ext == '.csv':
        raw = _load_csv(path, vn)
    elif ext in ('.bin', '.raw'):
        raw = _load_bin(path, vn)
    elif ext == '.npy':
        raw = _load_npy(path, vn)
    elif ext == '.npz':
        raw = _load_npz(path, vn)
    else:
        raise ValueError(f"Unsupported file extension '{ext}'. "
                         "Supported: .mat, .csv, .bin, .npy, .npz")

    # Truncate
    if max_samples:
        raw = {k: v[:max_samples] for k, v in raw.items()}

    n = min(len(raw[k]) for k in ('XI', 'XQ', 'YI', 'YQ'))
    for k in ('XI', 'XQ', 'YI', 'YQ'):
        raw[k] = raw[k][:n].astype(np.float64)

    # Normalise to unit RMS
    if normalize:
        for k in ('XI', 'XQ', 'YI', 'YQ'):
            rms = np.sqrt(np.mean(raw[k] ** 2))
            if rms > 0:
                raw[k] /= rms

    return {
        'XI': raw['XI'], 'XQ': raw['XQ'],
        'YI': raw['YI'], 'YQ': raw['YQ'],
        'Fs': Fs, 'Rs': Rs, 'Fc': Fc,
        'n_samples': n,
    }


# ── Format-specific loaders ───────────────────────────────────────────────────

def _load_mat(path, vn):
    try:
        import scipy.io as sio
        mat = sio.loadmat(str(path))
        return {k: np.array(mat[vn[k]]).flatten() for k in ('XI', 'XQ', 'YI', 'YQ')}
    except Exception:
        # Try HDF5 (MATLAB v7.3)
        try:
            import h5py
            with h5py.File(str(path), 'r') as f:
                return {k: np.array(f[vn[k]]).flatten() for k in ('XI', 'XQ', 'YI', 'YQ')}
        except Exception as e:
            raise IOError(f"Could not read .mat file '{path}': {e}")


def _load_csv(path, vn):
    arr = np.loadtxt(str(path), delimiter=',')
    if arr.ndim == 1:
        raise ValueError("CSV file must have 4 columns (XI, XQ, YI, YQ)")
    cols = {'XI': arr[:, 0], 'XQ': arr[:, 1], 'YI': arr[:, 2], 'YQ': arr[:, 3]}
    return cols


def _load_bin(path, vn):
    # Assume interleaved int16: XI0 XQ0 YI0 YQ0 XI1 XQ1 …
    raw = np.fromfile(str(path), dtype='<i2')
    if len(raw) % 4 != 0:
        raw = raw[:len(raw) // 4 * 4]
    raw = raw.reshape(-1, 4).astype(np.float64)
    return {'XI': raw[:, 0], 'XQ': raw[:, 1], 'YI': raw[:, 2], 'YQ': raw[:, 3]}


def _load_npy(path, vn):
    arr = np.load(str(path))
    if arr.ndim == 2 and arr.shape[1] == 4:
        return {'XI': arr[:, 0], 'XQ': arr[:, 1], 'YI': arr[:, 2], 'YQ': arr[:, 3]}
    raise ValueError("NPY file must be shape (N, 4) for [XI, XQ, YI, YQ]")


def _load_npz(path, vn):
    npz = np.load(str(path))
    return {k: npz[vn[k]].flatten() for k in ('XI', 'XQ', 'YI', 'YQ')}


# ── OIF 800ZR oscilloscope format ────────────────────────────────────────────

def load_oif_mat(
    filepath: str,
    Rs: float = 118.2e9,
    max_samples: int = None,
    normalize: bool = True,
):
    """Load an OIF 800ZR oscilloscope .mat file (Keysight/Tektronix format).

    These files store both polarisations as complex arrays Y1 (X-pol) and
    Y2 (Y-pol).  Sample rate and carrier frequency are read from the metadata
    keys XDelta and InputCenter embedded in the file.

    Parameters
    ----------
    filepath    : str  –  path to the .mat file
    Rs          : float  –  symbol rate [Baud]  (default 118.2e9 for OIF 800ZR)
    max_samples : int, optional  –  truncate to N samples
    normalize   : bool  –  normalise each polarisation to unit RMS amplitude

    Returns
    -------
    adc : dict with keys XI, XQ, YI, YQ, Fs, Rs, Fc, n_samples
          (same structure expected by DSPReceiver.run)
    meta : dict  –  raw scalar metadata (XDelta, InputCenter, InputRange, …)
    """
    import scipy.io as sio

    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    mat = sio.loadmat(str(path))

    # ── Extract metadata ──────────────────────────────────────────────────────
    XDelta       = float(mat['XDelta'].flat[0])          # s/sample
    Fs           = 1.0 / XDelta                           # Sa/s
    Fc           = float(mat.get('InputCenter',
                         mat.get('InputCenter1',
                         np.array([[193.4e12]]))).flat[0])
    in_range1    = float(mat.get('InputRange1', np.array([[0.08]])).flat[0])
    in_range2    = float(mat.get('InputRange2', np.array([[0.08]])).flat[0])
    overload1    = bool(mat.get('DataOverload1', np.array([[0]])).flat[0])
    overload2    = bool(mat.get('DataOverload2', np.array([[0]])).flat[0])
    time_str     = str(mat.get('TimeString', np.array(['unknown']))[0])

    meta = {
        'Fs': Fs, 'Fc': Fc, 'XDelta': XDelta,
        'InputRange1': in_range1, 'InputRange2': in_range2,
        'DataOverload1': overload1, 'DataOverload2': overload2,
        'TimeString': time_str,
        'filepath': str(path),
    }

    if overload1 or overload2:
        import warnings
        warnings.warn(
            f"{path.name}: DataOverload flag set "
            f"(ch1={overload1}, ch2={overload2}). "
            "ADC may be clipped – results will be degraded.",
            UserWarning, stacklevel=2,
        )

    # ── Extract signal ────────────────────────────────────────────────────────
    # Y1/Y2 are (N, 1) complex64:  real part = I,  imag part = Q
    Y1 = mat['Y1'].flatten().astype(np.complex128)
    Y2 = mat['Y2'].flatten().astype(np.complex128)

    if max_samples:
        Y1 = Y1[:max_samples]
        Y2 = Y2[:max_samples]

    n = min(len(Y1), len(Y2))
    Y1 = Y1[:n]; Y2 = Y2[:n]

    # Use explicit copies so in-place normalisation never writes through a view
    XI = np.real(Y1).copy(); XQ = np.imag(Y1).copy()
    YI = np.real(Y2).copy(); YQ = np.imag(Y2).copy()

    if normalize:
        for ch in (XI, XQ, YI, YQ):
            rms = np.sqrt(np.mean(ch ** 2))
            if rms > 0:
                ch /= rms          # safe: ch is an owned array, not a view

    adc = {
        'XI': XI, 'XQ': XQ, 'YI': YI, 'YQ': YQ,
        'Fs': Fs, 'Rs': Rs, 'Fc': Fc,
        'n_samples': n,
    }
    return adc, meta


# ── Synthetic data generator (for testing without a lab file) ─────────────────

def generate_synthetic_adc(
    Rs: float = 32e9,
    Fs: float = 64e9,
    M: int = 16,
    N_sym: int = 2 ** 14,
    SNR_dB: float = 18.0,
    CFO_Hz: float = 200e6,
    lw_Hz: float = 100e3,
    IQ_amp_imb: float = 0.06,
    IQ_phase_imb_deg: float = 4.0,
    DC_frac: float = 0.03,
    seed: int = 42,
):
    """Generate synthetic DP-QAM16 ADC data with lab-representative impairments.

    Returns
    -------
    adc : dict  – same structure as load_adc_data()
    tx  : dict  – {'bits_X': …, 'bits_Y': …, 'syms_X': …, 'syms_Y': …}
    """
    from .constellation import qam_constellation, bits_to_symbols

    rng = np.random.default_rng(seed)
    const, bit_labels = qam_constellation(M)
    m = int(np.log2(M))
    Nss = int(round(Fs / Rs))
    Fs_shaped = Rs * Nss

    bits_X = rng.integers(0, 2, N_sym * m).astype(np.uint8)
    bits_Y = rng.integers(0, 2, N_sym * m).astype(np.uint8)
    syms_X, bits_X = bits_to_symbols(bits_X, const, m)
    syms_Y, bits_Y = bits_to_symbols(bits_Y, const, m)

    # Rectangular upsampling (equaliser acts as matched filter)
    Ex = np.repeat(syms_X, Nss)
    Ey = np.repeat(syms_Y, Nss)
    Ns = len(Ex)

    # Phase noise (Wiener process)
    sigma_pn = np.sqrt(2 * np.pi * lw_Hz / Fs_shaped)
    pn = np.cumsum(sigma_pn * rng.standard_normal(Ns))
    Ex *= np.exp(1j * pn)
    Ey *= np.exp(1j * pn)

    # CFO
    t = np.arange(Ns) / Fs_shaped
    cfo_ramp = np.exp(1j * 2 * np.pi * CFO_Hz * t)
    Ex *= cfo_ramp
    Ey *= cfo_ramp

    # AWGN at symbol-rate equivalent SNR
    sig_pwr = np.mean(np.abs(Ex) ** 2)
    snr_lin = 10 ** (SNR_dB / 10)
    noise_pwr = sig_pwr / snr_lin
    ns = np.sqrt(noise_pwr / 2)
    Ex += ns * (rng.standard_normal(Ns) + 1j * rng.standard_normal(Ns))
    Ey += ns * (rng.standard_normal(Ns) + 1j * rng.standard_normal(Ns))

    # IQ imbalance
    amp = 1 + IQ_amp_imb
    dphi = IQ_phase_imb_deg * np.pi / 180
    XI = np.real(Ex) * amp
    XQ = np.real(Ex) * np.sin(dphi) + np.imag(Ex) * np.cos(dphi)
    YI = np.real(Ey) * amp
    YQ = np.real(Ey) * np.sin(dphi) + np.imag(Ey) * np.cos(dphi)

    # DC offset
    rms_s = np.std(XI)
    XI += DC_frac * rms_s
    XQ -= DC_frac * rms_s * 0.8
    YI += DC_frac * rms_s * 1.1
    YQ -= DC_frac * rms_s * 0.6

    adc = {
        'XI': XI, 'XQ': XQ, 'YI': YI, 'YQ': YQ,
        'Fs': Fs_shaped, 'Rs': Rs, 'Fc': 193.4e12,
        'n_samples': Ns,
    }
    tx = {
        'bits_X': bits_X, 'bits_Y': bits_Y,
        'syms_X': syms_X, 'syms_Y': syms_Y,
        'const': const, 'bit_labels': bit_labels,
        'SNR_dB': SNR_dB, 'CFO_Hz': CFO_Hz, 'lw_Hz': lw_Hz,
    }
    return adc, tx
