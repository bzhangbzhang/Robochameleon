"""
debug_800zr.py
==============
Two-phase debugger for OIF 800ZR demodulation (118.2 GBaud, 256 GSa/s).

Phase 1 – Synthetic validation
    Generates known-good synthetic 800ZR data, runs every DSP stage, and
    confirms the pipeline works before touching real recordings.

Phase 2 – Real .mat file (optional)
    Loads your OIF vendor recording with robust format detection, then runs
    the same stage-by-stage diagnostics so you can see exactly where things
    diverge from the synthetic baseline.

Usage
-----
    # Synthetic only (no data file needed):
    python debug_800zr.py

    # With your recording:
    python debug_800zr.py /path/to/Vendor_X.mat

Plots are written to ./debug_plots_800zr/
"""

import sys
import os
import time
from pathlib import Path
import numpy as np
import scipy.signal as sp
from math import gcd

# ── make the python package importable from this location ────────────────────
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT / 'python'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PLOT_DIR = Path(__file__).parent / 'debug_plots_800zr'
PLOT_DIR.mkdir(exist_ok=True)

def save(fig, name):
    p = PLOT_DIR / name
    fig.savefig(str(p), dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"    [plot] {p}")

def banner(s):
    print(f"\n{'='*65}\n  {s}\n{'='*65}")

def hdr(s):
    print(f"\n  {'─'*55}\n  {s}\n  {'─'*55}")

# ════════════════════════════════════════════════════════════════════════════
# 800ZR parameters
# ════════════════════════════════════════════════════════════════════════════
Rs        = 118.2e9   # symbol rate  [Baud]
Fs_osc    = 256e9     # oscilloscope sample rate [Sa/s]
M         = 16        # DP-16QAM
m         = int(np.log2(M))
N_sym     = 50_000    # symbols per polarisation for synthetic data
Ntaps     = 13        # equaliser taps
mu        = 3e-4      # equaliser step size
cma_pre   = 3_000     # CMA pre-convergence symbols
n_train   = 20_000    # total training symbols
N_filter  = 50        # V-V CPR half-window [symbols]

# ════════════════════════════════════════════════════════════════════════════
# Helpers shared by both phases
# ════════════════════════════════════════════════════════════════════════════

def qam16_constellation():
    """Gray-coded unit-power 16-QAM."""
    levels = np.array([-3, -1, 1, 3], dtype=float)
    gray   = [0, 1, 3, 2]
    pts, lbls = {}, {}
    for gi, ri in enumerate(gray):
        for gq, rq in enumerate(gray):
            bits = (gi >> 1, gi & 1, gq >> 1, gq & 1)
            pts[bits]  = complex(levels[ri], levels[rq])
            lbls[bits] = bits
    const     = np.array(list(pts.values()))
    bit_labels = np.array(list(lbls.values()))
    const /= np.sqrt(np.mean(np.abs(const)**2))
    return const, bit_labels

CONST, BIT_LABELS = qam16_constellation()

def nearest(E, C):
    return np.argmin(np.abs(E[:, None] - C[None, :])**2, axis=1)

def compute_evm(E, C):
    idx = nearest(E, C)
    err = E - C[idx]
    evm = float(np.sqrt(np.mean(np.abs(err)**2) / np.mean(np.abs(C)**2)) * 100)
    snr = -20 * np.log10(evm / 100) if evm > 0 else 99.0
    return evm, snr

def plot_constellation(Ex, Ey, title, fname, skip=50):
    N = min(5000, len(Ex) - skip)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, E, lbl in zip(axes, [Ex[skip:skip+N], Ey[skip:skip+N]],
                          ['X-pol', 'Y-pol']):
        ax.plot(np.real(E), np.imag(E), '.', ms=1.5, alpha=0.4,
                color='royalblue')
        ax.plot(np.real(CONST), np.imag(CONST), 'r+', ms=10, mew=2)
        evm, snr = compute_evm(E, CONST)
        ax.set_title(f'{lbl}   EVM={evm:.2f}%   SNR={snr:.1f} dB')
        ax.set_xlabel('I'); ax.set_ylabel('Q')
        ax.set_aspect('equal'); ax.grid(True)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    save(fig, fname)

# ════════════════════════════════════════════════════════════════════════════
# RESAMPLE UNIT TEST  –  256 GSa/s → 236.4 GSa/s  (591/640)
# ════════════════════════════════════════════════════════════════════════════

banner("Resample unit test  (256 GSa/s → 2×118.2 GSa/s, ratio 591/640)")

from coherent_dsp_rx.stages.resample import resample as _resample

_N   = 100_000
_t   = np.arange(_N) / Fs_osc
_Ex  = np.exp(1j * 2 * np.pi * 1e9 * _t)   # 1 GHz tone
_Ey  = np.exp(-1j * 2 * np.pi * 1e9 * _t)

_Ex_r, _Ey_r, _Fs_out, _ratio = _resample(_Ex, _Ey, Fs_osc, Rs)

_N_expected = int(np.ceil(_N * (2 * Rs) / Fs_osc))
print(f"  Input:    {_N} samples @ {Fs_osc/1e9:.3f} GSa/s")
print(f"  Ratio:    {_ratio[0]}/{_ratio[1]}")
print(f"  Output:   {len(_Ex_r)} samples @ {_Fs_out/1e9:.3f} GSa/s  "
      f"(expected ~{_N_expected})")
print(f"  Nss_out:  {_Fs_out/Rs:.6f}  (must be exactly 2.0)")

_resample_ok = (abs(_Fs_out/Rs - 2.0) < 1e-6 and _ratio[1] <= 640)
print(f"  Result:   {'✓ PASS' if _resample_ok else '✗ FAIL'}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 1 – SYNTHETIC 800ZR VALIDATION
# ════════════════════════════════════════════════════════════════════════════

banner("PHASE 1 – Synthetic 800ZR validation  (Rs=118.2 GBd, Fs=256 GSa/s)")
# Note: generate_synthetic_adc snaps Nss to int(round(Fs/Rs))=2, so the
# generated data is already at 2 Sa/sym (236.4 GSa/s).  The resample stage
# becomes a no-op here; the 256→236.4 path is tested by the unit test above.

# ── Generate known-good synthetic data ───────────────────────────────────────
from coherent_dsp_rx.data_loader import generate_synthetic_adc

adc_syn, tx_syn = generate_synthetic_adc(
    Rs=Rs, Fs=Fs_osc, M=M,
    N_sym=N_sym,
    SNR_dB=20.0,
    CFO_Hz=150e6,
    lw_Hz=200e3,
    IQ_amp_imb=0.04,
    IQ_phase_imb_deg=3.0,
    DC_frac=0.02,
    seed=7,
)
print(f"  Synthetic data:  N_samples={adc_syn['n_samples']}  "
      f"Fs={adc_syn['Fs']/1e9:.3f} GSa/s  Rs={Rs/1e9:.1f} GBd")
print(f"  Nss_in = Fs/Rs = {adc_syn['Fs']/Rs:.4f} Sa/sym  "
      f"(target 2.0 after resample)")

# ── Run the full pipeline ─────────────────────────────────────────────────────
from coherent_dsp_rx import DSPReceiver

rx = DSPReceiver(
    Rs=Rs, Fs=Fs_osc, M=M,
    D_ps_nm_km=-17.0, L_km=0.0,
    Ntaps=Ntaps, mu=mu,
    cma_pre=cma_pre, n_train=n_train, n_iter=2,
    N_filter=N_filter,
    verbose=True,
)

t0 = time.time()
res_syn = rx.run(adc_syn, tx=tx_syn)
print(f"\n  Pipeline finished in {time.time()-t0:.1f}s")

ber_syn = res_syn['ber']
print(f"\n  Synthetic 800ZR result:")
print(f"    EVM  X={ber_syn['evm_X']:.2f}%  Y={ber_syn['evm_Y']:.2f}%")
print(f"    SNR  X={ber_syn['snr_X']:.2f}dB  Y={ber_syn['snr_Y']:.2f}dB")
print(f"    BER  X={ber_syn['ber_X']:.3e}  Y={ber_syn['ber_Y']:.3e}  "
      f"comb={ber_syn['ber_comb']:.3e}")
print(f"    CFO  est={res_syn['cfo']['cfo_est']/1e6:.2f} MHz  "
      f"(true 150 MHz)")

plot_constellation(
    ber_syn['Ex_final'], ber_syn['Ey_final'],
    'Phase 1: Synthetic 800ZR – after full DSP',
    '1_synthetic_800zr_constellation.png',
)

syn_ok = ber_syn['ber_comb'] < 0.01
print(f"\n  Synthetic validation: {'✓ PASS' if syn_ok else '✗ FAIL – pipeline has a bug!'}")

# ════════════════════════════════════════════════════════════════════════════
# PHASE 2 – REAL .MAT FILE  (only if user supplied a path)
# ════════════════════════════════════════════════════════════════════════════

mat_path = sys.argv[1] if len(sys.argv) > 1 else None

if mat_path is None:
    print("\n  No .mat file supplied – skipping Phase 2.")
    print("  Re-run as:  python debug_800zr.py /path/to/Vendor_X.mat")
    sys.exit(0)

banner(f"PHASE 2 – Real OIF .mat file\n  {mat_path}")

# ── 2a.  Inspect the file (detect format) ────────────────────────────────────
hdr("Step 2a: MAT-file inspection")

import scipy.io as sio

try:
    mat = sio.loadmat(mat_path)
    mat_keys = [k for k in mat.keys() if not k.startswith('_')]
    print(f"  Keys in file: {mat_keys}")
except NotImplementedError:
    # MATLAB v7.3 (HDF5)
    import h5py
    with h5py.File(mat_path, 'r') as f:
        mat_keys = list(f.keys())
    mat = None
    print(f"  HDF5 (v7.3) file.  Keys: {mat_keys}")

# Detect format
FORMAT = None
if mat is not None:
    if 'Y1' in mat and 'Y2' in mat:
        FORMAT = 'oif_complex'
        print("  Format detected: OIF complex  (Y1, Y2 + XDelta metadata)")
    elif 'ch1' in mat and 'ch2' in mat and 'ch3' in mat and 'ch4' in mat:
        FORMAT = 'ch_real'
        print("  Format detected: 4-channel real  (ch1..ch4)")
    else:
        # Show shapes of all numeric keys to help user identify them
        print("  WARNING: could not auto-detect format. Numeric keys found:")
        for k in mat_keys:
            v = mat[k]
            if hasattr(v, 'shape') and v.size > 4:
                print(f"    '{k}':  shape={v.shape}  dtype={v.dtype}")
        print("\n  → Edit the FORMAT block below to match your file.")
        FORMAT = 'unknown'

# ── 2b.  Load signal data ─────────────────────────────────────────────────────
hdr("Step 2b: Load signal data")

from coherent_dsp_rx.data_loader import load_oif_mat, load_adc_data

if FORMAT == 'oif_complex':
    adc, meta = load_oif_mat(mat_path, Rs=Rs)
    print(f"  Fs      = {meta['Fs']/1e9:.6f} GSa/s  "
          f"(XDelta = {1/meta['Fs']*1e12:.6f} ps)")
    print(f"  Fc      = {meta['Fc']/1e12:.4f} THz")
    print(f"  Samples = {adc['n_samples']}")
    print(f"  InputRange: ch1={meta['InputRange1']:.4f}V  "
          f"ch2={meta['InputRange2']:.4f}V")
    if meta['DataOverload1'] or meta['DataOverload2']:
        print("  *** WARNING: DataOverload flag set – ADC clipping! "
              "Results will be degraded. ***")
    Fs_file = meta['Fs']

elif FORMAT == 'ch_real':
    adc = load_adc_data(mat_path, Fs=Fs_osc, Rs=Rs)
    Fs_file = Fs_osc
    print(f"  Loaded ch1..ch4.  N={adc['n_samples']}  "
          f"Fs={Fs_file/1e9:.1f} GSa/s (assumed)")

else:
    print("  Cannot load file in unknown format – exiting.")
    sys.exit(1)

Nss_in = Fs_file / Rs
print(f"\n  Nss (before resample) = {Nss_in:.4f}  (expected ~{Fs_osc/Rs:.4f})")
if abs(Nss_in - Fs_osc/Rs) > 0.02:
    print("  *** WARNING: Fs from file differs from expected 256 GSa/s! "
          "Check XDelta. ***")

# ── 2c.  Plot raw waveform (first 2000 samples) ───────────────────────────────
hdr("Step 2c: Raw waveform inspection")

N_raw = min(2000, adc['n_samples'])
fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True)
for ax, ch, lbl in zip(axes,
        [adc['XI'], adc['XQ'], adc['YI'], adc['YQ']],
        ['XI', 'XQ', 'YI', 'YQ']):
    ax.plot(ch[:N_raw], lw=0.5)
    ax.set_ylabel(lbl)
    rms = np.sqrt(np.mean(ch**2))
    peak = np.max(np.abs(ch))
    ax.set_title(f'{lbl}  RMS={rms:.3f}  peak={peak:.3f}', fontsize=9)
    ax.grid(True)
axes[-1].set_xlabel('Sample index')
fig.suptitle('Phase 2: Raw ADC channels (first 2000 samples)', fontsize=12)
fig.tight_layout()
save(fig, '2_raw_waveform.png')

for ch, lbl in zip([adc['XI'], adc['XQ'], adc['YI'], adc['YQ']],
                   ['XI', 'XQ', 'YI', 'YQ']):
    rms  = np.sqrt(np.mean(ch**2))
    peak = np.max(np.abs(ch))
    print(f"  {lbl}:  rms={rms:.4f}  peak={peak:.4f}  "
          f"mean={np.mean(ch):+.4f}")

# ── 2d.  Run full pipeline with verbose stage timing ─────────────────────────
hdr("Step 2d: Full DSP pipeline (real data)")

rx2 = DSPReceiver(
    Rs=Rs, Fs=Fs_file, M=M,
    D_ps_nm_km=-17.0, L_km=0.0,
    Ntaps=Ntaps, mu=mu,
    cma_pre=cma_pre, n_train=n_train, n_iter=2,
    N_filter=N_filter,
    verbose=True,
)

t0 = time.time()
res_real = rx2.run(adc, tx=None)   # no Tx bits for real data
elapsed = time.time() - t0
print(f"\n  Pipeline finished in {elapsed:.1f}s")

# ── 2e.  Stage-by-stage diagnostics ──────────────────────────────────────────
hdr("Step 2e: Stage diagnostics")

eq  = res_real['eq']
cfo = res_real['cfo']
cpr = res_real['cpr']
ber = res_real['ber']

print(f"  [Equaliser]")
mse_final = np.mean(eq['mse_log'][-200:, :], axis=0)
print(f"    MSE (last 200 syms):  X={mse_final[0]:.5f}  Y={mse_final[1]:.5f}")
print(f"    (good convergence: MSE << 0.1 for SNR > 15 dB)")
if np.any(mse_final > 0.5):
    print("    *** HIGH MSE – equaliser did not converge! ***")
    print("    Suggestions: increase cma_pre, increase n_train, reduce mu")

print(f"\n  [CFO]")
print(f"    Estimated CFO = {cfo['cfo_est']/1e6:.2f} MHz  "
      f"(X={cfo['cfo_X']/1e6:.2f}  Y={cfo['cfo_Y']/1e6:.2f})")
print(f"    OIF spec: LO offset ≥ 100 MHz from Tx carrier.")
if abs(cfo['cfo_est']) < 50e6:
    print("    *** WARNING: CFO < 50 MHz – may be a false peak or LO very close to Tx ***")

print(f"\n  [CPR]")
print(f"    Phase noise std:  X={cpr['pn_std_X_mrad']:.2f} mrad  "
      f"Y={cpr['pn_std_Y_mrad']:.2f} mrad")
print(f"    Coarse phase offset:  X={cpr['theta_X_deg']:.1f}°  "
      f"Y={cpr['theta_Y_deg']:.1f}°")

print(f"\n  [EVM / SNR]")
print(f"    EVM  X={ber['evm_X']:.3f}%  Y={ber['evm_Y']:.3f}%")
print(f"    SNR  X={ber['snr_X']:.2f}dB  Y={ber['snr_Y']:.2f}dB")
print(f"    avg SNR = {ber['snr_avg_dB']:.2f} dB")

# OIF 800ZR TQM pass/fail guidance
for pol, evm in [('X', ber['evm_X']), ('Y', ber['evm_Y'])]:
    if evm > 15:
        print(f"    *** {pol}-pol EVM={evm:.1f}% – constellation is scattered. "
              "Check equaliser convergence and CFO. ***")
    elif evm > 9:
        print(f"    *** {pol}-pol EVM={evm:.1f}% – marginal. "
              "Signal may be near noise floor or pipeline needs tuning. ***")
    else:
        print(f"    ✓ {pol}-pol EVM={evm:.1f}% – good")

# ── 2f.  Plot constellation after each key stage ─────────────────────────────
hdr("Step 2f: Constellation plots")

# After equaliser (before CFO/CPR) – should show rotating cloud
Ex_eq = eq['Ex_eq']; Ey_eq = eq['Ey_eq']
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
skip = 50
N_show = min(3000, len(Ex_eq) - skip)
for ax, E, lbl in zip(axes, [Ex_eq[skip:skip+N_show], Ey_eq[skip:skip+N_show]],
                      ['X-pol', 'Y-pol']):
    ax.plot(np.real(E), np.imag(E), '.', ms=1.5, alpha=0.3, color='steelblue')
    ax.set_title(f'After equaliser: {lbl}  (rotating if CFO present)')
    ax.set_xlabel('I'); ax.set_ylabel('Q'); ax.set_aspect('equal'); ax.grid(True)
fig.suptitle('Phase 2: After equaliser (pre-CFO/CPR)', fontsize=12)
fig.tight_layout()
save(fig, '3_after_equaliser.png')

# After CPR – should show clear 16-QAM clusters
plot_constellation(
    ber['Ex_final'], ber['Ey_final'],
    'Phase 2: Real 800ZR – after full DSP',
    '4_real_800zr_constellation.png',
)

# Equaliser MSE convergence
mse = eq['mse_log']
fig, ax = plt.subplots(figsize=(10, 4))
wnd = 200
mse_x = np.convolve(mse[:, 0], np.ones(wnd)/wnd, 'valid')
mse_y = np.convolve(mse[:, 1], np.ones(wnd)/wnd, 'valid')
ax.plot(10*np.log10(np.maximum(mse_x, 1e-9)), 'b', lw=0.8, label='X-pol')
ax.plot(10*np.log10(np.maximum(mse_y, 1e-9)), 'r', lw=0.8, label='Y-pol')
ax.axvline(cma_pre, color='k', ls='--', label=f'CMA→MMA @ {cma_pre}')
ax.set_xlabel('Symbol (training)'); ax.set_ylabel('MSE [dB]')
ax.set_title(f'Equaliser MSE convergence ({wnd}-sym moving avg)')
ax.legend(); ax.grid(True)
fig.tight_layout()
save(fig, '5_equaliser_mse.png')

# Phase noise trajectory
phi_X = cpr['phi_X'];  phi_Y = cpr['phi_Y']
fig, ax = plt.subplots(figsize=(11, 3))
ax.plot(phi_X*180/np.pi, 'b', lw=0.5, label='X-pol')
ax.plot(phi_Y*180/np.pi, 'r', lw=0.5, label='Y-pol')
ax.set_xlabel('Symbol'); ax.set_ylabel('Phase [°]')
ax.set_title('V-V CPR phase trajectory'); ax.legend(); ax.grid(True)
fig.tight_layout()
save(fig, '6_cpr_phase.png')

# ── 2g.  Summary ─────────────────────────────────────────────────────────────
banner("DEBUG SUMMARY")
print(f"  File        : {mat_path}")
print(f"  Fs          : {Fs_file/1e9:.4f} GSa/s  (Rs={Rs/1e9:.1f} GBd  "
      f"Nss_in={Fs_file/Rs:.3f})")
print(f"  N samples   : {adc['n_samples']}")
print(f"  CFO est     : {cfo['cfo_est']/1e6:+.1f} MHz")
print(f"  Phase noise : X={cpr['pn_std_X_mrad']:.2f} mrad  "
      f"Y={cpr['pn_std_Y_mrad']:.2f} mrad")
print(f"  EVM (raw)   : X={ber['evm_X']:.3f}%  Y={ber['evm_Y']:.3f}%")
print(f"  SNR (avg)   : {ber['snr_avg_dB']:.2f} dB")
print(f"  Time        : {elapsed:.1f}s")
print(f"\n  Plots saved to: {PLOT_DIR}/")
