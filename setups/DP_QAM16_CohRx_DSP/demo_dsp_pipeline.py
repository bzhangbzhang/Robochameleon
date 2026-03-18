"""
demo_dsp_pipeline.py
====================
Step-by-step demonstration of the DP-QAM16 coherent DSP Rx pipeline.

Mirrors every stage in the MATLAB scripts:
  Stage 1  – Synthetic ADC data generation (4 channels: XI,XQ,YI,YQ)
  Stage 2  – DC removal & normalisation
  Stage 3  – IQ imbalance compensation (Gram-Schmidt)
  Stage 4  – Resampling to 2 Sa/sym
  Stage 5  – Chromatic dispersion (CD) compensation
  Stage 6  – 2×2 butterfly adaptive equaliser (CMA → MMA)
  Stage 7  – Frequency offset (CFO) estimation & compensation
  Stage 8  – Blind phase search (BPS) carrier phase recovery
  Stage 9  – Symbol decision, BER/EVM
  Stage 10 – SD-FEC model (pre-FEC → post-FEC BER)

Saves PNG plots to  ./demo_plots/
"""

import numpy as np
import scipy.signal as sp
import matplotlib
matplotlib.use('Agg')            # no display needed
import matplotlib.pyplot as plt
import os, time

PLOT_DIR = os.path.join(os.path.dirname(__file__), 'demo_plots')
os.makedirs(PLOT_DIR, exist_ok=True)

def save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=100, bbox_inches='tight')
    plt.close(fig)
    print(f"    [plot] {path}")

# ──────────────────────────────────────────────────────────────────────────────
# 0.  System parameters
# ──────────────────────────────────────────────────────────────────────────────
Rs       = 32e9         # symbol rate  [Baud]
Fs       = 80e9         # ADC sample rate [Sa/s]
Nss      = Fs / Rs      # samples / symbol  =  2.5
M        = 16           # QAM order
m        = int(np.log2(M))   # bits / symbol  =  4
N_sym    = 2**14        # symbols per polarisation  (16 384)
rng      = np.random.default_rng(42)

# Impairment parameters
SNR_dB          = 18.0   # Es/N0 [dB]
CFO_Hz          = 200e6  # carrier freq. offset
lw_Hz           = 100e3  # combined Tx+LO linewidth
IQ_amp_imb      = 0.06   # amplitude imbalance (fraction)
IQ_phase_imb_deg= 4.0    # phase imbalance [°]
DC_frac         = 0.03   # DC offset as fraction of signal RMS
CD_ps_nm        = 0      # accumulated CD (0 = pre-compensated)

banner = lambda s: print(f"\n{'='*60}\n  {s}\n{'='*60}")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 – Generate synthetic ADC data
# ══════════════════════════════════════════════════════════════════════════════
banner("STAGE 1 – Generating synthetic ADC data")
t0 = time.time()

# ── Gray-coded QAM16 constellation ──────────────────────────────────────────
def qam16_const():
    """Gray-coded 16-QAM, unit-average-power."""
    levels = np.array([-3, -1, 1, 3], dtype=float)
    gray   = [0, 1, 3, 2]          # 2-bit Gray code
    pts = {}
    for gi, ri in enumerate(gray):
        for gq, rq in enumerate(gray):
            bits = (gi >> 1, gi & 1, gq >> 1, gq & 1)
            pts[bits] = complex(levels[ri], levels[rq])
    const = np.array(list(pts.values()))
    const /= np.sqrt(np.mean(np.abs(const)**2))
    bit_labels = np.array(list(pts.keys()))   # (M, 4)
    return const, bit_labels

CONST, BIT_LABELS = qam16_const()   # (16,) complex,  (16, 4) uint

def bits_to_symbols(bits, const, m):
    nb  = len(bits) // m * m
    mat = bits[:nb].reshape(-1, m).astype(np.uint8)
    # Convert each m-bit row to an integer (MSB first)
    # np.packbits places bits in the HIGH nibble when m<8, so shift right.
    packed = np.packbits(mat, axis=1, bitorder='big').flatten()
    idx    = (packed >> (8 - m)) % len(const)
    return const[idx], bits[:nb]

# ── Generate random bits for X and Y polarisations ──────────────────────────
bits_X_tx = rng.integers(0, 2, N_sym * m).astype(np.uint8)
bits_Y_tx = rng.integers(0, 2, N_sym * m).astype(np.uint8)

syms_X, bits_X_tx = bits_to_symbols(bits_X_tx, CONST, m)
syms_Y, bits_Y_tx = bits_to_symbols(bits_Y_tx, CONST, m)

# ── RRC pulse shaping (β=0.1) at Nss_int=2 (then we'll add the fractional part)
Nss_int  = 2            # samples per symbol  (integer)

# Simple rectangular-pulse upsampling (no shaping filter).
# This models a system where the Tx DAC uses no pulse shaping and the
# receive low-pass filter is flat in band.  The 2x2 butterfly equalizer
# then acts as the combined matched + adaptive filter.
# In a real Robochameleon flow, an RRC Tx filter + RRC Rx matched filter
# (or a longer equalizer) is used instead.
def upsample_rect(syms, Nss):
    """Repeat each symbol Nss times (rectangular pulse)."""
    return np.repeat(syms, Nss)

Ex = upsample_rect(syms_X, Nss_int)
Ey = upsample_rect(syms_Y, Nss_int)
Ns = len(Ex)

# ── Phase noise (Wiener process) ─────────────────────────────────────────────
sigma_pn = np.sqrt(2 * np.pi * lw_Hz / (Fs / Nss_int * Nss_int))
# use actual sample rate: Fs_shaped = Rs * Nss_int = 64 GHz
Fs_shaped = Rs * Nss_int
sigma_pn = np.sqrt(2 * np.pi * lw_Hz / Fs_shaped)
phi_noise = np.cumsum(sigma_pn * rng.standard_normal(Ns))
Ex = Ex * np.exp(1j * phi_noise)
Ey = Ey * np.exp(1j * phi_noise)

# ── Frequency offset ─────────────────────────────────────────────────────────
t_vec = np.arange(Ns) / Fs_shaped
cfo_ramp = np.exp(1j * 2*np.pi * CFO_Hz * t_vec)
Ex = Ex * cfo_ramp
Ey = Ey * cfo_ramp

# ── AWGN ─────────────────────────────────────────────────────────────────────
sig_pwr  = np.mean(np.abs(Ex)**2)
snr_lin  = 10**(SNR_dB/10)
# Es/N0 = snr_lin.  We define SNR at the symbol rate (after matched filtering),
# so noise_pwr per sample is sig_pwr / snr_lin (no Nss_int factor).
# This assumes the equalizer acts as a perfect matched filter (MF gain = Nss_int
# exactly cancels the Nss_int oversampling in noise).  For rectangular pulse at
# Nss_int=2 this is the standard coherent optical simulation convention.
noise_pwr = sig_pwr / snr_lin
ns = np.sqrt(noise_pwr / 2)
Ex += ns * (rng.standard_normal(Ns) + 1j*rng.standard_normal(Ns))
Ey += ns * (rng.standard_normal(Ns) + 1j*rng.standard_normal(Ns))

# ── IQ imbalance ─────────────────────────────────────────────────────────────
amp  = 1 + IQ_amp_imb
dphi = IQ_phase_imb_deg * np.pi / 180

XI_raw = np.real(Ex) * amp
XQ_raw = np.real(Ex)*np.sin(dphi) + np.imag(Ex)*np.cos(dphi)
YI_raw = np.real(Ey) * amp
YQ_raw = np.real(Ey)*np.sin(dphi) + np.imag(Ey)*np.cos(dphi)

# ── DC offset ────────────────────────────────────────────────────────────────
rms_s   = np.std(XI_raw)
XI_raw += DC_frac * rms_s
XQ_raw -= DC_frac * rms_s * 0.8
YI_raw += DC_frac * rms_s * 1.1
YQ_raw -= DC_frac * rms_s * 0.6

print(f"  Generated {Ns} samples per channel  "
      f"(Fs={Fs_shaped/1e9:.1f} GHz, Rs={Rs/1e9:.1f} GBd, Nss={Nss_int})")
print(f"  SNR={SNR_dB} dB | CFO={CFO_Hz/1e6:.0f} MHz | "
      f"LW={lw_Hz/1e3:.0f} kHz | IQ imb amp={IQ_amp_imb*100:.1f}% "
      f"phase={IQ_phase_imb_deg}°")
print(f"  Elapsed: {time.time()-t0:.2f}s")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 – DC removal on raw channels
# ══════════════════════════════════════════════════════════════════════════════
banner("STAGE 2 – DC removal & normalisation")
t0 = time.time()

def dc_remove(x):
    return x - np.mean(x)

XI2 = dc_remove(XI_raw);  XQ2 = dc_remove(XQ_raw)
YI2 = dc_remove(YI_raw);  YQ2 = dc_remove(YQ_raw)

print(f"  DC removed.  Residual |DC| XI={abs(np.mean(XI2)):.2e}  XQ={abs(np.mean(XQ2)):.2e}")
print(f"  Elapsed: {time.time()-t0:.2f}s")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 – IQ imbalance compensation on raw channels (Gram-Schmidt)
#
# Applied to the hardware I/Q channels BEFORE carrier rotation, which is
# the physically correct place to correct mixer amplitude/phase imbalance.
# ══════════════════════════════════════════════════════════════════════════════
banner("STAGE 3 – IQ imbalance compensation (Gram-Schmidt)")
t0 = time.time()

def iq_compensate_raw(I, Q):
    """Gram-Schmidt orthogonalisation of raw I/Q hardware channels."""
    # Normalised cross-correlation coefficient
    P_I   = np.mean(I**2)
    P_Q   = np.mean(Q**2)
    rho_n = np.mean(I * Q) / np.sqrt(P_I * P_Q)   # correlation coefficient ∈ [-1,1]
    # Orthogonalise: remove I-component from Q
    rho   = np.mean(I * Q)
    Q_orth = Q - rho / P_I * I
    # Normalise each channel to unit variance
    I_out = I     / np.sqrt(np.mean(I**2))
    Q_out = Q_orth / np.sqrt(np.mean(Q_orth**2))
    return I_out, Q_out, rho_n

XI3, XQ3, rho_X = iq_compensate_raw(XI2, XQ2)
YI3, YQ3, rho_Y = iq_compensate_raw(YI2, YQ2)

# Form complex baseband after IQ correction
Ex3 = XI3 + 1j*XQ3
Ey3 = YI3 + 1j*YQ3

angle_X = np.arcsin(np.clip(rho_X, -1, 1)) * 180/np.pi
angle_Y = np.arcsin(np.clip(rho_Y, -1, 1)) * 180/np.pi
print(f"  X-pol: IQ correlation ρ = {rho_X:.4f}  ({angle_X:.2f}° equivalent phase imbalance)")
print(f"  Y-pol: IQ correlation ρ = {rho_Y:.4f}  ({angle_Y:.2f}° equivalent phase imbalance)")
print(f"  Elapsed: {time.time()-t0:.2f}s")

N_show = 5000
# ── Plot: IQ scatter before & after compensation ────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, I, Q, title in zip(axes[0],
        [XI2, YI2], [XQ2, YQ2], ['X-pol (raw)', 'Y-pol (raw)']):
    ax.plot(I[:N_show], Q[:N_show], ',', alpha=0.2, ms=1)
    ax.set_title(title); ax.set_xlabel('I'); ax.set_ylabel('Q'); ax.grid(True)
for ax, E, title in zip(axes[1], [Ex3, Ey3],
                        ['X-pol (IQ compensated)', 'Y-pol (IQ compensated)']):
    ax.plot(np.real(E[:N_show]), np.imag(E[:N_show]), ',', alpha=0.2, ms=1)
    ax.set_title(title); ax.set_xlabel('I'); ax.set_ylabel('Q'); ax.grid(True)
fig.suptitle('Stage 2-3: DC removal + IQ compensation', fontsize=13)
fig.tight_layout()
save(fig, '01_iq_compensation.png')

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4 – Resample to 2 Sa/sym
# ══════════════════════════════════════════════════════════════════════════════
banner("STAGE 4 – Resample to 2 Sa/sym")
t0 = time.time()

# Current rate: Fs_shaped = Rs * Nss_int = 64 GHz  → target 2*Rs = 64 GHz
# They already match (Nss_int=2), so this is a no-op here.
# In a real system with Fs_adc=80 GHz → resample 80→64 GHz.
# We demonstrate the resampler using scipy.signal.resample_poly.
Fs_cur = Fs_shaped        # 64 GHz
Fs_new = 2 * Rs           # 64 GHz  (2 Sa/sym)
up = int(round(Fs_new / 1e9))
dn = int(round(Fs_cur / 1e9))
from math import gcd
g = gcd(up, dn)
up //= g;  dn //= g

def resample_pol(E, up, dn):
    return sp.resample_poly(E, up, dn)

Ex4 = resample_pol(Ex3, up, dn)
Ey4 = resample_pol(Ey3, up, dn)
Ns4 = len(Ex4)
Nss_now = Fs_new / Rs   # should be 2.0

print(f"  {Fs_cur/1e9:.1f} GHz → {Fs_new/1e9:.1f} GHz  "
      f"(ratio {up}/{dn},  Nss={Nss_now:.2f})")
print(f"  Samples after resample: {Ns4}")
print(f"  Elapsed: {time.time()-t0:.2f}s")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 5 – Chromatic Dispersion compensation
# ══════════════════════════════════════════════════════════════════════════════
banner("STAGE 5 – Chromatic dispersion compensation")
t0 = time.time()

D_ps_nm_km = -17.0      # [ps/nm/km]
L_km       = 0.0        # back-to-back / pre-compensated
lambda_m   = 1550e-9
c          = 3e8

def cd_compensate(E, D_ps_nm_km, L_km, lambda_m, Fs):
    if abs(D_ps_nm_km * L_km) < 1e-6:
        return E
    DL  = D_ps_nm_km * L_km * 1e-3   # ps/nm → s/m (×1e-12/1e-9 = 1e-3)
    N   = len(E)
    f   = np.fft.fftfreq(N, d=1/Fs)
    w   = 2*np.pi*f
    phi = DL * lambda_m**2 / (4*np.pi*c) * w**2
    H   = np.exp(1j * phi)
    return np.fft.ifft(H * np.fft.fft(E))

Ex5 = cd_compensate(Ex4, D_ps_nm_km, L_km, lambda_m, Fs_new)
Ey5 = cd_compensate(Ey4, D_ps_nm_km, L_km, lambda_m, Fs_new)

print(f"  D × L = {D_ps_nm_km * L_km:.1f} ps/nm  (L={L_km} km, D={D_ps_nm_km} ps/nm/km)")
print(f"  [back-to-back: CD compensation is a no-op]")
print(f"  Elapsed: {time.time()-t0:.2f}s")

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 6 – 2×2 butterfly adaptive equaliser (CMA → MMA)
# ══════════════════════════════════════════════════════════════════════════════
banner("STAGE 6 – 2×2 butterfly MIMO equaliser (CMA → MMA)")
t0 = time.time()

NTAPS   = 11        # FIR filter taps
MU      = 5e-4      # step size
CMA_PRE = 2000      # CMA pre-convergence samples
NCONV   = 10000     # total training samples
NITER   = 2         # training iterations

# Radii for 16-QAM MMA
R_mma = np.unique(np.round(np.abs(CONST), 6))   # 3 distinct radii

# Normalise
def norm_pwr(E):
    return E / np.sqrt(np.mean(np.abs(E)**2))

Ex5 = norm_pwr(Ex5);  Ey5 = norm_pwr(Ey5)

E_in = np.stack([Ex5, Ey5], axis=1)   # (Ns4, 2)
Nss_eq = int(Nss_now)                  # 2

# Initialise taps: identity butterfly
mid = NTAPS // 2
hxx = np.zeros(NTAPS, dtype=complex); hxx[mid] = 1.0
hxy = np.zeros(NTAPS, dtype=complex)
hyx = np.zeros(NTAPS, dtype=complex)
hyy = np.zeros(NTAPS, dtype=complex); hyy[mid] = 1.0

R2_cma = np.array([np.median(np.abs(CONST))**2])   # single CMA radius

L_train = (NCONV - NTAPS) // Nss_eq + 1
mse_log = np.zeros((L_train * NITER, 2))
mse_ptr = 0

def nearest_R(A, R):
    """Return R[argmin |A - R|] for scalar or array A."""
    A = np.atleast_1d(A)
    idx = np.argmin(np.abs(A[:, None] - R[None, :]), axis=1)
    return R[idx]

print(f"  Taps={NTAPS}  μ={MU:.1e}  CMA_pre={CMA_PRE}  "
      f"conv_len={NCONV}  iter={NITER}")

for it in range(NITER):
    for n in range(L_train):
        idx   = slice(n * Nss_eq, n * Nss_eq + NTAPS)
        block = E_in[idx, :]           # (NTAPS, 2)

        xhat  = np.dot(hxx, block[:,0]) + np.dot(hxy, block[:,1])
        yhat  = np.dot(hyx, block[:,0]) + np.dot(hyy, block[:,1])

        Ax, Ay = abs(xhat), abs(yhat)

        # CMA or MMA radius
        if n < CMA_PRE and it == 0:
            r2x = R2_cma[0]
            r2y = R2_cma[0]
        else:
            r2x = nearest_R(np.array([Ax]), R_mma)[0]**2
            r2y = nearest_R(np.array([Ay]), R_mma)[0]**2

        ex = (r2x - Ax**2)
        ey = (r2y - Ay**2)

        hxx += MU * ex * xhat * np.conj(block[:,0])
        hxy += MU * ex * xhat * np.conj(block[:,1])
        hyx += MU * ey * yhat * np.conj(block[:,0])
        hyy += MU * ey * yhat * np.conj(block[:,1])

        # CMA singularity avoidance
        if n == CMA_PRE and it == 0:
            hxy = -np.conj(hyx)
            hyy =  np.conj(hxx)

        mse_log[mse_ptr, :] = [ex**2, ey**2]
        mse_ptr += 1

    print(f"  Iter {it+1}/{NITER}  MSE X={np.mean(mse_log[:mse_ptr,0]):.4f}  "
          f"Y={np.mean(mse_log[:mse_ptr,1]):.4f}")

# Apply converged taps to whole sequence
L_out = (Ns4 - NTAPS) // Nss_eq + 1
Ex6 = np.zeros(L_out, dtype=complex)
Ey6 = np.zeros(L_out, dtype=complex)
for n in range(L_out):
    idx  = slice(n * Nss_eq, n * Nss_eq + NTAPS)
    blk  = E_in[idx, :]
    Ex6[n] = np.dot(hxx, blk[:,0]) + np.dot(hxy, blk[:,1])
    Ey6[n] = np.dot(hyx, blk[:,0]) + np.dot(hyy, blk[:,1])

print(f"  Equaliser output: {L_out} symbols × 2 pol")
print(f"  Elapsed: {time.time()-t0:.2f}s")

# ── Plot equaliser convergence ───────────────────────────────────────────────
wnd = 500
valid = mse_log[:mse_ptr, :]
mse_x = np.convolve(valid[:,0], np.ones(wnd)/wnd, 'valid')
mse_y = np.convolve(valid[:,1], np.ones(wnd)/wnd, 'valid')

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(10*np.log10(np.maximum(mse_x, 1e-12)), 'b', label='X-pol')
ax.plot(10*np.log10(np.maximum(mse_y, 1e-12)), 'r', label='Y-pol')
ax.axvline(CMA_PRE, color='k', ls='--', label='CMA→MMA switch')
ax.set_xlabel('Symbol index'); ax.set_ylabel('MSE [dB]')
ax.set_title(f'Stage 6: Equaliser convergence  ({wnd}-sample moving avg)')
ax.legend(); ax.grid(True)
fig.tight_layout()
save(fig, '02_equaliser_convergence.png')

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 7 – CFO estimation & compensation (4th-power FFT method)
# ══════════════════════════════════════════════════════════════════════════════
banner("STAGE 7 – CFO estimation (4th-power FFT method)")
t0 = time.time()

NFFT_CFO = 2**20    # high-resolution FFT

def estimate_cfo(E, Fs_sym, Nfft, search_Hz=None):
    E4    = E**4
    S     = np.abs(np.fft.fft(E4, Nfft))
    f     = np.fft.fftfreq(Nfft, d=1/Fs_sym)
    if search_Hz is None:
        search_Hz = Fs_sym / 8
    mask  = np.abs(f) <= search_Hz
    S_win = np.where(mask, S, 0)
    peak  = np.argmax(S_win)
    cfo   = f[peak] / 4
    return cfo, f, S

cfo_X, f_cfo, S_X = estimate_cfo(Ex6, Rs, NFFT_CFO, search_Hz=3e9)
cfo_Y, _,     S_Y = estimate_cfo(Ey6, Rs, NFFT_CFO, search_Hz=3e9)
cfo_est = (cfo_X + cfo_Y) / 2

print(f"  CFO estimates:  X={cfo_X/1e6:.3f} MHz   Y={cfo_Y/1e6:.3f} MHz")
print(f"  Combined CFO  = {cfo_est/1e6:.3f} MHz  (true: {CFO_Hz/1e6:.0f} MHz)")
print(f"  Estimation error = {(cfo_est-CFO_Hz)/1e3:.1f} kHz")

n_sym = np.arange(L_out)
cfo_corr = np.exp(-1j * 2*np.pi * cfo_est * n_sym / Rs)
Ex7 = Ex6 * cfo_corr
Ey7 = Ey6 * cfo_corr

print(f"  Elapsed: {time.time()-t0:.2f}s")

# ── Plot: 4th-power spectrum ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 4))
f_plot = f_cfo[np.abs(f_cfo) <= 4e9]
idx_plt = np.abs(f_cfo) <= 4e9
Sn_X = 10*np.log10(S_X[idx_plt]/S_X.max())
Sn_Y = 10*np.log10(S_Y[idx_plt]/S_Y.max())
ax.plot(f_plot/1e9, Sn_X, 'b', label='X-pol', lw=0.8)
ax.plot(f_plot/1e9, Sn_Y, 'r', label='Y-pol', lw=0.8)
ax.axvline(4*cfo_est/1e9, color='k', ls='--', lw=2,
           label=f'Peak @ 4×CFO = {4*cfo_est/1e6:.0f} MHz')
ax.set_xlabel('Frequency in E⁴ domain [GHz]')
ax.set_ylabel('Normalised power [dB]')
ax.set_title('Stage 7: 4th-Power CFO Estimation Spectrum')
ax.legend(); ax.grid(True); ax.set_ylim(-60, 5)
fig.tight_layout()
save(fig, '03_cfo_spectrum.png')

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 8 – Viterbi-Viterbi carrier phase recovery with QAM16 bias correction
#
# Standard V-V 4th-power phase estimator (Viterbi & Viterbi 1983):
#   phi_est[n] = angle( sum_{k=n-N}^{n+N}  E[k]^4 ) / 4
#
# For 16-QAM, mean(CONST^4) = -0.68 (real, negative), so angle = π.
# This introduces a constant π/4 bias:  phi_est = phi_true + π/4.
# We correct it analytically:
#   bias = angle(mean(CONST^4)) / 4   (≈ π/4 for QAM16)
#   phi_corrected = phi_est - bias
#
# A remaining π/2 phase ambiguity (0°/90°/180°/270°) is resolved in Stage 9
# by trying all four rotations and selecting the one with minimum symbol
# distance from the reference constellation.
# ══════════════════════════════════════════════════════════════════════════════
banner("STAGE 8 – Carrier Phase Recovery (V-V with QAM16 bias correction)")
t0 = time.time()

C_norm   = CONST   # normalised reference constellation
N_FILTER = 40      # half-window length in symbols  (80-symbol total window)

# QAM16 V-V bias:  angle(mean(C^4)) / 4
vv_bias = np.angle(np.mean(C_norm**4)) / 4

print(f"  angle(mean(C^4)) = {np.angle(np.mean(C_norm**4))*180/np.pi:.1f}°  "
      f"→ V-V bias = {vv_bias*180/np.pi:.2f}°  (corrected analytically)")
print(f"  Window half-length N_filter = {N_FILTER} symbols")

def vv_cpr(E, N_half, bias=0.0):
    """Viterbi-Viterbi 4th-power CPR with optional constant bias correction.

    Args:
        E      : (L,) complex, signal at 1 Sa/sym
        N_half : half-window for moving-average filter
        bias   : systematic phase bias to subtract [rad]  (π/4 for QAM16)
    Returns:
        E_out    : phase-corrected signal
        phi_est  : phase estimate trajectory [rad]
    """
    E4       = E ** 4
    win      = np.ones(2 * N_half + 1)
    S4       = np.convolve(E4, win, 'same')   # sliding sum
    phi4     = np.angle(S4)
    phi4_uw  = np.unwrap(phi4)                 # unwrap in 4× domain
    phi_est  = phi4_uw / 4 - bias              # divide by 4, remove bias
    return E * np.exp(-1j * phi_est), phi_est

# Normalise to constellation power before CPR
Ex7n = Ex7 / np.sqrt(np.mean(np.abs(Ex7)**2)) * np.sqrt(np.mean(np.abs(C_norm)**2))
Ey7n = Ey7 / np.sqrt(np.mean(np.abs(Ey7)**2)) * np.sqrt(np.mean(np.abs(C_norm)**2))

Ex8_raw, phi_X = vv_cpr(Ex7n, N_FILTER, vv_bias)
Ey8_raw, phi_Y = vv_cpr(Ey7n, N_FILTER, vv_bias)

# ── One-shot coarse phase correction ─────────────────────────────────────────
# CMA is phase-blind: the equalizer can converge to any absolute phase.
# After V-V the slow phase noise is removed, but a constant residual θ_eq
# from the equalizer remains.  A hard-decision averager estimates it:
#   θ_eq ≈ mean_n { angle( E[n] · conj(C[nearest]) ) }
def coarse_phase_correct(E, C, n_train=2000):
    """Decision-directed one-shot constant phase offset estimator."""
    E_t   = E[:n_train]
    idx   = np.argmin(np.abs(E_t[:, None] - C[None, :])**2, axis=1)
    theta = np.mean(np.angle(E_t * np.conj(C[idx])))
    return E * np.exp(-1j * theta), theta

Ex8, theta_X = coarse_phase_correct(Ex8_raw, C_norm)
Ey8, theta_Y = coarse_phase_correct(Ey8_raw, C_norm)

# Phase noise std (from differential phase; skip window-edge transient)
skip     = N_FILTER + 10
pn_std_X = np.std(np.diff(phi_X[skip:])) * 1e3
pn_std_Y = np.std(np.diff(phi_Y[skip:])) * 1e3
expected_mrad = np.sqrt(2 * np.pi * lw_Hz / Rs) * 1e3
print(f"  Phase noise std:    X={pn_std_X:.2f} mrad   Y={pn_std_Y:.2f} mrad")
print(f"  Expected (~LW/Rs):  ~{expected_mrad:.2f} mrad  "
      f"(LW={lw_Hz/1e3:.0f} kHz @ {Rs/1e9:.0f} GBd)")
print(f"  Coarse phase offset: X={theta_X*180/np.pi:.2f}°   Y={theta_Y*180/np.pi:.2f}°")
print(f"  Elapsed: {time.time()-t0:.2f}s")

# ── Plot: phase trajectory & constellations after CPR ───────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sym_axis = np.arange(len(phi_X))
axes[0].plot(sym_axis, phi_X*180/np.pi, 'b', lw=0.5, label='X-pol')
axes[0].plot(sym_axis, phi_Y*180/np.pi, 'r', lw=0.5, label='Y-pol')
axes[0].set_xlabel('Symbol'); axes[0].set_ylabel('Phase [°]')
axes[0].set_title('V-V Phase Estimate (bias-corrected)'); axes[0].legend(); axes[0].grid(True)

for ax, E, lbl in zip(axes[1:], [Ex8, Ey8], ['X-pol', 'Y-pol']):
    ax.plot(np.real(E[skip:skip+N_show]), np.imag(E[skip:skip+N_show]),
            '.', ms=1.5, alpha=0.4, color='royalblue')
    ax.plot(np.real(C_norm), np.imag(C_norm), 'r+', ms=10, mew=2)
    ax.set_title(f'After V-V CPR: {lbl}'); ax.set_xlabel('I'); ax.set_ylabel('Q')
    ax.set_aspect('equal'); ax.grid(True)
fig.suptitle('Stage 8: Viterbi-Viterbi CPR (with QAM16 bias correction)', fontsize=13)
fig.tight_layout()
save(fig, '04_cpr_vv_corrected.png')

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 9 – Symbol decision, BER, EVM, Q-factor
# ══════════════════════════════════════════════════════════════════════════════
banner("STAGE 9 – Symbol decision / BER counting")
t0 = time.time()

def nearest_neighbor(E, C):
    """Return index of nearest constellation point for each symbol."""
    d2  = np.abs(E[:, None] - C[None, :])**2   # (L, M)
    return np.argmin(d2, axis=1)                # (L,)

def nearest_bit_errors(E, C, bits_tx, m, BIT_LABELS, max_off=20):
    """Quick BER estimate over a short block for phase ambiguity resolution."""
    L   = min(len(E), 1000)
    idx = nearest_neighbor(E[:L], C)
    rx  = BIT_LABELS[idx].flatten()
    best = 1.0
    for off in range(min(max_off, len(bits_tx)//m - L) + 1):
        tx  = bits_tx[off*m : (off + L)*m]
        if len(tx) < L*m:
            break
        ber = np.mean(rx[:len(tx)] != tx)
        best = min(best, ber)
    return best

def resolve_phase_ambiguity(E, C, bits_tx, m, BIT_LABELS):
    """Try 4 rotations (0°/90°/180°/270°) and select using BER on 1000 symbols.

    For QAM16 all four rotations give equal MSE (4-fold symmetry), so we use
    the training bits to identify the labelling-correct rotation.
    """
    best_E   = E.copy()
    best_ber = 1.0
    for k in range(4):
        Er  = E * np.exp(1j * k * np.pi/2)
        ber = nearest_bit_errors(Er, C, bits_tx, m, BIT_LABELS)
        if ber < best_ber:
            best_ber = ber; best_E = Er
    return best_E, best_ber

# Normalise to constellation power
Ex9 = Ex8 * np.sqrt(np.mean(np.abs(C_norm)**2) / np.mean(np.abs(Ex8)**2))
Ey9 = Ey8 * np.sqrt(np.mean(np.abs(C_norm)**2) / np.mean(np.abs(Ey8)**2))

# Resolve π/2 phase ambiguity using transmitted bits (data-aided, simulation only)
Ex9, amb_ber_X = resolve_phase_ambiguity(Ex9, C_norm, bits_X_tx, m, BIT_LABELS)
Ey9, amb_ber_Y = resolve_phase_ambiguity(Ey9, C_norm, bits_Y_tx, m, BIT_LABELS)
print(f"  Ambiguity resolution:  X best-probe BER={amb_ber_X:.3f}  "
      f"Y best-probe BER={amb_ber_Y:.3f}")

def count_ber(E_rx, C, bits_tx, m, BIT_LABELS, search_offset=True):
    """BER counter with automatic symbol-timing offset search.

    The equalizer introduces a group delay of ~NTAPS//2 samples.  We search
    over a small window of symbol offsets and pick the one with minimum BER.
    """
    # Limit comparison to available symbols
    L_rx = len(E_rx)
    L_tx = len(bits_tx) // m
    L    = min(L_rx, L_tx)

    if not search_offset:
        sym_idx = nearest_neighbor(E_rx[:L], C)
        rx_bits = BIT_LABELS[sym_idx].flatten()[:L*m]
        tx_bits = bits_tx[:L*m]
        errors  = int(np.sum(rx_bits != tx_bits))
        return errors / (L*m), errors, L*m

    # Scan offsets 0..max_offset in the Tx sequence (handles equalizer delay)
    max_offset = min(20, L_tx - L)
    best_ber, best_offset = 1.0, 0
    sym_idx = nearest_neighbor(E_rx[:L], C)   # decided symbols (fixed)
    for off in range(max_offset + 1):
        tx_bits_off = bits_tx[off*m : (off + L)*m]
        if len(tx_bits_off) < L*m:
            break
        rx_bits = BIT_LABELS[sym_idx].flatten()[:L*m]
        err = int(np.sum(rx_bits != tx_bits_off))
        ber = err / (L*m)
        if ber < best_ber:
            best_ber = ber; best_offset = off
    # Use best offset for final count
    tx_bits = bits_tx[best_offset*m : (best_offset + L)*m]
    rx_bits = BIT_LABELS[sym_idx].flatten()[:L*m]
    errors  = int(np.sum(rx_bits != tx_bits))
    print(f"    Best timing offset: {best_offset} symbols")
    return errors / (L*m), errors, L*m

def compute_evm(E_rx, C):
    idx    = nearest_neighbor(E_rx, C)
    err    = E_rx - C[idx]
    evm_rms = np.sqrt(np.mean(np.abs(err)**2) / np.mean(np.abs(C)**2))
    snr_dB  = -20*np.log10(evm_rms)
    # Q-factor from EVM (AWGN approx for QAM16)
    from scipy.special import erfc
    snr_lin = 10**(snr_dB/10)
    Qval    = np.sqrt(3 * snr_lin / (M-1))
    q_dB    = 20*np.log10(Qval)
    return evm_rms*100, snr_dB, q_dB

ber_X, err_X, nb_X = count_ber(Ex9, C_norm, bits_X_tx, m, BIT_LABELS)
ber_Y, err_Y, nb_Y = count_ber(Ey9, C_norm, bits_Y_tx, m, BIT_LABELS)
ber_comb = (err_X + err_Y) / (nb_X + nb_Y)

evm_X, snr_X, q_X = compute_evm(Ex9[:len(bits_X_tx)//m], C_norm)
evm_Y, snr_Y, q_Y = compute_evm(Ey9[:len(bits_Y_tx)//m], C_norm)

print(f"  X-pol:  BER={ber_X:.4e}   EVM={evm_X:.2f}%   SNR={snr_X:.2f}dB   Q={q_X:.2f}dB")
print(f"  Y-pol:  BER={ber_Y:.4e}   EVM={evm_Y:.2f}%   SNR={snr_Y:.2f}dB   Q={q_Y:.2f}dB")
print(f"  Combined BER = {ber_comb:.4e}")
print(f"  Elapsed: {time.time()-t0:.2f}s")

# ── Constellation plots ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, E, lbl, ber, evm in zip(axes,
        [Ex9[:N_show], Ey9[:N_show]],
        ['X-pol', 'Y-pol'],
        [ber_X, ber_Y],
        [evm_X, evm_Y]):
    ax.plot(np.real(E), np.imag(E), '.', ms=2, alpha=0.4, color='royalblue')
    ax.plot(np.real(C_norm), np.imag(C_norm), 'r+', ms=12, mew=2)
    ax.set_title(f'{lbl}  |  BER={ber:.2e}  EVM={evm:.1f}%')
    ax.set_xlabel('In-Phase'); ax.set_ylabel('Quadrature')
    ax.set_aspect('equal'); ax.grid(True)
fig.suptitle(f'Stage 9: Constellations after full DSP  '
             f'(combined BER = {ber_comb:.2e})', fontsize=13)
fig.tight_layout()
save(fig, '05_final_constellation.png')

# ══════════════════════════════════════════════════════════════════════════════
# STAGE 10 – SD-FEC model  (pre-FEC → post-FEC BER)
# ══════════════════════════════════════════════════════════════════════════════
banner("STAGE 10 – SD-FEC model (pre-FEC → post-FEC BER)")
t0 = time.time()

# FEC configurations to compare
fec_configs = [
    ('HD-FEC 7% OH',   0.9346, 'HD'),
    ('SD-FEC 20% OH',  0.8333, 'SD'),
    ('SD-FEC 25% OH',  0.8000, 'SD'),
]

from scipy.special import erfc, erfcinv

def ber_from_snr(snr_lin, M=16):
    """BER for Gray-coded square M-QAM over AWGN (exact formula)."""
    m = int(np.log2(M))
    arg = np.sqrt(3 * snr_lin / (M-1))
    return (4/m) * (1-1/np.sqrt(M)) * erfc(arg) / 2

def shannon_snr(rate, M=16):
    """Minimum SNR [linear] for Shannon capacity at given rate."""
    return 2**(rate * np.log2(M)) - 1

def postfec_ber_model(pre_ber, rate, mode, snr_lin_meas):
    """Simplified post-FEC BER model."""
    if mode == 'HD':
        # BCH approximation: post-BER ~ p^2 * n for t=1 correction
        n = round(256 / rate)
        p = pre_ber
        return min(pre_ber, p**2 * n)
    else:
        # SD-FEC: compare measured SNR to Shannon limit + 2 dB implementation margin
        snr_req  = shannon_snr(rate) * 10**(2.0/10)   # 2 dB margin
        margin_dB = 10*np.log10(snr_lin_meas / snr_req)
        if margin_dB > 3:
            return max(pre_ber * 1e-10, 1e-18)
        elif margin_dB > 0:
            return pre_ber * 10**(-margin_dB * 4)
        else:
            return pre_ber * 10**(margin_dB)

snr_meas = (10**(snr_X/10) + 10**(snr_Y/10)) / 2

print(f"  Pre-FEC BER (combined) = {ber_comb:.4e}")
print(f"  Measured SNR           = {10*np.log10(snr_meas):.2f} dB")
print()
print(f"  {'FEC config':<22} {'Rate':>6}  {'OH':>6}  {'Pre-FEC':>12}  {'Post-FEC':>12}  {'Gain':>8}")
print(f"  {'-'*75}")

fec_results = []
for name, rate, mode in fec_configs:
    post = postfec_ber_model(ber_comb, rate, mode, snr_meas)
    gain = max(0, 20*np.log10(erfcinv(2*ber_comb) / max(erfcinv(2*post), 1e-12)))
    OH   = (1/rate - 1)*100
    print(f"  {name:<22} {rate:>6.4f}  {OH:>5.1f}%  {ber_comb:>12.4e}  {post:>12.4e}  {gain:>6.2f}dB")
    fec_results.append((name, rate, ber_comb, post, OH))

print(f"  Elapsed: {time.time()-t0:.2f}s")

# ── BER vs SNR waterfall ─────────────────────────────────────────────────────
snr_range = np.linspace(10, 30, 100)
snr_lin_r = 10**(snr_range/10)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.semilogy(snr_range, ber_from_snr(snr_lin_r), 'k-', lw=2, label='QAM16 (theory)')
colors = ['tab:blue', 'tab:orange', 'tab:green']
for (name, rate, _, _, OH), col in zip(fec_results, colors):
    post_curve = [postfec_ber_model(ber_from_snr(s), rate,
                                    'HD' if rate > 0.9 else 'SD', s)
                  for s in snr_lin_r]
    ax.semilogy(snr_range, post_curve, '--', lw=1.8, color=col,
                label=f'Post-FEC {name}')
ax.axhline(3.8e-3, color='gray', ls=':', lw=1.5, label='HD-FEC threshold')
ax.axhline(2e-2,   color='brown', ls=':', lw=1.5, label='SD-FEC threshold')
ax.axvline(10*np.log10(snr_meas), color='red', ls='--', lw=1.5,
           label=f'Measured SNR = {10*np.log10(snr_meas):.1f}dB')
ax.set_xlabel('SNR [dB]'); ax.set_ylabel('BER')
ax.set_title('BER Waterfall  (DP-QAM16)'); ax.legend(fontsize=8); ax.grid(True)
ax.set_ylim(1e-18, 1)

ax2 = axes[1]
categories = ['Pre-FEC'] + [r[0] for r in fec_results]
ber_vals   = [ber_comb]  + [max(r[3], 1e-18) for r in fec_results]
bars = ax2.bar(categories, ber_vals,
               color=['steelblue'] + ['salmon', 'limegreen', 'gold'])
ax2.set_yscale('log')
ax2.axhline(3.8e-3, color='gray', ls='--', label='HD-FEC limit')
ax2.axhline(2e-2, color='brown', ls='--', label='SD-FEC limit')
ax2.set_ylabel('BER'); ax2.set_title('Pre vs Post-FEC BER Comparison')
ax2.legend(); ax2.grid(True, axis='y')
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=15, ha='right')

fig.suptitle('Stage 10: FEC Performance', fontsize=13)
fig.tight_layout()
save(fig, '06_fec_waterfall.png')

# ══════════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════
banner("DEMO COMPLETE – FINAL SUMMARY")
print(f"  Signal parameters:")
print(f"    Rs = {Rs/1e9:.1f} GBd   M = QAM{M}   Symbols = {L_out} per pol")
print()
print(f"  DSP results:")
print(f"    CFO estimated  : {cfo_est/1e6:.3f} MHz  (true {CFO_Hz/1e6:.0f} MHz, "
      f"error {(cfo_est-CFO_Hz)/1e3:.1f} kHz)")
print(f"    Phase noise std: X={pn_std_X:.2f} mrad  Y={pn_std_Y:.2f} mrad")
print(f"    EVM (rms)      : X={evm_X:.2f}%  Y={evm_Y:.2f}%")
print(f"    SNR (est)      : X={snr_X:.2f} dB  Y={snr_Y:.2f} dB")
print(f"    Q-factor       : X={q_X:.2f} dB  Y={q_Y:.2f} dB")
print(f"    BER (combined) : {ber_comb:.4e}")
print()
print(f"  FEC performance:")
for name, rate, pre, post, OH in fec_results:
    gain = max(0, 20*np.log10(erfcinv(2*pre) / max(erfcinv(2*post), 1e-12)))
    print(f"    {name:<22}  post-FEC BER={post:.2e}  gain={gain:.1f} dB")
print()
print(f"  Plots saved to: {PLOT_DIR}/")
print(f"    01_iq_compensation.png")
print(f"    02_equaliser_convergence.png")
print(f"    03_cfo_spectrum.png")
print(f"    04_cpr_vv.png")
print(f"    05_final_constellation.png")
print(f"    06_fec_waterfall.png")
