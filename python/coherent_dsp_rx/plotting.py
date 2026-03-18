"""
plotting.py
===========
Publication-quality plots for each DSP pipeline stage.

All functions accept the stage output dictionaries returned by
DSPReceiver.run() and produce matplotlib figures.

Functions
---------
plot_iq_compensation(stage_data)   → Figure  (Stage 2-3)
plot_equalizer_convergence(…)      → Figure  (Stage 6)
plot_cfo_spectrum(…)               → Figure  (Stage 7)
plot_cpr(…)                        → Figure  (Stage 8)
plot_constellation(…)              → Figure  (Stage 9)
plot_fec_waterfall(…)              → Figure  (Stage 10)
plot_all(results, save_dir)        → saves all 6 plots to disk
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional

from .metrics import ber_awgn_qam, fec_performance


def _norm_power(E):
    return E / np.sqrt(np.mean(np.abs(E) ** 2))


# ── Stage 2-3: IQ compensation ────────────────────────────────────────────────

def plot_iq_compensation(stage_data: dict, n_show: int = 5000) -> plt.Figure:
    """Before/after IQ scatter plots for both polarisations."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    for ax, I, Q, title in zip(
        axes[0],
        [stage_data['XI_raw'], stage_data['YI_raw']],
        [stage_data['XQ_raw'], stage_data['YQ_raw']],
        ['X-pol (raw)', 'Y-pol (raw)'],
    ):
        ax.plot(I[:n_show], Q[:n_show], ',', alpha=0.2, ms=1)
        ax.set_title(title); ax.set_xlabel('I'); ax.set_ylabel('Q'); ax.grid(True)

    for ax, E, title in zip(
        axes[1],
        [stage_data['Ex_iq'], stage_data['Ey_iq']],
        ['X-pol (IQ compensated)', 'Y-pol (IQ compensated)'],
    ):
        ax.plot(np.real(E[:n_show]), np.imag(E[:n_show]), ',', alpha=0.2, ms=1)
        ax.set_title(title); ax.set_xlabel('I'); ax.set_ylabel('Q'); ax.grid(True)

    fig.suptitle('Stage 2-3: DC removal + IQ compensation', fontsize=13)
    fig.tight_layout()
    return fig


# ── Stage 6: Equaliser convergence ───────────────────────────────────────────

def plot_equalizer_convergence(stage_data: dict, smooth: int = 500) -> plt.Figure:
    """MSE convergence curve with CMA→MMA switch marker."""
    mse = stage_data['mse_log']   # (N, 2)
    cma_pre = stage_data.get('cma_pre', None)
    win = np.ones(smooth) / smooth

    fig, ax = plt.subplots(figsize=(10, 4))
    for col, lbl, colour in ((0, 'X-pol', 'tab:blue'), (1, 'Y-pol', 'tab:red')):
        sm = np.convolve(mse[:, col], win, 'valid')
        ax.plot(10 * np.log10(np.maximum(sm, 1e-12)), color=colour, label=lbl)
    if cma_pre is not None:
        ax.axvline(cma_pre - smooth // 2, color='k', ls='--', label='CMA→MMA switch')
    ax.set_xlabel('Symbol index'); ax.set_ylabel('MSE [dB]')
    ax.set_title(f'Stage 6: Equaliser convergence  ({smooth}-symbol moving avg)')
    ax.legend(); ax.grid(True)
    fig.tight_layout()
    return fig


# ── Stage 7: CFO spectrum ─────────────────────────────────────────────────────

def plot_cfo_spectrum(stage_data: dict, bw_hz: float = 4e9) -> plt.Figure:
    """4th-power spectrum with detected CFO peak marker."""
    f = stage_data['f']
    S_X = stage_data['S_X']
    S_Y = stage_data['S_Y']
    cfo_est = stage_data['cfo_est']

    mask = np.abs(f) <= bw_hz
    f_p = f[mask]
    Sn_X = 10 * np.log10(S_X[mask] / S_X.max())
    Sn_Y = 10 * np.log10(S_Y[mask] / S_Y.max())

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(f_p / 1e9, Sn_X, 'b', lw=0.8, label='X-pol')
    ax.plot(f_p / 1e9, Sn_Y, 'r', lw=0.8, label='Y-pol')
    ax.axvline(4 * cfo_est / 1e9, color='k', ls='--', lw=2,
               label=f'Peak @ 4×CFO = {4 * cfo_est / 1e6:.0f} MHz')
    ax.set_xlabel('Frequency in E⁴ domain [GHz]')
    ax.set_ylabel('Normalised power [dB]')
    ax.set_title('Stage 7: 4th-Power CFO Estimation Spectrum')
    ax.legend(); ax.grid(True); ax.set_ylim(-60, 5)
    fig.tight_layout()
    return fig


# ── Stage 8: CPR ─────────────────────────────────────────────────────────────

def plot_cpr(stage_data: dict, n_show: int = 3000) -> plt.Figure:
    """Phase trajectory and post-CPR constellation scatter."""
    phi_X = stage_data['phi_X']
    phi_Y = stage_data['phi_Y']
    Ex_cpr = stage_data['Ex_cpr']
    Ey_cpr = stage_data['Ey_cpr']
    const = stage_data['const']
    skip = stage_data.get('skip', 50)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    ax.plot(np.arange(len(phi_X)), phi_X * 180 / np.pi, 'b', lw=0.5, label='X-pol')
    ax.plot(np.arange(len(phi_Y)), phi_Y * 180 / np.pi, 'r', lw=0.5, label='Y-pol')
    ax.set_xlabel('Symbol'); ax.set_ylabel('Phase [°]')
    ax.set_title('V-V Phase Estimate (bias-corrected)'); ax.legend(); ax.grid(True)

    for ax, E, lbl in zip(axes[1:], [Ex_cpr, Ey_cpr], ['X-pol', 'Y-pol']):
        E_show = E[skip:skip + n_show]
        ax.plot(np.real(E_show), np.imag(E_show), '.', ms=1.5, alpha=0.4,
                color='royalblue')
        ax.plot(np.real(const), np.imag(const), 'r+', ms=10, mew=2)
        ax.set_title(f'After CPR: {lbl}'); ax.set_xlabel('I'); ax.set_ylabel('Q')
        ax.set_aspect('equal'); ax.grid(True)

    fig.suptitle('Stage 8: Viterbi-Viterbi CPR (QAM16 bias-corrected)', fontsize=13)
    fig.tight_layout()
    return fig


# ── Stage 9: Final constellation ─────────────────────────────────────────────

def plot_constellation(stage_data: dict, n_show: int = 5000) -> plt.Figure:
    """Final constellation diagrams with BER / EVM annotations."""
    Ex = stage_data['Ex_final']
    Ey = stage_data['Ey_final']
    const = stage_data['const']
    ber_X = stage_data.get('ber_X', float('nan'))
    ber_Y = stage_data.get('ber_Y', float('nan'))
    ber_comb = stage_data.get('ber_comb', float('nan'))
    evm_X = stage_data.get('evm_X', float('nan'))
    evm_Y = stage_data.get('evm_Y', float('nan'))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, E, lbl, ber, evm in zip(
        axes,
        [Ex[:n_show], Ey[:n_show]],
        ['X-pol', 'Y-pol'],
        [ber_X, ber_Y],
        [evm_X, evm_Y],
    ):
        ax.plot(np.real(E), np.imag(E), '.', ms=2, alpha=0.4, color='royalblue')
        ax.plot(np.real(const), np.imag(const), 'r+', ms=12, mew=2)
        ax.set_title(f'{lbl}  |  BER={ber:.2e}  EVM={evm:.1f}%')
        ax.set_xlabel('In-Phase'); ax.set_ylabel('Quadrature')
        ax.set_aspect('equal'); ax.grid(True)

    fig.suptitle(
        f'Stage 9: Constellations after full DSP  (combined BER = {ber_comb:.2e})',
        fontsize=13)
    fig.tight_layout()
    return fig


# ── Stage 10: FEC waterfall ───────────────────────────────────────────────────

def plot_fec_waterfall(stage_data: dict) -> plt.Figure:
    """BER vs SNR waterfall curves with operating point marker."""
    fec_results = stage_data['fec_results']
    snr_meas_dB = stage_data['snr_meas_dB']
    ber_pre = stage_data['ber_pre']
    M = stage_data.get('M', 16)

    snr_range = np.linspace(10, 30, 200)
    snr_lin_r = 10 ** (snr_range / 10)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.semilogy(snr_range, [ber_awgn_qam(s, M) for s in snr_lin_r],
                'k-', lw=2, label=f'QAM{M} (theory)')

    colours = ['tab:blue', 'tab:orange', 'tab:green', 'tab:purple']
    thresholds = {'HD': 1e-2, 'SD': 4.5e-3}

    for res, col in zip(fec_results, colours):
        mode = 'HD' if res['OH_pct'] < 10 else 'SD'
        post_curve = []
        for sl in snr_lin_r:
            pre = ber_awgn_qam(sl, M)
            r = fec_performance(pre, 10 * np.log10(sl), M,
                                [(res['name'], res['rate'], mode)])
            post_curve.append(r[0]['post_ber'])
        ax.semilogy(snr_range, post_curve, '--', color=col, lw=1.5,
                    label=f"Post-FEC {res['name']}")
        thr = thresholds.get(mode, 1e-2)
        ax.axhline(thr, color=col, ls=':', alpha=0.5)

    ax.axvline(snr_meas_dB, color='tab:red', ls='--', lw=2,
               label=f'Measured SNR = {snr_meas_dB:.1f} dB')
    ax.set_xlabel('SNR [dB]'); ax.set_ylabel('BER')
    ax.set_title(f'BER Waterfall  (DP-QAM{M})')
    ax.legend(fontsize=8); ax.grid(True, which='both'); ax.set_ylim(1e-18, 1)

    # Bar chart: pre vs post-FEC
    ax2 = axes[1]
    names = ['Pre-FEC'] + [r['name'] for r in fec_results]
    bers = [ber_pre] + [r['post_ber'] for r in fec_results]
    bar_colours = ['tab:blue'] + colours[:len(fec_results)]
    bars = ax2.bar(names, np.maximum(bers, 1e-18), color=bar_colours, alpha=0.8)
    ax2.set_yscale('log'); ax2.set_ylabel('BER')
    ax2.set_title('Pre vs Post-FEC BER Comparison')
    ax2.axhline(1e-2, color='gray', ls='--', label='HD-FEC limit')
    ax2.axhline(4.5e-3, color='darkred', ls='--', label='SD-FEC limit')
    ax2.legend(fontsize=8); ax2.grid(True, which='both', axis='y')
    plt.setp(ax2.get_xticklabels(), rotation=15, ha='right', fontsize=8)

    fig.suptitle('Stage 10: FEC Performance', fontsize=13)
    fig.tight_layout()
    return fig


# ── Convenience: save all 6 plots ────────────────────────────────────────────

def plot_all(results: dict, save_dir: str = '.', dpi: int = 100):
    """Generate and save all 6 stage plots.

    Parameters
    ----------
    results  : dict returned by DSPReceiver.run()
    save_dir : output directory (created if absent)
    dpi      : PNG resolution

    Returns
    -------
    paths : list of Path objects for the 6 saved PNG files
    """
    out = Path(save_dir)
    out.mkdir(parents=True, exist_ok=True)

    plots = [
        ('01_iq_compensation.png',    plot_iq_compensation,    results.get('iq', {})),
        ('02_equalizer_convergence.png', plot_equalizer_convergence, results.get('eq', {})),
        ('03_cfo_spectrum.png',        plot_cfo_spectrum,        results.get('cfo', {})),
        ('04_cpr.png',                 plot_cpr,                 results.get('cpr', {})),
        ('05_final_constellation.png', plot_constellation,       results.get('ber', {})),
        ('06_fec_waterfall.png',       plot_fec_waterfall,       results.get('fec', {})),
    ]

    paths = []
    for fname, fn, data in plots:
        if not data:
            continue
        try:
            fig = fn(data)
            p = out / fname
            fig.savefig(str(p), dpi=dpi, bbox_inches='tight')
            plt.close(fig)
            paths.append(p)
            print(f'  [saved] {p}')
        except Exception as e:
            print(f'  [warn] Could not generate {fname}: {e}')
    return paths
