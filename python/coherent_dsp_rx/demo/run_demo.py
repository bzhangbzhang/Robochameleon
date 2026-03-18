"""
run_demo.py
===========
End-to-end demo of the coherent_dsp_rx pipeline.

Generates synthetic DP-QAM16 ADC data with typical lab impairments,
runs the full 10-stage DSP chain, prints a summary, and saves 6 plots.

Run from the coherent_dsp_rx parent directory:
    python -m coherent_dsp_rx.demo.run_demo

Or directly:
    python run_demo.py
"""

import sys
import os
# Allow running directly: python run_demo.py
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from coherent_dsp_rx import DSPReceiver


def main():
    print("=" * 60)
    print("  DP-QAM16 Coherent DSP Rx  –  Python Demo")
    print("=" * 60)

    # ── Configure receiver ────────────────────────────────────────────────────
    rx = DSPReceiver(
        Rs=32e9,          # 32 GBaud
        Fs=64e9,          # 2 Sa/sym
        M=16,             # QAM16
        D_ps_nm_km=-17.0, # standard SMF
        L_km=0.0,         # back-to-back (no CD)
        Ntaps=11,
        mu=5e-4,
        cma_pre=2000,
        n_train=10000,
        n_iter=2,
        N_filter=40,
        verbose=True,
    )

    # ── Run with synthetic data ───────────────────────────────────────────────
    results = rx.run_synthetic(
        N_sym=2 ** 14,           # ~16k symbols
        SNR_dB=18.0,
        CFO_Hz=200e6,
        lw_Hz=100e3,
        IQ_amp_imb=0.06,
        IQ_phase_imb_deg=4.0,
        DC_frac=0.03,
        seed=42,
    )

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL SUMMARY")
    print("=" * 60)
    meta = results['meta']
    cfo  = results['cfo']
    cpr  = results['cpr']
    ber  = results['ber']
    fec  = results['fec']

    print(f"  Rs = {meta['Rs']/1e9:.1f} GBd   M = QAM{meta['M']}   "
          f"Symbols = {meta['n_symbols']}")
    print(f"\n  CFO estimated  : {cfo['cfo_est']/1e6:.3f} MHz")
    print(f"  Phase noise std: X={cpr['pn_std_X_mrad']:.2f} mrad  "
          f"Y={cpr['pn_std_Y_mrad']:.2f} mrad")
    print(f"  EVM            : X={ber['evm_X']:.2f}%  Y={ber['evm_Y']:.2f}%")
    print(f"  SNR (measured) : X={ber['snr_X']:.2f} dB  Y={ber['snr_Y']:.2f} dB")
    print(f"  Pre-FEC BER    : {ber['ber_comb']:.3e}")
    print()
    print(f"  {'FEC config':<22} {'Rate':>6}  {'OH':>6}  "
          f"{'Post-FEC BER':>14}  {'Gain':>8}")
    print("  " + "-" * 62)
    for r in fec['fec_results']:
        print(f"  {r['name']:<22} {r['rate']:>6.4f}  {r['OH_pct']:>5.1f}%  "
              f"{r['post_ber']:>14.4e}  {r['coding_gain_dB']:>6.2f} dB")

    # ── Save plots ────────────────────────────────────────────────────────────
    plot_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'demo_plots')
    print(f"\n  Saving plots to: {os.path.abspath(plot_dir)}")
    rx.plot_all(results, save_dir=plot_dir)
    print("\n  Demo complete.")


if __name__ == '__main__':
    main()
