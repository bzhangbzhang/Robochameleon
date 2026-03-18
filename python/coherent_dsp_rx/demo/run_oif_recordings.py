"""
run_oif_recordings.py
=====================
Process all OIF 800ZR vendor .mat recordings through the coherent DSP Rx pipeline.

Edit RECORDINGS_DIR below, then run:
    python run_oif_recordings.py

What it does
------------
1. Discovers all Vendor_*.mat (and Rx_noise_capture*.mat) files in the folder.
2. Runs the full 10-stage DSP pipeline on each file.
3. Saves 6 per-vendor plots to  <RECORDINGS_DIR>/dsp_plots/<vendor_name>/
4. Prints a comparison table (EVM, SNR, pre-FEC BER, post-FEC BER) at the end.
5. Optionally saves a CSV summary.

OIF 800ZR parameters used
--------------------------
  Rs  = 118.2 GBaud       (DP-16QAM, 800 Gbps)
  Fs  = 256 GSa/s         (read from XDelta in the .mat file)
  M   = 16                (QAM16)
  CD  = 0 km              (back-to-back; set L_km below for a fibre link)
"""

import os
import sys
import glob
import warnings
import csv
from pathlib import Path

# Allow running as standalone script from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coherent_dsp_rx import DSPReceiver
from coherent_dsp_rx.data_loader import load_oif_mat

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  –  edit these
# ═══════════════════════════════════════════════════════════════════════════════

RECORDINGS_DIR = "/Users/bozbozboz/Documents/OIF26Q1/OIF_800ZR_recordings"

Rs         = 118.2e9  # symbol rate [Baud]  – OIF 800ZR DP-16QAM (118.2 GBaud)
M          = 16       # QAM order            – OIF 800ZR uses DP-16QAM
D_ps_nm_km = -17.0    # fibre dispersion coeff (irrelevant for back-to-back)
L_km       = 0.0      # fibre length [km]  (0 = back-to-back / no CD comp)

# DSP parameters
Ntaps   = 13          # equaliser tap count (more taps → better for 800ZR)
mu      = 3e-4        # equaliser step size (smaller for higher-order QAM)
cma_pre = 3000        # CMA pre-convergence symbols
n_train = 20000       # total training symbols
N_filter = 50         # V-V CPR half-window [symbols]

SAVE_CSV    = True    # write summary.csv to RECORDINGS_DIR
PLOT_NOISE  = True    # also process the noise capture file

# ═══════════════════════════════════════════════════════════════════════════════


def discover_files(recordings_dir: str):
    """Return list of (label, filepath) for all .mat files to process."""
    base = Path(recordings_dir)
    files = []

    # Vendor files (alphabetical)
    for p in sorted(base.glob("Vendor_*.mat")):
        files.append((p.stem, str(p)))

    # Noise capture (optional)
    if PLOT_NOISE:
        for p in sorted(base.glob("Rx_noise_capture*.mat")):
            files.append((p.stem, str(p)))

    return files


def run_one(label: str, filepath: str, rx: DSPReceiver, plot_dir: Path):
    """Process a single .mat file.  Returns a summary dict."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    # Load
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        adc, meta = load_oif_mat(filepath, Rs=rx.Rs)
        for warning in w:
            print(f"  [WARNING] {warning.message}")

    print(f"  Fs = {meta['Fs']/1e9:.1f} GSa/s   "
          f"Fc = {meta['Fc']/1e12:.4f} THz   "
          f"N = {adc['n_samples']} samples")
    print(f"  InputRange: ch1={meta['InputRange1']:.3f} V  "
          f"ch2={meta['InputRange2']:.3f} V")
    print(f"  Captured: {meta['TimeString']}")

    # Run DSP
    results = rx.run(adc, tx=None)

    # Save plots
    vendor_plot_dir = plot_dir / label
    rx.plot_all(results, save_dir=str(vendor_plot_dir))

    # Summarise
    ber   = results['ber']
    fec   = results['fec']
    cfo   = results['cfo']
    cpr   = results['cpr']
    summary = {
        'label':        label,
        'filepath':     filepath,
        'n_samples':    adc['n_samples'],
        'Fs_GSa':       meta['Fs'] / 1e9,
        'Fc_THz':       meta['Fc'] / 1e12,
        'overload_ch1': meta['DataOverload1'],
        'overload_ch2': meta['DataOverload2'],
        'cfo_MHz':      cfo['cfo_est'] / 1e6,
        'iq_angle_X':   results['iq']['angle_X_deg'],
        'iq_angle_Y':   results['iq']['angle_Y_deg'],
        'pn_mrad_X':    cpr['pn_std_X_mrad'],
        'pn_mrad_Y':    cpr['pn_std_Y_mrad'],
        'evm_X_pct':    ber['evm_X'],
        'evm_Y_pct':    ber['evm_Y'],
        'snr_X_dB':     ber['snr_X'],
        'snr_Y_dB':     ber['snr_Y'],
        'snr_avg_dB':   ber['snr_avg_dB'],
        'pre_ber':      ber['ber_comb'],
        'post_ber_hd':  fec['fec_results'][0]['post_ber'],
        'post_ber_sd20': fec['fec_results'][1]['post_ber'],
    }
    return summary


def print_table(summaries: list):
    """Print a formatted comparison table."""
    print(f"\n{'='*90}")
    print("  VENDOR COMPARISON SUMMARY")
    print(f"{'='*90}")
    hdr = (f"{'Vendor':<28}  {'EVM-X':>6}  {'EVM-Y':>6}  "
           f"{'SNR avg':>8}  {'CFO MHz':>9}  "
           f"{'Pre-BER':>10}  {'Post-BER (SD20)':>16}")
    print(hdr)
    print("-" * 90)
    for s in summaries:
        ovl = " [CLIP]" if (s['overload_ch1'] or s['overload_ch2']) else ""
        print(
            f"  {s['label']:<26}{ovl:<2}  "
            f"{s['evm_X_pct']:>6.2f}%  {s['evm_Y_pct']:>6.2f}%  "
            f"{s['snr_avg_dB']:>7.2f} dB  "
            f"{s['cfo_MHz']:>+9.1f}  "
            f"{s['pre_ber']:>10.3e}  "
            f"{s['post_ber_sd20']:>16.4e}"
        )
    print("-" * 90)


def save_csv(summaries: list, out_path: str):
    fields = list(summaries[0].keys())
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summaries)
    print(f"\n  CSV summary saved to: {out_path}")


def main():
    recordings_dir = Path(RECORDINGS_DIR)
    if not recordings_dir.exists():
        print(f"ERROR: recordings directory not found:\n  {recordings_dir}")
        sys.exit(1)

    files = discover_files(str(recordings_dir))
    if not files:
        print(f"No .mat files found in {recordings_dir}")
        sys.exit(1)

    print(f"Found {len(files)} file(s) to process:")
    for label, fp in files:
        print(f"  {label:<30}  {fp}")

    plot_dir = recordings_dir / "dsp_plots"

    # Build receiver (Fs will be overridden per-file from XDelta in the .mat)
    rx = DSPReceiver(
        Rs=Rs,
        Fs=256e9,          # placeholder; actual Fs read from each file
        M=M,
        D_ps_nm_km=D_ps_nm_km,
        L_km=L_km,
        Ntaps=Ntaps,
        mu=mu,
        cma_pre=cma_pre,
        n_train=n_train,
        N_filter=N_filter,
        verbose=True,
    )

    summaries = []
    failed = []
    for label, filepath in files:
        try:
            s = run_one(label, filepath, rx, plot_dir)
            summaries.append(s)
        except Exception as e:
            print(f"  [ERROR] {label}: {e}")
            failed.append((label, str(e)))

    if summaries:
        print_table(summaries)
        if SAVE_CSV:
            save_csv(summaries, str(recordings_dir / "dsp_summary.csv"))

    if failed:
        print(f"\n  {len(failed)} file(s) failed:")
        for lbl, err in failed:
            print(f"    {lbl}: {err}")

    print(f"\nPlots saved under: {plot_dir}/")


if __name__ == '__main__':
    main()
