"""
run_oif_recordings.py
=====================
Process all OIF 800ZR vendor Tx-waveform recordings through the coherent
DSP Rx pipeline and compute Tx Quality Metrics (TQM).

Setup (from OIF measurement spec)
----------------------------------
  Tx module  →  short fibre patchcord  →  Keysight OMA  →  oscilloscope
  - Tx power: −2 dBm  |  Tx freq: 193.775 THz
  - OMA LO intentionally offset ≥ ±100 MHz from Tx carrier
  - Record length: 100k symbols  |  Oscilloscope: 256 GSa/s
  - Rx_noise_capture_without_Tx_signal.mat: OMA noise floor (no Tx signal)
    → used for ETCC noise subtraction per IEEE 802.3dj D2.4 Cl. 185A.2.2.1.2

Edit RECORDINGS_DIR below, then run:
    python run_oif_recordings.py

Output
------
  <RECORDINGS_DIR>/dsp_plots/<Vendor_X>/  – 6 plots per vendor
  <RECORDINGS_DIR>/dsp_summary.csv        – comparison table (all vendors)
"""

import os
import sys
import glob
import warnings
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coherent_dsp_rx import DSPReceiver
from coherent_dsp_rx.data_loader import load_oif_mat
from coherent_dsp_rx.constellation import qam_constellation
from coherent_dsp_rx.metrics import compute_noise_floor, etcc_correct_evm

# ═══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  –  edit these
# ═══════════════════════════════════════════════════════════════════════════════

RECORDINGS_DIR = "/Users/bozbozboz/Documents/OIF26Q1/OIF_800ZR_recordings"

Rs         = 118.2e9  # symbol rate [Baud]  – OIF 800ZR DP-16QAM (118.2 GBaud)
M          = 16       # QAM order           – OIF 800ZR uses DP-16QAM
D_ps_nm_km = -17.0    # dispersion coeff    – not applied (L_km=0 below)
L_km       = 0.0      # fibre length [km]   – short patchcord ≈ back-to-back

# DSP tuning for 800ZR at 256 GSa/s
Ntaps    = 13         # equaliser tap count
mu       = 3e-4       # equaliser step size
cma_pre  = 3000       # CMA pre-convergence symbols
n_train  = 20000      # total training symbols
N_filter = 50         # V-V CPR half-window [symbols]

SAVE_CSV = True       # write dsp_summary.csv to RECORDINGS_DIR

# ═══════════════════════════════════════════════════════════════════════════════


def load_noise_floor(recordings_dir: Path, rx: DSPReceiver) -> dict:
    """Load and characterise the OMA noise floor (no-Tx capture)."""
    noise_files = sorted(recordings_dir.glob("Rx_noise_capture*.mat"))
    if not noise_files:
        print("  [warn] No Rx_noise_capture*.mat found – skipping ETCC correction")
        return None

    nf_path = noise_files[0]
    print(f"\n{'─'*60}")
    print(f"  Loading OMA noise floor: {nf_path.name}")
    adc_n, meta_n = load_oif_mat(str(nf_path), Rs=rx.Rs)
    print(f"  Fs={meta_n['Fs']/1e9:.1f} GSa/s  "
          f"N={adc_n['n_samples']} samples  "
          f"Captured: {meta_n['TimeString']}")

    const, _ = qam_constellation(rx.M)
    nf = compute_noise_floor(adc_n, rx.Rs, const)
    print(f"  OMA noise floor:  EVM = {nf['evm_pct']:.3f}%  "
          f"SNR = {nf['snr_dB']:.2f} dB")
    return nf


def run_one(label: str, filepath: str, rx: DSPReceiver,
            plot_dir: Path, noise_floor: dict) -> dict:
    """Process a single vendor .mat file and return a TQM summary dict."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        adc, meta = load_oif_mat(filepath, Rs=rx.Rs)
        for warning in w:
            print(f"  [WARNING] {warning.message}")

    print(f"  Fs = {meta['Fs']/1e9:.1f} GSa/s   "
          f"Fc = {meta['Fc']/1e12:.4f} THz   "
          f"N = {adc['n_samples']} samples")
    print(f"  InputRange: ch1={meta['InputRange1']:.3f} V  "
          f"ch2={meta['InputRange2']:.3f} V   "
          f"Captured: {meta['TimeString']}")

    results = rx.run(adc, tx=None)

    # Save plots
    vendor_dir = plot_dir / label
    rx.plot_all(results, save_dir=str(vendor_dir))

    ber = results['ber']
    fec = results['fec']
    cfo = results['cfo']
    cpr = results['cpr']

    # ETCC correction (subtract OMA noise floor)
    etcc_X = etcc_Y = None
    if noise_floor is not None:
        etcc_X = etcc_correct_evm(ber['evm_X'], noise_floor)
        etcc_Y = etcc_correct_evm(ber['evm_Y'], noise_floor)
        evm_tx_X = etcc_X['evm_corrected_pct']
        evm_tx_Y = etcc_Y['evm_corrected_pct']
        snr_tx   = (etcc_X['snr_corrected_dB'] + etcc_Y['snr_corrected_dB']) / 2
        valid    = etcc_X['correction_valid'] and etcc_Y['correction_valid']
        print(f"\n  ETCC-corrected TQM (Tx-only):")
        print(f"    EVM_X = {evm_tx_X:.3f}%  "
              f"EVM_Y = {evm_tx_Y:.3f}%  "
              f"SNR_tx = {snr_tx:.2f} dB"
              + ("" if valid else "  [!correction near noise floor]"))
    else:
        evm_tx_X = ber['evm_X']
        evm_tx_Y = ber['evm_Y']
        snr_tx   = ber['snr_avg_dB']

    summary = {
        'label':            label,
        'n_samples':        adc['n_samples'],
        'Fs_GSa':           meta['Fs'] / 1e9,
        'Fc_THz':           meta['Fc'] / 1e12,
        'InputRange1_V':    meta['InputRange1'],
        'InputRange2_V':    meta['InputRange2'],
        'overload_ch1':     meta['DataOverload1'],
        'overload_ch2':     meta['DataOverload2'],
        # DSP measurements (raw, includes OMA noise)
        'cfo_MHz':          cfo['cfo_est'] / 1e6,
        'iq_angle_X_deg':   results['iq']['angle_X_deg'],
        'iq_angle_Y_deg':   results['iq']['angle_Y_deg'],
        'pn_mrad_X':        cpr['pn_std_X_mrad'],
        'pn_mrad_Y':        cpr['pn_std_Y_mrad'],
        'evm_raw_X_pct':    ber['evm_X'],
        'evm_raw_Y_pct':    ber['evm_Y'],
        'snr_raw_avg_dB':   ber['snr_avg_dB'],
        'pre_ber_raw':      ber['ber_comb'],
        # ETCC-corrected TQM (Tx-only)
        'evm_tx_X_pct':     evm_tx_X,
        'evm_tx_Y_pct':     evm_tx_Y,
        'snr_tx_avg_dB':    snr_tx,
        'etcc_applied':     noise_floor is not None,
        # FEC
        'post_ber_hd7':     fec['fec_results'][0]['post_ber'],
        'post_ber_sd20':    fec['fec_results'][1]['post_ber'],
    }
    return summary


def print_table(summaries: list, noise_floor: dict):
    """Print a formatted TQM comparison table."""
    etcc = noise_floor is not None
    nf_str = (f"  OMA noise floor: EVM={noise_floor['evm_pct']:.3f}%  "
              f"SNR={noise_floor['snr_dB']:.2f} dB" if etcc else
              "  ETCC: not applied (no noise capture found)")

    print(f"\n{'='*100}")
    print("  OIF 800ZR  –  Tx Quality Metric (TQM) Comparison")
    print(f"  Setup: DP-16QAM  Rs=118.2 GBd  Fc=193.775 THz  OSC=256 GSa/s")
    print(nf_str)
    print(f"{'='*100}")

    hdr = (f"  {'Vendor':<28}  {'CFO':>8}  "
           f"{'EVM-X(tx)':>10}  {'EVM-Y(tx)':>10}  "
           f"{'SNR(tx)':>9}  {'Pre-BER':>10}  {'Post-BER SD20':>14}")
    print(hdr)
    print("  " + "-" * 96)
    for s in summaries:
        ovl = "*" if (s['overload_ch1'] or s['overload_ch2']) else " "
        print(
            f"  {s['label']:<27}{ovl}  "
            f"{s['cfo_MHz']:>+7.1f}M  "
            f"{s['evm_tx_X_pct']:>9.3f}%  "
            f"{s['evm_tx_Y_pct']:>9.3f}%  "
            f"{s['snr_tx_avg_dB']:>8.2f}dB  "
            f"{s['pre_ber_raw']:>10.3e}  "
            f"{s['post_ber_sd20']:>14.4e}"
        )
    print("  " + "-" * 96)
    if any(s['overload_ch1'] or s['overload_ch2'] for s in summaries):
        print("  * ADC overload/clipping detected")
    if etcc:
        print(f"  EVM(tx) = ETCC-corrected (OMA noise subtracted per 802.3dj Cl.185A)")
    else:
        print(f"  EVM(tx) = raw measured EVM (no ETCC – noise capture not found)")


def save_csv(summaries: list, out_path: str):
    if not summaries:
        return
    fields = list(summaries[0].keys())
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summaries)
    print(f"\n  CSV saved to: {out_path}")


def main():
    base = Path(RECORDINGS_DIR)
    if not base.exists():
        print(f"ERROR: directory not found:\n  {base}")
        sys.exit(1)

    # Discover vendor files (skip noise capture – handled separately)
    vendor_files = sorted(
        (p.stem, str(p)) for p in base.glob("Vendor_*.mat")
    )
    if not vendor_files:
        print(f"No Vendor_*.mat files found in {base}")
        sys.exit(1)

    print(f"OIF 800ZR TQM  –  {len(vendor_files)} vendor file(s) found:")
    for lbl, fp in vendor_files:
        print(f"  {lbl:<30}  {fp}")

    # Build DSP receiver
    rx = DSPReceiver(
        Rs=Rs, Fs=256e9, M=M,
        D_ps_nm_km=D_ps_nm_km, L_km=L_km,
        Ntaps=Ntaps, mu=mu,
        cma_pre=cma_pre, n_train=n_train,
        N_filter=N_filter,
        verbose=True,
    )

    # Load OMA noise floor (ETCC)
    noise_floor = load_noise_floor(base, rx)

    # Process each vendor
    plot_dir = base / "dsp_plots"
    summaries, failed = [], []
    for label, filepath in vendor_files:
        try:
            s = run_one(label, filepath, rx, plot_dir, noise_floor)
            summaries.append(s)
        except Exception as e:
            import traceback
            print(f"  [ERROR] {label}: {e}")
            traceback.print_exc()
            failed.append((label, str(e)))

    if summaries:
        print_table(summaries, noise_floor)
        if SAVE_CSV:
            save_csv(summaries, str(base / "dsp_summary.csv"))

    if failed:
        print(f"\n  {len(failed)} file(s) failed:")
        for lbl, err in failed:
            print(f"    {lbl}: {err}")

    print(f"\nPlots saved under: {plot_dir}/")


if __name__ == '__main__':
    main()
