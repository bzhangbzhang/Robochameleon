"""
run_lab_file.py
===============
Process a real lab-captured ADC .mat file through the DSP pipeline.

Edit the CONFIGURATION section below, then run:
    python run_lab_file.py

Supported file formats:  .mat  .csv  .bin  .npy  .npz
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from coherent_dsp_rx import DSPReceiver

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION  –  edit these values to match your measurement setup
# ═══════════════════════════════════════════════════════════════════════

LAB_FILE    = "/path/to/your/capture.mat"   # ← change this
VAR_NAMES   = {                              # variable names in the file
    'XI': 'ch1', 'XQ': 'ch2',
    'YI': 'ch3', 'YQ': 'ch4',
}

Rs          = 32e9          # symbol rate [Baud]
Fs          = 80e9          # ADC sample rate [Hz]
M           = 16            # constellation order

D_ps_nm_km  = -17.0         # fibre dispersion [ps/nm/km]
L_km        = 80.0          # fibre length [km]  (0 = back-to-back)

MAX_SAMPLES = None          # truncate to N samples  (None = all)
SAVE_DIR    = "./lab_plots"

# ═══════════════════════════════════════════════════════════════════════

def main():
    from coherent_dsp_rx.data_loader import load_adc_data

    print(f"Loading: {LAB_FILE}")
    adc = load_adc_data(
        LAB_FILE,
        Fs=Fs, Rs=Rs,
        var_names=VAR_NAMES,
        max_samples=MAX_SAMPLES,
    )
    print(f"  {adc['n_samples']} samples/channel  "
          f"Fs={adc['Fs']/1e9:.1f} GHz  Rs={adc['Rs']/1e9:.1f} GBd")

    rx = DSPReceiver(
        Rs=Rs, Fs=Fs, M=M,
        D_ps_nm_km=D_ps_nm_km, L_km=L_km,
        verbose=True,
    )

    # No Tx bits available for lab data → BER counter is skipped,
    # but EVM / SNR / FEC model still run.
    results = rx.run(adc, tx=None)

    rx.plot_all(results, save_dir=SAVE_DIR)
    print(f"\nPlots saved to {SAVE_DIR}")
    print(f"Combined pre-FEC BER (EVM-based): "
          f"{results['ber']['ber_comb']:.3e}")


if __name__ == '__main__':
    main()
