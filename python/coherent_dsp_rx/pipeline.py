"""
pipeline.py
===========
DSPReceiver – the top-level pipeline class.

Chains all 10 DSP stages in order and returns a structured results dict
suitable for plotting, archiving or further analysis.

Usage
-----
    from coherent_dsp_rx import DSPReceiver

    # From a lab .mat file:
    rx = DSPReceiver(Rs=32e9, Fs=80e9, M=16)
    results = rx.run_from_file("capture.mat",
                               D_ps_nm_km=-17, L_km=80)
    rx.plot_all(results, save_dir="./plots")

    # From a pre-loaded numpy dict (or synthetic data):
    results = rx.run(adc_data, tx_data=tx)  # tx_data optional

    # Access individual stage outputs:
    print(results['ber']['ber_comb'])
    print(results['fec']['fec_results'])
"""

import numpy as np
import time

from .constellation import qam_constellation
from .stages.dc_remove import dc_remove
from .stages.iq_compensate import iq_compensate
from .stages.resample import resample
from .stages.cd_compensate import cd_compensate
from .stages.equalizer import butterfly_equalizer
from .stages.cfo import estimate_cfo, compensate_cfo
from .stages.cpr import vv_cpr, coarse_phase_correct, resolve_pi2_ambiguity
from .metrics import count_ber, compute_evm, fec_performance, nearest_neighbor
from . import plotting as _plt


class DSPReceiver:
    """Full coherent DSP Rx pipeline for dual-polarisation M-QAM.

    Parameters
    ----------
    Rs  : float  –  symbol rate [Baud]
    Fs  : float  –  ADC sample rate [Hz]
    M   : int    –  QAM order (default 16)
    D_ps_nm_km : float  –  fibre dispersion coeff [ps/nm/km]
    L_km       : float  –  fibre length [km]
    Ntaps      : int    –  equaliser tap count
    mu         : float  –  equaliser step size
    cma_pre    : int    –  CMA pre-convergence symbols
    N_filter   : int    –  V-V CPR half-window length [symbols]
    cfo_search_hz : float  –  CFO search range [Hz]
    verbose    : bool
    """

    def __init__(
        self,
        Rs: float = 32e9,
        Fs: float = 64e9,
        M: int = 16,
        D_ps_nm_km: float = -17.0,
        L_km: float = 0.0,
        Ntaps: int = 11,
        mu: float = 5e-4,
        cma_pre: int = 2000,
        n_train: int = 10000,
        n_iter: int = 2,
        N_filter: int = 40,
        cfo_Nfft: int = 2 ** 20,
        cfo_search_hz: float = None,
        verbose: bool = True,
    ):
        self.Rs = Rs
        self.Fs = Fs
        self.M = M
        self.m = int(np.log2(M))
        self.D_ps_nm_km = D_ps_nm_km
        self.L_km = L_km
        self.Ntaps = Ntaps
        self.mu = mu
        self.cma_pre = cma_pre
        self.n_train = n_train
        self.n_iter = n_iter
        self.N_filter = N_filter
        self.cfo_Nfft = cfo_Nfft
        self.cfo_search_hz = cfo_search_hz or Rs / 8
        self.verbose = verbose

        self.const, self.bit_labels = qam_constellation(M)

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, adc: dict, tx: dict = None) -> dict:
        """Run the full 10-stage DSP pipeline.

        Parameters
        ----------
        adc : dict  –  {'XI','XQ','YI','YQ','Fs','Rs','Fc','n_samples'}
                        (as returned by data_loader.load_adc_data)
        tx  : dict or None  –  {'bits_X','bits_Y','const','bit_labels', …}
                        If None, phase ambiguity resolution is skipped.

        Returns
        -------
        results : dict  –  per-stage output dicts keyed by stage name
        """
        results = {}
        t_total = time.time()

        XI = adc['XI']; XQ = adc['XQ']
        YI = adc['YI']; YQ = adc['YQ']
        Fs_adc = adc.get('Fs', self.Fs)

        # ── Stage 2: DC removal ───────────────────────────────────────────────
        self._log("STAGE 2 – DC removal")
        XI2, XQ2, YI2, YQ2, dc_res = dc_remove(XI, XQ, YI, YQ)

        # ── Stage 3: IQ imbalance compensation ───────────────────────────────
        self._log("STAGE 3 – IQ imbalance compensation (Gram-Schmidt)")
        XI3, XQ3, rho_X = iq_compensate(XI2, XQ2)
        YI3, YQ3, rho_Y = iq_compensate(YI2, YQ2)
        Ex3 = XI3 + 1j * XQ3
        Ey3 = YI3 + 1j * YQ3
        angle_X = float(np.arcsin(np.clip(rho_X, -1, 1)) * 180 / np.pi)
        angle_Y = float(np.arcsin(np.clip(rho_Y, -1, 1)) * 180 / np.pi)
        self._log(f"  rho_X={rho_X:.4f} ({angle_X:.2f}°)  "
                  f"rho_Y={rho_Y:.4f} ({angle_Y:.2f}°)")
        results['iq'] = {
            'XI_raw': XI2, 'XQ_raw': XQ2, 'YI_raw': YI2, 'YQ_raw': YQ2,
            'Ex_iq': Ex3, 'Ey_iq': Ey3,
            'rho_X': rho_X, 'rho_Y': rho_Y,
            'angle_X_deg': angle_X, 'angle_Y_deg': angle_Y,
        }

        # ── Stage 4: Resample to 2 Sa/sym ────────────────────────────────────
        self._log("STAGE 4 – Resample to 2 Sa/sym")
        Ex4, Ey4, Fs4, ratio = resample(Ex3, Ey3, Fs_adc, self.Rs)
        Nss = int(round(Fs4 / self.Rs))
        self._log(f"  {Fs_adc/1e9:.1f} GHz → {Fs4/1e9:.1f} GHz  "
                  f"(ratio {ratio[0]}/{ratio[1]}, Nss={Nss})")

        # ── Stage 5: CD compensation ──────────────────────────────────────────
        self._log("STAGE 5 – CD compensation")
        Ex5 = cd_compensate(Ex4, self.D_ps_nm_km, self.L_km, Fs4)
        Ey5 = cd_compensate(Ey4, self.D_ps_nm_km, self.L_km, Fs4)
        self._log(f"  D×L = {self.D_ps_nm_km*self.L_km:.1f} ps/nm")

        # Normalise power before equaliser
        def _norm(E):
            return E / np.sqrt(np.mean(np.abs(E) ** 2))
        Ex5 = _norm(Ex5); Ey5 = _norm(Ey5)

        # ── Stage 6: CMA→MMA equaliser ────────────────────────────────────────
        self._log("STAGE 6 – 2×2 CMA→MMA equaliser")
        Ex6, Ey6, taps, mse_log = butterfly_equalizer(
            Ex5, Ey5, self.const, Nss=Nss,
            Ntaps=self.Ntaps, mu=self.mu,
            cma_pre=self.cma_pre, n_train=self.n_train, n_iter=self.n_iter,
        )
        self._log(f"  Output: {len(Ex6)} symbols  "
                  f"MSE_X={np.mean(mse_log[:,0]):.4f}  "
                  f"MSE_Y={np.mean(mse_log[:,1]):.4f}")
        results['eq'] = {
            'Ex_eq': Ex6, 'Ey_eq': Ey6,
            'taps': taps, 'mse_log': mse_log, 'cma_pre': self.cma_pre,
        }

        # ── Stage 7: CFO estimation & compensation ────────────────────────────
        self._log("STAGE 7 – CFO estimation (4th-power FFT)")
        cfo_est, cfo_diag = estimate_cfo(
            Ex6, Ey6, self.Rs, self.cfo_Nfft, self.cfo_search_hz)
        Ex7, Ey7 = compensate_cfo(Ex6, Ey6, cfo_est, self.Rs)
        self._log(f"  CFO = {cfo_est/1e6:.3f} MHz  "
                  f"(X={cfo_diag['cfo_X']/1e6:.3f}  Y={cfo_diag['cfo_Y']/1e6:.3f})")
        results['cfo'] = {**cfo_diag, 'cfo_est': cfo_est,
                          'Ex_cfo': Ex7, 'Ey_cfo': Ey7}

        # ── Stage 8: Carrier phase recovery ──────────────────────────────────
        self._log("STAGE 8 – V-V CPR + coarse phase correction")
        # Normalise to constellation power
        def _norm_to_const(E):
            return E / np.sqrt(np.mean(np.abs(E) ** 2)) * np.sqrt(
                np.mean(np.abs(self.const) ** 2))
        Ex7n = _norm_to_const(Ex7); Ey7n = _norm_to_const(Ey7)

        Ex8r, phi_X, bias = vv_cpr(Ex7n, self.const, self.N_filter)
        Ey8r, phi_Y, _    = vv_cpr(Ey7n, self.const, self.N_filter)
        Ex8, theta_X = coarse_phase_correct(Ex8r, self.const)
        Ey8, theta_Y = coarse_phase_correct(Ey8r, self.const)

        skip = self.N_filter + 10
        pn_std_X = float(np.std(np.diff(phi_X[skip:])) * 1e3)
        pn_std_Y = float(np.std(np.diff(phi_Y[skip:])) * 1e3)
        self._log(f"  V-V bias={bias*180/np.pi:.2f}°  "
                  f"PN std X={pn_std_X:.2f} mrad  Y={pn_std_Y:.2f} mrad  "
                  f"θ_eq X={theta_X*180/np.pi:.2f}°  Y={theta_Y*180/np.pi:.2f}°")
        results['cpr'] = {
            'Ex_cpr': Ex8, 'Ey_cpr': Ey8,
            'phi_X': phi_X, 'phi_Y': phi_Y,
            'bias_deg': float(bias * 180 / np.pi),
            'pn_std_X_mrad': pn_std_X, 'pn_std_Y_mrad': pn_std_Y,
            'theta_X_deg': float(theta_X * 180 / np.pi),
            'theta_Y_deg': float(theta_Y * 180 / np.pi),
            'const': self.const, 'skip': skip,
        }

        # ── Stage 9: BER / EVM ────────────────────────────────────────────────
        self._log("STAGE 9 – BER / EVM")
        # Normalise
        def _norm_c(E):
            return E * np.sqrt(np.mean(np.abs(self.const) ** 2) /
                               np.mean(np.abs(E) ** 2))
        Ex9 = _norm_c(Ex8); Ey9 = _norm_c(Ey8)

        # Resolve π/2 ambiguity if Tx bits available
        k_X = k_Y = 0
        amb_ber_X = amb_ber_Y = float('nan')
        if tx is not None:
            Ex9, k_X, amb_ber_X = resolve_pi2_ambiguity(
                Ex9, self.const, tx['bits_X'], self.bit_labels, self.m)
            Ey9, k_Y, amb_ber_Y = resolve_pi2_ambiguity(
                Ey9, self.const, tx['bits_Y'], self.bit_labels, self.m)
            self._log(f"  Ambiguity: X rot={k_X*90}° (probe BER={amb_ber_X:.3f})  "
                      f"Y rot={k_Y*90}° (probe BER={amb_ber_Y:.3f})")

        ber_X = ber_Y = float('nan')
        err_X = err_Y = 0
        nb_X = nb_Y = 0
        off_X = off_Y = 0
        if tx is not None:
            ber_X, err_X, nb_X, off_X = count_ber(
                Ex9, self.const, tx['bits_X'], self.bit_labels, self.m)
            ber_Y, err_Y, nb_Y, off_Y = count_ber(
                Ey9, self.const, tx['bits_Y'], self.bit_labels, self.m)
        ber_comb = (err_X + err_Y) / max(nb_X + nb_Y, 1)

        evm_X, snr_X, q_X = compute_evm(Ex9, self.const, self.M)
        evm_Y, snr_Y, q_Y = compute_evm(Ey9, self.const, self.M)
        snr_avg = (10 ** (snr_X / 10) + 10 ** (snr_Y / 10)) / 2
        snr_avg_dB = float(10 * np.log10(snr_avg))

        self._log(f"  X: BER={ber_X:.3e}  EVM={evm_X:.2f}%  SNR={snr_X:.2f} dB")
        self._log(f"  Y: BER={ber_Y:.3e}  EVM={evm_Y:.2f}%  SNR={snr_Y:.2f} dB")
        self._log(f"  Combined BER = {ber_comb:.3e}")

        results['ber'] = {
            'Ex_final': Ex9, 'Ey_final': Ey9, 'const': self.const,
            'ber_X': ber_X, 'ber_Y': ber_Y, 'ber_comb': ber_comb,
            'evm_X': evm_X, 'evm_Y': evm_Y,
            'snr_X': snr_X, 'snr_Y': snr_Y,
            'q_X': q_X, 'q_Y': q_Y,
            'snr_avg_dB': snr_avg_dB,
            'offset_X': off_X, 'offset_Y': off_Y,
        }

        # ── Stage 10: SD-FEC model ────────────────────────────────────────────
        self._log("STAGE 10 – SD-FEC performance")
        fec_res = fec_performance(ber_comb, snr_avg_dB, self.M)
        for r in fec_res:
            self._log(f"  {r['name']:<22} post-BER={r['post_ber']:.3e}  "
                      f"gain={r['coding_gain_dB']:.2f} dB")
        results['fec'] = {
            'fec_results': fec_res,
            'ber_pre': ber_comb,
            'snr_meas_dB': snr_avg_dB,
            'M': self.M,
        }

        elapsed = time.time() - t_total
        self._log(f"\n  ✓ Pipeline complete in {elapsed:.2f}s")
        results['meta'] = {
            'Rs': self.Rs, 'M': self.M, 'n_symbols': len(Ex9),
            'elapsed_s': elapsed,
        }
        return results

    # ── Convenience wrappers ──────────────────────────────────────────────────

    def run_from_file(self, filepath: str, **kwargs) -> dict:
        """Load ADC data from file and run the pipeline.

        Extra kwargs are forwarded to data_loader.load_adc_data().
        """
        from .data_loader import load_adc_data
        adc = load_adc_data(filepath, Fs=self.Fs, Rs=self.Rs, **kwargs)
        return self.run(adc)

    def run_synthetic(self, **kwargs) -> dict:
        """Generate synthetic DP-QAM16 data and run the pipeline.

        Extra kwargs are forwarded to data_loader.generate_synthetic_adc().
        Returns results (with BER counting using the known Tx bits).
        """
        from .data_loader import generate_synthetic_adc
        adc, tx = generate_synthetic_adc(Rs=self.Rs, Fs=self.Fs, M=self.M,
                                         **kwargs)
        return self.run(adc, tx=tx)

    def plot_all(self, results: dict, save_dir: str = './dsp_plots') -> list:
        """Save all 6 stage plots to save_dir."""
        import matplotlib
        matplotlib.use('Agg')
        return _plt.plot_all(results, save_dir=save_dir)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _log(self, msg: str):
        if self.verbose:
            print(msg)
