"""
coherent_dsp_rx
===============
Python library for coherent DSP receiver signal processing.

Ported from Robochameleon MATLAB framework.
Supports dual-polarisation QAM-16 lab-captured ADC raw data.

Typical usage
-------------
>>> from coherent_dsp_rx import DSPReceiver
>>> rx = DSPReceiver(Rs=32e9, Fs=80e9, M=16)
>>> results = rx.run(adc_data)          # dict with per-stage outputs
>>> rx.plot_all(results)

Stages
------
1.  data_loader     – load raw ADC .mat / .csv / .bin files
2.  dc_remove       – subtract mean per channel
3.  iq_compensate   – Gram-Schmidt IQ orthogonalisation
4.  resample        – rational resample to 2 Sa/sym
5.  cd_compensate   – bulk chromatic dispersion compensation
6.  equalizer       – 2×2 CMA→MMA butterfly MIMO equaliser
7.  cfo             – 4th-power FFT carrier frequency offset estimation
8.  cpr             – Viterbi-Viterbi CPR with QAM-16 bias correction
9.  metrics         – BER, EVM, SNR, Q-factor
10. fec             – SD-FEC threshold model (HD/SD, multiple overheads)
"""

from .pipeline import DSPReceiver
from .constellation import qam_constellation
from . import stages, metrics, plotting, data_loader

__version__ = "1.0.0"
__all__ = ["DSPReceiver", "qam_constellation", "stages", "metrics", "plotting", "data_loader"]
