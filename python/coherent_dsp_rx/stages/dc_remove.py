"""
dc_remove.py  –  Stage 2
========================
Remove DC offset from raw ADC channels by subtracting the sample mean.

Function
--------
dc_remove(XI, XQ, YI, YQ) -> (XI, XQ, YI, YQ)
"""

import numpy as np


def dc_remove(XI: np.ndarray, XQ: np.ndarray,
              YI: np.ndarray, YQ: np.ndarray):
    """Subtract the sample mean from each of the four ADC channels.

    Parameters
    ----------
    XI, XQ, YI, YQ : 1-D float arrays  –  raw ADC channel samples

    Returns
    -------
    XI, XQ, YI, YQ : 1-D float arrays  –  DC-removed channels
    residuals : dict  –  {'XI': |mean_after|, 'XQ': …, 'YI': …, 'YQ': …}
    """
    out = {}
    residuals = {}
    for name, ch in (('XI', XI), ('XQ', XQ), ('YI', YI), ('YQ', YQ)):
        c = ch - np.mean(ch)
        out[name] = c
        residuals[name] = float(abs(np.mean(c)))
    return out['XI'], out['XQ'], out['YI'], out['YQ'], residuals
