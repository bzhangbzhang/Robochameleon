"""
constellation.py
================
Gray-coded M-QAM constellation generation and bit ↔ symbol mapping.

Supports any square QAM order (M = 4, 16, 64, 256).

Functions
---------
qam_constellation(M)
    Returns (const, bit_labels) for Gray-coded square M-QAM.

bits_to_symbols(bits, const, m)
    Map a bit stream to complex symbols using the constellation.

symbols_to_bits(sym_indices, bit_labels)
    Map decided symbol indices back to a bit stream.
"""

import numpy as np


def _gray(n: int) -> int:
    """Convert integer n to its Gray code."""
    return n ^ (n >> 1)


def qam_constellation(M: int = 16):
    """Gray-coded square M-QAM constellation, normalised to unit average power.

    Parameters
    ----------
    M : int
        Constellation order (must be a perfect square: 4, 16, 64, 256, …).

    Returns
    -------
    const : ndarray, shape (M,), complex
        Normalised constellation points.
    bit_labels : ndarray, shape (M, m), uint8
        Bit label for each constellation point (MSB first).
        m = log2(M) bits per symbol.

    Notes
    -----
    The Gray code mapping is applied independently to the I and Q axes.
    For M=16: m=4 bits/symbol, 2 bits per axis.
    """
    K = int(np.sqrt(M))
    if K * K != M:
        raise ValueError(f"M must be a perfect square (got M={M})")
    m = int(np.log2(M))
    m_axis = m // 2  # bits per axis

    levels = np.array(range(K), dtype=float) * 2 - (K - 1)  # [-K+1, …, K-1] odd integers

    # Build Gray-to-level index mapping
    gray_order = [_gray(i) for i in range(K)]
    level_map = np.zeros(K, dtype=int)
    for i, g in enumerate(gray_order):
        level_map[g] = i

    const = []
    bit_labels = []
    for gi in range(K):
        for gq in range(K):
            ri = level_map[gi]
            rq = level_map[gq]
            point = complex(levels[ri], levels[rq])
            # Build bit label: I-axis bits (MSB) then Q-axis bits
            i_bits = [(gi >> (m_axis - 1 - b)) & 1 for b in range(m_axis)]
            q_bits = [(gq >> (m_axis - 1 - b)) & 1 for b in range(m_axis)]
            const.append(point)
            bit_labels.append(i_bits + q_bits)

    const = np.array(const, dtype=complex)
    const /= np.sqrt(np.mean(np.abs(const) ** 2))   # unit average power

    bit_labels = np.array(bit_labels, dtype=np.uint8)   # (M, m)
    return const, bit_labels


def bits_to_symbols(bits: np.ndarray, const: np.ndarray, m: int):
    """Map a bit stream to complex QAM symbols.

    Parameters
    ----------
    bits : 1-D uint8 array, length N*m
    const : (M,) complex constellation
    m : int, bits per symbol = log2(M)

    Returns
    -------
    symbols : (N,) complex
    bits_used : 1-D uint8, trimmed to N*m elements
    """
    nb = len(bits) // m * m
    mat = bits[:nb].reshape(-1, m).astype(np.uint8)
    # packbits fills the HIGH nibble for m < 8 → right-shift to get the index
    packed = np.packbits(mat, axis=1, bitorder='big').flatten()
    idx = (packed >> (8 - m)) % len(const)
    return const[idx], bits[:nb]


def symbols_to_bits(sym_indices: np.ndarray, bit_labels: np.ndarray) -> np.ndarray:
    """Convert decided symbol indices to a bit stream.

    Parameters
    ----------
    sym_indices : (N,) int  – indices into the constellation
    bit_labels  : (M, m) uint8

    Returns
    -------
    bits : (N*m,) uint8
    """
    return bit_labels[sym_indices].flatten()
