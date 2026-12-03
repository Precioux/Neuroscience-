"""Small numerical helpers used to reproduce MATLAB-specific behaviour exactly.

MATLAB and numpy disagree on a couple of defaults that matter for this project:

* ``std(x)`` in MATLAB normalizes by N-1 (sample std); ``std(x, 1)`` normalizes
  by N (population std). numpy's default is population std (``ddof=0``).
* ``hanning(N)`` in MATLAB is the *periodic-excluded* Hann window
  (``0.5*(1-cos(2*pi*n/(N+1)))``), which differs from ``scipy``'s ``hann``.
* ``smooth(x, span)`` in MATLAB is a centered moving average with a shrinking
  window at the edges, and forces an even span to the next odd number.

These helpers give exact Python equivalents so the rest of the codebase reads
like a direct translation of the original ``.m`` files.
"""

from __future__ import annotations

import numpy as np


def std_matlab(x: np.ndarray, axis=None, population: bool = False) -> np.ndarray:
    """MATLAB-compatible standard deviation.

    ``population=False`` matches MATLAB's ``std(x)`` (normalize by N-1).
    ``population=True`` matches MATLAB's ``std(x, 1)`` (normalize by N).

    MATLAB defines the (N-1)-normalized std of a single observation as 0
    (rather than numpy's NaN from a 0/0 division), so that convention is
    replicated here.
    """
    x = np.asarray(x, dtype=float)
    if not population and (x.shape[axis] if axis is not None else x.size) <= 1:
        shape = () if axis is None else tuple(n for i, n in enumerate(x.shape) if i != axis)
        return np.zeros(shape) if shape else 0.0
    ddof = 0 if population else 1
    return np.std(x, axis=axis, ddof=ddof)


def nanstd_matlab(x: np.ndarray, axis=None, population: bool = False) -> np.ndarray:
    """MATLAB-compatible standard deviation ignoring NaNs (``std(x, 'omitnan')``)."""
    ddof = 0 if population else 1
    return np.nanstd(x, axis=axis, ddof=ddof)


def sem_population(x: np.ndarray, axis=0) -> np.ndarray:
    """Standard error using a population (ddof=0) std, matching e.g.
    ``std(FFT_Matrix,1)/sqrt(size(FFT_Matrix,1))`` used throughout the
    MATLAB figure scripts.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[axis]
    return std_matlab(x, axis=axis, population=True) / np.sqrt(n)


def matlab_hanning(n: int) -> np.ndarray:
    """Equivalent of MATLAB's ``hanning(n)`` (endpoints are NOT zero).

    Note this is *not* the same as ``scipy.signal.windows.hann`` (which
    matches MATLAB's ``hann``, not ``hanning``).
    """
    k = np.arange(1, n + 1)
    return 0.5 * (1 - np.cos(2 * np.pi * k / (n + 1)))


def next_pow2(n: int) -> int:
    """Equivalent of MATLAB's ``nextpow2``."""
    if n <= 1:
        return 0
    return int(np.ceil(np.log2(n)))


def smooth_moving_average(x: np.ndarray, span: float) -> np.ndarray:
    """Equivalent of MATLAB's default ``smooth(x, span)`` (moving average).

    Span is rounded to the nearest odd integer (MATLAB bumps an even span up
    by one), and the window shrinks symmetrically near the edges so that
    every output sample is still a centered average.
    """
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n == 0:
        return x.copy()

    span = int(round(span))
    span = max(span, 1)
    if span % 2 == 0:
        span += 1
    span = min(span, n if n % 2 == 1 else n - 1)
    span = max(span, 1)

    half = (span - 1) // 2
    csum = np.concatenate(([0.0], np.cumsum(x)))

    out = np.empty(n, dtype=float)
    idx = np.arange(n)
    k = np.minimum(half, np.minimum(idx, n - 1 - idx))
    lo = idx - k
    hi = idx + k + 1
    out = (csum[hi] - csum[lo]) / (hi - lo)
    return out
