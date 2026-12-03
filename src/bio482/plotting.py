"""Matplotlib helpers mirroring the MATLAB figure conventions used throughout
the MiniProject scripts: outward tick marks, dual eps+jpg export, and the
mean +/- SEM FFT plot from ``Function_Plot_Mean_FFT.m``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .signal_utils import sem_population

# Cell-class color scheme reused across every figure script.
CELL_TYPE_COLORS = {
    "EXC": (0, 0, 0),
    "PV": (1, 0, 0),
    "VIP": (0, 0, 1),
    "SST": (1, 0.5, 0),
}
CELL_TYPES = ["EXC", "PV", "VIP", "SST"]


def apply_style():
    """Outward tick marks + sane defaults, applied once at script start."""
    matplotlib.rcParams.update(
        {
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 9,
        }
    )


def save_figure(fig, path_no_ext: str | Path):
    """Save a figure as both .eps and .jpg, matching the MATLAB
    ``print('-painters', '-depsc', ...)`` / ``print('-painters', '-djpeg', ...)`` pair.
    """
    path_no_ext = Path(path_no_ext)
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_no_ext.with_suffix(".eps"))
    fig.savefig(path_no_ext.with_suffix(".jpg"), dpi=200)


def plot_mean_fft(ax, fft_matrix: np.ndarray, sr: float, color, label=None):
    """Plot mean +/- SEM FFT amplitude spectrum on a semi-log x-axis.

    Direct translation of ``Function_Plot_Mean_FFT.m``. ``fft_matrix`` has
    one row per cell/observation and one column per frequency bin.
    Returns (freq, mean, sem).
    """
    fft_mean = np.mean(fft_matrix, axis=0)
    fft_sem = sem_population(fft_matrix, axis=0)

    n_freq = fft_matrix.shape[1]
    nfft = (n_freq - 1) * 2
    freq = sr * np.arange(0, nfft // 2 + 1) / nfft

    ax.semilogx(freq, fft_mean, color=color, linewidth=2, label=label)
    ax.semilogx(freq, fft_mean + fft_sem, color=color, linewidth=0.5)
    ax.semilogx(freq, fft_mean - fft_sem, color=color, linewidth=0.5)
    return freq, fft_mean, fft_sem


def jittered_x(n: int, center: float, spread: float = 1 / 3, rng=None) -> np.ndarray:
    """Reproduce the MATLAB pattern ``center - rand(n,1)/3`` used to jitter
    scatter points for the per-cell dot plots.
    """
    rng = rng or np.random.default_rng()
    return center - rng.random(n) * spread
