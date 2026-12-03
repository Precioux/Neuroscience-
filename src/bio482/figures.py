"""Shared figure/table-building blocks reused across the three MiniProject
parts: the per-cell-class scatter+errorbar(+stats) comparison plot used
throughout Part 1, and the event-triggered grand-averaging + pre/post
change-comparison plots used throughout Parts 2 and 3.

Pulling these out of the individual ``partN_figures_tables.py`` scripts
avoids the duplication that existed between the (near-identical) Part 2 and
Part 3 MATLAB scripts, and lets notebooks import the same tested code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .analysis_utils import psth
from .plotting import CELL_TYPE_COLORS, CELL_TYPES, jittered_x, save_figure
from .stats_utils import kruskal_wallis_posthoc, print_pairwise, signed_rank_test

RNG = np.random.default_rng(0)


def compare_across_cell_classes(
    plt,
    result: dict[str, pd.DataFrame],
    field: str,
    ylabel: str,
    ylim: tuple[float, float],
    title: str,
    save_path=None,
    scale: float = 1.0,
    transform=None,
):
    """Scatter + mean/SD errorbar of ``field`` across the 4 cell classes,
    plus a Kruskal-Wallis test with Dunn's post-hoc pairwise comparisons.

    Mirrors the repeated "Compare mean X across cells" blocks in
    ``MiniProject_part1_Figures_Tables.m``. Pass the ``matplotlib.pyplot``
    module in (rather than importing it here) so this works identically from
    a script or a notebook. Returns ``(values, means, sds, fig)``.
    """
    values = {}
    fig, ax = plt.subplots()
    for i, cell_type in enumerate(CELL_TYPES):
        v = result[cell_type][field].to_numpy(dtype=float) * scale
        if transform is not None:
            v = transform(v)
        values[cell_type] = v
        x = jittered_x(len(v), i + 1, rng=RNG)
        ax.plot(x, v, "o", color=CELL_TYPE_COLORS[cell_type], markerfacecolor="none")

    means = [np.nanmean(values[c]) for c in CELL_TYPES]
    sds = [np.nanstd(values[c], ddof=1) for c in CELL_TYPES]
    ax.errorbar(np.arange(1, 5) + 0.2, means, yerr=sds, fmt="o", color="black", markersize=8, capsize=3)

    ax.tick_params(direction="out")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(CELL_TYPES)
    ax.set_xlim(0.5, 5)
    ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_xlabel("Cell Class")
    ax.set_ylabel(ylabel)

    if save_path is not None:
        print("Saving Figure")
        save_figure(fig, save_path)
        print("DONE")

    kw_p, pairwise = kruskal_wallis_posthoc(values)
    print(f"Compare {title.lower()} between cell types")
    print_pairwise("", pairwise, CELL_TYPES)

    return values, means, sds, fig


def _valid_cells(df: pd.DataFrame, trace_col: str) -> pd.DataFrame:
    mask = df[trace_col].apply(lambda v: not (isinstance(v, float) and np.isnan(v)))
    return df[mask]


def grand_average_trace(
    df: pd.DataFrame, trace_col: str, sr_col: str, baseline_window, t_bef: float, scale: float = 1.0
):
    """Baseline-subtracted grand average +/- SEM of a per-cell event-triggered
    trace. ``scale`` converts units (e.g. 1000 for V -> mV on Vm traces,
    matching MATLAB's ``GRD_AVG_..._mean=mean(Vm_Mtrx,1)*1000``).
    """
    traces = []
    for _, row in _valid_cells(df, trace_col).iterrows():
        avg = np.asarray(row[trace_col], dtype=float)
        sr = row[sr_col]
        bas1 = round((baseline_window[0] - t_bef) * sr + 1)
        bas2 = round((baseline_window[1] - t_bef) * sr)
        avg = avg - np.mean(avg[bas1 - 1 : bas2])
        traces.append(avg * scale)
    mtrx = np.vstack(traces)
    mean = np.mean(mtrx, axis=0)
    sem = np.std(mtrx, axis=0, ddof=0) / np.sqrt(mtrx.shape[0])
    return mean, sem


def grand_average_psth(df: pd.DataFrame, sr_col: str, baseline_window, t_bef: float, t_aft: float, bin_size: float):
    """Grand-average PSTH +/- SEM, baseline-subtracting each cell's AP_avg
    trace before binning (matches the AP section of the Part 2/3 MATLAB
    figure scripts). Returns ``(time_vect, mean, sem)``.
    """
    rows = []
    time_vect = None
    for _, row in _valid_cells(df, "AP_avg").iterrows():
        avg = np.asarray(row["AP_avg"], dtype=float)
        sr = row[sr_col]
        bas1 = round((baseline_window[0] - t_bef) * sr + 1)
        bas2 = round((baseline_window[1] - t_bef) * sr)
        avg = avg - np.mean(avg[bas1 - 1 : bas2])
        ap_psth = psth(avg, sr, t_bef, t_aft, bin_size)
        if time_vect is None:
            time_vect = ap_psth[:, 0]
        rows.append(ap_psth[:, 1])
    mtrx = np.vstack(rows)
    mean = np.mean(mtrx, axis=0)
    sem = np.std(mtrx, axis=0, ddof=0) / np.sqrt(mtrx.shape[0])
    return time_vect, mean, sem


def plot_band(ax: Axes, x, mean, sem, color, x_range, y_range, event_line_color=(0, 0.5, 0), stairs=False):
    """Plot a mean trace flanked by +/- SEM lines, with a dashed zero line
    and a solid vertical line marking the event time -- the small building
    block behind every panel of the Part 2/3 grand-average figures.
    """
    ax.plot(x_range, [0, 0], "--", color=(0.5, 0.5, 0.5), linewidth=1)
    ax.plot([0, 0], y_range, color=event_line_color, linewidth=1)
    if stairs:
        # PSTH times are bin *start* edges (see analysis_utils.psth), so each
        # value must extend to the right of its x, like MATLAB's stairs().
        # matplotlib's default where="pre" would shift every bin one to the left.
        x_arr = np.asarray(x, dtype=float)
        x_edges = np.append(x_arr, x_arr[-1] + (x_arr[-1] - x_arr[-2]))

        def plot_fn(_x, y_, **kw):
            y_arr = np.asarray(y_, dtype=float)
            return ax.step(x_edges, np.append(y_arr, y_arr[-1]), where="post", **kw)
    else:
        plot_fn = ax.plot
    plot_fn(x, mean - sem, color=color[0], linewidth=0.5)
    plot_fn(x, mean + sem, color=color[0], linewidth=0.5)
    plot_fn(x, mean, color=color[1], linewidth=1)
    ax.set_xlim(*x_range)
    ax.set_ylim(*y_range)
    ax.tick_params(direction="out")


def compare_change_across_classes(
    plt,
    result: dict[str, pd.DataFrame],
    pre_col: str,
    post_col: str,
    ylabel: str,
    ylim: tuple[float, float],
    title: str,
    save_path=None,
    scale: float = 1.0,
    text_ys: tuple[float, ...] = (14, 12),
):
    """Scatter + mean/SD errorbar of the post-pre change in a field across
    the 4 cell classes, with a per-class Wilcoxon signed-rank test (N and p
    annotated) plus a Kruskal-Wallis test with Dunn's post-hoc pairwise
    comparisons across classes. Mirrors the repeated "Compare change in X
    across cells" blocks in the Part 2/3 MATLAB figure scripts. ``text_ys``
    is cycled (via modulo) across the 4 cell classes for label placement.
    Returns ``(values, fig)``.
    """
    values = {}
    fig, ax = plt.subplots()
    ax.plot([0, 5], [0, 0], "--", color=(0.5, 0.5, 0.5))
    for i, cell_type in enumerate(CELL_TYPES):
        df = result[cell_type]
        delta = (df[post_col] - df[pre_col]).to_numpy(dtype=float) * scale
        values[cell_type] = delta
        x = jittered_x(len(delta), i + 1.5, rng=RNG)
        ax.plot(x, delta, "o", color=CELL_TYPE_COLORS[cell_type])
        mean = np.nanmean(delta)
        sd = np.nanstd(delta, ddof=1)
        ax.errorbar([i + 1.5], [mean], yerr=[sd], fmt="o", color=CELL_TYPE_COLORS[cell_type], markersize=10)

        p_val = signed_rank_test(delta)
        n = np.sum(~np.isnan(delta))
        y_text = text_ys[i % len(text_ys)]
        ax.text(i + 0.8, y_text, f"N= {n} ; p={p_val:.3g}", fontsize=8)

    ax.tick_params(direction="out")
    ax.set_ylim(*ylim)
    ax.set_xlim(0.5, 5)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(CELL_TYPES)
    ax.set_title(title)
    ax.set_ylabel(ylabel)

    if save_path is not None:
        print("Saving Figure")
        save_figure(fig, save_path)
        print("DONE")

    kw_p, pairwise = kruskal_wallis_posthoc(values)
    print(f"Compare {title.lower()} between cell types")
    print_pairwise("", pairwise, CELL_TYPES)

    return values, fig
