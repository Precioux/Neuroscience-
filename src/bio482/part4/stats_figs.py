"""Part 4 (Person 2): statistics and figures on the real vs pseudo-touch responses.

Reads ``Results/responses_A.pkl`` / ``responses_B.pkl`` (made by responses.py).
Writes the statistics to ``Tables/Part4_stats.txt`` (+ csv tables) and the figures to
``SavedFigures/part4/`` (png + pdf).

    python src/bio482/part4/stats_figs.py
"""

from __future__ import annotations

import pickle
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, shapiro, spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bio482.figures import grand_average_psth, grand_average_trace, plot_band  # noqa: E402
from bio482.plotting import CELL_TYPE_COLORS, apply_style, jittered_x  # noqa: E402
from bio482.stats_utils import corrcoef_with_pvalues, kruskal_wallis_posthoc, signed_rank_test  # noqa: E402

RESULTS = ROOT / "Results"
TABLES = ROOT / "Tables"
FIGS = ROOT / "SavedFigures" / "part4"
CLASSES = ["EXC", "PV", "SST", "VIP"]          # VIP described only
TESTED = ["EXC", "PV", "SST"]
T_BEF, T_AFT = -0.2, 0.2
BASE_VM = (-0.05, 0.0)
SEED = 0
N_BOOT = 5000
N_PERM = 5000
LAT_SEARCH = (0.0, 0.05)     # latency searched in 0..50 ms
LAT_RUN_MS = 3               # >= 3 consecutive 1-ms bins above threshold
REAL_C, PSEUDO_C, DIFF_C = (0.80, 0.10, 0.10), (0.45, 0.45, 0.45), (0.0, 0.0, 0.0)

MEASURES = {"dvm": ("mV", r"$\Delta$Vm (mV)"), "dfr": ("Hz", r"$\Delta$FR (Hz)")}


def load(version="A"):
    with open(RESULTS / f"responses_{version}.pkl", "rb") as f:
        d = pickle.load(f)
    return d["pairs"], d["cells"]


def col(m, kind):
    return f"{m}_{kind}_{MEASURES[m][0]}"


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=200)
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)


def boot_ratio(touch, real, rng):
    """Class touch fraction = mean(touch) / mean(real), 95% bootstrap CI over cells."""
    touch, real = np.asarray(touch), np.asarray(real)
    if touch.size < 2:
        return np.nan, np.nan, np.nan
    est = touch.mean() / real.mean()
    idx = rng.integers(0, touch.size, (N_BOOT, touch.size))
    bs = touch[idx].mean(1) / real[idx].mean(1)
    return est, *np.percentile(bs, [2.5, 97.5])


def perm_test_cell(diff, rng):
    """Paired permutation test: swap real/pseudo labels within pairs (= flip the sign of
    each per-pair difference), two-sided p for the mean difference."""
    diff = np.asarray(diff, dtype=float)
    obs = abs(diff.mean())
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, diff.size))
    null = np.abs((signs * diff).mean(1))
    return (np.sum(null >= obs) + 1) / (N_PERM + 1)


def onset_latency(trace_v, sr):
    """First upward crossing in 0..50 ms of baseline mean + 2 SD (baseline -50..0 ms, 1-ms
    bins, mV) after which the trace stays above for >= 3 ms. A trace that is already above
    threshold at t = 0 must first come back below it (no onset is assigned to a pre-event
    drift). NaN = no clear onset."""
    bin_n = int(round(sr / 1000))
    x = np.asarray(trace_v, float) * 1000
    nb = x.size // bin_n
    b = x[: nb * bin_n].reshape(nb, bin_n).mean(1)
    t = T_BEF + (np.arange(nb) + 0.5) / 1000
    base = b[(t >= -0.05) & (t < 0)]
    thr = base.mean() + 2 * base.std(ddof=1)
    above = b > thr
    for i in np.where((t >= LAT_SEARCH[0]) & (t <= LAT_SEARCH[1]))[0]:
        if above[i] and not above[i - 1] and above[i: i + LAT_RUN_MS].all():
            return (t[i] - 0.0005) * 1000  # left edge of the first bin above threshold, ms
    return np.nan


# ----------------------------------------------------------------------------- statistics
def main_stats(pairs, cells, rng, label):
    print(f"\n=== {label}: per class, per-cell means (N cells) ===")
    rows = []
    for c in CLASSES:
        s = cells[cells.cell_type == c]
        for m in MEASURES:
            real, pse, tch = s[col(m, "real")], s[col(m, "pseudo")], s[col(m, "touch")]
            frac, lo, hi = boot_ratio(tch, real, rng)
            rows.append({
                "version": label, "class": c, "measure": m, "N_cells": len(s), "N_pairs": int(s.n_pairs.sum()),
                "real_mean": real.mean(), "real_sem": real.sem(), "pseudo_mean": pse.mean(), "pseudo_sem": pse.sem(),
                "touch_mean": tch.mean(), "touch_sem": tch.sem(), "touch_median": tch.median(),
                "p_real_vs0": signed_rank_test(real), "p_pseudo_vs0": signed_rank_test(pse),
                "p_real_vs_pseudo": signed_rank_test(tch),
                "touch_fraction": frac, "frac_ci_lo": lo, "frac_ci_hi": hi,
            })
    t = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print(t.drop(columns="version").to_string(index=False))
    print("(p values: Wilcoxon signed-rank over cells; VIP is descriptive only, its p values are not interpreted)")
    for m in MEASURES:
        kw_p, pw = kruskal_wallis_posthoc({c: cells.loc[cells.cell_type == c, col(m, "touch")].values for c in TESTED})
        print(f"Kruskal-Wallis touch-specific {m} across {TESTED}: p = {kw_p:.3g}; Dunn-Holm: "
              + ", ".join(f"{a}-{b} p={p:.3g}" for (a, b), p in pw.items()))
    return t


def normality(cells):
    """Shapiro-Wilk test of the per-cell responses (justifies the non-parametric tests)."""
    print("\n=== Normality of per-cell responses (Shapiro-Wilk p) ===")
    for c in CLASSES:
        s = cells[cells.cell_type == c]
        print(f"{c} (n={len(s)}): " + ", ".join(f"{col(m, k)} p={shapiro(s[col(m, k)]).pvalue:.2g}"
                                            for m in MEASURES for k in ("real", "touch")))


def per_cell_tests(pairs, rng):
    print("\n=== Per-cell permutation test (real vs pseudo, 5000 label swaps within pairs) ===")
    out = []
    for (cell, ct), g in pairs.groupby(["cell_name", "cell_type"]):
        out.append({"cell_name": cell, "cell_type": ct,
                    "p_dvm": perm_test_cell(g.dvm_touch_mV, rng), "p_dfr": perm_test_cell(g.dfr_touch_Hz, rng),
                    "sign_dvm": np.sign(g.dvm_touch_mV.mean()), "sign_dfr": np.sign(g.dfr_touch_Hz.mean())})
    o = pd.DataFrame(out)
    for c in CLASSES:
        s = o[o.cell_type == c]
        print(f"{c}: {len(s)} cells; touch-specific dVm significant in {np.sum(s.p_dvm < .05)} "
              f"({np.sum((s.p_dvm < .05) & (s.sign_dvm > 0))} up, {np.sum((s.p_dvm < .05) & (s.sign_dvm < 0))} down); "
              f"dFR significant in {np.sum(s.p_dfr < .05)} ({np.sum((s.p_dfr < .05) & (s.sign_dfr > 0))} up)")
    return o


def latencies(cells, rng):
    print("\n=== Onset latency of the averaged Vm response (baseline + 2 SD for >= 3 ms, within 0-50 ms) ===")
    rows = []
    for _, r in cells.iterrows():
        rows.append({"cell_name": r.cell_name, "cell_type": r.cell_type,
                     "lat_real_ms": onset_latency(r.Vm_avg_real, r.SR_Vm),
                     "lat_pseudo_ms": onset_latency(r.Vm_avg_pseudo, r.SR_Vm),
                     "lat_touch_ms": onset_latency(np.asarray(r.Vm_avg_real) - np.asarray(r.Vm_avg_pseudo), r.SR_Vm)})
    lat = pd.DataFrame(rows)
    for c in CLASSES:
        s = lat[lat.cell_type == c]
        msg = [f"{c}: {len(s)} cells"]
        for k in ("real", "pseudo", "touch"):
            v = s[f"lat_{k}_ms"].dropna().values
            if v.size >= 3:
                bs = np.median(v[rng.integers(0, v.size, (N_BOOT, v.size))], 1)
                msg.append(f"{k}: onset in {v.size}/{len(s)}, median {np.median(v):.1f} ms "
                           f"[{np.percentile(bs, 2.5):.1f}, {np.percentile(bs, 97.5):.1f}]")
            else:
                msg.append(f"{k}: onset in {v.size}/{len(s)}")
        print("; ".join(msg))
    v = {c: lat.loc[lat.cell_type == c, "lat_touch_ms"].dropna().values for c in TESTED}
    kw_p, pw = kruskal_wallis_posthoc(v)
    print(f"Kruskal-Wallis touch-specific latency across {TESTED}: p = {kw_p:.3g}; "
          + ", ".join(f"{a}-{b} p={p:.3g}" for (a, b), p in pw.items()))
    return lat


def kinematic_checks(pairs):
    print("\n=== Check: does the touch-specific response follow the kinematic residual? (per pair) ===")
    rows = []
    for c in CLASSES:
        s = pairs[pairs.cell_type == c]
        for m in MEASURES:
            for x in ("post_angle_diff_deg", "contact_dur_s"):
                d = s[[x, col(m, "touch")]].dropna().values
                r, p = corrcoef_with_pvalues(d)
                rho, prho = spearmanr(d[:, 0], d[:, 1])
                rows.append({"class": c, "measure": m, "x": x, "n_pairs": len(d),
                             "pearson_r": r[0, 1], "pearson_p": p[0, 1], "spearman_rho": rho, "spearman_p": prho})
    k = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(k.to_string(index=False))
    return k


def small_residual_check(pairs, rng):
    """Keep, in every cell, the half of its pairs with the smallest |post_angle_diff_deg|
    (at most the cell's median), so all cells stay in and the residual shrinks."""
    med = pairs.groupby("cell_name").post_angle_diff_deg.transform(lambda x: x.abs().median())
    sub = pairs[pairs.post_angle_diff_deg.abs() <= med]
    print(f"\nSmall-residual subset: {len(sub)} pairs; |angle diff| median {sub.post_angle_diff_deg.abs().median():.2f} deg "
          f"(all pairs {pairs.post_angle_diff_deg.abs().median():.2f}); mean diff {sub.post_angle_diff_deg.mean():+.2f} deg "
          f"(all pairs {pairs.post_angle_diff_deg.mean():+.2f})")
    cells = sub.groupby(["cell_name", "cell_type"])[[col(m, k) for m in MEASURES for k in ("real", "pseudo", "touch")]].mean().reset_index()
    cells["n_pairs"] = sub.groupby("cell_name").size().reindex(cells.cell_name).values
    return main_stats(sub, cells, rng, "half of each cell's pairs with the smallest angle residual")


def exc_anatomy(cells):
    print("\n=== EXC cells: touch-specific response by layer, depth and column ===")
    e = cells[cells.cell_type == "EXC"].copy()
    for m in MEASURES:
        y = col(m, "touch")
        g = {L: e.loc[e.Cell_Layer == L, y].values for L in ("L2/3", "L4")}
        u = mannwhitneyu(g["L2/3"], g["L4"])
        print(f"{m}: L2/3 n={g['L2/3'].size} median {np.median(g['L2/3']):.2f}, L4 n={g['L4'].size} "
              f"median {np.median(g['L4']):.2f}; Mann-Whitney p = {u.pvalue:.3g}")
        rho, p = spearmanr(e.Cell_Depth, e[y])
        print(f"{m}: depth vs touch-specific, Spearman rho = {rho:.2f}, p = {p:.3g} (n={len(e)})")
        e["col_group"] = np.where(e.Cell_Anatomy_2 == "C2", "C2",
                                  np.where(e.Cell_Anatomy_2 == "septum", "septum",
                                           np.where(e.Cell_Anatomy_2.notna(), "other column", "unknown")))
        gg = {k: e.loc[e.col_group == k, y].values for k in ("C2", "other column", "septum")}
        kw_p, _ = kruskal_wallis_posthoc(gg)
        print(f"{m}: " + ", ".join(f"{k} n={v.size} median {np.median(v):.2f}" for k, v in gg.items())
              + f", unknown n={np.sum(e.col_group == 'unknown')}; Kruskal-Wallis p = {kw_p:.3g}")
    return e


# ----------------------------------------------------------------------------- figures
def fig_grand_average(cells, name="fig_P4_1_grand_average"):
    fig, ax = plt.subplots(2, 4, figsize=(7.0, 4.0), sharex=True)
    xr = (-0.1, 0.2)
    for j, c in enumerate(CLASSES):
        s = cells[cells.cell_type == c].copy()
        s["Vm_avg_diff"] = [np.asarray(a) - np.asarray(b) for a, b in zip(s.Vm_avg_real, s.Vm_avg_pseudo)]
        s["AP_avg_diff"] = [np.asarray(a) - np.asarray(b) for a, b in zip(s.AP_avg_real, s.AP_avg_pseudo)]
        yr_vm = (-2, 6) if c != "SST" else (-2, 3)
        for kind, colr in (("pseudo", PSEUDO_C), ("real", REAL_C), ("diff", DIFF_C)):
            m, e = grand_average_trace(s, f"Vm_avg_{kind}", "SR_Vm", BASE_VM, T_BEF, scale=1000)
            t = np.linspace(T_BEF, T_AFT, m.size)
            ax[0, j].fill_between(t, m - e, m + e, color=colr, alpha=0.25, lw=0)
            ax[0, j].plot(t, m, color=colr, lw=1.2 if kind != "diff" else 1.0, ls="--" if kind == "diff" else "-",
                          label={"real": "real touch", "pseudo": "pseudo-touch", "diff": "real − pseudo"}[kind])
            tmp = s.rename(columns={f"AP_avg_{kind}": "AP_avg"})
            tb, mb, eb = grand_average_psth(tmp, "SR_Vm", BASE_VM, T_BEF, T_AFT, 0.01)
            ax[1, j].step(np.append(tb, tb[-1] + 0.01), np.append(mb, mb[-1]), where="post", color=colr,
                          lw=1.2 if kind != "diff" else 1.0, ls="--" if kind == "diff" else "-")
        ax[0, j].axvline(0, color=(0, .5, 0), lw=.8); ax[1, j].axvline(0, color=(0, .5, 0), lw=.8)
        ax[0, j].axhline(0, color=".6", lw=.5, ls=":"); ax[1, j].axhline(0, color=".6", lw=.5, ls=":")
        ax[0, j].set_xlim(*xr); ax[0, j].set_ylim(*yr_vm)
        ax[0, j].set_title(f"{c} (n = {len(s)} cells)", color=CELL_TYPE_COLORS[c])
        ax[1, j].set_xlabel("time from event (s)")
    ax[0, 0].set_ylabel(r"$\Delta$Vm (mV)"); ax[1, 0].set_ylabel(r"$\Delta$FR (Hz)")
    ax[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    for k, a in enumerate(ax[:, 0]):
        a.text(-0.32, 1.02, "AB"[k], transform=a.transAxes, fontweight="bold", fontsize=7.5)
    fig.tight_layout(); save(fig, name)


def fig_scatter(cells, name="fig_P4_2_real_vs_pseudo"):
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.9))
    for a, m, lim in ((ax[0], "dvm", (-4, 12)), (ax[1], "dfr", (-30, 160))):
        a.plot(lim, lim, color=".6", lw=.7, ls="--"); a.axhline(0, color=".85", lw=.5); a.axvline(0, color=".85", lw=.5)
        for c in CLASSES:
            s = cells[cells.cell_type == c]
            a.plot(s[col(m, "pseudo")], s[col(m, "real")], "o", ms=4, mfc="none" if c == "VIP" else CELL_TYPE_COLORS[c],
                   mec=CELL_TYPE_COLORS[c], alpha=.8, label=c)
        a.set_xlim(*lim); a.set_ylim(*lim)
        a.set_xlabel(f"pseudo-touch {MEASURES[m][1]}"); a.set_ylabel(f"real touch {MEASURES[m][1]}")
    ax[0].legend(frameon=False, fontsize=6.5)
    for k, a in enumerate(ax):
        a.text(-0.2, 1.02, "AB"[k], transform=a.transAxes, fontweight="bold", fontsize=7.5)
    fig.tight_layout(); save(fig, name)


def fig_touch_by_class(cells, stats, name="fig_P4_3_touch_specific"):
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.9))
    for a, m in zip(ax, MEASURES):
        a.axhline(0, color=".6", ls="--", lw=.7)
        for i, c in enumerate(CLASSES):
            v = cells.loc[cells.cell_type == c, col(m, "touch")].values
            a.plot(jittered_x(v.size, i + 1.15, 0.3, rng), v, "o", ms=2.5,
                   mfc="none" if c == "VIP" else CELL_TYPE_COLORS[c], mec=CELL_TYPE_COLORS[c], alpha=.7)
            a.errorbar([i + 1.3], [v.mean()], yerr=[v.std(ddof=1) / np.sqrt(v.size)], fmt="s", ms=4,
                       color=CELL_TYPE_COLORS[c], capsize=3)
            st = stats[(stats["class"] == c) & (stats.measure == m)].iloc[0]
            ptxt = "n.t." if c == "VIP" else (f"p={st.p_real_vs_pseudo:.1g}")
            ftxt = f"{100 * st.touch_fraction:.0f}%" if (c != "VIP" and st.p_real_vs0 < 0.05) else "–"
            a.annotate(f"n={len(v)}\n{ptxt}\n{ftxt}", (i + 1, 1.0), xycoords=("data", "axes fraction"),
                       ha="center", va="top", fontsize=6)
        a.set_xticks(range(1, 5)); a.set_xticklabels(CLASSES); a.set_xlim(.5, 4.5)
        a.set_ylabel(f"touch-specific {MEASURES[m][1]}\n(real − pseudo)")
    ax[0].set_ylim(-4, 12); ax[1].set_ylim(-40, 170)
    for k, a in enumerate(ax):
        a.text(-0.2, 1.02, "AB"[k], transform=a.transAxes, fontweight="bold", fontsize=7.5)
    fig.tight_layout(); save(fig, name)


def fig_checks(pairs, stats_a, stats_b, lat, name="fig_P4_4_checks"):
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6))
    # A: touch-specific dVm vs kinematic residual (pairs, binned)
    a = ax[0]
    for c in TESTED:
        s = pairs[pairs.cell_type == c].dropna(subset=["post_angle_diff_deg"])
        q = pd.qcut(s.post_angle_diff_deg, 5)
        g = s.groupby(q, observed=True)
        a.errorbar(g.post_angle_diff_deg.median(), g.dvm_touch_mV.mean(), yerr=g.dvm_touch_mV.sem(), fmt="o-",
                   color=CELL_TYPE_COLORS[c], ms=3, capsize=1.5, label=c)
    a.axhline(0, color=".6", ls="--", lw=.7)
    a.set_xlabel("real − pseudo whisker angle, 0–100 ms (deg)\n(quintiles of pairs)")
    a.set_ylabel(r"touch-specific $\Delta$Vm (mV)"); a.legend(frameon=False, fontsize=6)
    # B: version A vs version B
    a = ax[1]
    for i, c in enumerate(CLASSES):
        for k, (st, off, mk) in enumerate(((stats_a, -0.15, "s"), (stats_b, 0.15, "D"))):
            r = st[(st["class"] == c) & (st.measure == "dvm")].iloc[0]
            a.errorbar([i + 1 + off], [r.touch_mean], yerr=[r.touch_sem], fmt=mk, color=CELL_TYPE_COLORS[c],
                       mfc=CELL_TYPE_COLORS[c] if k == 0 else "white", capsize=3)
    a.plot([], [], "ks", label="version A"); a.plot([], [], "kD", mfc="white", label="version B (stricter)")
    a.axhline(0, color=".6", ls="--", lw=.7); a.set_xticks(range(1, 5)); a.set_xticklabels(CLASSES)
    a.set_ylabel(r"touch-specific $\Delta$Vm (mV)"); a.legend(frameon=False, fontsize=6)
    # C: latency
    a = ax[2]
    rng = np.random.default_rng(SEED)
    for i, c in enumerate(TESTED):
        v = lat.loc[lat.cell_type == c, "lat_touch_ms"].dropna().values
        a.plot(jittered_x(v.size, i + 1.15, .3, rng), v, "o", ms=2.5, color=CELL_TYPE_COLORS[c], alpha=.7)
        a.plot([i + .8, i + 1.2], [np.median(v)] * 2, color=CELL_TYPE_COLORS[c], lw=2)
        n = (lat.cell_type == c).sum()
        a.annotate(f"{v.size}/{n}", (i + 1, 1.0), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=6)
    a.set_xticks(range(1, 4)); a.set_xticklabels(TESTED); a.set_xlim(.5, 3.5)
    a.set_ylabel("onset latency of touch-specific Vm (ms)")
    for k, a in enumerate(ax):
        a.text(-0.26, 1.03, "ABC"[k], transform=a.transAxes, fontweight="bold", fontsize=7.5)
    fig.tight_layout(); save(fig, name)


def fig_exc_anatomy(e, name="fig_P4_5_exc_anatomy"):
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.6))
    a = ax[0]
    for L, mk in (("L2/3", "o"), ("L4", "^"), ("L5", "s")):
        s = e[e.Cell_Layer == L]
        a.plot(s.Cell_Depth, s.dvm_touch_mV, mk, mfc="none", mec="k", ms=5, label=L)
    a.axhline(0, color=".6", ls="--", lw=.7); a.set_xlabel("depth (µm)"); a.set_ylabel(r"touch-specific $\Delta$Vm (mV)")
    a.legend(frameon=False, fontsize=6)
    a = ax[1]
    rng = np.random.default_rng(SEED)
    for i, k in enumerate(("C2", "other column", "septum", "unknown")):
        v = e.loc[e.col_group == k, "dvm_touch_mV"].values
        a.plot(jittered_x(v.size, i + 1.15, .3, rng), v, "o", ms=4, mfc="none", mec="k")
        if v.size:
            a.plot([i + .8, i + 1.2], [np.median(v)] * 2, "k", lw=2)
    a.axhline(0, color=".6", ls="--", lw=.7)
    a.set_xticks(range(1, 5)); a.set_xticklabels(["C2", "other\ncolumn", "septum", "unknown"])
    a.set_ylabel(r"touch-specific $\Delta$Vm (mV)")
    for k, a in enumerate(ax):
        a.text(-0.2, 1.02, "AB"[k], transform=a.transAxes, fontweight="bold", fontsize=7.5)
    fig.tight_layout(); save(fig, name)


def aligned_angle(version="A"):
    """Baseline-subtracted whisker angle (100 Hz, -200..+200 ms; baseline -200..-100 ms) for
    the real and pseudo event of every matched pair in kept cells. Cached in Results/."""
    cache = RESULTS / f"aligned_angle_{version}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    from bio482.io import Bio482Dataset
    from bio482.part4.responses import load_events
    ev, _ = load_events(version)
    ds = Bio482Dataset(ROOT / "converted_data")
    rows = []
    for sid, g in ev.groupby("sweep_id"):
        ang = np.asarray(ds.get_sweep(int(sid)).whisker_angle, float)
        for _, r in g.iterrows():
            i0 = int(round(r.t_s * 100))
            seg = ang[i0 - 20: i0 + 21]
            if seg.size == 41:
                rows.append({"cell_type": r.cell_type, "event_type": r.event_type, "pair_id": int(r.pair_id),
                             "angle": seg - np.nanmean(seg[:11])})
    ds.close()
    out = pd.DataFrame(rows)
    out.to_pickle(cache)
    return out


def fig_method(pairs_events_cell="SC925_1", name="fig_P4_0_method"):
    """A: one real touch and its matched pseudo-touch (whisker angle, subthreshold Vm).
    B: average whisker angle around real and pseudo events per class (matching check)."""
    from bio482.io import Bio482Dataset
    from bio482.part4.responses import load_events, prepare_sweep
    ev, _ = load_events("A")
    e = ev[ev.cell_name == pairs_events_cell]
    real = e[e.event_type == "real"].sort_values(["sweep_id", "t_s"]).reset_index(drop=True).iloc[11]
    pse = e[(e.event_type == "pseudo") & (e.pair_id == real.pair_id)].iloc[0]
    ds = Bio482Dataset(ROOT / "converted_data")
    thr = ds.metadata.loc[ds.metadata.Cell_ID == pairs_events_cell, "Cell_APThreshold_Slope"].iloc[0]
    fig = plt.figure(figsize=(7.0, 3.4))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, .25, 1, 1, 1])
    for j, (row, colr, lab) in enumerate(((real, REAL_C, "real touch"), (pse, PSEUDO_C, "pseudo-touch"))):
        vm_sub, _, sr, sw = prepare_sweep(ds, row.sweep_id, thr)
        ang = np.asarray(sw.whisker_angle, float)
        ta = np.arange(ang.size) / 100 - row.t_s; ma = np.abs(ta) <= 0.2
        tv = np.arange(vm_sub.size) / sr - row.t_s; mv = np.abs(tv) <= 0.2
        a0, a1 = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
        a0.plot(ta[ma] * 1000, ang[ma] - np.median(ang[ma]), color="k", lw=1)
        a1.plot(tv[mv] * 1000, vm_sub[mv] * 1000, color="k", lw=.6)
        for c_on, c_off in np.asarray(sw.active_contact_times).reshape(-1, 2):
            if abs(c_on - row.t_s) < 0.2:
                for a in (a0, a1):
                    a.axvspan((c_on - row.t_s) * 1000, (c_off - row.t_s) * 1000, color=".85", zorder=0)
        for a in (a0, a1):
            a.axvline(0, color=colr, lw=1.2); a.set_xlim(-200, 200)
        a0.set_title(f"{lab}\nphase {row.phase_rad:+.2f} rad\namp. {row.amplitude_deg:.0f}°, "
                     f"vel. {row.velocity_deg_s:.0f}°/s", fontsize=6, color=colr)
        a0.set_ylim(-35, 35); a1.set_ylim(-68, -46); a1.set_xlabel("time (ms)")
        if j == 0:
            a0.set_ylabel("whisker angle (deg)"); a1.set_ylabel("Vm (mV)")
            a0.text(-0.6, 1.35, "A", transform=a0.transAxes, fontweight="bold", fontsize=7.5)
        else:
            a0.set_yticklabels([]); a1.set_yticklabels([])
    ds.close()
    al = aligned_angle("A")
    t = np.arange(-20, 21) * 10
    for k, c in enumerate(TESTED):
        a = fig.add_subplot(gs[:, 3 + k])
        for et, colr, ls in (("pseudo", PSEUDO_C, "--"), ("real", CELL_TYPE_COLORS[c], "-")):
            m = np.vstack(al[(al.cell_type == c) & (al.event_type == et)].angle.values)
            mu, se = np.nanmean(m, 0), np.nanstd(m, 0) / np.sqrt(m.shape[0])
            a.fill_between(t, mu - se, mu + se, color=colr, alpha=.25, lw=0)
            a.plot(t, mu, color=colr, ls=ls, lw=1.2, label=et)
        a.axvline(0, color=".5", lw=.6); a.axvspan(0, 100, color=".93", zorder=0)
        a.set_title(f"{c} ({m.shape[0]} pairs)", color=CELL_TYPE_COLORS[c], fontsize=7.5)
        a.set_xlabel("time from event (ms)"); a.set_ylim(-5, 16)
        if k == 0:
            a.set_ylabel("whisker angle − baseline (deg)"); a.legend(frameon=False, fontsize=6)
            a.text(-0.45, 1.06, "B", transform=a.transAxes, fontweight="bold", fontsize=7.5)
    fig.tight_layout(); save(fig, name)


def main():
    apply_style()
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6, "lines.markersize": 3, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0})
    TABLES.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    pairs_a, cells_a = load("A")
    pairs_b, cells_b = load("B")
    buf = StringIO()
    with redirect_stdout(buf):
        print("PART 4 STATISTICS (Version A = main result; B and small-residual pairs = sensitivity checks)")
        st_a = main_stats(pairs_a, cells_a, rng, "Version A")
        normality(cells_a)
        perm = per_cell_tests(pairs_a, rng)
        lat = latencies(cells_a, rng)
        kin = kinematic_checks(pairs_a)
        st_b = main_stats(pairs_b, cells_b, rng, "Version B")
        st_s = small_residual_check(pairs_a, rng)
        e = exc_anatomy(cells_a)
    text = buf.getvalue()
    print(text)
    (TABLES / "Part4_stats.txt").write_text(text, encoding="utf-8")
    pd.concat([st_a, st_b, st_s]).to_csv(TABLES / "Part4_class_summary.csv", index=False)
    perm.merge(lat, on=["cell_name", "cell_type"]).to_csv(TABLES / "Part4_per_cell_tests.csv", index=False)
    kin.to_csv(TABLES / "Part4_kinematic_check.csv", index=False)
    fig_grand_average(cells_a)
    fig_scatter(cells_a)
    fig_touch_by_class(cells_a, st_a)
    fig_checks(pairs_a, st_a, st_b, lat)
    fig_exc_anatomy(e)
    fig_method()
    print("figures saved to", FIGS)


if __name__ == "__main__":
    main()
