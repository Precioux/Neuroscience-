"""Plain-English explanatory figures for Part 4 (used by notebooks/../Part4_explained.ipynb).

One function per figure. Everything here is READ-ONLY on the frozen event tables
(Results/events_all.pkl, Results/events_all_B.pkl) and on the dataset: nothing is written except the PNGs.
Matching is not recomputed; it is only reused (candidate moments, aligned angle) from matching.py.
"""
from __future__ import annotations

import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bio482.ap_detection import cut_aps, detect_aps
from bio482.io import Bio482Dataset
from bio482.part4.matching import (MIN_PAIRS_PER_CELL, _candidates, add_baseline, aligned_angle, load_cell,
                                   real_touch_onsets)
from bio482.plotting import CELL_TYPE_COLORS

REAL_COLOR, PSEUDO_COLOR, RANDOM_COLOR = "#c0392b", "#2471a3", "0.55"
POOLED_COLOR = "0.45"
CLASS_ORDER = ["EXC", "PV", "SST", "VIP"]
TAU = np.arange(-0.2, 0.2 + 1e-9, 0.005)      # same time axis as matching.aligned_angle


def _save(fig, out_dir, name):
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{name}.png", dpi=130, bbox_inches="tight")


def load_events(results_dir, version="A") -> pd.DataFrame:
    """The frozen event table (version A = events_all.pkl, B = events_all_B.pkl)."""
    name = "events_all.pkl" if version == "A" else "events_all_B.pkl"
    return pd.read_pickle(Path(results_dir) / name)


def pairs_per_cell(events: pd.DataFrame) -> pd.Series:
    """Matched pairs per cell (all cells, also those with 0 pairs)."""
    real = events[events.event_type == "real"]
    return real.groupby("cell_name").pair_id.apply(lambda s: int(s.notna().sum()))


def kept_cells(events: pd.DataFrame, min_pairs: int = MIN_PAIRS_PER_CELL) -> set:
    n = pairs_per_cell(events)
    return set(n[n >= min_pairs].index)


def _class_color(c):
    return CELL_TYPE_COLORS[c] if c in CELL_TYPE_COLORS else POOLED_COLOR


# ============================================================================ Fig 1
def _vm_subthreshold(ds: Bio482Dataset, sweep_id: int):
    """Sweep with APs removed from Vm (same Part 1 / Part 3 code)."""
    sw = ds.get_sweep(sweep_id)
    r = ds.metadata[ds.metadata.sweep_index == sweep_id].iloc[0]
    vm, sr_vm = sw.membrane_potential, r.Sweep_MembranePotential_SamplingRate
    ap = detect_aps(vm, sr_vm, r.Cell_APThreshold_Slope)
    vm_sub = cut_aps(vm, sr_vm, ap[:, 2], ap[:, 0]) if ap.shape[0] > 0 else vm
    return sw, vm_sub, sr_vm, r.Sweep_WhiskerAngle_SamplingRate


def fig1_example_pairs(ds, events, cell, touch_idx=(11, 33), out_dir=None, half_s=0.3):
    """Two real touches of one cell and their matched pseudo-touches: whisker angle (top) and
    subthreshold Vm (bottom) from -300 to +300 ms around the event. `touch_idx` indexes the cell's matched
    real touches sorted by sweep and time (0 = first)."""
    e = events[(events.cell_name == cell) & events.pair_id.notna()]
    real = e[e.event_type == "real"].sort_values(["sweep_id", "t_s"]).reset_index(drop=True)
    pseudo = e[e.event_type == "pseudo"].set_index("pair_id")
    cols = []
    for k in touch_idx:
        r = real.iloc[k]
        cols.append(("real", k, r))
        cols.append(("pseudo", k, pseudo.loc[r.pair_id]))
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.2), sharex=True)
    vm_all = []
    panels = []
    for kind, k, row in cols:
        sw, vm_sub, sr_vm, sr_wp = _vm_subthreshold(ds, int(row.sweep_id))
        t0 = row.t_s
        ta = np.arange(sw.whisker_angle.size) / sr_wp
        ma = (ta >= t0 - half_s) & (ta <= t0 + half_s)
        tv = np.arange(vm_sub.size) / sr_vm
        mv = (tv >= t0 - half_s) & (tv <= t0 + half_s)
        vm_mv = 1000 * vm_sub[mv]
        vm_all.append(vm_mv)
        panels.append((kind, k, row, 1000 * (ta[ma] - t0), sw.whisker_angle[ma], 1000 * (tv[mv] - t0), vm_mv, sw))
    lo, hi = np.percentile(np.concatenate(vm_all), [0.5, 99.5])
    for j, (kind, k, row, ta, ang, tv, vm, sw) in enumerate(panels):
        col = REAL_COLOR if kind == "real" else PSEUDO_COLOR
        for ax in (axs[0, j], axs[1, j]):
            for a, b in sw.active_contact_times:
                if b > row.t_s - half_s and a < row.t_s + half_s:
                    ax.axvspan(1000 * (max(a, row.t_s - half_s) - row.t_s), 1000 * (min(b, row.t_s + half_s) - row.t_s),
                               color="0.8", zorder=0)
            ax.axvline(0, color=col, lw=1.2)
        axs[0, j].plot(ta, ang, color="k", lw=1)
        axs[1, j].plot(tv, vm, color="k", lw=0.7)
        axs[1, j].set_ylim(lo - 1, hi + 1)
        if kind == "real":
            title = (f"REAL touch (#{k}), t = {row.t_s:.2f} s\nsweep {int(row.sweep_id)}, "
                     f"contact lasts {1000 * row.contact_dur_s:.0f} ms\n")
        else:
            src = (f"free-whisking sweep {int(row.sweep_id)}" if row.sweep_type == "free whisking"
                   else f"no-touch whisking inside\ntouch sweep {int(row.sweep_id)}")
            title = f"matched PSEUDO-touch (tier {int(row.tier)}), t = {row.t_s:.2f} s\nsource: {src}"
        axs[0, j].set_title(title, fontsize=8.5, color=col, loc="left", pad=6)
        axs[0, j].text(0.02, 0.03, f"phase {row.phase_rad:+.2f} rad | amplitude {row.amplitude_deg:.0f} deg | "
                       f"velocity {row.velocity_deg_s:.0f} deg/s", transform=axs[0, j].transAxes, fontsize=7.5,
                       color="0.25", va="bottom")
        axs[1, j].set_xlabel("time from event (ms)")
    span = 1.15 * max(np.ptp(pn[4]) for pn in panels)         # same angle range in every column
    for j, pn in enumerate(panels):
        mid = 0.5 * (pn[4].max() + pn[4].min())
        axs[0, j].set_ylim(mid - span / 2, mid + span / 2)
    axs[0, 0].set_ylabel("whisker angle (deg)")
    axs[1, 0].set_ylabel("subthreshold Vm (mV)\n(APs removed)")
    fig.suptitle(f"Fig 1. What is a pseudo-touch?  Cell {cell}: each real touch (red) next to the moment of "
                 "whisking without contact (blue) that was matched to it.  Grey = contact.", fontsize=10, y=1.0)
    fig.tight_layout()
    _save(fig, out_dir, "fig1_pseudo_touch_example")
    return fig


# ============================================================================ Fig 2
def fig2_phase(events, seed=0, out_dir=None):
    """Where do the real touches fall in the whisk cycle? Schematic cycle with all touches placed on it
    (left) and polar histogram per class and pooled (right)."""
    real = events[events.event_type == "real"]
    ph = real.phase_rad.values
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(14, 5.6))
    ax = fig.add_axes([0.05, 0.12, 0.55, 0.78])
    x = np.linspace(-np.pi, np.pi, 400)
    ax.plot(x, np.cos(x), color="k", lw=2.5, zorder=3)
    ax.plot(ph, np.cos(ph) + rng.normal(0, 0.05, ph.size), ".", ms=3, color=REAL_COLOR, alpha=0.18, zorder=4,
            mec="none")
    dens, edges = np.histogram(ph, bins=48, range=(-np.pi, np.pi), density=True)
    ax.fill_between(np.repeat(edges, 2)[1:-1], -1.55, -1.55 + np.repeat(dens, 2) * 1.0, color=REAL_COLOR, alpha=0.5,
                    lw=0)
    ax.text(-np.pi + 0.05, -1.5, "touch density", fontsize=8, color=REAL_COLOR, va="top")
    ax.axvspan(-np.pi, 0, color="#2471a3", alpha=0.07, zorder=0)
    ax.axvspan(0, np.pi, color="#c0392b", alpha=0.05, zorder=0)
    ax.text(-np.pi / 2, 1.3, "FORWARD (protraction)\nwhisker moves toward the object", ha="center", fontsize=9)
    ax.text(np.pi / 2, 1.3, "BACK (retraction)", ha="center", fontsize=9)
    ax.axvline(0, color="0.3", ls=":", lw=1)
    ax.annotate("phase 0 = peak\n(most forward)", (0.05, 1.0), (0.9, 0.75), fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax.text(-np.pi + 0.05, -0.8, "most back\n(phase -pi)", fontsize=8, ha="left")
    ax.text(np.pi - 0.05, -0.8, "most back\n(phase +pi)", fontsize=8, ha="right")
    ax.set_xlim(-np.pi - 0.1, np.pi + 0.1)
    ax.set_ylim(-1.8, 1.7)
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels(["-pi", "-pi/2", "0", "pi/2", "pi"])
    ax.set_yticks([])
    ax.set_xlabel("whisk-cycle phase (rad)")
    within = np.mean(np.abs(ph) <= 0.5)
    fwd = np.mean((ph < 0) & (ph > -np.pi))
    ax.set_title(f"All {len(ph)} real touches sit on one whisk cycle: {100 * within:.0f}% within +-0.5 rad of the peak, "
                 f"{100 * fwd:.0f}% while moving forward", fontsize=9.5, loc="left")
    axp = fig.add_axes([0.66, 0.1, 0.3, 0.72], projection="polar")
    axp.set_theta_zero_location("N")
    axp.set_theta_direction(-1)
    bins = np.linspace(-np.pi, np.pi, 37)
    ctr = 0.5 * (bins[1:] + bins[:-1])
    for c in CLASS_ORDER:
        p = real[real.cell_type == c].phase_rad.values
        h, _ = np.histogram(p, bins)
        h = h / h.sum()
        axp.plot(np.r_[ctr, ctr[0]], np.r_[h, h[0]], color=_class_color(c), lw=1.2, label=f"{c} (n={len(p)})")
    h, _ = np.histogram(ph, bins)
    h = h / h.sum()
    axp.plot(np.r_[ctr, ctr[0]], np.r_[h, h[0]], color=POOLED_COLOR, lw=3.5, label="pooled")
    axp.set_yticklabels([])
    axp.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    axp.set_xticklabels(["0\n(peak)", "pi/2\n(going back)", "+-pi\n(most back)", "-pi/2\n(going forward)"], fontsize=8)
    axp.set_title("Polar histogram of touch phase\n(top = peak; left = forward, right = back)", fontsize=9)
    axp.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=3, frameon=False)
    fig.suptitle("Fig 2. Where do touches happen in the whisk cycle?", fontsize=11, x=0.05, ha="left", y=0.99)
    _save(fig, out_dir, "fig2_touch_phase")
    return fig


# ============================================================================ computation for Fig 3 and 4
_DS = None


def _cell_job(args):
    """Worker (one cell): aligned angle of the A and B events, and random whisking moments."""
    data_dir, cell, ev_a, ev_b, n_real, seed = args
    global _DS
    if _DS is None:
        _DS = Bio482Dataset(data_dir)
    sweeps = load_cell(_DS, cell)
    out = {"A": aligned_angle({cell: sweeps}, ev_a)[0] if len(ev_a) else np.empty((0, TAU.size)),
           "B": aligned_angle({cell: sweeps}, ev_b)[0] if len(ev_b) else np.empty((0, TAU.size))}
    cand = _candidates(sweeps)       # whisking, no contact within +-100 ms, valid angle, epoch inside the sweep
    rng = np.random.default_rng([seed, zlib.crc32(cell.encode())])
    idx = rng.choice(len(cand), size=n_real, replace=len(cand) < n_real)
    out["rand_amp"] = cand.amplitude_deg.values[idx]
    out["rand_vel"] = cand.velocity_deg_s.values[idx]
    return cell, out


def compute_bundle(data_dir, events_a, events_b, seed=0, workers=8) -> dict:
    """Aligned angles (A and B) and random whisking moments for every cell, computed in parallel.
    Random moments: per cell as many as that cell has real touches, drawn uniformly from its whisking
    moments without contact (not saved). Nothing is written to disk."""
    cells = list(dict.fromkeys(events_a.cell_name))
    ev_a = {c: events_a[events_a.cell_name == c] for c in cells}
    ev_b = {c: events_b[events_b.cell_name == c] for c in cells}
    jobs = [(str(data_dir), c, ev_a[c], ev_b[c], int((ev_a[c].event_type == "real").sum()), seed) for c in cells]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = dict(ex.map(_cell_job, jobs, chunksize=2))
    out = {"cells": cells, "tau": TAU, "events": {}, "ang": {}}
    for v, evd in (("A", ev_a), ("B", ev_b)):
        out["events"][v] = pd.concat([evd[c] for c in cells], ignore_index=True)
        out["ang"][v] = np.vstack([res[c][v] for c in cells])
    out["random"] = pd.concat([pd.DataFrame({"cell_name": c, "amplitude_deg": res[c]["rand_amp"],
                                             "velocity_deg_s": res[c]["rand_vel"]}) for c in cells],
                              ignore_index=True)
    return out


# ============================================================================ Fig 3
def fig3_why_match(bundle, version="A", seed=0, out_dir=None):
    """Cycle amplitude and velocity of real touches, random whisking moments without contact (same cells,
    same number) and matched pseudo-touches."""
    ev = bundle["events"][version]
    keep = kept_cells(ev)
    ev = ev[ev.cell_name.isin(keep)]
    r = ev[(ev.event_type == "real") & ev.pair_id.notna()]
    p = ev[ev.event_type == "pseudo"]
    n_unm = int(((ev.event_type == "real") & ev.pair_id.isna()).sum())
    rnd = bundle["random"]
    rnd = pd.concat([rnd[rnd.cell_name == c].head(int((r.cell_name == c).sum())) for c in sorted(keep)])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, f, lab in ((axs[0], "amplitude_deg", "cycle amplitude (deg)"),
                       (axs[1], "velocity_deg_s", "velocity (deg/s)")):
        allv = np.concatenate([r[f].values, p[f].values, rnd[f].values])
        lo, hi = np.percentile(allv, [0.5, 99.5])
        bins = np.linspace(lo, hi, 45)
        for d, col, name in ((rnd, RANDOM_COLOR, "random whisking moments"), (r, REAL_COLOR, "real touches"),
                             (p, PSEUDO_COLOR, "matched pseudo-touches")):
            ax.hist(d[f], bins, density=True, histtype="stepfilled" if col == RANDOM_COLOR else "step",
                    color=col, alpha=0.45 if col == RANDOM_COLOR else 1, lw=2 if col != RANDOM_COLOR else 0,
                    label=f"{name}: median {np.median(d[f]):.0f}")
        ax.set_xlabel(lab)
        ax.set_ylabel("density")
        ax.legend(fontsize=8)
    axs[0].set_title("Cycle amplitude", fontsize=10, loc="left")
    axs[1].set_title("Velocity (positive = forward)", fontsize=10, loc="left")
    fig.suptitle(f"Fig 3. Why we had to match (Version {version}, {len(keep)} kept cells, {len(r)} matched touches"
                 f"{'' if n_unm == 0 else f'; {n_unm} unmatched touches not shown'}, seed {seed})", fontsize=10, y=1.0)
    fig.tight_layout()
    _save(fig, out_dir, f"fig3_why_match_{version}")
    return fig


# ============================================================================ Fig 4
def _pair_arrays(ev, ang):
    """Baseline-subtracted angle of real and pseudo of every pair (rows aligned), plus labels."""
    ev = add_baseline(ev, ang, TAU)
    bs = ang - ev.baseline_angle_deg.values[:, None]
    r = ((ev.event_type == "real") & ev.pair_id.notna()).values
    q = (ev.event_type == "pseudo").values
    ri = dict(zip(ev.pair_id[r].astype(int), np.flatnonzero(r)))
    qi = dict(zip(ev.pair_id[q].astype(int), np.flatnonzero(q)))
    pids = sorted(ri)
    a, b = [ri[p] for p in pids], [qi[p] for p in pids]
    return dict(R=bs[a], P=bs[b], cls=ev.cell_type.values[a], cell=ev.cell_name.values[a],
                amp=ev.amplitude_deg.values[a])


def _sem(x):
    return x.std(0, ddof=1) / np.sqrt(len(x))


def fig4_aligned_angle(bundle, out_dir=None):
    """Baseline-subtracted mean whisker angle, real vs pseudo, pooled and per class, with the real minus
    pseudo difference below. Row group 1 = Version A, row group 2 = Version B (kept cells of each)."""
    fig, axs = plt.subplots(4, 5, figsize=(17, 12), sharex=True)
    w0 = (TAU >= 0) & (TAU <= 0.1 + 1e-9)
    medamp = None
    for vi, v in enumerate(("A", "B")):
        ev = bundle["events"][v]
        keep = kept_cells(ev)
        sel = ev.cell_name.isin(keep).values
        pa = _pair_arrays(ev[sel].reset_index(drop=True), bundle["ang"][v][sel])
        if medamp is None:
            medamp = float(np.median(pa["amp"]))
        for ci, g in enumerate(["pooled"] + CLASS_ORDER):
            m = np.ones(len(pa["cls"]), bool) if g == "pooled" else pa["cls"] == g
            R, P = pa["R"][m], pa["P"][m]
            D = R - P
            col = POOLED_COLOR if g == "pooled" else _class_color(g)
            ax, axd = axs[2 * vi, ci], axs[2 * vi + 1, ci]
            for X, ls, lab in ((R, "-", "real"), (P, "--", "pseudo")):
                ax.plot(TAU * 1000, X.mean(0), color=col, ls=ls, lw=2 if ls == "-" else 1.6, label=lab)
                ax.fill_between(TAU * 1000, X.mean(0) - _sem(X), X.mean(0) + _sem(X), color=col, alpha=0.2, lw=0)
            ax.axvline(0, color="0.5", lw=0.6)
            x0 = -192
            ax.plot([x0, x0], [-5, -5 + medamp], color="k", lw=3, solid_capstyle="butt")
            ax.text(x0 + 6, -5 + medamp / 2, f"{medamp:.0f} deg = median\nwhisk amplitude" if ci == 0 else f"{medamp:.0f} deg",
                    fontsize=7, va="center")
            ax.set_ylim(-6, 17)
            ax.set_title(f"Version {v}: {g} ({int(m.sum())} pairs, {len(set(pa['cell'][m]))} cells)", fontsize=9, loc="left")
            if ci == 0:
                ax.set_ylabel("angle - baseline (deg)")
                ax.legend(fontsize=8, loc="upper right")
            d0 = D[:, w0].mean(1)
            dd = d0.mean() / d0.std(ddof=1)
            axd.axvspan(0, 100, color="0.9", zorder=0)
            axd.plot(TAU * 1000, D.mean(0), color=col, lw=2)
            axd.fill_between(TAU * 1000, D.mean(0) - _sem(D), D.mean(0) + _sem(D), color=col, alpha=0.25, lw=0)
            axd.axhline(0, color="0.4", lw=0.6)
            axd.axvline(0, color="0.5", lw=0.6)
            axd.set_ylim(-4, 8)
            flag = abs(dd) >= 0.2
            axd.text(0.97, 0.95, f"0-100 ms: {d0.mean():+.1f} deg, d = {dd:+.2f}" + ("  > 0.2" if flag else ""),
                     transform=axd.transAxes, ha="right", va="top", fontsize=8.5,
                     color="#c0392b" if flag else "0.2", weight="bold" if flag else "normal")
            if ci == 0:
                axd.set_ylabel("real - pseudo (deg)")
            if 2 * vi + 1 == 3:
                axd.set_xlabel("time from event (ms)")
    fig.suptitle("Fig 4. Did matching work? Whisker angle around the event, real (solid) vs pseudo (dashed), mean +- SEM over pairs; "
                 "grey band = 0-100 ms response window; d = mean / SD of the per-pair differences (limit 0.2)",
                 fontsize=10, y=1.0)
    fig.tight_layout()
    _save(fig, out_dir, "fig4_aligned_angle")
    return fig


# ============================================================================ Fig 5
def fig5_funnel(ds, events, out_dir=None):
    """Where did the data go? Active contacts -> 100 ms rule -> usable -> matched (tier 1, +tier 2) -> kept cells."""
    m = ds.metadata
    both = set(m[m.Sweep_Type == "active touch"].Cell_ID) & set(m[m.Sweep_Type == "free whisking"].Cell_ID)
    sweeps = m[m.Cell_ID.isin(both) & (m.Sweep_Type == "active touch")].sweep_index.astype(int)
    n_contacts = n_rule = 0
    for sid in sweeps:
        a = ds.h5[f"sweep_{sid:04d}"]["active_contact_times"][()]
        n_contacts += len(a)
        n_rule += real_touch_onsets(SimpleNamespace(active_contact_times=a)).size
    real = events[events.event_type == "real"]
    n_usable = len(real)
    n_t1 = int((real.tier == 1).sum())
    n_t2 = int((real.tier == 2).sum())
    keep = kept_cells(events)
    n_kept = int(real[real.cell_name.isin(keep) & real.pair_id.notna()].shape[0])
    steps = [("all active contacts\n(%d cells with both sweep types)" % len(both), n_contacts, None),
             ("touches passing the 100 ms rule", n_rule, None),
             ("usable (+-200 ms inside the sweep,\nangle valid)", n_usable, None),
             ("matched in tier 1", n_t1, None),
             ("matched in tier 1 + tier 2", n_t1 + n_t2, n_t1),
             ("pairs in cells with >= %d pairs\n(%d cells kept)" % (MIN_PAIRS_PER_CELL, len(keep)), n_kept, None)]
    fig = plt.figure(figsize=(13, 7.2))
    ax = fig.add_axes([0.25, 0.42, 0.7, 0.5])
    ys = np.arange(len(steps))[::-1]
    for y, (lab, n, inner) in zip(ys, steps):
        ax.barh(y, n, color="#7f8c8d" if y == ys[0] else "#34495e", height=0.7)
        if inner is not None:
            ax.barh(y, inner, color="#2980b9", height=0.7)
            ax.barh(y, n - inner, left=inner, color="#e67e22", height=0.7)
            ax.text(inner / 2, y, "tier 1", ha="center", va="center", color="w", fontsize=8)
        extra = f" = {inner} (tier 1, blue) + {n - inner} (tier 2, orange)" if inner is not None else ""
        ax.text(n + 40, y, f"{n}  ({100 * n / n_contacts:.0f}%){extra}", va="center", fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels([s[0] for s in steps], fontsize=9)
    ax.set_xlim(0, n_contacts * 1.18)
    ax.set_xlabel("number of events (percent of all active contacts)")
    ax.set_title("Fig 5. Where did the data go? (Version A)", fontsize=11, loc="left")
    rows = []
    kept_pairs = real[real.cell_name.isin(keep) & real.pair_id.notna()]
    for c in CLASS_ORDER + ["ALL"]:
        r = real if c == "ALL" else real[real.cell_type == c]
        cells_c = r.cell_name.nunique()
        kc = len(set(r.cell_name) & keep)
        rows.append([c, cells_c, len(r), int((r.tier == 1).sum()), int((r.tier == 2).sum()), int(r.pair_id.isna().sum()),
                     kc, int(r[r.cell_name.isin(keep) & r.pair_id.notna()].shape[0])])
    axt = fig.add_axes([0.08, 0.04, 0.87, 0.28])
    axt.axis("off")
    t = axt.table(cellText=rows, colLabels=["class", "cells", "usable touches", "pairs tier 1", "pairs tier 2",
                                            "unmatched", "cells kept", "pairs in kept cells"], loc="center",
                  cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.5)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("0.7")
        if i == 0:
            cell.set_facecolor("#e8e8e8")
            cell.set_text_props(weight="bold")
    _save(fig, out_dir, "fig5_funnel")
    return fig


# ============================================================================ Fig 6
def fig6_cells_kept(events, out_dir=None, min_pairs=MIN_PAIRS_PER_CELL):
    """Matched pairs per cell, sorted, per class; kept cells in the class color, dropped cells grey."""
    n = pairs_per_cell(events)
    ctype = events.drop_duplicates("cell_name").set_index("cell_name").cell_type
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.4), gridspec_kw=dict(width_ratios=[60, 22, 36, 8]), sharey=True)
    for ax, c in zip(axs, CLASS_ORDER):
        s = n[ctype[n.index] == c].sort_values(ascending=False)
        colors = [_class_color(c) if v >= min_pairs else "0.75" for v in s.values]
        ax.bar(np.arange(len(s)), s.values, color=colors, width=0.85)
        ax.axhline(min_pairs, color="#c0392b", ls="--", lw=1)
        kept = int((s >= min_pairs).sum())
        ax.set_title(f"{c}: {kept} of {len(s)} cells kept, {int(s[s >= min_pairs].sum())} pairs", fontsize=9.5, loc="left")
        ax.set_xlabel("cells, sorted")
        ax.set_xticks([])
        if c == "EXC":
            ax.set_ylabel("matched pairs per cell")
            ax.text(len(s) - 1, min_pairs + 1.5, f"{min_pairs} pairs", color="#c0392b", fontsize=8, ha="right")
    fig.suptitle("Fig 6. Which cells were kept? (Version A; grey = dropped, fewer than %d pairs)" % min_pairs, fontsize=10.5, y=1.02)
    fig.tight_layout()
    _save(fig, out_dir, "fig6_cells_kept")
    return fig
