"""Part 4 (Person 2): Vm and spike responses to real touches and matched pseudo-touches.

For every event of the frozen event table (``Results/events_all.pkl``) we cut the
subthreshold Vm (APs removed with the course functions) and the spike vector from
-200 to +200 ms around the event, and measure, exactly as in Part 3:

    delta Vm = mean Vm (0..100 ms) - mean Vm (-50..0 ms)            [mV]
    delta FR = spikes (0..100 ms)/0.1 s - spikes (-50..0 ms)/0.05 s  [Hz]

Per pair: touch-specific = real - pseudo. Per cell: mean over its matched pairs
(the mean of the per-pair deltas equals the delta of the averaged trace, as in Part 3).

Validation 1 (``validate_part3``): the same cutting code applied to real touches selected
with the Part 3 rule (200 ms gap) must reproduce the Part 3 per-class means.

CLI (run from the project root):
    python src/bio482/part4/responses.py --validate     # validation 1
    python src/bio482/part4/responses.py --pairs        # version A and B responses
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bio482.ap_detection import cut_aps, detect_aps, times_to_vector  # noqa: E402
from bio482.io import Bio482Dataset  # noqa: E402

DATA_DIR = ROOT / "converted_data"
RESULTS_DIR = ROOT / "Results"

PRE, POST = 0.2, 0.2                 # epoch -200..+200 ms (s)
BASE_WIN = (-0.05, 0.0)              # baseline window (s)
RESP_WIN = (0.0, 0.1)                # response window (s)
MIN_PAIRS = 10                       # cell inclusion (Person 1's rule)

# Part 3 reference (Python Part 3 notebook, cells with >= 3 onsets): mean delta Vm (mV), delta FR (Hz)
PART3_REF = {"EXC": (66, 2.85, 1.98), "PV": (21, 2.71, 45.84), "VIP": (8, 1.20, 13.77), "SST": (37, 0.62, 10.06)}


# ----------------------------------------------------------------------------- basic blocks
def prepare_sweep(ds: Bio482Dataset, sweep_id: int, vm_deriv_thrs: float):
    """Subthreshold Vm (V) and spike vector of one sweep (Part 3 recipe)."""
    sw = ds.get_sweep(int(sweep_id))
    sr = float(ds.metadata.loc[ds.metadata.sweep_index == sweep_id,
                               "Sweep_MembranePotential_SamplingRate"].iloc[0])
    vm = np.asarray(sw.membrane_potential, dtype=float)
    ap = detect_aps(vm, sr, vm_deriv_thrs)
    if ap.shape[0] > 0:
        vm_sub = cut_aps(vm, sr, ap[:, 2], ap[:, 0])
        ap_vect = times_to_vector(ap[:, 2], sr, vm_sub.size)
    else:
        vm_sub, ap_vect = vm, np.zeros(vm.size)
    return vm_sub, ap_vect, sr, sw


N_EDGE = 0  # events whose epoch starts exactly at the first sample (shifted by one sample)


def cut_at(signal, sr, times_s):
    """Epochs (n_samples, n_events) around arbitrary times, in the order given.

    Same sample indexing as the course ``event_triggered_signal`` (Part 3), which needs
    pt1 > 0: an event at exactly t = 0.2 s (pt1 = 0, allowed by the event table) is cut
    from the first sample instead, i.e. shifted by one sample (0.05 ms). Raises if an
    epoch falls outside the sweep."""
    global N_EDGE
    signal = np.asarray(signal, dtype=float).ravel()
    times_s = np.asarray(times_s, dtype=float)
    seg_len = int(np.ceil((PRE + POST) * sr))
    out = np.empty((seg_len, times_s.size))
    for j, t in enumerate(times_s):
        pt1 = int(np.ceil((t - PRE) * sr))  # MATLAB 1-based, as in event_triggered_signal
        if pt1 == 0:
            pt1, N_EDGE = 1, N_EDGE + 1
        if pt1 < 1 or pt1 + seg_len - 1 >= signal.size:
            raise ValueError(f"epoch at t = {t} s outside the sweep")
        out[:, j] = signal[pt1 - 1: pt1 - 1 + seg_len]
    return out


def _idx(win, sr):
    """Same sample convention as the Part 3 notebook (_level_mean / _level_rate)."""
    a = round((win[0] + PRE) * sr + 1)
    b = round((win[1] + PRE) * sr)
    return slice(a - 1, b)


def deltas(vm_epochs, ap_epochs, sr):
    """Per-event delta Vm (mV) and delta FR (Hz)."""
    b, r = _idx(BASE_WIN, sr), _idx(RESP_WIN, sr)
    dvm = (vm_epochs[r].mean(0) - vm_epochs[b].mean(0)) * 1000
    dfr = ap_epochs[r].sum(0) / (RESP_WIN[1] - RESP_WIN[0]) - ap_epochs[b].sum(0) / (BASE_WIN[1] - BASE_WIN[0])
    return dvm, dfr


# ----------------------------------------------------------------------------- validation 1
def part3_onsets(contacts: np.ndarray, sweep_len_s: float) -> np.ndarray:
    """Part 3 rule: duration > 0.1 ms, gap > 200 ms from previous offset (from t=0 for the
    first), +-200 ms epoch inside the sweep (as event_triggered_signal does)."""
    keep = []
    for i, (on, off) in enumerate(contacts):
        iti = on if i == 0 else on - contacts[i - 1, 1]
        if off - on > 1e-4 and iti > 0.2:
            keep.append(on)
    keep = np.asarray(keep)
    return keep[(keep - PRE > 0) & (keep + POST < sweep_len_s)] if keep.size else keep


def validate_part3(ds: Bio482Dataset) -> pd.DataFrame:
    md = ds.metadata
    rows = []
    at = md[md.Sweep_Type == "active touch"]
    for cell, g in at.groupby("Cell_ID", sort=False):
        thr = g.Cell_APThreshold_Slope.iloc[0]
        dvm_all, dfr_all, vm_tr = [], [], []
        for sid in g.sweep_index:
            vm_sub, ap_vect, sr, sw = prepare_sweep(ds, sid, thr)
            c = np.asarray(sw.active_contact_times, dtype=float).reshape(-1, 2)
            if c.size == 0:
                continue
            t = part3_onsets(c, vm_sub.size / sr)
            t = t[[_inside(x, vm_sub.size, sr) for x in t]] if t.size else t
            if t.size == 0:
                continue
            dvm, dfr = deltas(cut_at(vm_sub, sr, t), cut_at(ap_vect, sr, t), sr)
            dvm_all.append(dvm); dfr_all.append(dfr)
        n = int(sum(x.size for x in dvm_all))
        rows.append({"cell_name": cell, "cell_type": g.Cell_Type.iloc[0], "n_events": n,
                     "dvm_mV": np.concatenate(dvm_all).mean() if n >= 3 else np.nan,
                     "dfr_Hz": np.concatenate(dfr_all).mean() if n >= 3 else np.nan})
    return pd.DataFrame(rows)


def _inside(t, n, sr):
    pt1 = int(np.ceil((t - PRE) * sr))
    return pt1 > 0 and pt1 + int(np.ceil((PRE + POST) * sr)) - 1 < n


# ----------------------------------------------------------------------------- pairs
def load_events(version: str = "A"):
    sfx = "" if version == "A" else "_B"
    ev = pd.read_pickle(RESULTS_DIR / f"events_all{sfx}.pkl")
    summ = pd.read_csv(RESULTS_DIR / f"matching_summary_cells{sfx}.csv")
    kept = set(summ.loc[summ.kept.astype(bool), "cell_name"])
    ev = ev[ev.cell_name.isin(kept) & ev.pair_id.notna()].copy()
    return ev, kept


def pair_responses(ds: Bio482Dataset, version: str = "A"):
    """Per-pair responses and per-cell averaged traces for one matching version."""
    ev, kept = load_events(version)
    md = ds.metadata
    thr_of = md.groupby("Cell_ID").Cell_APThreshold_Slope.first()
    pair_rows, cell_rows = [], []
    t0 = time.time()
    for k, (cell, g) in enumerate(ev.groupby("cell_name", sort=True)):
        thr = thr_of[cell]
        res = {}  # (event_type, pair_id) -> (dvm, dfr, vm_trace, ap_trace)
        for sid, gs in g.groupby("sweep_id"):
            vm_sub, ap_vect, sr, _ = prepare_sweep(ds, sid, thr)
            vm_ep, ap_ep = cut_at(vm_sub, sr, gs.t_s.values), cut_at(ap_vect, sr, gs.t_s.values)
            dvm, dfr = deltas(vm_ep, ap_ep, sr)
            for j, (et, pid) in enumerate(zip(gs.event_type, gs.pair_id)):
                res[(et, int(pid))] = (dvm[j], dfr[j], vm_ep[:, j], ap_ep[:, j])
        real = g[g.event_type == "real"].set_index("pair_id")
        pids = sorted(int(p) for p in real.index)
        for pid in pids:
            r, p = res[("real", pid)], res[("pseudo", pid)]
            row = real.loc[pid]
            pair_rows.append({
                "cell_name": cell, "cell_type": row.cell_type, "pair_id": pid, "tier": int(row.tier),
                "dvm_real_mV": r[0], "dvm_pseudo_mV": p[0], "dvm_touch_mV": r[0] - p[0],
                "dfr_real_Hz": r[1], "dfr_pseudo_Hz": p[1], "dfr_touch_Hz": r[1] - p[1],
                "post_angle_diff_deg": row.post_angle_diff_deg, "contact_dur_s": row.contact_dur_s,
            })
        vm_r = np.mean([res[("real", q)][2] for q in pids], 0)
        vm_p = np.mean([res[("pseudo", q)][2] for q in pids], 0)
        ap_r = np.mean([res[("real", q)][3] for q in pids], 0)
        ap_p = np.mean([res[("pseudo", q)][3] for q in pids], 0)
        cell_rows.append({"cell_name": cell, "cell_type": g.cell_type.iloc[0], "n_pairs": len(pids),
                          "SR_Vm": sr, "Vm_avg_real": vm_r, "Vm_avg_pseudo": vm_p,
                          "AP_avg_real": ap_r, "AP_avg_pseudo": ap_p})
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(kept)} cells ({time.time() - t0:.0f} s)", flush=True)

    pairs = pd.DataFrame(pair_rows)
    per_cell = pairs.groupby(["cell_name", "cell_type"], sort=False)[
        ["dvm_real_mV", "dvm_pseudo_mV", "dvm_touch_mV", "dfr_real_Hz", "dfr_pseudo_Hz", "dfr_touch_Hz"]
    ].mean().reset_index()
    traces = pd.DataFrame(cell_rows)
    per_cell = per_cell.merge(traces, on=["cell_name", "cell_type"])
    anat = md.groupby("Cell_ID")[["Cell_Layer", "Cell_Depth", "Cell_Anatomy_1", "Cell_Anatomy_2"]].first()
    per_cell = per_cell.merge(anat, left_on="cell_name", right_index=True, how="left")
    print(f"version {version}: {per_cell.shape[0]} cells, {pairs.shape[0]} pairs "
          f"({N_EDGE} events so far cut one sample late because they sit at t = 0.2 s)")
    print(per_cell.groupby("cell_type").agg(cells=("cell_name", "size"), pairs=("n_pairs", "sum")))
    return pairs, per_cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--pairs", action="store_true")
    a = ap.parse_args()
    ds = Bio482Dataset(DATA_DIR)
    if a.validate:
        v = validate_part3(ds)
        v.to_csv(RESULTS_DIR / "validation1_part3.csv", index=False)
        ok = v.dropna()
        print("\nValidation 1: Part 3 reproduced by responses.py (mean over cells)")
        print(f"{'class':5s} {'N':>4s} {'ref N':>6s} {'dVm':>7s} {'ref':>6s} {'dFR':>7s} {'ref':>6s}")
        for c, (n_ref, vm_ref, fr_ref) in PART3_REF.items():
            s = ok[ok.cell_type == c]
            print(f"{c:5s} {len(s):4d} {n_ref:6d} {s.dvm_mV.mean():7.2f} {vm_ref:6.2f} {s.dfr_Hz.mean():7.2f} {fr_ref:6.2f}")
    if a.pairs:
        for version in ("A", "B"):
            pairs, per_cell = pair_responses(ds, version)
            with open(RESULTS_DIR / f"responses_{version}.pkl", "wb") as f:
                pickle.dump({"pairs": pairs, "cells": per_cell}, f)
            pairs.to_csv(RESULTS_DIR / f"responses_pairs_{version}.csv", index=False)
            per_cell.drop(columns=[c for c in per_cell if c.endswith(("_real", "_pseudo")) and "avg" in c]).to_csv(
                RESULTS_DIR / f"responses_cells_{version}.csv", index=False)
    ds.close()


if __name__ == "__main__":
    main()
