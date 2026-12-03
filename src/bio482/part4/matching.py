"""Part 4: real touches and matched pseudo-touches (validation version, a few cells).

For each real touch (active-contact onset, no other contact in the previous MIN_GAP_S) we look
for ONE pseudo-touch in the same cell, taken from free-whisking sweeps and from whisking
without touch inside the touch sweeps. Tolerances are fixed constants (no silent widening):
a touch without a candidate stays unmatched.

Conventions: time in seconds from sweep start, angle in deg, velocity in deg/s, phase in rad
(0 = peak protraction, -pi..0 = forward). "No touch" excludes active AND passive contacts.
"""
from __future__ import annotations

import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bio482.io import Bio482Dataset
from bio482.part4.whisker_kinematics import circ_diff, compute_kinematics, sample_at

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MIN_GAP_S = 0.1            # real touch: gap from previous contact offset (Part 3 ITI rule, relaxed)
MIN_EVENT_DUR_S = 1e-4     # same as Part 3 MIN_EVENT_DUR
CONTACT_MARGIN_S = 0.1     # pseudo: no contact (active or passive) within +-this
MIN_PSEUDO_SPACING_S = 0.1
GRID_STEP_S = 0.01         # candidate times every 10 ms
EPOCH_S = 0.2              # event must have +-EPOCH_S inside the sweep (as in Part 3 epochs)
SEED = 0
BASELINE_WIN_S = (-0.2, -0.1)   # baseline angle = mean smoothed angle in this window before the event


@dataclass(frozen=True)
class Tier:
    phase_tol_rad: float
    amp_tol_rel: float
    vel_tol_rel: float   # |v_pseudo - v_real| <= tol * |v_real|, same sign


TIER1 = Tier(0.25, 0.25, 0.25)
TIER2 = Tier(0.5, 0.35, 0.35)


@dataclass(frozen=True)
class MatchConfig:
    name: str
    tiers: tuple = (TIER1, TIER2)           # tier 2 only for touches unmatched after tier 1
    baseline_tol_deg: float | None = None   # None = baseline angle not matched


VERSION_A = MatchConfig("A")
VERSION_B = MatchConfig("B", baseline_tol_deg=2.0)   # sensitivity check: Version A (both tiers) + baseline angle


EVENT_COLUMNS = ["cell_name", "cell_type", "sweep_id", "sweep_type", "event_type", "t_s",
                 "phase_rad", "amplitude_deg", "angle_deg", "velocity_deg_s", "pair_id", "tier"]
EXTRA_COLUMNS = ["contact_dur_s", "post_angle_diff_deg"]


# ----------------------------------------------------------------------------- sweep helpers
def _as_intervals(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a.reshape(-1, 2) if a.size else np.empty((0, 2))


def all_contacts(sw) -> np.ndarray:
    """Active and passive contact intervals (n, 2), seconds."""
    return np.vstack([_as_intervals(sw.active_contact_times), _as_intervals(sw.passive_contact_times)])


def in_intervals(t, iv, margin=0.0) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    m = np.zeros(t.shape, bool)
    for a, b in iv:
        m |= (t >= a - margin) & (t <= b + margin)
    return m


def whisking_without_touch_s(sw, duration_s: float) -> float:
    """Seconds inside whisking intervals with neither active nor passive contact (no margin)."""
    t = np.arange(0.0, duration_s, 0.001)
    m = in_intervals(t, _as_intervals(sw.whisking_times)) & ~in_intervals(t, all_contacts(sw))
    return float(m.sum() / 1000.0)


def real_touch_onsets(sw) -> np.ndarray:
    """Active-contact onsets (s): duration > MIN_EVENT_DUR_S and gap from the previous active
    contact's offset (from t=0 for the first) > MIN_GAP_S. Same ITI definition as Part 3."""
    ev = _as_intervals(sw.active_contact_times)
    if ev.shape[0] == 0:
        return np.empty(0)
    prev_off = np.concatenate(([0.0], ev[:-1, 1]))
    keep = ((ev[:, 1] - ev[:, 0]) > MIN_EVENT_DUR_S) & ((ev[:, 0] - prev_off) > MIN_GAP_S)
    return ev[keep, 0]


# ----------------------------------------------------------------------------- per-cell data
def load_cell(ds: Bio482Dataset, cell_id: str) -> list[dict]:
    """Kinematics and event times for every active-touch / free-whisking sweep of one cell."""
    out = []
    rows = ds.metadata[(ds.metadata.Cell_ID == cell_id)
                       & ds.metadata.Sweep_Type.isin(["active touch", "free whisking"])]
    for _, r in rows.iterrows():
        sw = ds.get_sweep(int(r.sweep_index))
        kin = compute_kinematics(sw.whisker_angle, r.Sweep_WhiskerAngle_SamplingRate)
        out.append(dict(sweep_id=int(r.sweep_index), sweep_type=r.Sweep_Type, kin=kin,
                        duration_s=float(kin.t[-1]), whisking=_as_intervals(sw.whisking_times),
                        contacts=all_contacts(sw), onsets=real_touch_onsets(sw),
                        active=_as_intervals(sw.active_contact_times)))
    return out


def cell_summary(ds: Bio482Dataset, cell_id: str) -> dict:
    """Cheap per-cell counts (no kinematics): touches (100 ms rule) and seconds of pseudo pool."""
    rows = ds.metadata[(ds.metadata.Cell_ID == cell_id)
                       & ds.metadata.Sweep_Type.isin(["active touch", "free whisking"])]
    n_touch = free_s = wnt_s = 0.0
    for _, r in rows.iterrows():
        sw = ds.get_sweep(int(r.sweep_index))
        T = sw.whisker_angle.size / r.Sweep_WhiskerAngle_SamplingRate
        if r.Sweep_Type == "active touch":
            n_touch += real_touch_onsets(sw).size
            wnt_s += whisking_without_touch_s(sw, T)
        else:
            free_s += whisking_without_touch_s(sw, T)
    return dict(cell_name=cell_id, cell_type=rows.Cell_Type.iloc[0], n_touch_100ms=int(n_touch),
                free_whisking_s=free_s, whisk_no_touch_in_touch_sweeps_s=wnt_s,
                pool_s=free_s + wnt_s)


def select_validation_cells(ds: Bio482Dataset, n_per_type=(("EXC", 2), ("PV", 1), ("SST", 1), ("VIP", 1)),
                            min_touch=30, min_pool_s=15.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells with both sweep types, >= min_touch touches and >= min_pool_s of whisking without
    touch (free + in touch sweeps). Within each class take the highest touches x pool seconds."""
    m = ds.metadata
    both = sorted(set(m[m.Sweep_Type == "active touch"].Cell_ID) & set(m[m.Sweep_Type == "free whisking"].Cell_ID))
    summ = pd.DataFrame([cell_summary(ds, c) for c in both])
    print(f"[select] cells with both sweep types: {len(summ)}")
    ok = summ[(summ.n_touch_100ms >= min_touch) & (summ.pool_s >= min_pool_s)].copy()
    ok["score"] = ok.n_touch_100ms * ok.pool_s
    print("[select] qualifying cells per class:", ok.groupby("cell_type").size().to_dict())
    chosen = []
    for ct, n in n_per_type:
        top = ok[ok.cell_type == ct].sort_values("score", ascending=False).head(n)
        if len(top) < n:
            print(f"[select] WARNING: only {len(top)} of {n} requested {ct} cells qualify")
        chosen.append(top)
    return pd.concat(chosen), summ


# ----------------------------------------------------------------------------- matching
def baseline_angle(kin, t) -> np.ndarray:
    """Mean smoothed angle in BASELINE_WIN_S relative to each time t (s)."""
    csum = np.concatenate(([0.0], np.cumsum(kin.angle)))
    t = np.asarray(t, dtype=float)
    i0 = np.clip(np.round((t + BASELINE_WIN_S[0]) * kin.fs).astype(int), 0, kin.angle.size - 1)
    i1 = np.clip(np.round((t + BASELINE_WIN_S[1]) * kin.fs).astype(int), i0 + 1, kin.angle.size)
    return (csum[i1] - csum[i0]) / (i1 - i0)


def _events_frame(s: dict, t: np.ndarray, keep_extra=None) -> pd.DataFrame:
    k = sample_at(s["kin"], t)
    v = k["valid"] if keep_extra is None else (k["valid"] & keep_extra)
    return pd.DataFrame(dict(sweep_id=s["sweep_id"], sweep_type=s["sweep_type"], t_s=t[v],
                             phase_rad=k["phase_rad"][v], amplitude_deg=k["amplitude_deg"][v],
                             angle_deg=k["angle_deg"][v], velocity_deg_s=k["velocity_deg_s"][v],
                             baseline_angle_deg=baseline_angle(s["kin"], t)[v]))


def _candidates(sweeps: list[dict]) -> pd.DataFrame:
    """Pseudo-touch candidate moments: 10 ms grid inside whisking, >= CONTACT_MARGIN_S from any
    contact (active or passive), valid angle, with +-EPOCH_S inside the sweep."""
    parts = []
    for s in sweeps:
        t = np.arange(EPOCH_S, s["duration_s"] - EPOCH_S, GRID_STEP_S)
        t = t[in_intervals(t, s["whisking"]) & ~in_intervals(t, s["contacts"], margin=CONTACT_MARGIN_S)]
        if t.size:
            parts.append(_events_frame(s, t))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _real_events(sweeps: list[dict]) -> pd.DataFrame:
    parts = []
    for s in sweeps:
        t = s["onsets"]
        if t.size:
            parts.append(_events_frame(s, t, (t >= EPOCH_S) & (t <= s["duration_s"] - EPOCH_S)))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _tier_scores(r, cand_arr, tier: Tier, baseline_tol):
    """Candidate mask and combined score (root of summed squared differences, each divided by its
    tolerance) for one real touch."""
    c_ph, c_amp, c_vel, c_base = cand_arr
    dph = np.abs(circ_diff(c_ph, r.phase_rad)) / tier.phase_tol_rad
    dam = np.abs(c_amp - r.amplitude_deg) / max(r.amplitude_deg, 1e-9) / tier.amp_tol_rel
    dve = np.abs(c_vel - r.velocity_deg_s) / max(abs(r.velocity_deg_s), 1e-9) / tier.vel_tol_rel
    m = (dph <= 1) & (dam <= 1) & (dve <= 1) & (np.sign(c_vel) == np.sign(r.velocity_deg_s))
    sq = dph ** 2 + dam ** 2 + dve ** 2
    if baseline_tol is not None:
        dba = np.abs(c_base - r.baseline_angle_deg) / baseline_tol
        m &= dba <= 1
        sq = sq + dba ** 2
    return m, np.sqrt(sq)


def match_cell(sweeps: list[dict], cell_name: str, cell_type: str, cfg: MatchConfig,
               rng: np.random.Generator, pair_start: int = 0):
    """Return (event table, stats dict). One pseudo per real touch: the candidate with the smallest
    combined score among those within the tolerances and >= MIN_PSEUDO_SPACING_S from pseudos already
    chosen in the same sweep. Tiers run in order; tier k+1 only sees touches still unmatched. Inside a
    tier, touches with fewest candidates go first (ties broken with rng). No tolerance is widened."""
    real = _real_events(sweeps)
    n_raw = int(sum(s["onsets"].size for s in sweeps))
    if real.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS), dict(
            version=cfg.name, cell_name=cell_name, cell_type=cell_type, n_onsets_100ms=n_raw, n_real=0,
            n_matched_t1=0, n_matched_t2=0, n_unmatched=0, min_cand_t1=0, median_cand_t1=np.nan, n_pool=0,
            pseudo_from_free=0, pseudo_from_touch=0)
    cand = _candidates(sweeps)
    cand_arr = (cand.phase_rad.values, cand.amplitude_deg.values, cand.velocity_deg_s.values,
                cand.baseline_angle_deg.values)

    chosen_t: dict[int, list[float]] = {}
    pseudo_of: dict[int, tuple[int, int]] = {}      # real row -> (candidate row, tier)
    n_cand_t1 = None
    for k, tier in enumerate(cfg.tiers, start=1):
        todo = [i for i in range(len(real)) if i not in pseudo_of]
        sc = {i: _tier_scores(real.iloc[i], cand_arr, tier, cfg.baseline_tol_deg) for i in todo}
        n_cand = np.array([sc[i][0].sum() for i in todo], dtype=int)
        if k == 1:
            n_cand_t1 = n_cand
        order = np.lexsort((rng.random(len(todo)), n_cand))
        for o in order:
            i = todo[o]
            m, cost = sc[i]
            idx = np.flatnonzero(m)
            idx = idx[np.argsort(cost[idx], kind="stable")]
            for j in idx:
                sid, t = cand.sweep_id.iat[j], cand.t_s.iat[j]
                if all(abs(t - u) >= MIN_PSEUDO_SPACING_S for u in chosen_t.get(sid, [])):
                    chosen_t.setdefault(sid, []).append(t)
                    pseudo_of[i] = (j, k)
                    break

    rows, pid = [], pair_start
    for i in range(len(real)):
        r = real.iloc[i]
        if i in pseudo_of:
            j, tr = pseudo_of[i]
            c = cand.iloc[j]
            rows.append([cell_name, cell_type, r.sweep_id, r.sweep_type, "real", r.t_s, r.phase_rad,
                         r.amplitude_deg, r.angle_deg, r.velocity_deg_s, pid, tr])
            rows.append([cell_name, cell_type, c.sweep_id, c.sweep_type, "pseudo", c.t_s, c.phase_rad,
                         c.amplitude_deg, c.angle_deg, c.velocity_deg_s, pid, tr])
            pid += 1
        else:
            rows.append([cell_name, cell_type, r.sweep_id, r.sweep_type, "real", r.t_s, r.phase_rad,
                         r.amplitude_deg, r.angle_deg, r.velocity_deg_s, pd.NA, pd.NA])
    ev = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    for col in ("pair_id", "tier"):
        ev[col] = pd.array([None if pd.isna(x) else int(x) for x in ev[col]], dtype="Int64")

    n1 = sum(1 for _, k in pseudo_of.values() if k == 1)
    n2 = sum(1 for _, k in pseudo_of.values() if k == 2)
    stats = dict(version=cfg.name, cell_name=cell_name, cell_type=cell_type, n_onsets_100ms=n_raw,
                 n_real=len(real), n_matched_t1=n1, n_matched_t2=n2, n_unmatched=len(real) - n1 - n2,
                 min_cand_t1=int(n_cand_t1.min()), median_cand_t1=float(np.median(n_cand_t1)), n_pool=len(cand),
                 pseudo_from_free=int(((ev.event_type == "pseudo") & (ev.sweep_type == "free whisking")).sum()),
                 pseudo_from_touch=int(((ev.event_type == "pseudo") & (ev.sweep_type == "active touch")).sum()))
    return ev, stats


def cell_rng(cell_name: str, seed: int = SEED) -> np.random.Generator:
    """Per-cell generator: a cell's matching does not depend on which other cells are run."""
    return np.random.default_rng([seed, zlib.crc32(cell_name.encode())])


POST_WIN_S = (0.0, 0.1)


def add_extra_columns(ev: pd.DataFrame, ang: np.ndarray, tau: np.ndarray, sweeps: list[dict]) -> pd.DataFrame:
    """contact_dur_s: active-contact duration (offset - onset) of the real touch; post_angle_diff_deg:
    baseline-subtracted real - pseudo mean smoothed angle in POST_WIN_S. Both are set on the real and the
    pseudo row of a pair; post_angle_diff_deg is NA for unmatched touches (contact_dur_s is kept)."""
    ev = ev.copy()
    ev["contact_dur_s"] = np.nan
    ev["post_angle_diff_deg"] = np.nan
    if ev.empty:
        return ev
    act = {s["sweep_id"]: s["active"] for s in sweeps}
    real = ev.index[ev.event_type == "real"]
    for i in real:
        a = act[ev.at[i, "sweep_id"]]
        j = int(np.argmin(np.abs(a[:, 0] - ev.at[i, "t_s"])))
        assert abs(a[j, 0] - ev.at[i, "t_s"]) < 1e-6, "real touch onset not found in active contacts"
        ev.at[i, "contact_dur_s"] = a[j, 1] - a[j, 0]
    evb = add_baseline(ev, ang, tau)
    win = (tau >= POST_WIN_S[0] - 1e-9) & (tau <= POST_WIN_S[1] + 1e-9)
    post = ang[:, win].mean(1)
    post_bs = post - evb.baseline_angle_deg.values
    m = ev.pair_id.notna().values
    pid = ev.pair_id.values
    r_idx = {int(p): i for i, p in zip(np.flatnonzero(m & (ev.event_type == "real").values), pid[m & (ev.event_type == "real").values])}
    p_idx = {int(p): i for i, p in zip(np.flatnonzero((ev.event_type == "pseudo").values), pid[(ev.event_type == "pseudo").values])}
    for p, ir in r_idx.items():
        ip = p_idx[p]
        d = post_bs[ir] - post_bs[ip]
        ev.iloc[[ir, ip], ev.columns.get_loc("post_angle_diff_deg")] = d
        ev.iloc[ip, ev.columns.get_loc("contact_dur_s")] = ev.iloc[ir, ev.columns.get_loc("contact_dur_s")]
    return ev


def process_cell(ds: Bio482Dataset, cell_name: str, cell_type: str, cfg: MatchConfig, pair_start: int = 0,
                 sweeps: list[dict] | None = None):
    """Load (unless `sweeps` is given), match and compute the aligned angle for one cell.
    Returns (events, stats, angles, tau, sweeps)."""
    if sweeps is None:
        sweeps = load_cell(ds, cell_name)
    ev, st = match_cell(sweeps, cell_name, cell_type, cfg, cell_rng(cell_name), pair_start)
    ang, tau = aligned_angle({cell_name: sweeps}, ev) if len(ev) else (np.empty((0, 81)), np.arange(-0.2, 0.2001, 0.005))
    ev = add_extra_columns(ev, ang, tau, sweeps)
    print(f"[match {cfg.name}] {cell_name} ({cell_type}): touches={st['n_real']}, tier1={st['n_matched_t1']}, "
          f"tier2={st['n_matched_t2']}, unmatched={st['n_unmatched']}, tier-1 candidates per touch "
          f"min/median={st['min_cand_t1']}/{st['median_cand_t1']:.0f}, pseudo from free/touch sweeps="
          f"{st['pseudo_from_free']}/{st['pseudo_from_touch']}")
    return ev, st, ang, tau, sweeps


def run_cells(ds: Bio482Dataset, cells: pd.DataFrame, cfg: MatchConfig, keep_sweeps=False):
    events, stats, angs, kept, pair = [], [], [], {}, 0
    for c in cells.itertuples():
        try:
            ev, st, ang, tau, sweeps = process_cell(ds, c.cell_name, c.cell_type, cfg, pair)
        except Exception:
            print(f"[error] cell {c.cell_name}, pair_start={pair!r} {type(pair)}", flush=True)
            raise
        pair += st["n_matched_t1"] + st["n_matched_t2"]   # not ev.pair_id.max(): garbage on masked Int64
        events.append(ev); stats.append(st); angs.append(ang)
        if keep_sweeps:
            kept[c.cell_name] = sweeps
    return pd.concat(events, ignore_index=True), pd.DataFrame(stats), np.vstack(angs), tau, kept


# ----------------------------------------------------------------------------- match checks
def aligned_angle(loaded: dict, events: pd.DataFrame, half_s=0.2, step_s=0.005):
    """Smoothed whisker angle around each event: (n_events, n_t) and the time axis (s)."""
    tau = np.arange(-half_s, half_s + 1e-9, step_s)
    by_sweep = {(c, s["sweep_id"]): s["kin"] for c, ss in loaded.items() for s in ss}
    out = np.empty((len(events), tau.size))
    for n, e in enumerate(events.itertuples()):
        k = by_sweep[(e.cell_name, e.sweep_id)]
        out[n] = np.interp(e.t_s + tau, k.t, k.angle)
    return out, tau


def add_baseline(events: pd.DataFrame, ang: np.ndarray, tau: np.ndarray) -> pd.DataFrame:
    ev = events.reset_index(drop=True).copy()
    ev["baseline_angle_deg"] = ang[:, (tau >= BASELINE_WIN_S[0] - 1e-9) & (tau <= BASELINE_WIN_S[1] + 1e-9)].mean(1)
    return ev


def paired_table(events: pd.DataFrame) -> pd.DataFrame:
    """One row per matched pair: real and pseudo descriptors side by side (needs baseline_angle_deg)."""
    cols = ["cell_name", "cell_type", "sweep_id", "t_s", "phase_rad", "amplitude_deg", "angle_deg",
            "velocity_deg_s", "baseline_angle_deg", "tier"]
    r = events[(events.event_type == "real") & events.pair_id.notna()].set_index("pair_id")[cols]
    p = events[events.event_type == "pseudo"].set_index("pair_id")[cols]
    return r.join(p, lsuffix="_real", rsuffix="_pseudo")


FEATURES = [("phase_rad", "phase (rad)"), ("amplitude_deg", "cycle amplitude (deg)"),
            ("velocity_deg_s", "velocity (deg/s)"), ("baseline_angle_deg", "baseline angle -200..-100 ms (deg)")]


def _diff_real_minus_pseudo(d: pd.DataFrame, f: str) -> np.ndarray:
    a, b = d[f + "_real"].values, d[f + "_pseudo"].values
    return circ_diff(a, b) if f == "phase_rad" else a - b


def balance_table(events: pd.DataFrame) -> pd.DataFrame:
    """Median of per-pair (real - pseudo) for tier 1 pairs, tier 2 pairs and all pairs.
    `events` needs baseline_angle_deg (see add_baseline)."""
    from scipy.stats import wilcoxon
    pairs = paired_table(events)
    rows = []
    for g, d in (("tier 1", pairs[pairs.tier_real == 1]), ("tier 2", pairs[pairs.tier_real == 2]), ("all", pairs)):
        for f, _ in FEATURES:
            if len(d) == 0:
                continue
            diff = _diff_real_minus_pseudo(d, f)
            rows.append(dict(pairs=g, n=len(d), feature=f, median_real=np.median(d[f + "_real"]),
                             median_pseudo=np.median(d[f + "_pseudo"]), median_real_minus_pseudo=np.median(diff),
                             wilcoxon_p=wilcoxon(diff).pvalue if np.any(diff != 0) and len(d) > 1 else np.nan))
    return pd.DataFrame(rows)


def aligned_window_table(events: pd.DataFrame, ang: np.ndarray, tau: np.ndarray) -> pd.DataFrame:
    """Real - pseudo angle by window (raw and baseline-subtracted), paired over matched pairs."""
    from scipy.stats import wilcoxon
    ev = add_baseline(events, ang, tau)
    is_real = ((ev.event_type == "real") & ev.pair_id.notna()).values
    is_pseudo = (ev.event_type == "pseudo").values
    ra = dict(zip(ev.pair_id[is_real].astype(int), np.flatnonzero(is_real)))
    pa = dict(zip(ev.pair_id[is_pseudo].astype(int), np.flatnonzero(is_pseudo)))
    pids = sorted(ra)
    ir, ip = [ra[p] for p in pids], [pa[p] for p in pids]
    bsl = ev.baseline_angle_deg.values
    R, P = ang[ir], ang[ip]
    Rb, Pb = R - bsl[ir, None], P - bsl[ip, None]
    win = lambda X, a, b: X[:, (tau >= a - 1e-9) & (tau <= b + 1e-9)].mean(1)
    out = []
    for label, X, Y, wins in (("raw", R, P, ((-0.2, -0.1), (-0.1, 0.0), (0.0, 0.1), (0.1, 0.2))),
                              ("baseline-subtracted", Rb, Pb, ((0.0, 0.1), (0.1, 0.2)))):
        for a, b in wins:
            d = win(X, a, b) - win(Y, a, b)
            out.append(dict(angle=label, window_s=f"{a:+.1f}..{b:+.1f}", mean_real_minus_pseudo_deg=d.mean(),
                            sem=d.std(ddof=1) / np.sqrt(len(d)), wilcoxon_p=wilcoxon(d).pvalue, n_pairs=len(d)))
    return pd.DataFrame(out)


def make_checks(events: pd.DataFrame, ang: np.ndarray, tau: np.ndarray, out_dir: Path, tag: str,
                group_by: str = "cell", example: tuple | None = None):
    """Check figures for matched pairs. group_by 'cell' or 'class'. example = (cell_name, sweeps)
    adds figure 1 (angle trace with real and pseudo events). Returns (distribution table, window table)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import ks_2samp, wilcoxon

    out_dir.mkdir(parents=True, exist_ok=True)
    RC, PC = "#c0392b", "#2471a3"
    ev = add_baseline(events, ang, tau)
    pairs = paired_table(ev)
    key = "cell_name" if group_by == "cell" else "cell_type"
    order = list(dict.fromkeys(ev[key])) if group_by == "cell" else [c for c in ("EXC", "PV", "SST", "VIP") if c in set(ev.cell_type)]
    ctype = ev.drop_duplicates("cell_name").set_index("cell_name").cell_type

    # ---- 1. example cell
    if example is not None:
        cell, sweeps = example
        e_c = ev[(ev.cell_name == cell) & ev.pair_id.notna()]
        sw_by_id = {s["sweep_id"]: s for s in sweeps}
        best = {}
        for st in ("active touch", "free whisking"):
            q = e_c[(e_c.event_type == "pseudo") & (e_c.sweep_type == st)]
            if len(q):
                best[st] = q.sweep_id.value_counts().index[0]
        fig, axs = plt.subplots(2 * len(best), 1, figsize=(13, 4.2 * len(best)))
        axs = np.atleast_1d(axs)
        for n, (st, sid) in enumerate(best.items()):
            s, e, k = sw_by_id[sid], e_c[e_c.sweep_id == sid], sw_by_id[sid]["kin"]
            starts = np.arange(0, max(s["duration_s"] - 5, 0.25), 0.25)
            t0 = starts[np.argmax([((e.t_s >= a) & (e.t_s < a + 5)).sum() for a in starts])]
            t1 = t0 + 5
            ax, axp = axs[2 * n], axs[2 * n + 1]
            sel = (k.t >= t0) & (k.t <= t1)
            ax.plot(k.t[sel], k.angle[sel], "k", lw=1)
            for a, b in s["whisking"]:
                ax.axvspan(a, b, color="0.9", zorder=0)
            for a, b in s["contacts"]:
                ax.axvspan(a, b, ymin=0, ymax=0.06, color="k")
            for et, col, mk in (("real", RC, "v"), ("pseudo", PC, "o")):
                for tr, fill in ((1, col), (2, "none")):
                    q = e[(e.event_type == et) & (e.tier == tr) & (e.t_s >= t0) & (e.t_s <= t1)]
                    ax.plot(q.t_s, q.angle_deg, mk, mfc=fill, mec=col, ms=8, label=f"{et} tier {tr} (n={len(q)})")
                    axp.plot(q.t_s, q.phase_rad, mk, mfc=fill, mec=col, ms=6)
            ax.set_title(f"{tag} {cell} ({ctype[cell]}), {st} sweep {sid}: grey = whisking, black bars = contacts")
            ax.set_ylabel("angle (deg)"); ax.legend(loc="upper right", fontsize=7, ncol=2)
            axp.plot(k.t[sel], k.phase[sel], color="0.6", lw=0.8); axp.axhline(0, color="k", lw=.5)
            axp.set_ylabel("phase (rad)"); axp.set_xlabel("time (s)"); axp.set_xlim(t0, t1); ax.set_xlim(t0, t1)
        plt.tight_layout(); plt.savefig(out_dir / f"check1_example_{tag}.png", dpi=100); plt.close()

    # ---- 2. distributions real vs pseudo
    groups = [(g, pairs[pairs["cell_name_real" if group_by == "cell" else "cell_type_real"] == g]) for g in order] + [("ALL", pairs)]
    fig, axs = plt.subplots(len(groups), 4, figsize=(17, 2.4 * len(groups)), squeeze=False)
    rows = []
    for gi, (g, d) in enumerate(groups):
        for fi, (f, lab) in enumerate(FEATURES):
            a, b = d[f + "_real"].values, d[f + "_pseudo"].values
            diff = _diff_real_minus_pseudo(d, f)
            wp = wilcoxon(diff).pvalue if np.any(diff != 0) else np.nan
            rows.append(dict(group=g, feature=f, n_pairs=len(d), median_real=np.median(a), median_pseudo=np.median(b),
                             median_real_minus_pseudo=np.median(diff), wilcoxon_p=wp, ks_p=ks_2samp(a, b).pvalue))
            ax = axs[gi, fi]
            edges = np.linspace(-np.pi, np.pi, 25) if f == "phase_rad" else np.histogram_bin_edges(np.r_[a, b], 25)
            if f == "baseline_angle_deg" and group_by == "class":
                a, b = a - np.median(a), b - np.median(a)   # cells have different angle offsets: show relative values
                edges = np.linspace(-20, 20, 41)
            ax.hist(a, edges, density=True, alpha=.55, color=RC, label="real")
            ax.hist(b, edges, density=True, alpha=.55, color=PC, label="pseudo")
            ax.set_title(f"{g} n={len(d)}: diff(real-pseudo) {np.median(diff):.2f}, Wilcoxon p={wp:.2g}", fontsize=7)
            if gi == len(groups) - 1:
                ax.set_xlabel(lab if not (f == "baseline_angle_deg" and group_by == "class") else "baseline angle, centred (deg)")
            if gi == 0 and fi == 0:
                ax.legend()
    plt.suptitle(f"{tag}: real vs pseudo, matched pairs (all tiers)", y=1.0)
    plt.tight_layout(); plt.savefig(out_dir / f"check2_distributions_{tag}.png", dpi=100); plt.close()

    # ---- 3. mean angle aligned on event time
    is_real = ((ev.event_type == "real") & ev.pair_id.notna()).values
    is_pseudo = (ev.event_type == "pseudo").values
    ra = dict(zip(ev.pair_id[is_real].astype(int), np.flatnonzero(is_real)))
    pa = dict(zip(ev.pair_id[is_pseudo].astype(int), np.flatnonzero(is_pseudo)))
    pids = sorted(ra)
    ir, ip = [ra[p] for p in pids], [pa[p] for p in pids]
    bsl = ev.baseline_angle_deg.values
    R, P = ang[ir], ang[ip]
    Rb, Pb = R - bsl[ir, None], P - bsl[ip, None]
    grp_of = ev[key].values[ir]
    cell_of = ev.cell_name.values[ir]
    cells = list(dict.fromkeys(cell_of))
    sem = lambda x: x.std(0, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.zeros(x.shape[1])
    ng = len(order)
    fig, axs = plt.subplots(2, max(ng, 3), figsize=(3.6 * max(ng, 3), 6.5), squeeze=False)

    def cellmean_curve(X, mask):
        cm = np.array([X[mask & (cell_of == c)].mean(0) for c in dict.fromkeys(cell_of[mask])])
        return cm.mean(0), sem(cm)

    for n, g in enumerate(order):
        ax, m = axs[0, n], grp_of == g
        for X, Xb, col, lab in ((R, Rb, RC, "real"), (P, Pb, PC, "pseudo")):
            if group_by == "cell":
                mu, se = X[m].mean(0), sem(X[m]); yl = "angle (deg)"
            else:
                mu, se = cellmean_curve(Xb, m); yl = "angle - baseline (deg)"
            ax.plot(tau * 1000, mu, color=col, label=lab); ax.fill_between(tau * 1000, mu - se, mu + se, color=col, alpha=.25)
        ax.axvline(0, color="k", lw=.5)
        ax.set_title(f"{tag} {g} ({ctype[g]}), n={m.sum()}" if group_by == "cell" else f"{g}: {m.sum()} pairs, {len(set(cell_of[m]))} cells (cell means)", fontsize=8)
        ax.set_xlabel("time from event (ms)"); ax.set_ylabel(yl)
        if n == 0:
            ax.legend()
    for ax in axs[0, ng:]:
        ax.axis("off")
    ax = axs[1, 0]
    allm = np.ones(len(pids), bool)
    for Xb, col, lab in ((Rb, RC, "real"), (Pb, PC, "pseudo")):
        mu, se = cellmean_curve(Xb, allm)
        ax.plot(tau * 1000, mu, color=col, label=lab); ax.fill_between(tau * 1000, mu - se, mu + se, color=col, alpha=.25)
    ax.axvline(0, color="k", lw=.5); ax.set_title(f"all pairs, mean of {len(cells)} cell means: angle - baseline", fontsize=8)
    ax.set_xlabel("time from event (ms)"); ax.legend()
    for col_i, (D, ttl) in enumerate(((R - P, "raw angle"), (Rb - Pb, "baseline-subtracted angle"))):
        ax = axs[1, 1 + col_i]
        ax.plot(tau * 1000, D.mean(0), "k"); ax.fill_between(tau * 1000, D.mean(0) - sem(D), D.mean(0) + sem(D), color="k", alpha=.25)
        ax.axhline(0, color="0.5", lw=.5); ax.axvline(0, color="k", lw=.5)
        ax.set_title(f"real - pseudo, {ttl} (mean +- SEM, {len(pids)} pairs)", fontsize=8); ax.set_xlabel("time from event (ms)")
    for ax in axs[1, 3:]:
        ax.axis("off")
    plt.tight_layout(); plt.savefig(out_dir / f"check3_aligned_angle_{tag}.png", dpi=100); plt.close()
    return pd.DataFrame(rows), aligned_window_table(events, ang, tau)


# ----------------------------------------------------------------------------- script
def select_typical_cells(summ: pd.DataFrame, types=("EXC", "PV", "SST"), lo=10, hi=20) -> pd.DataFrame:
    """Per class, the cell with lo..hi touches whose touch count is closest to the middle of the
    range and whose pool seconds are closest to the class median pool seconds."""
    out = []
    for ct in types:
        cls = summ[summ.cell_type == ct]
        sub = cls[(cls.n_touch_100ms >= lo) & (cls.n_touch_100ms <= hi)].copy()
        if sub.empty:
            print(f"[select] no {ct} cell with {lo}-{hi} touches")
            continue
        med = cls.pool_s.median()
        sub["dist"] = abs(sub.n_touch_100ms - (lo + hi) / 2) / ((hi - lo) / 2) + abs(sub.pool_s - med) / med
        out.append(sub.sort_values("dist").head(1))
    return pd.concat(out)


MIN_PAIRS_PER_CELL = 10
TYPICAL3 = ("TK414_1", "TK485_3", "TK384_2")


def stage_8cells(ds):
    res, figs = PROJECT_ROOT / "Results", PROJECT_ROOT / "SavedFigures" / "part4"
    summ = pd.read_csv(res / "cell_summary_part4.csv")
    five, _ = select_validation_cells(ds)
    typical = summ[summ.cell_name.isin(TYPICAL3)]
    cells = pd.concat([five[["cell_name", "cell_type"]], typical[["cell_name", "cell_type"]]], ignore_index=True)
    print("[select] cells:", cells.cell_name.tolist())
    events, stats, ang, tau, kept = run_cells(ds, cells, VERSION_A, keep_sweeps=True)
    events.to_pickle(res / "events_8cells_tiered.pkl"); events.to_csv(res / "events_8cells_tiered.csv", index=False)
    print(f"[save] events_8cells_tiered: {len(events)} rows")
    cols = ["cell_name", "cell_type", "n_real", "n_matched_t1", "n_matched_t2", "n_unmatched", "min_cand_t1", "median_cand_t1"]
    print(stats[cols].to_string(index=False))
    stats["set"] = np.where(stats.cell_name.isin(TYPICAL3), "typical3", "5cells")
    print(stats.groupby("set")[["n_real", "n_matched_t1", "n_matched_t2", "n_unmatched"]].sum())

    bal = balance_table(add_baseline(events, ang, tau))
    print("\n[balance] median of per-pair (real - pseudo):\n", bal.round(4).to_string(index=False))
    example = max(kept, key=lambda c: (events.cell_name == c).sum())
    dist, _ = make_checks(events, ang, tau, figs, "8cells_tiered", "cell", (example, kept[example]))
    aln = aligned_window_table(events, ang, tau)
    print("\n[check3] angle real - pseudo by window (all pairs):\n", aln.round(4).to_string(index=False))

    ty = stats[stats.set == "typical3"]
    frac = (ty.n_matched_t1.sum() + ty.n_matched_t2.sum()) / ty.n_real.sum()
    al = bal[(bal.pairs == "all")].set_index("feature").median_real_minus_pseudo
    post = aln[aln.angle == "baseline-subtracted"]
    checks = {
        f"typical-3 matched >= 80% ({frac:.1%})": frac >= 0.8,
        f"|phase diff| < 0.05 rad ({al['phase_rad']:+.3f})": abs(al["phase_rad"]) < 0.05,
        f"|amplitude diff| < 1 deg ({al['amplitude_deg']:+.2f})": abs(al["amplitude_deg"]) < 1,
        f"|velocity diff| < 10 deg/s ({al['velocity_deg_s']:+.1f})": abs(al["velocity_deg_s"]) < 10,
        "baseline-subtracted angle: Wilcoxon p >= 0.05 in 0..100 and 100..200 ms (p = "
        + ", ".join(f"{p:.3f}" for p in post.wilcoxon_p) + ")": bool((post.wilcoxon_p >= 0.05).all()),
    }
    print("\n[verdict]")
    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    print("ALL PASS" if all(checks.values()) else "NOT ALL PASS")


def stage_all(ds):
    res, figs = PROJECT_ROOT / "Results", PROJECT_ROOT / "SavedFigures" / "part4"
    m = ds.metadata
    both = sorted(set(m[m.Sweep_Type == "active touch"].Cell_ID) & set(m[m.Sweep_Type == "free whisking"].Cell_ID))
    ctype = m.drop_duplicates("Cell_ID").set_index("Cell_ID").Cell_Type
    cells = pd.DataFrame({"cell_name": both, "cell_type": [ctype[c] for c in both]})
    print(f"[all] cells with both sweep types: {len(cells)}, per class {cells.cell_type.value_counts().to_dict()}")
    events, stats, ang, tau, _ = run_cells(ds, cells, VERSION_A)
    events.to_pickle(res / "events_all.pkl"); events.to_csv(res / "events_all.csv", index=False)
    stats["n_pairs"] = stats.n_matched_t1 + stats.n_matched_t2
    stats["kept"] = stats.n_pairs >= MIN_PAIRS_PER_CELL
    stats.to_csv(res / "matching_summary_cells.csv", index=False)
    print(f"[save] events_all: {len(events)} rows ({(events.event_type == 'real').sum()} real, "
          f"{(events.event_type == 'pseudo').sum()} pseudo)")
    pd.set_option("display.width", 200)
    cls = stats.groupby("cell_type").agg(cells=("cell_name", "size"), touches=("n_real", "sum"),
                                         pairs_tier1=("n_matched_t1", "sum"), pairs_tier2=("n_matched_t2", "sum"),
                                         unmatched=("n_unmatched", "sum"), cells_kept=("kept", "sum"))
    kp = stats[stats.kept].groupby("cell_type").agg(touches_in_kept=("n_real", "sum"), pairs_in_kept=("n_pairs", "sum"))
    cls = cls.join(kp).fillna(0).astype(int)
    cls.loc["ALL"] = cls.sum()
    cls.to_csv(res / "matching_summary_classes.csv")
    print(f"\n[summary per class] (kept = at least {MIN_PAIRS_PER_CELL} matched pairs)\n", cls.to_string())
    print("\n[cells dropped]:", stats[~stats.kept][["cell_name", "cell_type", "n_real", "n_pairs"]].to_string(index=False))

    kept_cells = set(stats[stats.kept].cell_name)
    sel = events.cell_name.isin(kept_cells).values
    ek, ak = events[sel].reset_index(drop=True), ang[sel]
    bal = balance_table(add_baseline(ek, ak, tau))
    print("\n[balance, kept cells] median of per-pair (real - pseudo):\n", bal.round(4).to_string(index=False))
    dist, _ = make_checks(ek, ak, tau, figs, "all_kept_by_class", "class")
    print("\n[check2 per class]\n", dist.round(4).to_string(index=False))
    aln = aligned_window_table(ek, ak, tau)
    print("\n[check3 all kept pairs]\n", aln.round(4).to_string(index=False))
    for ct in ("EXC", "PV", "SST", "VIP"):
        s2 = (ek.cell_type == ct).values
        if s2.any():
            print(f"\n[check3 {ct}]\n", aligned_window_table(ek[s2].reset_index(drop=True), ak[s2], tau).round(4).to_string(index=False))


def pair_effects(events: pd.DataFrame, ang: np.ndarray, tau: np.ndarray) -> pd.DataFrame:
    """One row per matched pair: baseline-subtracted real - pseudo angle (deg), mean over
    -100..0 ms (pre), 0..100 ms (d0) and 100..200 ms (d1), plus the real touch's contact duration."""
    ev = add_baseline(events, ang, tau)
    bs = ang - ev.baseline_angle_deg.values[:, None]
    win = lambda a, b: bs[:, (tau >= a - 1e-9) & (tau <= b + 1e-9)].mean(1)
    pre, w0, w1 = win(-0.1, 0.0), win(0.0, 0.1), win(0.1, 0.2)
    r = ((ev.event_type == "real") & ev.pair_id.notna()).values
    q = (ev.event_type == "pseudo").values
    ri = dict(zip(ev.pair_id[r].astype(int), np.flatnonzero(r)))
    qi = dict(zip(ev.pair_id[q].astype(int), np.flatnonzero(q)))
    pids = sorted(ri)
    a, b = [ri[p] for p in pids], [qi[p] for p in pids]
    return pd.DataFrame(dict(pair_id=pids, cell_name=ev.cell_name.values[a], cell_type=ev.cell_type.values[a],
                             tier=ev.tier.values[a].astype(int), contact_dur_s=ev.contact_dur_s.values[a],
                             pre=pre[a] - pre[b], d0=w0[a] - w0[b], d1=w1[a] - w1[b]))


def effect_row(x: np.ndarray, label: str) -> dict:
    x = np.asarray(x, dtype=float)
    return dict(group=label, n=len(x), median=np.median(x), mean=x.mean(),
                sem=x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan,
                frac_abs_lt_1deg=float(np.mean(np.abs(x) < 1.0)))


def stage_post(ds):
    """Contact-duration analysis, Version B on all cells, and the two extra columns on events_all."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    res, figs = PROJECT_ROOT / "Results", PROJECT_ROOT / "SavedFigures" / "part4"
    old = pd.read_pickle(res / "events_all.pkl")
    m = ds.metadata
    both = sorted(set(m[m.Sweep_Type == "active touch"].Cell_ID) & set(m[m.Sweep_Type == "free whisking"].Cell_ID))
    ctype = m.drop_duplicates("Cell_ID").set_index("Cell_ID").Cell_Type
    evA, evB, stA, stB, angA, angB, pa, pb = [], [], [], [], [], [], 0, 0
    for c in both:
        ev, st, ang, tau, sweeps = process_cell(ds, c, ctype[c], VERSION_A, pa)
        pa += st["n_matched_t1"] + st["n_matched_t2"]
        evA.append(ev); stA.append(st); angA.append(ang)
        ev, st, ang, tau, _ = process_cell(ds, c, ctype[c], VERSION_B, pb, sweeps=sweeps)
        pb += st["n_matched_t1"] + st["n_matched_t2"]
        evB.append(ev); stB.append(st); angB.append(ang)
    evA, evB = pd.concat(evA, ignore_index=True), pd.concat(evB, ignore_index=True)
    stA, stB = pd.DataFrame(stA), pd.DataFrame(stB)
    angA, angB = np.vstack(angA), np.vstack(angB)

    # the pairing must be identical to the saved events_all (only columns are added)
    pd.testing.assert_frame_equal(evA[EVENT_COLUMNS].reset_index(drop=True), old[EVENT_COLUMNS].reset_index(drop=True),
                                  check_dtype=False)
    print(f"[check] rebuilt Version A pairing identical to saved events_all ({len(evA)} rows)")
    evA.to_pickle(res / "events_all.pkl"); evA.to_csv(res / "events_all.csv", index=False)
    evB.to_pickle(res / "events_all_B.pkl"); evB.to_csv(res / "events_all_B.csv", index=False)
    print(f"[save] events_all (+{EXTRA_COLUMNS}) and events_all_B: {len(evB)} rows "
          f"({(evB.event_type == 'real').sum()} real, {(evB.event_type == 'pseudo').sum()} pseudo)")

    stats = {}
    for name, st in (("A", stA), ("B", stB)):
        st["n_pairs"] = st.n_matched_t1 + st.n_matched_t2
        st["kept"] = st.n_pairs >= MIN_PAIRS_PER_CELL
        st.to_csv(res / f"matching_summary_cells{'' if name == 'A' else '_B'}.csv", index=False)
        cls = st.groupby("cell_type").agg(cells=("cell_name", "size"), touches=("n_real", "sum"),
                                          pairs_tier1=("n_matched_t1", "sum"), pairs_tier2=("n_matched_t2", "sum"),
                                          unmatched=("n_unmatched", "sum"), cells_kept=("kept", "sum"))
        kp = st[st.kept].groupby("cell_type").agg(pairs_in_kept=("n_pairs", "sum"))
        cls = cls.join(kp).fillna(0).astype(int)
        cls.loc["ALL"] = cls.sum()
        print(f"\n[Version {name}: summary per class] (kept = >= {MIN_PAIRS_PER_CELL} pairs)\n", cls.to_string())
        if name == "B":
            cls.to_csv(res / "matching_summary_classes_B.csv")
        stats[name] = st

    eff = {}
    for name, ev, ang, st in (("A", evA, angA, stA), ("B", evB, angB, stB)):
        kept = set(st[st.kept].cell_name)
        sel = ev.cell_name.isin(kept).values
        ek, ak = ev[sel].reset_index(drop=True), ang[sel]
        pe = pair_effects(ek, ak, tau)
        eff[name] = (ek, ak, pe)
        rows = []
        for g in ("ALL", "EXC", "PV", "SST", "VIP"):
            d = pe if g == "ALL" else pe[pe.cell_type == g]
            for col, lab in (("pre", "-100..0 ms"), ("d0", "0..100 ms"), ("d1", "100..200 ms")):
                r = effect_row(d[col].values, g); r["window"] = lab; rows.append(r)
        tbl = pd.DataFrame(rows)[["group", "window", "n", "median", "mean", "sem", "frac_abs_lt_1deg"]]
        print(f"\n[Version {name}: baseline-subtracted real - pseudo angle (deg), kept cells]\n", tbl.round(3).to_string(index=False))
        tbl.to_csv(res / f"post_angle_effects_{name}.csv", index=False)
        bal = balance_table(add_baseline(ek, ak, tau))
        print(f"\n[Version {name}: balance]\n", bal[bal.pairs == "all"].round(4).to_string(index=False))
    make_checks(eff["B"][0], eff["B"][1], tau, figs, "all_kept_B_by_class", "class")

    # ---- contact duration quartiles (Version A, kept cells)
    ek, ak, pe = eff["A"]
    print("\n[contact duration of real touches in matched pairs, ms] median %.0f, IQR %.0f-%.0f, 5-95%%: %.0f-%.0f" % (
        *(1000 * np.percentile(pe.contact_dur_s, [50, 25, 75, 5, 95])),))
    for col in ("d0", "d1", "pre"):
        rho, p = spearmanr(pe.contact_dur_s, pe[col]); print(f"[Spearman contact_dur vs {col}] rho={rho:+.3f}, p={p:.2g}")
    pe["quartile"] = pd.qcut(pe.contact_dur_s, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    ev_b = add_baseline(ek, ak, tau)
    bs = ak - ev_b.baseline_angle_deg.values[:, None]
    r = ((ev_b.event_type == "real") & ev_b.pair_id.notna()).values
    q = (ev_b.event_type == "pseudo").values
    ri = dict(zip(ev_b.pair_id[r].astype(int), np.flatnonzero(r)))
    qi = dict(zip(ev_b.pair_id[q].astype(int), np.flatnonzero(q)))
    A_idx = np.array([ri[p] for p in pe.pair_id]); B_idx = np.array([qi[p] for p in pe.pair_id])
    rows = []
    fig, axs = plt.subplots(2, 4, figsize=(16, 6.5), sharex=True)
    sem = lambda x: x.std(0, ddof=1) / np.sqrt(len(x))
    for k, qn in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        mk = (pe.quartile == qn).values
        Rm, Pm = bs[A_idx[mk]], bs[B_idx[mk]]
        lo, hi = 1000 * pe.contact_dur_s[mk].min(), 1000 * pe.contact_dur_s[mk].max()
        for col, lab in (("d0", "0..100 ms"), ("d1", "100..200 ms")):
            x = pe.loc[mk, col].values
            rr = effect_row(x, qn); rr.update(window=lab, dur_range_ms=f"{lo:.0f}-{hi:.0f}", median_dur_ms=1000 * pe.contact_dur_s[mk].median())
            rows.append(rr)
        ax = axs[0, k]
        for X, col, lab in ((Rm, "#c0392b", "real"), (Pm, "#2471a3", "pseudo")):
            ax.plot(tau * 1000, X.mean(0), color=col, label=lab)
            ax.fill_between(tau * 1000, X.mean(0) - sem(X), X.mean(0) + sem(X), color=col, alpha=.25)
        ax.axvline(0, color="k", lw=.5); ax.set_title(f"{qn}: contact {lo:.0f}-{hi:.0f} ms, n={mk.sum()}", fontsize=9)
        ax.set_ylabel("angle - baseline (deg)")
        if k == 0:
            ax.legend()
        ax = axs[1, k]; D = Rm - Pm
        ax.plot(tau * 1000, D.mean(0), "k"); ax.fill_between(tau * 1000, D.mean(0) - sem(D), D.mean(0) + sem(D), color="k", alpha=.25)
        ax.axhline(0, color="0.5", lw=.5); ax.axvline(0, color="k", lw=.5)
        ax.set_xlabel("time from event (ms)"); ax.set_ylabel("real - pseudo (deg)")
    plt.tight_layout(); plt.savefig(figs / "check4_contact_duration_quartiles.png", dpi=100); plt.close()
    qt = pd.DataFrame(rows)[["group", "dur_range_ms", "median_dur_ms", "window", "n", "median", "mean", "sem", "frac_abs_lt_1deg"]]
    print("\n[contact-duration quartiles: baseline-subtracted real - pseudo angle (deg), Version A kept cells]\n",
          qt.round(3).to_string(index=False))
    qt.to_csv(res / "post_angle_by_contact_quartile.csv", index=False)


if __name__ == "__main__":
    ds = Bio482Dataset(PROJECT_ROOT / "converted_data")
    pd.set_option("display.width", 220)
    if "--post" in sys.argv:
        stage_post(ds)
    elif "--all" in sys.argv:
        stage_all(ds)
    else:
        stage_8cells(ds)
