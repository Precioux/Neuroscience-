# events_all: real touches and matched pseudo-touches (for Person 2)

Files: `events_all.pkl` (pandas DataFrame, use this one) and `events_all.csv` (same data).
**Frozen**: read-only, sha256 in `events_all.pkl.sha256`. Version A pairing is final.
Sensitivity check: `events_all_B.pkl/.csv` (same columns, stricter matching, see the end).
Code: `src/bio482/part4/matching.py`. Rules and tolerances: `CLAUDE.md` in the project root.

```python
import pandas as pd
ev = pd.read_pickle("Results/events_all.pkl")
kept = pd.read_csv("Results/matching_summary_cells.csv").query("kept").cell_name   # cells with >= 10 pairs
ev = ev[ev.cell_name.isin(kept)]
real   = ev[(ev.event_type == "real") & ev.pair_id.notna()].set_index("pair_id")   # matched real touches
pseudo = ev[ev.event_type == "pseudo"].set_index("pair_id")                       # their pseudo-touches
pairs  = real.join(pseudo, lsuffix="_real", rsuffix="_pseudo")                    # one row per pair
```

## What a row is
One row per event. A **real** row is an active-contact onset. A **pseudo** row is a moment of whisking
without any contact that was matched to one real touch of the same cell. Real and pseudo rows of one
pair share `pair_id`, `tier`, `contact_dur_s` and `post_angle_diff_deg`. 6772 rows: 3471 real
(3301 matched, 170 unmatched) and 3301 pseudo, 126 cells (all cells with both active-touch and free-whisking sweeps).

## Columns
| column | meaning |
|---|---|
| `cell_name` | cell ID (metadata `Cell_ID`). Join anatomy and depth from the metadata (`Cell_Anatomy_1/2`, `Cell_Depth`) on this. |
| `cell_type` | EXC, PV, SST or VIP |
| `sweep_id` | metadata `sweep_index`; load the sweep with `Bio482Dataset.get_sweep(sweep_id)` |
| `sweep_type` | "active touch" or "free whisking" (real touches are always in "active touch"; pseudo-touches come from both) |
| `event_type` | "real" or "pseudo" |
| `t_s` | event time in seconds from the sweep start (real: contact onset). Use this to cut Vm and spikes (epoch -200..+200 ms is inside the sweep for every event). |
| `phase_rad` | whisk-cycle phase at `t_s`, in (-pi, pi]; 0 = peak protraction, -pi..0 = moving forward |
| `amplitude_deg` | peak-to-trough amplitude (deg) of the 6-30 Hz whisking cycle that contains `t_s` |
| `angle_deg` | smoothed whisker angle (deg, 25 Hz zero-phase low-pass) at `t_s`. The absolute value has a different offset in each cell/session (most cells sit around 200 deg, others around 0-40 deg), compare only within a cell. |
| `velocity_deg_s` | angle velocity (deg/s) at `t_s`, positive = forward |
| `pair_id` | integer id of the pair. **NA for unmatched real touches** (no pseudo-touch was found within the tolerances; they have no pseudo row). Drop them for real-minus-pseudo analyses. |
| `tier` | 1 or 2 = which matching tier made the pair (tier 1: phase +-0.25 rad, amplitude +-25%, velocity +-25%; tier 2, only for touches left over: +-0.5 rad, +-35%, +-35%). 232 of 3301 pairs are tier 2. NA for unmatched real touches. |
| `contact_dur_s` | duration (s) of the real touch's active contact (offset minus onset), copied to its pseudo row. Also filled for unmatched real touches. Median 11 ms. |
| `post_angle_diff_deg` | baseline-subtracted real minus pseudo mean smoothed angle in 0..100 ms after the event (baseline = mean angle -200..-100 ms before each event), identical on both rows of a pair. NA for unmatched touches. Median about +1.8 deg, mean +1.9 deg. |

## Things to know
- Real touches: gap from the previous active contact's offset > 100 ms, duration > 0.1 ms. They may have another contact after onset.
- Pseudo-touches: inside a whisking interval, no active or passive contact within +-100 ms, valid angle, at least 100 ms apart within a sweep. So the 0..100 ms response window and the -50..0 ms baseline of a pseudo-touch are contact-free.
- Cell inclusion: keep cells with at least 10 matched pairs (103 of 126 cells, 3154 pairs; `matching_summary_cells.csv`, column `kept`; per class in `matching_summary_classes.csv`).
- Known limitation: the angle is about 2 deg higher for real touches in 0..100 ms (standardized size d = 0.16). Planned check: per class, correlate the per-pair touch-specific response (real minus pseudo delta Vm and delta FR) with `post_angle_diff_deg` (and `contact_dur_s`).
- The table has the touches only. Vm is not in it: remove APs from Vm with the Part 1 code and cut around `t_s`.

## Version B (sensitivity check)
`events_all_B.pkl/.csv`: same columns and rules, but the baseline angle of the pseudo-touch must also be within +-2 deg of the real touch's baseline. Fewer pairs (2204 in 83 kept cells; `matching_summary_cells_B.csv`, `matching_summary_classes_B.csv`). `pair_id` values are independent of `events_all`.
