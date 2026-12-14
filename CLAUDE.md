# BIO482 Miniproject 2026 - Part 4: how much of the touch response is touch?

Hand-over document: read it fully before touching anything. It is the ONLY CLAUDE.md (project root).
Deadlines: analysis and figures **Tuesday 8 December 2026**; report **18 December 2026**.
Two people, each with their own Claude Code session and git branch:
- **Person 1** (repo owner, GitHub `Precioux`): whisker kinematics, matching, the event table. **DONE and FROZEN** (sections 5-7).
- **Person 2** (continues from here): Vm and spike responses on the event table, statistics, figures (section 9). **TO DO.**

## 0. Status at a glance
| item | state |
|---|---|
| whisker kinematics (`src/bio482/part4/whisker_kinematics.py`) | done |
| real touches + matched pseudo-touches (`src/bio482/part4/matching.py`) | done, Version A final |
| event table `Results/events_all.pkl/.csv` | **frozen** (read-only, sha256 in `Results/events_all.pkl.sha256`) |
| Version B table `Results/events_all_B.pkl/.csv` | sensitivity check only |
| match validation (balance, aligned angle) | done, one documented limitation (section 7) |
| explanatory notebook `Part4_explained.ipynb` + `SavedFigures/part4/explained/` | done |
| summary for the professor `SavedFigures/part4/professor_summary.pdf` | done; professor's opinion on the open issue still pending |
| `responses.py`, `stats_figs.py`, final figures, Part 4 report text | **Person 2: to do** |

## 1. Question and design
An active touch happens only while the mouse whisks forward, so the Part 3 response (Vm and firing aligned on contact onset) mixes a motor part and a sensory part. For each neuron we build a matched control from whisking without any touch ("pseudo-touches"):

    touch-specific response = real touch response - pseudo-touch response

Then we compare cell classes (EXC, PV, SST, VIP). VIP (about 8 cells) is described, not tested. Optional: compare EXC neurons by cortical column (`Cell_Anatomy_1/2`) and by depth (`Cell_Depth`).

## 2. Repository, git, environment
- Project root = `BIO482_MiniProject_2026_Python/`. It is its own git repo, remote `https://github.com/Precioux/Neuroscience-.git`, branch `main` (Person 1's code and frozen results are on `main`). **Person 2: work on your own branch, never edit Person 1's files** (`whisker_kinematics.py`, `matching.py`, `explain_plots.py`, `events_all*`), push only your own files.
- Layout: `src/bio482/` (course package: `io.py`, `ap_detection.py`, `analysis_utils.py`, `stats_utils.py`, `figures.py`, `plotting.py`, `signal_utils.py`; Part 4 code in `src/bio482/part4/`), `notebooks/` (Part1-3, DataViewer), `Part4_explained.ipynb`, `Results/`, `SavedFigures/` (Part 4 figures in `SavedFigures/part4/`), `Tables/`, `converted_data/`.
- **Not in git (heavy, `.gitignore`)**: `converted_data/` (1.4 GB, get it with `python -m bio482.convert_data --source <path>/Data_Bio482.mat --out-dir converted_data`, see README.md), `Results/Result_1..3.pkl` (regenerate by running the Part 1/2/3 notebooks; `Result_3.pkl` is needed for validation 1), Part 1-3 figures, `Tables/`. Part 4 results/figures ARE in git.
- Environment: `conda env create -f Bio482_v3.yml; conda activate bio482` (Python 3.11), then `pip install -e .` or put `src/` on `sys.path` (notebooks do this with `_find_project_root`, which looks for `pyproject.toml`).
- Leftovers on Person 1's machine: a stray folder named `"code "` (with a trailing space) holds an old nested repo, ignored by `.gitignore`; and `/Users/precioux` is a git repo of an unrelated project. Always run git from the project root and check `git rev-parse --show-toplevel`.

## 3. Data facts (checked, not assumed)
- Loader: `Bio482Dataset(data_dir)` (`bio482.io`). `.metadata` = pandas DataFrame, one row per sweep. Key columns: `sweep_index`, `Cell_ID`, `Cell_Type` (EXC/PV/SST/VIP), `Cell_Layer`, `Cell_Depth`, `Cell_Anatomy_1`, `Cell_Anatomy_2`, `Sweep_Type` ("free whisking", "active touch", "passive contact"), `Sweep_MembranePotential_SamplingRate` (20000), `Sweep_WhiskerAngle_SamplingRate` (100), `Cell_APThreshold_Slope` (per-cell dV/dt threshold for AP detection), `Mouse_Name`.
- `ds.get_sweep(sweep_index)` -> `SweepData` with `membrane_potential` (V), `whisker_angle` (deg), and `(n_events, 2)` arrays in **seconds** from sweep start: `whisking_times`, `active_contact_times`, `passive_contact_times`, `quiet_times` (columns = onset, offset). Sweeps are 20 s. `get_sweep` loads the whole sweep (slow if repeated); `ds.select(sweep_type, cell_type)`, `ds.iter_cells(sweep_type, cell_type)` group by cell.
- 331 active-touch sweeps, 497 free-whisking sweeps, 3 passive. 240 cells in total; 134 have active-touch sweeps; **126 have BOTH active-touch and free-whisking sweeps (60 EXC, 22 PV, 36 SST, 8 VIP) = the cells used in Part 4.**
- Units: Vm in volts (x1000 for mV), angle in degrees, times in seconds, firing rate in Hz. State the unit in every column name.
- The absolute whisker angle has a per-cell/session offset (most cells around 200 deg, others 0-40 deg): compare angles only within a cell, or baseline-subtract.
- Course functions to REUSE (do not rewrite): `bio482.ap_detection.detect_aps(vm, sr_vm, thr) -> (n_aps, 6)` array with columns `[thr_time, thr_vm, peak_time, peak_vm, amplitude, duration_ms]`; `cut_aps(vm, sr_vm, ap_peak_times, ap_thrs_times)` -> subthreshold Vm; `times_to_vector(times, sr, length)` -> spike train vector; `bio482.analysis_utils.event_triggered_signal(signal, sr, event_times(n,2), pre_window, post_window, min_event_dur, min_iti) -> (n_samples, n_kept_events)`; stats `bio482.stats_utils.signed_rank_test`, `kruskal_wallis_posthoc`, `print_pairwise`, `corrcoef_with_pvalues`; plots `bio482.figures.compare_change_across_classes`, `grand_average_trace`, `grand_average_psth`, `plot_band`; styling `bio482.plotting.apply_style`, `CELL_TYPE_COLORS` (EXC black, PV red, VIP blue, SST orange), `CELL_TYPES`.
- Part 3 recipe (notebooks/Part3_MiniProject.ipynb): per sweep `ap = detect_aps(vm, sr_vm, Cell_APThreshold_Slope)`; `vm_sub = cut_aps(vm, sr_vm, ap[:,2], ap[:,0])` if any AP else `vm`; `ap_vect = times_to_vector(ap[:,2], sr_vm, vm_sub.size)`; epochs with `event_triggered_signal(..., pre=0.2, post=0.2, min_event_dur=1e-4, min_iti=0.2)`; per cell average over events (needs >= 3 events), then `Vm_Amplitude_pre/post` = mean of the average trace in (-0.05, 0) / (0, 0.1) s, `AP_FiringRate_pre/post` = sum of the averaged spike vector in the window / window length (Hz). Delta = post - pre.

## 4. Conventions
- Response windows (same as Part 3): delta Vm = mean subthreshold Vm 0-100 ms after the event minus mean Vm -50-0 ms; delta FR likewise with spikes. Epoch for traces -200 to +200 ms.
- Remove APs from Vm with the Part 1/3 code before computing subthreshold responses; keep AP times. Use the AP threshold of the cell and the Vm of the sweep the event is in (a pseudo-touch may come from a different sweep than its real touch).
- "No touch" always excludes active AND passive contacts.
- Print counts at every step (cells kept, events per cell and class, cells excluded). Fix random seeds. Save intermediate results to pickles so the full loop is not rerun. Logic in `.py` files, notebooks thin. Do not report a result that has not passed the validation list (section 10).

## 5. Part 4 pipeline as built (Person 1, FINAL, do not change)
**Whisker kinematics** (`src/bio482/part4/whisker_kinematics.py`, the ONLY copy): `compute_kinematics(angle, sr)` low-passes the angle (zero-phase 25 Hz Butterworth), interpolates to 1 kHz (cubic spline), band-passes 6-30 Hz, Hilbert transform. `phase` in (-pi, pi]: **0 = peak protraction, -pi..0 = moving forward**, +-pi = most retracted (checked: angle increases during protraction). `cycle_amp` = peak-to-trough of the band-passed angle in the cycle; `velocity` in deg/s (forward positive); `valid` = False where the raw angle was NaN. `sample_at(kin, times_s)` reads them at event times.

**Real touches** (`matching.real_touch_onsets`): active-contact onsets with duration > 0.1 ms and gap > 100 ms from the previous ACTIVE contact's offset (first event: from t=0), same ITI definition as Part 3 but relaxed from 200 ms on the professor's advice. Also required: +-200 ms epoch inside the sweep and valid angle. (The 200 ms version is only needed for validation 1.)

**Pseudo-touch candidates**: 10 ms grid inside a `whisking_times` interval, valid angle, >= 100 ms from ANY contact (active or passive), +-200 ms inside the sweep; from free-whisking sweeps AND from the no-touch stretches of active-touch sweeps of the SAME cell. Pseudos are >= 100 ms apart within a sweep. Random whisking moments are never used as controls.

**Matching (Version A, final)**: one pseudo per real touch, tolerances never widened further:
- tier 1: phase +-0.25 rad (circular), cycle amplitude +-25%, velocity +-25% of the touch's velocity, same sign.
- tier 2 (only for touches unmatched after tier 1): phase +-0.5 rad, amplitude +-35%, velocity +-35%, same sign.
- Choice = smallest combined score (root of summed squares of each difference divided by its tolerance); touches with fewest candidates first, ties broken by a per-cell rng (seed 0 + crc32 of the cell name). No candidate -> unmatched (no pair).
- **Cell inclusion: at least 10 matched pairs (tier 1 + tier 2) per cell.**
- **Version B** = Version A plus baseline angle (mean smoothed angle -200..-100 ms before the event) within +-2 deg. Sensitivity check ONLY.

Code map (`matching.py`): `load_cell`, `match_cell`, `process_cell`, `run_cells`, `cell_summary`, `add_extra_columns`, `aligned_angle`, `add_baseline`, `balance_table`, `aligned_window_table`, `pair_effects`, `make_checks`, `stage_8cells/stage_all/stage_post` (CLI: `python src/bio482/part4/matching.py [--all|--post]`; do not rerun, the outputs are frozen and read-only). `explain_plots.py`: one function per figure of `Part4_explained.ipynb` (reads only frozen files; the notebook runs in about 17 s).

## 6. The event table (interface) and result files
`Results/events_all.pkl` (pandas, preferred) and `.csv`. One row per event; columns exactly:

    cell_name, cell_type, sweep_id, sweep_type, event_type ("real"/"pseudo"), t_s, phase_rad,
    amplitude_deg, angle_deg, velocity_deg_s, pair_id, tier, contact_dur_s, post_angle_diff_deg

`t_s` seconds from sweep start (real: contact onset); `sweep_id` = metadata `sweep_index`; `angle_deg` smoothed angle (offset differs per cell); `pair_id` and `tier` (1 or 2) are identical on the real and pseudo row of a pair and **NA for the 170 unmatched real touches (they have no pseudo row; drop them for real-minus-pseudo)**; `contact_dur_s` = active-contact duration of the real touch (copied to the pseudo row, also set on unmatched touches); `post_angle_diff_deg` = baseline-subtracted real minus pseudo mean angle 0-100 ms after the event (same on both rows, NA if unmatched). 6772 rows = 3471 real (3301 matched) + 3301 pseudo, 126 cells. Anatomy/depth are not in the table: join `Cell_Anatomy_1/2`, `Cell_Depth` from the metadata on `cell_name`. **Full column documentation and a loading snippet: `Results/README_events.md`.**

Other files in `Results/`: `matching_summary_cells.csv` (per cell: touches, tier 1/2 pairs, unmatched, `kept`), `matching_summary_classes.csv`, the same with `_B`, `post_angle_effects_A/B.csv`, `post_angle_by_contact_quartile.csv`. `events_5cells_*`, `events_typical3_*`, `events_8cells_tiered.*` are early exploration outputs: ignore them.

Kept cells (>= 10 pairs, Version A): **103 cells, 3154 pairs**: EXC 53 cells / 1745 pairs, PV 14 / 415, SST 29 / 848, VIP 7 / 146. Funnel: 10769 active contacts -> 3489 pass the 100 ms rule (bursts) -> 3471 usable -> 3069 matched in tier 1 + 232 in tier 2 = 3301 pairs.

## 7. Validation of the matching and the open issue
- Balance of matched pairs, real minus pseudo, kept cells, median per pair: phase +0.014 rad, amplitude +0.25 deg, velocity +1.2 deg/s (all inside the agreed limits |0.05 rad|, |1 deg|, |10 deg/s|); baseline angle -2.2 deg (not matched in A, matched in B). Random whisking moments would have been far off (median amplitude 8 vs 16 deg, velocity about 0 vs 229 deg/s).
- Where touches fall: circular mean phase -0.26 rad, 61% within +-0.5 rad of the peak, 70% while moving forward, similar in all classes.
- **Aligned-angle rule (confirmed): effect-size, not p-value**: baseline-subtracted real minus pseudo angle (-200..-100 ms baseline), per window, with standardized size d = mean / SD of per-pair differences; criterion |d| < 0.2.
  Version A: -100..0 ms +0.74 +- 0.17 deg (d 0.08); 0..100 ms **+1.94 +- 0.22 deg (median +1.84, d 0.16)**; 100..200 ms +1.16 +- 0.25 deg (d 0.09). Version B (83 cells, 2204 pairs): +0.19, +1.24 +- 0.22 (d 0.12), +0.26. Pooled A and B meet the rule; by class all do EXCEPT **VIP in Version A (d = 0.29 in 0..100 ms, 146 pairs)**: treat VIP results with care.
- **Limitation (accepted, to be stated in the report; professor is being asked):** the real-touch whisker angle is about 2 deg higher in the first 100 ms (about 1/8 of the 16 deg median whisk amplitude). The hypothesis "the pole holds the whisker so it retracts later" was NOT supported: contacts are short (median 11 ms, IQR 9-15 ms, 5-95%: 5-45 ms), the difference does not grow with contact duration (shortest quartile, 1-9 ms, has the largest difference, +3.6 deg; Spearman rho -0.075) and two thirds of it (+2.6 deg) is already present at t = 0. Read as a small pre-contact kinematic difference not captured by phase/amplitude/velocity. Trajectory matching at -20 ms was NOT done; only if the professor asks.
- Rejected earlier versions (do not resurrect): tier-1-only matching (matched 53% of touches in low-count cells), velocity matched by sign only (real touches are faster: +36 deg/s), phase +-0.5 rad single tier.

## 8. Decisions log (so nothing is re-litigated)
Real-touch gap 100 ms (professor); matching on phase, amplitude, velocity (forward) in the same cell; two tiers; minimum 10 matched pairs per cell; Version A final and frozen; Version B and small-|post_angle_diff_deg| pairs are sensitivity checks; VIP described not tested; effect-size rule |d| < 0.2; no further tolerance widening; no trajectory matching unless asked.

## 9. Person 2: what to build
Files: `src/bio482/part4/responses.py`, `src/bio482/part4/stats_figs.py`, a thin notebook (e.g. `Part4_responses.ipynb`) in the Part1-3 style (`_find_project_root` setup cell, `bio482` imports, `apply_style()`, `CELL_TYPE_COLORS`). Read `events_all.pkl` only; keep cells with `kept` in `matching_summary_cells.csv`; use matched pairs only.
1. **responses.py**: for every kept cell and every matched pair, cut subthreshold Vm and the spike vector (APs removed per section 4, from the sweep named in `sweep_id`) at `t_s` for the real AND the pseudo row (epoch -200..+200 ms), then delta Vm (mV) and delta FR (Hz) with the windows of section 4. Tip: to cut at arbitrary times with `event_triggered_signal`, pass `event_times = np.column_stack([t, t + 1e-3])` sorted by time and `min_iti=-np.inf` (events whose epoch leaves the sweep are dropped silently: check that the number of columns equals the number of events). Per cell: average the real traces and the pseudo traces over its pairs (same pairs for both), compute delta Vm and delta FR for each, and **touch-specific = real minus pseudo** (per cell and per pair). Store per-pair and per-cell results in a pickle (`Results/responses_*.pkl`) so the loop is not rerun.
2. **Validation 1 (must pass first)**: run responses.py on the REAL touches only with the Part 3 rule (200 ms filter: take events straight from `active_contact_times` with `min_iti=0.2`, `min_event_dur=1e-4`, >= 3 events per cell, all cells with active-touch sweeps) and reproduce Part 3. Reference from `Results/Result_3.pkl` (regenerate with `notebooks/Part3_MiniProject.ipynb`; cells with >= 3 onsets; mean delta Vm in mV / delta FR in Hz): EXC 66 cells 2.85 / 1.98; PV 21 cells 2.71 / 45.84; VIP 8 cells 1.20 / 13.77; SST 37 cells 0.62 / 10.06.
3. **stats_figs.py**: per class, Wilcoxon signed-rank (`signed_rank_test`) on the per-cell paired real vs pseudo delta (or on the per-cell touch-specific values against 0); Kruskal-Wallis + Dunn across classes (`kruskal_wallis_posthoc`) on the touch-specific values; VIP (7 cells kept) described only, no test. Report N cells per class and the fraction of the Part 3 response that is touch-specific (real minus pseudo relative to real).
4. **Figures** (save to `SavedFigures/part4/`, tables to `Tables/`): grand-average Vm and PSTH, real vs pseudo and their difference, per class (use `grand_average_trace`, `grand_average_psth`, `plot_band`); per-cell scatter real vs pseudo delta Vm / delta FR; touch-specific delta Vm and delta FR per class (`compare_change_across_classes` style); optional EXC by column (`Cell_Anatomy_2`) and by depth (`Cell_Depth`).
5. **Planned check (agreed)**: per class, correlate the per-pair touch-specific response (real minus pseudo delta Vm and delta FR) with `post_angle_diff_deg` (and with `contact_dur_s`) to test whether the touch-specific response depends on the kinematic residual of section 7 (`bio482.stats_utils.corrcoef_with_pvalues`). Also repeat the main result with Version B (`events_all_B.pkl`, cells with >= 10 pairs under B) and with pairs having small |post_angle_diff_deg| as sensitivity checks; if conclusions agree, say so.
6. Until the real table is wired in you may test with fake events (real touches from Part 3 plus random whisking times) so nothing waits; never report results from fake events.

## 10. Validation list (must pass before reporting)
1. responses.py on REAL touches only reproduces Part 3 delta Vm and delta FR (200 ms filter): Person 2, section 9.2. **Open.**
2. Example cell: whisker angle with real and pseudo events marked: done (`SavedFigures/part4/` check1 figures, `Part4_explained.ipynb` Fig 1).
3. Distributions of phase, amplitude, velocity, real vs pseudo, per class: done (check2).
4. Started with 5 validation cells (+3 low-count cells), then all cells: done.
5. Aligned angle effect-size rule: done, limitation documented (section 7).
Figures from earlier steps: `check1_example_*`, `check2_distributions_*`, `check3_aligned_angle_*` (cells or classes, A and B), `check4_contact_duration_quartiles.png`, all in `SavedFigures/part4/`.

## 11. Gotchas learned the hard way
- pandas nullable `Int64`: `.max()` of a column containing NA returned garbage once (pair counter blew up). Count with `.sum()`/`notna()` instead; `pair_id`/`tier` are `Int64` with NA.
- Run multiprocessing code from a file, not stdin or `python -c` (spawn cannot re-import `<stdin>`); worker functions must live in an importable module.
- `events_all.*` are read-only on purpose; do not `chmod` them back. Do not regenerate them: the pairing is final.
- Pair rows are linked by `pair_id`, never by row order. The real and pseudo of a pair can be in different sweeps (and a pseudo can be in a free-whisking sweep).
- Real touches can have more contacts after onset (bursts) inside the 0-100 ms window, as in Part 3; pseudo-touches have none within +-100 ms.
- Never compare `angle_deg` across cells; `phase_rad` is circular (use `circ_diff` in `whisker_kinematics.py`).
- `.gitignore` ignores `converted_data/`, `Results/Result_*.pkl`, `*.h5`, `*.parquet`, `*.mat`, Part 1-3 figures; check `git status` sizes before pushing (GitHub limit 100 MB per file).

## 12. Open items
- Professor's opinion on the +2 deg post-onset angle difference (summary PDF prepared for the 4 December meeting); whether trajectory matching at -20 ms is wanted.
- Person 2: everything in section 9; then the Part 4 report text (due 18 December): method (sections 5-6), match validation (section 7) with the limitation stated openly, results (section 9).

## 13. Person 2 status (branch `person2-responses`, 10 Dec 2026)
- `src/bio482/part4/responses.py`: `--validate` (validation 1) and `--pairs` (versions A and B). Output: `Results/responses_A/B.pkl` (`pairs` = one row per pair; `cells` = per-cell means + averaged real/pseudo Vm and spike traces + anatomy), csv copies, `Results/validation1_part3.csv`.
- **Validation 1 passed**: EXC 66 cells 2.85 mV / 1.98 Hz, PV 21 2.71 / 45.84, SST 37 0.62 / 10.06, VIP 8 1.20 / **13.98** Hz. The VIP value differs from the 13.77 in section 9.2, but each VIP cell is identical to the Part 3 notebook code run on the same data (checked cell by cell), so 13.77 was probably a typo or from another run.
- Events at exactly t = 0.2 s (allowed by the table) are rejected by the course `event_triggered_signal` (needs pt1 > 0): `cut_at` uses the same indexing and shifts these 4 events by one sample (0.05 ms).
- `src/bio482/part4/stats_figs.py`: all statistics -> `Results/part4_stats.txt` (+ `Results/Part4_*.csv`), figures `SavedFigures/part4/fig_P4_0..5` (png + pdf). Per-class Wilcoxon, Kruskal-Wallis + Dunn (EXC/PV/SST, VIP descriptive), touch fraction = mean(real - pseudo)/mean(real) with bootstrap CI, per-cell paired permutation test (5000 sign flips), onset latency (baseline + 2 SD, >= 3 ms, 0-50 ms, upward crossing), kinematic-residual correlations, Version B, small-residual half of pairs, EXC by layer/depth/column.
