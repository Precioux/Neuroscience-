# BIO482 Miniproject 2026 - Part 4: how much of the touch response is touch?

Two people work on this repo, each with their own Claude Code session and branch.
Deadline for the analysis and figures: Tuesday 8 December. Report deadline: 18 December.

## Question
An active touch happens only while the mouse whisks forward, so the Part 3 response
(Vm and firing aligned on contact onset) mixes a motor part and a sensory part.
For each neuron we build a matched control from whisking without any touch
("pseudo-touches") and compute:

    touch-specific response = real touch response - pseudo-touch response

Then we compare cell classes (EXC, PV, SST, VIP). VIP (n about 8) is described, not tested.
Optional: compare EXC neurons by cortical column (Cell_Anatomy) and by depth (Cell_Depth).

## First thing to do in every session
Read the repo (src/bio482, the Part1/2/3 notebooks, Results/) and verify the real names of
the loader, the sweep fields, `detect_aps`, `cut_aps` and the event-triggered functions.
Do NOT assume names from this file. Reuse the existing functions, do not rewrite them.

## Conventions (check against the repo and fix this file if different)
- Vm: 20 kHz, in volts. Whisker angle: 100 Hz, in degrees. Times: state the unit in every column name.
- Use only cells with BOTH active-touch sweeps and free-whisking sweeps.
- Remove APs from Vm with the Part 1 code before computing subthreshold responses; keep AP times.
- Response windows, same as Part 3: delta Vm = mean Vm 0-100 ms after onset minus mean Vm -50-0 ms;
  delta FR likewise. Epoch for traces: -200 to +200 ms.
- Real touches: contact onsets with no other contact in the preceding 100 ms (relaxed from 200 ms
  on the professor's advice). Also run the 200 ms version as a sensitivity check.
- Real touch gap rule: gap = onset minus the previous ACTIVE contact's offset (same ITI definition as
  Part 3), duration > 0.1 ms. The +-200 ms epoch must lie inside the sweep and the angle must be valid.
- Controls ("pseudo-touches"): whisking periods without contact, taken from free-whisking sweeps AND from
  the whisking-without-touch bouts inside active-touch sweeps. "No touch" excludes active AND passive
  contacts.
- Match each real touch with ONE pseudo-touch of the same cell (src/bio482/part4/matching.py, FINAL, Version A):
  candidates are moments on a 10 ms grid inside a whisking interval, valid angle, >= 100 ms from any
  contact (active or passive), +-200 ms inside the sweep. Pseudos are >= 100 ms apart within a sweep.
  Never use random whisking moments. Tolerances (never widened further):
    tier 1: phase +-0.25 rad (circular), cycle amplitude +-25%, velocity +-25% of the touch's velocity, same sign
    tier 2 (only for touches unmatched after tier 1): phase +-0.5 rad, amplitude +-35%, velocity +-35%, same sign
  Choice = smallest combined score (root of summed squares of each difference divided by its tolerance);
  touches with fewest candidates go first, ties broken by a per-cell seeded rng (seed 0 + crc32 of the
  cell name). A touch without candidate stays unmatched (no pair, pair_id and tier are NA).
- Version B = Version A (both tiers) plus baseline angle within +-2 deg of the touch's baseline (mean smoothed
  angle -200..-100 ms before the event). SENSITIVITY CHECK ONLY. Saved as Results/events_all_B.pkl/.csv
  (cells kept with >= 10 pairs under B: 83 cells, 2204 pairs; EXC 41, PV 12, SST 25, VIP 5).
- Cell inclusion: at least 10 matched pairs (tier 1 + tier 2) per cell (this replaces a raw touch count).
- Phase: low-pass the angle (zero-phase filtfilt, 25 Hz), band-pass 6-30 Hz, Hilbert transform on a 1 kHz
  interpolated grid (src/bio482/part4/whisker_kinematics.py is the ONLY copy; do not edit the one in "code ").
  phase 0 = peak protraction, -pi..0 = moving forward (checked: angle increases during protraction).
- Balance of matched pairs, real minus pseudo, kept cells (Version A: 103 cells, 3154 pairs), median per pair:
  phase +0.014 rad, amplitude +0.25 deg, velocity +1.2 deg/s (all within the agreed limits), baseline angle
  -2.2 deg (real lower; not matched in A, matched in B).
- FROZEN: Version A is final. Results/events_all.pkl/.csv are read-only (sha256 in Results/events_all.pkl.sha256);
  do not change the pairing unless the user asks. Version B (Results/events_all_B.pkl) stays a sensitivity check.
  Trajectory matching at -20 ms is NOT done; only if the professor asks.
- Post-onset angle difference (accepted limitation). Baseline-subtracted (-200..-100 ms) real minus pseudo
  smoothed angle, kept cells. Version A: +1.94 +- 0.22 deg (median +1.84) in 0-100 ms and +1.16 +- 0.25 deg
  in 100-200 ms; Version B: +1.24 +- 0.22 deg (median +1.78) and +0.26 +- 0.25 deg. The SD of the per-pair
  differences is about 12 deg, so d = 0.16 (A) and 0.12 (B), below the confirmed |d| < 0.2 rule.
  The earlier hypothesis (the pole holds the whisker, so it retracts later) was NOT supported: contacts are
  short (median 11 ms, IQR 9-15 ms), the separation does not grow with contact duration (shortest quartile
  1-9 ms has the largest difference, +3.6 deg; Spearman rho -0.075), and two thirds of it (+2.6 deg) is
  already present at t = 0. The residual is read as a small pre-contact kinematic difference not captured by
  phase, amplitude and velocity; accepted as a limitation and to be mentioned in the report (the professor
  is being asked).
- Planned check for Person 2: per class, correlate the per-pair touch-specific response (real minus pseudo
  delta Vm and real minus pseudo delta FR) with post_angle_diff_deg (and contact_dur_s), to test whether the
  touch-specific response depends on this kinematic difference. Column documentation: Results/README_events.md.

## Interface between the two halves: the event table
One row per event, saved as Results/events_all.pkl (and .csv); the columns are exactly:

    cell_name, cell_type, sweep_id, sweep_type,
    event_type ("real" or "pseudo"), t_s, phase_rad, amplitude_deg, angle_deg, velocity_deg_s,
    pair_id, tier, contact_dur_s, post_angle_diff_deg

contact_dur_s: active-contact duration (offset - onset, s) of the real touch, copied to its pseudo row (also
set on unmatched real touches). post_angle_diff_deg: baseline-subtracted real minus pseudo mean smoothed angle
in 0-100 ms (deg), identical on both rows of a pair, NA for unmatched touches. t_s is in seconds from sweep start; sweep_id is the metadata sweep_index; angle_deg is the smoothed angle;
amplitude_deg is the peak-to-trough cycle amplitude; pair_id and tier (1 or 2) are the same on the real
and the pseudo row of a pair and NA for unmatched real touches. Anatomy and depth are not in the table:
join them from the metadata (Cell_Anatomy_1/2, Cell_Depth) on cell_name. The table holds ALL cells with
both sweep types; keep cells with >= 10 pairs (Results/matching_summary_cells.csv, column "kept").

Person 1 produces this table. Person 2 only reads it.

## Division of work
- Person 1: whisker_kinematics.py (filter, velocity, phase, amplitude), matching.py (real touches,
  pseudo-touches, match checks), the event table.
- Person 2: responses.py (event-triggered Vm and spikes, delta Vm, delta FR, real minus pseudo per cell),
  stats_figs.py (Wilcoxon real vs pseudo inside each class, Kruskal-Wallis across classes, figures,
  optional column and depth analysis).
- Person 2 starts with fake events (real touches from Part 3 plus random whisking times) so nothing waits.

## Validation (must pass before using results)
1. responses.py on the REAL touches only must reproduce the delta Vm and delta FR from Part 3
   (use the 200 ms filter for this test).
2. Plot one example cell: whisker angle with real and pseudo events marked, then check by eye that
   pseudo-touches sit on forward movements at similar phase and amplitude.
3. Plot distributions of phase, amplitude and angle for real vs pseudo events, per class.
4. Start with about 5 neurons that have many touches and much free whisking, then run all cells.
5. Aligned angle (effect-size rule, no p-value; CONFIRMED): the baseline-subtracted real minus pseudo angle must
   be reported (mean +- SEM, median) for -100..0, 0..100 and 100..200 ms, per class and pooled, with its
   standardized size d = mean / SD of the per-pair differences. Criterion: |d| < 0.2 in every window.
   Also report the contact-duration quartiles, Version B and the fraction of pairs with |difference| < 1 deg
   (uninformative alone: pure noise with SD 12 deg gives about 7%).
   Status: pooled, met by A (d = 0.08, 0.16, 0.09 for -100..0, 0..100, 100..200 ms) and by B. By class, met
   in both versions EXCEPT VIP in Version A (d = +0.29 in 0..100 ms, n = 146 pairs; B: 0.00). The 0-100 ms
   difference (+1.2 to +1.9 deg) is documented as a limitation (see above); treat VIP results with care.

## Rules
- Print counts at every step (cells kept, events per cell, cells excluded, per class).
- Fix random seeds. Save intermediate results to pickles so the full loop is not rerun.
- Put logic in .py files, keep notebooks thin, never edit the same file as the other person.
- Do not report a result that has not passed the validation list above.
