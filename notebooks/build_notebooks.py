"""Generates the Part1/2/3 MiniProject notebooks in this directory.

Run this whenever the underlying scripts/package change and the notebooks
should be regenerated:

    python notebooks/build_notebooks.py

The notebooks are plain, editable .ipynb files afterwards -- this script is
just how they were (re)built, not something the notebooks depend on at
run time.
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

NOTEBOOKS_DIR = Path(__file__).resolve().parent

SETUP_HEADER = '''\
def _find_project_root(start):
    for p in [start, *start.parents]:
        if (p / "pyproject.toml").exists():
            return p
    return start

PROJECT_ROOT = _find_project_root(Path.cwd())
sys.path.insert(0, str(PROJECT_ROOT / "src"))
'''


def nb(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell(source) if kind == "md" else nbf.v4.new_code_cell(source)
        for kind, source in cells
    ]
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return notebook


# ---------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------

part1_cells = [
    ("md", """\
# BIO482 MiniProject -- Part 1: Passive membrane properties

Computes, for every whole-cell recording obtained during **free whisking**
(grouped by cell type: EXC, PV, VIP, SST): spontaneous firing rate, action
potential threshold and duration, mean and SD of the subthreshold membrane
potential, and its FFT spectrum.

Python translation of `MiniProject_part1_Analysis.m` +
`MiniProject_part1_Figures_Tables.m`. Run the cells top to bottom -- it
requires the converted dataset under `converted_data/` (see the project
README's step 2 if that folder doesn't exist yet)."""),
    ("code", """\
%matplotlib inline
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
"""
     + SETUP_HEADER
     + """
from bio482.ap_detection import cut_aps, detect_aps
from bio482.analysis_utils import compute_ffts, subthreshold_vm_stats
from bio482.io import Bio482Dataset
from bio482.figures import compare_across_cell_classes
from bio482.plotting import CELL_TYPE_COLORS, CELL_TYPES, apply_style, plot_mean_fft, save_figure
from bio482.stats_utils import corrcoef_with_pvalues, linear_fit

apply_style()

DATA_DIR = PROJECT_ROOT / "converted_data"
RESULTS_DIR = PROJECT_ROOT / "Results"
FIGURES_DIR = PROJECT_ROOT / "SavedFigures"
TABLES_DIR = PROJECT_ROOT / "Tables"
for d in (RESULTS_DIR, FIGURES_DIR, TABLES_DIR):
    d.mkdir(parents=True, exist_ok=True)

SWEEP_TYPE = "free whisking"
TIME_WINDOW = 2.0                # s, window used to analyze Vm
FREQ_BAND_LIM = [1, 10, 30, 90]  # Hz, low/high frequency band limits
"""),
    ("md", "## Load the dataset"),
    ("code", """\
print("LOAD Data")
ds = Bio482Dataset(DATA_DIR)
print("Data LOADED")
ds.metadata.head()"""),
    ("md", """\
## Example Vm trace with AP threshold/peak markers

Detects APs on one example sweep and marks each threshold crossing (red)
and peak (blue) on the raw trace."""),
    ("code", """\
EXAMPLE_SWEEP_INDEX = 119  # MATLAB script uses sweep=120 (1-based)
example_row = ds.metadata.loc[ds.metadata["sweep_index"] == EXAMPLE_SWEEP_INDEX].iloc[0]
print(f"Cell_ID = {example_row['Cell_ID']}")

sweep = ds.get_sweep(EXAMPLE_SWEEP_INDEX)
sr_vm = example_row["Sweep_MembranePotential_SamplingRate"]
vm_deriv_thrs = example_row["Cell_APThreshold_Slope"]
ap_param = detect_aps(sweep.membrane_potential, sr_vm, vm_deriv_thrs)
rec_dur = sweep.membrane_potential.size / sr_vm
time_vect = np.linspace(0, rec_dur, sweep.membrane_potential.size)

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(time_vect, sweep.membrane_potential, color="black")
if ap_param.shape[0]:
    ax.plot(ap_param[:, 0], ap_param[:, 1], "o", color="red")
    ax.plot(ap_param[:, 2], ap_param[:, 3], "o", color="blue")
ax.set_xlim(0, 10)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Vm (V)")
ax.set_title(f"cell ID = {example_row['Cell_ID']}")
ax.tick_params(direction="out")
save_figure(fig, FIGURES_DIR / "0_Example_Vm_AP_Thresholds")"""),
    ("md", """\
## Loop through cell types, cells, and sweeps

For each cell: detect APs on every sweep, subtract them to get the
subthreshold Vm, then compute the firing rate, AP threshold/duration,
mean/SD Vm, and the Vm FFT spectrum (averaged across 2 s windows). This is
the slow cell -- expect a few minutes for the full dataset."""),
    ("code", """\
result: dict[str, pd.DataFrame] = {}
for cell_type in CELL_TYPES:
    cell_rows = []
    for cell_id, meta_row, sweep_indices in ds.iter_cells(SWEEP_TYPE, cell_type):
        sr_vm = meta_row["Sweep_MembranePotential_SamplingRate"]
        vm_deriv_thrs = meta_row["Cell_APThreshold_Slope"]

        tot_rec_dur = 0.0
        tot_numb_aps = 0
        tot_ap_thrs, tot_ap_dur = [], []
        tot_mean_vm, tot_sd_vm, tot_fft = [], [], []

        for sweep_index in sweep_indices:
            vm = ds.get_sweep(sweep_index).membrane_potential

            rec_dur = vm.size / sr_vm
            tot_rec_dur += rec_dur

            ap_param = detect_aps(vm, sr_vm, vm_deriv_thrs)
            tot_numb_aps += ap_param.shape[0]

            if ap_param.shape[0] > 0:
                if np.min(ap_param[:, 5]) < 0:
                    print(f"Error AP duration, Cell={cell_id}")
                vm_sub = cut_aps(vm, sr_vm, ap_param[:, 2], ap_param[:, 0])
                tot_ap_thrs.append(ap_param[:, 1])
                tot_ap_dur.append(ap_param[:, 5])
            else:
                vm_sub = vm

            mean_vm, sd_vm = subthreshold_vm_stats(vm_sub, sr_vm, TIME_WINDOW)
            tot_mean_vm.append(mean_vm)
            tot_sd_vm.append(sd_vm)
            tot_fft.append(compute_ffts(vm_sub, sr_vm, TIME_WINDOW))

        tot_ap_thrs = np.concatenate(tot_ap_thrs) if tot_ap_thrs else np.array([])
        tot_ap_dur = np.concatenate(tot_ap_dur) if tot_ap_dur else np.array([])
        tot_mean_vm = np.concatenate(tot_mean_vm)
        tot_sd_vm = np.concatenate(tot_sd_vm)
        tot_fft = np.hstack(tot_fft)  # (n_freq_bins, n_windows_total)

        mean_fft = np.mean(tot_fft, axis=1)
        step = TIME_WINDOW * sr_vm
        nfft = 1 << int(np.ceil(np.log2(step)))
        # 0-based frequency-bin indices (MATLAB computes the 1-based version, "+1")
        freq_band_ppt = np.round((np.array(FREQ_BAND_LIM) * nfft) / sr_vm).astype(int)

        cell_rows.append(
            {
                "Cell_Name": cell_id,
                "Cell_Type": meta_row["Cell_Type"],
                "Cell_Depth": meta_row["Cell_Depth"],
                "Cell_Layer": meta_row["Cell_Layer"],
                "Cell_Anatomy_1": meta_row["Cell_Anatomy_1"],
                "Cell_Anatomy_2": meta_row["Cell_Anatomy_2"],
                "SR_Vm": sr_vm,
                "Firing_Rate": tot_numb_aps / tot_rec_dur,
                "AP_Threshold": np.nanmean(tot_ap_thrs) if tot_ap_thrs.size else np.nan,
                "AP_Duration": np.nanmean(tot_ap_dur) if tot_ap_dur.size else np.nan,
                "mean_Vm": np.mean(tot_mean_vm),
                "SD_Vm": np.mean(tot_sd_vm),
                "FFT": mean_fft,
                "FFT_LF": np.mean(mean_fft[freq_band_ppt[0] : freq_band_ppt[1] + 1]),
                "FFT_HF": np.mean(mean_fft[freq_band_ppt[2] : freq_band_ppt[3] + 1]),
            }
        )

    result[cell_type] = pd.DataFrame(cell_rows)
    print(f"{cell_type}: {len(cell_rows)} cells processed")"""),
    ("md", "## Result table (all cell types combined)"),
    ("code", """\
all_cells = pd.concat(result.values(), ignore_index=True)
result_table = pd.DataFrame(
    {
        "cell_id": all_cells["Cell_Name"],
        "cell_type": all_cells["Cell_Type"],
        "firing_rate": all_cells["Firing_Rate"],
        "ap_threshold": all_cells["AP_Threshold"] * 1000,  # V -> mV
        "ap_duration": all_cells["AP_Duration"],
        "mean_vm": all_cells["mean_Vm"] * 1000,  # V -> mV
        "std_vm": all_cells["SD_Vm"] * 1000,  # V -> mV
        "fft_low": all_cells["FFT_LF"] * 1000,  # V -> mV
        "fft_high": all_cells["FFT_HF"] * 1000,  # V -> mV
    }
)
result_table.to_csv(TABLES_DIR / "Result_Table_Part1.csv", sep=";", index=False)
result_table"""),
    ("code", """\
with open(RESULTS_DIR / "Result_1.pkl", "wb") as f:
    pickle.dump(result, f)
print("RESULT SAVED to Results/Result_1.pkl")"""),
    ("md", "## Summary table: means +/- SD per cell class"),
    ("code", """\
rows = []
for cell_type in CELL_TYPES:
    df = result[cell_type]
    rows.append(
        {
            "Cell Class": cell_type,
            "Mean Firing Rate": np.nanmean(df["Firing_Rate"]),
            "SD1": np.nanstd(df["Firing_Rate"], ddof=1),
            "Mean AP Threshold": np.nanmean(df["AP_Threshold"]) * 1000,
            "SD2": np.nanstd(df["AP_Threshold"], ddof=1) * 1000,
            "Mean AP Duration": np.nanmean(df["AP_Duration"]),
            "SD3": np.nanstd(df["AP_Duration"], ddof=1),
            "Mean Vm": np.nanmean(df["mean_Vm"]) * 1000,
            "SD4": np.nanstd(df["mean_Vm"], ddof=1) * 1000,
            "Mean Vm SD": np.nanmean(df["SD_Vm"]) * 1000,
            "SD5": np.nanstd(df["SD_Vm"], ddof=1) * 1000,
            "Mean LF FFT": np.nanmean(df["FFT_LF"]) * 1000,
            "SD6": np.nanstd(df["FFT_LF"], ddof=1) * 1000,
            "Mean HF FFT": np.nanmean(df["FFT_HF"]) * 1000,
            "SD7": np.nanstd(df["FFT_HF"], ddof=1) * 1000,
        }
    )
mean_table = pd.DataFrame(rows)
mean_table.to_excel(TABLES_DIR / "Mean_Table_Part1.xlsx", index=False)
mean_table"""),
    ("md", "## Mean firing rate across cell classes"),
    ("code", """\
fr_values, *_ = compare_across_cell_classes(
    plt, result, "Firing_Rate", "FR (Hz)", (-1, 140), "Mean Firing Rate", FIGURES_DIR / "1_Mean_Firing_Rate"
)"""),
    ("md", "## Mean AP duration across cell classes"),
    ("code", """\
dur_values, *_ = compare_across_cell_classes(
    plt, result, "AP_Duration", "Duration (ms)", (0, 4), "Mean AP duration", FIGURES_DIR / "2_Mean_AP_Duration"
)"""),
    ("md", "## Firing rate vs. AP duration"),
    ("code", """\
log_fr = {c: np.log10(fr_values[c]) for c in CELL_TYPES}
all_cells_fr = pd.concat(
    [pd.DataFrame({"log_fr": log_fr[c], "ap_dur": dur_values[c]}) for c in CELL_TYPES],
    ignore_index=True,
)
all_cells_fr = all_cells_fr.replace([np.inf, -np.inf], np.nan).dropna()
corr_r, corr_p = corrcoef_with_pvalues(all_cells_fr[["ap_dur", "log_fr"]].to_numpy())
slope, intercept, predict = linear_fit(all_cells_fr["ap_dur"], all_cells_fr["log_fr"])

fig, ax = plt.subplots()
for c in CELL_TYPES:
    ax.plot(dur_values[c], log_fr[c], "o", color=CELL_TYPE_COLORS[c])
x_fit = np.linspace(0, 3.5, 100)
ax.plot(x_fit, predict(x_fit), "b-")
ax.tick_params(direction="out")
ax.set_xlim(0, 3.5)
ax.set_ylim(-2.5, 2.5)
ax.set_title("Mean Firing rate vs AP duration")
ax.set_xlabel("AP Duration (ms)")
ax.set_ylabel("Log Firing Rate (Hz)")
r, p = corr_r[0, 1], corr_p[0, 1]
ax.text(1.5, -1.8, f"r= {r:.3g}", fontsize=8)
ax.text(1.5, -2.0, f"p= {p:.3g}", fontsize=8)
save_figure(fig, FIGURES_DIR / "3_Mean_FRvsAP_Duration")"""),
    ("md", "## Mean Vm and Vm SD across cell classes"),
    ("code", """\
vm_values, *_ = compare_across_cell_classes(
    plt, result, "mean_Vm", "Vm (mV)", (-75, -35), "Mean Vm", FIGURES_DIR / "4_Mean_Vm", scale=1000
)"""),
    ("code", """\
vm_sd_values, *_ = compare_across_cell_classes(
    plt, result, "SD_Vm", "Vm SD (mV)", (0, 12), "Mean Vm SD", FIGURES_DIR / "5_Mean_Vm_SD", scale=1000
)"""),
    ("md", "## Grand-average FFT spectra per cell class"),
    ("code", """\
fig, ax = plt.subplots()
sr_vm = result["EXC"]["SR_Vm"].iloc[0]
for c in CELL_TYPES:
    fft_mtrx = np.stack(result[c]["FFT"].to_numpy()) * 1000  # V -> mV
    plot_mean_fft(ax, fft_mtrx, sr_vm, CELL_TYPE_COLORS[c], label=c)
ax.tick_params(direction="out")
ax.set_xlim(0.5, 100)
ax.set_ylim(0, 1.5)
ax.set_title("GRD AVG FFTs")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Amplitude (mV)")
ax.legend()
save_figure(fig, FIGURES_DIR / "6_GRD_AVG_FFTs")"""),
    ("md", "## Mean low-frequency FFT amplitude across cell classes"),
    ("code", """\
fft_lf_values, *_ = compare_across_cell_classes(
    plt, result, "FFT_LF", "Amplitude (mV)", (0, 1.5), "Mean LF FFT", FIGURES_DIR / "7_Mean_FFT_LF", scale=1000
)"""),
    ("md", "## Firing rate vs. AP threshold / mean Vm / Vm SD"),
    ("code", """\
ap_thr_values = {c: result[c]["AP_Threshold"].to_numpy(dtype=float) * 1000 for c in CELL_TYPES}

combined = pd.concat(
    [
        pd.DataFrame(
            {"log_fr": log_fr[c], "ap_thr": ap_thr_values[c], "vm": vm_values[c], "vm_sd": vm_sd_values[c]}
        )
        for c in CELL_TYPES
    ],
    ignore_index=True,
)
combined = combined.replace([np.inf, -np.inf], np.nan).dropna()
corr_r2, corr_p2 = corrcoef_with_pvalues(combined[["log_fr", "ap_thr", "vm", "vm_sd"]].to_numpy())

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
panels = [
    ("ap_thr", 0, "AP Threshold (mV)", (-55, -25), (-3, 3), -50, [2.8, 2.3]),
    ("vm", 1, "Mean Vm (mV)", (-75, -35), (-3, 3), -70, [2.8, 2.3]),
    ("vm_sd", 2, "Vm SD (mV)", (0, 11), (-3, 3), 1, [2.8, 2.3]),
]
for key, col, xlabel, xlim, ylim, text_x, text_ys in panels:
    ax = axes[col]
    x_all = combined[key].to_numpy()
    y_all = combined["log_fr"].to_numpy()
    slope, intercept, predict = linear_fit(x_all, y_all)
    for c in CELL_TYPES:
        src = ap_thr_values if key == "ap_thr" else (vm_values if key == "vm" else vm_sd_values)
        marker = "^" if c == "EXC" else "o"
        ax.plot(src[c], log_fr[c], marker, color=CELL_TYPE_COLORS[c])
    x_fit = np.linspace(*xlim, 100)
    ax.plot(x_fit, predict(x_fit), "b-")
    ax.tick_params(direction="out")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(f"Mean Firing rate vs {xlabel.split(' (')[0]}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("log Firing Rate (Hz)")
    r = corr_r2[0, col + 1]
    p = corr_p2[0, col + 1]
    ax.text(text_x, text_ys[0], f"r= {r:.3g}", fontsize=8)
    ax.text(text_x, text_ys[1], f"p= {p:.3g}", fontsize=8)
save_figure(fig, FIGURES_DIR / "8_Mean_FR_Correlations")"""),
    ("code", "ds.close()"),
]

nbf.write(nb(part1_cells), NOTEBOOKS_DIR / "Part1_MiniProject.ipynb")
print("wrote Part1_MiniProject.ipynb")


# ---------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------

part2_cells = [
    ("md", """\
# BIO482 MiniProject -- Part 2: Whisking-onset triggered responses

Computes, for every cell recorded during **free whisking**, the
whisking-onset triggered average of Vm, whisker angle, and AP firing, plus
the pre/post-onset amplitude change in each.

Python translation of `MiniProject_part2_Analysis.m` +
`MiniProject_part2_Figures_Tables.m`."""),
    ("code", """\
%matplotlib inline
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
"""
     + SETUP_HEADER
     + """
from bio482.ap_detection import cut_aps, detect_aps, times_to_vector
from bio482.analysis_utils import event_triggered_signal
from bio482.io import Bio482Dataset
from bio482.figures import compare_change_across_classes, grand_average_psth, grand_average_trace, plot_band
from bio482.plotting import CELL_TYPE_COLORS, CELL_TYPES, apply_style, save_figure
from bio482.stats_utils import corrcoef_with_pvalues, linear_fit

apply_style()

DATA_DIR = PROJECT_ROOT / "converted_data"
RESULTS_DIR = PROJECT_ROOT / "Results"
FIGURES_DIR = PROJECT_ROOT / "SavedFigures"
TABLES_DIR = PROJECT_ROOT / "Tables"
for d in (RESULTS_DIR, FIGURES_DIR, TABLES_DIR):
    d.mkdir(parents=True, exist_ok=True)

SWEEP_TYPE = "free whisking"
PRE_WINDOW = 0.5          # s, time before whisking onset
POST_WINDOW = 0.5         # s, time after whisking onset
MIN_EVENT_DUR = 0.2       # s, minimal whisking-episode duration to consider
MIN_ITI = 0.5             # s, minimal interval between consecutive episodes
MIN_NUMB_TRIAL = 3        # minimal number of onset trials to keep a cell
WP_LEVELS_TIMES = [(-0.5, -0.3), (0.0, 0.2)]   # pre/post windows for WP amplitude
VM_LEVELS_TIMES = [(-0.5, -0.3), (0.0, 0.2)]   # pre/post windows for Vm amplitude
AP_FR_TIMES = [(-0.5, -0.3), (0.0, 0.2)]       # pre/post windows for firing rate

T_BEF, T_AFT = -0.5, 0.5
BASELINE_WP = (-0.5, 0.0)
BASELINE_VM = (-0.5, -0.3)
BIN_SIZE = 0.05
WP_RANGE, VM_RANGE, AP_RANGE = (-2, 15), (-3, 5), (-10, 20)


def _level_mean(avg_trace, level_times, pre_window, sr):
    lev1 = round((level_times[0] + pre_window) * sr + 1)
    lev2 = round((level_times[1] + pre_window) * sr)
    return float(np.mean(avg_trace[lev1 - 1 : lev2]))


def _level_rate(avg_trace, level_times, pre_window, sr):
    lev1 = round((level_times[0] + pre_window) * sr + 1)
    lev2 = round((level_times[1] + pre_window) * sr)
    duration = level_times[1] - level_times[0]
    return float(np.sum(avg_trace[lev1 - 1 : lev2]) / duration)
"""),
    ("md", "## Load the dataset"),
    ("code", """\
print("LOAD Data")
ds = Bio482Dataset(DATA_DIR)
print("Data LOADED")
ds.metadata.head()"""),
    ("md", """\
## Loop through cell types, cells, and sweeps

For each cell: detect and subtract APs, then cut Vm/whisker-angle/AP-vector
segments around every qualifying whisking onset and average them. This is
the slow cell -- expect a few minutes for the full dataset."""),
    ("code", """\
result: dict[str, pd.DataFrame] = {}
for cell_type in CELL_TYPES:
    cell_rows = []
    for cell_id, meta_row, sweep_indices in ds.iter_cells(SWEEP_TYPE, cell_type):
        sr_vm = meta_row["Sweep_MembranePotential_SamplingRate"]
        sr_wp = meta_row["Sweep_WhiskerAngle_SamplingRate"]
        vm_deriv_thrs = meta_row["Cell_APThreshold_Slope"]

        tot_vm, tot_wp, tot_ap = [], [], []

        for sweep_index in sweep_indices:
            sw = ds.get_sweep(sweep_index)
            vm = sw.membrane_potential
            whisker_angle = sw.whisker_angle
            event_times = sw.whisking_times

            ap_param = detect_aps(vm, sr_vm, vm_deriv_thrs)
            if ap_param.shape[0] > 0:
                vm_sub = cut_aps(vm, sr_vm, ap_param[:, 2], ap_param[:, 0])
                ap_vect = times_to_vector(ap_param[:, 2], sr_vm, vm_sub.size)
            else:
                vm_sub = vm
                ap_vect = np.zeros(vm_sub.size)

            vm_mtrx = event_triggered_signal(
                vm_sub, sr_vm, event_times, PRE_WINDOW, POST_WINDOW, MIN_EVENT_DUR, MIN_ITI
            )
            wp_mtrx = event_triggered_signal(
                whisker_angle, sr_wp, event_times, PRE_WINDOW, POST_WINDOW, MIN_EVENT_DUR, MIN_ITI
            )
            ap_mtrx = event_triggered_signal(
                ap_vect, sr_vm, event_times, PRE_WINDOW, POST_WINDOW, MIN_EVENT_DUR, MIN_ITI
            )

            if vm_mtrx.shape[1]:
                tot_vm.append(vm_mtrx)
            if wp_mtrx.shape[1]:
                tot_wp.append(wp_mtrx)
            if ap_mtrx.shape[1]:
                tot_ap.append(ap_mtrx)

        tot_vm = np.hstack(tot_vm) if tot_vm else np.empty((0, 0))
        tot_wp = np.hstack(tot_wp) if tot_wp else np.empty((0, 0))
        tot_ap = np.hstack(tot_ap) if tot_ap else np.empty((0, 0))
        n_onset = tot_vm.shape[1]

        row = {
            "Cell_Name": cell_id,
            "Cell_Type": meta_row["Cell_Type"],
            "Cell_Depth": meta_row["Cell_Depth"],
            "Cell_Layer": meta_row["Cell_Layer"],
            "Cell_Anatomy_1": meta_row["Cell_Anatomy_1"],
            "Cell_Anatomy_2": meta_row["Cell_Anatomy_2"],
            "SR_Vm": sr_vm,
            "SR_WP": sr_wp,
            "Numb_Onset": n_onset,
        }

        if n_onset >= MIN_NUMB_TRIAL:
            vm_avg = np.mean(tot_vm, axis=1)
            wp_avg = np.mean(tot_wp, axis=1)
            ap_avg = np.mean(tot_ap, axis=1)

            row["Vm_avg"] = vm_avg
            row["WP_avg"] = wp_avg
            row["AP_avg"] = ap_avg
            row["WP_Amplitude_pre"] = _level_mean(wp_avg, WP_LEVELS_TIMES[0], PRE_WINDOW, sr_wp)
            row["WP_Amplitude_post"] = _level_mean(wp_avg, WP_LEVELS_TIMES[1], PRE_WINDOW, sr_wp)
            row["Vm_Amplitude_pre"] = _level_mean(vm_avg, VM_LEVELS_TIMES[0], PRE_WINDOW, sr_vm)
            row["Vm_Amplitude_post"] = _level_mean(vm_avg, VM_LEVELS_TIMES[1], PRE_WINDOW, sr_vm)
            row["AP_FiringRate_pre"] = _level_rate(ap_avg, AP_FR_TIMES[0], PRE_WINDOW, sr_vm)
            row["AP_FiringRate_post"] = _level_rate(ap_avg, AP_FR_TIMES[1], PRE_WINDOW, sr_vm)
        else:
            row["Vm_avg"] = np.nan
            row["WP_avg"] = np.nan
            row["AP_avg"] = np.nan
            row["WP_Amplitude_pre"] = np.nan
            row["WP_Amplitude_post"] = np.nan
            row["Vm_Amplitude_pre"] = np.nan
            row["Vm_Amplitude_post"] = np.nan
            row["AP_FiringRate_pre"] = np.nan
            row["AP_FiringRate_post"] = np.nan

        cell_rows.append(row)

    result[cell_type] = pd.DataFrame(cell_rows)
    print(f"{cell_type}: {len(cell_rows)} cells processed")"""),
    ("md", "## Result table (all cell types combined)"),
    ("code", """\
all_cells = pd.concat(result.values(), ignore_index=True)
result_table = pd.DataFrame(
    {
        "cell_id": all_cells["Cell_Name"],
        "cell_type": all_cells["Cell_Type"],
        "numb_events": all_cells["Numb_Onset"],
        "wp_amplitude_pre": all_cells["WP_Amplitude_pre"],
        "wp_amplitude_post": all_cells["WP_Amplitude_post"],
        "vm_amplitude_pre": all_cells["Vm_Amplitude_pre"] * 1000,
        "vm_amplitude_post": all_cells["Vm_Amplitude_post"] * 1000,
        "ap_fr_pre": all_cells["AP_FiringRate_pre"],
        "ap_fr_post": all_cells["AP_FiringRate_post"],
    }
)
result_table["delta_wp"] = result_table["wp_amplitude_post"] - result_table["wp_amplitude_pre"]
result_table["delta_vm"] = result_table["vm_amplitude_post"] - result_table["vm_amplitude_pre"]
result_table["delta_ap"] = result_table["ap_fr_post"] - result_table["ap_fr_pre"]
result_table.to_csv(TABLES_DIR / "Result_Table_Part2.csv", sep=";", index=False)
result_table"""),
    ("code", """\
with open(RESULTS_DIR / "Result_2.pkl", "wb") as f:
    pickle.dump(result, f)
print("RESULT SAVED to Results/Result_2.pkl")"""),
    ("md", "## Summary table: mean change per cell class"),
    ("code", """\
rows = []
for cell_type in CELL_TYPES:
    df = result[cell_type]
    delta_fr = (df["AP_FiringRate_post"] - df["AP_FiringRate_pre"]).to_numpy(dtype=float)
    delta_vm = (df["Vm_Amplitude_post"] - df["Vm_Amplitude_pre"]).to_numpy(dtype=float) * 1000
    rows.append(
        {
            "Cell Class": cell_type,
            "Change Firing Rate": np.nanmean(delta_fr),
            "SD1": np.nanstd(delta_fr, ddof=1),
            "Change Vm": np.nanmean(delta_vm),
            "SD2": np.nanstd(delta_vm, ddof=1),
        }
    )
mean_table = pd.DataFrame(rows)
mean_table.to_excel(TABLES_DIR / "Mean_Table_Part2.xlsx", index=False)
mean_table"""),
    ("md", """\
## Grand-average whisking-onset triggered responses

Baseline-subtracted grand average (+/- SEM) of whisker angle, Vm, and AP
firing rate (PSTH) around whisking onset, for each cell class."""),
    ("code", """\
grd_wp, grd_vm, grd_ap_time, grd_ap = {}, {}, {}, {}
for c in CELL_TYPES:
    grd_wp[c] = grand_average_trace(result[c], "WP_avg", "SR_WP", BASELINE_WP, T_BEF)
    grd_vm[c] = grand_average_trace(result[c], "Vm_avg", "SR_Vm", BASELINE_VM, T_BEF, scale=1000)
    t, mean, sem = grand_average_psth(result[c], "SR_Vm", BASELINE_VM, T_BEF, T_AFT, BIN_SIZE)
    grd_ap_time[c] = t
    grd_ap[c] = (mean, sem)

n_wp_samples = grd_wp["EXC"][0].size
n_vm_samples = grd_vm["EXC"][0].size
time_wp = np.linspace(T_BEF, T_AFT, n_wp_samples)
time_vm = np.linspace(T_BEF, T_AFT, n_vm_samples)

fig, axes = plt.subplots(3, 4, figsize=(12, 8))
for col, c in enumerate(CELL_TYPES):
    mean, sem = grd_wp[c]
    plot_band(axes[0, col], time_wp, mean, sem, [(0, 0.8, 0), (0, 0.5, 0)], (-0.5, 0.5), WP_RANGE)
    axes[0, col].set_title(c)
    axes[0, col].set_xlabel("Time (s)")
    axes[0, col].set_ylabel("deg")

    mean, sem = grd_vm[c]
    plot_band(axes[1, col], time_vm, mean, sem, [CELL_TYPE_COLORS[c], CELL_TYPE_COLORS[c]], (-0.5, 0.5), VM_RANGE)
    axes[1, col].set_title(c)
    axes[1, col].set_xlabel("Time (s)")
    axes[1, col].set_ylabel("Vm (mV)")

    mean, sem = grd_ap[c]
    plot_band(
        axes[2, col], grd_ap_time[c], mean, sem, [CELL_TYPE_COLORS[c], CELL_TYPE_COLORS[c]],
        (-0.5, 0.5), AP_RANGE, stairs=True,
    )
    axes[2, col].set_title(c)
    axes[2, col].set_xlabel("Time (s)")
    axes[2, col].set_ylabel("FR (Hz)")

fig.tight_layout()
save_figure(fig, FIGURES_DIR / "9_WhiskOnset_GRD_AVG")"""),
    ("md", "## Vm change at whisking onset"),
    ("code", """\
_ = compare_change_across_classes(
    plt, result, "Vm_Amplitude_pre", "Vm_Amplitude_post", "Vm (mV)", (-10, 15),
    "Whisking onset Vm change", FIGURES_DIR / "10_WhiskOnset_Vm_Amplitude", scale=1000,
)"""),
    ("md", "## Firing-rate change at whisking onset"),
    ("code", """\
_ = compare_change_across_classes(
    plt, result, "AP_FiringRate_pre", "AP_FiringRate_post", "FR (Hz)", (-30, 60),
    "Whisking onset delta FR", FIGURES_DIR / "11_WhiskOnset_DeltaFR", text_ys=(20, 50),
)"""),
    ("md", "## Correlation between the Vm change and the firing-rate change"),
    ("code", """\
fig, axes = plt.subplots(2, 2, figsize=(8, 8))
for ax, c in zip(axes.flat, CELL_TYPES):
    df = result[c]
    vm_amp = ((df["Vm_Amplitude_post"] - df["Vm_Amplitude_pre"]) * 1000).to_numpy(dtype=float)
    ap_amp = (df["AP_FiringRate_post"] - df["AP_FiringRate_pre"]).to_numpy(dtype=float)
    mask = ~np.isnan(vm_amp) & ~np.isnan(ap_amp)
    vm_amp, ap_amp = vm_amp[mask], ap_amp[mask]

    r, p = corrcoef_with_pvalues(np.column_stack([vm_amp, ap_amp]))
    slope, intercept, predict = linear_fit(vm_amp, ap_amp)

    ax.plot(vm_amp, ap_amp, "o", color=CELL_TYPE_COLORS[c])
    ax.plot([0, 0], [-25, 70], color=(0, 0, 0))
    ax.plot([-10, 15], [0, 0], color=(0, 0, 0))
    x_fit = np.linspace(-10, 15, 100)
    ax.plot(x_fit, predict(x_fit), "b-")
    ax.tick_params(direction="out")
    ax.set_xlim(-10, 15)
    ax.set_ylim(-25, 70)
    ax.set_title(c)
    ax.set_xlabel("Delta Vm (mV)")
    ax.set_ylabel("Delta FR (Hz)")
    ax.text(-8, 60, f"r={r[0, 1]:.3g}", fontsize=8)
    ax.text(-8, 50, f"p={p[0, 1]:.3g}", fontsize=8)

fig.tight_layout()
save_figure(fig, FIGURES_DIR / "12_Whisking_Onset_DeltaFRvsVm")"""),
    ("code", "ds.close()"),
]

nbf.write(nb(part2_cells), NOTEBOOKS_DIR / "Part2_MiniProject.ipynb")
print("wrote Part2_MiniProject.ipynb")


# ---------------------------------------------------------------------------
# Part 3
# ---------------------------------------------------------------------------

part3_cells = [
    ("md", """\
# BIO482 MiniProject -- Part 3: Active-touch triggered responses

Computes, for every cell recorded during **active touch**, the
active-contact triggered average of Vm, whisker angle, and AP firing, plus
the pre/post-contact amplitude change in each. Sweeps without any active
contact event are skipped.

Python translation of `MiniProject_part3_Analysis.m` +
`MiniProject_part3_Figures_Tables.m`."""),
    ("code", """\
%matplotlib inline
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
"""
     + SETUP_HEADER
     + """
from bio482.ap_detection import cut_aps, detect_aps, times_to_vector
from bio482.analysis_utils import event_triggered_signal
from bio482.io import Bio482Dataset
from bio482.figures import compare_change_across_classes, grand_average_psth, grand_average_trace, plot_band
from bio482.plotting import CELL_TYPE_COLORS, CELL_TYPES, apply_style, save_figure
from bio482.stats_utils import corrcoef_with_pvalues, linear_fit

apply_style()

DATA_DIR = PROJECT_ROOT / "converted_data"
RESULTS_DIR = PROJECT_ROOT / "Results"
FIGURES_DIR = PROJECT_ROOT / "SavedFigures"
TABLES_DIR = PROJECT_ROOT / "Tables"
for d in (RESULTS_DIR, FIGURES_DIR, TABLES_DIR):
    d.mkdir(parents=True, exist_ok=True)

SWEEP_TYPE = "active touch"
PRE_WINDOW = 0.2
POST_WINDOW = 0.2
MIN_EVENT_DUR = 0.0001
MIN_ITI = 0.2
MIN_NUMB_TRIAL = 3
WP_LEVELS_TIMES = [(-0.05, 0.0), (0.0, 0.1)]
VM_LEVELS_TIMES = [(-0.05, 0.0), (0.0, 0.1)]
AP_FR_TIMES = [(-0.05, 0.0), (0.0, 0.1)]

T_BEF, T_AFT = -0.2, 0.2
BASELINE_WP = (-0.2, 0.0)
BASELINE_VM = (-0.05, 0.0)
BIN_SIZE = 0.01
X_RANGE = (-0.1, 0.2)
WP_RANGE, VM_RANGE, AP_RANGE = (-5, 20), (-3, 6), (-20, 120)

# per-cell-type axis limits for the final delta-Vm-vs-delta-FR correlation panel
CORR_LIMITS = {
    "EXC": {"xlim": (-5, 15), "ylim": (-10, 40), "text": (1, 35, 1, 30)},
    "PV": {"xlim": (-2, 8), "ylim": (-5, 120), "text": (1, 110, 1, 100)},
    "VIP": {"xlim": (-10, 10), "ylim": (-20, 50), "text": (-8, 40, -8, 35)},
    "SST": {"xlim": (-6, 8), "ylim": (-40, 160), "text": (-5, 140, -5, 120)},
}


def _level_mean(avg_trace, level_times, pre_window, sr):
    lev1 = round((level_times[0] + pre_window) * sr + 1)
    lev2 = round((level_times[1] + pre_window) * sr)
    return float(np.mean(avg_trace[lev1 - 1 : lev2]))


def _level_rate(avg_trace, level_times, pre_window, sr):
    lev1 = round((level_times[0] + pre_window) * sr + 1)
    lev2 = round((level_times[1] + pre_window) * sr)
    duration = level_times[1] - level_times[0]
    return float(np.sum(avg_trace[lev1 - 1 : lev2]) / duration)
"""),
    ("md", "## Load the dataset"),
    ("code", """\
print("LOAD Data")
ds = Bio482Dataset(DATA_DIR)
print("Data LOADED")
ds.metadata.head()"""),
    ("md", """\
## Loop through cell types, cells, and sweeps

For each cell: detect and subtract APs, then cut Vm/whisker-angle/AP-vector
segments around every qualifying active-contact event and average them.
Sweeps with no active-contact event are skipped. This is the slow cell --
expect a few minutes for the full dataset."""),
    ("code", """\
result: dict[str, pd.DataFrame] = {}
for cell_type in CELL_TYPES:
    cell_rows = []
    for cell_id, meta_row, sweep_indices in ds.iter_cells(SWEEP_TYPE, cell_type):
        sr_vm = meta_row["Sweep_MembranePotential_SamplingRate"]
        sr_wp = meta_row["Sweep_WhiskerAngle_SamplingRate"]
        vm_deriv_thrs = meta_row["Cell_APThreshold_Slope"]

        tot_vm, tot_wp, tot_ap = [], [], []

        for sweep_index in sweep_indices:
            sw = ds.get_sweep(sweep_index)
            event_times = sw.active_contact_times
            if event_times.size == 0:
                continue  # no active contact recorded in this sweep

            vm = sw.membrane_potential
            whisker_angle = sw.whisker_angle

            ap_param = detect_aps(vm, sr_vm, vm_deriv_thrs)
            if ap_param.shape[0] > 0:
                vm_sub = cut_aps(vm, sr_vm, ap_param[:, 2], ap_param[:, 0])
                ap_vect = times_to_vector(ap_param[:, 2], sr_vm, vm_sub.size)
            else:
                vm_sub = vm
                ap_vect = np.zeros(vm_sub.size)

            vm_mtrx = event_triggered_signal(
                vm_sub, sr_vm, event_times, PRE_WINDOW, POST_WINDOW, MIN_EVENT_DUR, MIN_ITI
            )
            wp_mtrx = event_triggered_signal(
                whisker_angle, sr_wp, event_times, PRE_WINDOW, POST_WINDOW, MIN_EVENT_DUR, MIN_ITI
            )
            ap_mtrx = event_triggered_signal(
                ap_vect, sr_vm, event_times, PRE_WINDOW, POST_WINDOW, MIN_EVENT_DUR, MIN_ITI
            )

            if vm_mtrx.shape[1]:
                tot_vm.append(vm_mtrx)
            if wp_mtrx.shape[1]:
                tot_wp.append(wp_mtrx)
            if ap_mtrx.shape[1]:
                tot_ap.append(ap_mtrx)

        tot_vm = np.hstack(tot_vm) if tot_vm else np.empty((0, 0))
        tot_wp = np.hstack(tot_wp) if tot_wp else np.empty((0, 0))
        tot_ap = np.hstack(tot_ap) if tot_ap else np.empty((0, 0))
        n_onset = tot_vm.shape[1]

        row = {
            "Cell_Name": cell_id,
            "Cell_Type": meta_row["Cell_Type"],
            "Cell_Depth": meta_row["Cell_Depth"],
            "Cell_Layer": meta_row["Cell_Layer"],
            "Cell_Anatomy_1": meta_row["Cell_Anatomy_1"],
            "Cell_Anatomy_2": meta_row["Cell_Anatomy_2"],
            "SR_Vm": sr_vm,
            "SR_WP": sr_wp,
            "Numb_Onset": n_onset,
        }

        if n_onset >= MIN_NUMB_TRIAL:
            vm_avg = np.mean(tot_vm, axis=1)
            wp_avg = np.mean(tot_wp, axis=1)
            ap_avg = np.mean(tot_ap, axis=1)

            row["Vm_avg"] = vm_avg
            row["WP_avg"] = wp_avg
            row["AP_avg"] = ap_avg
            row["WP_Amplitude_pre"] = _level_mean(wp_avg, WP_LEVELS_TIMES[0], PRE_WINDOW, sr_wp)
            row["WP_Amplitude_post"] = _level_mean(wp_avg, WP_LEVELS_TIMES[1], PRE_WINDOW, sr_wp)
            row["Vm_Amplitude_pre"] = _level_mean(vm_avg, VM_LEVELS_TIMES[0], PRE_WINDOW, sr_vm)
            row["Vm_Amplitude_post"] = _level_mean(vm_avg, VM_LEVELS_TIMES[1], PRE_WINDOW, sr_vm)
            row["AP_FiringRate_pre"] = _level_rate(ap_avg, AP_FR_TIMES[0], PRE_WINDOW, sr_vm)
            row["AP_FiringRate_post"] = _level_rate(ap_avg, AP_FR_TIMES[1], PRE_WINDOW, sr_vm)
        else:
            row["Vm_avg"] = np.nan
            row["WP_avg"] = np.nan
            row["AP_avg"] = np.nan
            row["WP_Amplitude_pre"] = np.nan
            row["WP_Amplitude_post"] = np.nan
            row["Vm_Amplitude_pre"] = np.nan
            row["Vm_Amplitude_post"] = np.nan
            row["AP_FiringRate_pre"] = np.nan
            row["AP_FiringRate_post"] = np.nan

        cell_rows.append(row)

    result[cell_type] = pd.DataFrame(cell_rows)
    print(f"{cell_type}: {len(cell_rows)} cells processed")"""),
    ("md", "## Result table (all cell types combined)"),
    ("code", """\
all_cells = pd.concat(result.values(), ignore_index=True)
result_table = pd.DataFrame(
    {
        "cell_id": all_cells["Cell_Name"],
        "cell_type": all_cells["Cell_Type"],
        "numb_events": all_cells["Numb_Onset"],
        "wp_amplitude_pre": all_cells["WP_Amplitude_pre"],
        "wp_amplitude_post": all_cells["WP_Amplitude_post"],
        "vm_amplitude_pre": all_cells["Vm_Amplitude_pre"] * 1000,
        "vm_amplitude_post": all_cells["Vm_Amplitude_post"] * 1000,
        "ap_fr_pre": all_cells["AP_FiringRate_pre"],
        "ap_fr_post": all_cells["AP_FiringRate_post"],
    }
)
result_table["delta_wp"] = result_table["wp_amplitude_post"] - result_table["wp_amplitude_pre"]
result_table["delta_vm"] = result_table["vm_amplitude_post"] - result_table["vm_amplitude_pre"]
result_table["delta_ap"] = result_table["ap_fr_post"] - result_table["ap_fr_pre"]
result_table.to_csv(TABLES_DIR / "Result_Table_Part3.csv", sep=";", index=False)
result_table"""),
    ("code", """\
with open(RESULTS_DIR / "Result_3.pkl", "wb") as f:
    pickle.dump(result, f)
print("RESULT SAVED to Results/Result_3.pkl")"""),
    ("md", "## Summary table: mean change per cell class"),
    ("code", """\
rows = []
for cell_type in CELL_TYPES:
    df = result[cell_type]
    delta_fr = (df["AP_FiringRate_post"] - df["AP_FiringRate_pre"]).to_numpy(dtype=float)
    delta_vm = (df["Vm_Amplitude_post"] - df["Vm_Amplitude_pre"]).to_numpy(dtype=float) * 1000
    rows.append(
        {
            "Cell Class": cell_type,
            "Change Firing Rate": np.nanmean(delta_fr),
            "SD1": np.nanstd(delta_fr, ddof=1),
            "Change Vm": np.nanmean(delta_vm),
            "SD2": np.nanstd(delta_vm, ddof=1),
        }
    )
mean_table = pd.DataFrame(rows)
mean_table.to_excel(TABLES_DIR / "Mean_Table_Part3.xlsx", index=False)
mean_table"""),
    ("md", """\
## Grand-average active-contact triggered responses

Baseline-subtracted grand average (+/- SEM) of whisker angle, Vm, and AP
firing rate (PSTH) around active-contact onset, for each cell class."""),
    ("code", """\
grd_wp, grd_vm, grd_ap_time, grd_ap = {}, {}, {}, {}
for c in CELL_TYPES:
    grd_wp[c] = grand_average_trace(result[c], "WP_avg", "SR_WP", BASELINE_WP, T_BEF)
    grd_vm[c] = grand_average_trace(result[c], "Vm_avg", "SR_Vm", BASELINE_VM, T_BEF, scale=1000)
    t, mean, sem = grand_average_psth(result[c], "SR_Vm", BASELINE_VM, T_BEF, T_AFT, BIN_SIZE)
    grd_ap_time[c] = t
    grd_ap[c] = (mean, sem)

n_wp_samples = grd_wp["EXC"][0].size
n_vm_samples = grd_vm["EXC"][0].size
time_wp = np.linspace(T_BEF, T_AFT, n_wp_samples)
time_vm = np.linspace(T_BEF, T_AFT, n_vm_samples)

fig, axes = plt.subplots(3, 4, figsize=(12, 8))
for col, c in enumerate(CELL_TYPES):
    mean, sem = grd_wp[c]
    plot_band(axes[0, col], time_wp, mean, sem, [(0, 0.8, 0), (0, 0.5, 0)], X_RANGE, WP_RANGE)
    axes[0, col].set_title(c)
    axes[0, col].set_xlabel("Time (s)")
    axes[0, col].set_ylabel("deg")

    mean, sem = grd_vm[c]
    plot_band(axes[1, col], time_vm, mean, sem, [CELL_TYPE_COLORS[c], CELL_TYPE_COLORS[c]], X_RANGE, VM_RANGE)
    axes[1, col].set_title(c)
    axes[1, col].set_xlabel("Time (s)")
    axes[1, col].set_ylabel("Vm (mV)")

    mean, sem = grd_ap[c]
    plot_band(
        axes[2, col], grd_ap_time[c], mean, sem, [CELL_TYPE_COLORS[c], CELL_TYPE_COLORS[c]],
        X_RANGE, AP_RANGE, stairs=True,
    )
    axes[2, col].set_title(c)
    axes[2, col].set_xlabel("Time (s)")
    axes[2, col].set_ylabel("FR (Hz)")

fig.tight_layout()
save_figure(fig, FIGURES_DIR / "13_ActiveContact_GRD_AVG")"""),
    ("md", "## Vm change at active-contact onset"),
    ("code", """\
_ = compare_change_across_classes(
    plt, result, "Vm_Amplitude_pre", "Vm_Amplitude_post", "Vm (mV)", (-10, 15),
    "Active contact onset Vm change", FIGURES_DIR / "14_ActiveContact_Delta_Vm",
    scale=1000, text_ys=(14, 12, 14, 12),
)"""),
    ("md", "## Firing-rate change at active-contact onset"),
    ("code", """\
_ = compare_change_across_classes(
    plt, result, "AP_FiringRate_pre", "AP_FiringRate_post", "FR (Hz)", (-30, 160),
    "Active contact onset delta FR", FIGURES_DIR / "15_ActiveContact_Delta_FR",
    text_ys=(40, 120, 50, 60),
)"""),
    ("md", "## Correlation between the Vm change and the firing-rate change"),
    ("code", """\
fig, axes = plt.subplots(2, 2, figsize=(8, 8))
for ax, c in zip(axes.flat, CELL_TYPES):
    df = result[c]
    vm_amp = ((df["Vm_Amplitude_post"] - df["Vm_Amplitude_pre"]) * 1000).to_numpy(dtype=float)
    ap_amp = (df["AP_FiringRate_post"] - df["AP_FiringRate_pre"]).to_numpy(dtype=float)
    mask = ~np.isnan(vm_amp) & ~np.isnan(ap_amp)
    vm_amp, ap_amp = vm_amp[mask], ap_amp[mask]

    r, p = corrcoef_with_pvalues(np.column_stack([vm_amp, ap_amp]))
    slope, intercept, predict = linear_fit(vm_amp, ap_amp)

    lims = CORR_LIMITS[c]
    ax.plot(vm_amp, ap_amp, "o", color=CELL_TYPE_COLORS[c])
    ax.plot([0, 0], lims["ylim"], color=(0, 0, 0))
    ax.plot(lims["xlim"], [0, 0], color=(0, 0, 0))
    x_fit = np.linspace(*lims["xlim"], 100)
    ax.plot(x_fit, predict(x_fit), "b-")
    ax.tick_params(direction="out")
    ax.set_xlim(*lims["xlim"])
    ax.set_ylim(*lims["ylim"])
    ax.set_title(c)
    ax.set_xlabel("Delta Vm (mV)")
    ax.set_ylabel("Delta FR (Hz)")
    tx1, ty1, tx2, ty2 = lims["text"]
    ax.text(tx1, ty1, f"r={r[0, 1]:.3g}", fontsize=8)
    ax.text(tx2, ty2, f"p={p[0, 1]:.3g}", fontsize=8)

fig.tight_layout()
save_figure(fig, FIGURES_DIR / "16_ActiveContact_DeltaFRvsVm")"""),
    ("code", "ds.close()"),
]

nbf.write(nb(part3_cells), NOTEBOOKS_DIR / "Part3_MiniProject.ipynb")
print("wrote Part3_MiniProject.ipynb")
