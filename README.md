# BIO482 MiniProject — Python translation

This is a Python translation of the MATLAB analysis pipeline in
`BIO482_MiniProject_2025_Matlab` (whole-cell patch-clamp recordings of
cortical interneurons during free whisking and active touch). It reproduces
every analysis and figure from the three MiniProject parts, on top of an
optimized, Python-native copy of the original dataset.

## Layout

```
BIO482_MiniProject_2025_Python/
├── environment.yml / requirements.txt   # Python environment setup
├── src/bio482/                          # the analysis package
│   ├── convert_data.py                  # .mat -> optimized format converter
│   ├── io.py                            # dataset loader (Bio482Dataset)
│   ├── ap_detection.py                  # Function_Detect_APs / CutAPs / Times2Vect
│   ├── analysis_utils.py                # SubThrsVm / Compute_FFTs / Event_Triggered_Signal / PSTH
│   ├── stats_utils.py                   # Kruskal-Wallis+Dunn, correlation, signed-rank, linear fit
│   ├── figures.py                       # shared per-cell-class comparison + grand-average plot builders
│   ├── plotting.py                      # figure styling, dual eps/jpg export, mean-FFT plot
│   └── signal_utils.py                  # MATLAB-compatible smooth/std/hanning helpers
├── scripts/                             # one script per original .m file (batch/CLI use)
│   ├── part1_analysis.py / part1_figures_tables.py
│   ├── part2_analysis.py / part2_figures_tables.py
│   ├── part3_analysis.py / part3_figures_tables.py
│   └── run_all.py                       # runs all six in order
├── notebooks/                           # same pipeline, as interactive notebooks (see below)
│   ├── Part1_MiniProject.ipynb
│   ├── Part2_MiniProject.ipynb
│   ├── Part3_MiniProject.ipynb
│   └── build_notebooks.py               # (re)generates the three notebooks above
├── converted_data/                      # optimized dataset (generated, see below)
├── Results/, SavedFigures/, Tables/     # pipeline outputs (generated)
```

## 1. Set up the Python environment

**Option A — conda (recommended):**

```bash
conda env create -f Bio482_v3.yml
conda activate bio482
```

**Option B — pip / venv:**

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
```

Either way, install the package itself in editable mode so `import bio482`
works from anywhere (optional — the scripts also work standalone, they add
`src/` to `sys.path` themselves):

```bash
pip install -e .
```

## 2. Convert the original dataset

The original `Data_Bio482.mat` is a MATLAB v7.3 (HDF5) file, ~2.6 GB, that
mixes light per-sweep metadata with heavy per-sweep traces in one big
struct-of-columns. The converter splits it into:

* `converted_data/bio482_metadata.parquet` — one row per sweep, every
  scalar/string field (cell/mouse identity, cell type, sampling rates,
  sweep type...). Loads instantly and is what every analysis script
  filters/groups on (the Python equivalent of the MATLAB scripts'
  `strcmp(...)` selection).
* `converted_data/bio482_traces.h5` — the heavy arrays (membrane potential,
  whisker angle, and the whisking/active-contact/passive-contact/quiet
  event-time matrices), one HDF5 group per sweep, gzip-compressed,
  stored as float32 (halves storage/IO vs. the original float64 with no
  meaningful loss of precision for 16-bit-ADC-resolution recordings).
  Each sweep can be read independently, so scripts never need to hold the
  whole dataset in memory.

Run once:

```bash
python -m bio482.convert_data --source "D:/BIO482_MiniProject_2025_Matlab/Data/Data_Bio482.mat" --out-dir converted_data
```

(On this machine that shrinks the dataset from 2.59 GB to about 1.53 GB and
takes roughly a minute and a half.)

## 3. Run analysis as Jupyter notebooks

`notebooks/Part1_MiniProject.ipynb`, `Part2_MiniProject.ipynb`, and
`Part3_MiniProject.ipynb` are the same three analyses, unrolled into cells
you run and inspect one at a time — closer to how the original MATLAB
scripts are written (they're structured with `%%` cell markers for
MATLAB's own cell-mode execution), and a more natural way to explore the
data or tweak a parameter and immediately see the new figure. Each notebook
combines its part's `_Analysis` and `_Figures_Tables` script into one linear
flow (Analysis's `result` variable is used directly by the figure cells that
follow, without a save/reload round trip), and displays every figure inline
in addition to saving it to `SavedFigures/` as usual.

Launch with:

```bash
jupyter lab notebooks/
```

then open a notebook and "Run All". Each notebook only needs the converted
dataset (step 2 above) to already exist; run the three in any order. The
one slow cell in each ("Loop through cell types...") takes a few minutes on
the full dataset — everything after it (tables, figures, stats) is fast.

`notebooks/build_notebooks.py` is how the three `.ipynb` files were
generated from the same logic as the `scripts/`; re-run it after editing
that generator if you want to rebuild the notebooks from scratch (this will
overwrite any edits made directly in the `.ipynb` files, including their
outputs).

## 4. Browse the raw data (DataViewer)

`notebooks/DataViewer.ipynb` is the Python version of the MATLAB
`DataViewer.m` app: pick a mouse / cell / trial and see the membrane
potential, whisker angle and whisking / quiet / active-contact epochs, with
editable axis limits and Reset scaling / Autoscale / Move back / Move
forwards buttons. It is built with `ipywidgets` (code in
`src/bio482/data_viewer.py`) and reads the converted dataset directly.

## Notes on the translation

* **AP detection / subtraction** (`ap_detection.py`) is a close line-by-line
  port of `Function_Detect_APs.m` / `Function_CutAPs.m` / `Function_Times2Vect.m`,
  including MATLAB-specific behaviour such as `hanning()`'s exact window
  formula and `std()`'s N-1-vs-N normalization convention (see
  `signal_utils.py` docstrings). Indices computed fresh from event times
  are converted from MATLAB's 1-based to Python's 0-based convention at
  the point they're used to slice an array; the one systematic difference
  from MATLAB is a sub-sample offset (≤ 1/sampling-rate, i.e. ≤ 50 µs at
  20 kHz) inherent to that conversion — far below the timescale of every
  analysis window in this project (tens of ms to seconds).
* **Statistics**: MATLAB's `kruskalwallis` + `multcompare(stats)` is
  approximated with `scipy.stats.kruskal` + Dunn's post-hoc test
  (`scikit-posthocs`, Holm-corrected) — the same rank-based idea, but not
  numerically identical to MATLAB's Tukey-Kramer critical-range method.
  `signrank` → `scipy.stats.wilcoxon`; `corrcoef` → a small Pearson
  correlation helper that also returns p-values; `fit(x,y,'poly1')` →
  `numpy.polyfit`.
* **Result structures**: the MATLAB `result` struct (per cell type, per
  cell) is translated to a `dict[str, pandas.DataFrame]` (keyed by cell
  type), pickled to `Results/Result_N.pkl`. Array-valued per-cell fields
  (FFT spectra, event-triggered average traces) are stored as object
  columns of numpy arrays.
