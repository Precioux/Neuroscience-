"""bio482: Python translation of the BIO482 MiniProject MATLAB analysis pipeline.

Sub-modules
-----------
io                 Loading the converted (metadata + traces) dataset.
convert_data       One-off conversion of Data_Bio482.mat into the optimized format.
signal_utils       Small numerical helpers (MATLAB-compatible smoothing/windows).
ap_detection       Action-potential detection / subtraction (Function_Detect_APs, Function_CutAPs, Function_Times2Vect).
analysis_utils     Windowed Vm statistics, FFTs, event-triggered averaging, PSTH.
stats_utils        Kruskal-Wallis + Dunn post-hoc, Pearson correlation with p-values, linear fits.
plotting           Matplotlib helpers mirroring the MATLAB figure styling.
"""

from . import io, convert_data, signal_utils, ap_detection, analysis_utils, stats_utils, plotting, figures

__all__ = [
    "io",
    "convert_data",
    "signal_utils",
    "ap_detection",
    "analysis_utils",
    "stats_utils",
    "plotting",
    "figures",
]
