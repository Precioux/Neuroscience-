"""Interactive per-sweep data viewer for Jupyter (port of ``DataViewer.m``).

The MATLAB GUIDE app is rebuilt with ``ipywidgets``: three cascading
dropdowns (mouse -> cell -> trial), an information panel, editable axis
limits for each of the five panels, and the Reset scaling / Autoscale /
Move back / Move forwards buttons. Figures are redrawn into an ``Output``
widget, so it works with the default ``%matplotlib inline`` backend (no
``ipympl`` needed).

Usage (in a notebook cell)::

    from bio482.data_viewer import DataViewer
    viewer = DataViewer("converted_data")
    viewer.show()
"""

from __future__ import annotations

from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

from .io import Bio482Dataset

LINE_WIDTH = 1.0
FONT_SIZE = 12

# Default axis scaling (DataViewer_OpeningFcn / ResetScalingPushbutton_Callback)
DEFAULT_LIMITS = {
    "time": (0.0, 3000.0),                # ms
    "membrane_potential": (-0.080, 0.040),  # V
    "whisker": (175.0, 250.0),            # deg
    "whisking": (-0.2, 1.2),
    "quiet": (-0.2, 1.2),
    "contact": (-0.2, 1.2),
}

_LIMIT_LABELS = {
    "time": "Time (ms)",
    "membrane_potential": "Vm (V)",
    "whisker": "Whisker (deg)",
    "whisking": "Whisking",
    "quiet": "Quiet",
    "contact": "Contact",
}


def events_to_binary(event_times: np.ndarray, time_vector_ms: np.ndarray) -> np.ndarray:
    """Turn an (N, 2) onset/offset matrix (s) into a 0/1 trace on ``time_vector_ms``.

    Mirrors the MATLAB loop: onsets/offsets are converted to ms and rounded
    to ms precision, then every sample between them (inclusive) is set to 1.
    An empty matrix gives an all-zero trace.
    """
    trace = np.zeros(time_vector_ms.shape, dtype=float)
    for onset, offset in np.round(np.asarray(event_times).reshape(-1, 2) * 1000):
        if np.isnan(onset) or np.isnan(offset):
            continue
        trace[(time_vector_ms >= onset) & (time_vector_ms <= offset)] = 1.0
    return trace


class DataViewer:
    """Browse membrane potential, whisker angle and behavioural epochs sweep by sweep."""

    def __init__(self, data_dir: str | Path):
        self.dataset = Bio482Dataset(data_dir)
        self.metadata = self.dataset.metadata
        self.limits = dict(DEFAULT_LIMITS)
        self.sweep_row = None
        self._building = False

        self._build_widgets()
        self._update_cell_list()

    # ------------------------------------------------------------------ widgets
    def _build_widgets(self):
        mice = sorted(self.metadata["Mouse_Name"].dropna().unique())
        self.mouse_dd = widgets.Dropdown(options=mice, value=mice[0], description="Mouse")
        self.cell_dd = widgets.Dropdown(description="Cell")
        self.trial_dd = widgets.Dropdown(description="Trial")
        self.mouse_dd.observe(lambda _: self._update_cell_list(), names="value")
        self.cell_dd.observe(lambda _: self._update_trial_list(), names="value")
        self.trial_dd.observe(lambda _: self.update(), names="value")

        self.info = widgets.HTML()

        self.limit_boxes = {}
        rows = []
        for key, label in _LIMIT_LABELS.items():
            lo = widgets.FloatText(description="min", layout=widgets.Layout(width="150px"))
            hi = widgets.FloatText(description="max", layout=widgets.Layout(width="150px"))
            lo.observe(self._on_limit_edit, names="value")
            hi.observe(self._on_limit_edit, names="value")
            self.limit_boxes[key] = (lo, hi)
            rows.append(widgets.HBox([widgets.Label(label, layout=widgets.Layout(width="100px")), lo, hi]))
        self._sync_limit_boxes()

        reset_btn = widgets.Button(description="Reset scaling")
        auto_btn = widgets.Button(description="Autoscale")
        back_btn = widgets.Button(description="◀ Move back")
        fwd_btn = widgets.Button(description="Move forwards ▶")
        reset_btn.on_click(lambda _: self.reset_scaling())
        auto_btn.on_click(lambda _: self.autoscale())
        back_btn.on_click(lambda _: self.move(-1))
        fwd_btn.on_click(lambda _: self.move(+1))

        self.plot_out = widgets.Output()

        controls = widgets.VBox([
            widgets.HTML("<b>Selection</b>"), self.mouse_dd, self.cell_dd, self.trial_dd,
            widgets.HTML("<b>Information</b>"), self.info,
            widgets.HTML("<b>Axis scaling</b>"), *rows,
            widgets.HBox([reset_btn, auto_btn]), widgets.HBox([back_btn, fwd_btn]),
        ], layout=widgets.Layout(min_width="430px"))
        self.ui = widgets.HBox([controls, self.plot_out])

    def show(self):
        display(self.ui)

    # --------------------------------------------------------- cascading menus
    def _mouse_rows(self):
        return self.metadata[self.metadata["Mouse_Name"] == self.mouse_dd.value]

    def _update_cell_list(self):
        cells = sorted(int(c) for c in self._mouse_rows()["Cell_Counter"].unique())
        self._building = True
        self.cell_dd.options = cells
        self.cell_dd.value = cells[0]
        self._building = False
        self._update_trial_list()

    def _update_trial_list(self):
        if self._building:
            return
        rows = self._mouse_rows()
        rows = rows[rows["Cell_Counter"] == self.cell_dd.value].sort_values("Sweep_Counter")
        options = [(f"{int(r.Sweep_Counter)} ({r.Sweep_Type})", int(r.Sweep_Counter)) for r in rows.itertuples()]
        self._building = True
        self.trial_dd.options = options
        self.trial_dd.value = options[0][1]
        self._building = False
        self.update()

    # ------------------------------------------------------------ axis limits
    def _sync_limit_boxes(self):
        self._building = True
        for key, (lo, hi) in self.limit_boxes.items():
            lo.value, hi.value = self.limits[key]
        self._building = False

    def _on_limit_edit(self, _change):
        if self._building:
            return
        self.limits = {key: (lo.value, hi.value) for key, (lo, hi) in self.limit_boxes.items()}
        self._draw()

    def reset_scaling(self):
        self.limits = dict(DEFAULT_LIMITS)
        self._sync_limit_boxes()
        self._draw()

    def autoscale(self):
        self.limits.update({
            "time": (float(self.vm_time[0]), float(self.vm_time[-1])),
            "membrane_potential": (float(np.nanmin(self.vm)), float(np.nanmax(self.vm))),
            "whisker": (float(np.nanmin(self.whisker)), float(np.nanmax(self.whisker))),
            "whisking": DEFAULT_LIMITS["whisking"],
            "quiet": DEFAULT_LIMITS["quiet"],
            "contact": DEFAULT_LIMITS["contact"],
        })
        self._sync_limit_boxes()
        self._draw()

    def move(self, direction: int):
        """Shift the time window by 80% of its width (MoveBack/MoveForwardsButton)."""
        t_min, t_max = self.limits["time"]
        shift = (t_max - t_min) * 0.8 * direction
        self.limits["time"] = (t_min + shift, t_max + shift)
        self._sync_limit_boxes()
        self._draw()

    # ------------------------------------------------------------ data + plot
    def update(self):
        """Load the selected sweep (UpdateTimeSeries) and redraw."""
        if self._building:
            return
        rows = self._mouse_rows()
        rows = rows[(rows["Cell_Counter"] == self.cell_dd.value) & (rows["Sweep_Counter"] == self.trial_dd.value)]
        row = rows.iloc[0]
        self.sweep_row = row
        sweep = self.dataset.get_sweep(int(row["sweep_index"]))

        # Time vectors in ms, (1:N) * 1000 / SamplingRate as in MATLAB
        self.vm = sweep.membrane_potential
        self.vm_time = np.arange(1, self.vm.size + 1) * (1000 / row["Sweep_MembranePotential_SamplingRate"])
        self.whisker = sweep.whisker_angle
        self.whisker_time = np.arange(1, self.whisker.size + 1) * (1000 / row["Sweep_WhiskerAngle_SamplingRate"])

        # Epochs sampled on the membrane potential time vector
        self.whisking = events_to_binary(sweep.whisking_times, self.vm_time)
        self.quiet = events_to_binary(sweep.quiet_times, self.vm_time)
        self.contact = events_to_binary(sweep.active_contact_times, self.vm_time)

        self._update_info(row)
        self._draw()

    def _update_info(self, row):
        td = "tdTomato+" if row["Cell_tdTomatoExpressing"] == "True" else "tdTomato-"
        depth = "" if np.isnan(row["Cell_Depth"]) else f"{row['Cell_Depth']:g}"
        start = str(row["Sweep_StartTime"]).replace("T", " ") if row["Sweep_StartTime"] else ""
        items = [
            ("Mouse name", row["Mouse_Name"]),
            ("Mouse genotype", row["Mouse_Genotype_1"]),
            ("Cell number", int(row["Cell_Counter"])),
            ("Cell type", row["Cell_Type"]),
            ("Cell tdTomato", td),
            ("Cell depth (µm)", depth),
            ("Trial number", int(row["Sweep_Counter"])),
            ("Trial type", row["Sweep_Type"]),
            ("Trial start time", start),
        ]
        self.info.value = "<table>" + "".join(
            f"<tr><td style='padding-right:12px'>{k}</td><td><b>{v}</b></td></tr>" for k, v in items
        ) + "</table>"

    def _draw(self):
        if self.sweep_row is None:
            return
        panels = [
            (self.vm_time, self.vm, "k", "Membrane potential (V)", "membrane_potential"),
            (self.whisker_time, self.whisker, "g", "Right whisker (deg)", "whisker"),
            (self.vm_time, self.whisking, "g", "Whisking", "whisking"),
            (self.vm_time, self.quiet, "b", "Quiet", "quiet"),
            (self.vm_time, self.contact, "b", "Contact", "contact"),
        ]
        self.plot_out.clear_output(wait=True)
        with self.plot_out:
            fig, axes = plt.subplots(
                len(panels), 1, figsize=(11, 9), sharex=True,
                gridspec_kw={"height_ratios": [3, 2, 1, 1, 1]},
            )
            t_min, t_max = self.limits["time"]
            for ax, (t, y, color, ylabel, key) in zip(axes, panels):
                # Only draw the visible window: a full sweep is ~10^6 Vm samples
                visible = (t >= t_min) & (t <= t_max)
                ax.plot(t[visible], y[visible], color=color, linewidth=LINE_WIDTH)
                ax.set_xlim(t_min, t_max)
                ax.set_ylim(*self.limits[key])
                ax.set_ylabel(ylabel, fontweight="bold", fontsize=FONT_SIZE)
                ax.tick_params(labelsize=FONT_SIZE)
                ax.spines[["top", "right"]].set_visible(False)
            axes[-1].set_xlabel("Time (ms)", fontweight="bold", fontsize=FONT_SIZE)
            fig.tight_layout()
            plt.show()
