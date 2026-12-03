"""Loading utilities for the converted (metadata parquet + traces HDF5) dataset.

See :mod:`bio482.convert_data` for how this dataset is produced from the
original ``Data_Bio482.mat`` file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


@dataclass
class SweepData:
    membrane_potential: np.ndarray          # (V)
    whisker_angle: np.ndarray                # (deg)
    whisking_times: np.ndarray               # (n_events, 2) onset/offset (s)
    active_contact_times: np.ndarray         # (n_events, 2)
    passive_contact_times: np.ndarray        # (n_events, 2)
    quiet_times: np.ndarray                  # (n_events, 2)


class Bio482Dataset:
    """Lazy access to the converted BIO482 dataset.

    Metadata (one row per sweep) is loaded eagerly and fully into a pandas
    DataFrame (it is only a few hundred KB). Heavy per-sweep traces are read
    on demand from the HDF5 traces file via :meth:`get_sweep`.
    """

    def __init__(self, data_dir: str | Path):
        data_dir = Path(data_dir)
        self.metadata = pd.read_parquet(data_dir / "bio482_metadata.parquet")
        self._traces_path = data_dir / "bio482_traces.h5"
        self._h5: h5py.File | None = None

    @property
    def h5(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self._traces_path, "r")
        return self._h5

    def close(self):
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def get_sweep(self, sweep_index: int) -> SweepData:
        grp = self.h5[f"sweep_{sweep_index:04d}"]
        return SweepData(
            membrane_potential=grp["membrane_potential"][()].astype(np.float64),
            whisker_angle=grp["whisker_angle"][()].astype(np.float64),
            whisking_times=grp["whisking_times"][()],
            active_contact_times=grp["active_contact_times"][()],
            passive_contact_times=grp["passive_contact_times"][()],
            quiet_times=grp["quiet_times"][()],
        )

    def select(self, sweep_type: str | None = None, cell_type: str | None = None) -> pd.DataFrame:
        """Boolean-filter the metadata table, matching the MATLAB scripts'
        ``strcmp(Data.Sweep_Type, Sweep_Type)`` / ``strcmp(..., Cell_Type)`` selection.
        """
        df = self.metadata
        if sweep_type is not None:
            df = df[df["Sweep_Type"] == sweep_type]
        if cell_type is not None:
            df = df[df["Cell_Type"] == cell_type]
        return df

    def iter_cells(self, sweep_type: str, cell_type: str):
        """Yield ``(cell_id, cell_metadata_row, sweep_indices)`` grouped by cell,
        matching the MATLAB scripts' nested "loop through cell types, loop
        through cells, loop through sweeps" structure. ``cell_metadata_row``
        is the first sweep's metadata row (cell-level fields are constant
        across a cell's sweeps). Cells are sorted alphabetically by ID,
        matching MATLAB's ``unique()`` default (sorted, not first-appearance) order.
        """
        df = self.select(sweep_type=sweep_type, cell_type=cell_type)
        for cell_id, group in df.groupby("Cell_ID", sort=True):
            yield cell_id, group.iloc[0], group["sweep_index"].tolist()
