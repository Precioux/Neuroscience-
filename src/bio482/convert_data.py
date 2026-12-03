"""Convert the original ``Data_Bio482.mat`` (MATLAB v7.3 / HDF5) file into an
optimized, Python-native format.

The MATLAB file stores one big struct-of-columns ("Data"), one row per
recording sweep (831 sweeps), mixing small per-sweep metadata (cell ID, cell
type, sampling rates...) with heavy per-sweep traces (membrane potential and
whisker angle, which make up essentially all of the file's 2.6 GB) and
variable-length event-time matrices. Every MATLAB analysis script starts by
loading the *entire* file into memory just to filter/group by the small
metadata fields.

This converter splits that into two files that are each better suited to
their own content:

* ``bio482_metadata.parquet`` -- one row per sweep, every scalar/string
  field. A few hundred KB, loads instantly, and is exactly what pandas
  ``groupby``/boolean filtering (the Python equivalent of the MATLAB
  scripts' ``strcmp`` field selection) is built for.

* ``bio482_traces.h5`` -- the heavy arrays (membrane potential, whisker
  angle, and the whisking/active-contact/passive-contact/quiet time
  matrices), one HDF5 group per sweep, gzip-compressed. Traces are stored
  as float32: the source signals are 16-bit-ADC-resolution recordings, so
  float32 (~7 significant digits) loses no meaningful precision while
  halving storage and I/O time relative to the original float64. Each
  sweep can be read independently without touching the rest of the file.

Usage
-----
    python -m bio482.convert_data \\
        --source "D:/BIO482_MiniProject_2025_Matlab/Data/Data_Bio482.mat" \\
        --out-dir "D:/BIO482_MiniProject_2025_Python/converted_data"
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

_STRING_FIELDS = [
    "Cell_ID",
    "Cell_Type",
    "Cell_Layer",
    "Cell_TargetedBrainArea",
    "Cell_tdTomatoExpressing",
    "Mouse_Name",
    "Mouse_Sex",
    "Sweep_Type",
]

_SCALAR_FIELDS = [
    "Cell_Counter",
    "Cell_APThreshold_Slope",
    "Cell_Depth",
    "Sweep_Counter",
    "Sweep_MembranePotential_SamplingRate",
    "Sweep_WhiskerAngle_SamplingRate",
]

_TRACE_FIELDS = {
    "Sweep_MembranePotential": "membrane_potential",
    "Sweep_WhiskerAngle": "whisker_angle",
}

_EVENT_FIELDS = {
    "Sweep_WhiskingTimes": "whisking_times",
    "Sweep_ActiveContactTimes": "active_contact_times",
    "Sweep_PassiveContactTimes": "passive_contact_times",
    "Sweep_QuietTimes": "quiet_times",
}


def _decode_str(f: h5py.File, ref) -> str | None:
    """Decode a MATLAB char-array cell into a Python string.

    An empty MATLAB string (``''``) is stored as a bare NaN scalar rather
    than a char array; this maps to ``None`` (later becomes NaN/NA in the
    metadata table). A handful of cells are doubly-nested (a 1x1 cell
    holding another reference instead of the char array directly); follow
    the reference chain until an actual array of char codes is reached.
    """
    arr = f[ref][()]
    while arr.dtype == object:
        arr = f[arr.flatten()[0]][()]
    if arr.dtype.kind == "f" and np.all(np.isnan(arr)):
        return None
    return "".join(chr(int(c)) for c in arr.flatten())


def _decode_event_matrix(f: h5py.File, ref) -> np.ndarray:
    """MATLAB's Nx2 (onset, offset) cell -> numpy (N, 2); (0, 2) if empty/NaN.

    A literal MATLAB ``[]`` (0x0 or 0xN empty double) is stored in v7.3
    files with a ``MATLAB_empty`` attribute set on the dataset, and the
    dataset's own contents are then just its (uninformative) dimensions,
    *not* real data -- that attribute must be checked before touching the
    array contents at all.
    """
    obj = f[ref]
    if obj.attrs.get("MATLAB_empty", 0):
        return np.empty((0, 2), dtype=np.float64)
    arr = obj[()]
    if arr.size <= 1 and np.all(np.isnan(arr)):
        return np.empty((0, 2), dtype=np.float64)
    # h5py reads MATLAB's column-major Nx2 array transposed, as (2, N).
    return np.asarray(arr, dtype=np.float64).T


def _datevec_to_iso(vec: np.ndarray, date_only: bool = False):
    vec = np.asarray(vec, dtype=float)
    if vec.size < 3 or np.any(np.isnan(vec[:3])):
        return None
    year, month, day = int(vec[0]), int(vec[1]), int(vec[2])
    try:
        if date_only or vec.size < 6 or np.any(np.isnan(vec[3:6])):
            return f"{year:04d}-{month:02d}-{day:02d}"
        hour, minute, second = int(vec[3]), int(vec[4]), int(round(vec[5]))
        return f"{year:04d}-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:{second:02d}"
    except (ValueError, OverflowError):
        return None


def convert(
    source_path: str | Path,
    out_dir: str | Path,
    compression: str = "gzip",
    compression_opts: int = 4,
) -> None:
    source_path = Path(source_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = out_dir / "bio482_metadata.parquet"
    traces_path = out_dir / "bio482_traces.h5"

    t0 = time.time()
    with h5py.File(source_path, "r") as f_in, h5py.File(traces_path, "w") as f_out:
        data = f_in["Data"]
        n_sweeps = data["Sweep_Type"].shape[1]

        rows = []
        for i in range(n_sweeps):
            row = {"sweep_index": i}

            for field in _STRING_FIELDS:
                row[field] = _decode_str(f_in, data[field][0, i])

            for field in _SCALAR_FIELDS:
                row[field] = float(data[field][0, i])

            row["Cell_Anatomy_1"] = _decode_str(f_in, data["Cell_Anatomy"][0, i])
            row["Cell_Anatomy_2"] = _decode_str(f_in, data["Cell_Anatomy"][1, i])

            row["Mouse_Genotype_1"] = _decode_str(f_in, data["Mouse_Genotype"][0, i])
            row["Mouse_Genotype_2"] = _decode_str(f_in, data["Mouse_Genotype"][1, i])

            row["Sweep_StartTime"] = _datevec_to_iso(data["Sweep_StartTime"][:, i])
            row["Mouse_DateOfBirth"] = _datevec_to_iso(data["Mouse_DateOfBirth"][:, i], date_only=True)

            rows.append(row)

            grp = f_out.create_group(f"sweep_{i:04d}")
            for src_field, dst_name in _TRACE_FIELDS.items():
                arr = f_in[data[src_field][0, i]][()].astype(np.float32).ravel()
                grp.create_dataset(
                    dst_name, data=arr, compression=compression, compression_opts=compression_opts
                )
            for src_field, dst_name in _EVENT_FIELDS.items():
                arr = _decode_event_matrix(f_in, data[src_field][0, i])
                grp.create_dataset(dst_name, data=arr)

            if (i + 1) % 100 == 0 or i == n_sweeps - 1:
                elapsed = time.time() - t0
                print(f"  converted {i + 1}/{n_sweeps} sweeps ({elapsed:.0f}s elapsed)")

    metadata = pd.DataFrame(rows)
    metadata.to_parquet(metadata_path, index=False)

    src_size = source_path.stat().st_size / 1e9
    dst_size = (metadata_path.stat().st_size + traces_path.stat().st_size) / 1e9
    print(f"\nMetadata : {metadata_path}  ({metadata.shape[0]} sweeps x {metadata.shape[1]} fields)")
    print(f"Traces   : {traces_path}")
    print(f"Size     : {src_size:.2f} GB -> {dst_size:.2f} GB")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, help="Path to the original Data_Bio482.mat file")
    parser.add_argument("--out-dir", required=True, help="Directory to write the converted dataset into")
    args = parser.parse_args()
    convert(args.source, args.out_dir)


if __name__ == "__main__":
    main()
