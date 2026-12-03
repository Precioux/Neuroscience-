"""Action-potential detection and subtraction.

Direct translation of ``Function_Detect_APs.m``, ``Function_CutAPs.m`` and
``Function_Times2Vect.m``.

A note on indexing: the MATLAB code mixes two conventions that both
translate cleanly to plain 0-based numpy indexing without any special
per-call offset:

1. Indices computed fresh from ``findpeaks``/``round(time * sr)`` are used
   the same way MATLAB uses them (as *positions* into an array of the same
   length) - translating index-generation and index-use symmetrically to
   0-based numpy reproduces identical relative alignment.
2. Internal loops that walk sample-by-sample (as in ``Function_CutAPs``)
   are translated by keeping the MATLAB arithmetic on the running counters
   literally, and only applying the "-1" MATLAB->numpy conversion at the
   point an array is actually indexed.

The one systematic difference from MATLAB is a constant sub-sample offset
(<= 1/SR_Vm seconds, i.e. 50 microseconds at 20 kHz) inherent to translating
1-based to 0-based indexing; this is far below the timescale of every
downstream analysis window (tens of ms to seconds) in this project.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from .signal_utils import smooth_moving_average, std_matlab

# Column layout of the returned AP parameter matrix.
AP_COLUMNS = [
    "thr_time",
    "thr_vm",
    "peak_time",
    "peak_vm",
    "amplitude",
    "duration_ms",
]


def detect_aps(membrane_potential: np.ndarray, sr_vm: float, vm_deriv_thrs: float) -> np.ndarray:
    """Detect action potentials from a membrane potential trace.

    Parameters
    ----------
    membrane_potential : Vm trace (V), 1D array.
    sr_vm : sampling rate of the Vm trace (samples/s).
    vm_deriv_thrs : dV/dt threshold used to detect AP initiation (V/s).

    Returns
    -------
    ap_param : (n_aps, 6) array with columns
        [thr_time (s), thr_vm (V), peak_time (s), peak_vm (V),
         amplitude (V), duration_ms (ms at half amplitude)].
    """
    ap_win = 0.0015          # time window (s) to search for the AP peak
    min_ap_amp = 0.005       # minimum AP amplitude (V)
    ap_length = int(round(ap_win * sr_vm))

    vm = np.asarray(membrane_potential, dtype=float).ravel()
    n = vm.size

    vm_deriv = np.diff(vm) * sr_vm
    with np.errstate(divide="ignore", invalid="ignore"):
        sign_signal = (vm_deriv - vm_deriv_thrs) / np.abs(vm_deriv - vm_deriv_thrs)
    ap_thrs_onset = np.diff(sign_signal)

    vm_med = np.median(vm)

    min_distance = max(1, int(round(sr_vm * 0.001)))
    peak_idx, _ = find_peaks(
        ap_thrs_onset, height=0.1, prominence=0.5, distance=min_distance
    )

    rows = []
    for pt1 in peak_idx:
        pt1 = int(pt1)
        pt2 = pt1 + ap_length
        if pt2 >= n:
            continue

        ap_seg = vm[pt1 : pt2 + 1]
        peak_local = int(np.argmax(ap_seg))
        ap_index = pt1 + peak_local
        ap_amp = vm[ap_index] - vm[pt1]

        if ap_amp <= min_ap_amp or vm[ap_index] <= vm_med:
            continue

        thr_time = pt1 / sr_vm
        thr_vm = vm[pt1]
        peak_time = ap_index / sr_vm
        peak_vm = vm[ap_index]

        pt3 = ap_index + int(round(0.005 * sr_vm))

        if pt1 >= 0 and pt3 < n:
            vm_half_amp = vm[pt1] + ap_amp / 2
            seg = vm[pt1 : pt3 + 1] - vm_half_amp
            with np.errstate(divide="ignore", invalid="ignore"):
                seg_sign = seg / np.abs(seg)
            on_off = np.diff(seg_sign)
            idx_max = int(np.argmax(on_off))
            idx_min = int(np.argmin(on_off))
            if on_off[idx_min] > -1:
                idx_min = len(seg)  # never returned below half-amplitude: clamp to segment end
            duration_ms = ((idx_min - idx_max) / sr_vm) * 1000
        else:
            duration_ms = np.nan

        rows.append((thr_time, thr_vm, peak_time, peak_vm, ap_amp, duration_ms))

    ap_param = np.array(rows, dtype=float) if rows else np.empty((0, 6))

    # Remove outliers: APs whose amplitude AND peak Vm are both far below
    # the population median (5 std, capped at fixed absolute limits).
    if ap_param.shape[0] > 0:
        amp = ap_param[:, 4]
        peak = ap_param[:, 3]
        amp_lim_inf = min(np.median(amp) - 5 * std_matlab(amp), 0.03)
        peak_lim_inf = min(np.median(peak) - 5 * std_matlab(peak), -0.02)
        keep = ~((amp < amp_lim_inf) & (peak < peak_lim_inf))
        ap_param = ap_param[keep]

    return ap_param


def cut_aps(
    vm: np.ndarray,
    sr_vm: float,
    ap_peak_times: np.ndarray,
    ap_thrs_times: np.ndarray,
) -> np.ndarray:
    """Replace each detected AP with a linear ramp, returning the subthreshold Vm.

    Direct translation of ``Function_CutAPs.m`` (the ``AP_Thrs_Vm``/``AP_Peak_Vm``
    arguments of the original MATLAB function are unused there and are
    likewise not needed here).
    """
    ap_end_wind = 0.015  # time window (s) to search for the AP's return to baseline

    vm = np.asarray(vm, dtype=float).ravel()
    vm_sub = vm.copy()
    n = vm.size

    ap_thrs_index = np.round(np.asarray(ap_thrs_times, dtype=float) * sr_vm).astype(int)
    ap_peak_index = np.round(np.asarray(ap_peak_times, dtype=float) * sr_vm).astype(int)

    span = sr_vm / 2000.0

    for k in range(ap_peak_index.size):
        pt1 = int(ap_thrs_index[k])
        pt2 = int(ap_peak_index[k])
        pt4 = min(n - 1, pt2 + int(round(ap_end_wind * sr_vm)))

        vm_thrs = vm[pt1]
        ap_seg = smooth_moving_average(vm[pt1 : pt4 + 1], span)
        seg_len = ap_seg.size

        n2 = (pt2 - pt1) + 20
        cond = False
        pt_end = None
        while not cond:
            n2 += 1
            if n2 > seg_len:
                pt_end = pt1 + n2
                cond = True
            else:
                d_vm1 = ap_seg[n2 - 2] - vm_thrs
                d_vm2 = ap_seg[n2 - 1] - vm_thrs
                if d_vm2 < 0:
                    pt_end = pt1 + n2
                    cond = True
                if d_vm2 > d_vm1:
                    pt_end = pt1 + n2
                    cond = True

        pt3 = min(n - 1, pt_end)

        if pt3 > pt1:
            delta_vm = vm[pt3] - vm[pt1]
            ramp = np.arange(0, pt3 - pt1 + 1, dtype=float)
            ramp = (ramp / (pt3 - pt1)) * delta_vm + vm[pt1]
        else:
            ramp = np.array([vm[pt1]])

        vm_sub[pt1 : pt3 + 1] = ramp

    return vm_sub


def times_to_vector(times: np.ndarray, sr: float, length_vect: int) -> np.ndarray:
    """Binary vector (0/1) marking event times, matching ``Function_Times2Vect.m``."""
    vect = np.zeros(length_vect, dtype=float)
    times = np.asarray(times, dtype=float).ravel()
    if times.size:
        idx = np.round(times * sr).astype(int)
        idx = idx[(idx >= 0) & (idx < length_vect)]
        vect[idx] = 1.0
    return vect
