"""Windowed Vm statistics, FFTs, event-triggered signals and PSTHs.

Direct translations of ``Function_SubThrsVm.m``, ``Function_Compute_FFTs.m``,
``Function_Event_Triggered_Signal.m`` and ``function_PSTH.m``.

Event-time matrices (onset/offset pairs) are expected here in the same
``(n_events, 2)`` shape used by the MATLAB code (column 0 = onset, column 1 =
offset), in seconds. The data converter transposes these out of the MATLAB
column-major HDF5 layout into this shape.
"""

from __future__ import annotations

import numpy as np

from .signal_utils import matlab_hanning, next_pow2


def subthreshold_vm_stats(vm: np.ndarray, sr_vm: float, time_window: float):
    """Mean and SD of Vm computed over consecutive non-overlapping windows.

    Returns (mean_vm, sd_vm), one value per window.
    """
    vm = np.asarray(vm, dtype=float).ravel()
    step = int(round(time_window * sr_vm))
    n_windows = int(np.floor((vm.size / sr_vm) / time_window))

    mean_vm = np.empty(n_windows)
    sd_vm = np.empty(n_windows)
    for w in range(n_windows):
        pt1 = w * step
        pt2 = pt1 + step
        seg = vm[pt1:pt2]
        mean_vm[w] = np.mean(seg)
        sd_vm[w] = np.std(seg, ddof=1)  # MATLAB std() default normalizes by N-1
    return mean_vm, sd_vm


def compute_ffts(vm_sub: np.ndarray, sr_vm: float, time_window: float) -> np.ndarray:
    """FFT magnitude spectrum computed on consecutive windows of the subthreshold Vm.

    Returns a (n_freq_bins, n_windows) matrix, one single-sided amplitude
    spectrum per column.
    """
    vm_sub = np.asarray(vm_sub, dtype=float).ravel()
    step = int(round(time_window * sr_vm))
    n_windows = int(np.floor((vm_sub.size / sr_vm) / time_window))
    nfft = 1 << next_pow2(step)
    window = matlab_hanning(step)

    fft_mtrx = np.empty((nfft // 2 + 1, n_windows))
    for s in range(n_windows):
        pt1 = step * s
        pt2 = pt1 + step
        seg = vm_sub[pt1:pt2]
        seg = seg - np.mean(seg)
        seg_fft = np.fft.fft(seg * window, n=nfft)
        p2 = np.abs(seg_fft / step)
        p1 = p2[: nfft // 2 + 1].copy()
        p1[1:-1] *= 2
        fft_mtrx[:, s] = p1
    return fft_mtrx


def event_triggered_signal(
    signal: np.ndarray,
    sr: float,
    event_times: np.ndarray,
    pre_window: float,
    post_window: float,
    min_event_dur: float,
    min_iti: float,
) -> np.ndarray:
    """Cut segments of ``signal`` around each qualifying event.

    ``event_times`` is an (n_events, 2) array of (onset, offset) times in
    seconds. An event is kept if its duration exceeds ``min_event_dur`` and
    the inter-event interval (from the previous event's offset, or from
    time 0 for the first event) exceeds ``min_iti``.

    Returns an (n_samples, n_kept_events) matrix; ``n_samples`` is
    ``ceil((pre_window + post_window) * sr)``. If no event qualifies, the
    matrix has 0 columns.
    """
    signal = np.asarray(signal, dtype=float).ravel()
    event_times = np.asarray(event_times, dtype=float)
    n = signal.size
    seg_len = int(np.ceil((pre_window + post_window) * sr))

    if event_times.size == 0:
        return np.empty((seg_len, 0))

    segments = []
    for i in range(event_times.shape[0]):
        onset, offset = event_times[i, 0], event_times[i, 1]
        event_dur = offset - onset
        iti = onset if i == 0 else onset - event_times[i - 1, 1]

        if event_dur > min_event_dur and iti > min_iti:
            pt1 = int(np.ceil((onset - pre_window) * sr))  # MATLAB 1-based index
            pt2 = pt1 + seg_len - 1

            if pt1 > 0 and pt2 < n:
                segments.append(signal[pt1 - 1 : pt2])

    if not segments:
        return np.empty((seg_len, 0))
    return np.column_stack(segments)


def psth(
    onset_avg_ap: np.ndarray,
    sr_vm: float,
    pre_window: float,
    post_window: float,
    bin_size: float,
) -> np.ndarray:
    """Peri-stimulus time histogram from an averaged (fractional-spike) trace.

    Matches ``function_PSTH.m``. As in the original MATLAB call sites,
    ``pre_window`` must be passed as a *negative* number (e.g. -0.5 for a
    0.5 s pre-event window) and ``post_window`` as a positive number.

    Returns an (n_bins, 2) array: column 0 = bin start (left edge) time (s),
    column 1 = firing rate (Hz).
    """
    onset_avg_ap = np.asarray(onset_avg_ap, dtype=float).ravel()
    bin_pt = int(round(bin_size * sr_vm))

    pt0 = int(np.floor(-1 * pre_window * sr_vm))
    pt2 = pt0
    pt_min = pt0 - int(np.floor(pt0 / bin_pt)) * bin_pt + 1

    pre_rows = []
    cnt = 0
    while pt2 > pt_min:
        pt1 = pt0 - (bin_pt * cnt)
        pt2 = pt1 - bin_pt + 1
        t = -1 * bin_size * (cnt + 1)
        rate = np.sum(onset_avg_ap[pt2 - 1 : pt1]) / bin_size
        pre_rows.append((t, rate))
        cnt += 1

    pt0 = int(np.floor(-1 * pre_window * sr_vm))
    pt2 = pt0
    pt_max = pt0 + int(np.floor((post_window * sr_vm) / bin_pt)) * bin_pt

    post_rows = []
    cnt = 0
    while pt2 < pt_max:
        pt1 = pt0 + (bin_pt * cnt)
        pt2 = pt1 + bin_pt
        t = bin_size * cnt
        rate = np.sum(onset_avg_ap[pt1 - 1 : pt2]) / bin_size
        post_rows.append((t, rate))
        cnt += 1

    result = np.array(pre_rows + post_rows, dtype=float)
    result = result[np.argsort(result[:, 0])]
    return result
