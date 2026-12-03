"""Whisker kinematics for Part 4 (touch vs. pseudo-touch).

Input: whisker angle of ONE sweep (degrees, usually 100 Hz) -> smooth angle, velocity,
whisk-cycle phase and cycle amplitude on a finer time grid.

Conventions (keep in CLAUDE.md):
- time in seconds from sweep start, angle in degrees, velocity in deg/s
- phase in radians in (-pi, pi]: 0 = maximal protraction (peak), +-pi = maximal retraction.
  Forward movement (protraction, angle increasing) = phase in (-pi, 0).
- amplitude = peak-to-trough excursion (deg) of the 6-30 Hz band-passed angle in the cycle.
  A cycle runs from one retraction extreme to the next (phase wraps from +pi to -pi).
No dependency on the bio482 loader: pass arrays in, get arrays out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, hilbert, sosfiltfilt

LOWPASS_HZ = 25.0        # remove tracking jitter (angle is 100 Hz, so Nyquist = 50 Hz)
BAND_HZ = (6.0, 30.0)    # whisking band
FS_OUT = 1000.0          # fine grid for phase estimation (interpolated)


@dataclass
class Kinematics:
    t: np.ndarray          # s, fine time grid
    angle: np.ndarray      # deg, smoothed
    velocity: np.ndarray   # deg/s
    phase: np.ndarray      # rad, 0 = peak protraction
    amp_inst: np.ndarray   # deg, instantaneous amplitude (2 x Hilbert envelope)
    cycle_amp: np.ndarray  # deg, peak-to-trough amplitude of the current cycle
    valid: np.ndarray      # bool, False where the angle was missing (NaN) in the raw trace
    fs: float


def _fill_nans(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(x)
    if ok.all():
        return x.astype(float), ok
    if ok.sum() < 2:
        raise ValueError("whisker angle has fewer than 2 valid samples")
    idx = np.arange(x.size)
    return np.interp(idx, idx[ok], x[ok]), ok


def compute_kinematics(angle, sr, lowpass_hz=LOWPASS_HZ, band_hz=BAND_HZ, fs_out=FS_OUT) -> Kinematics:
    """Smooth, upsample and describe the whisker movement of one sweep."""
    angle = np.asarray(angle, dtype=float)
    filled, ok = _fill_nans(angle)

    # 1. zero-phase low-pass (no shift of the signal in time)
    sos_lp = butter(4, lowpass_hz, btype="low", fs=sr, output="sos")
    smooth = sosfiltfilt(sos_lp, filled)

    # 2. interpolate to a finer grid so phase is not limited by the 100 Hz sampling
    t_raw = np.arange(angle.size) / sr
    t = np.arange(0.0, t_raw[-1] + 1e-12, 1.0 / fs_out)
    ang = CubicSpline(t_raw, smooth)(t)
    valid = np.interp(t, t_raw, ok.astype(float)) > 0.999

    # 3. velocity (deg/s): forward = positive
    vel = np.gradient(ang, 1.0 / fs_out)

    # 4. whisking band, phase and amplitude
    sos_bp = butter(3, band_hz, btype="band", fs=fs_out, output="sos")
    bp = sosfiltfilt(sos_bp, ang - ang.mean())
    analytic = hilbert(bp)
    phase = np.angle(analytic)
    amp_inst = 2.0 * np.abs(analytic)

    # 5. per-cycle peak-to-trough amplitude (cycle = from one +pi->-pi wrap to the next)
    wraps = np.where(np.diff(phase) < -np.pi)[0] + 1
    bounds = np.concatenate(([0], wraps, [phase.size]))
    cycle_amp = np.empty_like(ang)
    for a, b in zip(bounds[:-1], bounds[1:]):
        cycle_amp[a:b] = bp[a:b].max() - bp[a:b].min()

    return Kinematics(t, ang, vel, phase, amp_inst, cycle_amp, valid, fs_out)


def sample_at(kin: Kinematics, times_s) -> dict[str, np.ndarray]:
    """Kinematic descriptors at the given event times (seconds). Phase is interpolated on its
    unit circle, not linearly (so it does not jump at +-pi)."""
    times_s = np.atleast_1d(np.asarray(times_s, dtype=float))
    f = lambda y: np.interp(times_s, kin.t, y)
    ph = np.arctan2(f(np.sin(kin.phase)), f(np.cos(kin.phase)))
    inside = (times_s >= kin.t[0]) & (times_s <= kin.t[-1])
    return {
        "angle_deg": f(kin.angle),
        "velocity_deg_s": f(kin.velocity),
        "phase_rad": ph,
        "amplitude_deg": f(kin.cycle_amp),
        "valid": inside & (np.interp(times_s, kin.t, kin.valid.astype(float)) > 0.999),
    }


def circ_diff(a, b):
    """Smallest signed difference between two phases (rad), in (-pi, pi]."""
    return np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))
