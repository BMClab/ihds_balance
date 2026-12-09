"""Pure NumPy/SciPy signal-processing and coordinate-transform primitives for ``ihds_balance``.

Every computational algorithm used during Phase H2 harmonization is exposed here
as a pure, parameterized function so researchers can reproduce the published
harmonized tables or re-run with custom parameters (filter family, cutoff,
resampling rate, target RHS coordinate convention, or Caron scaling).
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal

# --------------------------------------------------------------------------- Coordinate transforms (SO(3))

# Maps canonical ml_ap_v_rhs = (ML +right, AP +anterior, V +up) -> named RHS preset:
# v_preset = R_canon_to_preset @ v_canon (all orthogonal with det = +1)
RHS_PRESETS: dict[str, NDArray[np.float64]] = {
    "ml_ap_v_rhs": np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    ),
    "ap_ml_down_rhs": np.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64
    ),
    "ap_left_up_rhs": np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    ),
    "isb_y_up_rhs": np.array(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64
    ),
    "kinect_camera_rhs": np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64
    ),
}


def validate_so3_matrix(matrix: ArrayLike, *, atol: float = 1e-9) -> NDArray[np.float64]:
    """Validate that ``matrix`` is a proper 3x3 rotation in SO(3) (R^T R = I, det(R) = +1)."""
    r = np.asarray(matrix, dtype=np.float64)
    if r.shape != (3, 3):
        raise ValueError(f"Rotation matrix must have shape (3, 3), got {r.shape}")
    if not np.all(np.isfinite(r)):
        raise ValueError("Rotation matrix contains non-finite values")
    if not np.allclose(r.T @ r, np.eye(3), rtol=0.0, atol=atol):
        raise ValueError("Matrix is not orthogonal (R^T R != I)")
    det = float(np.linalg.det(r))
    if not math.isclose(det, 1.0, abs_tol=atol):
        raise ValueError(f"Matrix must be a proper right-handed rotation (det=+1), got det={det:.6f}")
    return r


def rotation_matrix_between(from_frame: str, to_frame: str) -> NDArray[np.float64]:
    """Return the exact SO(3) matrix R mapping vectors from ``from_frame`` into ``to_frame``."""
    if from_frame not in RHS_PRESETS:
        raise ValueError(f"Unknown from_frame {from_frame!r}; allowed: {sorted(RHS_PRESETS)}")
    if to_frame not in RHS_PRESETS:
        raise ValueError(f"Unknown to_frame {to_frame!r}; allowed: {sorted(RHS_PRESETS)}")
    # v_canon = R_from^T @ v_from; v_to = R_to @ v_canon = (R_to @ R_from^T) @ v_from
    return validate_so3_matrix(RHS_PRESETS[to_frame] @ RHS_PRESETS[from_frame].T)


def rotate_axes(
    arr: ArrayLike,
    *,
    from_frame: str = "ml_ap_v_rhs",
    to_frame: str = "ml_ap_v_rhs",
    matrix: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Rotate 3D vector(s) of shape ``(3,)`` or ``(..., 3)`` using named RHS presets or an SO(3) matrix."""
    x = np.asarray(arr, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] != 3:
        raise ValueError(f"Expected array with trailing axis of length 3, got shape {x.shape}")
    r = validate_so3_matrix(matrix) if matrix is not None else rotation_matrix_between(from_frame, to_frame)
    return x @ r.T


# --------------------------------------------------------------------------- Pre-processing & filtering


def demean_signal(x: ArrayLike) -> NDArray[np.float64]:
    """Subtract sample mean along axis 0 without mutating input."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    return arr - np.mean(arr, axis=0, keepdims=True)


class NyquistFilterError(ValueError):
    """Raised when a requested low-pass filter cutoff is too close to the Nyquist frequency."""


def butterworth_prewarped_cutoff(cutoff_hz: float, fs: float, order_per_pass: int) -> float:
    """Compute prewarped digital cutoff (Hz) so zero-phase 2-pass Butterworth hits -3 dB at ``cutoff_hz``."""
    if cutoff_hz <= 0 or fs <= 0:
        raise ValueError(f"cutoff_hz ({cutoff_hz}) and fs ({fs}) must be positive")
    if cutoff_hz >= 0.5 * fs:
        raise NyquistFilterError(f"cutoff_hz ({cutoff_hz}) must be strictly below Nyquist ({0.5 * fs})")
    c = (math.sqrt(2.0) - 1.0) ** (-1.0 / (2.0 * order_per_pass))
    return (fs / math.pi) * math.atan(c * math.tan(math.pi * cutoff_hz / fs))


def lowpass_butterworth(
    x: ArrayLike,
    fs: float,
    cutoff_hz: float = 10.0,
    order: int = 4,
    *,
    cutoff_corrected: bool = True,
) -> NDArray[np.float64]:
    """Zero-phase low-pass Butterworth filter (``sosfiltfilt``) along axis 0.

    Default ``order=4`` applies a 2nd-order Butterworth filter forward and backward
    (4th-order effective zero-phase response). When ``cutoff_corrected=True``, the
    digital design cutoff is prewarped so the combined 2-pass response is -3 dB at
    ``cutoff_hz``. Enforces ``fs >= 2.2 * f_design``.
    """
    arr = np.asarray(x, dtype=np.float64)
    if order < 2 or order % 2 != 0:
        raise ValueError(f"Zero-phase Butterworth effective order must be an even integer >= 2, got {order}")
    order_pass = order // 2
    f_design = butterworth_prewarped_cutoff(cutoff_hz, fs, order_pass) if cutoff_corrected else float(cutoff_hz)
    if fs < 2.2 * f_design:
        raise NyquistFilterError(
            f"Sampling rate fs={fs} Hz is too close to Nyquist for design cutoff {f_design:.3f} Hz "
            f"(requires fs >= 2.2 * f_design = {2.2 * f_design:.3f} Hz)"
        )
    sos = signal.butter(order_pass, f_design, btype="low", fs=fs, output="sos")
    return np.asarray(signal.sosfiltfilt(sos, arr, axis=0), dtype=np.float64)


def critically_damped_prewarped_cutoff(cutoff_hz: float, fs: float, n_passes: int = 2) -> float:
    """Prewarped digital cutoff (Hz) for ``n_passes`` of a 2nd-order critically damped filter (Robertson & Dowling 2003)."""
    if cutoff_hz <= 0 or fs <= 0:
        raise ValueError(f"cutoff_hz ({cutoff_hz}) and fs ({fs}) must be positive")
    if cutoff_hz >= 0.5 * fs:
        raise NyquistFilterError(f"cutoff_hz ({cutoff_hz}) must be strictly below Nyquist ({0.5 * fs})")
    # Magnitude squared of one 2nd-order critically damped section is 1 / (1 + (w/w0)^2)^2.
    # For n_passes (n_passes=2 for filtfilt -> 4th-order effective), |H|^2 = 1 / (1 + (w/w0)^2)^(2*n_passes) = 1/2
    c = (2.0 ** (1.0 / (2.0 * n_passes)) - 1.0) ** (-0.5)
    return (fs / math.pi) * math.atan(c * math.tan(math.pi * cutoff_hz / fs))


def lowpass_critically_damped(
    x: ArrayLike,
    fs: float,
    cutoff_hz: float = 10.0,
    order: int = 2,
) -> NDArray[np.float64]:
    """Zero-phase critically damped low-pass filter (Robertson & Dowling 2003; BMClab/BMC ``critic_damp``).

    ``order`` specifies the number of cascaded forward-backward 2nd-order critically
    damped passes (``order=2`` applies one forward + one backward 2nd-order pass via
    ``filtfilt``, i.e. 2 passes total; ``order=4`` applies two forward-backward pairs).
    Enforces ``fs >= 2.2 * f_design`` to avoid near-Nyquist distortion.
    """
    arr = np.asarray(x, dtype=np.float64)
    if order < 2 or order % 2 != 0:
        raise ValueError(f"Critically damped order must be an even integer >= 2, got {order}")
    n_pairs = order // 2
    n_passes = 2 * n_pairs
    f_design = critically_damped_prewarped_cutoff(cutoff_hz, fs, n_passes=n_passes)
    if fs < 2.2 * f_design:
        raise NyquistFilterError(
            f"Sampling rate fs={fs} Hz is too close to Nyquist for critically damped design cutoff "
            f"{f_design:.3f} Hz (requires fs >= 2.2 * f_design = {2.2 * f_design:.3f} Hz)"
        )
    w0 = math.tan(math.pi * f_design / fs)
    k1 = 2.0 * w0
    k2 = w0 * w0
    a0 = k2 / (1.0 + k1 + k2)
    a1 = 2.0 * a0
    a2 = a0
    b1 = 2.0 * a0 * (1.0 / k2 - 1.0)
    b2 = 1.0 - (a0 + a1 + a2 + b1)
    b_coef = np.array([a0, a1, a2], dtype=np.float64)
    a_coef = np.array([1.0, -b1, -b2], dtype=np.float64)
    out = arr.copy()
    for _ in range(n_pairs):
        out = np.asarray(signal.filtfilt(b_coef, a_coef, out, axis=0), dtype=np.float64)
    return out


def lowpass_signal(
    x: ArrayLike,
    fs: float,
    cutoff_hz: float = 10.0,
    *,
    method: Literal["butterworth", "critically_damped"] = "butterworth",
    order: int | None = None,
    upstream_cutoff_hz: float | None = None,
    skip_if_already_filtered: bool = True,
    skip_if_near_nyquist: bool = True,
) -> tuple[NDArray[np.float64], bool, str]:
    """High-level harmonized LPF wrapper returning ``(signal, applied, reason)``."""
    arr = np.asarray(x, dtype=np.float64)
    if skip_if_already_filtered and upstream_cutoff_hz is not None and upstream_cutoff_hz <= cutoff_hz:
        return arr.copy(), False, f"skipped_upstream_lpf_{upstream_cutoff_hz:g}hz"
    try:
        if method == "butterworth":
            eff_order = 4 if order is None else order
            return lowpass_butterworth(arr, fs, cutoff_hz=cutoff_hz, order=eff_order), True, f"butterworth_o{eff_order}_{cutoff_hz:g}hz"
        if method == "critically_damped":
            eff_order = 2 if order is None else order
            return lowpass_critically_damped(arr, fs, cutoff_hz=cutoff_hz, order=eff_order), True, f"critically_damped_o{eff_order}_{cutoff_hz:g}hz"
        raise ValueError(f"Unknown filter method {method!r}")
    except NyquistFilterError:
        if skip_if_near_nyquist:
            return arr.copy(), False, f"skipped_near_nyquist_fs_{fs:g}hz"
        raise


def resample_poly_signal(
    x: ArrayLike,
    fs_in: float,
    fs_out: float = 100.0,
    *,
    padtype: str = "line",
) -> tuple[NDArray[np.float64], bool]:
    """Exact rational polyphase resampling along axis 0 via ``scipy.signal.resample_poly``.

    Skips resampling (returns a copy and ``False``) when ``fs_in == fs_out``.
    """
    arr = np.asarray(x, dtype=np.float64)
    if fs_in <= 0 or fs_out <= 0:
        raise ValueError(f"fs_in ({fs_in}) and fs_out ({fs_out}) must be positive")
    ratio = Fraction(fs_out).limit_denominator(10_000) / Fraction(fs_in).limit_denominator(10_000)
    up, down = ratio.numerator, ratio.denominator
    if up == down:
        return arr.copy(), False
    # S-14: Remove DC mean before polyphase resampling and restore afterward to prevent ~0.1% DC imaging ripple
    mean_val = np.mean(arr, axis=0, keepdims=True)
    y = signal.resample_poly(arr - mean_val, up, down, axis=0, padtype=padtype) + mean_val
    return np.asarray(y, dtype=np.float64), True


# --------------------------------------------------------------------------- Caron (1997) COGv estimation


def _odd_extend_1d(x: NDArray[np.float64], pad: int) -> NDArray[np.float64]:
    """Public NumPy odd-extension boundary padding (replaces private ``scipy.signal._arraytools.odd_ext``)."""
    if pad <= 0:
        return x.copy()
    if pad >= len(x):
        pad = len(x) - 1
    left = 2.0 * x[0] - x[pad:0:-1]
    right = 2.0 * x[-1] - x[-2 : -pad - 2 : -1]
    return np.concatenate([left, x, right])


def estimate_cogv_caron(
    cop: ArrayLike,
    fs: float,
    height_m: float,
    *,
    axis: Literal["ap", "ml"] = "ap",
    g: float = 9.8,
    pad_s: float = 1.0,
) -> NDArray[np.float64]:
    """Estimate vertical projection of CoG (COGv) from COP via Caron, Faure & Brenière (1997).

    Implements the frequency-domain inverted-pendulum transfer function of
    ``BMClab/BMC/functions/cogve.py``:

        H(w) = w0^2 / (w0^2 + w^2),   w0^2 = (g * h_cog) / (c * H^2 + h_cog^2)

    with ``h_cog = 0.56*H - 0.039*H = 0.521*H`` and Brenière (1996) gyration
    constant ``c = 0.0533`` (AP) or ``c = 0.0572`` (ML). Body mass cancels
    identically from the numerator and denominator. Uses 1-second odd-extension
    padding on both ends to prevent circular FFT wrap-around edge artifacts.
    """
    x = np.asarray(cop, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"estimate_cogv_caron expects a 1D array, got shape {x.shape}")
    if len(x) < 4:
        raise ValueError(f"Signal too short ({len(x)} samples) for Caron COGv estimation")
    if fs <= 0 or height_m <= 0:
        raise ValueError(f"fs ({fs}) and height_m ({height_m}) must be positive")
    if axis == "ap":
        c = 0.0533
    elif axis == "ml":
        c = 0.0572
    else:
        raise ValueError(f"axis must be 'ap' or 'ml', got {axis!r}")

    hcog = 0.521 * height_m
    w02 = (g * hcog) / (c * height_m * height_m + hcog * hcog)

    pad_n = min(int(round(pad_s * fs)), len(x) - 1)
    padded = _odd_extend_1d(x, pad_n)
    mean_val = float(np.mean(padded))
    centered = padded - mean_val

    freqs = np.fft.rfftfreq(len(centered), d=1.0 / fs)
    omega = 2.0 * math.pi * freqs
    tf = w02 / (w02 + omega * omega)
    cogv_padded = np.fft.irfft(np.fft.rfft(centered) * tf, n=len(centered)) + mean_val
    return np.asarray(cogv_padded[pad_n : pad_n + len(x)], dtype=np.float64)


# --------------------------------------------------------------------------- Force/moment COP derivations


def derive_cop_motek_y_up(
    fx: ArrayLike,
    fy: ArrayLike,
    fz: ArrayLike,
    mx: ArrayLike,
    my: ArrayLike,
    mz: ArrayLike,
    *,
    min_vertical_n: float = 50.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Derive ``(cop_x_m, cop_z_m)`` in Motek V-Gait Y-up lab frame (``wang20``).

    In right-handed Y-up frame (+X posterior, +Y upward, +Z left) with plate surface
    at ``y = 0`` and ``M = r x F``: ``mx = -z * fy`` and ``mz = +x * fy``, hence
    ``cop_x = mz / fy`` and ``cop_z = -mx / fy`` (completely unaffected by ``my`` / W20-1).
    """
    _fx = np.asarray(fx, dtype=np.float64)
    _fy = np.asarray(fy, dtype=np.float64)
    _fz = np.asarray(fz, dtype=np.float64)
    _mx = np.asarray(mx, dtype=np.float64)
    _my = np.asarray(my, dtype=np.float64)
    _mz = np.asarray(mz, dtype=np.float64)
    _ = (_fx, _fz, _my)
    if np.any(np.abs(_fy) < min_vertical_n):
        raise ValueError(f"Vertical GRF |fy| drops below {min_vertical_n} N (min={float(np.min(np.abs(_fy))):.2f} N)")
    return _mz / _fy, -_mx / _fy


def derive_cop_kistler_8ch(
    fx12: ArrayLike,
    fx34: ArrayLike,
    fy14: ArrayLike,
    fy23: ArrayLike,
    fz1: ArrayLike,
    fz2: ArrayLike,
    fz3: ArrayLike,
    fz4: ArrayLike,
    *,
    a_mm: float = 120.0,
    b_mm: float = 200.0,
    az0_mm: float = -63.0,
    min_vertical_n: float = 50.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Derive Kistler 9281B 8-channel COP (mm) and summed forces (N) in local Z-down on-plate frame (``hagio19``).

    Returns ``(cx_mm, cy_mm, fx_n, fy_n, fz_n)`` per Kistler Type 9281B manual §7.1.2:
        fx = fx12 + fx34, fy = fy14 + fy23, fz = fz1 + fz2 + fz3 + fz4
        cx = (a * (fz1 + fz4 - fz2 - fz3) + az0 * fx) / fz
        cy = (b * (fz1 + fz2 - fz3 - fz4) + az0 * fy) / fz
    """
    _fx12 = np.asarray(fx12, dtype=np.float64)
    _fx34 = np.asarray(fx34, dtype=np.float64)
    _fy14 = np.asarray(fy14, dtype=np.float64)
    _fy23 = np.asarray(fy23, dtype=np.float64)
    _fz1 = np.asarray(fz1, dtype=np.float64)
    _fz2 = np.asarray(fz2, dtype=np.float64)
    _fz3 = np.asarray(fz3, dtype=np.float64)
    _fz4 = np.asarray(fz4, dtype=np.float64)

    fx = _fx12 + _fx34
    fy = _fy14 + _fy23
    fz = _fz1 + _fz2 + _fz3 + _fz4
    if np.any(np.abs(fz) < min_vertical_n):
        raise ValueError(f"Summed vertical force |fz| drops below {min_vertical_n} N (min={float(np.min(np.abs(fz))):.2f} N)")
    cx = (a_mm * (_fz1 + _fz4 - _fz2 - _fz3) + az0_mm * fx) / fz
    cy = (b_mm * (_fz1 + _fz2 - _fz3 - _fz4) + az0_mm * fy) / fz
    return cx, cy, fx, fy, fz
