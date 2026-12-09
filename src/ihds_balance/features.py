"""Pure NumPy/SciPy postural sway, spectral, stochastic, nonlinear, and GRF feature functions.

Implements:
- Backward-compatible v1.0.0 core metrics (``effective_duration``, ``compute_1d_sway_features``,
  ``compute_planar_sway_features``, ``compute_grf_features``).
- Flat analytical functions with parameter-selected literature variants covering
  Prieto et al. (1996), Baratto et al. (2002),
  Duarte & Freitas (2010), Schubert & Kirchner (2014), Yamamoto et al. (2015),
  and Quijoux et al. (2021).
- Paper/contributor presets via ``compute_features(..., preset=...)`` and a complete
  machine-readable ``FEATURE_METADATA`` catalog covering 100% of preset output keys.

All inputs use ``ihds_balance`` canonical units (``mm``, ``N``, ``s``, ``Hz``) at ``float64``
precision. Use ``convert_feature_units(..., to_length_unit="cm")`` when comparing directly
against ``cm``-reported literature tables.
"""

from __future__ import annotations

import inspect
import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import ArrayLike
from scipy import signal, spatial, stats

_CHI2_2DOF_95 = 2.0 * math.log(20.0)
_Z_95_ONE_SIDED = 1.6448536269514722  # stats.norm.ppf(0.95) for Prieto (1996) FD-CC


# ---------------------------------------------------------------------------
# Internal array validation helpers
# ---------------------------------------------------------------------------


def _as_1d_finite(x: ArrayLike, name: str = "x", *, min_len: int = 2) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < min_len:
        raise ValueError(f"Expected 1D array {name!r} with >= {min_len} samples, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Input signal {name!r} contains NaN or Inf")
    return arr


def _as_2d_pair(ml: ArrayLike, ap: ArrayLike, *, min_len: int = 2) -> tuple[np.ndarray, np.ndarray]:
    ml_arr = _as_1d_finite(ml, "ml", min_len=min_len)
    ap_arr = _as_1d_finite(ap, "ap", min_len=min_len)
    if ml_arr.shape != ap_arr.shape:
        raise ValueError(f"ml shape {ml_arr.shape} != ap shape {ap_arr.shape}")
    return ml_arr, ap_arr


def _fold_angle_signed_90(angle_deg: float) -> float:
    a = ((angle_deg + 90.0) % 180.0) - 90.0
    if a <= -90.0:
        a += 180.0
    return float(a)


# ---------------------------------------------------------------------------
# v1.0.0 Core Functions (100% backward-compatible)
# ---------------------------------------------------------------------------


def effective_duration(
    n_samples: int,
    fs: float,
    *,
    duration_mode: Literal["n_over_fs", "n_minus_1_over_fs"] = "n_over_fs",
) -> float:
    """Compute trial duration in seconds using either ``N / fs`` or ``(N - 1) / fs``.

    Note: ``duration_mode="n_over_fs"`` (default for v1.0.0 backward compatibility) biases mean
    velocity slightly low by a factor of ``(N - 1) / N`` (about 0.5% at 2 s / 100 Hz, 0.03% at 30 s).
    Pass ``duration_mode="n_minus_1_over_fs"`` for exact inter-sample elapsed span.
    """
    if n_samples < 2 or fs <= 0:
        raise ValueError(f"Need n_samples >= 2 and fs > 0, got n_samples={n_samples}, fs={fs}")
    if duration_mode == "n_over_fs":
        return float(n_samples) / float(fs)
    if duration_mode == "n_minus_1_over_fs":
        return float(n_samples - 1) / float(fs)
    raise ValueError(f"Unknown duration_mode {duration_mode!r}")


def _welch_spectral_features(
    xc: np.ndarray,
    fs: float,
    *,
    welch_window_s: float = 10.0,
    band: tuple[float, float] | None = None,
) -> tuple[float, float, float, float]:
    """Compute ``(f_mean, f_median, f95, total_power)`` from Welch PSD over positive bins (or explicit ``band``)."""
    n = len(xc)
    nperseg = min(n, max(8, int(round(welch_window_s * fs))))
    freqs, pxx = signal.welch(xc, fs=fs, nperseg=nperseg, detrend="constant")
    if len(freqs) < 2:
        return float("nan"), float("nan"), float("nan"), 0.0
    df = float(freqs[1] - freqs[0])
    mask = (freqs > 0) if band is None else ((freqs >= float(band[0])) & (freqs <= float(band[1])))
    f = freqs[mask]
    p = pxx[mask]
    if len(f) == 0:
        return float("nan"), float("nan"), float("nan"), 0.0
    bin_power = p * df
    total_power = float(np.sum(bin_power))
    if total_power <= 0.0 or not math.isfinite(total_power):
        return float("nan"), float("nan"), float("nan"), 0.0
    f_mean = float(np.sum(f * bin_power) / total_power)
    upper_edges = np.minimum(f + 0.5 * df, float(f[-1]))
    edges = np.concatenate([[max(0.0, float(f[0]) - 0.5 * df)], upper_edges])
    cum = np.concatenate([[0.0], np.cumsum(bin_power)]) / total_power
    f_median = float(np.interp(0.50, cum, edges))
    f95 = float(np.interp(0.95, cum, edges))
    return f_mean, f_median, f95, total_power


def compute_1d_sway_features(
    x: ArrayLike,
    fs: float,
    *,
    duration_mode: Literal["n_over_fs", "n_minus_1_over_fs"] = "n_over_fs",
    welch_window_s: float = 10.0,
    band: tuple[float, float] | None = None,
) -> dict[str, float]:
    """Compute standard 1D sway features (SD, RMS, range, path length, mean velocity, Welch PSD)."""
    arr = _as_1d_finite(x, "x")
    xc = arr - float(np.mean(arr))
    dur = effective_duration(len(xc), fs, duration_mode=duration_mode)
    path_len = float(np.sum(np.abs(np.diff(xc))))
    f_mean, f_med, f95, total_pow = _welch_spectral_features(xc, fs, welch_window_s=welch_window_s, band=band)
    return {
        "sd": float(np.std(xc, ddof=1)),
        "rms": float(np.sqrt(np.mean(xc * xc))),
        "range": float(np.ptp(xc)),
        "path_length": path_len,
        "mean_vel": path_len / dur,
        "f_mean": f_mean,
        "f_median": f_med,
        "f95": f95,
        "total_power": total_pow,
    }


def compute_planar_sway_features(
    ml: ArrayLike | None,
    ap: ArrayLike,
    fs: float,
    *,
    prefix: str = "cop",
    duration_mode: Literal["n_over_fs", "n_minus_1_over_fs"] = "n_over_fs",
    welch_window_s: float = 10.0,
    band: tuple[float, float] | None = None,
) -> dict[str, float | None]:
    """Compute 2D planar sway features (or AP-only with None for ML/2D metrics when ``ml is None``)."""
    ap_arr = _as_1d_finite(ap, "ap")
    ap_f = compute_1d_sway_features(ap_arr, fs, duration_mode=duration_mode, welch_window_s=welch_window_s, band=band)
    out: dict[str, float | None] = {
        f"{prefix}_sd_ap": ap_f["sd"],
        f"{prefix}_rms_ap": ap_f["rms"],
        f"{prefix}_range_ap": ap_f["range"],
        f"{prefix}_path_length_ap": ap_f["path_length"],
        f"{prefix}_mean_vel_ap": ap_f["mean_vel"],
        f"{prefix}_f_mean_ap": ap_f["f_mean"],
        f"{prefix}_f_median_ap": ap_f["f_median"],
        f"{prefix}_f95_ap": ap_f["f95"],
        f"{prefix}_total_power_ap": ap_f["total_power"],
    }

    if ml is None:
        for k in (
            "sd_ml",
            "rms_ml",
            "range_ml",
            "path_length_ml",
            "mean_vel_ml",
            "f_mean_ml",
            "f_median_ml",
            "f95_ml",
            "total_power_ml",
            "rms_rd",
            "mean_dist_rd",
            "path_length_2d",
            "mean_vel_2d",
            "ellipse_area_95",
            "ellipse_major_95",
            "ellipse_minor_95",
            "ellipse_angle_deg",
            "sway_area_rate",
        ):
            out[f"{prefix}_{k}"] = None
        return out

    ml_arr, ap_arr = _as_2d_pair(ml, ap_arr)
    ml_f = compute_1d_sway_features(ml_arr, fs, duration_mode=duration_mode, welch_window_s=welch_window_s, band=band)

    ml_c = ml_arr - float(np.mean(ml_arr))
    ap_c = ap_arr - float(np.mean(ap_arr))
    dur = effective_duration(len(ap_c), fs, duration_mode=duration_mode)

    rd = np.hypot(ml_c, ap_c)
    path_2d = float(np.sum(np.hypot(np.diff(ml_c), np.diff(ap_c))))

    cov = np.cov(np.vstack([ml_c, ap_c]), ddof=1)
    evals, evecs = np.linalg.eigh(cov)
    minor_var = max(float(evals[0]), 0.0)
    major_var = max(float(evals[1]), 0.0)
    major_95 = math.sqrt(_CHI2_2DOF_95 * major_var)
    minor_95 = math.sqrt(_CHI2_2DOF_95 * minor_var)
    area_95 = math.pi * major_95 * minor_95
    if major_var <= 0.0 or abs(major_var - minor_var) <= 1e-12 * max(major_var, 1.0):
        angle_deg = float("nan")
    else:
        angle_deg = _fold_angle_signed_90(math.degrees(math.atan2(float(evecs[1, 1]), float(evecs[0, 1]))))

    sway_area = 0.5 * float(np.sum(np.abs(ap_c[:-1] * ml_c[1:] - ap_c[1:] * ml_c[:-1]))) / dur

    out.update(
        {
            f"{prefix}_sd_ml": ml_f["sd"],
            f"{prefix}_rms_ml": ml_f["rms"],
            f"{prefix}_range_ml": ml_f["range"],
            f"{prefix}_path_length_ml": ml_f["path_length"],
            f"{prefix}_mean_vel_ml": ml_f["mean_vel"],
            f"{prefix}_f_mean_ml": ml_f["f_mean"],
            f"{prefix}_f_median_ml": ml_f["f_median"],
            f"{prefix}_f95_ml": ml_f["f95"],
            f"{prefix}_total_power_ml": ml_f["total_power"],
            f"{prefix}_rms_rd": float(np.sqrt(np.mean(rd * rd))),
            f"{prefix}_mean_dist_rd": float(np.mean(rd)),
            f"{prefix}_path_length_2d": path_2d,
            f"{prefix}_mean_vel_2d": path_2d / dur,
            f"{prefix}_ellipse_area_95": area_95,
            f"{prefix}_ellipse_major_95": major_95,
            f"{prefix}_ellipse_minor_95": minor_95,
            f"{prefix}_ellipse_angle_deg": angle_deg,
            f"{prefix}_sway_area_rate": sway_area,
        }
    )
    return out


def compute_grf_features(
    grf_v: ArrayLike,
    grf_ml: ArrayLike | None = None,
    grf_ap: ArrayLike | None = None,
) -> dict[str, float | None]:
    """Compute vertical and (when available) horizontal GRF summary metrics (N)."""
    v = np.asarray(grf_v, dtype=np.float64)
    if v.ndim != 1 or len(v) < 2 or not np.all(np.isfinite(v)):
        raise ValueError("grf_v must be a finite 1D array with >= 2 samples")
    out: dict[str, float | None] = {
        "grf_v_mean": float(np.mean(v)),
        "grf_v_sd": float(np.std(v, ddof=1)),
        "grf_ml_sd": None,
        "grf_ap_sd": None,
    }
    if grf_ml is not None:
        ml = np.asarray(grf_ml, dtype=np.float64)
        if ml.shape != v.shape or not np.all(np.isfinite(ml)):
            raise ValueError("grf_ml must be a finite 1D array matching grf_v shape")
        out["grf_ml_sd"] = float(np.std(ml, ddof=1))
    if grf_ap is not None:
        ap = np.asarray(grf_ap, dtype=np.float64)
        if ap.shape != v.shape or not np.all(np.isfinite(ap)):
            raise ValueError("grf_ap must be a finite 1D array matching grf_v shape")
        out["grf_ap_sd"] = float(np.std(ap, ddof=1))
    return out


# ---------------------------------------------------------------------------
# Flat Positional Sway Functions
# ---------------------------------------------------------------------------


def rms_distance(x: ArrayLike, y: ArrayLike | None = None) -> float:
    """Root-mean-square distance from the mean COP position (1D or 2D resultant)."""
    xa = _as_1d_finite(x, "x")
    xc = xa - float(np.mean(xa))
    if y is None:
        return float(np.sqrt(np.mean(xc * xc)))
    ya = _as_1d_finite(y, "y")
    if ya.shape != xa.shape:
        raise ValueError(f"x shape {xa.shape} != y shape {ya.shape}")
    yc = ya - float(np.mean(ya))
    return float(np.sqrt(np.mean(xc * xc + yc * yc)))


def std_distance(x: ArrayLike, y: ArrayLike | None = None, *, ddof: int = 1) -> float:
    """Standard deviation of 1D centered COP or 2D resultant distance ``rd = hypot(x_c, y_c)``."""
    xa = _as_1d_finite(x, "x")
    xc = xa - float(np.mean(xa))
    if y is None:
        return float(np.std(xc, ddof=ddof))
    ya = _as_1d_finite(y, "y")
    if ya.shape != xa.shape:
        raise ValueError(f"x shape {xa.shape} != y shape {ya.shape}")
    yc = ya - float(np.mean(ya))
    return float(np.std(np.hypot(xc, yc), ddof=ddof))


def mean_distance(x: ArrayLike, y: ArrayLike | None = None) -> float:
    """Mean absolute distance from mean COP position (1D ``mean(|x_c|)`` or 2D ``mean(rd)``)."""
    xa = _as_1d_finite(x, "x")
    xc = xa - float(np.mean(xa))
    if y is None:
        return float(np.mean(np.abs(xc)))
    ya = _as_1d_finite(y, "y")
    if ya.shape != xa.shape:
        raise ValueError(f"x shape {xa.shape} != y shape {ya.shape}")
    yc = ya - float(np.mean(ya))
    return float(np.mean(np.hypot(xc, yc)))


def max_excursion(x: ArrayLike, y: ArrayLike | None = None) -> float:
    """Maximum excursion from mean COP position (1D ``max(|x_c|)`` or 2D ``max(rd)``)."""
    xa = _as_1d_finite(x, "x")
    xc = xa - float(np.mean(xa))
    if y is None:
        return float(np.max(np.abs(xc)))
    ya = _as_1d_finite(y, "y")
    if ya.shape != xa.shape:
        raise ValueError(f"x shape {xa.shape} != y shape {ya.shape}")
    yc = ya - float(np.mean(ya))
    return float(np.max(np.hypot(xc, yc)))


def sway_range(x: ArrayLike) -> float:
    """1D peak-to-peak sway range ``max(x) - min(x)``."""
    return float(np.ptp(_as_1d_finite(x, "x")))


def sway_range_2d(ml: ArrayLike, ap: ArrayLike) -> float:
    """Maximum Euclidean distance between any two points on the 2D COP trajectory (diameter)."""
    ml_arr, ap_arr = _as_2d_pair(ml, ap)
    pts = np.column_stack([ml_arr, ap_arr])
    if len(pts) <= 64:
        return float(np.max(spatial.distance.pdist(pts))) if len(pts) >= 2 else 0.0
    try:
        hull = spatial.ConvexHull(pts)
        hpts = pts[hull.vertices]
        return float(np.max(spatial.distance.pdist(hpts))) if len(hpts) >= 2 else 0.0
    except spatial.QhullError:
        xc = ml_arr - float(np.mean(ml_arr))
        yc = ap_arr - float(np.mean(ap_arr))
        if float(np.ptp(xc)) == 0.0 and float(np.ptp(yc)) == 0.0:
            return 0.0
        cov = np.cov(np.vstack([xc, yc]), ddof=0)
        _, evecs = np.linalg.eigh(cov)
        proj = xc * evecs[0, 1] + yc * evecs[1, 1]
        i_min, i_max = int(np.argmin(proj)), int(np.argmax(proj))
        return float(math.hypot(ml_arr[i_max] - ml_arr[i_min], ap_arr[i_max] - ap_arr[i_min]))


def range_ratio(
    ml: ArrayLike,
    ap: ArrayLike,
    *,
    orientation: Literal["ml_over_ap", "ap_over_ml"] = "ml_over_ap",
) -> float:
    """Ratio of ML and AP sway ranges (default ``R_ML / R_AP`` per Quijoux §3.2.4 / Table 7)."""
    ml_arr, ap_arr = _as_2d_pair(ml, ap)
    r_ml = float(np.ptp(ml_arr))
    r_ap = float(np.ptp(ap_arr))
    if orientation == "ml_over_ap":
        return (r_ml / r_ap) if r_ap > 0.0 else float("nan")
    if orientation == "ap_over_ml":
        return (r_ap / r_ml) if r_ml > 0.0 else float("nan")
    raise ValueError(f"Unknown orientation {orientation!r}; expected 'ml_over_ap' or 'ap_over_ml'")


def planar_deviation(ml: ArrayLike, ap: ArrayLike, *, ddof: int = 1) -> float:
    """Planar deviation ``sqrt(var(ML) + var(AP))`` (Quijoux §3.2.5; pass ``ddof=0`` for RMS)."""
    ml_arr, ap_arr = _as_2d_pair(ml, ap)
    return float(math.sqrt(float(np.var(ml_arr, ddof=ddof)) + float(np.var(ap_arr, ddof=ddof))))


def coef_sway_direction(ml: ArrayLike, ap: ArrayLike) -> float:
    """Coefficient of sway direction: Pearson correlation between ML and AP COP (Quijoux §3.2.6)."""
    ml_arr, ap_arr = _as_2d_pair(ml, ap)
    ml_c = ml_arr - float(np.mean(ml_arr))
    ap_c = ap_arr - float(np.mean(ap_arr))
    denom = math.sqrt(float(np.sum(ml_c * ml_c)) * float(np.sum(ap_c * ap_c)))
    if denom <= 0.0:
        return float("nan")
    return float(np.clip(float(np.sum(ml_c * ap_c)) / denom, -1.0, 1.0))


def confidence_ellipse(
    ml: ArrayLike,
    ap: ArrayLike,
    *,
    level: float = 0.95,
    method: Literal["chi2", "f_dist", "f_dist_pred"] = "chi2",
    angle_mode: Literal["signed_ml", "abs_ml", "principal_ap", "abs_principal_ap"] = "signed_ml",
) -> dict[str, float]:
    """Compute scatter/prediction ellipse semi-axes, area, orientation, and flattening.

    Methods:
    - ``"chi2"``: large-sample scatter ellipse (``ddof=1``, ``-2 * ln(1 - level)``; Duarte 2014, Yamamoto).
    - ``"f_dist"``: Quijoux (2021) §3.2.9 printed formula (``ddof=0``, ``2*(N-1)/(N-2)*F_{level; 2, N-2}``).
    - ``"f_dist_pred"``: finite-sample prediction ellipse (``ddof=1``, ``2*(N+1)*(N-1)/(N*(N-2))*F``;
      Schubert & Kirchner 2014; Quijoux & Nicolaï 2022 correction).
    """
    if not (0.0 < level < 1.0):
        raise ValueError(f"level must be in (0, 1), got {level}")
    ml_arr, ap_arr = _as_2d_pair(ml, ap, min_len=3)
    ml_c = ml_arr - float(np.mean(ml_arr))
    ap_c = ap_arr - float(np.mean(ap_arr))
    n = len(ap_c)

    if method == "chi2":
        cov = np.cov(np.vstack([ml_c, ap_c]), ddof=1)
        scale = -2.0 * math.log(1.0 - float(level))
    elif method == "f_dist":
        cov = np.cov(np.vstack([ml_c, ap_c]), ddof=0)
        scale = 2.0 * float(n - 1) / float(n - 2) * float(stats.f.ppf(level, 2, n - 2))
    elif method == "f_dist_pred":
        cov = np.cov(np.vstack([ml_c, ap_c]), ddof=1)
        scale = 2.0 * float(n + 1) * float(n - 1) / (float(n) * float(n - 2)) * float(stats.f.ppf(level, 2, n - 2))
    else:
        raise ValueError(f"Unknown confidence_ellipse method {method!r}")

    evals, evecs = np.linalg.eigh(cov)
    minor_var = max(float(evals[0]), 0.0)
    major_var = max(float(evals[1]), 0.0)
    major = math.sqrt(scale * major_var)
    minor = math.sqrt(scale * minor_var)
    area = math.pi * major * minor
    flattening = (1.0 - minor / major) if major > 0.0 else float("nan")

    if major_var <= 0.0 or abs(major_var - minor_var) <= 1e-12 * max(major_var, 1.0):
        angle_deg = float("nan")
    else:
        vx, vy = float(evecs[0, 1]), float(evecs[1, 1])
        if angle_mode == "signed_ml":
            angle_deg = _fold_angle_signed_90(math.degrees(math.atan2(vy, vx)))
        elif angle_mode == "abs_ml":
            angle_deg = abs(_fold_angle_signed_90(math.degrees(math.atan2(vy, vx))))
        elif angle_mode == "principal_ap":
            angle_deg = _fold_angle_signed_90(math.degrees(math.atan2(vx, vy)))
        elif angle_mode == "abs_principal_ap":
            angle_deg = abs(_fold_angle_signed_90(math.degrees(math.atan2(vx, vy))))
        else:
            raise ValueError(f"Unknown angle_mode {angle_mode!r}")

    return {"area": area, "major": major, "minor": minor, "angle_deg": angle_deg, "flattening": flattening}


def _count_sign_crossings(arr: np.ndarray) -> int:
    signs = np.sign(arr)
    nz = signs[signs != 0.0]
    if len(nz) < 2:
        return 0
    return int(np.sum(nz[:-1] * nz[1:] < 0.0))


def mean_crossings(
    x: ArrayLike,
    *,
    fs: float | None = None,
    return_rate: bool = False,
    duration_mode: Literal["n_over_fs", "n_minus_1_over_fs"] = "n_over_fs",
) -> float:
    """Count (or rate in Hz when ``return_rate=True``) mean-value crossings of a 1D COP signal."""
    xa = _as_1d_finite(x, "x")
    xc = xa - float(np.mean(xa))
    count = float(_count_sign_crossings(xc))
    if not return_rate:
        return count
    if fs is None or fs <= 0:
        raise ValueError("return_rate=True requires positive fs")
    return count / effective_duration(len(xc), fs, duration_mode=duration_mode)


# ---------------------------------------------------------------------------
# Flat Dynamic, Velocity & Sway Density Functions
# ---------------------------------------------------------------------------


def path_length(x: ArrayLike, y: ArrayLike | None = None) -> float:
    """Total trajectory path length (1D or 2D Euclidean step sum)."""
    xa = _as_1d_finite(x, "x")
    if y is None:
        return float(np.sum(np.abs(np.diff(xa))))
    ya = _as_1d_finite(y, "y")
    if ya.shape != xa.shape:
        raise ValueError(f"x shape {xa.shape} != y shape {ya.shape}")
    return float(np.sum(np.hypot(np.diff(xa), np.diff(ya))))


def mean_velocity(
    x: ArrayLike,
    fs: float,
    y: ArrayLike | None = None,
    *,
    duration_mode: Literal["n_over_fs", "n_minus_1_over_fs"] = "n_over_fs",
) -> float:
    """Mean COP speed ``path_length / effective_duration`` (mm/s)."""
    xa = _as_1d_finite(x, "x")
    dur = effective_duration(len(xa), fs, duration_mode=duration_mode)
    return path_length(xa, y) / dur


def sway_area_rate(
    ml: ArrayLike,
    ap: ArrayLike,
    fs: float,
    *,
    duration_mode: Literal["n_over_fs", "n_minus_1_over_fs"] = "n_over_fs",
) -> float:
    """Prieto et al. (1996) sway area per second (mm^2/s)."""
    ml_arr, ap_arr = _as_2d_pair(ml, ap)
    ml_c = ml_arr - float(np.mean(ml_arr))
    ap_c = ap_arr - float(np.mean(ap_arr))
    dur = effective_duration(len(ap_c), fs, duration_mode=duration_mode)
    return 0.5 * float(np.sum(np.abs(ap_c[:-1] * ml_c[1:] - ap_c[1:] * ml_c[:-1]))) / dur


def length_over_area(
    ml: ArrayLike,
    ap: ArrayLike,
    *,
    level: float = 0.95,
    ellipse_method: Literal["chi2", "f_dist", "f_dist_pred"] = "chi2",
) -> float:
    """Length as a function of surface (``LFS = path_length_2d / ellipse_area``; 1/mm)."""
    ml_arr, ap_arr = _as_2d_pair(ml, ap, min_len=3)
    ell = confidence_ellipse(ml_arr, ap_arr, level=level, method=ellipse_method)
    if ell["area"] <= 0.0 or not math.isfinite(ell["area"]):
        return float("nan")
    return path_length(ml_arr, ap_arr) / ell["area"]


def velocity_signal(
    x: ArrayLike,
    fs: float,
    *,
    method: Literal["savgol", "central", "forward"] = "savgol",
    sg_window: int = 5,
    sg_order: int = 3,
    lpf_hz: float | None = None,
) -> np.ndarray:
    """Compute instantaneous COP velocity (mm/s) with optional post-differentiation zero-phase LPF.

    Note
    ----
    When ``lpf_hz`` is specified, filtering follows the Baratto et al. (2002) / Yamamoto et al.
    (2015) / Quijoux et al. (2021) posturography convention: a 2nd-order Butterworth design
    applied forward-backward via ``scipy.signal.sosfiltfilt`` without multi-pass cutoff
    prewarping (yielding an effective 4th-order zero-phase response attenuated by ``-6 dB`` at
    ``lpf_hz``, distinct from the prewarped ``-3 dB`` digital cutoff in
    :func:`ihds_balance.signal_processing.lowpass_butterworth`).
    """
    if fs <= 0:
        raise ValueError(f"fs must be > 0, got {fs}")
    xa = _as_1d_finite(x, "x")
    if method == "savgol":
        if sg_window % 2 == 0 or sg_window < 3 or sg_window <= sg_order:
            raise ValueError(f"Invalid Savitzky-Golay parameters: sg_window={sg_window}, sg_order={sg_order}")
        if len(xa) < sg_window:
            raise ValueError(f"Signal length {len(xa)} < sg_window {sg_window}")
        v = signal.savgol_filter(xa, window_length=sg_window, polyorder=sg_order, deriv=1, delta=1.0 / float(fs))
    elif method == "central":
        v = np.gradient(xa, 1.0 / float(fs))
    elif method == "forward":
        v = np.diff(xa) * float(fs)
    else:
        raise ValueError(f"Unknown velocity method {method!r}; expected 'savgol', 'central', or 'forward'")

    v = np.asarray(v, dtype=np.float64)
    if lpf_hz is not None:
        if not (0.0 < lpf_hz < 0.5 * fs):
            raise ValueError(f"lpf_hz must lie in (0, fs/2), got lpf_hz={lpf_hz}, fs={fs}")
        if len(v) <= 15:
            raise ValueError(f"Signal too short ({len(v)} samples) for zero-phase Butterworth LPF at {lpf_hz} Hz")
        sos = signal.butter(2, float(lpf_hz) / (0.5 * float(fs)), btype="low", output="sos")
        v = signal.sosfiltfilt(sos, v)
    return np.asarray(v, dtype=np.float64)


def std_velocity(
    x: ArrayLike,
    fs: float,
    y: ArrayLike | None = None,
    *,
    vel_method: Literal["savgol", "central", "forward"] = "savgol",
    sg_window: int = 5,
    sg_order: int = 3,
    lpf_hz: float | None = None,
    ddof: int = 1,
) -> float:
    """Standard deviation of 1D COP velocity or 2D instantaneous speed ``hypot(vx, vy)`` (mm/s)."""
    if y is None:
        vx = velocity_signal(x, fs, method=vel_method, sg_window=sg_window, sg_order=sg_order, lpf_hz=lpf_hz)
        return float(np.std(vx, ddof=ddof))
    xa, ya = _as_2d_pair(x, y)
    vx = velocity_signal(xa, fs, method=vel_method, sg_window=sg_window, sg_order=sg_order, lpf_hz=lpf_hz)
    vy = velocity_signal(ya, fs, method=vel_method, sg_window=sg_window, sg_order=sg_order, lpf_hz=lpf_hz)
    return float(np.std(np.hypot(vx, vy), ddof=ddof))


def phase_plane_parameter(
    x: ArrayLike,
    fs: float,
    y: ArrayLike | None = None,
    *,
    vel_method: Literal["savgol", "central", "forward"] = "savgol",
    sg_window: int = 5,
    sg_order: int = 3,
    lpf_hz: float | None = None,
    ddof: int = 1,
) -> float:
    """Phase-plane parameter (Riley et al., 1995; Quijoux §3.3.5): ``sqrt(sd_pos^2 + sd_vel^2)``.

    Note: combines displacement (mm) and velocity (mm/s) using an implicit 1 s scaling convention.
    """
    xa = _as_1d_finite(x, "x")
    sd_x = float(np.std(xa, ddof=ddof))
    sd_vx = std_velocity(xa, fs, vel_method=vel_method, sg_window=sg_window, sg_order=sg_order, lpf_hz=lpf_hz, ddof=ddof)
    if y is None:
        return float(math.hypot(sd_x, sd_vx))
    ya = _as_1d_finite(y, "y")
    if ya.shape != xa.shape:
        raise ValueError(f"x shape {xa.shape} != y shape {ya.shape}")
    sd_y = float(np.std(ya, ddof=ddof))
    sd_vy = std_velocity(ya, fs, vel_method=vel_method, sg_window=sg_window, sg_order=sg_order, lpf_hz=lpf_hz, ddof=ddof)
    return float(math.sqrt(sd_x * sd_x + sd_y * sd_y + sd_vx * sd_vx + sd_vy * sd_vy))


def fractal_dimension(
    ml: ArrayLike,
    ap: ArrayLike,
    *,
    method: Literal["prieto_pd", "quijoux_ce", "prieto_cc"] = "prieto_pd",
    ellipse_method: Literal["chi2", "f_dist", "f_dist_pred"] = "f_dist",
) -> float:
    """Katz/Prieto planar fractal dimension ``log(N) / log(N * d / L)`` (unclipped)."""
    ml_arr, ap_arr = _as_2d_pair(ml, ap, min_len=3)
    n = len(ap_arr)
    L = path_length(ml_arr, ap_arr)
    if L <= 0.0:
        return float("nan")
    if method == "prieto_pd":
        d = sway_range_2d(ml_arr, ap_arr)
    elif method == "quijoux_ce":
        ell = confidence_ellipse(ml_arr, ap_arr, level=0.95, method=ellipse_method)
        d = 2.0 * math.sqrt(max(ell["major"] * ell["minor"], 0.0))
    elif method == "prieto_cc":
        ml_c = ml_arr - float(np.mean(ml_arr))
        ap_c = ap_arr - float(np.mean(ap_arr))
        rd = np.hypot(ml_c, ap_c)
        d = 2.0 * (float(np.mean(rd)) + _Z_95_ONE_SIDED * float(np.std(rd, ddof=1)))
    else:
        raise ValueError(f"Unknown fractal_dimension method {method!r}")
    ratio = (float(n) * d) / L
    if d <= 0.0 or ratio <= 1.0:
        return float("nan")
    return float(math.log(float(n)) / math.log(ratio))


def mean_frequency(
    ml: ArrayLike | None,
    ap: ArrayLike,
    fs: float,
    *,
    method: Literal["prieto96", "quijoux_table4"] = "prieto96",
    duration_mode: Literal["n_over_fs", "n_minus_1_over_fs"] = "n_over_fs",
) -> dict[str, float | None]:
    """Hybrid rotational mean frequency ``MFREQ`` (Hz)."""
    if method not in ("prieto96", "quijoux_table4"):
        raise ValueError(f"Unknown mean_frequency method {method!r}")
    ap_arr = _as_1d_finite(ap, "ap")
    md_ap = mean_distance(ap_arr)
    mv_ap = mean_velocity(ap_arr, fs, duration_mode=duration_mode)
    mf_ap = (mv_ap / (4.0 * math.sqrt(2.0) * md_ap)) if md_ap > 0.0 else float("nan")
    if ml is None:
        return {"mfreq_ap": mf_ap, "mfreq_ml": None, "mfreq_2d": None}
    ml_arr, ap_arr = _as_2d_pair(ml, ap_arr)
    md_ml = mean_distance(ml_arr)
    mv_ml = mean_velocity(ml_arr, fs, duration_mode=duration_mode)
    mf_ml = (mv_ml / (4.0 * math.sqrt(2.0) * md_ml)) if md_ml > 0.0 else float("nan")

    md_2d = mean_distance(ml_arr, ap_arr)
    mv_2d = mean_velocity(ml_arr, fs, ap_arr, duration_mode=duration_mode)
    denom_const = (2.0 * math.pi) if method == "prieto96" else (4.0 * math.sqrt(2.0))
    mf_2d = (mv_2d / (denom_const * md_2d)) if md_2d > 0.0 else float("nan")
    return {"mfreq_ap": mf_ap, "mfreq_ml": mf_ml, "mfreq_2d": mf_2d}


def velocity_zero_crossings(
    x: ArrayLike,
    fs: float,
    *,
    vel_method: Literal["savgol", "central", "forward"] = "savgol",
    sg_window: int = 5,
    sg_order: int = 3,
    lpf_hz: float | None = None,
) -> float:
    """Count zero crossings of 1D COP velocity (set ``lpf_hz=2.5`` for Yamamoto #15-16)."""
    v = velocity_signal(x, fs, method=vel_method, sg_window=sg_window, sg_order=sg_order, lpf_hz=lpf_hz)
    return float(_count_sign_crossings(v))


def velocity_peaks(
    x: ArrayLike,
    fs: float,
    *,
    vel_method: Literal["savgol", "central", "forward"] = "savgol",
    sg_window: int = 5,
    sg_order: int = 3,
    lpf_hz: float | None = None,
    peak_sign: Literal["magnitude", "signed"] = "magnitude",
    peak_mode: Literal["between_zero_crossings", "local_extrema"] = "between_zero_crossings",
) -> dict[str, float]:
    """Mean and SD of positive, negative, and all velocity peaks.

    - ``peak_mode="between_zero_crossings"`` (default, Quijoux et al., 2021 Definition 4): extracts
      one maximal-magnitude velocity peak per complete excursion strictly between consecutive zero
      crossings (excluding incomplete boundary half-waves).
    - ``peak_mode="local_extrema"``: extracts every same-sign local extremum via ``find_peaks``.
    """
    if peak_sign not in ("magnitude", "signed"):
        raise ValueError(f"Unknown peak_sign {peak_sign!r}")
    if peak_mode not in ("between_zero_crossings", "local_extrema"):
        raise ValueError(f"Unknown peak_mode {peak_mode!r}")

    v = velocity_signal(x, fs, method=vel_method, sg_window=sg_window, sg_order=sg_order, lpf_hz=lpf_hz)
    if peak_mode == "between_zero_crossings":
        # Partition into complete interior sign runs strictly between consecutive zero crossings
        signs = np.sign(v)
        # Find indices where non-zero sign changes
        nz_idx = np.flatnonzero(signs != 0.0)
        pos_list: list[float] = []
        neg_list: list[float] = []
        if len(nz_idx) >= 3:
            nz_signs = signs[nz_idx]
            # Boundaries of contiguous same-sign blocks in nz_idx
            changes = np.flatnonzero(nz_signs[:-1] * nz_signs[1:] < 0.0)
            # Complete interior excursions sit between crossing k and crossing k+1
            for k in range(len(changes) - 1):
                seg_start = int(nz_idx[changes[k] + 1])
                seg_end = int(nz_idx[changes[k + 1]]) + 1
                seg = v[seg_start:seg_end]
                if len(seg) == 0:
                    continue
                if nz_signs[changes[k] + 1] > 0.0:
                    pos_list.append(float(np.max(seg)))
                else:
                    neg_list.append(float(np.min(seg)))
        pos_vals = np.asarray(pos_list, dtype=np.float64)
        neg_vals = np.asarray(neg_list, dtype=np.float64)
    else:
        pos_idx, _ = signal.find_peaks(v)
        pos_vals = v[pos_idx]
        pos_vals = pos_vals[pos_vals > 0.0]
        neg_idx, _ = signal.find_peaks(-v)
        neg_vals = v[neg_idx]
        neg_vals = neg_vals[neg_vals < 0.0]

    neg_vals_mag = np.abs(neg_vals)
    all_vals = (
        np.concatenate([pos_vals, neg_vals_mag])
        if (len(pos_vals) > 0 or len(neg_vals_mag) > 0)
        else np.array([], dtype=np.float64)
    )
    if peak_sign == "magnitude":
        neg_vals = neg_vals_mag

    return {
        "pos_peak_mean": float(np.mean(pos_vals)) if len(pos_vals) > 0 else float("nan"),
        "pos_peak_sd": float(np.std(pos_vals, ddof=1)) if len(pos_vals) > 1 else float("nan"),
        "neg_peak_mean": float(np.mean(neg_vals)) if len(neg_vals) > 0 else float("nan"),
        "neg_peak_sd": float(np.std(neg_vals, ddof=1)) if len(neg_vals) > 1 else float("nan"),
        "all_peak_mean": float(np.mean(all_vals)) if len(all_vals) > 0 else float("nan"),
        "all_peak_sd": float(np.std(all_vals, ddof=1)) if len(all_vals) > 1 else float("nan"),
        "n_pos_peaks": float(len(pos_vals)),
        "n_neg_peaks": float(len(neg_vals)),
    }


def _zero_crossing_times(y: np.ndarray, fs: float) -> np.ndarray:
    n = len(y)
    times: list[float] = []
    i = 0
    while i < n - 1:
        yi = float(y[i])
        if yi == 0.0:
            j = i
            while j < n and y[j] == 0.0:
                j += 1
            if i > 0 and j < n and (float(y[i - 1]) * float(y[j]) < 0.0):
                times.append(0.5 * (i + (j - 1)) / float(fs))
            i = j
            continue
        yn = float(y[i + 1])
        if yi * yn < 0.0:
            frac = -yi / (yn - yi)
            times.append((i + frac) / float(fs))
        i += 1
    return np.asarray(times, dtype=np.float64)


def velocity_crossing_gamma_fit(
    x: ArrayLike,
    fs: float,
    *,
    vel_method: Literal["central", "savgol", "forward"] = "central",
    lpf_hz: float | None = None,
    log_base: Literal["10", "e"] = "10",
) -> dict[str, float]:
    """Fit Gamma distribution (``floc=0``) to inter-zero-crossing intervals of COP velocity (Yamamoto #19-22).

    Per Yamamoto et al. (2015) Supplement pp. 7-8, uses unfiltered velocity of the 10 Hz LPF COP
    (whereas #15-16 use 2.5 Hz LPF velocity). Safely returns ``NaN`` for degenerate/periodic inputs.
    """
    v = velocity_signal(x, fs, method=vel_method, lpf_hz=lpf_hz)
    t_cross = _zero_crossing_times(v, fs)
    nan_res = {"alpha": float("nan"), "log_alpha": float("nan"), "beta": float("nan"), "n_intervals": 0.0}
    if len(t_cross) < 4:
        return nan_res
    dt = np.diff(t_cross)
    dt = dt[np.isfinite(dt) & (dt > 0.0)]
    if len(dt) < 3:
        return {**nan_res, "n_intervals": float(len(dt))}
    mean_dt = float(np.mean(dt))
    sd_dt = float(np.std(dt, ddof=1))
    # Pure sinusoid / degenerate constant intervals diverge in MLE Gamma fit
    if mean_dt <= 0.0 or (sd_dt / mean_dt) < 1e-6:
        return {**nan_res, "n_intervals": float(len(dt))}
    try:
        alpha, _loc, beta = stats.gamma.fit(dt, floc=0.0)
    except (ValueError, RuntimeError):
        return {**nan_res, "n_intervals": float(len(dt))}
    alpha_f = float(alpha)
    beta_f = float(beta)
    if not (math.isfinite(alpha_f) and math.isfinite(beta_f) and alpha_f > 0.0 and beta_f > 0.0):
        return {**nan_res, "n_intervals": float(len(dt))}
    log_a = math.log10(alpha_f) if log_base == "10" else math.log(alpha_f)
    return {"alpha": alpha_f, "log_alpha": log_a, "beta": beta_f, "n_intervals": float(len(dt))}


def _sway_density_single(
    ml_arr: np.ndarray,
    ap_arr: np.ndarray,
    fs: float,
    radius_mm: float,
    lpf_hz: float,
    filter_mode: Literal["sos_zero_phase", "butter4_filtfilt"],
    include_center: bool,
) -> dict[str, Any]:
    if radius_mm <= 0.0:
        raise ValueError(f"radius_mm must be > 0, got {radius_mm}")
    n = len(ap_arr)
    r2 = float(radius_mm) ** 2

    fwd = np.zeros(n, dtype=np.int64)
    active = np.arange(n - 1, dtype=np.int64)
    step = 1
    while active.size > 0:
        valid = active[active + step < n]
        if valid.size == 0:
            break
        dx = ml_arr[valid + step] - ml_arr[valid]
        dy = ap_arr[valid + step] - ap_arr[valid]
        passed = valid[(dx * dx + dy * dy) <= r2]
        if passed.size == 0:
            break
        fwd[passed] = step
        active = passed
        step += 1

    bwd = np.zeros(n, dtype=np.int64)
    active = np.arange(1, n, dtype=np.int64)
    step = 1
    while active.size > 0:
        valid = active[active - step >= 0]
        if valid.size == 0:
            break
        dx = ml_arr[valid - step] - ml_arr[valid]
        dy = ap_arr[valid - step] - ap_arr[valid]
        passed = valid[(dx * dx + dy * dy) <= r2]
        if passed.size == 0:
            break
        bwd[passed] = step
        active = passed
        step += 1

    center_offset = 1 if include_center else 0
    sdc_raw = (fwd + bwd + center_offset).astype(np.float64) / float(fs)

    if lpf_hz > 0.0:
        if lpf_hz >= 0.5 * fs:
            raise ValueError(f"lpf_hz={lpf_hz} must be < fs/2={0.5 * fs}")
        order = 2 if filter_mode == "sos_zero_phase" else 4
        min_pad = 3 * (2 * order + 1)
        if n <= min_pad:
            # B-7: Degrade gracefully to NaN on very short signals (<= 27 samples) like other presets
            return {
                "mt": float("nan"),
                "mp": float("nan"),
                "md": float("nan"),
                "n_peaks": 0.0,
                "curve": sdc_raw,
                "peaks": np.array([], dtype=np.int64),
            }
        sos = signal.butter(order, float(lpf_hz) / (0.5 * float(fs)), btype="low", output="sos")
        sdc_filt = signal.sosfiltfilt(sos, sdc_raw)
    else:
        sdc_filt = sdc_raw

    peaks, _ = signal.find_peaks(sdc_filt)
    if len(peaks) < 2:
        return {
            "mt": float("nan"),
            "mp": float("nan"),
            "md": float("nan"),
            "n_peaks": float(len(peaks)),
            "curve": sdc_filt,
            "peaks": peaks,
        }
    mp = float(np.mean(sdc_filt[peaks]))
    mt = float(np.mean(np.diff(peaks)) / float(fs))
    md = float(np.mean(np.hypot(np.diff(ml_arr[peaks]), np.diff(ap_arr[peaks]))))
    return {"mt": mt, "mp": mp, "md": md, "n_peaks": float(len(peaks)), "curve": sdc_filt, "peaks": peaks}


def sway_density_curve(
    ml: ArrayLike,
    ap: ArrayLike,
    fs: float,
    *,
    radius_mm: float = 3.0,
    lpf_hz: float = 2.5,
    filter_mode: Literal["sos_zero_phase", "butter4_filtfilt"] = "sos_zero_phase",
    include_center: bool = True,
    radii_mm: Sequence[float] | None = None,
    log_base: Literal["10", "e"] = "10",
    return_curve: bool = False,
) -> dict[str, Any]:
    """Compute Baratto et al. (2002) Sway Density Curve (SDC) parameters ``MT``, ``MP``, ``MD``.

    Parameters
    ----------
    include_center:
        ``True`` counts ``fwd + bwd + 1`` samples (Baratto/Yamamoto); ``False`` excludes the
        central sample (matching Quijoux et al., 2021 reference code).
    filter_mode:
        ``"sos_zero_phase"`` applies 2nd-order Butterworth forward-backward (4th-order effective);
        ``"butter4_filtfilt"`` applies 4th-order Butterworth forward-backward (Baratto/Quijoux/Yamamoto).
        Both modes use un-prewarped ``scipy.signal.butter`` + ``sosfiltfilt`` (effective ``-6 dB``
        at ``lpf_hz``), matching the original sway-density literature convention rather than the
        prewarped ``-3 dB`` digital cutoff used for COP harmonization in
        :mod:`ihds_balance.signal_processing`.
    """
    if fs <= 0:
        raise ValueError(f"fs must be > 0, got {fs}")
    if filter_mode not in ("sos_zero_phase", "butter4_filtfilt"):
        raise ValueError(f"Unknown filter_mode {filter_mode!r}")
    ml_arr, ap_arr = _as_2d_pair(ml, ap, min_len=5)

    base = _sway_density_single(ml_arr, ap_arr, fs, radius_mm, lpf_hz, filter_mode, include_center)
    out: dict[str, Any] = {"mt": base["mt"], "mp": base["mp"], "md": base["md"], "n_peaks": base["n_peaks"]}
    if return_curve:
        out["curve"] = base["curve"]
        out["peaks"] = base["peaks"]

    if radii_mm is not None:
        r_list = [float(r) for r in radii_mm]
        if len(r_list) < 2:
            raise ValueError("radii_mm must contain at least 2 radii")
        mts: list[float] = []
        mps: list[float] = []
        mds: list[float] = []
        for r in r_list:
            res = (
                base
                if abs(r - float(radius_mm)) < 1e-12
                else _sway_density_single(ml_arr, ap_arr, fs, r, lpf_hz, filter_mode, include_center)
            )
            mts.append(res["mt"])
            mps.append(res["mp"])
            mds.append(res["md"])
        mt_arr = np.asarray(mts, dtype=np.float64)
        mp_arr = np.asarray(mps, dtype=np.float64)
        md_arr = np.asarray(mds, dtype=np.float64)
        r_arr = np.asarray(r_list, dtype=np.float64)
        out["mean_mt"] = float(np.mean(mt_arr)) if np.all(np.isfinite(mt_arr)) else float("nan")
        out["mean_md"] = float(np.mean(md_arr)) if np.all(np.isfinite(md_arr)) else float("nan")
        if np.all(np.isfinite(mp_arr)):
            slope_mp = float(np.polyfit(r_arr, mp_arr, 1)[0])
            out["slope_mp"] = slope_mp
            if slope_mp > 0.0:
                out["log_slope_mp"] = math.log10(slope_mp) if log_base == "10" else math.log(slope_mp)
            else:
                out["log_slope_mp"] = float("nan")
        else:
            out["slope_mp"] = float("nan")
            out["log_slope_mp"] = float("nan")
    return out


# ---------------------------------------------------------------------------
# Flat Spectral Analysis Functions
# ---------------------------------------------------------------------------


def _spectral_from_psd(
    f: np.ndarray,
    p: np.ndarray,
    df: float,
    *,
    psd_scaling: Literal["integrated", "density_sum"] = "integrated",
    quantile_mode: Literal["interpolated", "discrete"] = "discrete",
    nfft: int | None = None,
) -> dict[str, float]:
    # Audit #9: Never reuse integrated mm^2 power keys for FFT-grid-dependent density sums (mm^2/Hz).
    is_den = psd_scaling == "density_sum"
    pow_key = "total_power_density_sum" if is_den else "total_power"
    e1_key = "energy_le_0_5_density_sum" if is_den else "energy_le_0_5"
    e2_key = "energy_0_5_2_density_sum" if is_den else "energy_0_5_2"
    e3_key = "energy_gt_2_density_sum" if is_den else "energy_gt_2"
    empty: dict[str, float] = {
        pow_key: 0.0,
        "f_mode": float("nan"),
        "f_mean": float("nan"),
        "f_centroid": float("nan"),
        "freq_dispersion": float("nan"),
        "f50": float("nan"),
        "f80": float("nan"),
        "f95": float("nan"),
        e1_key: 0.0,
        e2_key: 0.0,
        e3_key: 0.0,
        "freq_quotient": float("nan"),
    }
    if is_den:
        empty["psd_df_hz"] = float(df)
        if nfft is not None:
            empty["psd_nfft"] = float(nfft)
    if len(f) == 0:
        return empty
    weights = (p * df) if psd_scaling == "integrated" else p
    total_power = float(np.sum(weights))
    if total_power <= 0.0 or not math.isfinite(total_power):
        return empty

    m0 = total_power
    m1 = float(np.sum(f * weights))
    m2 = float(np.sum((f * f) * weights))
    f_mode = float(f[int(np.argmax(p))])
    f_mean = m1 / m0
    f_centroid = math.sqrt(max(m2 / m0, 0.0))
    disp_arg = max(0.0, 1.0 - (m1 * m1) / (m0 * m2)) if m2 > 0.0 else 0.0
    freq_dispersion = math.sqrt(disp_arg)

    if quantile_mode == "interpolated":
        upper_edges = np.minimum(f + 0.5 * df, float(f[-1]))
        edges = np.concatenate([[max(0.0, float(f[0]) - 0.5 * df)], upper_edges])
        cum = np.concatenate([[0.0], np.cumsum(weights)]) / total_power
        f50 = float(np.interp(0.50, cum, edges))
        f80 = float(np.interp(0.80, cum, edges))
        f95 = float(np.interp(0.95, cum, edges))
    else:
        cum = np.cumsum(weights) / total_power
        f50 = float(f[min(int(np.searchsorted(cum, 0.50)), len(f) - 1)])
        f80 = float(f[min(int(np.searchsorted(cum, 0.80)), len(f) - 1)])
        f95 = float(f[min(int(np.searchsorted(cum, 0.95)), len(f) - 1)])

    e_le_05 = float(np.sum(weights[f <= 0.5]))
    e_05_2 = float(np.sum(weights[(f > 0.5) & (f <= 2.0)]))
    e_gt_2 = float(np.sum(weights[f > 2.0]))
    e_low = float(np.sum(weights[f <= 2.0]))
    freq_q = (e_gt_2 / e_low) if e_low > 0.0 else float("nan")
    res: dict[str, float] = {
        pow_key: total_power,
        "f_mode": f_mode,
        "f_mean": f_mean,
        "f_centroid": f_centroid,
        "freq_dispersion": freq_dispersion,
        "f50": f50,
        "f80": f80,
        "f95": f95,
        e1_key: e_le_05,
        e2_key: e_05_2,
        e3_key: e_gt_2,
        "freq_quotient": freq_q,
    }
    if is_den:
        res["psd_df_hz"] = float(df)
        if nfft is not None:
            res["psd_nfft"] = float(nfft)
    return res


def spectral_summary(
    x: ArrayLike,
    fs: float,
    *,
    method: Literal["core", "quijoux21", "yamamoto15"] = "core",
    welch_window_s: float = 10.0,
    band: tuple[float, float] | None = None,
    psd_scaling: Literal["integrated", "density_sum"] = "integrated",
    nfft: int | None = None,
) -> dict[str, float]:
    """Compute Welch PSD summary metrics with explicit literature method conventions."""
    if fs <= 0:
        raise ValueError(f"fs must be > 0, got {fs}")
    if psd_scaling not in ("integrated", "density_sum"):
        raise ValueError(f"Unknown psd_scaling {psd_scaling!r}")
    xa = _as_1d_finite(x, "x")
    xc = xa - float(np.mean(xa))
    n = len(xc)
    nperseg = min(n, max(8, int(round(welch_window_s * fs))))
    detrend = "linear" if method == "quijoux21" else "constant"
    if method == "core":
        eff_band = band
        q_mode: Literal["interpolated", "discrete"] = "interpolated"
    elif method in ("quijoux21", "yamamoto15"):
        eff_band = (0.15, 5.0) if band is None else band
        q_mode = "discrete"
    else:
        raise ValueError(f"Unknown spectral_summary method {method!r}")

    eff_nfft = max(nperseg, int(nfft)) if nfft is not None else nperseg
    freqs, pxx = signal.welch(xc, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, nfft=eff_nfft, detrend=detrend)
    if len(freqs) < 2:
        return _spectral_from_psd(np.array([]), np.array([]), 0.0, psd_scaling=psd_scaling, quantile_mode=q_mode, nfft=eff_nfft)
    df = float(freqs[1] - freqs[0])
    mask = (freqs > 0.0) if eff_band is None else ((freqs >= float(eff_band[0])) & (freqs <= float(eff_band[1])))
    return _spectral_from_psd(freqs[mask], pxx[mask], df, psd_scaling=psd_scaling, quantile_mode=q_mode, nfft=eff_nfft)


def spectral_summary_2d(
    ml: ArrayLike,
    ap: ArrayLike,
    fs: float,
    *,
    method: Literal["core", "quijoux21", "yamamoto15"] = "yamamoto15",
    welch_window_s: float = 10.0,
    band: tuple[float, float] | None = None,
    psd_scaling: Literal["integrated", "density_sum"] = "integrated",
    nfft: int | None = None,
    planar_mode: Literal["auto", "radial", "sum"] = "auto",
) -> dict[str, float]:
    """Compute planar PSD summary.

    When ``planar_mode="auto"`` (default), ``method="yamamoto15"`` computes the PSD of the
    demeaned radial distance series ``r(t) - mean(r)`` (Prieto et al., 1996; Yamamoto et al.,
    2015 #34–#36, consistent with Yamamoto Table 2 where planar power can be smaller than ML
    power), while ``"core"``/``"quijoux21"`` sum ``P_ML(f) + P_AP(f)`` (S-4). Pass
    ``planar_mode="radial"`` or ``planar_mode="sum"`` to override explicitly.
    """
    ml_arr, ap_arr = _as_2d_pair(ml, ap)
    ml_c = ml_arr - float(np.mean(ml_arr))
    ap_c = ap_arr - float(np.mean(ap_arr))
    n = len(ap_c)
    nperseg = min(n, max(8, int(round(welch_window_s * fs))))
    detrend = "linear" if method == "quijoux21" else "constant"
    eff_band = (0.15, 5.0) if (band is None and method in ("quijoux21", "yamamoto15")) else band
    q_mode: Literal["interpolated", "discrete"] = "interpolated" if method == "core" else "discrete"
    eff_nfft = max(nperseg, int(nfft)) if nfft is not None else nperseg
    eff_planar = ("radial" if method == "yamamoto15" else "sum") if planar_mode == "auto" else planar_mode
    if eff_planar == "radial":
        r = np.hypot(ml_c, ap_c)
        r_c = r - float(np.mean(r))
        f_ml, p_tot = signal.welch(r_c, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, nfft=eff_nfft, detrend=detrend)
    elif eff_planar == "sum":
        f_ml, p_ml = signal.welch(ml_c, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, nfft=eff_nfft, detrend=detrend)
        _, p_ap = signal.welch(ap_c, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, nfft=eff_nfft, detrend=detrend)
        p_tot = p_ml + p_ap
    else:
        raise ValueError(f"Unknown planar_mode {planar_mode!r}; expected 'auto', 'radial', or 'sum'")
    df = float(f_ml[1] - f_ml[0]) if len(f_ml) > 1 else 0.0
    mask = (f_ml > 0.0) if eff_band is None else ((f_ml >= float(eff_band[0])) & (f_ml <= float(eff_band[1])))
    return _spectral_from_psd(f_ml[mask], p_tot[mask], df, psd_scaling=psd_scaling, quantile_mode=q_mode, nfft=eff_nfft)


def _fit_continuous_piecewise_linear(
    u: np.ndarray,
    v: np.ndarray,
    weights: np.ndarray,
    u_candidates: np.ndarray,
    *,
    min_side: int = 3,
) -> tuple[float, float, float, float]:
    best_sse = float("inf")
    best_params = (float("nan"), float("nan"), float("nan"), float("nan"))
    sw = np.sqrt(weights)
    vw = v * sw

    for uc in u_candidates:
        n_left = int(np.sum(u <= uc))
        n_right = int(np.sum(u > uc))
        if n_left < min_side or n_right < min_side:
            continue
        du = u - uc
        X = np.column_stack([np.ones_like(u), np.minimum(du, 0.0), np.maximum(du, 0.0)])
        Xw = X * sw[:, None]
        try:
            beta, *_ = np.linalg.lstsq(Xw, vw, rcond=None)
        except np.linalg.LinAlgError:
            continue
        resid = vw - Xw @ beta
        sse = float(np.dot(resid, resid))
        if sse < best_sse:
            best_sse = sse
            best_params = (float(uc), float(beta[0]), float(beta[1]), float(beta[2]))
    return best_params


def psd_dual_slope(
    x: ArrayLike,
    fs: float,
    *,
    band: tuple[float, float] = (0.04, 8.0),
    crossover_bounds: tuple[float, float] = (0.3, 2.0),
    min_duration_s: float = 25.0,
) -> dict[str, float]:
    """Yamamoto et al. (2015) supplement §2 dual-slope log-log PSD fit (``0.04-8.0 Hz``)."""
    if fs <= 0:
        raise ValueError(f"fs must be > 0, got {fs}")
    xa = _as_1d_finite(x, "x")
    dur = float(len(xa)) / float(fs)
    if dur < float(min_duration_s):
        return {"slope_low": float("nan"), "slope_high": float("nan"), "critical_freq_hz": float("nan")}

    xc = xa - float(np.mean(xa))
    freqs, pxx = signal.periodogram(xc, fs=fs, window="hann", detrend="constant")
    mask = (freqs >= float(band[0])) & (freqs <= float(band[1])) & (pxx > 0.0)
    f = freqs[mask]
    p = pxx[mask]
    if len(f) < 8:
        return {"slope_low": float("nan"), "slope_high": float("nan"), "critical_freq_hz": float("nan")}

    u = np.log10(f)
    v = np.log10(p)
    w = 1.0 / f
    u_cands = np.linspace(math.log10(float(crossover_bounds[0])), math.log10(float(crossover_bounds[1])), 120)
    uc, _c0, s_low, s_high = _fit_continuous_piecewise_linear(u, v, w, u_cands, min_side=3)
    if not math.isfinite(uc):
        return {"slope_low": float("nan"), "slope_high": float("nan"), "critical_freq_hz": float("nan")}
    return {"slope_low": s_low, "slope_high": s_high, "critical_freq_hz": float(10.0**uc)}


# ---------------------------------------------------------------------------
# Stochastic, Nonlinear & Biomechanical Functions
# ---------------------------------------------------------------------------


def _msd_fft_1d(x: np.ndarray, max_lag: int) -> np.ndarray:
    n = len(x)
    if max_lag < 1 or max_lag >= n:
        raise ValueError(f"max_lag must be in [1, {n - 1}], got {max_lag}")
    xc = x - float(np.mean(x))
    n_fft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(xc, n=n_fft)
    acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: max_lag + 1]
    csum = np.concatenate([[0.0], np.cumsum(xc * xc)])
    ks = np.arange(1, max_lag + 1, dtype=np.int64)
    msd = np.empty(max_lag + 1, dtype=np.float64)
    msd[0] = 0.0
    msd[1:] = np.maximum(0.0, (csum[n - ks] + (csum[n] - csum[ks]) - 2.0 * acf[1:]) / (n - ks))
    return msd


def _sda_from_msd(
    msd: np.ndarray,
    fs: float,
    duration_s: float,
    *,
    method: Literal["quijoux_log", "yamamoto_linear", "yamamoto_log"] = "quijoux_log",
    max_lag_s: float | None = None,
    fit_mode: Literal["continuous", "chiari_independent"] = "continuous",
    dims: int = 1,
    planar_convention: Literal["yamamoto_2d", "collins_4d"] = "yamamoto_2d",
) -> dict[str, float]:
    if planar_convention not in ("yamamoto_2d", "collins_4d"):
        raise ValueError(
            f"Unknown planar_convention {planar_convention!r}; expected 'yamamoto_2d' or 'collins_4d'"
        )
    nan_res = {
        "Ds": float("nan"),
        "Dl": float("nan"),
        "Hs": float("nan"),
        "Hl": float("nan"),
        "slope_s": float("nan"),
        "slope_l": float("nan"),
        "tc": float("nan"),
        "msd_c": float("nan"),
    }
    lags = np.arange(1, len(msd), dtype=np.float64) / float(fs)
    vals = msd[1:]

    if method == "quijoux_log":
        if duration_s < 10.0:
            return nan_res
        hi_s = float(max_lag_s) if max_lag_s is not None else (duration_s / 3.0)
        hi_s = min(hi_s, duration_s / 3.0)
        mask_all = (lags <= hi_s) & (vals > 0.0)
        t_all = lags[mask_all]
        y_all = vals[mask_all]
        if len(t_all) < 20:
            return nan_res
        u = np.log(t_all)
        v = np.log(y_all)
        tc_hi = min(2.5, hi_s * 0.9)
        if tc_hi <= 0.3:
            return nan_res

        if fit_mode == "continuous":
            # Joint continuous two-regime fit over [1/fs, hi_s] with crossover strictly inside [0.3, tc_hi]
            u_cands = np.linspace(math.log(0.3), math.log(tc_hi), 100)
            uc, c0, a_s, a_l = _fit_continuous_piecewise_linear(u, v, np.ones_like(u), u_cands, min_side=5)
            if not math.isfinite(uc):
                return nan_res
            tc = math.exp(uc)
            msd_c = math.exp(c0)
            # Intercepts at dt = 1 s (u = 0): ln MSD(1) = c0 - a * uc
            Ds = math.exp(c0 - a_s * uc)
            Dl = math.exp(c0 - a_l * uc)
            return {
                "Ds": Ds,
                "Dl": Dl,
                "Hs": 0.5 * a_s,
                "Hl": 0.5 * a_l,
                "slope_s": float(a_s),
                "slope_l": float(a_l),
                "tc": tc,
                "msd_c": msd_c,
            }

        if fit_mode == "chiari_independent":
            cands = t_all[(t_all >= 0.3) & (t_all <= min(2.5, hi_s * 0.5))]
            if len(cands) < 3:
                return nan_res
            best_s_rmse = float("inf")
            best_s = (float("nan"), float("nan"))
            for dt1 in cands:
                m = t_all <= dt1
                if int(np.sum(m)) < 5:
                    continue
                us, vs = u[m], v[m]
                a_s, b_s = np.polyfit(us, vs, 1)
                rmse = float(np.sqrt(np.mean((vs - (a_s * us + b_s)) ** 2)))
                if rmse <= best_s_rmse:
                    best_s_rmse = rmse
                    best_s = (float(a_s), float(b_s))
            best_l_rmse = float("inf")
            best_l = (float("nan"), float("nan"))
            for dt2 in cands:
                m = t_all >= dt2
                if int(np.sum(m)) < 5:
                    continue
                ul, vl = u[m], v[m]
                a_l, b_l = np.polyfit(ul, vl, 1)
                rmse = float(np.sqrt(np.mean((vl - (a_l * ul + b_l)) ** 2)))
                if rmse <= best_l_rmse:
                    best_l_rmse = rmse
                    best_l = (float(a_l), float(b_l))
            a_s, b_s = best_s
            a_l, b_l = best_l
            if not (math.isfinite(a_s) and math.isfinite(a_l)):
                return nan_res
            Ds, Dl = math.exp(b_s), math.exp(b_l)
            Hs, Hl = 0.5 * a_s, 0.5 * a_l
            if abs(a_s - a_l) > 1e-9:
                log_tc = (b_l - b_s) / (a_s - a_l)
                tc = math.exp(log_tc) if -10.0 < log_tc < 10.0 else float("nan")
                if math.isfinite(tc) and (0.0 < tc <= hi_s):
                    msd_c = Ds * (tc ** (2.0 * Hs))
                else:
                    tc, msd_c = float("nan"), float("nan")
            else:
                tc, msd_c = float("nan"), float("nan")
            return {
                "Ds": Ds,
                "Dl": Dl,
                "Hs": Hs,
                "Hl": Hl,
                "slope_s": float(a_s),
                "slope_l": float(a_l),
                "tc": tc,
                "msd_c": msd_c,
            }

        raise ValueError(f"Unknown fit_mode {fit_mode!r}")

    if method == "yamamoto_linear":
        if duration_s < 30.0 or float(lags[-1]) < 10.0 - 1.0 / fs:
            return nan_res
        ms = (lags > 0.0) & (lags <= 1.0)
        ml_mask = (lags >= 2.0) & (lags <= 10.0)
        if int(np.sum(ms)) < 5 or int(np.sum(ml_mask)) < 5:
            return nan_res
        slope_s, int_s = np.polyfit(lags[ms], vals[ms], 1)
        slope_l, int_l = np.polyfit(lags[ml_mask], vals[ml_mask], 1)
        # Audit #6: Yamamoto et al. (2015, Supporting Information pp. 14-15) defines both planar and
        # 1D diffusion coefficients via <dCoP^2> = 2*D*dt (D = slope / 2). Collins & De Luca's (1993)
        # planar per-coordinate convention <dr^2> = 4*D*dt (D = slope / 4) is available via
        # planar_convention="collins_4d".
        denom = 4.0 if (dims == 2 and planar_convention == "collins_4d") else 2.0
        Ds = float(slope_s) / denom
        Dl = float(slope_l) / denom
        ms_pos = ms & (vals > 0.0)
        ml_pos = ml_mask & (vals > 0.0)
        log_slope_s = float(np.polyfit(np.log(lags[ms_pos]), np.log(vals[ms_pos]), 1)[0]) if int(np.sum(ms_pos)) >= 5 else float("nan")
        log_slope_l = float(np.polyfit(np.log(lags[ml_pos]), np.log(vals[ml_pos]), 1)[0]) if int(np.sum(ml_pos)) >= 5 else float("nan")
        Hs = 0.5 * log_slope_s
        Hl = 0.5 * log_slope_l
        if abs(float(slope_s) - float(slope_l)) > 1e-12:
            tc = float((int_l - int_s) / (slope_s - slope_l))
            if 0.0 < tc <= 10.0:
                msd_c = float(int_s + slope_s * tc)
            else:
                tc, msd_c = float("nan"), float("nan")
        else:
            tc, msd_c = float("nan"), float("nan")
        return {
            "Ds": Ds,
            "Dl": Dl,
            "Hs": Hs,
            "Hl": Hl,
            "slope_s": log_slope_s,
            "slope_l": log_slope_l,
            "tc": tc,
            "msd_c": msd_c,
        }

    if method == "yamamoto_log":
        if duration_s < 50.0 or float(lags[-1]) < 25.0 - 1.0 / fs:
            return nan_res
        mask = (lags >= 0.125) & (lags <= 25.0) & (vals > 0.0)
        t_sel = lags[mask]
        y_sel = vals[mask]
        if len(t_sel) < 20:
            return nan_res
        u = np.log10(t_sel)
        v = np.log10(y_sel)
        w = 1.0 / t_sel
        u_cands = np.linspace(math.log10(0.5), math.log10(3.0), 100)
        uc, c0, s_s, s_l = _fit_continuous_piecewise_linear(u, v, w, u_cands, min_side=5)
        if not math.isfinite(uc):
            return nan_res
        tc = float(10.0**uc)
        msd_c = float(10.0**c0)
        Ds = float(10.0 ** (c0 - s_s * uc))
        Dl = float(10.0 ** (c0 - s_l * uc))
        return {
            "Ds": Ds,
            "Dl": Dl,
            "Hs": 0.5 * s_s,
            "Hl": 0.5 * s_l,
            "slope_s": float(s_s),
            "slope_l": float(s_l),
            "tc": tc,
            "msd_c": msd_c,
        }

    raise ValueError(f"Unknown stabilogram_diffusion method {method!r}")


def stabilogram_diffusion(
    x: ArrayLike,
    fs: float,
    *,
    method: Literal["quijoux_log", "yamamoto_linear", "yamamoto_log"] = "quijoux_log",
    max_lag_s: float | None = None,
    fit_mode: Literal["continuous", "chiari_independent"] | None = None,
    return_curve: bool = False,
) -> dict[str, Any]:
    """1D Stabilogram Diffusion Analysis via zero-padded FFT linear autocorrelation.

    Enforces complete fit-support and duration gating (``quijoux_log >= 10 s``,
    ``yamamoto_linear >= 30 s`` with ``max_lag_s >= 10 s``, ``yamamoto_log >= 50 s`` with ``>= 25 s``).
    When ``fit_mode=None`` (default), ``method="quijoux_log"`` uses paper-faithful
    ``"chiari_independent"`` (S-5) and Yamamoto methods use ``"continuous"``.
    Note: for log-log power-law fits (``quijoux_log`` / ``yamamoto_log``), ``Ds`` and ``Dl``
    represent MSD intercepts at ``dt = 1 s`` (units ``mm^2``), whereas ``yamamoto_linear``
    reports classical Collins & De Luca diffusion coefficients ``slope / 2`` (``mm^2/s``).
    """
    if fs <= 0:
        raise ValueError(f"fs must be > 0, got {fs}")
    eff_fit_mode: Literal["continuous", "chiari_independent"] = (
        ("chiari_independent" if method == "quijoux_log" else "continuous") if fit_mode is None else fit_mode
    )
    xa = _as_1d_finite(x, "x", min_len=10)
    n = len(xa)
    dur = float(n) / float(fs)
    if max_lag_s is not None:
        max_lag = min(n - 2, max(2, int(round(float(max_lag_s) * fs))))
    elif method == "yamamoto_log":
        max_lag = min(n - 2, int(round(25.0 * fs)))
    elif method == "yamamoto_linear":
        max_lag = min(n - 2, int(round(10.0 * fs)))
    else:
        max_lag = min(n - 2, max(2, int(round((dur / 3.0) * fs))))
    msd = _msd_fft_1d(xa, max_lag)
    res: dict[str, Any] = _sda_from_msd(msd, fs, dur, method=method, max_lag_s=max_lag_s, fit_mode=eff_fit_mode)
    if return_curve:
        res["lags_s"] = np.arange(1, len(msd), dtype=np.float64) / float(fs)
        res["msd"] = msd[1:]
    return res


def stabilogram_diffusion_2d(
    ml: ArrayLike,
    ap: ArrayLike,
    fs: float,
    *,
    method: Literal["quijoux_log", "yamamoto_linear", "yamamoto_log"] = "quijoux_log",
    max_lag_s: float | None = None,
    fit_mode: Literal["continuous", "chiari_independent"] | None = None,
    planar_convention: Literal["yamamoto_2d", "collins_4d"] = "yamamoto_2d",
    return_curve: bool = False,
) -> dict[str, Any]:
    """2D planar Stabilogram Diffusion Analysis using ``MSD_2D(dt) = MSD_ML(dt) + MSD_AP(dt)``.

    For ``yamamoto_linear``:
    * ``planar_convention="yamamoto_2d"`` (default): matches Yamamoto et al. (2015, Supporting
      Information pp. 14–15) verbatim, defining planar and axis-specific diffusion coefficients via
      ``<dCoP^2> = 2 D dt`` (``D = slope / 2``).
    * ``planar_convention="collins_4d"``: uses Collins & De Luca's (1993) isotropic per-coordinate
      planar relation ``<dr^2> = 4 D dt`` (``D = slope / 4``).

    Both log-log slopes (``slope_s``, ``slope_l``; Yamamoto #55–56, #59–60, #63–64) and Hurst
    exponents (``Hs = slope_s / 2``, ``Hl = slope_l / 2``) are returned explicitly. For log-log
    methods (``quijoux_log``, ``yamamoto_log``), ``Ds``/``Dl`` remain MSD power-law intercepts at
    ``dt = 1 s``.
    """
    if fs <= 0:
        raise ValueError(f"fs must be > 0, got {fs}")
    eff_fit_mode: Literal["continuous", "chiari_independent"] = (
        ("chiari_independent" if method == "quijoux_log" else "continuous") if fit_mode is None else fit_mode
    )
    ml_arr, ap_arr = _as_2d_pair(ml, ap, min_len=10)
    n = len(ap_arr)
    dur = float(n) / float(fs)
    if max_lag_s is not None:
        max_lag = min(n - 2, max(2, int(round(float(max_lag_s) * fs))))
    elif method == "yamamoto_log":
        max_lag = min(n - 2, int(round(25.0 * fs)))
    elif method == "yamamoto_linear":
        max_lag = min(n - 2, int(round(10.0 * fs)))
    else:
        max_lag = min(n - 2, max(2, int(round((dur / 3.0) * fs))))
    msd_2d = _msd_fft_1d(ml_arr, max_lag) + _msd_fft_1d(ap_arr, max_lag)
    res: dict[str, Any] = _sda_from_msd(
        msd_2d,
        fs,
        dur,
        method=method,
        max_lag_s=max_lag_s,
        fit_mode=eff_fit_mode,
        dims=2,
        planar_convention=planar_convention,
    )
    if return_curve:
        res["lags_s"] = np.arange(1, len(msd_2d), dtype=np.float64) / float(fs)
        res["msd"] = msd_2d[1:]
    return res


def detrended_fluctuation_analysis(
    x: ArrayLike,
    *,
    min_box: int = 16,
    max_box: int | None = None,
    order: int = 1,
    n_scales: int = 24,
) -> dict[str, float]:
    """Detrended Fluctuation Analysis (Peng et al., 1994; Duarte & Sternad, 2008)."""
    xa = _as_1d_finite(x, "x", min_len=32)
    n = len(xa)
    hi = int(max_box) if max_box is not None else (n // 4)
    lo = max(int(min_box), order + 2)
    if hi <= lo:
        return {"alpha": float("nan"), "r2": float("nan"), "n_scales": 0.0}

    y = np.cumsum(xa - float(np.mean(xa)))
    boxes = np.unique(np.round(np.geomspace(lo, hi, n_scales)).astype(np.int64))
    valid_s: list[float] = []
    valid_f: list[float] = []

    for s in boxes:
        n_seg = n // int(s)
        if n_seg < 2:
            continue
        segs = np.vstack(
            [
                y[: n_seg * int(s)].reshape(n_seg, int(s)),
                y[n - n_seg * int(s) :].reshape(n_seg, int(s)),
            ]
        )
        t_box = np.arange(int(s), dtype=np.float64)
        if order == 1:
            tc = t_box - float(np.mean(t_box))
            slopes = (segs @ tc) / float(np.dot(tc, tc))
            trends = np.mean(segs, axis=1)[:, None] + slopes[:, None] * tc[None, :]
            resid = segs - trends
        else:
            V = np.vander(t_box, N=order + 1, increasing=True)
            Q, _ = np.linalg.qr(V)
            resid = segs - (segs @ Q) @ Q.T
        f_val = float(np.sqrt(np.mean(resid * resid)))
        if f_val > 0.0 and math.isfinite(f_val):
            valid_s.append(float(s))
            valid_f.append(f_val)

    if len(valid_s) < 4:
        return {"alpha": float("nan"), "r2": float("nan"), "n_scales": float(len(valid_s))}
    lx = np.log10(np.asarray(valid_s, dtype=np.float64))
    ly = np.log10(np.asarray(valid_f, dtype=np.float64))
    alpha, intercept = np.polyfit(lx, ly, 1)
    ss_res = float(np.sum((ly - (alpha * lx + intercept)) ** 2))
    ss_tot = float(np.sum((ly - float(np.mean(ly))) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")
    return {"alpha": float(alpha), "r2": float(r2), "n_scales": float(len(valid_s))}


def sample_entropy(
    x: ArrayLike,
    *,
    m: int = 2,
    r: float = 0.2,
    r_abs: float | None = None,
) -> float:
    """Sample Entropy ``SampEn(m, r)`` (Richman & Moorman, 2000) accelerated via ``cKDTree``."""
    if m < 1:
        raise ValueError(f"m must be >= 1, got {m}")
    xa = _as_1d_finite(x, "x", min_len=m + 3)
    n = len(xa)
    if r_abs is not None:
        tol = float(r_abs)
    else:
        sd = float(np.std(xa, ddof=1))
        if sd <= 0.0:
            return float("nan")
        tol = float(r) * sd
    if tol <= 0.0:
        return float("nan")

    n_tpl = n - m
    w_m1 = np.lib.stride_tricks.sliding_window_view(xa, m + 1)
    w_m = w_m1[:, :m]
    tree_m = spatial.cKDTree(w_m)
    tree_m1 = spatial.cKDTree(w_m1)
    b_pairs = int(tree_m.count_neighbors(tree_m, tol, p=np.inf)) - n_tpl
    a_pairs = int(tree_m1.count_neighbors(tree_m1, tol, p=np.inf)) - n_tpl
    if b_pairs <= 0 or a_pairs <= 0:
        return float("nan")
    return float(-math.log(float(a_pairs) / float(b_pairs)))


def multiscale_entropy(
    x: ArrayLike,
    *,
    m: int = 2,
    r: float = 0.2,
    max_scale: int = 10,
) -> dict[str, Any]:
    """Costa et al. (2002) Multiscale Entropy (MSE) using fixed scale-1 tolerance ``r * sd(x)``."""
    if max_scale < 1:
        raise ValueError(f"max_scale must be >= 1, got {max_scale}")
    xa = _as_1d_finite(x, "x", min_len=m + 3)
    tol = float(r) * float(np.std(xa, ddof=1))
    scales = list(range(1, int(max_scale) + 1))
    entropies: list[float] = []
    for tau in scales:
        n_coarse = len(xa) // tau
        if n_coarse < m + 3 or tol <= 0.0:
            entropies.append(float("nan"))
            continue
        x_tau = xa[: n_coarse * tau].reshape(n_coarse, tau).mean(axis=1)
        entropies.append(sample_entropy(x_tau, m=m, r_abs=tol))
    ci = float(sum(entropies)) if all(math.isfinite(e) for e in entropies) else float("nan")
    return {"scales": scales, "entropies": entropies, "complexity_index": ci}


# ---------------------------------------------------------------------------
# Complete Machine-Readable FEATURE_METADATA Catalog
# ---------------------------------------------------------------------------


def _meta(
    unit: str,
    length_power: int,
    *,
    duration_sensitive: bool = False,
    fs_sensitive: bool = False,
    min_duration_s: float = 20.0,
    log_recommended: bool = False,
    reference: str = "Prieto et al. (1996)",
    angle_convention: str | None = None,
    log10_length_power: int = 0,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "unit": unit,
        "length_power": length_power,
        "duration_sensitive": duration_sensitive,
        "fs_sensitive": fs_sensitive,
        "min_duration_s": min_duration_s,
        "log_recommended": log_recommended,
        "reference": reference,
    }
    if angle_convention is not None:
        d["angle_convention"] = angle_convention
    if log10_length_power != 0:
        d["log10_length_power"] = log10_length_power
    return d


def _build_feature_metadata() -> dict[str, dict[str, Any]]:
    """Build a complete registry covering 100% of every feature key emitted by all presets."""
    reg: dict[str, dict[str, Any]] = {}

    # 1D & 2D positional / dynamic / velocity metrics
    for ax in ("ap", "ml", "rd"):
        reg[f"cop_sd_{ax}"] = _meta("mm", 1, duration_sensitive=True, log_recommended=True)
        reg[f"cop_rms_{ax}"] = _meta("mm", 1, duration_sensitive=True, log_recommended=True)
        reg[f"cop_mean_dist_{ax}"] = _meta("mm", 1, duration_sensitive=True, log_recommended=True)
    for ax in ("ap", "ml", "2d"):
        reg[f"cop_range_{ax}"] = _meta("mm", 1, duration_sensitive=True, log_recommended=True)
        reg[f"cop_max_excursion_{ax}"] = _meta("mm", 1, duration_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
        reg[f"cop_path_length_{ax}"] = _meta("mm", 1, duration_sensitive=True, fs_sensitive=True, log_recommended=True)
        reg[f"cop_mean_vel_{ax}"] = _meta("mm/s", 1, fs_sensitive=True, log_recommended=True)
        reg[f"cop_vel_sd_{ax}"] = _meta("mm/s", 1, fs_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
        reg[f"cop_phase_plane_{ax}"] = _meta("mm_equiv", 1, fs_sensitive=True, log_recommended=True, reference="Riley et al. (1995)")
        reg[f"cop_mfreq_{ax}"] = _meta("Hz", 0, fs_sensitive=True, log_recommended=True)

    # Raw means & planar geometric metrics
    for ax in ("ap", "ml"):
        reg[f"cop_raw_cop_mean_{ax}"] = _meta("mm", 1, log_recommended=False, reference="Yamamoto et al. (2015)")
        reg[f"cop_mean_crossings_{ax}"] = _meta("count", 0, duration_sensitive=True, log_recommended=False, reference="Yamamoto et al. (2015)")
        reg[f"cop_vel_zero_crossings_{ax}"] = _meta("count", 0, duration_sensitive=True, fs_sensitive=True, log_recommended=False, reference="Quijoux et al. (2021)")
        reg[f"cop_vel_zero_crossings_2_5hz_{ax}"] = _meta("count", 0, duration_sensitive=True, fs_sensitive=True, log_recommended=False, reference="Yamamoto et al. (2015)")
        reg[f"cop_vel_gamma_log_alpha_{ax}"] = _meta("log10_dimensionless", 0, fs_sensitive=True, log_recommended=False, reference="Yamamoto et al. (2015)")
        reg[f"cop_vel_gamma_beta_{ax}"] = _meta("s", 0, fs_sensitive=True, log_recommended=True, reference="Yamamoto et al. (2015)")
        for pk in ("pos_peak_mean", "pos_peak_sd", "neg_peak_mean", "neg_peak_sd", "all_peak_mean"):
            reg[f"cop_vel_{pk}_{ax}"] = _meta("mm/s", 1, fs_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")

    reg["cop_range_ratio"] = _meta("dimensionless", 0, log_recommended=True, reference="Quijoux et al. (2021)")
    reg["cop_planar_deviation"] = _meta("mm", 1, duration_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
    reg["cop_coef_sway_direction"] = _meta("dimensionless", 0, log_recommended=False, reference="Quijoux et al. (2021)")
    reg["cop_ellipse_area_95"] = _meta("mm^2", 2, duration_sensitive=True, log_recommended=True, reference="Duarte (2014)")
    reg["cop_ellipse_major_95"] = _meta("mm", 1, duration_sensitive=True, log_recommended=True, reference="Duarte (2014)")
    reg["cop_ellipse_minor_95"] = _meta("mm", 1, duration_sensitive=True, log_recommended=True, reference="Duarte (2014)")
    reg["cop_ellipse_angle_deg"] = _meta(
        "deg", 0, log_recommended=False, reference="Duarte (2014)", angle_convention="signed_axial"
    )
    reg["cop_ellipse_angle_abs_deg"] = _meta(
        "deg",
        0,
        log_recommended=False,
        reference="Quijoux et al. (2021) [from AP axis]; Yamamoto et al. (2015) [from ML axis]",
        angle_convention="absolute_0_90 (preset-specific reference axis: quijoux21=AP, yamamoto15=ML)",
    )
    reg["cop_ellipse_flattening"] = _meta("dimensionless", 0, log_recommended=False, reference="Yamamoto et al. (2015)")
    reg["cop_sway_area_rate"] = _meta("mm^2/s", 2, duration_sensitive=True, log_recommended=True)
    reg["cop_length_over_area"] = _meta("1/mm", -1, duration_sensitive=True, fs_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
    reg["cop_fractal_dim_pd"] = _meta("dimensionless", 0, duration_sensitive=True, fs_sensitive=True, log_recommended=False)
    reg["cop_fractal_dim_ce"] = _meta("dimensionless", 0, duration_sensitive=True, fs_sensitive=True, log_recommended=False, reference="Quijoux et al. (2021)")
    reg["cop_fractal_dim_cc"] = _meta("dimensionless", 0, duration_sensitive=True, fs_sensitive=True, log_recommended=False)

    # Sway Density Curve (single & multi-radius Yamamoto)
    for k, u, lp, lr in (
        ("cop_sdc_mt", "s", 0, True),
        ("cop_sdc_mp", "s", 0, True),
        ("cop_sdc_md", "mm", 1, True),
        ("cop_sdc_mt3", "s", 0, True),
        ("cop_sdc_mp3", "s", 0, True),
        ("cop_sdc_md3", "mm", 1, True),
        ("cop_sdc_mean_mt", "s", 0, True),
        ("cop_sdc_mean_md", "mm", 1, True),
        ("cop_sdc_log_slope_mp", "log10(s/mm)", 0, False),
    ):
        reg[k] = _meta(
            u,
            lp,
            log_recommended=lr,
            reference="Baratto et al. (2002)",
            log10_length_power=-1 if k == "cop_sdc_log_slope_mp" else 0,
        )

    # Spectral metrics (AP, ML, 2D)
    for ax in ("ap", "ml", "2d"):
        reg[f"cop_f_mean_{ax}"] = _meta("Hz", 0, log_recommended=True)
        reg[f"cop_f_median_{ax}"] = _meta("Hz", 0, log_recommended=True)
        reg[f"cop_f_mode_{ax}"] = _meta("Hz", 0, log_recommended=True, reference="Quijoux et al. (2021)")
        reg[f"cop_f_centroid_{ax}"] = _meta("Hz", 0, log_recommended=True)
        reg[f"cop_freq_dispersion_{ax}"] = _meta("dimensionless", 0, log_recommended=False)
        reg[f"cop_f50_{ax}"] = _meta("Hz", 0, log_recommended=True)
        reg[f"cop_f80_{ax}"] = _meta("Hz", 0, log_recommended=True, reference="Quijoux et al. (2021)")
        reg[f"cop_f95_{ax}"] = _meta("Hz", 0, log_recommended=True)
        reg[f"cop_total_power_{ax}"] = _meta("mm^2", 2, duration_sensitive=True, log_recommended=True)
        reg[f"cop_energy_le_0_5_{ax}"] = _meta("mm^2", 2, duration_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
        reg[f"cop_energy_0_5_2_{ax}"] = _meta("mm^2", 2, duration_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
        reg[f"cop_energy_gt_2_{ax}"] = _meta("mm^2", 2, duration_sensitive=True, fs_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
        # Audit #9: Distinct keys & units (mm^2/Hz) for FFT-grid-dependent density_sum compatibility mode
        reg[f"cop_total_power_density_sum_{ax}"] = _meta("mm^2/Hz", 2, duration_sensitive=True, fs_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
        reg[f"cop_energy_le_0_5_density_sum_{ax}"] = _meta("mm^2/Hz", 2, duration_sensitive=True, fs_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
        reg[f"cop_energy_0_5_2_density_sum_{ax}"] = _meta("mm^2/Hz", 2, duration_sensitive=True, fs_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
        reg[f"cop_energy_gt_2_density_sum_{ax}"] = _meta("mm^2/Hz", 2, duration_sensitive=True, fs_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
        reg[f"cop_psd_df_hz_{ax}"] = _meta("Hz", 0, duration_sensitive=False, fs_sensitive=True, log_recommended=False, reference="Quijoux et al. (2021)")
        reg[f"cop_psd_nfft_{ax}"] = _meta("samples", 0, duration_sensitive=False, fs_sensitive=True, log_recommended=False, reference="Quijoux et al. (2021)")
        reg[f"cop_freq_quotient_{ax}"] = _meta("dimensionless", 0, fs_sensitive=True, log_recommended=True, reference="Quijoux et al. (2021)")
    for ax in ("ap", "ml"):
        reg[f"cop_psd_slope_low_{ax}"] = _meta("dimensionless", 0, min_duration_s=25.0, log_recommended=False, reference="Yamamoto et al. (2015)")
        reg[f"cop_psd_slope_high_{ax}"] = _meta("dimensionless", 0, min_duration_s=25.0, log_recommended=False, reference="Yamamoto et al. (2015)")
        reg[f"cop_psd_critical_freq_{ax}"] = _meta("Hz", 0, min_duration_s=25.0, log_recommended=True, reference="Yamamoto et al. (2015)")

    # SDA (quijoux_log, yamamoto_linear, yamamoto_log) across AP, ML, 2D
    for tag, min_d, d_unit, ref in (
        ("sda", 10.0, "mm^2", "Quijoux et al. (2021)"),
        ("sda_lin", 30.0, "mm^2/s", "Yamamoto et al. (2015)"),
        ("sda_log", 50.0, "mm^2", "Yamamoto et al. (2015)"),
    ):
        for ax in ("ap", "ml", "2d"):
            reg[f"cop_{tag}_ds_{ax}"] = _meta(d_unit, 2, duration_sensitive=True, min_duration_s=min_d, log_recommended=True, reference=ref)
            reg[f"cop_{tag}_dl_{ax}"] = _meta(d_unit, 2, duration_sensitive=True, min_duration_s=min_d, log_recommended=True, reference=ref)
            reg[f"cop_{tag}_hs_{ax}"] = _meta("dimensionless", 0, duration_sensitive=True, min_duration_s=min_d, log_recommended=False, reference=ref)
            reg[f"cop_{tag}_hl_{ax}"] = _meta("dimensionless", 0, duration_sensitive=True, min_duration_s=min_d, log_recommended=False, reference=ref)
            reg[f"cop_{tag}_slope_s_{ax}"] = _meta("dimensionless", 0, duration_sensitive=True, min_duration_s=min_d, log_recommended=False, reference=ref)
            reg[f"cop_{tag}_slope_l_{ax}"] = _meta("dimensionless", 0, duration_sensitive=True, min_duration_s=min_d, log_recommended=False, reference=ref)
            reg[f"cop_{tag}_tc_{ax}"] = _meta("s", 0, duration_sensitive=True, min_duration_s=min_d, log_recommended=True, reference=ref)
            reg[f"cop_{tag}_msd_c_{ax}"] = _meta("mm^2", 2, duration_sensitive=True, min_duration_s=min_d, log_recommended=True, reference=ref)

    # Nonlinear metrics across AP, ML (B-5: sample-count scales in DFA/SampEn/MSE are fs-sensitive)
    for ax in ("ap", "ml"):
        reg[f"cop_dfa_alpha_{ax}"] = _meta("dimensionless", 0, duration_sensitive=True, fs_sensitive=True, min_duration_s=20.0, log_recommended=False, reference="Duarte & Sternad (2008)")
        reg[f"cop_dfa_r2_{ax}"] = _meta("dimensionless", 0, fs_sensitive=True, log_recommended=False, reference="Duarte & Sternad (2008)")
        reg[f"cop_sampen_{ax}"] = _meta("dimensionless", 0, fs_sensitive=True, log_recommended=False, reference="Richman & Moorman (2000)")
        reg[f"cop_mse_ci_{ax}"] = _meta("dimensionless", 0, fs_sensitive=True, log_recommended=False, reference="Costa et al. (2002)")

    # Additional harmonized CoM & GRF summary columns
    reg["com_sd_v"] = _meta("mm", 1, log_recommended=True)
    for gcol in ("grf_v_mean", "grf_v_sd", "grf_ml_sd", "grf_ap_sd"):
        reg[gcol] = _meta("N", 0, log_recommended=False)

    return reg


FEATURE_METADATA: dict[str, dict[str, Any]] = _build_feature_metadata()


_DERIVED_FEATURE_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("_surface_ratio", "dimensionless"),
    ("_romberg", "dimensionless"),
    ("_norm_h2", "dimensionless"),
    ("_norm_h", "dimensionless"),
    ("_pct_bw", "%BW"),
    ("_log10", "log10"),
    ("_log", "ln"),
)


def _lookup_base_feature_metadata(base: str) -> dict[str, Any] | None:
    if base in FEATURE_METADATA:
        return FEATURE_METADATA[base]
    for prefix in ("com_", "cogv_"):
        if base.startswith(prefix):
            mapped = "cop_" + base[len(prefix) :]
            if mapped in FEATURE_METADATA:
                return FEATURE_METADATA[mapped]
    return None


def get_feature_metadata(key: str) -> dict[str, Any] | None:
    """Look up ``FEATURE_METADATA`` stripping optional preset namespaces, modality prefixes, and derived suffixes."""
    if key in FEATURE_METADATA:
        return FEATURE_METADATA[key]
    ns, base = (key.split("__", 1)[0], key.split("__", 1)[1]) if "__" in key else (None, key)
    hit = _lookup_base_feature_metadata(base)
    if hit is not None:
        if ns in ("quijoux21", "yamamoto15") and base.endswith("ellipse_angle_deg"):
            return {**hit, "angle_convention": "absolute_0_90"}
        return hit
    for suffix, kind in _DERIVED_FEATURE_SUFFIXES:
        if base.endswith(suffix):
            stem = base[: -len(suffix)]
            stem_meta = _lookup_base_feature_metadata(stem)
            if stem_meta is not None:
                base_unit = str(stem_meta.get("unit", ""))
                extra_meta: dict[str, Any] = {}
                if kind == "log10":
                    unit = f"log10({base_unit})" if base_unit else "log10"
                    extra_meta["log_base"] = "10"
                elif kind == "ln":
                    unit = f"ln({base_unit})" if base_unit else "ln"
                    extra_meta["log_base"] = "e"
                elif suffix == "_norm_h":
                    # Audit #12: dividing length/time (mm/s) by height (m) leaves inverse time (1/s), not dimensionless
                    if base_unit == "mm":
                        unit = "dimensionless"
                    elif base_unit == "mm/s":
                        unit = "1/s"
                    else:
                        unit = f"({base_unit})/m" if base_unit else "1/m"
                elif suffix == "_norm_h2":
                    if base_unit == "mm^2":
                        unit = "dimensionless"
                    elif base_unit == "mm^2/s":
                        unit = "1/s"
                    elif base_unit == "mm^2/Hz":
                        unit = "s"
                    else:
                        unit = f"({base_unit})/m^2" if base_unit else "1/m^2"
                else:
                    unit = kind
                return {
                    **stem_meta,
                    **extra_meta,
                    "unit": unit,
                    "length_power": 0,
                    "log10_length_power": 0,
                    "log_recommended": False,
                    "derived": True,
                    "derived_transform": suffix.lstrip("_"),
                    "base_feature": stem,
                }
    return None


def is_signed_axial_angle(col: str, *, preset: str | None = None) -> bool:
    """Return True strictly for signed axial orientation columns (e.g. ``cop_ellipse_angle_deg``), never absolute ``[0, 90]`` angles."""
    if preset in ("quijoux21", "yamamoto15"):
        return False
    meta = get_feature_metadata(col)
    if meta is not None:
        return meta.get("angle_convention") == "signed_axial"
    return col.endswith("ellipse_angle_deg") and not col.startswith(("quijoux21__", "yamamoto15__"))


# ---------------------------------------------------------------------------
# Cross-Trial Paired Sensory Ratios, Anthropometric Normalization & Units
# ---------------------------------------------------------------------------


def _paired_condition_ratio(
    df: pl.DataFrame,
    *,
    factor_col: str,
    num_val: str,
    den_val: str,
    feature_cols: Sequence[str] | None,
    agg: Literal["median", "mean"],
    by: Sequence[str] | None,
    default_by: Sequence[str],
    suffix: str,
) -> pl.DataFrame:
    if factor_col not in df.columns:
        raise ValueError(f"DataFrame requires {factor_col!r} column.")
    cols = set(df.columns)
    parts = [pl.col(c).cast(pl.Utf8) for c in ("overlap_group_id", "person_key", "subject_id") if c in cols]
    if not parts:
        raise ValueError("DataFrame requires 'subject_id' or 'person_key'.")
    person_expr = parts[0].alias("person_key") if len(parts) == 1 else pl.coalesce(parts).alias("person_key")
    work = df.filter(pl.col(factor_col).is_in([num_val, den_val])).with_columns(person_expr)
    n_null_person = int(work.select(pl.col("person_key").is_null().sum()).item())
    if n_null_person > 0:
        raise ValueError(
            f"Found {n_null_person} row(s) with missing/null person_key/subject_id; "
            f"cannot pair anonymous rows across {factor_col!r}."
        )

    if by is not None:
        missing_by = [c for c in by if c != factor_col and c != "person_key" and c not in work.columns]
        if missing_by:
            raise ValueError(
                f"Grouping column(s) {missing_by} not found in DataFrame. "
                "Attach integrated covariates first (e.g. attach_integrated_covariates()) or adjust `by=`."
            )
        key_cols = ["person_key"] + [c for c in by if c != factor_col and c != "person_key"]
    else:
        if "dataset" in work.columns and "medication_state" not in work.columns:
            ds_present = set(work.select("dataset").drop_nulls().unique().to_series().to_list())
            if "boari21" in ds_present:
                warnings.warn(
                    "Paired ratio includes 'boari21' without 'medication_state'; ON and OFF medication trials "
                    "will be collapsed per subject. Attach 'medication_state' via "
                    "attach_integrated_covariates(df, covariates=('medication_state',)) "
                    "to stratify by medication state.",
                    UserWarning,
                    stacklevel=3,
                )
        key_cols = ["person_key"] + [c for c in default_by if c in work.columns and c != factor_col and c != "person_key"]

    if feature_cols is None:
        # Restrict defaults strictly to positive ratio-valid metrics in FEATURE_METADATA (never angles/slopes/correlations!)
        fcols = [
            c
            for c, dt in zip(work.columns, work.dtypes, strict=True)
            if dt in (pl.Float32, pl.Float64) and (get_feature_metadata(c) or {}).get("log_recommended", False)
        ]
    else:
        fcols = list(feature_cols)

    # S-3: Warn when numerator and denominator cells pool multiple condition_raw tasks within the same stratum
    if "condition_raw" in work.columns and "condition_raw" not in key_cols:
        stratum_cols = [c for c in key_cols if c != "person_key"]
        sel_cols = [*stratum_cols, "condition_raw"]
        num_conds = work.filter(pl.col(factor_col) == num_val).select(sel_cols).drop_nulls(subset=["condition_raw"]).unique()
        den_conds = work.filter(pl.col(factor_col) == den_val).select(sel_cols).drop_nulls(subset=["condition_raw"]).unique()
        mixed_strata: list[str] = []
        if stratum_cols:
            num_by_s: dict[tuple[object, ...], set[str]] = {}
            for row in num_conds.iter_rows():
                num_by_s.setdefault(row[:-1], set()).add(str(row[-1]))
            den_by_s: dict[tuple[object, ...], set[str]] = {}
            for row in den_conds.iter_rows():
                den_by_s.setdefault(row[:-1], set()).add(str(row[-1]))
            for sk in sorted(set(num_by_s) & set(den_by_s), key=lambda x: tuple(str(v) for v in x)):
                if len(num_by_s[sk]) > 1 or len(den_by_s[sk]) > 1:
                    mixed_strata.append(str(sk[0]) if len(sk) == 1 else str(sk))
        elif num_conds.height > 1 or den_conds.height > 1:
            mixed_strata.append("<pooled>")
        if mixed_strata:
            warnings.warn(
                f"Paired ratio ({num_val}/{den_val}) pools multiple 'condition_raw' tasks within {sorted(set(mixed_strata))}; "
                "pre-filter to matched tasks or pass by=(..., 'condition_raw') to avoid mixing distinct protocols (S-3).",
                UserWarning,
                stacklevel=3,
            )

    # S-6: Convert IEEE NaN to null before median/mean so NaNs never bias medians or null out means
    agg_exprs = [
        pl.col(c).fill_nan(None).median().alias(c) if agg == "median" else pl.col(c).fill_nan(None).mean().alias(c)
        for c in fcols
    ]
    num_df = work.filter(pl.col(factor_col) == num_val).group_by(key_cols).agg(agg_exprs)
    den_df = work.filter(pl.col(factor_col) == den_val).group_by(key_cols).agg(agg_exprs)
    # Null-equal join ensures structural NULL strata (e.g. medication_state on non-boari21 rows) pair cleanly
    # across Polars 1.20+ (join_nulls) and Polars 1.24+/2.x (nulls_equal).
    join_params = inspect.signature(num_df.join).parameters
    if "nulls_equal" in join_params:
        joined = num_df.join(den_df, on=key_cols, how="inner", suffix="_den", nulls_equal=True)
    elif "join_nulls" in join_params:
        joined = num_df.join(den_df, on=key_cols, how="inner", suffix="_den", join_nulls=True)
    else:
        # Portable fallback: join on explicit (value, is_null) sentinel columns
        _null_cols = [c for c in key_cols if num_df[c].null_count() > 0 or den_df[c].null_count() > 0]
        if _null_cols:
            num_k = num_df.with_columns(
                [pl.col(c).is_null().alias(f"__isnull_{c}") for c in _null_cols]
                + [pl.col(c).cast(pl.Utf8).fill_null("__IHDS_NULL__").alias(f"__k_{c}") for c in _null_cols]
            )
            den_k = den_df.with_columns(
                [pl.col(c).is_null().alias(f"__isnull_{c}") for c in _null_cols]
                + [pl.col(c).cast(pl.Utf8).fill_null("__IHDS_NULL__").alias(f"__k_{c}") for c in _null_cols]
            )
            on_k = [c for c in key_cols if c not in _null_cols] + [
                x for c in _null_cols for x in (f"__isnull_{c}", f"__k_{c}")
            ]
            joined = num_k.join(den_k.drop(_null_cols), on=on_k, how="inner", suffix="_den").drop(
                [x for c in _null_cols for x in (f"__isnull_{c}", f"__k_{c}")]
            )
        else:
            joined = num_df.join(den_df, on=key_cols, how="inner", suffix="_den")

    ratio_exprs: list[pl.Expr] = []
    for c in fcols:
        num_c = pl.col(c)
        den_c = pl.col(f"{c}_den")
        ratio_exprs.append(
            pl.when(den_c.is_not_null() & den_c.is_finite() & (den_c > 0.0) & num_c.is_not_null() & num_c.is_finite())
            .then(num_c / den_c)
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias(f"{c}_{suffix}")
        )
    return joined.select([*key_cols, *ratio_exprs])


def romberg_quotient(
    df: pl.DataFrame,
    *,
    feature_cols: Sequence[str] | None = None,
    agg: Literal["median", "mean"] = "median",
    by: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Compute paired within-subject Romberg quotient (``closed / open``) holding surface/strata fixed."""
    return _paired_condition_ratio(
        df,
        factor_col="vision",
        num_val="closed",
        den_val="open",
        feature_cols=feature_cols,
        agg=agg,
        by=by,
        default_by=("dataset", "surface", "medication_state"),
        suffix="romberg",
    )


def surface_ratio(
    df: pl.DataFrame,
    *,
    feature_cols: Sequence[str] | None = None,
    agg: Literal["median", "mean"] = "median",
    by: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Compute paired within-subject surface ratio (``foam / rigid``) holding vision/strata fixed."""
    return _paired_condition_ratio(
        df,
        factor_col="surface",
        num_val="foam",
        den_val="rigid",
        feature_cols=feature_cols,
        agg=agg,
        by=by,
        default_by=("dataset", "vision", "medication_state"),
        suffix="surface_ratio",
    )


def anthropometric_normalize(
    df: pl.DataFrame,
    *,
    height_col: str = "height_m",
    mass_col: str = "mass_kg",
    mass_fallback_grf_v: bool = True,
    g: float = 9.80665,
) -> pl.DataFrame:
    """Normalize COP metrics by stature (``height_m * 1000`` mm) and GRF metrics by body weight (``%BW``)."""
    exprs: list[pl.Expr] = []
    if height_col in df.columns:
        h_mm = pl.col(height_col) * 1000.0
        for col in df.columns:
            meta = get_feature_metadata(col)
            if meta is None:
                continue
            lp = int(meta.get("length_power", 0))
            if lp == 1:
                exprs.append(
                    pl.when(h_mm.is_not_null() & h_mm.is_finite() & (h_mm > 0.0))
                    .then(pl.col(col) / h_mm)
                    .otherwise(pl.lit(None, dtype=pl.Float64))
                    .alias(f"{col}_norm_h")
                )
            elif lp == 2:
                exprs.append(
                    pl.when(h_mm.is_not_null() & h_mm.is_finite() & (h_mm > 0.0))
                    .then(pl.col(col) / (h_mm * h_mm))
                    .otherwise(pl.lit(None, dtype=pl.Float64))
                    .alias(f"{col}_norm_h2")
                )

    bw_expr: pl.Expr | None = None
    if mass_col in df.columns and mass_fallback_grf_v and "grf_v_mean" in df.columns:
        bw_expr = pl.coalesce([pl.col(mass_col) * float(g), pl.col("grf_v_mean")])
    elif mass_col in df.columns:
        bw_expr = pl.col(mass_col) * float(g)
    elif mass_fallback_grf_v and "grf_v_mean" in df.columns:
        bw_expr = pl.col("grf_v_mean")

    if bw_expr is not None:
        for col in ("grf_v_mean", "grf_v_sd", "grf_ml_sd", "grf_ap_sd"):
            if col in df.columns:
                exprs.append(
                    pl.when(bw_expr.is_not_null() & bw_expr.is_finite() & (bw_expr > 0.0))
                    .then(100.0 * pl.col(col) / bw_expr)
                    .otherwise(pl.lit(None, dtype=pl.Float64))
                    .alias(f"{col}_pct_bw")
                )
    return df.with_columns(exprs) if exprs else df


def log_transform_features(
    df: pl.DataFrame,
    *,
    cols: Sequence[str] | None = None,
    base: Literal["e", "10"] = "e",
    suffix: str | None = None,
) -> pl.DataFrame:
    """Safely log-transform strictly positive finite right-skewed sway features.

    When ``suffix`` is omitted, uses ``"_log"`` for natural log (``base="e"``) and
    ``"_log10"`` for base-10 log (``base="10"``) so column names and :func:`get_feature_metadata`
    base labels always agree (Audit #12).
    """
    if base not in ("e", "10"):
        raise ValueError(f"Unknown log base {base!r}; expected 'e' or '10'")
    resolved_suffix = ("_log" if base == "e" else "_log10") if suffix is None else suffix
    if (base == "10" and resolved_suffix == "_log") or (base == "e" and resolved_suffix == "_log10"):
        raise ValueError(
            f"Incompatible base={base!r} and suffix={resolved_suffix!r}: "
            f"use '_log10' for base='10' and '_log' for base='e' (or omit suffix)."
        )
    if cols is None:
        target_cols = [c for c in df.columns if (get_feature_metadata(c) or {}).get("log_recommended", False)]
    else:
        target_cols = [c for c in cols if c in df.columns]
    exprs: list[pl.Expr] = []
    for c in target_cols:
        fn = pl.col(c).log() if base == "e" else pl.col(c).log10()
        exprs.append(
            pl.when(pl.col(c).is_not_null() & pl.col(c).is_finite() & (pl.col(c) > 0.0))
            .then(fn)
            .otherwise(pl.lit(None, dtype=pl.Float64))
            .alias(f"{c}{resolved_suffix}")
        )
    return df.with_columns(exprs) if exprs else df


def convert_feature_units(
    features: Mapping[str, Any] | pl.DataFrame,
    *,
    to_length_unit: Literal["mm", "cm", "m"] = "cm",
) -> dict[str, Any] | pl.DataFrame:
    """Convert canonical ``mm``-based sway features to ``cm`` or ``m`` strictly via ``FEATURE_METADATA``.

    Never guesses physical dimensions from column substrings, so derived dimensionless ratios
    (``*_romberg``, ``*_norm_h``, ``*_log``, ``*_pct_bw``, ``grf_*``) are left completely untouched.
    """
    factors = {"mm": 1.0, "cm": 0.1, "m": 0.001}
    if to_length_unit not in factors:
        raise ValueError(f"Unknown to_length_unit {to_length_unit!r}; expected 'mm', 'cm', or 'm'")
    k = factors[to_length_unit]
    if k == 1.0:
        return dict(features) if isinstance(features, Mapping) else features.clone()

    log10_k = math.log10(k)
    skipped_log_cols: list[str] = []

    def _check_log_skip(name: str, meta: Mapping[str, Any] | None) -> None:
        if meta is not None and meta.get("log_base") in ("e", "10"):
            for sfx in ("_log10", "_log"):
                if name.endswith(sfx):
                    base_meta = get_feature_metadata(name[: -len(sfx)])
                    if base_meta is not None and int(base_meta.get("length_power", 0)) != 0:
                        skipped_log_cols.append(name)
                    break

    if isinstance(features, Mapping):
        out: dict[str, Any] = {}
        for key, val in features.items():
            meta = get_feature_metadata(key)
            _check_log_skip(key, meta)
            p = int(meta.get("length_power", 0)) if meta is not None else 0
            log10_p = int(meta.get("log10_length_power", 0)) if meta is not None else 0
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                if p != 0:
                    out[key] = float(val) * (k**p)
                elif log10_p != 0:
                    out[key] = float(val) + float(log10_p) * log10_k
                else:
                    out[key] = val
            else:
                out[key] = val
        if skipped_log_cols:
            warnings.warn(
                f"convert_feature_units(..., to_length_unit={to_length_unit!r}) left pre-logged column(s) "
                f"{skipped_log_cols} in their original mm-based log scale; call convert_feature_units() before "
                "log_transform_features() to obtain converted-unit logs.",
                UserWarning,
                stacklevel=2,
            )
        return out

    numeric_dtypes = (
        pl.Float32,
        pl.Float64,
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
    )
    exprs: list[pl.Expr] = []
    for col, dt in zip(features.columns, features.dtypes, strict=True):
        meta = get_feature_metadata(col)
        _check_log_skip(col, meta)
        p = int(meta.get("length_power", 0)) if meta is not None else 0
        log10_p = int(meta.get("log10_length_power", 0)) if meta is not None else 0
        if dt in numeric_dtypes:
            if p != 0:
                exprs.append((pl.col(col).cast(pl.Float64) * (k**p)).alias(col))
            elif log10_p != 0:
                exprs.append((pl.col(col).cast(pl.Float64) + float(log10_p) * log10_k).alias(col))
    if skipped_log_cols:
        warnings.warn(
            f"convert_feature_units(..., to_length_unit={to_length_unit!r}) left pre-logged column(s) "
            f"{skipped_log_cols} in their original mm-based log scale; call convert_feature_units() before "
            "log_transform_features() to obtain converted-unit logs.",
            UserWarning,
            stacklevel=2,
        )
    return features.with_columns(exprs) if exprs else features


# ---------------------------------------------------------------------------
# Paper & Contributor Presets
# ---------------------------------------------------------------------------


def _preset_prieto96(
    ml: np.ndarray | None,
    ap: np.ndarray,
    fs: float,
    prefix: str,
    *,
    duration_mode: Literal["n_over_fs", "n_minus_1_over_fs"] = "n_over_fs",
    welch_window_s: float = 10.0,
    prieto_band_strict: bool = False,
    band: tuple[float, float] | None = None,
) -> dict[str, float | None]:
    """Prieto et al. (1996)-inspired time, Welch-spectral, and hybrid sway metrics.

    Note on spectral estimator & frequency band (Audit #10): Prieto et al. (1996, pp. 959–960)
    used eight sinusoidal tapers over ``[0.15, 5.0] Hz``. By default (``prieto_band_strict=False``,
    ``band=None``), this preset uses Welch's method over all positive frequencies (``f > 0``) to
    preserve exact backward reproducibility with published v1.0.0 harmonized features. Pass
    ``prieto_band_strict=True`` (or an explicit ``band=(0.15, 5.0)``) to restrict the Welch
    spectrum to Prieto et al.'s ``0.15–5.0 Hz`` band.
    """
    eff_band: tuple[float, float] | None = (0.15, 5.0) if (prieto_band_strict and band is None) else band
    out = compute_planar_sway_features(
        ml, ap, fs, prefix=prefix, duration_mode=duration_mode, welch_window_s=welch_window_s, band=eff_band
    )
    out[f"{prefix}_mean_dist_ap"] = mean_distance(ap)
    out[f"{prefix}_max_excursion_ap"] = max_excursion(ap)
    mf = mean_frequency(ml, ap, fs, method="prieto96", duration_mode=duration_mode)
    out[f"{prefix}_mfreq_ap"] = mf["mfreq_ap"]
    out[f"{prefix}_mfreq_ml"] = mf["mfreq_ml"]
    out[f"{prefix}_mfreq_2d"] = mf["mfreq_2d"]
    sp_ap = spectral_summary(ap, fs, method="core", welch_window_s=welch_window_s, band=eff_band)
    out[f"{prefix}_f_centroid_ap"] = sp_ap["f_centroid"]
    out[f"{prefix}_freq_dispersion_ap"] = sp_ap["freq_dispersion"]
    if ml is not None:
        out[f"{prefix}_mean_dist_ml"] = mean_distance(ml)
        out[f"{prefix}_max_excursion_ml"] = max_excursion(ml)
        out[f"{prefix}_max_excursion_2d"] = max_excursion(ml, ap)
        out[f"{prefix}_range_2d"] = sway_range_2d(ml, ap)
        out[f"{prefix}_fractal_dim_pd"] = fractal_dimension(ml, ap, method="prieto_pd")
        out[f"{prefix}_fractal_dim_cc"] = fractal_dimension(ml, ap, method="prieto_cc")
        out[f"{prefix}_fractal_dim_ce"] = fractal_dimension(ml, ap, method="quijoux_ce", ellipse_method="f_dist")
        sp_ml = spectral_summary(ml, fs, method="core", welch_window_s=welch_window_s, band=eff_band)
        out[f"{prefix}_f_centroid_ml"] = sp_ml["f_centroid"]
        out[f"{prefix}_freq_dispersion_ml"] = sp_ml["freq_dispersion"]
    else:
        for k in (
            "mean_dist_ml",
            "max_excursion_ml",
            "max_excursion_2d",
            "range_2d",
            "fractal_dim_pd",
            "fractal_dim_cc",
            "fractal_dim_ce",
            "f_centroid_ml",
            "freq_dispersion_ml",
        ):
            out[f"{prefix}_{k}"] = None
    return out


def _preset_quijoux21(
    ml: np.ndarray | None,
    ap: np.ndarray,
    fs: float,
    prefix: str,
    *,
    psd_scaling: Literal["integrated", "density_sum"] = "integrated",
    nfft: int | None = None,
    mfreq_method: Literal["prieto96", "quijoux_table4"] = "prieto96",
    sdc_radius_mm: float = 3.0,
    sda_fit_mode: Literal["chiari_independent", "continuous"] = "chiari_independent",
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    out[f"{prefix}_mean_dist_ap"] = mean_distance(ap)
    out[f"{prefix}_rms_ap"] = rms_distance(ap)
    out[f"{prefix}_sd_ap"] = std_distance(ap)
    out[f"{prefix}_max_excursion_ap"] = max_excursion(ap)
    out[f"{prefix}_range_ap"] = sway_range(ap)
    out[f"{prefix}_path_length_ap"] = path_length(ap)
    out[f"{prefix}_mean_vel_ap"] = mean_velocity(ap, fs)
    out[f"{prefix}_vel_sd_ap"] = std_velocity(ap, fs, vel_method="savgol")
    out[f"{prefix}_phase_plane_ap"] = phase_plane_parameter(ap, fs, vel_method="savgol")
    out[f"{prefix}_vel_zero_crossings_ap"] = velocity_zero_crossings(ap, fs, vel_method="savgol")
    vp_ap = velocity_peaks(ap, fs, vel_method="savgol", peak_sign="magnitude", peak_mode="between_zero_crossings")
    out[f"{prefix}_vel_pos_peak_mean_ap"] = vp_ap["pos_peak_mean"]
    out[f"{prefix}_vel_pos_peak_sd_ap"] = vp_ap["pos_peak_sd"]
    out[f"{prefix}_vel_neg_peak_mean_ap"] = vp_ap["neg_peak_mean"]
    out[f"{prefix}_vel_neg_peak_sd_ap"] = vp_ap["neg_peak_sd"]
    out[f"{prefix}_vel_all_peak_mean_ap"] = vp_ap["all_peak_mean"]
    sp_ap = spectral_summary(ap, fs, method="quijoux21", psd_scaling=psd_scaling, nfft=nfft)
    for sk, sv in sp_ap.items():
        out[f"{prefix}_{sk}_ap"] = sv
    sda_ap = stabilogram_diffusion(ap, fs, method="quijoux_log", fit_mode=sda_fit_mode)
    for k in ("Ds", "Dl", "Hs", "Hl", "tc", "msd_c"):
        out[f"{prefix}_sda_{k.lower()}_ap"] = sda_ap[k]

    mf = mean_frequency(ml, ap, fs, method=mfreq_method)
    out[f"{prefix}_mfreq_ap"] = mf["mfreq_ap"]
    out[f"{prefix}_mfreq_ml"] = mf["mfreq_ml"]
    out[f"{prefix}_mfreq_2d"] = mf["mfreq_2d"]

    if ml is not None:
        out[f"{prefix}_mean_dist_ml"] = mean_distance(ml)
        out[f"{prefix}_mean_dist_rd"] = mean_distance(ml, ap)
        out[f"{prefix}_rms_ml"] = rms_distance(ml)
        out[f"{prefix}_rms_rd"] = rms_distance(ml, ap)
        out[f"{prefix}_sd_ml"] = std_distance(ml)
        out[f"{prefix}_sd_rd"] = std_distance(ml, ap)
        out[f"{prefix}_max_excursion_ml"] = max_excursion(ml)
        out[f"{prefix}_max_excursion_2d"] = max_excursion(ml, ap)
        out[f"{prefix}_range_ml"] = sway_range(ml)
        out[f"{prefix}_range_2d"] = sway_range_2d(ml, ap)
        out[f"{prefix}_range_ratio"] = range_ratio(ml, ap, orientation="ml_over_ap")
        out[f"{prefix}_planar_deviation"] = planar_deviation(ml, ap, ddof=0)
        out[f"{prefix}_coef_sway_direction"] = coef_sway_direction(ml, ap)
        ell = confidence_ellipse(ml, ap, level=0.95, method="f_dist", angle_mode="abs_principal_ap")
        out[f"{prefix}_ellipse_area_95"] = ell["area"]
        out[f"{prefix}_ellipse_major_95"] = ell["major"]
        out[f"{prefix}_ellipse_minor_95"] = ell["minor"]
        out[f"{prefix}_ellipse_angle_abs_deg"] = ell["angle_deg"]
        out[f"{prefix}_path_length_ml"] = path_length(ml)
        out[f"{prefix}_path_length_2d"] = path_length(ml, ap)
        out[f"{prefix}_mean_vel_ml"] = mean_velocity(ml, fs)
        out[f"{prefix}_mean_vel_2d"] = mean_velocity(ml, fs, ap)
        out[f"{prefix}_sway_area_rate"] = sway_area_rate(ml, ap, fs)
        out[f"{prefix}_length_over_area"] = length_over_area(ml, ap, ellipse_method="f_dist")
        out[f"{prefix}_vel_sd_ml"] = std_velocity(ml, fs, vel_method="savgol")
        out[f"{prefix}_vel_sd_2d"] = std_velocity(ml, fs, ap, vel_method="savgol")
        out[f"{prefix}_phase_plane_ml"] = phase_plane_parameter(ml, fs, vel_method="savgol")
        out[f"{prefix}_phase_plane_2d"] = phase_plane_parameter(ml, fs, ap, vel_method="savgol")
        out[f"{prefix}_fractal_dim_ce"] = fractal_dimension(ml, ap, method="quijoux_ce", ellipse_method="f_dist")
        out[f"{prefix}_fractal_dim_pd"] = fractal_dimension(ml, ap, method="prieto_pd")
        out[f"{prefix}_vel_zero_crossings_ml"] = velocity_zero_crossings(ml, fs, vel_method="savgol")
        vp_ml = velocity_peaks(ml, fs, vel_method="savgol", peak_sign="magnitude", peak_mode="between_zero_crossings")
        out[f"{prefix}_vel_pos_peak_mean_ml"] = vp_ml["pos_peak_mean"]
        out[f"{prefix}_vel_pos_peak_sd_ml"] = vp_ml["pos_peak_sd"]
        out[f"{prefix}_vel_neg_peak_mean_ml"] = vp_ml["neg_peak_mean"]
        out[f"{prefix}_vel_neg_peak_sd_ml"] = vp_ml["neg_peak_sd"]
        out[f"{prefix}_vel_all_peak_mean_ml"] = vp_ml["all_peak_mean"]
        sdc = sway_density_curve(ml, ap, fs, radius_mm=sdc_radius_mm, filter_mode="butter4_filtfilt", include_center=False)
        out[f"{prefix}_sdc_mt"] = sdc["mt"]
        out[f"{prefix}_sdc_mp"] = sdc["mp"]
        out[f"{prefix}_sdc_md"] = sdc["md"]
        sp_ml = spectral_summary(ml, fs, method="quijoux21", psd_scaling=psd_scaling, nfft=nfft)
        for sk, sv in sp_ml.items():
            out[f"{prefix}_{sk}_ml"] = sv
        sda_ml = stabilogram_diffusion(ml, fs, method="quijoux_log", fit_mode=sda_fit_mode)
        for k in ("Ds", "Dl", "Hs", "Hl", "tc", "msd_c"):
            out[f"{prefix}_sda_{k.lower()}_ml"] = sda_ml[k]
        sda_2d = stabilogram_diffusion_2d(ml, ap, fs, method="quijoux_log", fit_mode=sda_fit_mode)
        for k in ("Ds", "Dl", "Hs", "Hl", "tc", "msd_c"):
            out[f"{prefix}_sda_{k.lower()}_2d"] = sda_2d[k]
    else:
        for k in (
            "mean_dist_ml", "mean_dist_rd", "rms_ml", "rms_rd", "sd_ml", "sd_rd",
            "max_excursion_ml", "max_excursion_2d", "range_ml", "range_2d", "range_ratio",
            "planar_deviation", "coef_sway_direction", "ellipse_area_95", "ellipse_major_95",
            "ellipse_minor_95", "ellipse_angle_abs_deg", "path_length_ml", "path_length_2d",
            "mean_vel_ml", "mean_vel_2d", "sway_area_rate", "length_over_area",
            "vel_sd_ml", "vel_sd_2d", "phase_plane_ml", "phase_plane_2d",
            "fractal_dim_ce", "fractal_dim_pd", "vel_zero_crossings_ml",
            "vel_pos_peak_mean_ml", "vel_pos_peak_sd_ml", "vel_neg_peak_mean_ml",
            "vel_neg_peak_sd_ml", "vel_all_peak_mean_ml", "sdc_mt", "sdc_mp", "sdc_md",
            "sda_ds_ml", "sda_dl_ml", "sda_hs_ml", "sda_hl_ml", "sda_tc_ml", "sda_msd_c_ml",
            "sda_ds_2d", "sda_dl_2d", "sda_hs_2d", "sda_hl_2d", "sda_tc_2d", "sda_msd_c_2d",
        ):
            out[f"{prefix}_{k}"] = None
        for sk in sp_ap:
            out[f"{prefix}_{sk}_ml"] = None
    return out


# Yamamoto et al. (2015, Physiological Reports 3(3):e12329, Table 1) exact log10-transformed index set:
# #3 log-Area, #4 log-Axis1, #5 log-Axis2, #17 log-LNG, #18 log-LNG/Area, #30 log-Area-SW,
# #34/#37/#40 log-Power (2D/ML/AP), #67/#68/#69 log-RMS (2D/ML/AP), #70/#71/#72 log-MV (2D/ML/AP).
# Note: #19/#21 (vel_gamma_log_alpha_*) and #27 (sdc_log_slope_mp) are ALREADY base-10 log-transformed;
# all SDA indices (#43-#66: D-short, D-long, Critical-dt, Critical-D, Slope-short, Slope-long) are
# reported on natural scales in Table 1 and MUST remain untransformed (Audit #6).
_YAMAMOTO15_LOG10_SUFFIXES: frozenset[str] = frozenset(
    {
        "ellipse_area_95",
        "ellipse_major_95",
        "ellipse_minor_95",
        "path_length_2d",
        "length_over_area",
        "sway_area_rate",
        "total_power_2d",
        "total_power_ml",
        "total_power_ap",
        "rms_rd",
        "rms_ml",
        "rms_ap",
        "mean_vel_2d",
        "mean_vel_ml",
        "mean_vel_ap",
    }
)


def _preset_yamamoto15(
    ml: np.ndarray | None,
    ap: np.ndarray,
    fs: float,
    prefix: str,
    *,
    raw_cop_mean_ml: float | None = None,
    raw_cop_mean_ap: float | None = None,
    log_transform: bool = False,
) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        f"{prefix}_raw_cop_mean_ml": float(raw_cop_mean_ml) if raw_cop_mean_ml is not None else None,
        f"{prefix}_raw_cop_mean_ap": float(raw_cop_mean_ap) if raw_cop_mean_ap is not None else None,
    }
    out[f"{prefix}_rms_ap"] = rms_distance(ap)
    out[f"{prefix}_mean_dist_ap"] = mean_distance(ap)
    out[f"{prefix}_mean_crossings_ap"] = mean_crossings(ap)
    out[f"{prefix}_mean_vel_ap"] = mean_velocity(ap, fs)
    out[f"{prefix}_vel_zero_crossings_2_5hz_ap"] = velocity_zero_crossings(ap, fs, vel_method="central", lpf_hz=2.5)
    gam_ap = velocity_crossing_gamma_fit(ap, fs, vel_method="central", log_base="10")
    out[f"{prefix}_vel_gamma_log_alpha_ap"] = gam_ap["log_alpha"]
    out[f"{prefix}_vel_gamma_beta_ap"] = gam_ap["beta"]
    ds_ap = psd_dual_slope(ap, fs)
    out[f"{prefix}_psd_slope_low_ap"] = ds_ap["slope_low"]
    out[f"{prefix}_psd_slope_high_ap"] = ds_ap["slope_high"]
    out[f"{prefix}_psd_critical_freq_ap"] = ds_ap["critical_freq_hz"]
    sp_ap = spectral_summary(ap, fs, method="yamamoto15")
    out[f"{prefix}_total_power_ap"] = sp_ap["total_power"]
    out[f"{prefix}_f50_ap"] = sp_ap["f50"]
    out[f"{prefix}_f95_ap"] = sp_ap["f95"]
    for m_name, tag, keys in (
        ("yamamoto_linear", "sda_lin", ("Ds", "Dl", "Hs", "Hl", "tc", "msd_c")),
        ("yamamoto_log", "sda_log", ("Ds", "Dl", "Hs", "Hl", "slope_s", "slope_l", "tc", "msd_c")),
    ):
        s_ap = stabilogram_diffusion(ap, fs, method=m_name)  # type: ignore[arg-type]
        for k in keys:
            out[f"{prefix}_{tag}_{k.lower()}_ap"] = s_ap[k]

    mf = mean_frequency(ml, ap, fs, method="prieto96")
    out[f"{prefix}_mfreq_ap"] = mf["mfreq_ap"]
    out[f"{prefix}_mfreq_ml"] = mf["mfreq_ml"]
    out[f"{prefix}_mfreq_2d"] = mf["mfreq_2d"]

    if ml is not None:
        ell = confidence_ellipse(ml, ap, level=0.95, method="chi2", angle_mode="abs_ml")
        out[f"{prefix}_ellipse_area_95"] = ell["area"]
        out[f"{prefix}_ellipse_major_95"] = ell["major"]
        out[f"{prefix}_ellipse_minor_95"] = ell["minor"]
        out[f"{prefix}_ellipse_angle_abs_deg"] = ell["angle_deg"]
        out[f"{prefix}_ellipse_flattening"] = ell["flattening"]
        out[f"{prefix}_rms_ml"] = rms_distance(ml)
        out[f"{prefix}_rms_rd"] = rms_distance(ml, ap)
        out[f"{prefix}_mean_dist_ml"] = mean_distance(ml)
        out[f"{prefix}_mean_dist_rd"] = mean_distance(ml, ap)
        out[f"{prefix}_mean_crossings_ml"] = mean_crossings(ml)
        out[f"{prefix}_path_length_2d"] = path_length(ml, ap)
        out[f"{prefix}_length_over_area"] = length_over_area(ml, ap, ellipse_method="chi2")
        out[f"{prefix}_mean_vel_ml"] = mean_velocity(ml, fs)
        out[f"{prefix}_mean_vel_2d"] = mean_velocity(ml, fs, ap)
        out[f"{prefix}_sway_area_rate"] = sway_area_rate(ml, ap, fs)
        out[f"{prefix}_fractal_dim_pd"] = fractal_dimension(ml, ap, method="prieto_pd")
        out[f"{prefix}_vel_zero_crossings_2_5hz_ml"] = velocity_zero_crossings(ml, fs, vel_method="central", lpf_hz=2.5)
        gam_ml = velocity_crossing_gamma_fit(ml, fs, vel_method="central", log_base="10")
        out[f"{prefix}_vel_gamma_log_alpha_ml"] = gam_ml["log_alpha"]
        out[f"{prefix}_vel_gamma_beta_ml"] = gam_ml["beta"]
        sdc = sway_density_curve(
            ml, ap, fs, radius_mm=3.0, radii_mm=(2.0, 3.0, 4.0, 5.0), filter_mode="butter4_filtfilt", include_center=True, log_base="10"
        )
        out[f"{prefix}_sdc_mt3"] = sdc["mt"]
        out[f"{prefix}_sdc_mp3"] = sdc["mp"]
        out[f"{prefix}_sdc_md3"] = sdc["md"]
        out[f"{prefix}_sdc_mean_mt"] = sdc["mean_mt"]
        out[f"{prefix}_sdc_mean_md"] = sdc["mean_md"]
        out[f"{prefix}_sdc_log_slope_mp"] = sdc["log_slope_mp"]
        ds_ml = psd_dual_slope(ml, fs)
        out[f"{prefix}_psd_slope_low_ml"] = ds_ml["slope_low"]
        out[f"{prefix}_psd_slope_high_ml"] = ds_ml["slope_high"]
        out[f"{prefix}_psd_critical_freq_ml"] = ds_ml["critical_freq_hz"]
        sp_ml = spectral_summary(ml, fs, method="yamamoto15")
        out[f"{prefix}_total_power_ml"] = sp_ml["total_power"]
        out[f"{prefix}_f50_ml"] = sp_ml["f50"]
        out[f"{prefix}_f95_ml"] = sp_ml["f95"]
        sp_2d = spectral_summary_2d(ml, ap, fs, method="yamamoto15")
        out[f"{prefix}_total_power_2d"] = sp_2d["total_power"]
        out[f"{prefix}_f50_2d"] = sp_2d["f50"]
        out[f"{prefix}_f95_2d"] = sp_2d["f95"]
        for m_name, tag, keys in (
            ("yamamoto_linear", "sda_lin", ("Ds", "Dl", "Hs", "Hl", "tc", "msd_c")),
            ("yamamoto_log", "sda_log", ("Ds", "Dl", "Hs", "Hl", "slope_s", "slope_l", "tc", "msd_c")),
        ):
            s_ml = stabilogram_diffusion(ml, fs, method=m_name)  # type: ignore[arg-type]
            s_2d = stabilogram_diffusion_2d(ml, ap, fs, method=m_name, planar_convention="yamamoto_2d")  # type: ignore[arg-type]
            for k in keys:
                out[f"{prefix}_{tag}_{k.lower()}_ml"] = s_ml[k]
                out[f"{prefix}_{tag}_{k.lower()}_2d"] = s_2d[k]
    else:
        for k in (
            "ellipse_area_95", "ellipse_major_95", "ellipse_minor_95", "ellipse_angle_abs_deg", "ellipse_flattening",
            "rms_ml", "rms_rd", "mean_dist_ml", "mean_dist_rd", "mean_crossings_ml", "path_length_2d",
            "length_over_area", "mean_vel_ml", "mean_vel_2d", "sway_area_rate", "fractal_dim_pd",
            "vel_zero_crossings_2_5hz_ml", "vel_gamma_log_alpha_ml", "vel_gamma_beta_ml",
            "sdc_mt3", "sdc_mp3", "sdc_md3", "sdc_mean_mt", "sdc_mean_md", "sdc_log_slope_mp",
            "psd_slope_low_ml", "psd_slope_high_ml", "psd_critical_freq_ml",
            "total_power_ml", "f50_ml", "f95_ml", "total_power_2d", "f50_2d", "f95_2d",
            "sda_lin_ds_ml", "sda_lin_dl_ml", "sda_lin_hs_ml", "sda_lin_hl_ml", "sda_lin_tc_ml", "sda_lin_msd_c_ml",
            "sda_lin_ds_2d", "sda_lin_dl_2d", "sda_lin_hs_2d", "sda_lin_hl_2d", "sda_lin_tc_2d", "sda_lin_msd_c_2d",
            "sda_log_ds_ml", "sda_log_dl_ml", "sda_log_hs_ml", "sda_log_hl_ml", "sda_log_slope_s_ml", "sda_log_slope_l_ml", "sda_log_tc_ml", "sda_log_msd_c_ml",
            "sda_log_ds_2d", "sda_log_dl_2d", "sda_log_hs_2d", "sda_log_hl_2d", "sda_log_slope_s_2d", "sda_log_slope_l_2d", "sda_log_tc_2d", "sda_log_msd_c_2d",
        ):
            out[f"{prefix}_{k}"] = None

    if log_transform:
        # Exact Yamamoto et al. (2015, Table 1) base-10 log transform mask; natural-scale indices
        # (f50, f95, mfreq, gamma_beta, sdc_mt3/mp3/md3, critical times, Hurst exponents, etc.) stay untransformed.
        prefix_head = f"{prefix}_"
        transformed: dict[str, float | None] = {}
        for k, v in out.items():
            suffix = k[len(prefix_head) :] if k.startswith(prefix_head) else k
            if suffix in _YAMAMOTO15_LOG10_SUFFIXES:
                if v is not None and math.isfinite(float(v)) and float(v) > 0.0:
                    transformed[f"{k}_log10"] = math.log10(float(v))
                elif v is not None:
                    transformed[f"{k}_log10"] = float("nan")
                else:
                    transformed[f"{k}_log10"] = None
            else:
                transformed[k] = v
        return transformed
    return out


def _preset_nonlinear(ml: np.ndarray | None, ap: np.ndarray, fs: float, prefix: str) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    dfa_ap = detrended_fluctuation_analysis(ap)
    out[f"{prefix}_dfa_alpha_ap"] = dfa_ap["alpha"]
    out[f"{prefix}_dfa_r2_ap"] = dfa_ap["r2"]
    out[f"{prefix}_sampen_ap"] = sample_entropy(ap)
    out[f"{prefix}_mse_ci_ap"] = multiscale_entropy(ap)["complexity_index"]
    sda_ap = stabilogram_diffusion(ap, fs, method="quijoux_log")
    for k in ("Ds", "Dl", "Hs", "Hl", "tc", "msd_c"):
        out[f"{prefix}_sda_{k.lower()}_ap"] = sda_ap[k]
    if ml is not None:
        dfa_ml = detrended_fluctuation_analysis(ml)
        out[f"{prefix}_dfa_alpha_ml"] = dfa_ml["alpha"]
        out[f"{prefix}_dfa_r2_ml"] = dfa_ml["r2"]
        out[f"{prefix}_sampen_ml"] = sample_entropy(ml)
        out[f"{prefix}_mse_ci_ml"] = multiscale_entropy(ml)["complexity_index"]
        out[f"{prefix}_fractal_dim_pd"] = fractal_dimension(ml, ap, method="prieto_pd")
        out[f"{prefix}_fractal_dim_ce"] = fractal_dimension(ml, ap, method="quijoux_ce")
        sdc = sway_density_curve(ml, ap, fs, radius_mm=3.0)
        out[f"{prefix}_sdc_mt"] = sdc["mt"]
        out[f"{prefix}_sdc_mp"] = sdc["mp"]
        out[f"{prefix}_sdc_md"] = sdc["md"]
        sda_ml = stabilogram_diffusion(ml, fs, method="quijoux_log")
        sda_2d = stabilogram_diffusion_2d(ml, ap, fs, method="quijoux_log")
        for k in ("Ds", "Dl", "Hs", "Hl", "tc", "msd_c"):
            out[f"{prefix}_sda_{k.lower()}_ml"] = sda_ml[k]
            out[f"{prefix}_sda_{k.lower()}_2d"] = sda_2d[k]
    else:
        for k in (
            "dfa_alpha_ml", "dfa_r2_ml", "sampen_ml", "mse_ci_ml",
            "fractal_dim_pd", "fractal_dim_ce", "sdc_mt", "sdc_mp", "sdc_md",
            "sda_ds_ml", "sda_dl_ml", "sda_hs_ml", "sda_hl_ml", "sda_tc_ml", "sda_msd_c_ml",
            "sda_ds_2d", "sda_dl_2d", "sda_hs_2d", "sda_hl_2d", "sda_tc_2d", "sda_msd_c_2d",
        ):
            out[f"{prefix}_{k}"] = None
    return out


def compute_features(
    ml: ArrayLike | None,
    ap: ArrayLike,
    fs: float,
    *,
    preset: Literal["core", "prieto96", "quijoux21", "yamamoto15", "nonlinear", "all"] = "core",
    raw_cop_mean_ml: float | None = None,
    raw_cop_mean_ap: float | None = None,
    prefix: str = "cop",
    **kwargs: Any,
) -> dict[str, float | None]:
    """Compute a named paper/contributor battery of postural sway features."""
    ap_arr = _as_1d_finite(ap, "ap")
    ml_arr = _as_1d_finite(ml, "ml") if ml is not None else None
    if ml_arr is not None and ml_arr.shape != ap_arr.shape:
        raise ValueError(f"ml shape {ml_arr.shape} != ap shape {ap_arr.shape}")

    if preset == "core":
        return compute_planar_sway_features(ml_arr, ap_arr, fs, prefix=prefix, **kwargs)
    if preset == "prieto96":
        return _preset_prieto96(ml_arr, ap_arr, fs, prefix, **kwargs)
    if preset == "quijoux21":
        return _preset_quijoux21(ml_arr, ap_arr, fs, prefix, **kwargs)
    if preset == "yamamoto15":
        return _preset_yamamoto15(
            ml_arr, ap_arr, fs, prefix, raw_cop_mean_ml=raw_cop_mean_ml, raw_cop_mean_ap=raw_cop_mean_ap, **kwargs
        )
    if preset == "nonlinear":
        if kwargs:
            raise TypeError(f"Unexpected keyword argument(s) for preset='nonlinear': {sorted(kwargs)}")
        return _preset_nonlinear(ml_arr, ap_arr, fs, prefix)
    if preset == "all":
        if kwargs:
            raise TypeError(f"Unexpected keyword argument(s) for preset='all': {sorted(kwargs)}")
        merged: dict[str, float | None] = {}
        for sub_name, sub_dict in (
            ("core", compute_planar_sway_features(ml_arr, ap_arr, fs, prefix=prefix)),
            ("prieto96", _preset_prieto96(ml_arr, ap_arr, fs, prefix)),
            ("quijoux21", _preset_quijoux21(ml_arr, ap_arr, fs, prefix)),
            (
                "yamamoto15",
                _preset_yamamoto15(
                    ml_arr, ap_arr, fs, prefix, raw_cop_mean_ml=raw_cop_mean_ml, raw_cop_mean_ap=raw_cop_mean_ap
                ),
            ),
            ("nonlinear", _preset_nonlinear(ml_arr, ap_arr, fs, prefix)),
        ):
            for k, v in sub_dict.items():
                merged[f"{sub_name}__{k}"] = v
        return merged
    raise ValueError(
        f"Unknown preset {preset!r}; expected one of 'core', 'prieto96', 'quijoux21', 'yamamoto15', 'nonlinear', 'all'"
    )
