"""Clock-validated recording-duration slicing and matched-duration feature computation.

Enables apples-to-apples comparisons of duration-sensitive posturography metrics
(e.g., COP 95% ellipse area, path length, LFS, fractal dimension, velocity zero-crossings)
across datasets whose recording durations span 20-360 s.

Note on horizontal GRF:
Harmonized ``grf_signals.parquet`` stores zero-mean horizontal GRF (``grf_ml``, ``grf_ap``)
alongside original trial means in ``records.raw_grf_mean_{ml,ap}_n``. By default
``slice_signals`` does NOT re-demean horizontal GRF (``demean_grf_horiz=False``).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import polars as pl

from ihds_balance import _resources, features as feat

_UPSTREAM_CENTERED_DATASETS_CACHE: frozenset[str] | None = None


def _upstream_centered_datasets() -> frozenset[str]:
    """Return harmonized datasets whose raw COP mean was removed upstream (Audit #5 v1.0.0 safeguard)."""
    global _UPSTREAM_CENTERED_DATASETS_CACHE
    if _UPSTREAM_CENTERED_DATASETS_CACHE is None:
        hmap = _resources.read_registry_json("harmonization_map.json")
        ds_map = hmap.get("harmonized_datasets") or {}
        _UPSTREAM_CENTERED_DATASETS_CACHE = frozenset(
            str(ds)
            for ds, spec in ds_map.items()
            if isinstance(spec, Mapping) and bool((spec.get("cop") or {}).get("mean_removed_upstream"))
        )
    return _UPSTREAM_CENTERED_DATASETS_CACHE

DEFAULT_DEMEAN_COLS = ("cop_ml", "cop_ap", "cogv_ml", "cogv_ap", "com_ml", "com_ap")
_NEVER_AUTO_DEMEAN = frozenset({"grf_v", "com_v", "sample", "time", "orig_sample", "orig_time"})

# Explicit allowlist of canonical record, subject, provenance, and integrated-covariate metadata columns
# safe to carry from ``records`` into windowed feature tables (never carries full-trial or derived features).
CANONICAL_RECORD_METADATA_COLS: frozenset[str] = frozenset(
    {
        "dataset",
        "subject_id",
        "source_subject_id",
        "source_trial_id",
        "overlap_group_id",
        "person_key",
        "pool_include",
        "subject_pool_include",
        "duplicate_of",
        "vision",
        "surface",
        "condition_raw",
        "stance",
        "footwear",
        "task",
        "trial_number",
        "session",
        "age_years",
        "age_group",
        "sex",
        "height_m",
        "mass_kg",
        "clinical_group",
        "health_status",
        "native_fs_hz",
        "harmonized_fs_hz",
        "is_upsampled",
        "cop_lpf_status",
        "com_lpf_status",
        "grf_lpf_status",
        "has_cop",
        "has_cop_2d",
        "has_com",
        "has_grf",
        "has_grf_3d",
        "has_cogv",
        "raw_cop_mean_ml_mm",
        "raw_cop_mean_ap_mm",
        "raw_cop_centered_upstream",
        "raw_grf_mean_ml_n",
        "raw_grf_mean_ap_n",
        "ml_polarity_verified",
        "ap_polarity_verified",
        "cop_axis_confidence",
        "cop_polarity_confidence",
        "com_axis_confidence",
        "com_polarity_confidence",
        "grf_axis_confidence",
        "grf_polarity_confidence",
        # Standard integrated covariates from attach_integrated_covariates()
        "ipaq_category",
        "physical_activity_days_week",
        "falls_12m",
        "n_medication",
        "illness",
        "disability",
        "medication_state",
        "on_hoehn_yahr",
        "off_hoehn_yahr",
        "on_updrs_ii",
        "off_updrs_ii",
        "on_updrs_iii",
        "off_updrs_iii",
    }
)


def _axial_mean_deg(angles_deg: Sequence[float]) -> float:
    """Axial (180-degree periodic) circular mean in (-90, 90] degrees; NaN if resultant is near zero."""
    vals = [float(a) for a in angles_deg if a is not None and math.isfinite(float(a))]
    if not vals:
        return float("nan")
    rad2 = np.deg2rad(np.asarray(vals, dtype=np.float64) * 2.0)
    s = float(np.mean(np.sin(rad2)))
    c = float(np.mean(np.cos(rad2)))
    if math.hypot(s, c) < 1e-9:
        return float("nan")
    mean_ang = 0.5 * math.degrees(math.atan2(s, c))
    if mean_ang <= -90.0:
        mean_ang += 180.0
    elif mean_ang > 90.0:
        mean_ang -= 180.0
    return mean_ang


def upstream_centered_datasets() -> frozenset[str]:
    """Public accessor returning datasets whose COP was already mean-centered upstream (X-11)."""
    return _upstream_centered_datasets()


def _validate_signal_clock(df: pl.DataFrame, fs: float, id_col: str = "record_id") -> None:
    """Verify contiguous finite integral ``sample`` indices and uniform finite ``time`` spacing matching ``1/fs``."""
    if df.height == 0:
        return
    if "sample" in df.columns:
        s_dt = df.schema["sample"]
        s_f = pl.col("sample").cast(pl.Float64)
        if s_dt in (pl.Float32, pl.Float64):
            bad_sample_val = (
                pl.col("sample").is_null()
                | pl.col("sample").is_nan()
                | (~pl.col("sample").is_finite())
                | ((s_f - s_f.round(0)).abs() > 1e-9)
            )
        else:
            bad_sample_val = pl.col("sample").is_null()
        bad_s = (
            df.with_columns(
                [
                    bad_sample_val.alias("_bad_sval"),
                    s_f.diff().over(id_col).alias("_ds"),
                ]
            )
            .group_by(id_col)
            .agg(
                [
                    pl.len().alias("_n"),
                    pl.col("sample").n_unique().alias("_u"),
                    pl.col("_bad_sval").any().alias("_has_bad_sval"),
                    ((pl.col("_ds") - 1.0).abs() > 1e-9).any().alias("_has_bad_ds"),
                ]
            )
            .filter(
                pl.col("_has_bad_sval")
                | pl.col("_has_bad_ds").fill_null(False)
                | (pl.col("_n") != pl.col("_u"))
            )
        )
        if bad_s.height > 0:
            sample_bad = bad_s.select(id_col).head(5).to_series().to_list()
            raise ValueError(
                f"Non-contiguous, non-integral, or duplicate sample indices detected in records: {sample_bad}"
            )

    if "time" in df.columns:
        dt_expected = 1.0 / float(fs)
        is_f32 = df.schema.get("time") == pl.Float32
        if is_f32:
            t_max_abs = float(df.select(pl.col("time").cast(pl.Float64).abs().max()).item() or 1.0)
            tol = max(1e-4 * dt_expected, 1e-5 * max(1.0, t_max_abs))
        else:
            tol = max(1e-4 * dt_expected, 1e-6)
        time_exprs: list[pl.Expr] = [
            pl.col("time").cast(pl.Float64).diff().over(id_col).alias("_dt"),
            (~pl.col("time").is_finite() | pl.col("time").is_null() | pl.col("time").is_nan()).alias("_bad_val"),
        ]
        if "sample" in df.columns:
            time_exprs.append(
                (
                    (pl.col("time").cast(pl.Float64) - pl.col("time").cast(pl.Float64).first().over(id_col))
                    - ((pl.col("sample").cast(pl.Float64) - pl.col("sample").cast(pl.Float64).first().over(id_col)) / float(fs))
                )
                .abs()
                .gt(tol)
                .alias("_bad_st_rel")
            )
        else:
            time_exprs.append(pl.lit(False).alias("_bad_st_rel"))
        bad_t = (
            df.with_columns(time_exprs)
            .group_by(id_col)
            .agg(
                [
                    pl.col("_bad_val").any().alias("_has_bad_val"),
                    ((pl.col("_dt") - dt_expected).abs() > tol).any().alias("_has_bad_dt"),
                    pl.col("_bad_st_rel").any().alias("_has_bad_st_rel"),
                ]
            )
            .filter(
                pl.col("_has_bad_val")
                | pl.col("_has_bad_dt").fill_null(False)
                | pl.col("_has_bad_st_rel").fill_null(False)
            )
        )
        if bad_t.height > 0:
            t_bad = bad_t.select(id_col).head(5).to_series().to_list()
            raise ValueError(
                f"Non-uniform or non-finite timestamps (expected dt={dt_expected:.6g} s for fs={fs} Hz) "
                f"detected in records: {t_bad}"
            )


def slice_signals(
    signals: pl.DataFrame | pl.LazyFrame,
    window_s: float,
    *,
    fs: float = 100.0,
    start_s: float = 0.0,
    anchor: Literal["start", "center", "end"] = "start",
    re_demean: bool = True,
    demean_cols: Sequence[str] | None = None,
    demean_grf_horiz: bool = False,
    validate_clock: bool = True,
    id_col: str = "record_id",
    record_ids: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Crop every eligible record to an exact integer-sample window of duration ``window_s``.

    When ``signals`` is a ``pl.LazyFrame``, optional ``record_ids`` filtering, sorting, and
    window cropping execute lazily before materialization (A-3) to avoid loading the full
    multi-million-row signal table into memory.
    """
    if window_s <= 0 or fs <= 0:
        raise ValueError(f"window_s and fs must be positive, got window_s={window_s}, fs={fs}")
    if start_s < 0:
        raise ValueError(f"start_s must be >= 0, got {start_s}")
    if anchor not in ("start", "center", "end"):
        raise ValueError(f"Unknown anchor {anchor!r}; expected 'start', 'center', or 'end'")

    n_win = int(round(window_s * fs))
    n_start = int(round(start_s * fs))
    if n_win < 2:
        raise ValueError(f"Window too short ({n_win} samples for window_s={window_s}, fs={fs})")

    is_lazy = isinstance(signals, pl.LazyFrame)
    col_names = signals.collect_schema().names() if is_lazy else list(signals.columns)
    order_col = "sample" if "sample" in col_names else "time"

    lf = signals if is_lazy else signals.lazy()
    if record_ids is not None:
        id_list = [record_ids] if isinstance(record_ids, str) else [str(r) for r in record_ids]
        lf = lf.filter(pl.col(id_col).is_in(id_list))

    if anchor == "start":
        lo_expr = pl.lit(n_start)
    elif anchor == "end":
        lo_expr = pl.col("_rec_len") - n_win
    else:
        lo_expr = n_start + ((pl.col("_rec_len") - n_start - n_win) // 2)

    pre_cols: list[pl.Expr] = [
        pl.int_range(0, pl.len()).over(id_col).alias("_row_idx"),
        pl.len().over(id_col).alias("_rec_len"),
    ]
    if validate_clock and "sample" in col_names:
        pre_cols.append(pl.col("sample").cast(pl.Float64).first().over(id_col).alias("_ihds_s0"))
    if validate_clock and "time" in col_names:
        pre_cols.append(pl.col("time").cast(pl.Float64).first().over(id_col).alias("_ihds_t0"))

    lf = (
        lf.sort([id_col, order_col])
        .with_columns(pre_cols)
        .filter(pl.col("_rec_len") >= (n_start + n_win))
        .with_columns(lo_expr.alias("_win_lo"))
        .filter((pl.col("_row_idx") >= pl.col("_win_lo")) & (pl.col("_row_idx") < (pl.col("_win_lo") + n_win)))
    )

    if is_lazy:
        try:
            df = lf.collect(engine="streaming")
        except (TypeError, ValueError):
            df = lf.collect()
    else:
        df = lf.collect()

    _aux_cols = ("_row_idx", "_rec_len", "_win_lo", "_ihds_s0", "_ihds_t0")
    if df.height == 0:
        return df.drop([c for c in _aux_cols if c in df.columns])

    if validate_clock:
        # S-11: Verify no pre-window gap shifted the cropped window relative to the record's true origin
        first_rows = df.group_by(id_col, maintain_order=True).first()
        if "_ihds_s0" in first_rows.columns and "sample" in first_rows.columns:
            bad_pre_s = first_rows.filter(
                ((pl.col("sample").cast(pl.Float64) - pl.col("_ihds_s0")) - pl.col("_win_lo").cast(pl.Float64)).abs() > 1e-9
            )
            if bad_pre_s.height > 0:
                raise ValueError(
                    f"Pre-window sample gap detected before cropped window in records: "
                    f"{bad_pre_s.select(id_col).head(5).to_series().to_list()}"
                )
        if "_ihds_t0" in first_rows.columns and "time" in first_rows.columns:
            dt_expected = 1.0 / float(fs)
            tol_pre = max(1e-4 * dt_expected, 1e-4 if df.schema.get("time") == pl.Float32 else 1e-6)
            bad_pre_t = first_rows.filter(
                ((pl.col("time").cast(pl.Float64) - pl.col("_ihds_t0")) - (pl.col("_win_lo").cast(pl.Float64) / float(fs))).abs()
                > tol_pre
            )
            if bad_pre_t.height > 0:
                raise ValueError(
                    f"Pre-window time gap detected before cropped window in records: "
                    f"{bad_pre_t.select(id_col).head(5).to_series().to_list()}"
                )
        _validate_signal_clock(df, fs, id_col=id_col)

    df = df.drop([c for c in ("_ihds_s0", "_ihds_t0") if c in df.columns])

    preserve_exprs: list[pl.Expr] = []
    if "sample" in df.columns and "orig_sample" not in df.columns:
        preserve_exprs.append(pl.col("sample").alias("orig_sample"))
    if "time" in df.columns and "orig_time" not in df.columns:
        preserve_exprs.append(pl.col("time").alias("orig_time"))
    if preserve_exprs:
        df = df.with_columns(preserve_exprs)

    rel_idx = (pl.col("_row_idx") - pl.col("_win_lo")).cast(pl.Int64)
    reset_exprs: list[pl.Expr] = []
    if "sample" in df.columns:
        reset_exprs.append(rel_idx.alias("sample"))
    if "time" in df.columns:
        reset_exprs.append((rel_idx.cast(pl.Float64) / float(fs)).alias("time"))
    if reset_exprs:
        df = df.with_columns(reset_exprs)

    df = df.drop(["_row_idx", "_rec_len", "_win_lo"])

    if re_demean:
        if demean_cols is not None:
            cols_to_center = [c for c in demean_cols if c in df.columns and c not in _NEVER_AUTO_DEMEAN]
        else:
            candidates = list(DEFAULT_DEMEAN_COLS)
            if demean_grf_horiz:
                candidates.extend(["grf_ml", "grf_ap"])
            cols_to_center = [c for c in candidates if c in df.columns]
        if cols_to_center:
            df = df.with_columns([(pl.col(c) - pl.col(c).mean().over(id_col)).alias(c) for c in cols_to_center])

    return df


def _series_to_float64_nan(series: pl.Series) -> np.ndarray:
    """Convert a Polars Series (possibly containing nulls or NaNs) to float64 with nulls mapped to NaN."""
    return series.cast(pl.Float64).fill_null(float("nan")).to_numpy().astype(np.float64, copy=False)


def compute_windowed_features(
    records: pl.DataFrame,
    cop_signals: pl.DataFrame | pl.LazyFrame,
    *,
    window_s: float = 30.0,
    start_s: float = 0.0,
    mode: Literal["first", "center", "end", "non_overlapping_mean", "non_overlapping_median"] = "first",
    preset: str = "core",
    fs: float = 100.0,
    re_demean: bool = True,
    validate_clock: bool = True,
    on_error: Literal["raise", "skip"] = "raise",
    keep_metadata_cols: Sequence[str] | None = None,
    feature_kwargs: Mapping[str, Any] | None = None,
) -> pl.DataFrame:
    """Compute matched-duration COP features per ``record_id``.

    Validates contiguous integral clocks, evaluates per-window modality completeness (so
    out-of-window nulls do not discard a clean window), and omits all unrecomputed full-trial
    or derived feature columns.

    Parameters
    ----------
    on_error:
        ``"raise"`` (default) includes ``record_id`` in any error from non-finite windows or
        feature computation; ``"skip"`` warns and skips failing windows/records.
    keep_metadata_cols:
        Optional user-defined non-feature metadata column names from ``records`` to retain alongside
        canonical record/subject metadata columns.
    """
    if window_s <= 0 or fs <= 0:
        raise ValueError(f"window_s and fs must be positive, got window_s={window_s}, fs={fs}")
    if start_s < 0:
        raise ValueError(f"start_s must be >= 0, got {start_s}")
    if on_error not in ("raise", "skip"):
        raise ValueError(f"Unknown on_error {on_error!r}; expected 'raise' or 'skip'")
    if mode not in ("first", "center", "end", "non_overlapping_mean", "non_overlapping_median"):
        raise ValueError(
            f"Unknown windowing mode {mode!r}; expected one of 'first', 'center', 'end', "
            "'non_overlapping_mean', 'non_overlapping_median'."
        )
    # A-7: Guard duplicate record_id rows in user-assembled metadata frames before joining
    if "record_id" in records.columns:
        records = records.unique(subset=["record_id"], keep="first", maintain_order=True)
    n_win = int(round(window_s * fs))
    n_start = int(round(start_s * fs))
    if n_win < 2:
        raise ValueError(f"Window too short ({n_win} samples)")
    actual_window_s = float(n_win) / float(fs)

    rec_ids = records.select("record_id").unique().to_series().to_list()
    cop_df = (
        cop_signals.filter(pl.col("record_id").is_in(rec_ids)).collect()
        if isinstance(cop_signals, pl.LazyFrame)
        else cop_signals.filter(pl.col("record_id").is_in(rec_ids))
    )
    order_col = "sample" if "sample" in cop_df.columns else "time"
    cop_df = cop_df.sort(["record_id", order_col])
    if validate_clock:
        _validate_signal_clock(cop_df, fs, id_col="record_id")

    raw_cop_means: dict[str, tuple[float | None, float | None]] = {}
    upstream_centered_map: dict[str, bool] = {}
    centered_ds = _upstream_centered_datasets()
    if "record_id" in records.columns:
        sel_cols = ["record_id"]
        for opt_c in ("dataset", "raw_cop_centered_upstream", "raw_cop_mean_ml_mm", "raw_cop_mean_ap_mm"):
            if opt_c in records.columns:
                sel_cols.append(opt_c)
        for r in records.select(sel_cols).iter_rows(named=True):
            rid_s = str(r["record_id"])
            ds_s = str(r["dataset"]) if r.get("dataset") is not None else rid_s.split("__", 1)[0]
            is_uc = bool(r.get("raw_cop_centered_upstream")) or (ds_s in centered_ds)
            upstream_centered_map[rid_s] = is_uc
            if is_uc:
                # Audit #5 / #11: never report bogus absolute COP positions for upstream-centered datasets (e.g. boari21 in v1.0.0)
                raw_cop_means[rid_s] = (None, None)
            elif "raw_cop_mean_ml_mm" in r and "raw_cop_mean_ap_mm" in r:
                raw_cop_means[rid_s] = (
                    float(r["raw_cop_mean_ml_mm"]) if r["raw_cop_mean_ml_mm"] is not None else None,
                    float(r["raw_cop_mean_ap_mm"]) if r["raw_cop_mean_ap_mm"] is not None else None,
                )

    fkwargs = dict(feature_kwargs or {})
    rows: list[dict[str, Any]] = []
    short_records: list[str] = []
    dropped_ml_windows = 0
    skipped_error_records: list[str] = []

    for (rid,), part in cop_df.partition_by("record_id", as_dict=True).items():
        rid_str = str(rid)
        n_total = part.height
        if n_total < n_start + n_win:
            short_records.append(rid_str)
            continue

        ap_full = _series_to_float64_nan(part["cop_ap"])
        ml_full = _series_to_float64_nan(part["cop_ml"]) if "cop_ml" in part.columns else None

        if mode == "first":
            starts = [n_start]
        elif mode == "end":
            starts = [n_total - n_win]
        elif mode == "center":
            starts = [n_start + (n_total - n_start - n_win) // 2]
        elif mode in ("non_overlapping_mean", "non_overlapping_median"):
            n_w = (n_total - n_start) // n_win
            starts = [n_start + k * n_win for k in range(n_w)]
        else:
            raise ValueError(f"Unknown windowing mode {mode!r}")

        rc_ml_rec, rc_ap_rec = raw_cop_means.get(rid_str, (None, None))
        win_dicts: list[dict[str, float | None]] = []
        for win_i, s_idx in enumerate(starts):
            e_idx = s_idx + n_win
            ap_w_raw = ap_full[s_idx:e_idx]
            if not np.all(np.isfinite(ap_w_raw)):
                msg = f"record_id={rid_str!r} window {win_i} ([{s_idx}:{e_idx}]) contains null or non-finite cop_ap samples"
                if on_error == "skip":
                    skipped_error_records.append(rid_str)
                    continue
                raise ValueError(msg)

            # Evaluate ML availability strictly on the selected window (TK-09)
            ml_w_raw: np.ndarray | None = None
            if ml_full is not None:
                cand_ml = ml_full[s_idx:e_idx]
                if np.all(np.isfinite(cand_ml)):
                    ml_w_raw = cand_ml
                elif np.any(np.isfinite(cand_ml)):
                    dropped_ml_windows += 1

            win_ap_mean = float(np.mean(ap_w_raw))
            win_ml_mean = float(np.mean(ml_w_raw)) if ml_w_raw is not None else None

            ap_w = (ap_w_raw - win_ap_mean) if re_demean else ap_w_raw
            ml_w = ((ml_w_raw - win_ml_mean) if re_demean else ml_w_raw) if ml_w_raw is not None else None

            raw_cop_ap_win = (rc_ap_rec + win_ap_mean) if rc_ap_rec is not None else None
            raw_cop_ml_win = (rc_ml_rec + win_ml_mean) if (rc_ml_rec is not None and win_ml_mean is not None) else None

            try:
                wd = feat.compute_features(
                    ml_w,
                    ap_w,
                    fs,
                    preset=preset,  # type: ignore[arg-type]
                    raw_cop_mean_ml=raw_cop_ml_win,
                    raw_cop_mean_ap=raw_cop_ap_win,
                    **fkwargs,
                )
            except Exception as exc:
                if on_error == "skip":
                    skipped_error_records.append(rid_str)
                    continue
                raise ValueError(
                    f"compute_windowed_features failed for record_id={rid_str!r} window {win_i} ([{s_idx}:{e_idx}]): {exc}"
                ) from exc
            win_dicts.append(wd)

        if not win_dicts:
            continue

        if len(win_dicts) == 1:
            agg_row: dict[str, Any] = dict(win_dicts[0])
        else:
            agg_row = {}
            all_keys = list(win_dicts[0].keys())
            for k in all_keys:
                vals = [d.get(k) for d in win_dicts if d.get(k) is not None and math.isfinite(float(d[k]))]  # type: ignore[arg-type]
                if not vals:
                    agg_row[k] = None
                elif feat.is_signed_axial_angle(k, preset=preset):
                    agg_row[k] = _axial_mean_deg([float(v) for v in vals])
                elif mode == "non_overlapping_median":
                    agg_row[k] = float(np.median(np.asarray(vals, dtype=np.float64)))
                else:
                    agg_row[k] = float(np.mean(np.asarray(vals, dtype=np.float64)))

        used_samples = len(win_dicts) * n_win
        agg_row["record_id"] = rid_str
        agg_row["window_s"] = float(window_s)
        agg_row["actual_window_s"] = actual_window_s
        agg_row["duration_s"] = actual_window_s
        agg_row["n_samples"] = int(n_win)
        agg_row["full_trial_duration_s"] = float(n_total) / float(fs)
        agg_row["full_trial_n_samples"] = int(n_total)
        agg_row["window_mode"] = mode
        agg_row["n_windows"] = len(win_dicts)
        agg_row["discarded_s"] = float(max(0, n_total - n_start - used_samples)) / float(fs)
        rows.append(agg_row)

    if short_records:
        warnings.warn(
            f"compute_windowed_features skipped {len(short_records)} record(s) shorter than "
            f"start_s + window_s = {start_s + window_s:.3g} s (e.g. {short_records[:3]}).",
            UserWarning,
            stacklevel=2,
        )
    if skipped_error_records:
        uniq_err = sorted(set(skipped_error_records))
        warnings.warn(
            f"compute_windowed_features skipped {len(skipped_error_records)} window(s) across "
            f"{len(uniq_err)} record(s) due to non-finite values or feature errors (e.g. {uniq_err[:3]}).",
            UserWarning,
            stacklevel=2,
        )
    if dropped_ml_windows > 0:
        warnings.warn(
            f"compute_windowed_features dropped partially missing/non-finite cop_ml in {dropped_ml_windows} window(s) (computed AP-only).",
            UserWarning,
            stacklevel=2,
        )

    if not rows:
        return pl.DataFrame({"record_id": pl.Series([], dtype=pl.Utf8)})

    out_df = pl.DataFrame(rows, infer_schema_length=None)
    # TK-01: Retain ONLY explicit canonical record/subject/covariate metadata (plus caller-approved
    # keep_metadata_cols), so full-trial features, normalized/logged transforms, ratios, namespaced
    # metrics, and user-added derived feature columns can NEVER leak into shorter-window outputs.
    allowed_meta = set(CANONICAL_RECORD_METADATA_COLS)
    if keep_metadata_cols is not None:
        allowed_meta.update(str(c) for c in keep_metadata_cols)
    meta_cols = [
        c
        for c in records.columns
        if c not in out_df.columns
        and c != "record_id"
        and c in allowed_meta
        and feat.get_feature_metadata(c) is None
    ]
    if meta_cols:
        out_df = records.select(["record_id", *meta_cols]).join(out_df, on="record_id", how="inner")

    # Audit #11: Expose explicit cop_upstream_centered flag and suppress unusable v1.0.0 centering
    # residual offsets in raw_cop_mean_ml_mm / raw_cop_mean_ap_mm for upstream-centered datasets (e.g. boari21).
    uc_series = pl.Series(
        "cop_upstream_centered",
        [upstream_centered_map.get(str(rid), str(rid).split("__", 1)[0] in centered_ds) for rid in out_df["record_id"].to_list()],
        dtype=pl.Boolean,
    )
    out_df = out_df.with_columns(uc_series)
    nullify_exprs: list[pl.Expr] = []
    for raw_c in ("raw_cop_mean_ml_mm", "raw_cop_mean_ap_mm"):
        if raw_c in out_df.columns:
            nullify_exprs.append(
                pl.when(pl.col("cop_upstream_centered"))
                .then(pl.lit(None, dtype=pl.Float64))
                .otherwise(pl.col(raw_c).cast(pl.Float64))
                .alias(raw_c)
            )
    if nullify_exprs:
        out_df = out_df.with_columns(nullify_exprs)
    return out_df
