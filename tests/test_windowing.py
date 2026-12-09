"""Tests for ihds_balance.windowing (clock validation, cross-modal alignment, raw COP means, axial angles)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ihds_balance import windowing


def _make_synthetic_signals() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    fs = 100.0
    t_long = np.arange(6000, dtype=np.float64) / fs
    t_short = np.arange(2000, dtype=np.float64) / fs

    cop_long = pl.DataFrame(
        {
            "record_id": ["r_long"] * 6000,
            "sample": np.arange(6000, dtype=np.int64),
            "time": t_long,
            "cop_ml": 5.0 * np.sin(2 * np.pi * 0.5 * t_long) + np.where(t_long >= 30.0, 10.0, -10.0),
            "cop_ap": 8.0 * np.cos(2 * np.pi * 0.4 * t_long) + np.where(t_long >= 30.0, 20.0, -20.0),
            "cogv_ml": 2.0 * np.sin(2 * np.pi * 0.5 * t_long) + 5.0,
            "cogv_ap": 3.0 * np.cos(2 * np.pi * 0.4 * t_long) - 3.0,
        }
    )
    cop_short = pl.DataFrame(
        {
            "record_id": ["r_short"] * 2000,
            "sample": np.arange(2000, dtype=np.int64),
            "time": t_short,
            "cop_ml": 4.0 * np.sin(2 * np.pi * 0.5 * t_short),
            "cop_ap": 6.0 * np.cos(2 * np.pi * 0.4 * t_short),
            "cogv_ml": 1.0 * np.sin(2 * np.pi * 0.5 * t_short),
            "cogv_ap": 1.5 * np.cos(2 * np.pi * 0.4 * t_short),
        }
    )
    cop = pl.concat([cop_long, cop_short])

    grf = pl.DataFrame(
        {
            "record_id": ["r_long"] * 6000,
            "sample": np.arange(6000, dtype=np.int64),
            "time": t_long,
            "grf_ml": 2.0 * np.sin(2 * np.pi * 0.5 * t_long) + 1.5,
            "grf_ap": 3.0 * np.cos(2 * np.pi * 0.4 * t_long) - 2.5,
            "grf_v": 700.0 + 1.0 * np.sin(2 * np.pi * 0.2 * t_long),
        }
    )
    records = pl.DataFrame(
        {
            "record_id": ["r_long", "r_short"],
            "dataset": ["synth", "synth"],
            "duration_s": [60.0, 20.0],
            "raw_cop_mean_ml_mm": [100.0, 50.0],
            "raw_cop_mean_ap_mm": [200.0, 60.0],
            "raw_grf_mean_ml_n": [0.0, None],
            "raw_grf_mean_ap_n": [0.0, None],
        }
    )
    return records, cop, grf


def test_slice_signals_exact_length_anchors_and_demeaning() -> None:
    _, cop, grf = _make_synthetic_signals()

    s_start = windowing.slice_signals(cop, window_s=30.0, fs=100.0, start_s=5.0, anchor="start")
    assert s_start["record_id"].unique().to_list() == ["r_long"]
    assert s_start.height == 3000
    assert s_start["sample"][0] == 0 and s_start["sample"][-1] == 2999
    assert s_start["orig_sample"][0] == 500
    assert np.isclose(s_start["orig_time"][0], 5.0)
    for c in ("cop_ml", "cop_ap", "cogv_ml", "cogv_ap"):
        assert abs(float(s_start[c].mean())) < 1e-12

    s_center = windowing.slice_signals(cop, window_s=30.0, fs=100.0, start_s=5.0, anchor="center")
    assert s_center["orig_sample"][0] == 1750

    s_end = windowing.slice_signals(cop, window_s=30.0, fs=100.0, start_s=5.0, anchor="end")
    assert s_end["orig_sample"][0] == 3000

    # GRF: NEVER demeans grf_v, and preserves horizontal GRF by default
    g_slice = windowing.slice_signals(grf, window_s=30.0, fs=100.0, re_demean=True)
    assert abs(float(g_slice["grf_v"].mean()) - 700.0) < 0.5
    assert abs(float(g_slice["grf_ml"].mean()) - 1.5) < 0.1
    g_slice_h = windowing.slice_signals(grf, window_s=30.0, fs=100.0, re_demean=True, demean_grf_horiz=True)
    assert abs(float(g_slice_h["grf_ml"].mean())) < 1e-12


def test_clock_validation_rejects_gaps_and_corrupted_timestamps() -> None:
    # Missing sample 3
    gapped = pl.DataFrame(
        {
            "record_id": ["r1"] * 5,
            "sample": [0, 1, 2, 4, 5],
            "time": [0.0, 0.01, 0.02, 0.04, 0.05],
            "cop_ml": [0.0, 0.1, 0.2, 0.3, 0.4],
            "cop_ap": [0.0, -0.1, -0.2, -0.3, -0.4],
        }
    )
    with pytest.raises(ValueError, match="Non-contiguous"):
        windowing.slice_signals(gapped, window_s=0.04, fs=100.0, validate_clock=True)

    # Corrupted timestamps [0.0, 0.0, 2.0] with contiguous samples [0, 1, 2] MUST be rejected!
    bad_time = pl.DataFrame(
        {
            "record_id": ["r1"] * 3,
            "sample": [0, 1, 2],
            "time": [0.0, 0.0, 2.0],
            "cop_ml": [0.0, 0.1, 0.2],
            "cop_ap": [0.0, -0.1, -0.2],
        }
    )
    with pytest.raises(ValueError, match="Non-uniform or non-finite timestamps"):
        windowing.slice_signals(bad_time, window_s=0.02, fs=100.0, validate_clock=True)

    rec = pl.DataFrame({"record_id": ["r1"]})
    with pytest.raises(ValueError, match="Non-uniform or non-finite timestamps"):
        windowing.compute_windowed_features(rec, bad_time, window_s=0.02, fs=100.0, validate_clock=True)


def test_windowed_features_raw_cop_mean_and_axial_angles() -> None:
    records, cop, _grf = _make_synthetic_signals()

    out = windowing.compute_windowed_features(records, cop, window_s=20.0, mode="non_overlapping_mean", preset="core")
    assert out.height == 2
    by_id = {r["record_id"]: r for r in out.iter_rows(named=True)}
    assert by_id["r_long"]["n_windows"] == 3
    assert by_id["r_long"]["actual_window_s"] == 20.0

    # Windowed raw COP mean must equal record raw_cop_mean + window pre-demean mean!
    # First 30 s of r_long has AP offset -20 mm; last 30 s has AP offset +20 mm (raw_cop_mean_ap=200)
    y_first = windowing.compute_windowed_features(records, cop, window_s=30.0, mode="first", preset="yamamoto15")
    y_end = windowing.compute_windowed_features(records, cop, window_s=30.0, mode="end", preset="yamamoto15")
    assert math.isclose(float(y_first["cop_raw_cop_mean_ap"][0]), 180.0, abs_tol=0.5)
    assert math.isclose(float(y_end["cop_raw_cop_mean_ap"][0]), 220.0, abs_tol=0.5)

    # Axial 180-degree circular mean: -89 and +89 -> +-90; perpendicular 0 and 90 -> NaN (undefined!)
    assert abs(abs(windowing._axial_mean_deg([-89.0, 89.0])) - 90.0) < 1e-9
    assert math.isnan(windowing._axial_mean_deg([0.0, 90.0]))

    # Stale full-trial features & duration_s must NEVER leak into a 20 s windowed table
    full_feat_records = records.with_columns(
        [
            pl.lit(60.0).alias("duration_s"),
            pl.lit(6000).alias("n_samples"),
            pl.lit(99.9).alias("cogv_rms_ap"),
            pl.lit(88.8).alias("com_rms_ap"),
        ]
    )
    w20 = windowing.compute_windowed_features(full_feat_records, cop, window_s=20.0, mode="first", preset="core")
    assert "cogv_rms_ap" not in w20.columns
    assert "com_rms_ap" not in w20.columns
    assert float(w20["duration_s"][0]) == 20.0
    assert int(w20["n_samples"][0]) == 2000
    assert float(w20.filter(pl.col("record_id") == "r_long")["full_trial_duration_s"][0]) == 60.0


def test_tk01_windowed_features_drops_stale_transformed_and_derived_columns() -> None:
    """TK-01: full-trial normalized, log-transformed, namespaced, ratio, and user-derived features never survive windowing."""
    from ihds_balance import features as feat

    fs = 100.0
    n = 200
    t = np.arange(n, dtype=np.float64) / fs
    # First 1 s oscillates [-1, +1] mm (range=2); second 1 s oscillates [-9, +9] mm (full range=18)
    ap = np.concatenate([np.sin(2.0 * np.pi * 5.0 * t[:100]), 9.0 * np.sin(2.0 * np.pi * 5.0 * t[100:])])
    ap[25] = 1.0
    ap[75] = -1.0
    ap[125] = 9.0
    ap[175] = -9.0
    ml = np.zeros(n, dtype=np.float64)
    cop = pl.DataFrame({"record_id": ["r1"] * n, "sample": np.arange(n), "time": t, "cop_ml": ml, "cop_ap": ap})

    base_rec = pl.DataFrame(
        {
            "record_id": ["r1"],
            "dataset": ["synth"],
            "height_m": [1.0],
            "cop_range_ap": [18.0],
            "prieto96__cop_rms_ap": [99.0],
            "cop_rms_ap_romberg": [1.5],
            "user_custom_derived": [123.4],
        }
    )
    enriched = feat.anthropometric_normalize(feat.log_transform_features(base_rec))
    assert "cop_range_ap_norm_h" in enriched.columns and "cop_range_ap_log" in enriched.columns

    w1 = windowing.compute_windowed_features(enriched, cop, window_s=1.0, fs=fs, mode="first", preset="core")
    assert math.isclose(float(w1["cop_range_ap"][0]), 2.0, abs_tol=0.05)
    for forbidden in (
        "cop_range_ap_norm_h",
        "cop_range_ap_log",
        "prieto96__cop_rms_ap",
        "cop_rms_ap_romberg",
        "user_custom_derived",
    ):
        assert forbidden not in w1.columns, f"Stale full-trial column {forbidden!r} leaked into windowed output!"
    # Canonical metadata like height_m IS preserved so user can re-normalize cleanly after windowing
    assert "height_m" in w1.columns
    re_norm = feat.anthropometric_normalize(w1)
    assert math.isclose(float(re_norm["cop_range_ap_norm_h"][0]), 0.002, abs_tol=1e-4)

    # Explicit keep_metadata_cols lets caller carry a known non-feature custom metadata column
    w1_keep = windowing.compute_windowed_features(
        enriched, cop, window_s=1.0, fs=fs, mode="first", keep_metadata_cols=["user_custom_derived"]
    )
    assert "user_custom_derived" in w1_keep.columns


def test_tk09_c3_nonintegral_clock_per_window_ml_and_on_error_nan() -> None:
    """TK-09 & C-3: reject non-integral sample indices, keep clean windows despite later NULLs, handle NaN & on_error."""
    # Non-integral sample coordinates [0, 0.1, 2.9, 3] without timestamps MUST fail clock validation
    bad_idx = pl.DataFrame(
        {
            "record_id": ["r1"] * 4,
            "sample": [0.0, 0.1, 2.9, 3.0],
            "cop_ml": [0.0, 1.0, 0.0, -1.0],
            "cop_ap": [0.0, 1.0, 0.0, -1.0],
        }
    )
    with pytest.raises(ValueError, match="non-integral"):
        windowing.slice_signals(bad_idx, window_s=0.02, fs=100.0, validate_clock=True)

    # 300 samples at 100 Hz: clean first 1 s has ML range=2.0; NULL at sample 299 outside first window must NOT drop ML!
    fs = 100.0
    t = np.arange(300, dtype=np.float64) / fs
    ml_vals: list[float | None] = [float(np.sin(2.0 * np.pi * 2.0 * ti)) for ti in t]
    ml_vals[12] = 1.0
    ml_vals[37] = -1.0
    ml_vals[299] = None
    ap_vals = [float(2.0 * np.cos(2.0 * np.pi * 2.0 * ti)) for ti in t]
    cop_tail_null = pl.DataFrame(
        {
            "record_id": ["r_ok"] * 300,
            "sample": np.arange(300, dtype=np.int64),
            "time": t,
            "cop_ml": pl.Series(ml_vals, dtype=pl.Float64),
            "cop_ap": pl.Series(ap_vals, dtype=pl.Float64),
        }
    )
    rec = pl.DataFrame({"record_id": ["r_ok"]})
    w_first = windowing.compute_windowed_features(rec, cop_tail_null, window_s=1.0, fs=fs, mode="first", preset="core")
    assert w_first["cop_range_ml"][0] is not None
    assert math.isclose(float(w_first["cop_range_ml"][0]), 2.0, abs_tol=0.05)

    # C-3: NaN in cop_ap includes record_id when on_error="raise", and skips bad record cleanly when on_error="skip"
    ap_nan = list(ap_vals)
    ap_nan[10] = float("nan")
    cop_two = pl.concat(
        [
            cop_tail_null,
            pl.DataFrame(
                {
                    "record_id": ["r_bad_nan"] * 300,
                    "sample": np.arange(300, dtype=np.int64),
                    "time": t,
                    "cop_ml": pl.Series([0.1] * 300, dtype=pl.Float64),
                    "cop_ap": pl.Series(ap_nan, dtype=pl.Float64),
                }
            ),
        ]
    )
    recs2 = pl.DataFrame({"record_id": ["r_ok", "r_bad_nan"]})
    with pytest.raises(ValueError, match="r_bad_nan"):
        windowing.compute_windowed_features(recs2, cop_two, window_s=1.0, fs=fs, mode="first", on_error="raise")
    with pytest.warns(UserWarning, match="r_bad_nan"):
        w_skip = windowing.compute_windowed_features(recs2, cop_two, window_s=1.0, fs=fs, mode="first", on_error="skip")
    assert w_skip["record_id"].to_list() == ["r_ok"]


def test_audit_5_boari21_v1_and_rebuilt_never_report_bogus_absolute_cop_mean() -> None:
    """Audit #5: compute_windowed_features suppresses bogus absolute COP positions for upstream-centered boari21 in BOTH v1.0.0 and rebuilt tables."""
    fs = 100.0
    n = 3000
    t = np.arange(n, dtype=np.float64) / fs
    cop = pl.DataFrame(
        {
            "record_id": ["boari21__t1"] * n + ["santos16__t1"] * n,
            "sample": np.concatenate([np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64)]),
            "time": np.concatenate([t, t]),
            "cop_ml": np.concatenate([np.sin(t) + 0.5, np.sin(t) + 0.5]),
            "cop_ap": np.concatenate([np.cos(t) - 0.8, np.cos(t) - 0.8]),
        }
    )
    # 1. v1.0.0-style records: no raw_cop_centered_upstream column, numeric raw_cop_mean_* populated on boari21
    recs_v1 = pl.DataFrame(
        {
            "record_id": ["boari21__t1", "santos16__t1"],
            "dataset": ["boari21", "santos16"],
            "raw_cop_mean_ml_mm": [0.12, 10.0],
            "raw_cop_mean_ap_mm": [-0.50, 20.0],
        }
    )
    w_v1 = windowing.compute_windowed_features(recs_v1, cop, window_s=20.0, fs=fs, mode="first", preset="yamamoto15")
    by_rid_v1 = {r["record_id"]: r for r in w_v1.iter_rows(named=True)}
    assert by_rid_v1["boari21__t1"]["cop_raw_cop_mean_ml"] is None
    assert by_rid_v1["boari21__t1"]["cop_raw_cop_mean_ap"] is None
    # Codex #11: metadata raw_cop_mean_*_mm MUST also be suppressed & cop_upstream_centered exposed!
    assert by_rid_v1["boari21__t1"]["cop_upstream_centered"] is True
    assert by_rid_v1["boari21__t1"]["raw_cop_mean_ml_mm"] is None
    assert by_rid_v1["boari21__t1"]["raw_cop_mean_ap_mm"] is None
    assert by_rid_v1["santos16__t1"]["cop_upstream_centered"] is False
    assert by_rid_v1["santos16__t1"]["raw_cop_mean_ml_mm"] == 10.0
    assert by_rid_v1["santos16__t1"]["raw_cop_mean_ap_mm"] == 20.0
    assert by_rid_v1["santos16__t1"]["cop_raw_cop_mean_ml"] is not None
    assert by_rid_v1["santos16__t1"]["cop_raw_cop_mean_ap"] is not None

    # 2. Rebuilt-style records: raw_cop_centered_upstream=True & NULL raw means
    recs_v2 = recs_v1.with_columns(
        pl.Series("raw_cop_centered_upstream", [True, False]),
        pl.Series("raw_cop_mean_ml_mm", [None, 10.0], dtype=pl.Float64),
        pl.Series("raw_cop_mean_ap_mm", [None, 20.0], dtype=pl.Float64),
    )
    w_v2 = windowing.compute_windowed_features(recs_v2, cop, window_s=20.0, fs=fs, mode="first", preset="yamamoto15")
    by_rid_v2 = {r["record_id"]: r for r in w_v2.iter_rows(named=True)}
    assert by_rid_v2["boari21__t1"]["cop_raw_cop_mean_ml"] is None
    assert by_rid_v2["boari21__t1"]["cop_raw_cop_mean_ap"] is None
    assert math.isclose(
        float(by_rid_v2["santos16__t1"]["cop_raw_cop_mean_ap"]),
        float(by_rid_v1["santos16__t1"]["cop_raw_cop_mean_ap"]),
        rel_tol=1e-12,
    )


def test_tk05_windowed_quijoux21_uses_scalar_mean_for_absolute_angle() -> None:
    """TK-05 / C-6: quijoux21 non-overlapping window aggregation uses scalar mean on cop_ellipse_angle_abs_deg."""
    fs = 100.0
    n = 2000  # two 10 s windows: window 0 oriented along AP (~0 deg), window 1 along ML (~90 deg)
    t = np.arange(n, dtype=np.float64) / fs
    ml = np.concatenate([0.1 * np.sin(2 * np.pi * 0.5 * t[:1000]), 10.0 * np.sin(2 * np.pi * 0.5 * t[1000:])])
    ap = np.concatenate([10.0 * np.sin(2 * np.pi * 0.5 * t[:1000]), 0.1 * np.sin(2 * np.pi * 0.5 * t[1000:])])
    cop = pl.DataFrame({"record_id": ["r1"] * n, "sample": np.arange(n), "time": t, "cop_ml": ml, "cop_ap": ap})
    rec = pl.DataFrame({"record_id": ["r1"]})
    w_q = windowing.compute_windowed_features(rec, cop, window_s=10.0, fs=fs, mode="non_overlapping_mean", preset="quijoux21")
    # Axial mean of 0 and 90 would be NaN; scalar mean of absolute [0, 90] angles is ~45 deg!
    assert "cop_ellipse_angle_abs_deg" in w_q.columns
    ang = float(w_q["cop_ellipse_angle_abs_deg"][0])
    assert math.isfinite(ang) and math.isclose(ang, 45.0, abs_tol=2.0)


def test_claude_a3_a6_a7_lazy_slice_mode_validation_and_dup_records() -> None:
    """Claude A-3 (lazy slice_signals with record_ids), A-6 (eager mode validation), A-7 (duplicate record_id dedup)."""
    fs = 100.0
    n = 2500
    t = np.arange(n, dtype=np.float64) / fs
    cop = pl.DataFrame(
        {
            "record_id": ["r1"] * n + ["r2"] * n,
            "sample": np.concatenate([np.arange(n, dtype=np.int64), np.arange(n, dtype=np.int64)]),
            "time": np.concatenate([t, t]),
            "cop_ml": np.concatenate([np.sin(t), np.sin(2 * t)]),
            "cop_ap": np.concatenate([np.cos(t), np.cos(2 * t)]),
        }
    )
    sliced = windowing.slice_signals(cop.lazy(), window_s=10.0, fs=fs, record_ids=["r2"])
    assert sliced["record_id"].unique().to_list() == ["r2"]
    assert sliced.height == 1000
    sliced_str = windowing.slice_signals(cop.lazy(), window_s=10.0, fs=fs, record_ids="r2")  # type: ignore[arg-type]
    assert sliced_str["record_id"].unique().to_list() == ["r2"]
    assert sliced_str.height == 1000

    recs_short = pl.DataFrame({"record_id": ["r1"]})
    with pytest.raises(ValueError, match="Unknown windowing mode"):
        windowing.compute_windowed_features(recs_short, cop.head(100), window_s=20.0, fs=fs, mode="bogus")  # type: ignore[arg-type]

    recs_dup = pl.DataFrame({"record_id": ["r1", "r1", "r2"], "dataset": ["d1", "d1", "d1"]})
    w_out = windowing.compute_windowed_features(recs_dup, cop, window_s=10.0, fs=fs, mode="first", preset="core")
    assert w_out.height == 2
    assert sorted(w_out["record_id"].to_list()) == ["r1", "r2"]
