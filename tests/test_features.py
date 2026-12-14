"""Unit tests for ihds_balance.features (core v1.0.0 parity + Phase T2 flat analytical suite)."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest

from ihds_balance import features as feat

REPO = Path(__file__).resolve().parents[1]


def test_1d_and_2d_sway_features_analytical() -> None:
    fs = 100.0
    n = 6000
    t = np.arange(n) / fs
    ap = 10.0 * np.sin(2.0 * np.pi * 1.0 * t)
    ml = 4.0 * np.cos(2.0 * np.pi * 1.0 * t)

    f2 = feat.compute_planar_sway_features(ml, ap, fs, prefix="cop")
    assert math.isclose(f2["cop_rms_ap"], 10.0 / math.sqrt(2.0), rel_tol=1e-3)  # type: ignore[arg-type]
    assert math.isclose(f2["cop_rms_ml"], 4.0 / math.sqrt(2.0), rel_tol=1e-3)  # type: ignore[arg-type]
    assert math.isclose(f2["cop_range_ap"], 20.0, rel_tol=2e-3)  # type: ignore[arg-type]
    assert math.isclose(f2["cop_f_mean_ap"], 1.0, abs_tol=0.05)  # type: ignore[arg-type]
    assert math.isclose(f2["cop_f_median_ap"], 1.0, abs_tol=0.05)  # type: ignore[arg-type]
    assert math.isclose(abs(f2["cop_ellipse_angle_deg"]), 90.0, abs_tol=1.0)  # type: ignore[arg-type]
    assert math.isclose(f2["cop_sway_area_rate"], math.pi * 4.0 * 10.0, rel_tol=2e-3)  # type: ignore[arg-type]

    # Isotropic circle returns NaN angle consistently in both compute_planar_sway_features and confidence_ellipse
    f_iso = feat.compute_planar_sway_features(5.0 * np.cos(2.0 * np.pi * t), 5.0 * np.sin(2.0 * np.pi * t), fs)
    assert math.isnan(float(f_iso["cop_ellipse_angle_deg"]))  # type: ignore[arg-type]

    f1 = feat.compute_planar_sway_features(None, ap, fs, prefix="cop")
    assert f1["cop_sd_ap"] is not None and f1["cop_sd_ml"] is None and f1["cop_ellipse_area_95"] is None

    g = feat.compute_grf_features(np.full(100, 700.0), np.zeros(100), np.zeros(100))
    assert g["grf_v_mean"] == 700.0 and g["grf_v_sd"] == 0.0
    bad_ml = np.zeros(100)
    bad_ml[5] = np.nan
    with pytest.raises(ValueError, match="grf_ml"):
        feat.compute_grf_features(np.full(100, 700.0), bad_ml, np.zeros(100))

    c01 = np.cos(2.0 * np.pi * 0.1 * t)
    f01 = feat.compute_1d_sway_features(c01, fs, welch_window_s=10.0)
    assert f01["total_power"] > 0.40


def test_santos16_bdsinfocop_velocity_exact_parity(santos16_reference: Path) -> None:
    pub_sig = REPO / "data" / "public_exports" / "santos16" / "santos16__signals.parquet"
    if not pub_sig.is_file():
        if os.environ.get("IHDS_REQUIRE_ALL_RELEASES", "").lower() in {"1", "true", "yes"}:
            pytest.fail(f"Missing required public signal table: {pub_sig}")
        pytest.skip(f"Public signal table unavailable: {pub_sig}")

    with santos16_reference.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))[:10]

    con = duckdb.connect()
    max_rel_err = 0.0
    for r in rows:
        tid = r["Trial"]
        ref_velo_cm_s = float(r["COPvelo"])
        d = con.sql(
            f"SELECT cop_x, cop_y FROM read_parquet('{pub_sig}') WHERE trial = '{tid}' ORDER BY time"
        ).fetchnumpy()
        f = feat.compute_planar_sway_features(d["cop_y"] * 10.0, d["cop_x"] * 10.0, 100.0, duration_mode="n_over_fs")
        obs_cm_s = float(f["cop_mean_vel_2d"]) / 10.0  # type: ignore[arg-type]
        rel = abs(obs_cm_s - ref_velo_cm_s) / ref_velo_cm_s
        max_rel_err = max(max_rel_err, rel)
    assert max_rel_err < 1e-12


def test_positional_ellipse_and_quijoux_velocity_peaks() -> None:
    fs = 100.0
    t = np.arange(6000, dtype=np.float64) / fs
    ml = 4.0 * np.cos(2.0 * np.pi * 0.5 * t)
    ap = 10.0 * np.sin(2.0 * np.pi * 0.5 * t)

    assert math.isclose(feat.rms_distance(ap), 10.0 / math.sqrt(2.0), rel_tol=1e-3)
    assert math.isclose(feat.sway_range_2d(ml, ap), 20.0, rel_tol=1e-3)
    assert math.isclose(feat.range_ratio(ml, ap, orientation="ml_over_ap"), 0.4, rel_tol=1e-3)
    assert math.isclose(feat.range_ratio(ml, ap, orientation="ap_over_ml"), 2.5, rel_tol=1e-3)

    e_chi2 = feat.confidence_ellipse(ml, ap, method="chi2", angle_mode="signed_ml")
    e_fdist = feat.confidence_ellipse(ml, ap, method="f_dist", angle_mode="abs_ml")
    e_fpred = feat.confidence_ellipse(ml, ap, method="f_dist_pred", angle_mode="abs_principal_ap")
    assert math.isclose(e_chi2["area"], e_fdist["area"], rel_tol=2e-3)
    assert math.isclose(e_fpred["area"], e_fdist["area"], rel_tol=2e-3)
    assert math.isclose(e_fpred["angle_deg"], 0.0, abs_tol=0.5)

    # Quijoux Definition 4 velocity peaks: double-humped positive excursion between zero crossings
    # has ONE maximal peak of 3.0 (not mean of [3, 2, 3] = 2.667)!
    v_prof = np.array([-1.0, -2.0, -1.0, 0.0, 1.0, 3.0, 2.0, 3.0, 1.0, 0.0, -1.0, -4.0, -1.0, 0.0, 1.0], dtype=np.float64)
    # Integrate to position so forward diff recovers v_prof exactly (fs = 1.0)
    pos = np.concatenate([[0.0], np.cumsum(v_prof)])
    vp = feat.velocity_peaks(pos, fs=1.0, vel_method="forward", peak_mode="between_zero_crossings")
    assert math.isclose(vp["pos_peak_mean"], 3.0, rel_tol=1e-12)
    assert math.isclose(vp["neg_peak_mean"], 4.0, rel_tol=1e-12)

    # Pure 1 Hz sine has constant crossing intervals -> Gamma fit returns NaN cleanly (never crashes!)
    gam_sine = feat.velocity_crossing_gamma_fit(ap, fs, vel_method="central")
    assert math.isnan(gam_sine["alpha"]) and math.isnan(gam_sine["beta"])


def test_sda_interior_crossover_and_lag_support_guards() -> None:
    fs = 100.0
    # Construct synthetic MSD curve with KNOWN exact interior crossover at tc = 1.1 s (strictly inside [0.3, 2.5])
    lags = np.arange(1, 2001, dtype=np.float64) / fs  # up to 20 s (60 s trial)
    tc_true = 1.1
    hs_true, hl_true = 0.85, 0.15
    msd_c_true = 25.0
    msd_vals = np.where(
        lags <= tc_true,
        msd_c_true * (lags / tc_true) ** (2.0 * hs_true),
        msd_c_true * (lags / tc_true) ** (2.0 * hl_true),
    )
    msd = np.concatenate([[0.0], msd_vals])
    res = feat._sda_from_msd(msd, fs, duration_s=60.0, method="quijoux_log", fit_mode="continuous")
    assert math.isclose(res["tc"], tc_true, rel_tol=0.05)
    assert math.isclose(res["Hs"], hs_true, abs_tol=0.02)
    assert math.isclose(res["Hl"], hl_true, abs_tol=0.02)
    assert math.isclose(res["msd_c"], msd_c_true, rel_tol=0.05)

    # FFT MSD exact bit-level equivalence with direct calculation
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(0.0, 0.2, 6000))
    msd_fft = feat._msd_fft_1d(x, 120)
    msd_dir = np.array([0.0] + [float(np.mean((x[k:] - x[:-k]) ** 2)) for k in range(1, 121)])
    np.testing.assert_allclose(msd_fft, msd_dir, rtol=1e-10, atol=1e-12)

    # yamamoto_linear MUST return NaN when max_lag_s < 10.0 (incomplete long-term support!)
    res_trunc = feat.stabilogram_diffusion(x, fs, method="yamamoto_linear", max_lag_s=3.0)
    assert math.isnan(res_trunc["Dl"]) and math.isnan(res_trunc["Ds"])


def test_dfa_sampen_and_mse() -> None:
    rng = np.random.default_rng(42)
    white = rng.normal(0.0, 1.0, 2048)
    brown = np.cumsum(white)
    assert 0.35 < feat.detrended_fluctuation_analysis(white)["alpha"] < 0.65
    assert 1.35 < feat.detrended_fluctuation_analysis(brown)["alpha"] < 1.65

    t = np.arange(1000, dtype=np.float64) / 100.0
    assert feat.sample_entropy(np.sin(2.0 * np.pi * 0.5 * t)) < 0.3
    assert feat.sample_entropy(white[:1000]) > 1.5
    assert math.isfinite(feat.multiscale_entropy(white, max_scale=5)["complexity_index"])


def test_complete_feature_metadata_schemas_unit_conversion_and_ratios() -> None:
    fs = 100.0
    rng = np.random.default_rng(99)
    t = np.arange(6000, dtype=np.float64) / fs
    ml = 4.0 * np.sin(2.0 * np.pi * 0.3 * t) + rng.normal(0.0, 0.3, len(t))
    ap = 7.0 * np.cos(2.0 * np.pi * 0.4 * t) + rng.normal(0.0, 0.4, len(t))

    # Assert 100% FEATURE_METADATA coverage AND exact 2D vs AP-only schema parity for EVERY preset!
    for preset in ("core", "prieto96", "quijoux21", "yamamoto15", "nonlinear", "all"):
        res2 = feat.compute_features(ml, ap, fs, preset=preset)  # type: ignore[arg-type]
        res1 = feat.compute_features(None, ap, fs, preset=preset)  # type: ignore[arg-type]
        assert set(res1.keys()) == set(res2.keys()), f"Schema mismatch between 2D and AP-only for preset={preset}"
        missing_meta = [k for k in res2.keys() if feat.get_feature_metadata(k) is None]
        assert not missing_meta, f"Missing FEATURE_METADATA entries for preset={preset}: {missing_meta}"

    # Assert prieto96 is included in preset="all"
    res_all = feat.compute_features(ml, ap, fs, preset="all")
    assert any(k.startswith("prieto96__") for k in res_all)

    # yamamoto15 log_transform=True applies base-10 log, renames with _log10, and does NOT fake raw_cop_mean
    y_raw = feat.compute_features(ml, ap, fs, preset="yamamoto15")
    y_log = feat.compute_features(ml, ap, fs, preset="yamamoto15", log_transform=True)
    assert y_raw["cop_raw_cop_mean_ap"] is None
    assert "cop_rms_ap_log10" in y_log and "cop_rms_ap" not in y_log
    assert math.isclose(float(y_log["cop_rms_ap_log10"]), math.log10(float(y_raw["cop_rms_ap"])), rel_tol=1e-12)  # type: ignore[arg-type]
    # Converted _log10 key MUST NOT be scaled by unit conversion
    y_log_cm = feat.convert_feature_units(y_log, to_length_unit="cm")
    assert y_log_cm["cop_rms_ap_log10"] == y_log["cop_rms_ap_log10"]

    # Nyquist spectral quantile clamp: alternating signal at fs=100 Hz must never exceed 50 Hz
    alt = np.tile([1.0, -1.0], 500)
    sp_alt = feat.spectral_summary(alt, fs=100.0)
    assert sp_alt["f95"] <= 50.0 + 1e-12
    assert sp_alt["f50"] <= sp_alt["f80"] <= sp_alt["f95"] <= 50.0 + 1e-12
    w_alt = feat.compute_1d_sway_features(alt, fs=100.0)
    assert w_alt["f95"] <= 50.0 + 1e-12

    # Unit conversion: converts cop_*, com_*, cogv_* (including com_sd_v); leaves derived & GRF untouched!
    mixed_d = {
        "cop_rms_ap": 10.0,
        "com_rms_ap": 10.0,
        "cogv_rms_ap": 10.0,
        "com_sd_v": 10.0,
        "cop_sdc_mean_md": 10.0,
        "cop_ellipse_area_95": 100.0,
        "com_ellipse_area_95": 100.0,
        "cop_length_over_area": 1.0,
        "cop_sd_ap_romberg": 2.0,
        "cop_rms_ap_norm_h": 0.01,
        "cop_ellipse_area_95_log": 4.6,
        "grf_v_sd": 10.0,
        "grf_v_sd_pct_bw": 1.5,
    }
    conv = feat.convert_feature_units(mixed_d, to_length_unit="cm")
    assert isinstance(conv, dict)
    assert math.isclose(conv["cop_rms_ap"], 1.0)
    assert math.isclose(conv["com_rms_ap"], 1.0)
    assert math.isclose(conv["cogv_rms_ap"], 1.0)
    assert math.isclose(conv["com_sd_v"], 1.0)
    assert math.isclose(conv["cop_sdc_mean_md"], 1.0)
    assert math.isclose(conv["cop_ellipse_area_95"], 1.0)
    assert math.isclose(conv["com_ellipse_area_95"], 1.0)
    assert math.isclose(conv["cop_length_over_area"], 10.0)
    # Untouched derived & GRF keys!
    assert conv["cop_sd_ap_romberg"] == 2.0
    assert conv["cop_rms_ap_norm_h"] == 0.01
    assert conv["cop_ellipse_area_95_log"] == 4.6
    assert conv["grf_v_sd"] == 10.0
    assert conv["grf_v_sd_pct_bw"] == 1.5

    # Paired Romberg quotient with NULL medication_state MUST pair (nulls_equal=True) and skip angles!
    tbl = pl.DataFrame(
        {
            "subject_id": ["s1", "s1"],
            "dataset": ["santos16", "santos16"],
            "vision": ["open", "closed"],
            "surface": ["rigid", "rigid"],
            "medication_state": pl.Series([None, None], dtype=pl.Utf8),
            "cop_rms_ap": [5.0, 10.0],
            "cop_ellipse_angle_deg": [-30.0, 45.0],
        }
    )
    rq = feat.romberg_quotient(tbl)
    assert rq.height == 1
    assert math.isclose(float(rq["cop_rms_ap_romberg"][0]), 2.0)
    assert "cop_ellipse_angle_deg_romberg" not in rq.columns

    # Explicit missing `by` column must raise ValueError; boari21 without medication_state warns
    with pytest.raises(ValueError, match="not found in DataFrame"):
        feat.romberg_quotient(tbl, by=("dataset", "surface", "missing_stratum"))
    boari_tbl = tbl.drop("medication_state").with_columns(pl.lit("boari21").alias("dataset"))
    with pytest.warns(UserWarning, match="boari21"):
        feat.romberg_quotient(boari_tbl)


def test_c1_2d_sda_brownian_walk_planar_diffusion_matches_1d() -> None:
    """Audit #6: verify Yamamoto 2015 planar MSD = 2*D*dt (default) AND Collins & De Luca 4*D*dt (explicit)."""
    rng = np.random.default_rng(7)
    fs = 100.0
    dt = 1.0 / fs
    d_true = 2.0  # mm^2 / s per axis (so planar MSD(dt) = 4 * d_true * dt)
    sigma = math.sqrt(2.0 * d_true * dt)
    ds_1d_vals, ds_2d_yam, ds_2d_col = [], [], []
    for _ in range(12):
        n = 6000  # 60 s
        ml = np.cumsum(rng.normal(0.0, sigma, n))
        ap = np.cumsum(rng.normal(0.0, sigma, n))
        s1_ml = feat.stabilogram_diffusion(ml, fs, method="yamamoto_linear")
        s1_ap = feat.stabilogram_diffusion(ap, fs, method="yamamoto_linear")
        s2_yam = feat.stabilogram_diffusion_2d(ml, ap, fs, method="yamamoto_linear", planar_convention="yamamoto_2d")
        s2_col = feat.stabilogram_diffusion_2d(ml, ap, fs, method="yamamoto_linear", planar_convention="collins_4d")
        ds_1d_vals.append(s1_ml["Ds"] + s1_ap["Ds"])
        ds_2d_yam.append(s2_yam["Ds"])
        ds_2d_col.append(s2_col["Ds"])
        assert math.isclose(s2_yam["slope_s"], 2.0 * s2_yam["Hs"], rel_tol=1e-12)
        assert math.isclose(s2_yam["slope_l"], 2.0 * s2_yam["Hl"], rel_tol=1e-12)
    # Yamamoto (2015) supplement pp. 14-15: <dCoP^2> = 2 * D * dt => D_2D == D_ML + D_AP == 2 * d_true
    assert math.isclose(float(np.mean(ds_2d_yam)), float(np.mean(ds_1d_vals)), rel_tol=1e-9)
    assert math.isclose(float(np.mean(ds_2d_yam)), 2.0 * d_true, rel_tol=0.10)
    # Collins & De Luca (1993): <dr^2> = 4 * D * dt => D_2D == 0.5 * (D_ML + D_AP) == d_true
    assert math.isclose(float(np.mean(ds_2d_col)), 0.5 * float(np.mean(ds_1d_vals)), rel_tol=1e-9)
    assert math.isclose(float(np.mean(ds_2d_col)), d_true, rel_tol=0.10)

    # Independent regression check on a known planar MSD curve + Yamamoto log-log slope parity
    s_log_2d = feat.stabilogram_diffusion_2d(ml, ap, fs, method="yamamoto_log")
    assert math.isclose(s_log_2d["slope_s"], 2.0 * s_log_2d["Hs"], rel_tol=1e-12)
    assert math.isclose(s_log_2d["slope_l"], 2.0 * s_log_2d["Hl"], rel_tol=1e-12)
    y_out = feat.compute_features(ml, ap, fs, preset="yamamoto15")
    assert math.isclose(y_out["cop_sda_lin_ds_2d"], s2_yam["Ds"], rel_tol=1e-12)
    assert math.isclose(y_out["cop_sda_log_slope_s_2d"], s_log_2d["slope_s"], rel_tol=1e-12)
    assert math.isclose(y_out["cop_sda_log_slope_l_2d"], s_log_2d["slope_l"], rel_tol=1e-12)


def test_tk04_yamamoto15_log_transform_mask_and_metadata() -> None:
    """TK-04: yamamoto15 log_transform=True transforms only Table 1 log indices and preserves metadata on all keys."""
    rng = np.random.default_rng(99)
    fs = 100.0
    t = np.arange(6000, dtype=np.float64) / fs
    ml = 3.0 * np.sin(2.0 * np.pi * 0.25 * t) + rng.normal(0.0, 0.4, len(t))
    ap = 5.0 * np.cos(2.0 * np.pi * 0.35 * t) + rng.normal(0.0, 0.5, len(t))

    y_log = feat.compute_features(ml, ap, fs, preset="yamamoto15", log_transform=True)
    # Natural-scale metrics MUST NOT be log-transformed or dropped (including Yamamoto Table 1 SDA #43-#66!)
    for natural_key in (
        "cop_f50_ap",
        "cop_f95_ap",
        "cop_mfreq_ap",
        "cop_vel_gamma_beta_ap",
        "cop_sdc_mt3",
        "cop_sdc_mp3",
        "cop_sdc_md3",
        "cop_sda_lin_ds_ap",
        "cop_sda_lin_dl_2d",
        "cop_sda_lin_tc_ap",
        "cop_sda_lin_msd_c_2d",
        "cop_sda_lin_hs_ap",
        "cop_sda_log_slope_s_2d",
        "cop_sda_log_slope_l_2d",
        "cop_sda_log_msd_c_2d",
        "cop_ellipse_angle_abs_deg",
    ):
        assert natural_key in y_log, f"Expected natural-scale key {natural_key}"
        assert f"{natural_key}_log10" not in y_log, f"Natural-scale key {natural_key} must not be log10-transformed"

    # Log10-transformed metrics MUST have metadata entries
    for log_key in ("cop_rms_ap_log10", "cop_ellipse_area_95_log10", "cop_total_power_ap_log10"):
        assert log_key in y_log
        meta = feat.get_feature_metadata(log_key)
        assert meta is not None and meta["derived"] is True and meta["length_power"] == 0

    # Every single returned key in log_transform=True has metadata
    missing = [k for k in y_log if feat.get_feature_metadata(k) is None]
    assert not missing


def test_api01_convert_feature_units_int_columns_and_log_slope() -> None:
    """API-01: convert_feature_units converts Polars Int64 length columns and shifts cop_sdc_log_slope_mp."""
    df_int = pl.DataFrame(
        {
            "cop_range_ap": pl.Series([10, 20], dtype=pl.Int64),
            "cop_sdc_log_slope_mp": pl.Series([0.0, -1.0], dtype=pl.Float64),
            "cop_range_ap_log": pl.Series([2.3, 3.0], dtype=pl.Float64),
        }
    )
    out_cm = feat.convert_feature_units(df_int, to_length_unit="cm")
    assert isinstance(out_cm, pl.DataFrame)
    assert math.isclose(float(out_cm["cop_range_ap"][0]), 1.0)
    assert math.isclose(float(out_cm["cop_range_ap"][1]), 2.0)
    # 1 s/mm (log10=0) == 10 s/cm (log10=+1)
    assert math.isclose(float(out_cm["cop_sdc_log_slope_mp"][0]), 1.0, abs_tol=1e-12)
    assert math.isclose(float(out_cm["cop_sdc_log_slope_mp"][1]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(out_cm["cop_range_ap_log"][0]), 2.3)

    d_cm = feat.convert_feature_units({"cop_range_ap": 10, "cop_sdc_log_slope_mp": 0.0}, to_length_unit="cm")
    assert isinstance(d_cm, dict)
    assert math.isclose(d_cm["cop_range_ap"], 1.0)
    assert math.isclose(d_cm["cop_sdc_log_slope_mp"], 1.0, abs_tol=1e-12)


def test_tk06_analytic_velocity_crossings_and_fractal_dimension() -> None:
    """TK-06: deterministic analytic checks for velocity zero-crossings and fractal dimension."""
    fs = 100.0
    t = np.arange(1000, dtype=np.float64) / fs  # 10 s
    # Pure 1 Hz sine wave has 2 velocity extrema (zero crossings of dy/dt) per cycle -> ~20 over 10 s
    x = 10.0 * np.sin(2.0 * np.pi * 1.0 * t)
    zc = feat.velocity_zero_crossings(x, fs, vel_method="central")
    assert 19 <= zc <= 21
    # Straight-line trajectory has Prieto fractal dimension == 1.0
    line_ml = np.linspace(-5.0, 5.0, 500)
    line_ap = np.linspace(-5.0, 5.0, 500)
    fd_line = feat.fractal_dimension(line_ml, line_ap, method="prieto_pd")
    assert math.isclose(fd_line, 1.0, abs_tol=1e-9)


def test_audit_11_12_prieto_option_parity_and_derived_units_log_bases() -> None:
    """Audit #11 (Prieto96 duration/Welch parity) & Audit #12 (derived log bases and height-normalized inverse-time units)."""
    # Audit #11: Prieto96 preset must forward duration_mode and welch_window_s identically to flat functions
    ap = np.arange(10.0, dtype=np.float64) ** 2
    ml = np.linspace(-3.0, 3.0, 10, dtype=np.float64)
    fs = 10.0
    for dmode in ("n_over_fs", "n_minus_1_over_fs"):
        for wwin in (0.4, 0.8):
            p = feat.compute_features(ml, ap, fs, preset="prieto96", duration_mode=dmode, welch_window_s=wwin)
            mf = feat.mean_frequency(ml, ap, fs, method="prieto96", duration_mode=dmode)
            sp_ap = feat.spectral_summary(ap, fs, method="core", welch_window_s=wwin)
            sp_ml = feat.spectral_summary(ml, fs, method="core", welch_window_s=wwin)
            assert math.isclose(p["cop_mfreq_ap"], mf["mfreq_ap"], rel_tol=1e-12)
            assert math.isclose(p["cop_mfreq_ml"], mf["mfreq_ml"], rel_tol=1e-12)
            assert math.isclose(p["cop_mfreq_2d"], mf["mfreq_2d"], rel_tol=1e-12)
            assert math.isclose(p["cop_f_centroid_ap"], sp_ap["f_centroid"], rel_tol=1e-12)
            assert math.isclose(p["cop_f_centroid_ml"], sp_ml["f_centroid"], rel_tol=1e-12)

    # Audit #12a: log_transform_features base="10" defaults to "_log10" with matching log10 metadata; mismatches raise
    df = pl.DataFrame(
        {
            "height_m": [2.0],
            "cop_rms_ap": [100.0],
            "cop_mean_vel_2d": [20.0],
            "cop_ellipse_area_95": [400.0],
            "cop_sway_area_rate": [80.0],
        }
    )
    df_l10 = feat.log_transform_features(df, cols=["cop_rms_ap"], base="10")
    assert "cop_rms_ap_log10" in df_l10.columns and "cop_rms_ap_log" not in df_l10.columns
    assert math.isclose(float(df_l10["cop_rms_ap_log10"][0]), 2.0, abs_tol=1e-12)
    m10 = feat.get_feature_metadata("cop_rms_ap_log10")
    assert m10 is not None and m10["unit"] == "log10(mm)" and m10["log_base"] == "10"
    df_ln = feat.log_transform_features(df, cols=["cop_rms_ap"], base="e")
    assert "cop_rms_ap_log" in df_ln.columns
    assert math.isclose(float(df_ln["cop_rms_ap_log"][0]), math.log(100.0), abs_tol=1e-12)
    me = feat.get_feature_metadata("cop_rms_ap_log")
    assert me is not None and me["unit"] == "ln(mm)" and me["log_base"] == "e"
    with pytest.raises(ValueError, match="Incompatible base"):
        feat.log_transform_features(df, cols=["cop_rms_ap"], base="10", suffix="_log")

    # Audit #12b: height-normalized velocity (mm/s / m) and area rate (mm^2/s / m^2) carry inverse-time unit '1/s'
    norm = feat.anthropometric_normalize(df)
    assert {"cop_rms_ap_norm_h", "cop_mean_vel_2d_norm_h", "cop_ellipse_area_95_norm_h2", "cop_sway_area_rate_norm_h2"} <= set(norm.columns)
    assert feat.get_feature_metadata("cop_rms_ap_norm_h")["unit"] == "dimensionless"  # type: ignore[index]
    assert feat.get_feature_metadata("cop_ellipse_area_95_norm_h2")["unit"] == "dimensionless"  # type: ignore[index]
    assert feat.get_feature_metadata("cop_mean_vel_2d_norm_h")["unit"] == "1/s"  # type: ignore[index]
    assert feat.get_feature_metadata("cop_sway_area_rate_norm_h2")["unit"] == "1/s"  # type: ignore[index]


def test_codex_9_10_spectral_density_sum_separation_and_prieto_band() -> None:
    """Codex #9 (distinct density_sum keys/units/df) & #10 (explicit Prieto 0.15-5 Hz band option)."""
    fs = 100.0
    t = np.arange(2000, dtype=np.float64) / fs  # 20 s
    # #9: Pure 1 mm, 1.2 Hz sinusoid -> integrated power ~ 0.5 mm^2 invariant to nfft,
    # whereas density_sum uses distinct *_density_sum keys with mm^2/Hz unit & explicit psd_df_hz/psd_nfft
    x = np.sin(2.0 * np.pi * 1.2 * t)
    sp_int_1k = feat.spectral_summary(x, fs, method="quijoux21", psd_scaling="integrated", nfft=1000)
    sp_int_6k = feat.spectral_summary(x, fs, method="quijoux21", psd_scaling="integrated", nfft=6000)
    assert "total_power" in sp_int_1k and "total_power_density_sum" not in sp_int_1k
    assert abs(sp_int_1k["total_power"] - 0.5) < 0.02
    assert abs(sp_int_6k["total_power"] - 0.5) < 0.02

    sp_den_1k = feat.spectral_summary(x, fs, method="quijoux21", psd_scaling="density_sum", nfft=1000)
    sp_den_6k = feat.spectral_summary(x, fs, method="quijoux21", psd_scaling="density_sum", nfft=6000)
    assert "total_power_density_sum" in sp_den_1k and "total_power" not in sp_den_1k
    assert math.isclose(sp_den_1k["psd_df_hz"], 0.1, rel_tol=1e-9)
    assert math.isclose(sp_den_6k["psd_df_hz"], 100.0 / 6000.0, rel_tol=1e-9)
    assert sp_den_6k["psd_nfft"] == 6000.0
    assert feat.get_feature_metadata("cop_total_power_ap")["unit"] == "mm^2"  # type: ignore[index]
    assert feat.get_feature_metadata("cop_total_power_density_sum_ap")["unit"] == "mm^2/Hz"  # type: ignore[index]

    # #10: Out-of-band 8 Hz dominant component vs 1 Hz component under prieto96 preset
    sig = np.sin(2.0 * np.pi * 1.0 * t) + 3.0 * np.sin(2.0 * np.pi * 8.0 * t)
    p_default = feat.compute_features(sig, sig, fs, preset="prieto96")
    p_strict = feat.compute_features(sig, sig, fs, preset="prieto96", prieto_band_strict=True)
    assert float(p_default["cop_f95_ap"]) > 7.5  # full positive band preserves v1.0.0 behavior
    assert 0.9 <= float(p_strict["cop_f95_ap"]) <= 1.3  # strict 0.15-5 Hz paper band excludes 8 Hz component


def test_b1_b4_b5_b6_b7_sda_default_log_warn_fs_flag_kwargs_and_short_signals() -> None:
    """B-1 (quijoux21 chiari_independent default), B-4 (log unit warning), B-5 (DFA fs_sensitive), B-6 (prieto96 kwargs), B-7 (short SDC NaN)."""
    fs = 100.0
    t = np.arange(2000, dtype=np.float64) / fs
    ml = 3.0 * np.sin(2.0 * np.pi * 0.3 * t) + 0.5 * np.cos(2.0 * np.pi * 1.1 * t)
    ap = 5.0 * np.cos(2.0 * np.pi * 0.25 * t) + 0.6 * np.sin(2.0 * np.pi * 0.9 * t)

    # B-1: quijoux21 default matches chiari_independent (paper-faithful), while continuous remains available
    q_def = feat.compute_features(ml, ap, fs, preset="quijoux21")
    q_chi = feat.compute_features(ml, ap, fs, preset="quijoux21", sda_fit_mode="chiari_independent")
    assert q_def["cop_sda_hs_ap"] == q_chi["cop_sda_hs_ap"]
    assert q_def["cop_sda_tc_ap"] == q_chi["cop_sda_tc_ap"]
    # Both fit modes recover a noise-free two-regime power-law curve in log-log space
    u = np.log10(np.linspace(0.05, 8.0, 200))
    uc_true = math.log10(0.8)
    v = np.where(u <= uc_true, 1.0 + 1.6 * (u - uc_true), 1.0 + 0.3 * (u - uc_true))
    uc_est, b0, s1, s2 = feat._fit_continuous_piecewise_linear(u, v, np.ones_like(u), u[10:-10])
    assert math.isclose(b0, 1.0, abs_tol=0.05) and math.isclose(s1, 1.6, abs_tol=0.05) and math.isclose(s2, 0.3, abs_tol=0.05)
    assert math.isclose(10.0**uc_est, 0.8, rel_tol=0.08)

    # B-4: convert_feature_units warns when pre-logged length-dependent columns are present
    with pytest.warns(UserWarning, match="pre-logged column"):
        out_cm = feat.convert_feature_units({"cop_ellipse_area_95": 100.0, "cop_ellipse_area_95_log10": 2.0}, to_length_unit="cm")
    assert math.isclose(out_cm["cop_ellipse_area_95"], 1.0, rel_tol=1e-12)
    assert out_cm["cop_ellipse_area_95_log10"] == 2.0

    # B-5: DFA alpha flagged fs_sensitive=True
    assert feat.get_feature_metadata("cop_dfa_alpha_ap")["fs_sensitive"] is True  # type: ignore[index]

    # B-6: Unknown kwarg in prieto96 raises TypeError (no silent drop)
    with pytest.raises(TypeError, match="welch_window"):
        feat.compute_features(ml, ap, fs, preset="prieto96", welch_window=5.0)

    # B-7: Short signals (<= 27 samples) degrade gracefully to NaN in quijoux21 & yamamoto15 (never ValueError)
    short_ml = np.linspace(-1.0, 1.0, 20)
    short_ap = np.linspace(-2.0, 2.0, 20)
    q_short = feat.compute_features(short_ml, short_ap, fs, preset="quijoux21")
    y_short = feat.compute_features(short_ml, short_ap, fs, preset="yamamoto15")
    assert math.isnan(float(q_short["cop_sdc_mt"])) and math.isnan(float(y_short["cop_sdc_mt3"]))


def test_s3_s4_s5_s6_s9_c5_known_answers_and_paired_ratios() -> None:
    """Known-answer tests (C-5) plus S-3, S-4, S-5, S-6, and S-9 regressions."""
    import polars as pl
    from scipy import stats

    # C-5: Exact circle of radius R=10 mm: RMS_rd == mean_dist_rd == 10 mm, ellipse_area_95 == pi * chi2(0.95, 2) * var
    fs = 100.0
    n = 3000
    t = np.arange(n, dtype=np.float64) / fs
    r_mm = 10.0
    ml_c = r_mm * np.cos(2.0 * math.pi * 0.5 * t)
    ap_c = r_mm * np.sin(2.0 * math.pi * 0.5 * t)
    assert math.isclose(feat.rms_distance(ml_c, ap_c), r_mm, rel_tol=1e-12)
    assert math.isclose(feat.mean_distance(ml_c, ap_c), r_mm, rel_tol=1e-12)
    ell = feat.confidence_ellipse(ml_c, ap_c, level=0.95, method="chi2")
    var_x = float(np.var(ml_c, ddof=1))
    expected_area = math.pi * float(stats.chi2.ppf(0.95, 2)) * var_x
    assert math.isclose(ell["area"], expected_area, rel_tol=1e-6)

    # S-9: Constant (zero-power) signal returns NaN spectral frequencies (never 0.0 Hz)
    zero_f = feat.compute_1d_sway_features(np.full(500, 5.0), fs)
    assert math.isnan(zero_f["f_mean"]) and math.isnan(zero_f["f_median"]) and math.isnan(zero_f["f95"])
    assert zero_f["total_power"] == 0.0

    # S-4: yamamoto15 spectral_summary_2d defaults to demeaned radial series (planar power <= sum power)
    rng = np.random.default_rng(7)
    x_ml = 3.0 * np.sin(2.0 * math.pi * 0.4 * t) + rng.normal(0.0, 0.5, n)
    x_ap = 6.0 * np.cos(2.0 * math.pi * 0.6 * t) + rng.normal(0.0, 0.7, n)
    sp_rad = feat.spectral_summary_2d(x_ml, x_ap, fs, method="yamamoto15")
    sp_sum = feat.spectral_summary_2d(x_ml, x_ap, fs, method="yamamoto15", planar_mode="sum")
    assert sp_rad["total_power"] < sp_sum["total_power"]

    # S-5: stabilogram_diffusion(method="quijoux_log") and nonlinear preset both default to chiari_independent
    sda_def = feat.stabilogram_diffusion(x_ap, fs, method="quijoux_log")
    sda_chi = feat.stabilogram_diffusion(x_ap, fs, method="quijoux_log", fit_mode="chiari_independent")
    assert math.isclose(sda_def["Hs"], sda_chi["Hs"], rel_tol=1e-12)
    nl = feat.compute_features(x_ml, x_ap, fs, preset="nonlinear")
    assert math.isclose(float(nl["cop_sda_hs_ap"]), sda_chi["Hs"], rel_tol=1e-12)

    # S-6: NaN values in paired ratios are ignored (not treated as max value by median or nulling mean)
    nan_df = pl.DataFrame(
        {
            "dataset": ["d1"] * 6,
            "subject_id": ["s1"] * 6,
            "surface": ["rigid"] * 6,
            "vision": ["open", "open", "open", "closed", "closed", "closed"],
            "cop_rms_ap": [1.0, 1.0, 1.0, 0.8, 1.2, float("nan")],
        }
    )
    rq_med = feat.romberg_quotient(nan_df, feature_cols=["cop_rms_ap"], agg="median")
    rq_mean = feat.romberg_quotient(nan_df, feature_cols=["cop_rms_ap"], agg="mean")
    assert math.isclose(float(rq_med["cop_rms_ap_romberg"][0]), 1.0, rel_tol=1e-12)
    assert math.isclose(float(rq_mean["cop_rms_ap_romberg"][0]), 1.0, rel_tol=1e-12)

    # S-3 & C-5: surface_ratio known answer + warning when multiple condition_raw tasks are pooled
    surf_df = pl.DataFrame(
        {
            "dataset": ["santos16"] * 4,
            "subject_id": ["s1"] * 4,
            "vision": ["open"] * 4,
            "surface": ["rigid", "rigid", "foam", "foam"],
            "condition_raw": ["quiet_a", "quiet_b", "foam_a", "foam_a"],
            "cop_rms_ap": [2.0, 4.0, 6.0, 6.0],
        }
    )
    with pytest.warns(UserWarning, match="pools multiple 'condition_raw' tasks"):
        sr = feat.surface_ratio(surf_df, feature_cols=["cop_rms_ap"], agg="median")
    assert math.isclose(float(sr["cop_rms_ap_surface_ratio"][0]), 2.0, rel_tol=1e-12)

    # Pre-public audit: quijoux21 density_sum schema parity between 2D and AP-only (ml=None)
    t_q = np.arange(3000, dtype=np.float64) / 100.0
    ap_q = 4.0 * np.sin(2.0 * math.pi * 0.4 * t_q) + 1.5 * np.cos(2.0 * math.pi * 1.1 * t_q)
    ml_q = 2.0 * np.cos(2.0 * math.pi * 0.3 * t_q)
    q_2d = feat.compute_features(ml_q, ap_q, 100.0, preset="quijoux21", psd_scaling="density_sum")
    q_1d = feat.compute_features(None, ap_q, 100.0, preset="quijoux21", psd_scaling="density_sum")
    assert set(q_1d.keys()) == set(q_2d.keys())

