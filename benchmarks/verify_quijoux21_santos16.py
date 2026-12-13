"""Literature comparison benchmark: ihds_balance ``quijoux21`` preset vs. Quijoux et al. (2021) Table 7.

Compares the exact Public dataset cohort analyzed in Quijoux et al. (2021, Physiological Reports
9(22):e15067, §2.4.4 / Table 1 / Table 7):
  - Dataset: ``santos16`` (Santos & Duarte, 2016)
  - Selection: ``age_years >= 60.0``, ``vision == "open"``, ``surface == "rigid"``
    (asserted: exact 76 subjects x 3 complete 60 s / 100 Hz trials = 228 trials)
  - Aggregation: mean across each subject's 3 repetitions first, then cross-subject Mean +/- SD in cm.

Reports standardized difference ``(obs - pub) / pub_SD``, SD ratio ``obs_SD / pub_SD``,
raw relative difference, and true 2-decimal rounding-aware relative difference (accounting for
+/-0.005 printed rounding half-ULP), plus a controlled same-``nfft=6000`` comparison of
physical integrated PSD vs. Quijoux's printed density-sum convention. Note: this is a transparent
cross-implementation literature comparison, not blanket equivalence for metrics whose preprocessing
or estimator conventions differ (e.g. velocity zero crossings, SDA crossover/scaling, fractal dim).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl

from ihds_balance import data as ihds_data
from ihds_balance import features as feat
from ihds_balance import query

QUIJOUX_TABLE7_PUBLIC: list[tuple[str, str, float, float]] = [
    ("Mean distance ML", "cop_mean_dist_ml", 0.24, 0.10),
    ("Mean distance AP", "cop_mean_dist_ap", 0.39, 0.19),
    ("Mean distance radius", "cop_mean_dist_rd", 0.51, 0.22),
    ("Maximal distance ML", "cop_max_excursion_ml", 0.94, 0.40),
    ("Maximal distance AP", "cop_max_excursion_ap", 1.47, 0.65),
    ("Maximal distance radius", "cop_max_excursion_2d", 1.58, 0.68),
    ("Rms ML", "cop_rms_ml", 0.30, 0.12),
    ("Rms AP", "cop_rms_ap", 0.49, 0.24),
    ("Rms radius", "cop_rms_rd", 0.59, 0.26),
    ("Amplitude ML", "cop_range_ml", 1.67, 0.69),
    ("Amplitude AP", "cop_range_ap", 2.64, 1.15),
    ("Amplitude ML AND AP", "cop_range_2d", 2.79, 1.20),
    ("Quotient both direction", "cop_range_ratio", 0.66, 0.17),
    ("Planar deviation", "cop_planar_deviation", 0.59, 0.26),
    ("Coef sway direction", "cop_coef_sway_direction", 0.03, 0.20),
    ("Confidence ellipse area", "cop_ellipse_area_95", 3.02, 3.32),
    ("Mean velocity ML", "cop_mean_vel_ml", 0.50, 0.22),
    ("Mean velocity AP", "cop_mean_vel_ap", 0.87, 0.39),
    ("Mean velocity ML AND AP", "cop_mean_vel_2d", 1.10, 0.47),
    ("Sway area per second", "cop_sway_area_rate", 0.18, 0.20),
    ("Phase plane ML", "cop_phase_plane_ml", 0.75, 0.31),
    ("Phase plane AP", "cop_phase_plane_ap", 1.25, 0.55),
    ("Peak vel pos SPD ML", "cop_vel_pos_peak_mean_ml", 0.65, 0.32),
    ("Peak vel neg SPD ML", "cop_vel_neg_peak_mean_ml", 0.65, 0.33),
    ("Peak vel all SPD ML", "cop_vel_all_peak_mean_ml", 0.65, 0.33),
    ("Peak vel pos SPD AP", "cop_vel_pos_peak_mean_ap", 1.19, 0.60),
    ("Peak vel neg SPD AP", "cop_vel_neg_peak_mean_ap", 1.20, 0.64),
    ("Peak vel all SPD AP", "cop_vel_all_peak_mean_ap", 1.19, 0.62),
    ("Mean peak sway density", "cop_sdc_mp", 1.84, 0.92),
    ("Mean dist peak sway dens", "cop_sdc_md", 0.34, 0.20),
    ("Mean frequency ML", "cop_mfreq_ml", 0.39, 0.13),
    ("Mean frequency AP", "cop_mfreq_ap", 0.42, 0.15),
    ("Mean frequency ML AND AP", "cop_mfreq_2d", 0.37, 0.12),
    ("Total power ML", "cop_total_power_ml", 2.14, 2.08),
    ("Total power AP", "cop_total_power_ap", 5.66, 10.22),
    ("Power frequency 50 ML", "cop_f50_ml", 0.43, 0.14),
    ("Power frequency 50 AP", "cop_f50_ap", 0.42, 0.13),
    ("Power frequency 95 ML", "cop_f95_ml", 1.09, 0.23),
    ("Power frequency 95 AP", "cop_f95_ap", 1.23, 0.24),
    ("Frequency mode ML", "cop_f_mode_ml", 0.33, 0.18),
    ("Frequency mode AP", "cop_f_mode_ap", 0.27, 0.14),
    ("Centroid frequency ML", "cop_f_centroid_ml", 0.61, 0.14),
    ("Centroid frequency AP", "cop_f_centroid_ap", 0.66, 0.14),
    ("Frequency dispersion ML", "cop_freq_dispersion_ml", 0.56, 0.06),
    ("Frequency dispersion AP", "cop_freq_dispersion_ap", 0.60, 0.05),
    ("Energy <= 0.5 Hz ML", "cop_energy_le_0_5_ml", 1.36, 1.75),
    ("Energy <= 0.5 Hz AP", "cop_energy_le_0_5_ap", 3.67, 8.47),
    ("Energy 0.5-2 Hz ML", "cop_energy_0_5_2_ml", 0.76, 0.90),
    ("Energy 0.5-2 Hz AP", "cop_energy_0_5_2_ap", 1.93, 2.23),
    ("Energy > 2 Hz ML", "cop_energy_gt_2_ml", 0.01, 0.01),
    ("Energy > 2 Hz AP", "cop_energy_gt_2_ap", 0.05, 0.07),
    ("Frequency quotient ML", "cop_freq_quotient_ml", 0.01, 0.00),
    ("Frequency quotient AP", "cop_freq_quotient_ap", 0.01, 0.01),
    ("Short time diff ML", "cop_sda_ds_ml", 0.32, 0.34),
    ("Long time diff ML", "cop_sda_dl_ml", 0.09, 0.14),
    ("Critical time ML", "cop_sda_tc_ml", 0.41, 0.22),
    ("Critical disp ML", "cop_sda_msd_c_ml", 0.07, 0.14),
    ("Short time scaling ML", "cop_sda_hs_ml", 0.90, 0.03),
    ("Long time scaling ML", "cop_sda_hl_ml", 0.19, 0.10),
    ("Short time diff AP", "cop_sda_ds_ap", 0.80, 1.03),
    ("Long time diff AP", "cop_sda_dl_ap", 0.26, 0.59),
    ("Critical time AP", "cop_sda_tc_ap", 0.43, 0.24),
    ("Critical disp AP", "cop_sda_msd_c_ap", 0.22, 0.58),
    ("Short time scaling AP", "cop_sda_hs_ap", 0.88, 0.03),
    ("Long time scaling AP", "cop_sda_hl_ap", 0.18, 0.12),
    ("LFS ML AND AP", "cop_length_over_area", 31.26, 14.83),
    ("Fractal dim (CE)", "cop_fractal_dim_ce", 1.98, 0.15),
    ("Zero-crossing SPD ML", "cop_vel_zero_crossings_ml", 195.47, 32.94),
    ("Zero-crossing SPD AP", "cop_vel_zero_crossings_ap", 200.08, 39.55),
]


def run_benchmark(
    *,
    psd_scaling: str = "integrated",
    nfft: int | None = None,
    sda_fit_mode: str = "chiari_independent",
    harmonized: ihds_data.HarmonizedDataset | None = None,
) -> pl.DataFrame:
    h = harmonized if harmonized is not None else ihds_data.load_harmonized()
    sel = query.select_cohort(h, datasets="santos16", age_range=(60.0, None), vision="open", surface="rigid")
    rec_df = sel.df.select(["record_id", "subject_id", "duration_s", "harmonized_fs_hz"])
    # Strictly assert exact Quijoux Table 1 / Table 7 cohort invariants
    assert rec_df.height == 228, f"Expected 228 trials, got {rec_df.height}"
    n_subj = int(rec_df.select(pl.col("subject_id").n_unique()).item())
    assert n_subj == 76, f"Expected 76 subjects, got {n_subj}"
    counts = rec_df.group_by("subject_id").len()["len"].unique().to_list()
    assert counts == [3], f"Expected exactly 3 trials per subject, got {counts}"
    assert all(abs(float(fs) - 100.0) < 1e-9 for fs in rec_df["harmonized_fs_hz"].to_list())
    assert all(abs(float(d) - 60.0) < 0.05 for d in rec_df["duration_s"].to_list())

    rids = rec_df["record_id"].to_list()
    subj_map = dict(rec_df.select(["record_id", "subject_id"]).iter_rows())

    sig_df = h.signals("cop", lazy=False, record_ids=rids)
    assert isinstance(sig_df, pl.DataFrame)
    sig_df = sig_df.sort(["record_id", "sample"])

    trial_rows: list[dict[str, Any]] = []
    for (rid,), part in sig_df.partition_by("record_id", as_dict=True).items():
        ml = part["cop_ml"].to_numpy().astype(np.float64, copy=False)
        ap = part["cop_ap"].to_numpy().astype(np.float64, copy=False)
        f_mm = feat.compute_features(
            ml,
            ap,
            100.0,
            preset="quijoux21",
            psd_scaling=psd_scaling,
            nfft=nfft,
            sda_fit_mode=sda_fit_mode,
        )
        f_cm = feat.convert_feature_units(f_mm, to_length_unit="cm")
        assert isinstance(f_cm, dict)
        f_cm["record_id"] = str(rid)
        f_cm["subject_id"] = subj_map[str(rid)]
        trial_rows.append(f_cm)

    trials_df = pl.DataFrame(trial_rows)
    feat_cols = [c for c in trials_df.columns if c not in ("record_id", "subject_id")]
    subj_df = trials_df.group_by("subject_id").agg([pl.col(c).mean().alias(c) for c in feat_cols])

    comp_rows: list[dict[str, Any]] = []
    for label, col, pub_m, pub_sd in QUIJOUX_TABLE7_PUBLIC:
        eff_col = col
        if psd_scaling == "density_sum" and col not in subj_df.columns:
            # Map integrated power column names to explicit density_sum (mm^2/Hz -> cm^2/Hz) columns
            parts = col.rsplit("_", 1)
            cand = f"{parts[0]}_density_sum_{parts[1]}" if len(parts) == 2 else f"{col}_density_sum"
            if cand in subj_df.columns:
                eff_col = cand
        vals = subj_df[eff_col].to_numpy().astype(np.float64)
        vals = vals[np.isfinite(vals)]
        n_valid = int(len(vals))
        obs_m = float(np.mean(vals)) if n_valid > 0 else float("nan")
        obs_sd = float(np.std(vals, ddof=1)) if n_valid > 1 else float("nan")
        # Standardized effect difference (obs_mean - pub_mean) / pub_SD (meaningful even when pub_mean ~ 0)
        std_diff = ((obs_m - pub_m) / pub_sd) if (math.isfinite(obs_m) and pub_sd > 0.0) else float("nan")
        sd_ratio = (obs_sd / pub_sd) if (math.isfinite(obs_sd) and pub_sd > 0.0) else float("nan")
        rel_err = abs(obs_m - pub_m) / max(abs(pub_m), 1e-6) if math.isfinite(obs_m) else float("nan")
        # True 2-decimal rounding-aware difference: 0 if obs_m rounds to the printed 2-decimal pub_m (+/-0.005)
        abs_beyond_round = max(0.0, abs(obs_m - pub_m) - 0.005) if math.isfinite(obs_m) else float("nan")
        round_rel_err = abs_beyond_round / max(abs(pub_m), 1e-6) if math.isfinite(abs_beyond_round) else float("nan")
        comp_rows.append(
            {
                "variable": label,
                "column": col,
                "n_valid": n_valid,
                "pub_mean": pub_m,
                "pub_sd": pub_sd,
                "obs_mean": round(obs_m, 4),
                "obs_sd": round(obs_sd, 4),
                "std_diff_sd": round(std_diff, 3) if math.isfinite(std_diff) else None,
                "sd_ratio": round(sd_ratio, 3) if math.isfinite(sd_ratio) else None,
                "rel_diff_pct": round(100.0 * rel_err, 2),
                "rounding_aware_rel_diff_pct": round(100.0 * round_rel_err, 2),
            }
        )
    return pl.DataFrame(comp_rows)


def main() -> None:
    print("=== Quijoux et al. (2021) Table 7 Verification on santos16 (age >= 60, open/rigid, N=76 / 228 trials) ===")
    df_int = run_benchmark(psd_scaling="integrated", nfft=None, sda_fit_mode="chiari_independent")
    n_total = df_int.height
    n_with_sd = df_int.filter(pl.col("std_diff_sd").is_not_null()).height
    n_std = df_int.filter(pl.col("std_diff_sd").is_not_null() & (pl.col("std_diff_sd").abs() <= 0.25)).height
    n_close_15 = df_int.filter(pl.col("rel_diff_pct") <= 15.0).height
    print(f"Physical integrated PSD (chiari_independent SDA, paper default): {n_std}/{n_with_sd} within 0.25 pub_SD; {n_close_15}/{n_total} within 15% relative")
    assert n_std >= 50, f"Expected >= 50/{n_with_sd} rows within 0.25 published SD, got {n_std}"
    print("Note (B-2): Quijoux Table 7's printed FD-CE mean (1.98) cannot be reproduced from the paper's own printed formula (~1.68-1.73).\n")
    with pl.Config(tbl_rows=100, tbl_cols=12, tbl_width_chars=160):
        print(df_int)

    # Compare chiari_independent (paper-faithful default) vs continuous piecewise SDA fit
    df_cont = run_benchmark(psd_scaling="integrated", nfft=None, sda_fit_mode="continuous").filter(
        pl.col("column").str.contains("_sda_")
    )
    print("\n--- SDA fit_mode comparison: chiari_independent (default) vs continuous ---")
    sda_cmp = (
        df_int.filter(pl.col("column").str.contains("_sda_"))
        .select(["variable", "pub_mean", pl.col("obs_mean").alias("chiari_indep"), pl.col("std_diff_sd").alias("chiari_sd_diff")])
        .join(
            df_cont.select(["variable", pl.col("obs_mean").alias("continuous"), pl.col("std_diff_sd").alias("cont_sd_diff")]),
            on="variable",
        )
    )
    with pl.Config(tbl_rows=20, tbl_cols=10, tbl_width_chars=140):
        print(sda_cmp)

    # Same-nfft (nfft=6000) comparison isolating psd_scaling='integrated' vs 'density_sum'
    df_int6k = run_benchmark(psd_scaling="integrated", nfft=6000, sda_fit_mode="chiari_independent").filter(
        pl.col("column").str.contains("total_power|energy_")
    )
    df_den6k = run_benchmark(psd_scaling="density_sum", nfft=6000, sda_fit_mode="chiari_independent").filter(
        pl.col("column").str.contains("total_power|energy_")
    )
    print("\n--- Controlled same-nfft=6000 comparison: integrated (cm^2) vs density_sum (Quijoux convention) ---")
    joined = df_int6k.select(["variable", "pub_mean", pl.col("obs_mean").alias("integrated_cm2")]).join(
        df_den6k.select(["variable", pl.col("obs_mean").alias("density_sum_nfft6000"), "rel_diff_pct"]),
        on="variable",
    )
    with pl.Config(tbl_rows=20, tbl_cols=10, tbl_width_chars=140):
        print(joined)


if __name__ == "__main__":
    main()
