"""Headless plotting, lazy-import, and statistical contract tests for ihds_balance.plotting."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
from scipy import stats


def test_core_import_does_not_load_matplotlib() -> None:
    """Importing ihds_balance (and confidence/features/query) must NEVER eagerly import matplotlib."""
    code = (
        "import sys, ihds_balance; "
        "from ihds_balance import confidence, plotting; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib was imported eagerly!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_all_signal_and_cohort_plotters_and_safeguards() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ihds_balance import confidence, plotting

    fs = 100.0
    rng = np.random.default_rng(123)
    t = np.arange(3500, dtype=np.float64) / fs  # 35 s so yamamoto_linear (>=30 s) also runs
    ml = 4.0 * np.sin(2.0 * np.pi * 0.35 * t) + rng.normal(0.0, 0.2, len(t))
    ap = 8.0 * np.cos(2.0 * np.pi * 0.45 * t) + rng.normal(0.0, 0.3, len(t))

    f1, ax1 = plotting.plot_stabilogram(ml, ap, ellipse=True, ellipse_method="f_dist")
    assert len(ax1.lines) >= 1 and ax1.get_xlabel() != ""
    plt.close(f1)

    f2, axes2 = plotting.plot_sway_timeseries_psd(ml, ap, fs)
    assert len(f2.axes) == 2 and all(len(a.lines) >= 1 for a in f2.axes)
    plt.close(f2)
    f2_ap, _ = plotting.plot_sway_timeseries_psd(None, ap, fs)
    assert len(f2_ap.axes) == 2
    plt.close(f2_ap)

    f3, ax3 = plotting.plot_sway_density(ml, ap, fs, radius_mm=3.0)
    assert len(ax3.lines) >= 1
    plt.close(f3)

    for sda_m in ("quijoux_log", "yamamoto_linear"):
        f4, ax4 = plotting.plot_sda(ml, ap, fs, method=sda_m)  # type: ignore[arg-type]
        assert len(ax4.lines) >= 1
        plt.close(f4)

    # Synthetic 5-dataset cohort across decades 20-29 and 40-49 (leaving 30-39 empty gap!; k=5 exercises RI threshold)
    rows: list[dict[str, object]] = []
    for ds_i in range(5):
        for s_i in range(12):
            for dec_age in (24.0, 44.0):
                val = float(np.exp(rng.normal(2.0 + 0.01 * dec_age + 0.05 * ds_i, 0.25)))
                rows.append(
                    {
                        "dataset": f"ds_{ds_i}",
                        "subject_id": f"ds_{ds_i}_s{s_i}_{int(dec_age)}",
                        "age_years": dec_age + float(rng.uniform(-2.0, 2.0)),
                        "vision": "open",
                        "surface": "rigid",
                        "cop_mean_vel_2d": val,
                    }
                )
    df = pl.DataFrame(rows)

    # Forest plot reflects DL vs REML method label accurately & uses log x-scale when log_scale=True
    rep_dl = confidence.assess_cohort_confidence(df, "cop_mean_vel_2d", log_scale=True, tau2_method="dl")
    f6, ax6 = plotting.plot_cohort_forest(rep_dl)
    assert ax6.get_xscale() == "log"
    leg_texts = [txt.get_text() for txt in ax6.get_legend().get_texts()]
    assert any("DL+HKSJ" in s for s in leg_texts)
    plt.close(f6)

    # Normative by age: verifies discrete intervals (no bridging across 30-39 gap) + exact approx RI math
    f7, _ax7, dec_tbl = plotting.plot_normative_by_age(df, "cop_mean_vel_2d", log_scale=True)
    plt.close(f7)
    by_dec = {r["decade"]: r for r in dec_tbl.iter_rows(named=True)}
    assert by_dec["20-29"]["status"] == "supported" and by_dec["20-29"]["status_reason"] == "ok"
    assert by_dec["30-39"]["status"] == "suppressed" and by_dec["30-39"]["status_reason"] == "insufficient_subjects"
    assert by_dec["40-49"]["status"] == "supported"

    # Individual approx 95% RI must be strictly wider than pooled-mean 95% CI and match hand calculation
    d20 = by_dec["20-29"]
    assert d20["approx_indiv_ref95_lo"] < d20["ci95_lo"] < d20["ci95_hi"] < d20["approx_indiv_ref95_hi"]
    rep_20 = confidence.assess_cohort_confidence(
        df.filter((pl.col("age_years") >= 20.0) & (pl.col("age_years") < 30.0)), "cop_mean_vel_2d", log_scale=True
    )
    mu_an = math.log(rep_20.pooled_estimate)
    tot_sd = math.sqrt(rep_20.tau2_analysis_scale + rep_20.within_sd_analysis_scale**2 + rep_20.se_analysis_scale**2)
    t_ref = float(stats.t.ppf(0.975, rep_20.n_datasets - 2))
    assert math.isclose(d20["approx_indiv_ref95_lo"], math.exp(mu_an - t_ref * tot_sd), rel_tol=1e-3)
    assert math.isclose(d20["approx_indiv_ref95_hi"], math.exp(mu_an + t_ref * tot_sd), rel_tol=1e-3)

    # Mixed strata MUST raise (never silently pooled or swallowed!)
    df_mixed = df.with_columns(
        pl.when(pl.col("dataset") == "ds_0").then(pl.lit("closed")).otherwise(pl.lit("open")).alias("vision")
    )
    with pytest.raises(ValueError, match="mixes multiple 'vision' levels"):
        plotting.plot_normative_by_age(df_mixed, "cop_mean_vel_2d")

    # Shared participant across datasets MUST raise (never silently swallowed!)
    df_overlap = df.with_columns(
        pl.when(pl.col("subject_id").is_in(["ds_0_s0_24", "ds_1_s0_24"]))
        .then(pl.lit("OV_1"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias("overlap_group_id")
    )
    with pytest.raises(ValueError, match="present in multiple datasets"):
        plotting.plot_normative_by_age(df_overlap, "cop_mean_vel_2d")

    # API-01: valid precomputed canonical person_key across audiffren16 & bargiotas21 (disjoint people) must NOT re-trigger overlap error
    ov_rows = []
    for ds_name, prefix in (("audiffren16", "aud_p"), ("bargiotas21", "bar_p")):
        for i in range(6):
            ov_rows.append(
                {
                    "dataset": ds_name,
                    "person_key": f"{prefix}_{i}",
                    "age_years": 72.0 + 0.5 * i,
                    "vision": "open",
                    "surface": "rigid",
                    "cop_mean_vel_2d": float(np.exp(rng.normal(2.5, 0.2))),
                }
            )
    f_ov, _ax_ov, dec_ov = plotting.plot_normative_by_age(
        pl.DataFrame(ov_rows), "cop_mean_vel_2d", min_datasets_per_decade=2, max_dominance_pct=90.0
    )
    plt.close(f_ov)
    by_dec_ov = {r["decade"]: r for r in dec_ov.iter_rows(named=True)}
    assert by_dec_ov["70-79"]["status"] == "supported" and by_dec_ov["70-79"]["k_datasets"] == 2

    # Audit #6: plot_sda linear overlay line slopes MUST match empirical MSD slopes under BOTH yamamoto_2d and collins_4d
    from ihds_balance import features

    t_sda = np.arange(6000, dtype=np.float64) / 100.0
    ml_w = np.cumsum(rng.normal(0.0, 0.2, len(t_sda)))
    ap_w = np.cumsum(rng.normal(0.0, 0.2, len(t_sda)))
    res_emp = features.stabilogram_diffusion_2d(ml_w, ap_w, 100.0, method="yamamoto_linear", planar_convention="yamamoto_2d")
    emp_slope_s = 2.0 * res_emp["Ds"]
    for conv in ("yamamoto_2d", "collins_4d"):
        f_s, ax_s = plotting.plot_sda(ml_w, ap_w, 100.0, method="yamamoto_linear", planar_convention=conv)
        short_lines = [ln for ln in ax_s.lines if "Short (" in str(ln.get_label())]
        assert len(short_lines) == 1
        xs, ys = short_lines[0].get_xdata(), short_lines[0].get_ydata()
        plotted_slope_s = float((ys[-1] - ys[0]) / (xs[-1] - xs[0]))
        assert math.isclose(plotted_slope_s, emp_slope_s, rel_tol=1e-9)
        plt.close(f_s)

    # Pre-public audit: plot_normative_by_age rejects null person keys and mixed null/non-null strata
    bad_pk = pl.DataFrame(
        {
            "dataset": ["d1", "d2"],
            "subject_id": ["s1", None],
            "age_years": [25.0, 26.0],
            "vision": ["open", "open"],
            "surface": ["rigid", "rigid"],
            "cop_mean_vel_2d": [8.0, 9.0],
        }
    )
    with pytest.raises(ValueError, match="NULL canonical participant key"):
        plotting.plot_normative_by_age(bad_pk, "cop_mean_vel_2d", deduplicate="raise")

    bad_stratum = pl.DataFrame(
        {
            "dataset": ["d1", "d2"],
            "subject_id": ["s1", "s2"],
            "age_years": [25.0, 26.0],
            "vision": ["open", None],
            "surface": ["rigid", "rigid"],
            "cop_mean_vel_2d": [8.0, 9.0],
        }
    )
    with pytest.raises(ValueError, match="mixes multiple 'vision' levels"):
        plotting.plot_normative_by_age(bad_stratum, "cop_mean_vel_2d", deduplicate="raise")

    # Plain decimal tick formatting on narrow-to-moderate log axes (no scientific 10^x notation)
    fig_f, ax_f = plotting.plot_cohort_forest(rep_dl)
    fig_f.canvas.draw()
    x_labels = [t.get_text() for t in ax_f.get_xticklabels() if t.get_text()]
    assert x_labels and all("10^" not in lbl and "e+" not in lbl.lower() for lbl in x_labels)
    plt.close(fig_f)
