# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "matplotlib>=3.9",
#     "ihds_balance @ https://raw.githubusercontent.com/BMClab/ihds_balance/main/notebook-assets/sha256/db7980f9eab68dd2575adbd21529bd63fb3b738327a0be3bec26706087f14342/ihds_balance-0.3.1-py3-none-any.whl#sha256=db7980f9eab68dd2575adbd21529bd63fb3b738327a0be3bec26706087f14342",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="04 — Pooling, Overlap-Purged LODO CV & Confidence Assessment")

with app.setup:
    import marimo as mo
    import polars as pl

    import ihds_balance as ihds
    from ihds_balance import plotting


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 04 — Multi-Dataset Pooling, Overlap-Purged LODO CV & CINeMA-Inspired Confidence Assessment

    Operationalizes IPD meta-analytic best practices inspired by **Julienne, Verbecque & Besnard (2024)**
    and **Nikolakopoulou et al. (2020, CINeMA)**:

    1. **Subject-level aggregation & Overlap-Purged LODO CV** verifying zero leakage of the 9 confirmed
       `audiffren16 ↔ bargiotas21` shared participants even after subject aggregation, plus single-class
       test fold diagnostics.
    2. **REML + modified HKSJ cohort confidence assessment** (`assess_cohort_confidence`) on a
       strictly harmonized **quiet-standing baseline** stratum (`vision="open"`, `surface="rigid"`,
       `health_status="healthy"`, explicitly restricting each study to its single-task unperturbed
       baseline condition — excluding post-fatigue, mental-arithmetic, visual-search, dual-task,
       moving-VR, and music exposures) and comparing it transparently against the naive mixed-task pool.
    3. **Matched-duration (`20 s`) vs. unmatched-duration heterogeneity comparison** on the exact same
       eligible baseline `eo_healthy_baseline` records for duration-sensitive `cop_ellipse_area_95`.
    4. **Separate exploratory age-decade distributions** (`plot_normative_by_age`) for **screened-healthy**
       vs. **healthy + community** quiet-standing baseline cohorts, rendering discrete intervals only for
       supported decades ($k \ge 2$, max weight $\le 75\%$) and distinguishing the pooled-mean 95% CI from
       the approximate model-based 95% individual reference interval ($k \ge 5$).
    """)
    return


@app.cell
def _():
    h = ihds.load_harmonized()
    df_all = ihds.filter_records(h, deduplicate_overlaps="none")
    agg = ihds.aggregate_by_subject(df_all, by=("dataset", "vision", "surface"), agg="median")
    folds = ihds.leave_one_dataset_out(agg, target_col="health_status")

    lodo_tbl = pl.DataFrame(
        [
            {
                "test_dataset": f.test_dataset,
                "n_train_rows": int(len(f.train_indices)),
                "n_test_rows": int(len(f.test_indices)),
                "n_purged_overlap": f.n_purged_overlap,
                "single_class_test": f.single_class_test,
                "test_classes": ", ".join(str(c) for c in (f.test_classes or [])),
            }
            for f in folds
        ]
    )
    lodo_tbl
    return agg, df_all, folds, h, lodo_tbl


@app.cell
def _(h):
    # Explicit per-study quiet-standing EO rigid baseline conditions (Audit #7):
    # Vision="open" and surface="rigid" alone still mix fatigue (aprigio21 post_fatigue),
    # mental arithmetic (hagio19 MASt), visual search (lions16 search_stable), dual-task
    # (mangalam25 rigid_tmt), and moving-VR / music exposures (streepey21 non-WON).
    BASELINE_EO_RIGID_CONDITIONS: dict[str, tuple[str, ...]] = {
        "aprigio21": ("pre_fatigue",),
        "audiffren16": ("open_rigid",),
        "engel25": ("static_vr_tunnel_eyes_open",),
        "hagio19": ("QSt",),
        "laboissiere16": ("open_rigid",),
        "leeuwis26": ("baseline",),
        "lions16": ("free_stable",),
        "mangalam25": ("rigid_none",),
        "santos16": ("open_rigid",),
        "santos17": ("open_rigid",),
        "streepey21": ("WON",),
        "wang20": ("quiet_baseline_Q1", "quiet"),
    }

    def select_baseline_task(df: pl.DataFrame) -> pl.DataFrame:
        mask = pl.lit(False)
        for ds_name, conds in BASELINE_EO_RIGID_CONDITIONS.items():
            mask = mask | ((pl.col("dataset") == ds_name) & pl.col("condition_raw").is_in(list(conds)))
        return df.filter(mask)

    # 1. Mixed-task EO rigid screened-healthy pool (vision + surface only)
    eo_healthy_mixed = ihds.filter_records(
        h,
        health_status="healthy",
        healthy_includes_community=False,
        vision="open",
        surface="rigid",
        modalities=["cop_2d"],
        deduplicate_overlaps="pool_include",
    )
    # 2. Target quiet-standing baseline stratum (one unperturbed single-task condition per study)
    eo_healthy = select_baseline_task(eo_healthy_mixed)

    study_cond_tbl = (
        eo_healthy.group_by(["dataset", "condition_raw"])
        .agg(
            [
                pl.len().alias("n_records"),
                pl.col("subject_id").n_unique().alias("n_unique_participants"),
            ]
        )
        .sort(["dataset", "condition_raw"])
    )

    rep_vel = ihds.assess_cohort_confidence(
        eo_healthy,
        "cop_mean_vel_2d",
        log_scale=True,
        tau2_method="reml",
        min_subjects_per_dataset=5,
    )
    rep_vel_mixed = ihds.assess_cohort_confidence(
        eo_healthy_mixed,
        "cop_mean_vel_2d",
        log_scale=True,
        tau2_method="reml",
        min_subjects_per_dataset=5,
    )
    rep_area_unmatched = ihds.assess_cohort_confidence(
        eo_healthy,
        "cop_ellipse_area_95",
        log_scale=True,
        tau2_method="reml",
        min_subjects_per_dataset=5,
    )

    # Matched 20 s windowed features on the EXACT same eligible baseline records.
    # (Reads ~482 trials from cop_signals.parquet; for interactive execution we recommend molab or local Python over browser WASM.)
    cop_h = h.signals("cop", lazy=False, record_ids=eo_healthy["record_id"].to_list())
    win20 = ihds.compute_windowed_features(
        eo_healthy.select(
            ["record_id", "dataset", "subject_id", "overlap_group_id", "vision", "surface", "condition_raw", "clinical_group", "age_years", "sex", "is_upsampled"]
        ),
        cop_h,
        window_s=20.0,
        mode="first",
        preset="core",
    )
    rep_area_matched = ihds.assess_cohort_confidence(
        win20,
        "cop_ellipse_area_95",
        log_scale=True,
        tau2_method="reml",
        min_subjects_per_dataset=5,
    )

    task_compare = pl.DataFrame(
        [
            {
                "stratum": "Quiet-standing baseline (single-task EO rigid)",
                "n_records": eo_healthy.height,
                "k_datasets": rep_vel.n_datasets,
                "n_persons": rep_vel.n_unique_persons,
                "geom_mean_vel_mm_s": round(rep_vel.pooled_estimate, 2),
                "tau_over_within_sd": round(rep_vel.tau_over_within_sd, 3),
                "i2_pct": round(rep_vel.i2_pct, 1),
            },
            {
                "stratum": "Naive mixed-task EO rigid (includes fatigue/dual-task/VR/music)",
                "n_records": eo_healthy_mixed.height,
                "k_datasets": rep_vel_mixed.n_datasets,
                "n_persons": rep_vel_mixed.n_unique_persons,
                "geom_mean_vel_mm_s": round(rep_vel_mixed.pooled_estimate, 2),
                "tau_over_within_sd": round(rep_vel_mixed.tau_over_within_sd, 3),
                "i2_pct": round(rep_vel_mixed.i2_pct, 1),
            },
        ]
    )

    dur_compare = pl.DataFrame(
        [
            {
                "analysis": "cop_ellipse_area_95 (baseline, unmatched durations)",
                "k_datasets": rep_area_unmatched.n_datasets,
                "n_persons": rep_area_unmatched.n_unique_persons,
                "geom_mean_mm2": round(rep_area_unmatched.pooled_estimate, 2),
                "tau_over_within_sd": round(rep_area_unmatched.tau_over_within_sd, 3),
                "i2_pct": round(rep_area_unmatched.i2_pct, 1),
                "indirectness": rep_area_unmatched.domain_concerns["indirectness"],
            },
            {
                "analysis": "cop_ellipse_area_95 (baseline, matched 20 s window)",
                "k_datasets": rep_area_matched.n_datasets,
                "n_persons": rep_area_matched.n_unique_persons,
                "geom_mean_mm2": round(rep_area_matched.pooled_estimate, 2),
                "tau_over_within_sd": round(rep_area_matched.tau_over_within_sd, 3),
                "i2_pct": round(rep_area_matched.i2_pct, 1),
                "indirectness": rep_area_matched.domain_concerns["indirectness"],
            },
        ]
    )
    mo.vstack(
        [
            mo.md(
                f"### Screened-Healthy Quiet-Standing Baseline EO Rigid `cop_mean_vel_2d` (REML+HKSJ)\n"
                f"Geometric mean = **{rep_vel.pooled_estimate:.2f} mm/s** "
                f"(95% CI `[{rep_vel.ci95[0]:.2f}, {rep_vel.ci95[1]:.2f}]`, "
                f"95% dataset-mean PI `[{rep_vel.pi95[0]:.2f}, {rep_vel.pi95[1]:.2f}]`, "
                f"$k={rep_vel.n_datasets}$, $N={rep_vel.n_unique_persons}$, "
                f"$I^2={rep_vel.i2_pct:.1f}\\%$, $\\tau/\\sigma={rep_vel.tau_over_within_sd:.2f}$)."
            ),
            study_cond_tbl,
            task_compare,
            dur_compare,
        ]
    )
    return (
        BASELINE_EO_RIGID_CONDITIONS,
        cop_h,
        dur_compare,
        eo_healthy,
        eo_healthy_mixed,
        rep_area_matched,
        rep_area_unmatched,
        rep_vel,
        rep_vel_mixed,
        select_baseline_task,
        study_cond_tbl,
        task_compare,
        win20,
    )


@app.cell
def _(rep_vel):
    fig_forest, _ = plotting.plot_cohort_forest(
        rep_vel, title="Forest Plot — Screened-Healthy Quiet-Standing Baseline EO Rigid COP Velocity (REML+HKSJ)"
    )
    fig_forest
    return (fig_forest,)


@app.cell
def _(eo_healthy, h, select_baseline_task):
    # Separate exploratory age-decade summaries on quiet-standing baseline conditions only:
    # (1) screened-healthy only, (2) healthy + unscreened community
    fig_age_healthy, _, dec_healthy = plotting.plot_normative_by_age(
        eo_healthy,
        "cop_mean_vel_2d",
        log_scale=True,
        min_datasets_per_decade=2,
        min_subjects_per_dataset=5,
        max_dominance_pct=75.0,
        title="Exploratory Age Decades — Screened-Healthy Quiet-Standing Baseline (EO Rigid)",
    )
    eo_comm = select_baseline_task(
        ihds.filter_records(
            h,
            health_status="healthy",
            healthy_includes_community=True,
            vision="open",
            surface="rigid",
            modalities=["cop_2d"],
            deduplicate_overlaps="pool_include",
        )
    )
    fig_age_comm, _, dec_comm = plotting.plot_normative_by_age(
        eo_comm,
        "cop_mean_vel_2d",
        log_scale=True,
        min_datasets_per_decade=2,
        min_subjects_per_dataset=5,
        max_dominance_pct=75.0,
        title="Exploratory Age Decades — Healthy + Community Quiet-Standing Baseline (EO Rigid)",
    )
    mo.vstack(
        [
            mo.md("#### 1. Screened-Healthy Only (`healthy_includes_community=False`)"),
            fig_age_healthy,
            dec_healthy,
            mo.md("#### 2. Healthy + Unscreened Community (`healthy_includes_community=True`)"),
            fig_age_comm,
            dec_comm,
        ]
    )
    return dec_comm, dec_healthy, eo_comm, fig_age_comm, fig_age_healthy


if __name__ == "__main__":
    app.run()
