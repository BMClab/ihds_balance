# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "ihds_balance @ https://raw.githubusercontent.com/BMClab/ihds_balance/main/notebook-assets/sha256/db7980f9eab68dd2575adbd21529bd63fb3b738327a0be3bec26706087f14342/ihds_balance-0.3.1-py3-none-any.whl#sha256=db7980f9eab68dd2575adbd21529bd63fb3b738327a0be3bec26706087f14342",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="02 — Duration Windowing, Cohorts & Sensory Ratios")

with app.setup:
    import marimo as mo
    import polars as pl

    import ihds_balance as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 02 — Recording-Duration Windowing, Cohort Comparisons & Sensory Ratios

    Because harmonized standing balance trials span **20–360 s**, duration-sensitive metrics
    such as **95% COP ellipse area** and **total path length** cannot be compared directly
    across unmatched trial durations.

    This notebook demonstrates:
    1. Inspecting recording duration distributions across harmonized datasets.
    2. Cropping `>= 60 s` trials (`santos16`) to `20 s`, `30 s`, and `60 s` windows with
       `compute_windowed_features()` to quantify duration sensitivity empirically.
    3. Subject-level matched-`30 s` descriptive comparison across young (`< 40 y`), older
       (`>= 60 y`), and medication-ON Parkinson's cohorts (noting cross-dataset protocol differences).
    4. Computing paired within-subject **Romberg quotients** (`closed / open`) and **surface
       ratios** (`foam / rigid`) holding all other protocol strata fixed.
    """)
    return


@app.cell
def _():
    h = ihds.load_harmonized()
    dur_summary = (
        h.records.group_by("dataset")
        .agg(
            [
                pl.len().alias("n_records"),
                pl.col("duration_s").min().round(1).alias("min_s"),
                pl.col("duration_s").median().round(1).alias("median_s"),
                pl.col("duration_s").max().round(1).alias("max_s"),
            ]
        )
        .sort("median_s")
    )
    dur_summary
    return dur_summary, h


@app.cell
def _(h):
    # Quantify how duration affects ellipse area & path length vs. duration-stable mean velocity
    sample_recs = ihds.filter_records(h, datasets="santos16", vision="open", surface="rigid").head(24)
    cop_sub = h.signals("cop", lazy=False, record_ids=sample_recs["record_id"].to_list())

    rows = []
    for win_s in (20.0, 30.0, 60.0):
        wf = ihds.compute_windowed_features(
            sample_recs, cop_sub, window_s=win_s, mode="first", preset="core"
        )
        rows.append(
            {
                "window_s": win_s,
                "n_records": wf.height,
                "median_ellipse_area_mm2": round(float(wf["cop_ellipse_area_95"].median()), 2),  # type: ignore[arg-type]
                "median_path_len_mm": round(float(wf["cop_path_length_2d"].median()), 1),  # type: ignore[arg-type]
                "median_mean_vel_mm_s": round(float(wf["cop_mean_vel_2d"].median()), 2),  # type: ignore[arg-type]
            }
        )
    duration_effect_df = pl.DataFrame(rows)
    duration_effect_df
    return cop_sub, duration_effect_df, sample_recs


@app.cell
def _(h):
    # Subject-level matched 30 s comparison (10 distinct subjects per cohort; boari21 stratified to medication ON)
    def _pick_subjects(df: pl.DataFrame, n_subj: int = 10) -> pl.DataFrame:
        sids = df.select("subject_id").unique().sort("subject_id").head(n_subj).to_series().to_list()
        return df.filter(pl.col("subject_id").is_in(sids))

    young = _pick_subjects(ihds.filter_records(h, datasets="santos16", age_group="young", vision="open", surface="rigid"))
    older = _pick_subjects(ihds.filter_records(h, datasets="santos16", age_group="older", vision="open", surface="rigid"))
    pd_all, _ = ihds.attach_integrated_covariates(
        ihds.filter_records(h, datasets="boari21", vision="open", surface="rigid"),
        covariates=("medication_state",),
    )
    pd_on = _pick_subjects(pd_all.filter(pl.col("medication_state") == "on"))

    cohort_recs = pl.concat(
        [
            young.with_columns(pl.lit("santos16_young").alias("cohort")),
            older.with_columns(pl.lit("santos16_older").alias("cohort")),
            pd_on.with_columns(pl.lit("boari21_pd_med_on").alias("cohort")),
        ],
        how="diagonal_relaxed",
    )
    cop_c = h.signals("cop", lazy=False, record_ids=cohort_recs["record_id"].to_list())
    win30 = ihds.compute_windowed_features(
        cohort_recs, cop_c, window_s=30.0, mode="non_overlapping_mean", preset="core", keep_metadata_cols=["cohort"]
    )
    # Aggregate to one median observation per participant before cohort summary
    subj30 = ihds.aggregate_by_subject(win30, by=("cohort", "dataset", "vision", "surface"), agg="median")
    cohort_summary = (
        subj30.group_by("cohort")
        .agg(
            [
                pl.len().alias("n_subjects"),
                pl.col("cop_mean_vel_2d").median().round(2).alias("med_vel_mm_s"),
                pl.col("cop_ellipse_area_95").median().round(1).alias("med_area_mm2"),
                pl.col("cop_rms_ap").median().round(2).alias("med_rms_ap_mm"),
            ]
        )
        .sort("cohort")
    )
    mo.vstack(
        [
            mo.md(
                "*Note:* Comparing `boari21_pd_med_on` against `santos16_*` is illustrative — disease status and "
                "dataset/protocol factors co-vary across separate studies."
            ),
            cohort_summary,
        ]
    )
    return cohort_recs, cohort_summary, cop_c, older, pd_all, pd_on, subj30, win30, young


@app.cell
def _(h):
    # Paired within-subject Romberg quotient (EC/EO) and Surface ratio (Foam/Rigid)
    s17 = ihds.filter_records(h, datasets="santos17")
    rq = ihds.romberg_quotient(s17, feature_cols=["cop_mean_vel_2d", "cop_ellipse_area_95", "cop_rms_ap"])
    sr = ihds.surface_ratio(s17, feature_cols=["cop_mean_vel_2d", "cop_ellipse_area_95", "cop_rms_ap"])

    mo.md(
        f"**`santos17` paired sensory ratios** (holding the other sensory factor fixed):\n"
        f"- **Romberg EC/EO** (`{rq.height}` subject-surface pairs): "
        f"median velocity ratio = **{rq['cop_mean_vel_2d_romberg'].median():.2f}**, "
        f"median area ratio = **{rq['cop_ellipse_area_95_romberg'].median():.2f}**.\n"
        f"- **Surface Foam/Rigid** (`{sr.height}` subject-vision pairs): "
        f"median velocity ratio = **{sr['cop_mean_vel_2d_surface_ratio'].median():.2f}**, "
        f"median area ratio = **{sr['cop_ellipse_area_95_surface_ratio'].median():.2f}**."
    )
    return rq, s17, sr


if __name__ == "__main__":
    app.run()
