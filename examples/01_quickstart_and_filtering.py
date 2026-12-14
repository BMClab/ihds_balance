# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "ihds_balance @ https://raw.githubusercontent.com/BMClab/ihds_balance/main/notebook-assets/sha256/db7980f9eab68dd2575adbd21529bd63fb3b738327a0be3bec26706087f14342/ihds_balance-0.3.1-py3-none-any.whl#sha256=db7980f9eab68dd2575adbd21529bd63fb3b738327a0be3bec26706087f14342",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="01 — Quickstart, Cohort Filtering & Citations")

with app.setup:
    import marimo as mo
    import polars as pl

    import ihds_balance as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 01 — Quickstart, Cohort Filtering, Integrated Covariates & "Cite Both" BibTeX

    This notebook introduces the `ihds_balance` user-facing API:

    1. Discovering all 26 published Zenodo datasets (`list_datasets()`) and their metrological
       confidence profiles (`dataset_confidence_table()`).
    2. Loading the pinned Harmonized Standing Balance release (`10.5281/zenodo.25021565`).
    3. Filtering cohorts by age, sex, health status, medical condition, vision, surface, and
       available modalities with transparent missingness coverage reports (`select_cohort()`).
    4. Joining dataset-specific physical-activity & clinical covariates from public integrated
       releases (`attach_integrated_covariates()`).
    5. Rotating canonical `ml_ap_v_rhs` signals into alternative proper right-handed frames (`to_frame()`).
    6. Exporting provenance-exact "Cite Both" BibTeX (`cite()`, `export_bibtex()`).
    """)
    return


@app.cell
def _():
    catalog_df = ihds.list_datasets()
    harm_only = ihds.list_datasets(harmonized_only=True)
    mo.md(
        f"Published catalog contains **{catalog_df.height}** integrated datasets "
        f"(**{harm_only.height}** harmonized into `10.5281/zenodo.25021565`)."
    )
    return catalog_df, harm_only


@app.cell
def _():
    # Automatically loads local data/harmonized (verifying against pinned v1.1.0), local cache, or Zenodo
    h = ihds.load_harmonized()
    mo.md(
        f"Loaded `{h.info.name}` from **{h.info.source_kind}** (`{h.info.location}`), "
        f"pinned DOI `{h.info.version_doi}`, matches pinned: `{h.info.matches_pinned}` — "
        f"**{h.subjects.height}** subjects, **{h.records.height}** harmonized records."
    )
    return (h,)


@app.cell
def _(h):
    # Objective metrological, demographic, coordinate, and independence confidence table
    conf_tbl = ihds.dataset_confidence_table(h, harmonized_only=True)
    conf_tbl.select(
        [
            "dataset",
            "n_subjects",
            "n_records",
            "native_fs_hz_min",
            "age_completeness_pct",
            "signal_domain_concern",
            "coordinate_domain_concern",
            "metadata_domain_concern",
            "independence_domain_concern",
        ]
    )
    return (conf_tbl,)


@app.cell
def _(h):
    # Transparent cohort selection: older adults (>= 60 y), eyes open on rigid surface
    older_eo = ihds.select_cohort(
        h,
        age_range=(60.0, None),
        vision="open",
        surface="rigid",
        deduplicate_overlaps="pool_include",
        missing="exclude",
    )
    # Specific condition selection: Parkinson's disease / parkinsonian syndrome
    pd_sel = ihds.select_cohort(h, conditions="pd", surface="rigid")
    mo.md(
        f"- **Older adults (>= 60 y, EO rigid):** {older_eo.coverage['n_matched_rows']} records across "
        f"{older_eo.coverage['n_matched_unique_persons']} unique participants "
        f"(by dataset: `{older_eo.coverage['by_dataset']}`).\n"
        f"- **Parkinson's / parkinsonism (rigid):** {pd_sel.coverage['n_matched_rows']} records across "
        f"{pd_sel.coverage['n_matched_unique_persons']} unique participants "
        f"(by dataset: `{pd_sel.coverage['by_dataset']}`)."
    )
    return older_eo, pd_sel


@app.cell
def _(h):
    # Join distinct typed physical-activity & clinical covariates from public integrated releases
    sub = ihds.filter_records(h, datasets=["santos16", "santos17", "boari21"], vision="open", surface="rigid")
    enriched, cov_report = ihds.attach_integrated_covariates(
        sub,
        covariates=(
            "ipaq_category",
            "physical_activity_days_week",
            "falls_12m",
            "medication_state",
            "on_updrs_iii",
            "off_updrs_iii",
        ),
    )
    cov_df = pl.DataFrame(
        [{"covariate": k, **v} for k, v in cov_report.items()]
    )
    cov_df
    return cov_df, cov_report, enriched, sub


@app.cell
def _(h):
    # Rotate 1 sample record from canonical ml_ap_v_rhs to force-plate ap_ml_down_rhs (X=AP, Y=ML, Z=-V)
    sample_rid = h.records.filter(pl.col("has_grf_3d") == True).select("record_id").head(1).item()  # noqa: E712
    grf_one = h.signals("grf", lazy=False, record_ids=[sample_rid]).head(5)
    grf_fp = ihds.to_frame(grf_one, "ap_ml_down_rhs", modality="grf", keep_original=True)
    grf_fp.select(["record_id", "sample", "grf_ml", "grf_ap", "grf_v", "grf_x", "grf_y", "grf_z", "grf_frame"])
    return grf_fp, grf_one, sample_rid


@app.cell
def _(older_eo):
    # Provenance-exact "Cite Both" summary & BibTeX for ONLY the datasets present in older_eo
    summary_md = ihds.cite(older_eo.df, include_methods=["prieto96", "quijoux21"])
    bibtex_str = ihds.export_bibtex(older_eo.df, include_methods=["prieto96", "quijoux21"])
    mo.md(summary_md + "\n```bibtex\n" + bibtex_str[:1200] + "\n...\n```")
    return bibtex_str, summary_md


if __name__ == "__main__":
    app.run()
