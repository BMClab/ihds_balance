"""Tests for ihds_balance.query (cohort filtering, covariate joins, post-aggregation CV, BibTeX)."""

from __future__ import annotations

import polars as pl
import pytest

from ihds_balance import data as ihds_data
from ihds_balance import integration as ihds
from ihds_balance import query


def _require_local_harmonized() -> ihds_data.HarmonizedDataset:
    root = ihds.repo_root()
    if not (root / "data" / "harmonized" / "metadata.json").is_file():
        pytest.skip("Local data/harmonized not materialized")
    return ihds_data.load_harmonized()


def test_add_age_group_and_health_status_synthetic() -> None:
    df = pl.DataFrame(
        {
            "age_years": [25.0, 40.0, 59.9, 60.0, 78.0, float("nan"), None],
            "clinical_group": [
                "healthy",
                "community_adult",
                "elderly_nonfaller",
                "elderly_faller",
                "parkinsons",
                "healthy",
                "elderly_faller_label_conflict",
            ],
        }
    )
    out = query.add_health_status(query.add_age_group(df))
    assert out["age_group"].to_list() == ["young", "middle", "middle", "older", "older", None, None]
    assert out["health_status"].to_list() == ["healthy", "community", "community", "clinical", "clinical", "healthy", "conflict"]

    # NaN age excluded under missing="exclude"
    sel = query.select_cohort(df.with_columns(pl.lit("d1").alias("dataset")), age_range=(60.0, None), deduplicate_overlaps="none")
    assert sel.df.height == 2


def test_select_cohort_missingness_and_post_filter_within_selection() -> None:
    h = _require_local_harmonized()

    sel_pool = query.select_cohort(h, deduplicate_overlaps="pool_include")
    sel_none = query.select_cohort(h, deduplicate_overlaps="none")
    assert sel_none.df.height == 5313
    assert sel_pool.df.height == 5295
    assert sel_pool.df.height < sel_none.df.height
    assert sel_pool.coverage["n_matched_unique_persons"] == sel_pool.coverage["n_matched_subjects"]

    # within_selection retains audiffren16's 9 overlap subjects when bargiotas21 is NOT selected
    sel_aud_pool = query.select_cohort(h, datasets="audiffren16", deduplicate_overlaps="pool_include")
    sel_aud_within = query.select_cohort(h, datasets="audiffren16", deduplicate_overlaps="within_selection")
    assert sel_aud_within.coverage["n_matched_subjects"] > sel_aud_pool.coverage["n_matched_subjects"]

    # Regression for Codex M1 / Claude M9: selecting fallers across audiffren16 & bargiotas21
    # must deduplicate AFTER clinical filter so surviving audiffren16 fallers (whose bargiotas21
    # copies are labeled parkinsonian_syndrome, NOT elderly_faller) are NOT dropped!
    sel_fall_within = query.select_cohort(
        h, datasets=["audiffren16", "bargiotas21"], conditions="faller", deduplicate_overlaps="within_selection"
    )
    sel_fall_pool = query.select_cohort(
        h, datasets=["audiffren16", "bargiotas21"], conditions="faller", deduplicate_overlaps="pool_include"
    )
    assert sel_fall_within.df.height > sel_fall_pool.df.height

    # When both datasets selected without conflicting filter, within_selection equals pool_include
    sel_both_within = query.select_cohort(h, datasets=["audiffren16", "bargiotas21"], deduplicate_overlaps="within_selection")
    sel_both_pool = query.select_cohort(h, datasets=["audiffren16", "bargiotas21"], deduplicate_overlaps="pool_include")
    assert sel_both_within.df.height == sel_both_pool.df.height

    # Missingness modes on age_range
    sel_excl = query.select_cohort(h, age_range=(60, None), missing="exclude")
    sel_incl = query.select_cohort(h, age_range=(60, None), missing="include")
    assert sel_excl.coverage["n_matched_missing_age"] == 0
    assert sel_incl.coverage["n_matched_missing_age"] > 0
    with pytest.raises(ValueError, match="missing/non-finite rows"):
        query.select_cohort(h, age_range=(60, None), missing="raise")

    # Santos16 >= 60 y open/rigid cohort matches Quijoux Table 7 exactly (76 subjects, 228 trials)
    s16_60 = query.select_cohort(h, datasets="santos16", age_range=(60, None), vision="open", surface="rigid")
    assert s16_60.coverage["n_matched_subjects"] == 76
    assert s16_60.df.height == 228


def test_attach_integrated_covariates_real_joins_and_guards() -> None:
    h = _require_local_harmonized()
    root = ihds.repo_root()
    for ds_id in ("santos16", "santos17", "boari21"):
        if not (root / "data" / "public_exports" / ds_id / "metadata.json").is_file():
            pytest.skip(f"Local data/public_exports/{ds_id} not materialized")

    sub = query.filter_records(h, datasets=["santos16", "santos17", "boari21"])
    enriched, cov = query.attach_integrated_covariates(sub)

    assert enriched.height == sub.height
    assert {"n_measured", "n_missing_in_collected", "n_not_collected"} == set(cov["ipaq_category"].keys())
    assert cov["ipaq_category"]["n_measured"] > 0
    assert cov["ipaq_category"]["n_not_collected"] > 0
    assert cov["on_updrs_ii"]["n_measured"] > 0
    assert cov["physical_activity_days_week"]["n_measured"] > 0

    # Refuses duplicate covariate attachment cleanly
    with pytest.raises(ValueError, match="already present"):
        query.attach_integrated_covariates(enriched, covariates=["ipaq_category"])


def test_post_aggregation_cv_zero_leakage_and_raw_features_guard() -> None:
    h = _require_local_harmonized()
    df_all = query.filter_records(h, deduplicate_overlaps="none")

    # Regression for Codex C1: CV AFTER aggregate_by_subject MUST still purge all 9 shared participants!
    agg_all = query.aggregate_by_subject(df_all, by=("dataset", "vision", "surface"), agg="median")
    assert "overlap_group_id" in agg_all.columns
    assert "person_key" in agg_all.columns

    folds_agg = query.leave_one_dataset_out(agg_all, target_col="health_status")
    by_ds_agg = {f.test_dataset: f for f in folds_agg}
    assert by_ds_agg["audiffren16"].n_purged_overlap > 0
    assert by_ds_agg["bargiotas21"].n_purged_overlap > 0

    pkeys_agg = agg_all["person_key"].to_list()
    for name in ("audiffren16", "bargiotas21"):
        f = by_ds_agg[name]
        assert {pkeys_agg[i] for i in f.train_indices}.isdisjoint({pkeys_agg[i] for i in f.test_indices})

    splits_agg = query.subject_group_split(agg_all, n_splits=5, seed=42)
    for tr, te in splits_agg:
        assert {pkeys_agg[i] for i in tr}.isdisjoint({pkeys_agg[i] for i in te})

    # Passing raw h.features (lacks overlap_group_id/person_key) to LODO or aggregate_by_subject MUST raise!
    with pytest.raises(ValueError, match="without 'overlap_group_id' or 'person_key'"):
        query.leave_one_dataset_out(h.features)
    with pytest.raises(ValueError, match="without 'overlap_group_id' or 'person_key'"):
        query.aggregate_by_subject(h.features)

    # Signed ellipse angle in aggregate_by_subject uses axial mean (-89 and +89 -> +-90, not 0!)
    ang_df = pl.DataFrame(
        {
            "subject_id": ["s1", "s1"],
            "dataset": ["d1", "d1"],
            "vision": ["open", "open"],
            "surface": ["rigid", "rigid"],
            "condition_raw": ["c", "c"],
            "cop_ellipse_angle_deg": [-89.0, 89.0],
        }
    )
    ang_agg = query.aggregate_by_subject(ang_df)
    assert abs(abs(float(ang_agg["cop_ellipse_angle_deg"][0])) - 90.0) < 1e-9


def test_cite_and_export_bibtex_single_string_and_unknown_guard() -> None:
    # Single string must work (not iterate over characters!) and include harmonized DOI for harmonized datasets
    txt_one = query.cite("santos16")
    assert "`santos16`" in txt_one
    assert "10.5281/zenodo.25021565" in txt_one
    bib_one = query.export_bibtex("santos16", include_methods=["julienne24", "nikolakopoulou20", "julienne24"])
    assert "ihds_balance_harmonized" in bib_one
    assert bib_one.count("julienne2024normative") == 1
    assert "nikolakopoulou2020cinema" in bib_one

    # Unknown dataset ID raises ValueError
    with pytest.raises(ValueError, match="Unknown dataset"):
        query.cite("nonexistent99")
    with pytest.raises(ValueError, match="Unknown dataset"):
        query.export_bibtex(["santos16", "nonexistent99"])

    # CohortSelection passed directly to cite() / export_bibtex()
    sel = query.select_cohort(
        pl.DataFrame({"record_id": ["r1"], "subject_id": ["s1"], "dataset": ["santos16"], "pool_include": [True]}),
    )
    assert "10.5281/zenodo.25021565" in query.cite(sel)
    assert "santos16" in query.export_bibtex(sel)

    # Integrated-only dataset (oreilly25) cites its integrated Zenodo DOI rather than harmonized DOI by default
    bib_int = query.export_bibtex("oreilly25")
    assert "ihds_balance_oreilly25" in bib_int
    assert "ihds_balance_harmonized" not in bib_int
    assert "10.5281/zenodo.24956527" in bib_int


def test_c2_select_cohort_sex_normalization_and_validation() -> None:
    """C-2: select_cohort(sex=...) maps female/male to F/M case-insensitively and rejects unknown values."""
    df = pl.DataFrame(
        {
            "dataset": ["d1", "d1", "d1"],
            "subject_id": ["s1", "s2", "s3"],
            "sex": ["F", "M", None],
            "pool_include": [True, True, True],
        }
    )
    assert query.select_cohort(df, sex="female").df["subject_id"].to_list() == ["s1"]
    assert query.select_cohort(df, sex="MALE").df["subject_id"].to_list() == ["s2"]
    assert query.select_cohort(df, sex=["female", "m"]).df.height == 2
    with pytest.raises(ValueError, match="Unknown sex value"):
        query.select_cohort(df, sex="unknown_sex")


def test_tk02_stale_or_null_overlap_keys_rejected() -> None:
    """TK-02: all-null, partial, or conflicting overlap_group_id for known overlapping participants MUST raise."""
    # Confirmed pair from participant_overlap.json: audiffren16:faller_00 <-> bargiotas21:faller_09
    base = pl.DataFrame(
        {
            "dataset": ["audiffren16", "bargiotas21", "audiffren16", "bargiotas21"],
            "subject_id": ["audiffren16:faller_00", "bargiotas21:faller_09", "audiffren16:nonfaller_01", "bargiotas21:nonfaller_01"],
            "cop_rms_ap": [5.0, 5.0, 4.0, 6.0],
        }
    )
    # All-null overlap_group_id must be rejected by LODO, subject_group_split, aggregate_by_subject
    all_null = base.with_columns(pl.lit(None, dtype=pl.Utf8).alias("overlap_group_id"))
    with pytest.raises(ValueError, match="missing/null 'overlap_group_id'"):
        query.leave_one_dataset_out(all_null)
    with pytest.raises(ValueError, match="missing/null 'overlap_group_id'"):
        query.subject_group_split(all_null, n_splits=2)
    with pytest.raises(ValueError, match="missing/null 'overlap_group_id'"):
        query.aggregate_by_subject(all_null)

    # Stale/conflicting keys (different keys for the two halves of the same person) must raise
    stale = base.with_columns(
        pl.Series("overlap_group_id", ["ovl_001", "ovl_999", None, None], dtype=pl.Utf8)
    )
    with pytest.raises(ValueError, match="inconsistent/stale overlap keys"):
        query.leave_one_dataset_out(stale)

    # Properly enriched canonical key passes and purges the shared person in both LODO folds
    good = base.with_columns(
        pl.Series("overlap_group_id", ["ovl_001", "ovl_001", None, None], dtype=pl.Utf8)
    )
    folds = {f.test_dataset: f for f in query.leave_one_dataset_out(good)}
    assert folds["audiffren16"].n_purged_overlap == 1
    assert folds["bargiotas21"].n_purged_overlap == 1

    # C-11: null canonical person_key raises ValueError (not TypeError)
    with pytest.raises(ValueError, match="null canonical person_key"):
        query.subject_group_split(pl.DataFrame({"subject_id": ["s1", None, "s2"]}), n_splits=2)


def test_tk05_aggregate_by_subject_absolute_vs_signed_angles() -> None:
    """TK-05 / C-6: absolute ellipse angles use scalar mean/median while signed angles use axial circular mean."""
    df = pl.DataFrame(
        {
            "subject_id": ["s1", "s1", "s1"],
            "dataset": ["d1", "d1", "d1"],
            "vision": ["open", "open", "open"],
            "surface": ["rigid", "rigid", "rigid"],
            "condition_raw": ["c", "c", "c"],
            "cop_ellipse_angle_deg": [-89.0, 89.0, 90.0],
            "cop_ellipse_angle_abs_deg": [0.0, 0.0, 90.0],
            "quijoux21__cop_ellipse_angle_abs_deg": [0.0, 0.0, 90.0],
            "yamamoto15__cop_ellipse_angle_abs_deg": [0.0, 0.0, 90.0],
        }
    )
    agg_mean = query.aggregate_by_subject(df, agg="mean")
    assert abs(abs(float(agg_mean["cop_ellipse_angle_deg"][0])) - 90.0) < 1e-6
    assert abs(float(agg_mean["cop_ellipse_angle_abs_deg"][0]) - 30.0) < 1e-9
    assert abs(float(agg_mean["quijoux21__cop_ellipse_angle_abs_deg"][0]) - 30.0) < 1e-9
    assert abs(float(agg_mean["yamamoto15__cop_ellipse_angle_abs_deg"][0]) - 30.0) < 1e-9

    agg_med = query.aggregate_by_subject(df, agg="median")
    assert abs(float(agg_med["cop_ellipse_angle_abs_deg"][0]) - 0.0) < 1e-9


def test_c4_attach_integrated_covariates_mapping_and_root_dir(tmp_path) -> None:
    """C-4: attach_integrated_covariates supports Mapping[dataset, path] and a root directory of per-dataset folders."""
    import json

    pub_root = tmp_path / "pub_exports"
    for ds_id, col_name, col_val in (("santos16", "ipaq_s", "High"), ("santos17", "physical_activity", 4)):
        d = pub_root / ds_id
        d.mkdir(parents=True)
        tbl = pl.DataFrame({"trial": [f"{ds_id}_t1"], col_name: [col_val]})
        pq = d / f"{ds_id}__trials.parquet"
        tbl.write_parquet(pq)
        meta = {
            "dataset": ds_id,
            "release_tier": "public_export",
            "resources": {"trials": {"path": pq.name, "rows": 1}},
        }
        (d / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    recs = pl.DataFrame(
        {
            "record_id": ["santos16:santos16_t1", "santos17:santos17_t1"],
            "dataset": ["santos16", "santos17"],
            "source_trial_id": ["santos16_t1", "santos17_t1"],
        }
    )
    # 1. Root directory of per-dataset folders
    out_root, cov_root = query.attach_integrated_covariates(
        recs, covariates=["ipaq_category", "physical_activity_days_week"], source=pub_root
    )
    assert out_root["ipaq_category"].to_list() == ["High", None]
    assert out_root["physical_activity_days_week"].to_list() == [None, 4]
    assert cov_root["ipaq_category"]["n_measured"] == 1

    # 2. Explicit per-dataset Mapping[dataset, path]
    out_map, _ = query.attach_integrated_covariates(
        recs,
        covariates=["ipaq_category", "physical_activity_days_week"],
        source={"santos16": pub_root / "santos16", "santos17": pub_root / "santos17"},
    )
    assert out_map["ipaq_category"].to_list() == ["High", None]
    assert out_map["physical_activity_days_week"].to_list() == [None, 4]


def test_tk08_cite_and_bibtex_accept_integrated_handle_and_tier_agreement(tmp_path) -> None:
    """TK-08 & C-12: IntegratedDataset works in cite()/export_bibtex(), local unmatched builds aren't misattributed, tiers agree."""
    import json

    d = tmp_path / "audiffren16"
    d.mkdir()
    pl.DataFrame({"trial": ["t1"]}).write_parquet(d / "audiffren16__trials.parquet")
    (d / "metadata.json").write_text(
        json.dumps(
            {
                "dataset": "audiffren16",
                "release_tier": "public_export",
                "resources": {"trials": {"path": "audiffren16__trials.parquet", "rows": 1}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="differs from pinned Zenodo release"):
        ds_local = ihds_data.load_dataset("audiffren16", source=d)
    assert ds_local.info.matches_pinned is False

    # Must accept IntegratedDataset directly (no TypeError!), cite integrated tier (not harmonized), and mark local/unmatched
    bib_local = query.export_bibtex(ds_local)
    txt_local = query.cite(ds_local)
    assert "ihds_balance_harmonized" not in bib_local
    assert "ihds_balance_audiffren16_local" in bib_local
    assert "local/unmatched" in txt_local
    assert "10.5281/zenodo.25021565" not in txt_local

    # Bare harmonizable dataset ID: cite() and export_bibtex() agree on default harmonized tier (no integrated DOI unless requested)
    txt_harm = query.cite("audiffren16")
    bib_harm = query.export_bibtex("audiffren16")
    assert "10.5281/zenodo.25021565" in txt_harm and "IHDS integrated:" not in txt_harm
    assert "ihds_balance_harmonized" in bib_harm and "ihds_balance_audiffren16" not in bib_harm

    # Explicit tier="integrated" cites integrated DOI in BOTH cite() and export_bibtex()
    txt_int = query.cite("audiffren16", tier="integrated")
    bib_int = query.export_bibtex("audiffren16", tier="integrated")
    assert "10.5281/zenodo.25021565" not in txt_int and "IHDS integrated:" in txt_int
    assert "ihds_balance_harmonized" not in bib_int and "ihds_balance_audiffren16" in bib_int

    # C-12: BibTeX parser ignores @comment and @string blocks
    parsed = query._parse_bibtex_entries("@comment{ignore_me,}\n@string{j = {Journal}}\n@article{real2020, title={Ok}}")
    assert list(parsed.keys()) == ["real2020"]


def test_audit_9_select_cohort_preserves_unmatched_and_matched_provenance_in_citations() -> None:
    """Audit #9: CohortSelection carries source_info so cite()/export_bibtex() match the parent handle's provenance."""
    from pathlib import Path

    mini = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "mini_harmonized"
    with pytest.warns(UserWarning, match="differs from pinned Zenodo release"):
        h_local = ihds_data.load_harmonized(source=mini)
    sel_local = query.select_cohort(h_local, datasets="santos16")
    assert sel_local.source_info == h_local.info
    txt_sub = query.cite(sel_local)
    bib_sub = query.export_bibtex(sel_local)
    assert "local/unmatched" in txt_sub and "10.5281/zenodo.25021565" not in txt_sub
    assert "ihds_balance_harmonized_local" in bib_sub and "10.5281/zenodo.25021565" not in bib_sub

    # Matched handle retains production citation behavior
    sel_matched = query.CohortSelection(
        df=sel_local.df,
        coverage=sel_local.coverage,
        source_info=ihds_data.ReleaseInfo(
            "harmonized",
            "harmonized",
            "25021565",
            "10.5281/zenodo.25021565",
            "10.5281/zenodo.24983198",
            "local",
            str(mini),
            True,
            version="1.1.0",
            content_verified=True,
        ),
    )
    assert "10.5281/zenodo.25021565" in query.cite(sel_matched)
    assert "ihds_balance_harmonized," in query.export_bibtex(sel_matched)


def test_audit_8_aggregate_by_subject_rejects_explicit_missing_grouping_key() -> None:
    """Audit #8: caller-requested missing grouping keys in aggregate_by_subject(by=...) must raise ValueError."""
    df = pl.DataFrame(
        {
            "subject_id": ["s1", "s1"],
            "dataset": ["santos16", "santos16"],
            "vision": ["open", "open"],
            "surface": ["rigid", "rigid"],
            "cop_mean_vel_2d": [10.0, 12.0],
        }
    )
    # Default by=None skips absent optional default columns (condition_raw) cleanly
    agg_def = query.aggregate_by_subject(df)
    assert agg_def.height == 1
    # Explicit by=(...) with a missing label (e.g. dropped 'cohort') MUST raise ValueError
    with pytest.raises(ValueError, match="grouping column\\(s\\) not found.*cohort"):
        query.aggregate_by_subject(df, by=("cohort", "dataset", "vision", "surface"))


def test_codex_1_2_3_23_overlap_cherian_and_local_covariates(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Codex #1, #2, #3, #23: release-format overlap dedup & LODO guard, Cherian unknown status, source='local'."""
    # #1 & #2: Release-format double-underscore IDs without overlap_group_id / duplicate_of (like plain features.parquet)
    plain_feats = pl.DataFrame(
        {
            "dataset": ["audiffren16", "bargiotas21", "audiffren16", "bargiotas21"],
            "subject_id": [
                "audiffren16__faller_00",
                "bargiotas21__faller_09",
                "audiffren16__nonfaller_01",
                "bargiotas21__nonfaller_01",
            ],
            "record_id": [
                "audiffren16__faller_00_open",
                "bargiotas21__faller_09_open",
                "audiffren16__nonfaller_01_open",
                "bargiotas21__nonfaller_01_open",
            ],
            "pool_include": [False, True, True, True],
            "vision": ["open", "open", "open", "open"],
            "surface": ["rigid", "rigid", "rigid", "rigid"],
            "cop_rms_ap": [5.0, 5.0, 4.0, 6.0],
        }
    )
    # Within-selection dedup on plain features drops the audiffren16 duplicate and counts 3 unique persons
    sel_both = query.select_cohort(plain_feats, deduplicate_overlaps="within_selection")
    assert sel_both.df.height == 3
    assert "audiffren16__faller_00_open" not in sel_both.df["record_id"].to_list()
    assert "bargiotas21__faller_09_open" in sel_both.df["record_id"].to_list()
    assert sel_both.coverage["n_matched_unique_persons"] == 3

    # When filtering removes canonical bargiotas21 copy, audiffren16 copy MUST survive
    sel_aud = query.select_cohort(plain_feats, datasets="audiffren16", deduplicate_overlaps="within_selection")
    assert sel_aud.df.height == 2
    assert "audiffren16__faller_00_open" in sel_aud.df["record_id"].to_list()

    # #2: Projected records aliasing double-underscore subject_id to person_key MUST be rejected
    proj_leaky = plain_feats.select("dataset", "record_id", pl.col("subject_id").alias("person_key"))
    with pytest.raises(ValueError, match="missing/null 'overlap_group_id'"):
        query.leave_one_dataset_out(proj_leaky)
    with pytest.raises(ValueError, match="missing/null 'overlap_group_id'"):
        query.subject_group_split(proj_leaky, n_splits=2)
    with pytest.raises(ValueError, match="missing/null 'overlap_group_id'"):
        query.aggregate_by_subject(proj_leaky)

    # Properly enriched double-underscore frame passes and purges the shared person in both LODO folds
    enriched = plain_feats.with_columns(pl.Series("overlap_group_id", ["ovl_001", "ovl_001", None, None], dtype=pl.Utf8))
    folds = {f.test_dataset: f for f in query.leave_one_dataset_out(enriched)}
    assert folds["audiffren16"].n_purged_overlap == 1
    assert folds["bargiotas21"].n_purged_overlap == 1

    # #3: Frozen v1.0.0 Cherian archived clinical_group="healthy" maps to derived health_status="unknown"
    ch_s17 = pl.DataFrame(
        {
            "dataset": ["cherian26", "cherian26", "santos17"],
            "subject_id": ["cherian26__s1", "cherian26__s2", "santos17__s1"],
            "record_id": ["cherian26__r1", "cherian26__r2", "santos17__r1"],
            "clinical_group": ["healthy", "healthy", "healthy"],
            "pool_include": [True, True, True],
        }
    )
    sel_h = query.select_cohort(ch_s17, health_status="healthy")
    assert sel_h.df["dataset"].to_list() == ["santos17"]
    sel_u = query.select_cohort(ch_s17, health_status="unknown")
    assert sel_u.df["dataset"].to_list() == ["cherian26", "cherian26"]
    assert sel_u.df["clinical_group"].to_list() == ["healthy", "healthy"]  # archived column preserved

    # #23: attach_integrated_covariates(..., source="local") uses local-only lookup (never Path("local"))
    from ihds_balance import _resources

    row_s16 = pl.DataFrame(
        {"dataset": ["santos16"], "record_id": ["santos16__t1"], "source_trial_id": ["t1"], "subject_id": ["santos16__s1"]}
    )
    monkeypatch.setattr(_resources, "optional_repo_root", lambda _r=None: None)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="source='local'"):
        query.attach_integrated_covariates(
            row_s16,
            covariates=["ipaq_category"],
            source="local",
            cache_dir=tmp_path / "empty_cache",
        )


def test_claude_a4_a9_a10_a11_citation_year_age_bins_vocab_warning_and_bibtex_escape() -> None:
    """Claude A-4 (publication_date before updated_utc), A-9 (stale age_group), A-10 (categorical warnings), A-11 (BibTeX path escape)."""
    # A-4: publication_date takes precedence over updated_utc
    assert query._release_year({"publication_date": "2026-12-08", "updated_utc": "2028-01-05"}) == 2026

    # A-9: Recomputes age_group when custom age_bins are provided on an already-enriched frame
    df = pl.DataFrame(
        {
            "dataset": ["santos16", "santos16"],
            "subject_id": ["s1", "s2"],
            "age_years": [25.0, 55.0],
            "age_group": ["stale_old", "stale_old"],
            "vision": ["open", "open"],
            "surface": ["rigid", "rigid"],
            "pool_include": [True, True],
        }
    )
    sel = query.select_cohort(df, age_group="custom_young", age_bins={"custom_young": (0.0, 40.0), "custom_older": (40.0, None)})
    assert sel.df["subject_id"].to_list() == ["s1"]

    # A-10: Unknown categorical filter value emits UserWarning instead of silently returning 0 rows
    with pytest.warns(UserWarning, match="unrecognized value"):
        sel_bad = query.select_cohort(df, vision="eyes_open")
    assert sel_bad.df.height == 0

    # A-11: Local path with LaTeX special characters is wrapped in \detokenize{...}
    assert query._bibtex_safe_path("/tmp/my_dir/100%/a{b}") == r"\detokenize{/tmp/my_dir/100%/a(b)}"


def test_claude_a1_a3_a8_a9_a11_surface_vocab_age_bins_missing_and_guards() -> None:
    """A-1 (real surface vocab), A-3 (custom age_bins missingness), A-9 (n_dropped_overlap), A-11 (null subject / bad target_col)."""
    df = pl.DataFrame(
        {
            "dataset": ["mangalam25", "santos16", "santos16"],
            "subject_id": ["s1", "s2", "s3"],
            "age_years": [25.0, 45.0, None],
            "vision": ["open", "open", "open"],
            "surface": ["wobble_board", "rigid", "rigid"],
            "pool_include": [True, True, True],
        }
    )
    # A-1: wobble_board is a valid surface and MUST NOT emit an unrecognized warning
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sel_wb = query.select_cohort(df, surface="wobble_board")
    assert sel_wb.df.height == 1
    assert not [w for w in caught if "unrecognized" in str(w.message)]

    # A-3: Known age=45 outside custom bins (18-30, 65+) MUST NOT be treated as missing under missing='include'
    bins = {"young": (18.0, 30.0), "older": (65.0, None)}
    sel_inc = query.select_cohort(df, age_group="young", age_bins=bins, missing="include")
    assert sel_inc.df["subject_id"].to_list() == ["s1", "s3"]  # s2 (age=45) excluded!
    assert sel_inc.coverage["n_dropped_overlap"] == 0

    # A-11: aggregate_by_subject rejects null subject_id; leave_one_dataset_out rejects missing target_col
    null_df = pl.DataFrame({"dataset": ["santos16"], "subject_id": [None], "cop_rms_ap": [5.0]})
    with pytest.raises(ValueError, match="null canonical person_key"):
        query.aggregate_by_subject(null_df)
    with pytest.raises(ValueError, match="target_col='typo' not found"):
        query.leave_one_dataset_out(df, target_col="typo")



def test_baseline_only_keeps_single_task_baseline_conditions() -> None:
    df = pl.DataFrame(
        {
            "record_id": ["r1", "r2", "r3", "r4"],
            "dataset": ["mangalam25", "mangalam25", "santos16", "unlisted_ds"],
            "subject_id": ["s1", "s1", "s2", "s3"],
            "condition_raw": ["rigid_none", "rigid_dual_task", "open_rigid", "open_rigid"],
            "pool_include": [True, True, True, True],
        }
    )
    kept = query.select_cohort(df, baseline_only=True, deduplicate_overlaps="none").df
    assert kept["record_id"].to_list() == ["r1", "r3"]
    assert query.select_cohort(df, deduplicate_overlaps="none").df.height == 4
    with pytest.raises(ValueError, match="baseline_only"):
        query.select_cohort(df.drop("condition_raw"), baseline_only=True, deduplicate_overlaps="none")


class _FakeDonor:
    def __init__(self, verified: bool, location: str = "somewhere") -> None:
        self.info = type("Info", (), {"content_verified": verified, "location": location})()


def test_covariate_donor_prefers_local_copy_and_downloads_only_requested_tables(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_load(dataset, source="auto", **kw):
        calls.append({"dataset": dataset, "source": source, **kw})
        if source == "local":
            raise FileNotFoundError("no local export")
        return _FakeDonor(True)

    monkeypatch.setattr(query.ihds_data, "load_dataset", fake_load)
    out = query._load_covariate_donor(
        "boari21", source="auto", tables=("trials", "subjects"), cache_dir=None, repo_root=None, download=True
    )
    assert out.info.content_verified
    assert [c["source"] for c in calls] == ["local", "auto"]
    assert calls[1]["download"] is True and calls[1]["tables"] == ("trials", "subjects")

    calls.clear()
    query._load_covariate_donor(
        "boari21", source="auto", tables=("trials",), cache_dir=None, repo_root=None, download=False
    )
    assert len(calls) == 1 and "download" not in calls[0]


def test_covariate_donor_never_uses_modified_local_copy_for_verified_runs(monkeypatch) -> None:
    """A local donor that differs from the pinned release must not feed a verified run."""
    calls: list[dict] = []

    def fake_load(dataset, source="auto", **kw):
        calls.append({"source": source, **kw})
        # The local export exists but does not match the pinned checksums; the cache download does
        return _FakeDonor(verified=bool(kw.get("download")), location=f"{source}")

    monkeypatch.setattr(query.ihds_data, "load_dataset", fake_load)
    kw = {"tables": ("trials",), "cache_dir": None, "repo_root": None}

    ds = query._load_covariate_donor("boari21", source="auto", download=True, require_verified=True, **kw)
    assert ds.info.content_verified
    assert [c["source"] for c in calls] == ["local", "auto"] and calls[1]["download"] is True

    # Without download the modified copy is the only candidate: publication runs must stop
    with pytest.raises(ValueError, match="not checksum-verified"):
        query._load_covariate_donor("boari21", source="auto", download=False, require_verified=True, **kw)
    # Exploratory use is unchanged
    assert not query._load_covariate_donor("boari21", source="auto", download=False, **kw).info.content_verified
