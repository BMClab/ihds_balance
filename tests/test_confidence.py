"""Tests for ihds_balance.confidence (REML+HKSJ, scale invariance, strata/overlap guards, CINeMA coherence)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ihds_balance import confidence, query
from ihds_balance import data as ihds_data
from ihds_balance import integration as ihds


def test_dataset_confidence_table_catalog_prefilter_ap_only_and_no_data() -> None:
    tbl17 = confidence.dataset_confidence_table(harmonized_only=True)
    assert tbl17.height == 17
    by_ds = {r["dataset"]: r for r in tbl17.iter_rows(named=True)}

    # Confirmed & unassessed overlap flags
    assert by_ds["audiffren16"]["independence_domain_concern"] == "major_concerns"
    assert by_ds["bargiotas21"]["independence_domain_concern"] == "major_concerns"
    assert by_ds["santos16"]["independence_domain_concern"] == "some_concerns"

    # Regression for Claude C3 / Codex M14: AP-only unverified polarity dataset (funato16) gets major_concerns!
    assert by_ds["funato16"]["polarity_confidence"] == "ap_only:unverified"
    assert by_ds["funato16"]["coordinate_domain_concern"] == "major_concerns"

    # Regression for Codex M14: upstream prefilter vocabulary (skipped_upstream_lpf_*) is detected accurately!
    if by_ds["santos16"]["native_fs_hz_min"] is not None:
        assert by_ds["santos16"]["pre_filtered_pct"] == 100.0
        assert by_ds["santos16"]["signal_domain_concern"] == "some_concerns"
        assert by_ds["engel25"]["pre_filtered_pct"] == 100.0
        assert by_ds["audiffren16"]["signal_domain_concern"] == "major_concerns"
        assert by_ds["audiffren16"]["metadata_domain_concern"] == "major_concerns"

    tbl26 = confidence.dataset_confidence_table(harmonized_only=False)
    assert tbl26.height == 26


def test_assess_cohort_confidence_guards_reml_hksj_and_scale_invariance() -> None:
    rng = np.random.default_rng(2026)

    # 1. Homogeneous 5-dataset cohort -> low tau/sd, REML+HKSJ, pi95_reliable=True
    rows_hom: list[dict[str, object]] = []
    for ds_i in range(5):
        for s_i in range(25):
            base = float(rng.normal(10.0, 1.0))
            rows_hom.append(
                {
                    "dataset": f"ds_{ds_i}",
                    "subject_id": f"ds_{ds_i}_s{s_i}",
                    "vision": "open",
                    "surface": "rigid",
                    "cop_mean_vel_2d": base,
                    "duration_s": 30.0,
                    "is_upsampled": False,
                    "age_years": 25.0,
                    "sex": "F",
                    "clinical_group": "healthy",
                }
            )
    df_hom = pl.DataFrame(rows_hom)
    rep_reml = confidence.assess_cohort_confidence(df_hom, "cop_mean_vel_2d", tau2_method="reml")
    rep_dl = confidence.assess_cohort_confidence(df_hom, "cop_mean_vel_2d", tau2_method="dl")
    assert rep_reml.n_datasets == 5 and rep_reml.pi95_reliable is True
    assert rep_reml.hksj_q_star >= 1.0
    assert rep_reml.domain_concerns["heterogeneity"] == "no_concerns"
    assert rep_reml.domain_concerns["dataset_dominance"] == "no_concerns"
    assert rep_reml.domain_concerns["indirectness"] == "no_concerns"
    assert math.isclose(rep_reml.pooled_estimate, rep_dl.pooled_estimate, rel_tol=0.05)

    # 2. Regression for Codex M16 & M8: BOTH DL and REML I^2 & tau/within_sd MUST be 100% invariant to 1e-8 rescaling!
    rows_het = []
    for ds_i, mu in enumerate((5.0, 10.0, 18.0, 28.0)):
        for s_i in range(20):
            rows_het.append(
                {
                    "dataset": f"dh_{ds_i}",
                    "subject_id": f"dh_{ds_i}_s{s_i}",
                    "vision": "open",
                    "surface": "rigid",
                    "cop_mean_vel_2d": float(rng.normal(mu, 1.5)),
                }
            )
    df_het = pl.DataFrame(rows_het)
    df_het_tiny = df_het.with_columns((pl.col("cop_mean_vel_2d") * 1e-8).alias("cop_mean_vel_2d"))
    for tm in ("dl", "reml"):
        r1 = confidence.assess_cohort_confidence(df_het, "cop_mean_vel_2d", tau2_method=tm)  # type: ignore[arg-type]
        r2 = confidence.assess_cohort_confidence(df_het_tiny, "cop_mean_vel_2d", tau2_method=tm)  # type: ignore[arg-type]
        assert math.isclose(r1.i2_pct, r2.i2_pct, abs_tol=1e-7)
        assert math.isclose(r1.tau_over_within_sd, r2.tau_over_within_sd, rel_tol=1e-7)

    # 3. Regression for Claude C1: mixed EO/EC strata MUST raise by default!
    df_mixed = df_hom.with_columns(
        pl.when(pl.col("dataset") == "ds_0").then(pl.lit("closed")).otherwise(pl.lit("open")).alias("vision")
    )
    with pytest.raises(ValueError, match="mixes multiple 'vision' levels"):
        confidence.assess_cohort_confidence(df_mixed, "cop_mean_vel_2d")

    # 4. Regression for Claude C2 / Codex C2: shared person across two datasets MUST raise by default!
    df_dup = df_hom.with_columns(
        pl.when(pl.col("subject_id").is_in(["ds_0_s0", "ds_1_s0"]))
        .then(pl.lit("OV_1"))
        .otherwise(pl.lit(None, dtype=pl.Utf8))
        .alias("overlap_group_id")
    )
    with pytest.raises(ValueError, match="present in multiple datasets"):
        confidence.assess_cohort_confidence(df_dup, "cop_mean_vel_2d")

    # 5. Missing metadata columns MUST rate indirectness as "not_assessed" (never "no_concerns"!)
    df_bare = df_hom.select(["dataset", "subject_id", "cop_mean_vel_2d"])
    rep_bare = confidence.assess_cohort_confidence(df_bare, "cop_mean_vel_2d")
    assert rep_bare.domain_concerns["indirectness"] == "not_assessed"

    # 6. TK-03: Unanchored single-level datasets (even with huge +20 baseline shift) MUST return concern="not_assessed"!
    rows_unanchored: list[dict[str, object]] = []
    for ds_i in range(2):
        for s_i in range(15):
            u = float(rng.normal(10.0, 1.0))
            rows_unanchored.append({"dataset": f"pair_{ds_i}", "subject_id": f"p{ds_i}_{s_i}", "vision": "open", "surface": "rigid", "cop_mean_vel_2d": u})
            rows_unanchored.append({"dataset": f"pair_{ds_i}", "subject_id": f"p{ds_i}_{s_i}", "vision": "closed", "surface": "rigid", "cop_mean_vel_2d": u + 0.0 + float(rng.normal(0.0, 0.2))})
    for s_i in range(20):
        # +20 baseline shift in the single-open cohort while true condition effect is 0
        rows_unanchored.append({"dataset": "only_open", "subject_id": f"oo_{s_i}", "vision": "open", "surface": "rigid", "cop_mean_vel_2d": float(rng.normal(30.0, 1.0))})
        rows_unanchored.append({"dataset": "only_closed", "subject_id": f"oc_{s_i}", "vision": "closed", "surface": "rigid", "cop_mean_vel_2d": float(rng.normal(10.0, 1.0))})
    rep_un = confidence.assess_cohort_confidence(
        pl.DataFrame(rows_unanchored), "cop_mean_vel_2d", log_scale=False, contrast_col="vision", contrast_levels=("closed", "open")
    )
    assert rep_un.contrast_consistency is not None
    assert rep_un.contrast_consistency.indirect_available is False
    assert rep_un.contrast_consistency.indirect_anchored is False
    assert rep_un.contrast_consistency.concern == "not_assessed"
    assert math.isfinite(rep_un.contrast_consistency.unanchored_between_study_diff)

    # 7. TK-03: Anchored Bucher indirect comparison via shared comparator level C cancels arbitrary study baselines!
    rows_anch: list[dict[str, object]] = []
    # Direct A vs B (closed - open = +2.0) at baseline 10
    for ds_i in range(2):
        for s_i in range(15):
            u = float(rng.normal(10.0, 1.0))
            rows_anch.append({"dataset": f"dir_{ds_i}", "subject_id": f"d{ds_i}_{s_i}", "vision": "open", "surface": "rigid", "cop_mean_vel_2d": u})
            rows_anch.append({"dataset": f"dir_{ds_i}", "subject_id": f"d{ds_i}_{s_i}", "vision": "closed", "surface": "rigid", "cop_mean_vel_2d": u + 2.0 + float(rng.normal(0.0, 0.2))})
    # Indirect A vs C (closed - dim = +1.0) at wildly shifted baseline +50!
    for s_i in range(20):
        u = float(rng.normal(60.0, 1.0))
        rows_anch.append({"dataset": "anc_ac", "subject_id": f"ac_{s_i}", "vision": "dim", "surface": "rigid", "cop_mean_vel_2d": u})
        rows_anch.append({"dataset": "anc_ac", "subject_id": f"ac_{s_i}", "vision": "closed", "surface": "rigid", "cop_mean_vel_2d": u + 1.0 + float(rng.normal(0.0, 0.2))})
    # Indirect B vs C (open - dim = -1.0) at baseline 25 -> anchored (A-C)-(B-C) = +2.0 (coherent!)
    for s_i in range(20):
        u = float(rng.normal(25.0, 1.0))
        rows_anch.append({"dataset": "anc_bc", "subject_id": f"bc_{s_i}", "vision": "dim", "surface": "rigid", "cop_mean_vel_2d": u})
        rows_anch.append({"dataset": "anc_bc", "subject_id": f"bc_{s_i}", "vision": "open", "surface": "rigid", "cop_mean_vel_2d": u - 1.0 + float(rng.normal(0.0, 0.2))})
    rep_anch = confidence.assess_cohort_confidence(
        pl.DataFrame(rows_anch), "cop_mean_vel_2d", log_scale=False, contrast_col="vision", contrast_levels=("closed", "open")
    )
    assert rep_anch.contrast_consistency is not None
    assert rep_anch.contrast_consistency.indirect_available is True
    assert rep_anch.contrast_consistency.indirect_anchored is True
    assert rep_anch.contrast_consistency.anchor_level == "dim"
    assert rep_anch.contrast_consistency.concern == "no_concerns"

    # Genuinely conflicting anchored indirect effect (closed - dim = +6.0 => indirect +7.0 vs direct +2.0 -> major_concerns)
    rows_conflict = [
        {**r, "cop_mean_vel_2d": float(r["cop_mean_vel_2d"]) + 5.0}
        if (r["dataset"] == "anc_ac" and r["vision"] == "closed")
        else r
        for r in rows_anch
    ]
    rep_conf = confidence.assess_cohort_confidence(
        pl.DataFrame(rows_conflict), "cop_mean_vel_2d", log_scale=False, contrast_col="vision", contrast_levels=("closed", "open")
    )
    assert rep_conf.contrast_consistency is not None
    assert rep_conf.contrast_consistency.indirect_anchored is True
    assert rep_conf.contrast_consistency.concern == "major_concerns"


def test_c9_and_sci03_dataset_confidence_table_com_only_and_null_fs() -> None:
    """C-9 & SCI-03: CoM-only datasets resolve axis/polarity from CoM (not 'missing'), and all-null native_fs_hz does not crash."""
    tbl = confidence.dataset_confidence_table(harmonized_only=True)
    by_ds = {r["dataset"]: r for r in tbl.iter_rows(named=True)}
    assert by_ds["lau26"]["axis_confidence"] != "missing"
    assert by_ds["cherian26"]["axis_confidence"] != "missing"

    # Synthetic HarmonizedDataset-like object with all-null native_fs_hz
    class _FakeHarm:
        records = pl.DataFrame(
            {
                "dataset": ["santos16"],
                "native_fs_hz": pl.Series([None], dtype=pl.Float64),
                "is_upsampled": [False],
                "cop_lpf_status": ["applied"],
                "duration_s": [30.0],
                "has_cop_2d": [True],
                "has_grf_3d": [True],
                "has_com": [False],
            }
        )
        subjects = pl.DataFrame(
            {
                "dataset": ["santos16"],
                "age_years": [25.0],
                "sex": ["F"],
                "height_m": [1.7],
                "mass_kg": [65.0],
                "clinical_group": ["healthy"],
            }
        )

    tbl_null = confidence.dataset_confidence_table(data=_FakeHarm(), harmonized_only=True)  # type: ignore[arg-type]
    s16_row = tbl_null.filter(pl.col("dataset") == "santos16").to_dicts()[0]
    assert s16_row["native_fs_hz_min"] is None


def test_assess_cohort_confidence_real_harmonized_community_reporting() -> None:
    root = ihds.repo_root()
    if not (root / "data" / "harmonized" / "metadata.json").is_file():
        pytest.skip("Local data/harmonized not materialized")

    h = ihds_data.load_harmonized()
    # Regression for Codex M15: healthy_includes_community=True MUST still report unscreened community % from clinical_group!
    df = query.filter_records(h, health_status="healthy", healthy_includes_community=True, vision="open", surface="rigid")
    rep = confidence.assess_cohort_confidence(df, "cop_mean_vel_2d", log_scale=True)
    assert rep.estimate_kind == "geometric_mean"
    assert rep.n_datasets >= 5
    assert rep.indirectness_metrics["pct_unscreened_community_subjects"] > 20.0
    assert rep.domain_concerns["indirectness"] in ("some_concerns", "major_concerns")

    # Circular/axial angular features must be rejected
    with pytest.raises(ValueError, match="circular/axial angle"):
        confidence.assess_cohort_confidence(df, "cop_ellipse_angle_deg", log_scale=False)


def test_codex_3_8_13_null_person_registry_counts_and_cherian(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Codex #3, #8, #13: registry-only counts are None (not 0), null person/stratum keys rejected, Cherian unknown_health_pct=100."""
    from ihds_balance import features

    # #13: Standalone registry-only table (no local data/harmonized and no cache) reports None for n_subjects/n_records
    from ihds_balance import _resources

    monkeypatch.setattr(_resources, "optional_repo_root", lambda _r=None: None)
    monkeypatch.setattr(ihds_data, "default_cache_dir", lambda _rid: tmp_path / "no_cache")
    monkeypatch.chdir(tmp_path)
    tbl_reg = confidence.dataset_confidence_table(data=None, harmonized_only=True)
    assert tbl_reg.height == 17
    s16 = tbl_reg.filter(pl.col("dataset") == "santos16").row(0, named=True)
    assert s16["n_subjects"] is None and s16["n_records"] is None
    assert s16["signal_domain_concern"] == "not_assessed"

    # #8: Missing person_key rejected in romberg_quotient & assess_cohort_confidence; missing stratum handled separately
    null_person_df = pl.DataFrame(
        {
            "dataset": ["d1", "d1", "d2", "d2"],
            "subject_id": [None, None, "s2", "s3"],
            "vision": ["open", "closed", "open", "closed"],
            "surface": ["rigid", "rigid", "rigid", "rigid"],
            "cop_rms_ap": [1.0, 8.0, 2.0, 4.0],
        }
    )
    with pytest.raises(ValueError, match="missing/null person_key/subject_id"):
        features.romberg_quotient(null_person_df, feature_cols=["cop_rms_ap"])
    with pytest.raises(ValueError, match="missing/null canonical person_key/subject_id"):
        confidence.assess_cohort_confidence(
            null_person_df.filter(pl.col("vision") == "open"),
            "cop_rms_ap",
            log_scale=False,
        )

    # Mixed null and non-null stratum (vision) rejected unless allow_mixed_strata=True
    mixed_stratum_df = pl.DataFrame(
        {
            "dataset": ["d1", "d1", "d2", "d2"],
            "subject_id": ["s1", "s2", "s3", "s4"],
            "vision": ["open", None, "open", "open"],
            "surface": ["rigid", "rigid", "rigid", "rigid"],
            "cop_rms_ap": [1.0, 2.0, 3.0, 4.0],
        }
    )
    with pytest.raises(ValueError, match="mixes missing/null 'vision'"):
        confidence.assess_cohort_confidence(mixed_stratum_df, "cop_rms_ap", log_scale=False)

    # #3: dataset_confidence_table distinguishes Cherian archived "healthy" as unknown_health_pct=100.0
    class _FakeCherianHarm:
        records = pl.DataFrame(
            {
                "dataset": ["cherian26"],
                "native_fs_hz": [100.0],
                "is_upsampled": [False],
                "cop_lpf_status": ["not_applicable"],
                "duration_s": [30.0],
                "has_cop_2d": [False],
                "has_grf_3d": [False],
                "has_com": [True],
            }
        )
        subjects = pl.DataFrame(
            {
                "dataset": ["cherian26"],
                "age_years": [25.0],
                "sex": ["F"],
                "height_m": [1.7],
                "mass_kg": [65.0],
                "clinical_group": ["healthy"],
            }
        )

    tbl_ch = confidence.dataset_confidence_table(data=_FakeCherianHarm(), harmonized_only=True)  # type: ignore[arg-type]
    ch = tbl_ch.filter(pl.col("dataset") == "cherian26").row(0, named=True)
    assert ch["screened_healthy_pct"] == 0.0
    assert ch["unknown_health_pct"] == 100.0


def test_claude_a10_c5_reml_validation_determinism_and_excluded_datasets() -> None:
    """A-10 & C-5: validate agg/tau2_method/contrast_levels up front, record excluded_datasets, and pin REML output."""
    # Exact symmetric k=3 known-answer problem: y = [10, 12, 14], equal within-study variance v_i = 1 -> mu == 12.0, tau2 == 3.0
    pooled = confidence._random_effects_pool(
        np.array([10.0, 12.0, 14.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([10, 10, 10]),
        tau2_method="reml",
    )
    assert math.isclose(float(pooled["estimate"]), 12.0, rel_tol=1e-10)
    assert math.isclose(float(pooled["tau2"]), 3.0, rel_tol=1e-6)

    df = pl.DataFrame(
        {
            "dataset": ["d1"] * 5 + ["d2"] * 5 + ["tiny"] * 2,
            "subject_id": [f"s{i}" for i in range(12)],
            "vision": ["open"] * 12,
            "surface": ["rigid"] * 12,
            "cop_rms_ap": [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 5.0, 6.0],
        }
    )
    rep = confidence.assess_cohort_confidence(df, "cop_rms_ap", log_scale=False, min_subjects_per_dataset=5)
    assert rep.n_datasets == 2
    assert rep.excluded_datasets == ("tiny",)

    with pytest.raises(ValueError, match="Unknown agg"):
        confidence.assess_cohort_confidence(df, "cop_rms_ap", agg="max")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown tau2_method"):
        confidence.assess_cohort_confidence(df.filter(pl.col("dataset") == "d1"), "cop_rms_ap", tau2_method="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="contrast_levels"):
        confidence.assess_cohort_confidence(df, "cop_rms_ap", contrast_col="vision", contrast_levels=("open", "typo"))

