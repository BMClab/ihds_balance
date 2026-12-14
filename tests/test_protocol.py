"""Tests for ihds_balance.protocol (protocol registry joins and single-moderator meta-regression)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import ihds_balance as ihds
from ihds_balance import protocol

REPO = Path(__file__).resolve().parents[1]
ARCHIVED = REPO / "benchmarks" / "results" / "protocol_effects_summary.json"


def test_bh_adjust_matches_hand_computed_values_and_skips_missing() -> None:
    q = protocol.bh_adjust([0.01, 0.04, None, 0.03, float("nan"), 0.20])
    assert q[2] is None and q[4] is None
    # m = 4 finite p-values: 0.01*4/1, 0.03*4/2, 0.04*4/3, 0.20*4/4 with monotone enforcement
    assert q[0] == pytest.approx(0.04)
    assert q[3] == pytest.approx(0.04 * 4 / 3)
    assert q[1] == pytest.approx(0.04 * 4 / 3)
    assert q[5] == pytest.approx(0.20)
    assert protocol.bh_adjust([None, None]) == [None, None]


def test_reml_meta_regression_recovers_known_moderator_effect() -> None:
    rng = np.random.default_rng(7)
    x = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=float)
    vi = np.full(10, 0.01)
    y = 1.0 + math.log(2.0) * x + rng.normal(0.0, 0.05, 10)
    fit = protocol.reml_meta_regression(y, vi, x)
    assert fit["gmr"] == pytest.approx(2.0, rel=0.15)
    assert fit["gmr_lo"] < fit["gmr"] < fit["gmr_hi"]
    assert fit["p_hksj"] < 0.001
    assert 0.0 <= fit["i2_res_pct"] <= 100.0
    assert 0.0 <= fit["r2_pct"] <= 100.0


def test_residual_q_and_explained_heterogeneity_at_small_scales() -> None:
    x = np.array([0, 0, 0, 1, 1, 1])
    y = np.array([-1., 0., 1., 2., 3., 4.])
    vi = np.full(6, 0.01)
    fit = protocol.reml_meta_regression(y, vi, x)
    assert fit["i2_q_res_pct"] == pytest.approx(99.0)
    assert fit["r2_pct"] == pytest.approx(71.6332, abs=0.001)
    scaled = protocol.reml_meta_regression(y * 1e-7, vi * 1e-14, x)
    assert scaled["r2_pct"] == pytest.approx(fit["r2_pct"])
    assert protocol.reml_meta_regression(np.zeros(6), vi, x)["r2_pct"] == 0.0


def test_reml_meta_regression_is_invariant_to_outcome_scale() -> None:
    rng = np.random.default_rng(3)
    x = np.array([0, 0, 0, 1, 1, 1, 1], dtype=float)
    vi = rng.uniform(0.005, 0.02, 7)
    y = 0.4 * x + rng.normal(0.0, 0.3, 7)
    a = protocol.reml_meta_regression(y, vi, x)
    b = protocol.reml_meta_regression(y * 3.0, vi * 9.0, x)
    assert b["beta"] == pytest.approx(a["beta"] * 3.0, rel=1e-6)
    assert b["p_hksj"] == pytest.approx(a["p_hksj"], rel=1e-6)
    assert b["i2_res_pct"] == pytest.approx(a["i2_res_pct"], rel=1e-6)


@pytest.mark.parametrize(
    "x",
    [np.zeros(5), np.array([0.0, 1.0])],
    ids=["constant_moderator", "too_few_studies"],
)
def test_reml_meta_regression_returns_nan_when_not_estimable(x: np.ndarray) -> None:
    k = len(x)
    fit = protocol.reml_meta_regression(np.linspace(0.0, 1.0, k), np.full(k, 0.01), x)
    assert all(math.isnan(v) for v in fit.values())


def test_registry_tables_cover_all_included_and_harmonized_datasets() -> None:
    ptab = protocol.protocol_table()
    assert ptab.height == 26
    assert ptab["dataset"].n_unique() == 26
    for col in ("instruction_class", "foot_placement_class", "stance_width_category"):
        assert ptab[col].null_count() == 0
    axis = protocol.cop_axis_confidence_table()
    assert axis.schema == {"dataset": pl.String, "cop_axis_verified": pl.Boolean}
    assert set(protocol.EO_RIGID_BASELINE_CONDITIONS) <= set(axis["dataset"].to_list())
    assert set(protocol.LAB_FAMILY_MAP) <= set(protocol.EO_RIGID_BASELINE_CONDITIONS)


def _synthetic_subjects() -> pl.DataFrame:
    """Six datasets (three narrow, three wider stance); narrow stance doubles ML sway only."""
    rng = np.random.default_rng(11)
    rows = []
    stance = {"a": "narrow", "b": "narrow", "c": "narrow", "d": "shoulder_width", "e": "medium_standardized", "f": "self_selected"}
    for ds, sw in stance.items():
        for i in range(20):
            base = {c: float(np.exp(rng.normal(1.0, 0.2))) for c in protocol.FEATURE_COLS}
            if sw == "narrow":
                base["cop_rms_ml"] *= 2.0
            rows.append(
                {
                    "dataset": ds,
                    "subject_id": f"{ds}__{i}",
                    "age_years": 30.0 if ds != "f" else None,
                    "lab_family": ds,
                    "cop_axis_verified": ds != "a",
                    "instruction_class": "still_as_possible" if ds in ("a", "d") else "quiet_unspecified",
                    "instruction_evidence": "explicit_text",
                    "foot_placement_class": "standardized_template" if sw == "narrow" else "self_selected",
                    "stance_width_category": sw,
                    "arms_position": "at_sides",
                    "footwear": "barefoot",
                    **base,
                }
            )
    return pl.DataFrame(rows)


def test_summarize_and_meta_contrasts_on_synthetic_cohort() -> None:
    ds_tbl = protocol.summarize_by_dataset(_synthetic_subjects())
    assert ds_tbl["dataset"].to_list() == ["a", "b", "c", "d", "e", "f"]
    assert ds_tbl["n_subj"].to_list() == [20] * 6
    assert ds_tbl.filter(pl.col("dataset") == "f")["n_age_known"].item() == 0

    res = protocol.run_meta_contrasts(ds_tbl)
    assert list(res) == [spec["name"] for spec in protocol.META_CONTRASTS]

    assert res["stance_narrow_vs_wider_verified_axis"]["pos_datasets"] == ["b", "c"]
    stance = res["stance_narrow_vs_wider"]
    # 'self_selected' is neither narrow nor wider and must be dropped from the contrast
    assert (stance["k_total"], stance["k_pos"], stance["k_neg"], stance["n_subjects"]) == (5, 3, 2, 100)
    assert set(stance["features"]) == set(protocol.FEATURE_COLS)
    ml = stance["features"]["cop_rms_ml"]
    assert ml["gmr"] == pytest.approx(2.0, rel=0.2)
    assert ml["gmr_lo"] > 1.0 and ml["p_hksj"] < 0.05
    assert ml["q_bh"] >= ml["p_hksj"]
    ap = stance["features"]["cop_rms_ap"]
    assert ap["gmr_lo"] < 1.0 < ap["gmr_hi"]

    # Sensitivity specifications change the analysed set as declared
    excl = protocol.run_meta_contrast(
        ds_tbl,
        name="excl",
        col="stance_width_category",
        pos_vals={"narrow"},
        neg_vals={"shoulder_width", "medium_standardized"},
        exclude_datasets={"a"},
    )
    assert excl["pos_datasets"] == ["b", "c"]
    full = protocol.run_meta_contrast(
        ds_tbl,
        name="full",
        col="stance_width_category",
        pos_vals={"narrow"},
        neg_vals={"shoulder_width", "medium_standardized"},
        round_output=False,
    )["features"]["cop_rms_ml"]
    assert round(full["gmr"], 3) == ml["gmr"] and full["gmr"] != ml["gmr"]
    moved = protocol.run_meta_contrast(
        ds_tbl,
        name="moved",
        col="stance_width_category",
        pos_vals={"narrow"},
        neg_vals={"shoulder_width", "medium_standardized"},
        override_pos_datasets={"f"},
    )
    assert moved["pos_datasets"] == ["a", "b", "c", "f"]


@pytest.mark.slow
def test_analyze_protocol_effects_reproduces_archived_benchmark() -> None:
    """Full analysis on the pinned harmonized release must equal benchmarks/results/protocol_effects_summary.json."""
    try:
        h = ihds.load_harmonized()
    except Exception as exc:  # pragma: no cover - offline CI without cached release
        pytest.skip(f"Pinned harmonized release unavailable: {exc}")
    if str(h.info.location).startswith(("http://", "https://")):
        # Streaming the signal tables from Zenodo exceeds its request rate limit on CI runners
        pytest.skip("Pinned harmonized release is not available locally or in the cache")
    archived = json.loads(ARCHIVED.read_text(encoding="utf-8"))
    if archived["provenance"]["harmonized_version"] != h.info.version:  # pragma: no cover
        pytest.skip("Archived benchmark was computed on a different harmonized release")

    res = protocol.analyze_protocol_effects(h)
    assert set(res) == set(archived["cohorts"])
    for label, cohort in res.items():
        ref = archived["cohorts"][label]
        assert cohort["n_subjects"] == ref["n_subjects"]
        assert cohort["n_datasets"] == ref["n_datasets"]
        assert cohort["n_age_known"] == ref["n_age_known"]
        ref_meta = {m["contrast"]: m for m in ref["meta_regression"]}
        assert set(cohort["meta_regression"]) == set(ref_meta)
        for name, got in cohort["meta_regression"].items():
            exp = ref_meta[name]
            assert (got["k_total"], got["k_pos"], got["k_neg"], got["n_subjects"]) == (
                exp["k_total"],
                exp["k_pos"],
                exp["k_neg"],
                exp["n_subjects"],
            )
            for feat, vals in got["features"].items():
                for key, val in vals.items():
                    assert val == pytest.approx(exp["features"][feat][key], abs=2e-3), (label, name, feat, key)


def test_leave_one_lab_out_removes_same_laboratory_datasets_together() -> None:
    subj = _synthetic_subjects().with_columns(
        pl.col("dataset").replace({"a": "lab_x", "b": "lab_x"}).alias("lab_family")
    )
    ds_tbl = protocol.summarize_by_dataset(subj)
    refits = protocol.leave_one_lab_out(ds_tbl, "stance_narrow_vs_wider")
    # 'f' (self-selected stance) is not part of the contrast, so it is never a left-out laboratory
    assert sorted(refits) == ["c", "d", "e", "lab_x"]
    assert refits["lab_x"]["excluded_datasets"] == ["a", "b"]
    assert refits["lab_x"]["pos_datasets"] == ["c"]
    assert refits["d"]["neg_datasets"] == ["e"]
    for res in refits.values():
        assert res["k_total"] == 5 - len(res["excluded_datasets"])
    with pytest.raises(KeyError):
        protocol.leave_one_lab_out(ds_tbl, "no_such_contrast")
