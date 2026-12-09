"""Release-level validation and scientific invariant tests for materialized integrated releases.

When ``data/integrated/<dataset>`` exists locally, each test validates the release
manifest, integrity hashes, schema, primary/foreign keys, and dataset-specific
quality/scientific invariants pinned from the 2026-12-06 repository audit.
In CI or clean checkouts without materialized Parquet releases, tests skip cleanly.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pytest

from ihds_balance import integration as ihds

REPO = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO / "catalog" / "datasets.json"
INTEGRATED_DIR = REPO / "data" / "integrated"
REQUIRE_ALL_RELEASES = os.environ.get("IHDS_REQUIRE_ALL_RELEASES", "").lower() in {"1", "true", "yes"}

_CATALOG = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
INCLUDED_DATASETS: list[dict[str, object]] = [
    d for d in _CATALOG["datasets"] if d["status"] == "included"
]
INCLUDED_IDS: list[str] = [str(d["id"]) for d in INCLUDED_DATASETS]
CATALOG_BY_ID: dict[str, dict[str, object]] = {str(d["id"]): d for d in INCLUDED_DATASETS}


def _release_dir(dataset_id: str) -> Path:
    d = INTEGRATED_DIR / dataset_id
    if d.exists():
        if not (d / "metadata.json").is_file():
            pytest.fail(f"Incomplete release directory {d}: exists without metadata.json")
        return d
    if REQUIRE_ALL_RELEASES:
        pytest.fail(f"IHDS_REQUIRE_ALL_RELEASES is set but {d} is missing")
    pytest.skip(f"data/integrated/{dataset_id} not materialized locally")


@pytest.mark.slow
@pytest.mark.parametrize("dataset_id", INCLUDED_IDS)
def test_release_manifest_and_integrity(dataset_id: str):
    """Run strict IHDS release validation (integration profile) on every locally materialized integrated release."""
    rdir = _release_dir(dataset_id)
    checks = ihds.validate_release(
        rdir,
        strict=True,
        profile="integration",
        expected_dataset=dataset_id,
        check_canonical_source=REQUIRE_ALL_RELEASES,
    )
    failed = [c for c in checks if not c.ok]
    assert not failed, f"{dataset_id} failed checks: {[(c.name, c.expected, c.observed) for c in failed]}"


# --------------------------------------------------------------------------- P1 acceptance tests


def test_p1_jensenius26_clock_verified_pairing_and_metadata():
    """JEN-1, JEN-2, JEN-3, JEN-5 acceptance invariants."""
    rdir = _release_dir("jensenius26")
    con = duckdb.connect()
    # JEN-1 / D-2: every non-NULL balance_file has wall-clock skew in [0, 120] s (pairing diagnostic only)
    cols = {r[0] for r in con.sql(f"DESCRIBE SELECT * FROM read_parquet('{rdir}/trials.parquet')").fetchall()}
    assert "balance_clock_skew_s" in cols and "balance_start_offset_s" not in cols
    bad_off = con.sql(
        f"""
        SELECT count(*) FROM read_parquet('{rdir}/trials.parquet')
        WHERE balance_pairing = 'clock_verified'
          AND (balance_clock_skew_s IS NULL OR balance_clock_skew_s < 0 OR balance_clock_skew_s > 120)
        """
    ).fetchall()[0][0]
    assert bad_off == 0
    s32 = dict(
        con.sql(
            f"SELECT trial, balance_file FROM read_parquet('{rdir}/trials.parquet') WHERE trial LIKE 'S32_%'"
        ).fetchall()
    )
    assert s32["S32_headphones_01"] is None
    assert isinstance(s32["S32_speakers_01"], str) and s32["S32_speakers_01"].startswith("S32_2_")
    unpaired = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE balance_file IS NULL ORDER BY 1"
        ).fetchall()
    ]
    assert unpaired == ["S13_speakers_01", "S30_headphones_01", "S30_speakers_01", "S32_headphones_01"]
    s40_offs = [
        r[0]
        for r in con.sql(
            f"SELECT balance_clock_skew_s FROM read_parquet('{rdir}/trials.parquet') WHERE subject = 'S40'"
        ).fetchall()
    ]
    assert all(80.0 <= o <= 86.0 for o in s40_offs)
    assert (
        con.sql(f"SELECT count(*) FROM read_parquet('{rdir}/segments.parquet') WHERE association_conflict").fetchall()[
            0
        ][0]
        == 13
    )
    # JEN-3: exactly 2 normalized hp_sp_first values
    hp_vals = [
        r[0]
        for r in con.sql(f"SELECT DISTINCT hp_sp_first FROM read_parquet('{rdir}/subjects.parquet') ORDER BY 1").fetchall()
    ]
    assert hp_vals == ["headphones", "speakers"]
    # JEN-5: accelerometer_provenance has 509 rows
    assert con.sql(f"SELECT count(*) FROM read_parquet('{rdir}/accelerometer_provenance.parquet')").fetchall()[0][0] == 509


def test_p1_oslo_standstill26_windows_and_upstream_flags():
    """OSL-1, OSL-2, OSL-5 acceptance invariants."""
    rdir = _release_dir("oslo_standstill26")
    con = duckdb.connect()
    # OSL-1: every non-NULL qc_window lies in [0, duration]; nm2024 starts >= 15 s
    bad_win = con.sql(
        f"""
        SELECT count(*) FROM read_parquet('{rdir}/trials.parquet')
        WHERE qc_window_start_s IS NOT NULL
          AND (qc_window_start_s < 0 OR qc_window_end_s > duration + 1e-9 OR qc_window_start_s >= qc_window_end_s)
        """
    ).fetchall()[0][0]
    assert bad_win == 0
    nm24_min_start = con.sql(
        f"SELECT min(qc_window_start_s), count(*) FROM read_parquet('{rdir}/trials.parquet') WHERE edition = 'nm2024'"
    ).fetchall()[0]
    assert nm24_min_start[1] == 56 and nm24_min_start[0] >= 15.0
    # OSL-2: upstream exclusion & pilot counts
    assert (
        con.sql(
            f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet') WHERE edition = 'nm2018' AND included_in_analysis = FALSE"
        ).fetchall()[0][0]
        == 16
    )
    assert (
        con.sql(
            f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet') WHERE edition = 'ec2022' AND included_in_analysis = FALSE"
        ).fetchall()[0][0]
        == 7
    )
    # D-9: nm2019 included_in_analysis populated from self_report.tsv (18 excluded, 98 included)
    nm19_inc = dict(
        con.sql(
            f"SELECT included_in_analysis, count(*) FROM read_parquet('{rdir}/trials.parquet') "
            "WHERE edition = 'nm2019' GROUP BY 1"
        ).fetchall()
    )
    assert nm19_inc == {False: 18, True: 98}
    # D-1: nm2012 groups B,C,D,E,G,H (62 trials) nulled with demographic_key_mismatch
    nm12_mm = con.sql(
        f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet') "
        "WHERE list_contains(qc_reasons, 'demographic_key_mismatch') "
        "AND sex IS NULL AND age IS NULL AND height IS NULL AND matched = FALSE"
    ).fetchall()[0][0]
    assert nm12_mm == 62
    assert con.sql(f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet') WHERE is_pilot").fetchall()[0][0] == 17


def test_p1_leeuwis26_trailing_emg_fill_and_marker_alignment():
    """LEE-1, LEE-2 acceptance invariants."""
    rdir = _release_dir("leeuwis26")
    con = duckdb.connect()
    # LEE-1: 0 all-zero EMG rows remain; per-trial fill counts = 8957 (S07) and 48 (other 19)
    rem = con.sql(
        f"SELECT count(*) FROM read_parquet('{rdir}/emg.parquet') WHERE emg_gas_r=0 AND emg_sol_r=0 AND emg_gas_l=0 AND emg_sol_l=0"
    ).fetchall()[0][0]
    assert rem == 0
    fills = dict(
        con.sql(f"SELECT trial, n_emg_zero_filled FROM read_parquet('{rdir}/trials.parquet')").fetchall()
    )
    assert len(fills) == 20
    assert fills["S07_baseline"] == 8957
    assert all(v == 48 for k, v in fills.items() if k != "S07_baseline")
    # LEE-2: markers.time_aligned matches frame/100 exactly
    max_diff = con.sql(
        f"SELECT max(abs(time_aligned - frame / 100.0)) FROM read_parquet('{rdir}/markers.parquet')"
    ).fetchall()[0][0]
    assert max_diff <= 1e-12


def test_p1_mangalam25_grf_qc_flags():
    """MAN-1 acceptance invariants."""
    rdir = _release_dir("mangalam25")
    con = duckdb.connect()
    bad_trials = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE grf_qc <> 'ok' ORDER BY 1"
        ).fetchall()
    ]
    assert bad_trials == ["p10_WBNT_01", "p11_WBWT_02", "p22_NBNT_01", "p38_WBNT_01"]
    bad_static = [
        r[0]
        for r in con.sql(
            f"SELECT subject FROM read_parquet('{rdir}/subjects.parquet') WHERE static_grf_qc <> 'ok' ORDER BY 1"
        ).fetchall()
    ]
    assert bad_static == ["p09"]
    # D-3 / MAN-4: 6 shifted-CoM trials flagged qc_com_valid=False with com_clock_shifted_upstream
    bad_com = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') "
            "WHERE NOT qc_com_valid AND list_contains(qc_reasons, 'com_clock_shifted_upstream') ORDER BY 1"
        ).fetchall()
    ]
    assert bad_com == ["p03_NBWT_01", "p14_NBWT_02", "p40_WBNT_02", "p40_WBWT_01", "p40_WBWT_02", "p44_WBWT_02"]


def test_p1_maudsleybarton23_foot_swap_and_window_qc():
    """MAU-1, MAU-2 acceptance invariants."""
    rdir = _release_dir("maudsleybarton23")
    con = duckdb.connect()
    excl = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE NOT qc_recommended_include ORDER BY 1"
        ).fetchall()
    ]
    assert excl == ["SPPB703_semi_tandem_balance"]
    rng = con.sql(
        f"""
        WITH t AS (
            SELECT qc_window_start_s AS ws, qc_window_end_s AS we
            FROM read_parquet('{rdir}/trials.parquet')
            WHERE trial = 'SPPB703_semi_tandem_balance'
        ), b AS (
            SELECT floor(c.time)::INT AS sec, avg(c.com_ap) AS m
            FROM read_parquet('{rdir}/com.parquet') AS c, t
            WHERE c.trial = 'SPPB703_semi_tandem_balance' AND c.time BETWEEN t.ws AND t.we
            GROUP BY 1
        )
        SELECT max(m) - min(m) FROM b
        """
    ).fetchall()[0][0]
    assert rng <= 0.02


def test_p1_aprigio21_edge_transients_phase_boundaries_and_qc():
    """APR-1, APR-2, APR-3, APR-4 acceptance invariants."""
    rdir = _release_dir("aprigio21")
    con = duckdb.connect()
    assert con.sql(f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet') WHERE qc_window_start_s IS NOT NULL").fetchall()[0][0] == 82
    pb = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE qc_phase_boundary_transition ORDER BY 1"
        ).fetchall()
    ]
    assert pb == ["S0002_post_fatigue", "S0016_post_fatigue", "S0016_pre_fatigue", "S0036_pre_fatigue", "S0043_post_fatigue"]
    inv_subjs = [
        r[0]
        for r in con.sql(
            f"SELECT subject FROM read_parquet('{rdir}/subjects.parquet') WHERE qc_cop_ap_sign_inverted ORDER BY 1"
        ).fetchall()
    ]
    assert inv_subjs == ["S0037"]
    emg_bad = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE qc_emg_ch1_invalid ORDER BY 1"
        ).fetchall()
    ]
    assert emg_bad == ["S0006_post_fatigue", "S0006_pre_fatigue", "S0007_post_fatigue", "S0007_pre_fatigue", "S0035_pre_fatigue"]


# --------------------------------------------------------------------------- Step 3 P2 / COV-1 acceptance tests


def test_p2_kerkman18_voltage_offset_and_coverage():
    """KER-1, KER-2, KER-3 acceptance invariants."""
    rdir = _release_dir("kerkman18")
    con = duckdb.connect()
    assert con.sql(f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet')").fetchall()[0][0] == 738
    anom = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE qc_voltage_offset_anomaly ORDER BY 1"
        ).fetchall()
    ]
    assert len(anom) == 12
    assert "FP_S2C1T1" in anom
    s45 = dict(
        con.sql(
            f"SELECT subject, n_trials_observed FROM read_parquet('{rdir}/subjects.parquet') WHERE subject IN (4, 5)"
        ).fetchall()
    )
    assert s45 == {4: 45, 5: 45}


def test_p2_boari21_cop_centering_and_short_trial_qc():
    """BOA-1, BOA-2, BOA-3 acceptance invariants."""
    rdir = _release_dir("boari21")
    con = duckdb.connect()
    assert con.sql(f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet')").fetchall()[0][0] == 767
    excl = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE NOT qc_recommended_include ORDER BY 1"
        ).fetchall()
    ]
    assert excl == ["PDPDS11_on_us ec_1", "PDPDS11_on_us ec_2"]
    max_mean = con.sql(
        f"SELECT max(abs(a)), max(abs(b)) FROM (SELECT avg(cop_ap) a, avg(cop_ml) b FROM read_parquet('{rdir}/signals.parquet') GROUP BY trial)"
    ).fetchall()[0]
    assert max_mean[0] < 1e-12 and max_mean[1] < 1e-12
    # D-5 / BOA-4: exact two-cohort horizontal force/moment frame split
    cohorts = dict(
        con.sql(
            f"SELECT force_moment_frame_cohort, count(*) FROM read_parquet('{rdir}/trials.parquet') GROUP BY 1"
        ).fetchall()
    )
    assert cohorts == {"subjects_01_19": 455, "subjects_20_32": 312}


def test_p2_streepey21_qc_flags_and_counts():
    """STR-1 acceptance invariants."""
    rdir = _release_dir("streepey21")
    con = duckdb.connect()
    assert con.sql(f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet')").fetchall()[0][0] == 335
    excl = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE NOT qc_recommended_include ORDER BY 1"
        ).fetchall()
    ]
    assert excl == ["S07_WL1"]
    s18_reasons = con.sql(
        f"SELECT qc_reasons FROM read_parquet('{rdir}/trials.parquet') WHERE trial = 'S18_ECL1'"
    ).fetchall()[0][0]
    assert "final_step_4ms_anomaly" in s18_reasons


def test_p2_engel25_positive_directions_and_sign_alignment():
    """ENG-1 acceptance invariants."""
    rdir = _release_dir("engel25")
    doc = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
    by_name = doc["resources"]
    assert by_name["cop"]["columns"]["cop_ap"]["positive_direction"] == "anterior"
    assert by_name["com"]["columns"]["com_ap"]["positive_direction"] == "posterior"
    assert by_name["kinect"]["columns"]["spine_base_z"]["positive_direction"] == "posterior"
    assert by_name["cop"]["columns"]["cop_ml"]["positive_direction"] == "right"
    assert by_name["com"]["columns"]["com_ml"]["positive_direction"] == "right"


# --------------------------------------------------------------------------- Step 4 P2 acceptance tests


def test_p2_copeland26_censoring_transform_and_sentinels():
    """COP-1, COP-2, COP-3, COP-6 acceptance invariants."""
    rdir = _release_dir("copeland26")
    con = duckdb.connect()
    reasons = dict(
        con.sql(f"SELECT stable_end_reason, count(*) FROM read_parquet('{rdir}/attempts.parquet') GROUP BY 1").fetchall()
    )
    assert reasons == {"break": 825, "right_censored": 264, "no_stable_interval": 152}
    no_fp = con.sql(
        f"SELECT count(*) FROM read_parquet('{rdir}/attempts.parquet') WHERE NOT has_forceplate"
    ).fetchall()[0][0]
    assert no_fp == 5
    doc = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
    assert "plate_to_lab_transform" in doc["coordinate_system"]
    assert con.sql(f"SELECT count(*) FROM read_parquet('{rdir}/sources.parquet')").fetchall()[0][0] == 1009
    # D-11: swapped bilateral shoulder markers flagged on 13_MNTRL_V2
    swapped = con.sql(
        f"SELECT trial, qc_recommended_include FROM read_parquet('{rdir}/trials.parquet') "
        "WHERE list_contains(qc_reasons, 'marker_labels_swapped') ORDER BY 1"
    ).fetchall()
    assert swapped == [("13_MNTRL_V2", False)]


def test_p2_santos17_whole_trial_absent_channels():
    """S17-1 acceptance invariants."""
    rdir = _release_dir("santos17")
    con = duckdb.connect()
    no_cog = con.sql(f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet') WHERE NOT has_cog").fetchall()[0][0]
    assert no_cog == 14
    mkr_miss, ang_miss = con.sql(
        f"SELECT sum(n_missing_marker_channels), sum(n_missing_angle_channels) FROM read_parquet('{rdir}/trials.parquet')"
    ).fetchall()[0]
    assert (mkr_miss, ang_miss) == (180, 150)


def test_p2_wang20_grf_qc_and_provenance():
    """W20-1, W20-2, W20-3 acceptance invariants."""
    rdir = _release_dir("wang20")
    con = duckdb.connect()
    bad_grf = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE NOT qc_grf_valid ORDER BY 1"
        ).fetchall()
    ]
    assert bad_grf == ["Subj03_0001"]
    doc_cnt = con.sql(
        f"SELECT count(*) FROM read_parquet('{rdir}/sources.parquet') WHERE role = 'documentation'"
    ).fetchall()[0][0]
    assert doc_cnt == 4
    doc = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
    assert "RegainYm.m" in doc["resources"]["grf"]["columns"]["fp1_mom_y"]["qc_note"]
    # D-11: bilateral marker-label inversions flagged in qc_reasons
    swapped = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE list_contains(qc_reasons, 'marker_labels_swapped') ORDER BY 1"
        ).fetchall()
    ]
    assert swapped == ["Subj06_0001", "Subj07_0001"]
    sternum = con.sql(
        f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet') WHERE list_contains(qc_reasons, 'marker_sternum_below_xiphoid')"
    ).fetchall()[0][0]
    assert sternum == 5


def test_p2_hagio19_coherence_mismatch_and_inferred_units():
    """HAG-1, HAG-2 acceptance invariants."""
    rdir = _release_dir("hagio19")
    con = duckdb.connect()
    mismatched = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM read_parquet('{rdir}/trials.parquet') WHERE qc_force_kinematics_mismatch ORDER BY 1"
        ).fetchall()
    ]
    assert mismatched == [
        "S01_MASt_T01", "S01_MASt_T02", "S01_MASt_T03",
        "S01_QSt_T01", "S01_QSt_T02", "S01_QSt_T03",
        "S02_QSt_T02", "S02_QSt_T03",
    ]
    doc = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
    assert doc["resources"]["force"]["columns"]["fz1"]["unit_status"] == "inferred"


def test_p2_oreilly25_stop_metrics_and_emg_sample_pk():
    """ORE-1, ORE-3 acceptance invariants."""
    rdir = _release_dir("oreilly25")
    con = duckdb.connect()
    n_doc = con.sql(
        f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet') WHERE qc_recommended_include"
    ).fetchall()[0][0]
    assert n_doc == 30
    med_off = con.sql(
        f"SELECT round(median(t_first_off_stop_s), 2) FROM read_parquet('{rdir}/trials.parquet')"
    ).fetchall()[0][0]
    assert 0.8 <= med_off <= 1.1
    doc = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
    assert doc["resources"]["emg"]["primary_key"] == ["trial", "sample"]


def test_p2_audiffren16_bargiotas21_overlap_and_diagnosis():
    """AUD-2 & OVL-1 acceptance invariants."""
    adir = _release_dir("audiffren16")
    bdir = _release_dir("bargiotas21")
    con = duckdb.connect()
    n_pd = con.sql(
        f"SELECT count(*) FROM read_parquet('{adir}/subjects.parquet') WHERE diagnosis_via_overlap = 'Parkinsonism'"
    ).fetchall()[0][0]
    assert n_pd == 9
    # Exact 18-trial / 9-subject signal_sha256 match between audiffren16 and bargiotas21
    pairs = con.sql(
        f"""
        SELECT DISTINCT a.subject, b.subject
        FROM read_parquet('{adir}/trials.parquet') AS a
        JOIN read_parquet('{bdir}/trials.parquet') AS b USING (signal_sha256)
        ORDER BY 1, 2
        """
    ).fetchall()
    n_trial_matches = con.sql(
        f"""
        SELECT count(*)
        FROM read_parquet('{adir}/trials.parquet') AS a
        JOIN read_parquet('{bdir}/trials.parquet') AS b USING (signal_sha256)
        """
    ).fetchall()[0][0]
    assert n_trial_matches == 18
    assert len(pairs) == 9


def test_p2_wang26_effective_rate_and_non_uniform_flag():
    """W26-1 acceptance invariants."""
    rdir = _release_dir("wang26")
    con = duckdb.connect()
    min_r, max_r, n_unif = con.sql(
        f"SELECT min(effective_rate_hz), max(effective_rate_hz), count(*) FILTER (WHERE time_uniform) FROM read_parquet('{rdir}/trials.parquet')"
    ).fetchall()[0]
    assert 18.5 <= min_r <= max_r <= 19.5
    assert n_unif == 0


# --------------------------------------------------------------------------- Step 5 OVL-1 & PRIV-1 acceptance tests


def test_ovl1_participant_overlap_registry_exact_match():
    """OVL-1: cross-dataset signal_sha256 matches between audiffren16 and bargiotas21 equal the registry exactly."""
    adir = _release_dir("audiffren16")
    bdir = _release_dir("bargiotas21")
    reg = json.loads((REPO / "catalog" / "participant_overlap.json").read_text(encoding="utf-8"))
    entry = next(e for e in reg["confirmed_overlaps"] if e["pair_id"] == "audiffren16_bargiotas21")
    expected_rows = sorted(
        (
            sp["audiffren16_subject"],
            t["audiffren16_trial"],
            sp["bargiotas21_subject"],
            t["bargiotas21_trial"],
            t["signal_sha256"],
        )
        for sp in entry["subject_pairs"]
        for t in sp["trials"]
    )
    con = duckdb.connect()
    observed_rows = con.sql(
        f"""
        SELECT a.subject, a.trial, b.subject, b.trial, a.signal_sha256
        FROM read_parquet('{adir}/trials.parquet') AS a
        JOIN read_parquet('{bdir}/trials.parquet') AS b USING (signal_sha256)
        ORDER BY 1, 2, 3, 4
        """
    ).fetchall()
    assert observed_rows == expected_rows


def test_priv1_lau26_direct_identifiers_removed():
    """PRIV-01 & PRIV-02: verify lau26 de-identification and schema-wide public_privacy_policy.json coverage."""
    import re

    rdir = _release_dir("lau26")
    doc = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
    for res_name, res in doc["resources"].items():
        cols = {c.lower() for c in res["columns"]}
        assert "name" not in cols, f"lau26.{res_name} leaked direct identifier column 'name'"
        assert "experiment_date" not in cols and "experimentdate" not in cols, (
            f"lau26.{res_name} leaked 'experiment_date'"
        )

    policy = json.loads((REPO / "catalog" / "public_privacy_policy.json").read_text(encoding="utf-8"))
    covered = set()
    for rule in policy["rules"]:
        ds, res, col = rule["dataset"], rule["resource"], rule["column"]
        covered.add((ds, res, col))
        mpath = INTEGRATED_DIR / ds / "metadata.json"
        if mpath.is_file():
            m = json.loads(mpath.read_text(encoding="utf-8"))
            assert res in m["resources"], f"privacy policy references missing resource {ds}.{res}"
            assert col in m["resources"][res]["columns"], f"privacy policy references missing column {ds}.{res}.{col}"

    pat = re.compile(r"(name|date|recorded_at|save_at|timestamp|comment|medication|surgery|illness|disability|orthosis|history)", re.I)
    unreviewed = []
    for ds_id in INCLUDED_IDS:
        mpath = INTEGRATED_DIR / ds_id / "metadata.json"
        if not mpath.is_file():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        for res_name, rmeta in m["resources"].items():
            if res_name == "sources":
                continue
            for col in rmeta["columns"]:
                if pat.search(col) and (ds_id, res_name, col) not in covered:
                    unreviewed.append((ds_id, res_name, col))
    assert not unreviewed, f"PRIV-02: unreviewed potentially sensitive columns across releases: {unreviewed}"


# --------------------------------------------------------------------------- Post-audit Phase 2 regression tests


def test_post_audit_lio1_lio2_lions16_clock_and_outliers():
    """LIO-01 & LIO-02: eye-event clock sync marked unverified and exact extreme-outlier counts pinned."""
    rdir = _release_dir("lions16")
    doc = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
    assert doc["resources"]["eye_tracking"]["clock_sync_status"] == "unverified"
    con = duckdb.connect()
    beyond = con.sql(
        f"""
        WITH c AS (SELECT trial, max(time) AS tc FROM read_parquet('{rdir}/signals.parquet') GROUP BY 1)
        SELECT count(*), count(DISTINCT e.trial)
        FROM read_parquet('{rdir}/eye_tracking.parquet') AS e
        JOIN c USING (trial)
        WHERE (e.saccade_end_time / 1000.0) > (c.tc + 0.02)
        """
    ).fetchall()[0]
    assert beyond == (1787, 121)
    counts = con.sql(
        f"""
        SELECT
            count(*) FILTER (WHERE qc_mean_vel_gt_1000),
            count(*) FILTER (WHERE qc_peak_vel_gt_1000),
            count(*) FILTER (WHERE qc_peak_vel_gt_2000),
            count(*) FILTER (WHERE qc_peak_vel_gt_10000),
            count(*) FILTER (WHERE qc_amp_gt_90),
            count(*) FILTER (WHERE qc_peak_below_mean)
        FROM read_parquet('{rdir}/eye_tracking.parquet')
        """
    ).fetchall()[0]
    assert counts == (133, 923, 174, 6, 10, 8)
    desc_vals = [r[0] for r in con.sql(f"SELECT DISTINCT description FROM read_parquet('{rdir}/eye_tracking.parquet')").fetchall()]
    assert desc_vals == ["saccade"]
    # D-7: exact 10 early-stopped search trials (6 stable + 4 mobile, Lions et al. Table 1)
    early = dict(
        con.sql(
            f"SELECT platform, count(*) FROM read_parquet('{rdir}/trials.parquet') "
            "WHERE NOT qc_recommended_include AND list_contains(qc_reasons, 'task_ended_early') GROUP BY 1"
        ).fetchall()
    )
    assert early == {"stable": 6, "mobile": 4}


def test_post_audit_jen01_usable_span_clock_separation():
    """JEN-01: HpSp usable-span bounds are separated from recording-clock qc_window bounds."""
    rdir = _release_dir("jensenius26")
    con = duckdb.connect()
    bad = con.sql(
        f"""
        SELECT count(*) FROM read_parquet('{rdir}/trials.parquet')
        WHERE window_clock_status = 'usable_span_offset_unknown'
          AND (qc_window_start_s IS NOT NULL OR qc_window_end_s IS NOT NULL)
        """
    ).fetchall()[0][0]
    assert bad == 0
    unknown_cnt = con.sql(
        f"SELECT count(*) FROM read_parquet('{rdir}/trials.parquet') WHERE window_clock_status = 'usable_span_offset_unknown'"
    ).fetchall()[0][0]
    assert unknown_cnt == 2


def test_post_audit_src01_wang20_unified_source_paths():
    """SRC-01: all 40 wang20 sources.parquet paths have no '..' and resolve under datasets/Wang20/."""
    rdir = _release_dir("wang20")
    con = duckdb.connect()
    rows = con.sql(f"SELECT file, bytes FROM read_parquet('{rdir}/sources.parquet')").fetchall()
    assert len(rows) == 40
    assert all(".." not in f for f, _ in rows)
    ds_root = Path(os.environ.get("IHDS_DATASETS") or (REPO / "datasets")) / "Wang20"
    if ds_root.is_dir():
        for rel, sz in rows:
            p = ds_root / rel
            assert p.is_file(), f"Missing wang20 source {p}"
            assert p.stat().st_size == sz


def test_post_audit_santos16_qc_reasons():
    """QC-01: santos16 duplicate trial carries machine-readable qc_reasons."""
    s16 = _release_dir("santos16")
    con = duckdb.connect()
    s16_r = con.sql(f"SELECT qc_reasons FROM read_parquet('{s16}/trials.parquet') WHERE trial = 'BDS00974'").fetchall()[0][0]
    assert s16_r == ["duplicate_trial"]


def test_post_audit_santos17_existence_keys():
    """VAL-01: santos17 static_markers uses existence_keys rather than foreign_keys against non-unique parent."""
    s17 = _release_dir("santos17")
    s17_doc = json.loads((s17 / "metadata.json").read_text(encoding="utf-8"))
    assert "existence_keys" in s17_doc["resources"]["static_markers"]
    assert "foreign_keys" not in s17_doc["resources"]["static_markers"]


def test_post_audit_copeland26_participant_count():
    """COP-01: copeland26 has all 32 participants."""
    cop = _release_dir("copeland26")
    con = duckdb.connect()
    assert con.sql(f"SELECT count(*) FROM read_parquet('{cop}/subjects.parquet')").fetchall()[0][0] == 32


def test_post_audit_maudsleybarton23_window_provenance():
    """MAU-01 & P2-03: 30 short-window trials, exact window columns, and explicit window_source_status."""
    mau = _release_dir("maudsleybarton23")
    con = duckdb.connect()
    n_short = con.sql(
        f"SELECT count(*) FROM read_parquet('{mau}/trials.parquet') WHERE qc_shorter_than_window"
    ).fetchall()[0][0]
    assert n_short == 30
    mau_cols = {r[0] for r in con.sql(f"DESCRIBE SELECT * FROM read_parquet('{mau}/trials.parquet')").fetchall()}
    assert {"qc_window_start_frame", "qc_window_stop_frame", "window_source_status"} <= mau_cols
    statuses = dict(
        con.sql(f"SELECT window_source_status, count(*) FROM read_parquet('{mau}/trials.parquet') GROUP BY 1").fetchall()
    )
    assert statuses == {"source_start_end_csv": 415, "inferred_full_recording": 31}


def test_post_audit_oreilly25_window_stop_metrics():
    """P2-03: oreilly25 exposes post-initial mechanical-stop counts and longest contiguous stop-free span."""
    ore = _release_dir("oreilly25")
    con = duckdb.connect()
    n_stop_sum, n_lt10 = con.sql(
        f"""
        SELECT sum(n_stop_samples_in_window),
               count(*) FILTER (WHERE max_contiguous_stop_free_s < 10.0)
        FROM read_parquet('{ore}/trials.parquet')
        WHERE qc_recommended_include
        """
    ).fetchall()[0]
    assert n_stop_sum == 8551
    assert n_lt10 == 18


def test_post_audit_mangalam25_missing_row_diagnostics():
    """P2-03: mangalam25 exposes partial-NULL counts for joint_angles and pointer_projection on trials."""
    man = _release_dir("mangalam25")
    con = duckdb.connect()
    ja_sum, ja_trials, pp_sum, pp_trials = con.sql(
        f"""
        SELECT sum(n_missing_joint_angle_rows),
               count(*) FILTER (WHERE n_missing_joint_angle_rows > 0),
               sum(n_missing_pointer_proj_rows),
               count(*) FILTER (WHERE n_missing_pointer_proj_rows > 0)
        FROM read_parquet('{man}/trials.parquet')
        """
    ).fetchall()[0]
    assert (ja_sum, ja_trials) == (3419, 12)
    assert (pp_sum, pp_trials) == (6253, 4)


def test_post_audit_wang26_endpoint_vs_fitted_rate():
    """W26-01: wang26 distinguishes endpoint effective_rate_hz from OLS fitted_rate_hz."""
    w26 = _release_dir("wang26")
    con = duckdb.connect()
    er_min, er_max, fr_min, fr_max = con.sql(
        f"SELECT min(effective_rate_hz), max(effective_rate_hz), min(fitted_rate_hz), max(fitted_rate_hz) FROM read_parquet('{w26}/trials.parquet')"
    ).fetchall()[0]
    assert 19.05 <= er_min <= er_max <= 19.25
    assert 18.70 <= fr_min <= fr_max <= 19.25


def test_priv02r_value_level_privacy_coverage():
    """PRIV-02R: value-level scan across all materialized releases (including sources.parquet) for fractional ages, dates, MAC IDs, and oreilly25 initials."""
    import re

    policy = json.loads((REPO / "catalog" / "public_privacy_policy.json").read_text(encoding="utf-8"))
    rules_by_col = {(r["dataset"], r["resource"], r["column"]): r["action"] for r in policy["rules"]}
    minimizing_actions = {"drop", "opaque_id", "redact_opaque_id"}

    date_pat = re.compile(r"(?:19|20)\d{2}[-_]\d{2}[-_]\d{2}|\d{2}[-_]\d{2}[-_](?:19|20)\d{2}")
    mac_pat = re.compile(r"(?:^|[^0-9A-Fa-f])[0-9A-Fa-f]{2}(?:[_:-][0-9A-Fa-f]{2}){5}(?:$|[^0-9A-Fa-f])")
    # Non-date competition trial IDs of the form nm2015_<group>_<participant>
    non_date_allowlist = {("oslo_standstill26", "trials", "trial"), ("oslo_standstill26", "markers", "trial")}

    con = duckdb.connect()
    scanned = 0
    uncovered: list[str] = []
    for ds_id in INCLUDED_IDS:
        rdir = INTEGRATED_DIR / ds_id
        if not (rdir / "metadata.json").is_file():
            continue
        scanned += 1
        for pq_path in sorted(rdir.glob("*.parquet")):
            res = pq_path.stem
            cols = con.sql(f"DESCRIBE SELECT * FROM read_parquet('{pq_path}')").fetchall()
            for col, dtype, *_ in cols:
                key = (ds_id, res, col)
                action = rules_by_col.get(key)
                if "age" in col.lower() and ("DOUBLE" in dtype or "FLOAT" in dtype or "DECIMAL" in dtype):
                    n_frac = con.sql(
                        f'SELECT count("{col}") FILTER (WHERE "{col}" != floor("{col}")) FROM read_parquet(\'{pq_path}\')'
                    ).fetchall()[0][0]
                    if n_frac > 0 and action != "coarsen_int_years":
                        uncovered.append(f"fractional_age:{ds_id}.{res}.{col} (action={action})")
                if "VARCHAR" in dtype and col not in ("sha256", "signal_sha256"):
                    vals = [
                        str(r[0])
                        for r in con.sql(f'SELECT DISTINCT "{col}" FROM read_parquet(\'{pq_path}\') WHERE "{col}" IS NOT NULL').fetchall()
                    ]
                    if key not in non_date_allowlist and any(date_pat.search(v) for v in vals):
                        if action not in minimizing_actions:
                            uncovered.append(f"date_string:{ds_id}.{res}.{col} (action={action})")
                    if any(mac_pat.search(v) for v in vals):
                        if action not in minimizing_actions:
                            uncovered.append(f"mac_id:{ds_id}.{res}.{col} (action={action})")
                    if ds_id == "oreilly25" and any(
                        re.fullmatch(r"[A-Z]{2}", v.strip()) or re.search(r"(?:^|[/_])[A-Z]{2}_(?:T\d|Stab|EMG)", v)
                        for v in vals
                    ):
                        if action not in minimizing_actions:
                            uncovered.append(f"oreilly25_short_codes:{ds_id}.{res}.{col} (action={action})")
    if scanned == 0:
        pytest.skip("no integrated releases built locally")
    assert not uncovered, f"PRIV-02R uncovered sensitive value-level fields: {uncovered}"





