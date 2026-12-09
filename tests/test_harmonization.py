"""Validation and scientific invariant tests for Phase H2 harmonized release outputs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pytest

from ihds_balance import integration as ihds

REPO = Path(__file__).resolve().parents[1]
HARMONIZED_DIR = REPO / "data" / "harmonized"
REQUIRE_ALL_RELEASES = os.environ.get("IHDS_REQUIRE_ALL_RELEASES", "").lower() in {"1", "true", "yes"}


def _harmonized_dir() -> Path:
    if (HARMONIZED_DIR / "metadata.json").is_file():
        return HARMONIZED_DIR
    if REQUIRE_ALL_RELEASES:
        pytest.fail(f"IHDS_REQUIRE_ALL_RELEASES is set but {HARMONIZED_DIR} is missing")
    pytest.skip("data/harmonized not materialized locally")


def test_harmonized_release_manifest_schema_and_physics():
    hdir = _harmonized_dir()
    checks = ihds.validate_release(hdir, strict=True, profile="harmonization", expected_dataset="ihds_balance_harmonized")
    failed = [(c.name, c.expected, c.observed) for c in checks if not c.ok]
    assert not failed, f"Harmonized release validation failed: {failed}"

    doc = json.loads((hdir / "metadata.json").read_text(encoding="utf-8"))
    assert doc["schema_version"] == "1.2"
    assert len(doc["derived_from_datasets"]) == 17
    assert (hdir / "features.csv").is_file()

    con = duckdb.connect()
    # 1. All 17 datasets present in records & features
    ds_set = {r[0] for r in con.sql(f"SELECT DISTINCT dataset FROM read_parquet('{hdir}/records.parquet')").fetchall()}
    assert len(ds_set) == 17

    # 2. cherian26 has exactly 48 mCTSIB epochs
    ch_n = con.sql(f"SELECT count(*) FROM read_parquet('{hdir}/records.parquet') WHERE dataset = 'cherian26'").fetchall()[0][0]
    assert ch_n == 48

    # 3. audiffren16 <-> bargiotas21 18 duplicate trials have pool_include = FALSE
    n_dup = con.sql(f"SELECT count(*) FROM read_parquet('{hdir}/records.parquet') WHERE NOT pool_include").fetchall()[0][0]
    assert n_dup == 18

    # 4. funato16 is 1D AP-only (has_cop=TRUE, has_cop_2d=FALSE, cop_sd_ml IS NULL)
    f16_bad = con.sql(
        f"SELECT count(*) FROM read_parquet('{hdir}/records.parquet') WHERE dataset = 'funato16' AND (NOT has_cop OR has_cop_2d)"
    ).fetchall()[0][0]
    assert f16_bad == 0

    # 5. All 7 GRF datasets have median(grf_v_mean) > 400 N; boari21 & streepey21 are vertical-only
    grf_stats = dict(
        con.sql(
            f"SELECT dataset, median(grf_v_mean) FROM read_parquet('{hdir}/features.parquet') "
            f"WHERE grf_v_mean IS NOT NULL GROUP BY 1"
        ).fetchall()
    )
    assert set(grf_stats.keys()) == {"boari21", "hagio19", "leeuwis26", "santos16", "santos17", "streepey21", "wang20"}
    assert all(v > 400.0 for v in grf_stats.values()), f"Unexpected GRF vertical medians: {grf_stats}"
    vert_only_horiz = con.sql(
        f"SELECT count(*) FROM read_parquet('{hdir}/features.parquet') "
        f"WHERE dataset IN ('boari21', 'streepey21') AND (grf_ml_sd IS NOT NULL OR grf_ap_sd IS NOT NULL)"
    ).fetchall()[0][0]
    assert vert_only_horiz == 0

    # 6. Measured height_m is never overwritten when Caron uses assumed default height
    overwritten = con.sql(
        f"SELECT count(*) FROM read_parquet('{hdir}/features.parquet') "
        f"WHERE cogv_height_source LIKE 'assumed_default_%' AND height_m IS NOT NULL"
    ).fetchall()[0][0]
    assert overwritten == 0

    # 7. Positive COP <-> CoM sign agreement on santos17, engel25, mangalam25
    ps = doc["physics_summary"]
    for ds in ("santos17", "engel25", "mangalam25"):
        assert ps[ds]["median_cop_com_corr_ap"] > 0.70, f"{ds} AP COP-CoM corr too low: {ps[ds]}"
        assert ps[ds]["median_cop_com_corr_ml"] > 0.70, f"{ds} ML COP-CoM corr too low: {ps[ds]}"

    # 8. Post-H2 review regression invariants:
    # funato16: eyes closed + 33 fixed (caron_1997) + 33 rotational_platform (not_applicable_nonrigid_surface)
    f16_rows = dict(
        con.sql(
            f"SELECT (vision || '|' || surface || '|' || cogv_method), count(*) "
            f"FROM read_parquet('{hdir}/records.parquet') WHERE dataset = 'funato16' GROUP BY 1"
        ).fetchall()
    )
    assert f16_rows == {
        "closed|rigid|caron_1997": 33,
        "closed|rotational_platform|not_applicable_nonrigid_surface": 33,
    }

    # boari21: condition_raw preserves medication ON vs OFF in features.parquet
    b21_conds = {
        r[0]
        for r in con.sql(
            f"SELECT DISTINCT condition_raw FROM read_parquet('{hdir}/features.parquet') WHERE dataset = 'boari21'"
        ).fetchall()
    }
    assert any(c.startswith("med_on_") for c in b21_conds) and any(c.startswith("med_off_") for c in b21_conds)

    # mangalam25 (D-3): 378 valid CoM records have 0 NULL cogv_ap rows; 6 shifted-CoM trials omit CoM
    # (2 rigid fall back to caron_1997; 4 wobble_board have NULL cogv_ap = 120,000 samples).
    man_com_breakdown = dict(
        con.sql(
            f"SELECT (CAST(has_com AS VARCHAR) || '|' || cogv_method), count(*) "
            f"FROM read_parquet('{hdir}/records.parquet') WHERE dataset = 'mangalam25' GROUP BY 1"
        ).fetchall()
    )
    assert man_com_breakdown == {
        "true|kinematic_com_projection": 378,
        "false|caron_1997": 2,
        "false|not_applicable_nonrigid_surface": 4,
    }
    man_null_cogv_with_com = con.sql(
        f"SELECT count(*) FROM read_parquet('{hdir}/cop_signals.parquet') AS s "
        f"JOIN read_parquet('{hdir}/records.parquet') AS r USING (record_id) "
        f"WHERE r.dataset = 'mangalam25' AND r.has_com AND s.cogv_ap IS NULL"
    ).fetchall()[0][0]
    assert man_null_cogv_with_com == 0
    assert abs(ps["mangalam25"]["median_cop_com_lag_s"]) <= 0.02

    # D-4 (engel25): all 308 Kinect CoM records retain com_* features, publish cop_com_lag_s ~ -0.31 s,
    # and compute cogv via caron_1997 rather than pairing unsynchronized Kinect CoM onto COP clock.
    eng_cogv = dict(
        con.sql(
            f"SELECT (cogv_method || '|' || CAST(has_com AS VARCHAR)), count(*) "
            f"FROM read_parquet('{hdir}/records.parquet') WHERE dataset = 'engel25' GROUP BY 1"
        ).fetchall()
    )
    assert eng_cogv == {"caron_1997|true": 308, "caron_1997|false": 22}
    assert -0.45 <= ps["engel25"]["median_cop_com_lag_s"] <= -0.20

    # D-7 (lions16): 10 early-stopped search trials excluded -> 134 retained records
    lio_n = con.sql(
        f"SELECT count(*) FROM read_parquet('{hdir}/records.parquet') WHERE dataset = 'lions16'"
    ).fetchall()[0][0]
    assert lio_n == 134

    # D-12 (streepey21): moving VR condition mapped to 'vr_moving' instead of 'open'
    str_vis = dict(
        con.sql(
            f"SELECT vision, count(*) FROM read_parquet('{hdir}/records.parquet') WHERE dataset = 'streepey21' GROUP BY 1"
        ).fetchall()
    )
    assert str_vis == {"closed": 111, "open": 112, "vr_moving": 111}

    # engel25: Rx(+7.5 deg) Kinect pitch correction keeps median vertical CoM SD below 0.75 mm
    eng_med_v = con.sql(
        f"SELECT median(com_sd_v) FROM read_parquet('{hdir}/features.parquet') "
        f"WHERE dataset = 'engel25' AND com_sd_v IS NOT NULL"
    ).fetchall()[0][0]
    assert eng_med_v < 0.75, f"engel25 median com_sd_v too high (pitch correction missing?): {eng_med_v}"

    # Categorical columns in metadata.json never carry physical units
    for tbl in ("records", "features"):
        cols_meta = doc["resources"][tbl]["columns"]
        assert "unit" not in cols_meta["cogv_method"]
        assert "unit" not in cols_meta["cogv_height_source"]

    # Honest clinical_group labels
    cgroups = dict(
        con.sql(
            f"SELECT dataset, list(DISTINCT clinical_group ORDER BY clinical_group) "
            f"FROM read_parquet('{hdir}/subjects.parquet') "
            f"WHERE dataset IN ('bargiotas21', 'santos16', 'audiffren16') GROUP BY 1"
        ).fetchall()
    )
    assert cgroups["bargiotas21"] == ["parkinsonian_syndrome"]
    assert "community_adult_with_disability" in cgroups["santos16"]
    assert "elderly_faller_label_conflict" in cgroups["audiffren16"]

    # Direct santos16 harmonized features.parquet COPvelo parity against BDSinfoCOP.txt
    bds_info = REPO / "datasets" / "Santos16" / "data" / "BDSinfoCOP.txt"
    if bds_info.is_file():
        import csv

        with bds_info.open("r", encoding="utf-8-sig", newline="") as fh:
            ref = {f"santos16__{r['Trial']}": float(r["COPvelo"]) for r in csv.DictReader(fh, delimiter="\t")}
        obs = con.sql(
            f"SELECT record_id, cop_mean_vel_2d / 10.0 FROM read_parquet('{hdir}/features.parquet') "
            f"WHERE dataset = 'santos16'"
        ).fetchall()
        assert len(obs) == 1929
        max_rel = max(abs(v - ref[rid]) / ref[rid] for rid, v in obs)
        assert max_rel < 1e-12, f"Harmonized santos16 COPvelo parity drift: {max_rel:.3e}"


def _write_synthetic_public_export(
    pub_root: Path,
    ds: str,
    tables: dict[str, str],
    con: duckdb.DuckDBPyConnection,
    *,
    resource_meta: dict[str, dict[str, object]],
    upstream_filters: dict[str, dict[str, object]] | None = None,
) -> Path:
    d = pub_root / ds
    d.mkdir(parents=True, exist_ok=True)
    written: dict[str, ihds.WrittenTable] = {}
    for rname, sql_tbl in tables.items():
        written[rname] = ihds.write_parquet(con, sql_tbl, d / f"{ds}__{rname}.parquet")
    rm = json.loads(json.dumps(resource_meta))
    for rname, uf in (upstream_filters or {}).items():
        rm[rname]["upstream_filter"] = uf
    ihds.write_manifest(
        d,
        written,
        dataset=ds,
        stage="integration",
        producer="test_harmonization",
        source=ihds.manifest_source_block(ds),
        resource_meta=rm,
        extra={"release_tier": "public_export"},
    )
    return d


def test_harmonization_sci01_to_sci05_and_h5_h6_h7_synthetic(tmp_path: Path) -> None:
    """End-to-end synthetic harmonization covering SCI-01..05, H-5, H-6, H-7, and REL-03 (runs in CI without local data)."""
    import math

    import numpy as np

    from ihds_balance import harmonization as harm

    pub_root = tmp_path / "public_exports"
    con = duckdb.connect()

    # 1. SCI-01: mangalam25 staggered physical clock (COP t0=0.001 s @ 1000 Hz; CoM t0=0.010 s @ 100 Hz, 6 Hz LPF)
    t_cop = np.arange(1, 25_001, dtype=np.float64) * 0.001  # 0.001 .. 25.000 s (25 s)
    t_com = np.arange(1, 2_501, dtype=np.float64) * 0.010  # 0.010 .. 25.000 s (25 s)
    # Identical physical 0.5 Hz cosine wave + DC offset so physical alignment produces r > 0.9999 and zero lag!
    sig_cop_y = 0.015 * np.cos(2.0 * math.pi * 0.5 * t_cop) + 0.02
    sig_cop_x = 0.010 * np.sin(2.0 * math.pi * 0.4 * t_cop) - 0.01
    sig_com_y = 0.015 * np.cos(2.0 * math.pi * 0.5 * t_com) + 0.05
    sig_com_x = 0.010 * np.sin(2.0 * math.pi * 0.4 * t_com) + 0.03
    sig_com_z = np.full_like(t_com, 0.95)
    con.execute("CREATE TABLE m_subj AS SELECT 'p01' AS subject, 25.0 AS age, 'F' AS sex, 1.70 AS height, 65.0 AS mass")
    con.execute(
        "CREATE TABLE m_trials AS SELECT 'p01_t1' AS trial, 'p01' AS subject, 'rigid' AS surface, 'quiet' AS task, "
        "TRUE AS qc_cop_valid, TRUE AS qc_com_valid, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons"
    )
    import pyarrow as pa

    con.register(
        "m_cop",
        pa.table({"trial": ["p01_t1"] * len(t_cop), "time": t_cop, "cop_x": sig_cop_x, "cop_y": sig_cop_y}),
    )
    con.register(
        "m_com",
        pa.table(
            {
                "trial": ["p01_t1"] * len(t_com),
                "time": t_com,
                "com_x": sig_com_x,
                "com_y": sig_com_y,
                "com_z": sig_com_z,
            }
        ),
    )
    _write_synthetic_public_export(
        pub_root,
        "mangalam25",
        {"subjects": "m_subj", "trials": "m_trials", "cop": "m_cop", "com": "m_com"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "m_subj", {"subject": {"description": "s"}, "age": {"description": "a", "unit": "a"}, "sex": {"description": "s"}, "height": {"description": "h", "unit": "m"}, "mass": {"description": "m", "unit": "kg"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "m_trials", {"trial": {"description": "t"}, "subject": {"description": "s"}, "surface": {"description": "sf"}, "task": {"description": "tk"}, "qc_cop_valid": {"description": "v"}, "qc_com_valid": {"description": "v"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "cop": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m_cop", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "cop_x": {"description": "x", "unit": "m"}, "cop_y": {"description": "y", "unit": "m"}})},
            "com": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m_com", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "com_x": {"description": "x", "unit": "m"}, "com_y": {"description": "y", "unit": "m"}, "com_z": {"description": "z", "unit": "m"}})},
        },
    )

    # 2. SCI-02 & H-6: boari21 (mean_removed_upstream=True -> NULL raw_cop_mean; plus one bad unloaded GRF trial that skips GRF instead of aborting)
    t_b = np.arange(2_200, dtype=np.float64) * 0.01  # 22 s @ 100 Hz
    con.execute("CREATE TABLE b_subj AS SELECT 'S01' AS id, 68.0 AS age, 'M' AS sex, 1.72 AS height, 75.0 AS mass")
    con.execute(
        "CREATE TABLE b_trials AS "
        "SELECT 'S01_good' AS trial, 'S01' AS id, 'on' AS medication, 'rigid' AS surface, 'open' AS vision, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons "
        "UNION ALL "
        "SELECT 'S01_badgrf' AS trial, 'S01' AS id, 'off' AS medication, 'rigid' AS surface, 'open' AS vision, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons"
    )
    con.register(
        "b_sig",
        pa.table(
            {
                "trial": ["S01_good"] * len(t_b) + ["S01_badgrf"] * len(t_b),
                "time": np.concatenate([t_b, t_b]),
                "cop_ml": np.concatenate([0.005 * np.sin(2 * math.pi * 0.3 * t_b), 0.004 * np.sin(2 * math.pi * 0.3 * t_b)]),
                "cop_ap": np.concatenate([0.008 * np.cos(2 * math.pi * 0.3 * t_b), 0.007 * np.cos(2 * math.pi * 0.3 * t_b)]),
                "grf_v": np.concatenate([np.full(len(t_b), 700.0), np.full(len(t_b), 10.0)]),  # badgrf <= 50 N!
            }
        ),
    )
    _write_synthetic_public_export(
        pub_root,
        "boari21",
        {"subjects": "b_subj", "trials": "b_trials", "signals": "b_sig"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["id"], "columns": ihds.column_dictionary(con, "b_subj", {"id": {"description": "id"}, "age": {"description": "a", "unit": "a"}, "sex": {"description": "s"}, "height": {"description": "h", "unit": "m"}, "mass": {"description": "m", "unit": "kg"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["id"], "ref_table": "subjects", "ref_columns": ["id"]}], "columns": ihds.column_dictionary(con, "b_trials", {"trial": {"description": "t"}, "id": {"description": "id"}, "medication": {"description": "m"}, "surface": {"description": "sf"}, "vision": {"description": "v"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "signals": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "b_sig", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "cop_ml": {"description": "ml", "unit": "m"}, "cop_ap": {"description": "ap", "unit": "m"}, "grf_v": {"description": "v", "unit": "N"}})},
        },
    )

    # 3. H-5: audiffren16 & bargiotas21 overlapping pair where bargiotas21 twin FAILS QC -> audiffren16 copy MUST keep pool_include=True!
    t_ab = np.arange(550, dtype=np.float64) * 40.0  # 22 s @ 25 Hz in ms
    con.execute("CREATE TABLE a_subj AS SELECT 'faller_00' AS subject, 'faller' AS folder_group, FALSE AS qc_faller_label_mismatch")
    con.execute("CREATE TABLE a_trials AS SELECT 'faller_00_open' AS trial, 'faller_00' AS subject, 'open' AS vision, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons")
    con.register("a_sig", pa.table({"trial": ["faller_00_open"] * len(t_ab), "time": t_ab, "cop_ml": 0.4 * np.sin(0.002 * t_ab), "cop_ap": 0.6 * np.cos(0.002 * t_ab)}))
    _write_synthetic_public_export(
        pub_root,
        "audiffren16",
        {"subjects": "a_subj", "trials": "a_trials", "signals": "a_sig"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "a_subj", {"subject": {"description": "s"}, "folder_group": {"description": "f"}, "qc_faller_label_mismatch": {"description": "m"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "a_trials", {"trial": {"description": "t"}, "subject": {"description": "s"}, "vision": {"description": "v"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "signals": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "a_sig", {"trial": {"description": "t"}, "time": {"description": "ms", "unit": "ms"}, "cop_ml": {"description": "ml", "unit": "cm"}, "cop_ap": {"description": "ap", "unit": "cm"}})},
        },
    )
    con.execute("CREATE TABLE g_subj AS SELECT 'faller_09' AS subject")
    # bargiotas21 twin FAILS QC (qc_recommended_include = FALSE)!
    con.execute("CREATE TABLE g_trials AS SELECT 'faller_09_open' AS trial, 'faller_09' AS subject, 'open' AS vision, FALSE AS qc_recommended_include, ['short']::VARCHAR[] AS qc_reasons")
    con.register("g_sig", pa.table({"trial": ["faller_09_open"] * len(t_ab), "time": t_ab, "cop_ml": 0.4 * np.sin(0.002 * t_ab), "cop_ap": 0.6 * np.cos(0.002 * t_ab)}))
    _write_synthetic_public_export(
        pub_root,
        "bargiotas21",
        {"subjects": "g_subj", "trials": "g_trials", "signals": "g_sig"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "g_subj", {"subject": {"description": "s"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "g_trials", {"trial": {"description": "t"}, "subject": {"description": "s"}, "vision": {"description": "v"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "signals": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "g_sig", {"trial": {"description": "t"}, "time": {"description": "ms", "unit": "ms"}, "cop_ml": {"description": "ml", "unit": "cm"}, "cop_ap": {"description": "ap", "unit": "cm"}})},
        },
    )

    out_dir, summary = harm.run_harmonization(
        public_exports_root=pub_root,
        out_dir=tmp_path / "harmonized",
        datasets=["mangalam25", "boari21", "audiffren16", "bargiotas21"],
    )
    assert summary["publishable"] is True
    # SCI-05: bargiotas21 emitted 0 records, so derived_from_datasets contains ONLY the 3 contributing datasets!
    assert summary["contributing_datasets"] == ["audiffren16", "boari21", "mangalam25"]
    assert "bargiotas21" in summary["skipped_datasets"]

    recs = {
        r[0]: r
        for r in con.sql(
            f"SELECT record_id, cop_lpf_status, com_lpf_status, raw_cop_mean_ap_mm, raw_cop_centered_upstream, "
            f"has_grf, ml_polarity_verified, ap_polarity_verified, pool_include, cop_com_corr_ap "
            f"FROM read_parquet('{out_dir}/records.parquet')"
        ).fetchall()
    }
    # SCI-01: mangalam25 skips CoM 6 Hz re-filtering, applies COP 10 Hz LPF, and aligns staggered clocks to r > 0.999!
    m_rec = recs["mangalam25__p01_t1"]
    assert m_rec[1] == "butterworth_o4_10hz"
    assert m_rec[2] == "skipped_upstream_lpf_6hz"
    assert m_rec[6] is True and m_rec[7] is True
    assert m_rec[9] > 0.999
    # Post-crop mean is zero (< 1e-3 mm after rounding)
    m_means = con.sql(
        f"SELECT avg(cop_ap), avg(cogv_ap) FROM read_parquet('{out_dir}/cop_signals.parquet') WHERE record_id = 'mangalam25__p01_t1'"
    ).fetchall()[0]
    assert abs(m_means[0]) < 1e-2 and abs(m_means[1]) < 1e-2

    # SCI-02 & H-6 & H-7: boari21 has NULL raw COP mean, raw_cop_centered_upstream=True, unverified polarity, and S01_badgrf skipped GRF cleanly
    b_good = recs["boari21__S01_good"]
    b_bad = recs["boari21__S01_badgrf"]
    assert b_good[3] is None and b_good[4] is True and b_good[5] is True
    assert b_good[6] is False and b_good[7] is False
    assert b_bad[5] is False  # GRF dropped cleanly instead of raising RuntimeError!
    assert summary["physics_summary"]["boari21"]["skip_reasons"]["grf_vertical_polarity_or_unload"] == 1

    # H-5: audiffren16 keeps pool_include=True because bargiotas21 twin failed QC!
    assert recs["audiffren16__faller_00_open"][8] is True

    # SCI-04: cherian26 clinical_group maps to 'unknown' (no catch-all 'healthy')
    assert harm._norm_clinical_group("cherian26", {}, {}) == "unknown"
    assert harm._norm_clinical_group("unknown_future_ds", {}, {}) == "unknown"
    assert harm._norm_clinical_group("santos16", {"disability": "No"}, {}) == "community_adult"

    # SCI-05: empty run fails by default, custom target_fs_hz & precision reflected in manifest resource descriptions
    with pytest.raises(ValueError, match="produced 0 retained records"):
        harm.run_harmonization(
            public_exports_root=pub_root,
            out_dir=tmp_path / "harmonized_empty",
            datasets=["audiffren16"],
            config=harm.HarmonizationConfig(min_fs_hz=101.0, write_signals=False),
        )
    out_50, _ = harm.run_harmonization(
        public_exports_root=pub_root,
        out_dir=tmp_path / "harmonized_50",
        datasets=["boari21"],
        config=harm.HarmonizationConfig(target_fs_hz=50.0, round_cop_decimals=1),
    )
    meta_50 = json.loads((out_50 / "metadata.json").read_text(encoding="utf-8"))
    assert "50 Hz" in meta_50["resources"]["cop_signals"]["description"]
    assert "0.1 mm" in meta_50["resources"]["cop_signals"]["description"]

    # REL-03: corrupting a numeric cell in features.csv (keeping row count identical) MUST fail validate_release!
    csv_p = out_50 / "features.csv"
    csv_txt = csv_p.read_text(encoding="utf-8")
    csv_p.write_text(csv_txt.replace("22.0", "99.0", 1), encoding="utf-8")
    bad_checks = [
        c for c in ihds.validate_release(out_50, strict=True, profile="harmonization", expected_dataset="ihds_balance_harmonized") if not c.ok
    ]
    assert any("features.csv" in c.name for c in bad_checks)


def test_harmonization_audit_findings_4_10_14_17_synthetic(tmp_path: Path) -> None:
    """Audit #4 (consumed Parquet/dataset/QC verification), #10 (common-support alignment), #14 (allow_empty), #17 (subject counts & Aprigio S0037)."""
    import numpy as np
    import pyarrow as pa

    from ihds_balance import harmonization as harm

    pub_root = tmp_path / "pub"
    con = duckdb.connect()

    # Build a synthetic mangalam25 where COP starts at 0.001 s and CoM starts at 0.010 s (25.000 s each -> 24.99 s common support)
    t_cop = np.arange(1, 25_001, dtype=np.float64) * 0.001
    t_com = np.arange(1, 2_501, dtype=np.float64) * 0.010
    con.execute("CREATE TABLE m2_subj AS SELECT 'p01' AS subject, 25.0 AS age, 'F' AS sex, 1.70 AS height, 65.0 AS mass")
    con.execute(
        "CREATE TABLE m2_trials AS SELECT 'p01_t1' AS trial, 'p01' AS subject, 'rigid' AS surface, 'quiet' AS task, "
        "TRUE AS qc_cop_valid, TRUE AS qc_com_valid, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons"
    )
    con.register("m2_cop", pa.table({"trial": ["p01_t1"] * len(t_cop), "time": t_cop, "cop_x": 0.01 * np.sin(t_cop), "cop_y": 0.015 * np.cos(t_cop)}))
    con.register("m2_com", pa.table({"trial": ["p01_t1"] * len(t_com), "time": t_com, "com_x": 0.01 * np.sin(t_com), "com_y": 0.015 * np.cos(t_com), "com_z": np.full_like(t_com, 0.95)}))
    _write_synthetic_public_export(
        pub_root,
        "mangalam25",
        {"subjects": "m2_subj", "trials": "m2_trials", "cop": "m2_cop", "com": "m2_com"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "m2_subj", {"subject": {"description": "s"}, "age": {"description": "a", "unit": "a"}, "sex": {"description": "s"}, "height": {"description": "h", "unit": "m"}, "mass": {"description": "m", "unit": "kg"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "m2_trials", {"trial": {"description": "t"}, "subject": {"description": "s"}, "surface": {"description": "sf"}, "task": {"description": "tk"}, "qc_cop_valid": {"description": "v"}, "qc_com_valid": {"description": "v"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "cop": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m2_cop", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "cop_x": {"description": "x", "unit": "m"}, "cop_y": {"description": "y", "unit": "m"}})},
            "com": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m2_com", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "com_x": {"description": "x", "unit": "m"}, "com_y": {"description": "y", "unit": "m"}, "com_z": {"description": "z", "unit": "m"}})},
        },
    )

    # Audit #10: min_duration_s=25.0 -> common support is 24.99 s (< 25.0 s); CoM omitted instead of index-paired
    out_tight, summ_tight = harm.run_harmonization(
        public_exports_root=pub_root,
        out_dir=tmp_path / "harm_tight",
        datasets=["mangalam25"],
        config=harm.HarmonizationConfig(min_duration_s=25.0),
    )
    row_t = con.sql(
        f"SELECT has_cop, has_com, cop_com_corr_ap, cogv_method FROM read_parquet('{out_tight}/records.parquet')"
    ).fetchall()[0]
    assert row_t[0] is True and row_t[1] is False and row_t[2] is None and row_t[3] == "caron_1997"
    assert summ_tight["physics_summary"]["mangalam25"]["skip_reasons"]["cop_com_insufficient_common_support"] == 1

    # Audit #10 (disjoint clocks): COP at [0, 25] s, CoM at [100, 125] s -> zero physical overlap, CoM omitted
    con.register("m2_com_disj", pa.table({"trial": ["p01_t1"] * len(t_com), "time": t_com + 100.0, "com_x": 0.01 * np.sin(t_com), "com_y": 0.015 * np.cos(t_com), "com_z": np.full_like(t_com, 0.95)}))
    pub_disj = tmp_path / "pub_disj"
    _write_synthetic_public_export(
        pub_disj,
        "mangalam25",
        {"subjects": "m2_subj", "trials": "m2_trials", "cop": "m2_cop", "com": "m2_com_disj"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "m2_subj", {"subject": {"description": "s"}, "age": {"description": "a", "unit": "a"}, "sex": {"description": "s"}, "height": {"description": "h", "unit": "m"}, "mass": {"description": "m", "unit": "kg"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "m2_trials", {"trial": {"description": "t"}, "subject": {"description": "s"}, "surface": {"description": "sf"}, "task": {"description": "tk"}, "qc_cop_valid": {"description": "v"}, "qc_com_valid": {"description": "v"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "cop": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m2_cop", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "cop_x": {"description": "x", "unit": "m"}, "cop_y": {"description": "y", "unit": "m"}})},
            "com": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m2_com_disj", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "com_x": {"description": "x", "unit": "m"}, "com_y": {"description": "y", "unit": "m"}, "com_z": {"description": "z", "unit": "m"}})},
        },
    )
    out_disj, _ = harm.run_harmonization(public_exports_root=pub_disj, out_dir=tmp_path / "harm_disj", datasets=["mangalam25"])
    row_d = con.sql(f"SELECT has_cop, has_com, cop_com_corr_ap FROM read_parquet('{out_disj}/records.parquet')").fetchall()[0]
    assert row_d == (True, False, None)

    # Audit #14: allow_empty=True diagnostic build succeeds AND passes diagnostic validation, while strict default validation rejects it
    out_empty, summ_empty = harm.run_harmonization(
        public_exports_root=pub_root,
        out_dir=tmp_path / "harm_empty_diag",
        datasets=["mangalam25"],
        config=harm.HarmonizationConfig(min_duration_s=999.0),
        allow_empty=True,
    )
    assert summ_empty["publishable"] is False and summ_empty["records"] == 0
    strict_checks = ihds.validate_release(out_empty, strict=True, profile="harmonization", expected_dataset="ihds_balance_harmonized")
    assert any(not c.ok and "derived_from_datasets" in c.name for c in strict_checks)

    # Audit #17: Aprigio S0037 fails upstream QC -> excluded from records, has_retained_records=False & subject_pool_include=False
    t_ap = np.arange(22_000, dtype=np.float64) * 0.001  # 22 s @ 1000 Hz native fs
    con.execute("CREATE TABLE ap_subj AS SELECT 'S0001' AS subject, 25.0 AS age, 'M' AS sex, 1.75 AS height, 70.0 AS mass UNION ALL SELECT 'S0037', 26.0, 'F', 1.65, 60.0")
    con.execute(
        "CREATE TABLE ap_trials AS "
        "SELECT 'S0001_pre' AS trial, 'S0001' AS subject, 'pre' AS fatigue_state, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons "
        "UNION ALL SELECT 'S0037_pre', 'S0037', 'pre', FALSE, ['inverted_ap_axis']::VARCHAR[]"
    )
    con.register("ap_cop", pa.table({"trial": ["S0001_pre"] * len(t_ap) + ["S0037_pre"] * len(t_ap), "time": np.concatenate([t_ap, t_ap]), "cop_ml": np.sin(np.concatenate([t_ap, t_ap])), "cop_ap": np.cos(np.concatenate([t_ap, t_ap]))}))
    _write_synthetic_public_export(
        pub_root,
        "aprigio21",
        {"subjects": "ap_subj", "trials": "ap_trials", "cop": "ap_cop"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "ap_subj", {"subject": {"description": "s"}, "age": {"description": "a", "unit": "a"}, "sex": {"description": "s"}, "height": {"description": "h", "unit": "m"}, "mass": {"description": "m", "unit": "kg"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "ap_trials", {"trial": {"description": "t"}, "subject": {"description": "s"}, "fatigue_state": {"description": "f"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "cop": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "ap_cop", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "cop_ml": {"description": "ml", "unit": "mm"}, "cop_ap": {"description": "ap", "unit": "mm"}})},
        },
    )
    out_ap, _ = harm.run_harmonization(public_exports_root=pub_root, out_dir=tmp_path / "harm_ap", datasets=["aprigio21"])
    ap_subjs = {
        r[0]: (r[1], r[2])
        for r in con.sql(f"SELECT subject_id, has_retained_records, subject_pool_include FROM read_parquet('{out_ap}/subjects.parquet')").fetchall()
    }
    assert ap_subjs["aprigio21__S0001"] == (True, True)
    assert ap_subjs["aprigio21__S0037"] == (False, False)

    # Audit #4a: tampering with a consumed Parquet fails checksum verification before writing output
    ap_manifest = json.loads((pub_root / "aprigio21" / "metadata.json").read_text(encoding="utf-8"))
    (pub_root / "aprigio21" / ap_manifest["resources"]["cop"]["path"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Consumed Parquet checksum mismatch for aprigio21.cop"):
        harm.run_harmonization(public_exports_root=pub_root, out_dir=tmp_path / "harm_tampered", datasets=["aprigio21"])
    assert not (tmp_path / "harm_tampered").exists()

    # Audit #4b: manifest dataset ID mismatch fails before reading
    m_doc = json.loads((pub_root / "mangalam25" / "metadata.json").read_text(encoding="utf-8"))
    m_doc["dataset"] = "santos16"
    (pub_root / "mangalam25" / "metadata.json").write_text(json.dumps(m_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset mismatch"):
        harm.run_harmonization(public_exports_root=pub_root, out_dir=tmp_path / "harm_badds", datasets=["mangalam25"])

    # Audit #4c: missing configured QC column fails explicitly (no silent True default)
    con.execute("CREATE TABLE m_noqc_trials AS SELECT 'p01_t1' AS trial, 'p01' AS subject, 'rigid' AS surface, 'quiet' AS task")
    pub_noqc = tmp_path / "pub_noqc"
    _write_synthetic_public_export(
        pub_noqc,
        "mangalam25",
        {"subjects": "m2_subj", "trials": "m_noqc_trials", "cop": "m2_cop", "com": "m2_com"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "m2_subj", {"subject": {"description": "s"}, "age": {"description": "a", "unit": "a"}, "sex": {"description": "s"}, "height": {"description": "h", "unit": "m"}, "mass": {"description": "m", "unit": "kg"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "m_noqc_trials", {"trial": {"description": "t"}, "subject": {"description": "s"}, "surface": {"description": "sf"}, "task": {"description": "tk"}})},
            "cop": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m2_cop", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "cop_x": {"description": "x", "unit": "m"}, "cop_y": {"description": "y", "unit": "m"}})},
            "com": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m2_com", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "com_x": {"description": "x", "unit": "m"}, "com_y": {"description": "y", "unit": "m"}, "com_z": {"description": "z", "unit": "m"}})},
        },
    )
    with pytest.raises(ValueError, match="Configured cop QC column 'qc_cop_valid' missing"):
        harm.run_harmonization(public_exports_root=pub_noqc, out_dir=tmp_path / "harm_noqc", datasets=["mangalam25"])


def test_codex_6_12_wang20_phase_labels_and_per_modality_min_fs(tmp_path: Path) -> None:
    """Codex #6 (wang20 Q1 vs Q2 condition_raw) & #12 (per-modality min_fs_hz excludes 100 Hz CoM at 200 Hz while keeping 1000 Hz COP)."""
    import math

    import numpy as np
    import pyarrow as pa

    from ihds_balance import harmonization as harm

    # #6: _build_condition_raw preserves Q1 baseline vs Q2 post-perturbation
    assert harm._build_condition_raw("wang20", {}, {"condition": "quiet", "condition_code": "Q1"}, "open", "rigid") == "quiet_baseline_Q1"
    assert harm._build_condition_raw("wang20", {}, {"condition": "quiet", "condition_code": "Q2"}, "open", "rigid") == "quiet_post_perturbation_Q2"
    w20_pub = REPO / "data" / "public_exports" / "wang20" / "wang20__trials.parquet"
    if w20_pub.is_file():
        con_w = duckdb.connect()
        codes = [
            r[0]
            for r in con_w.sql(
                f"SELECT condition_code FROM read_parquet('{w20_pub}') WHERE qc_recommended_include"
            ).fetchall()
        ]
        con_w.close()
        assert codes.count("Q1") == 5 and codes.count("Q2") == 6

    # #12: Mangalam25 with min_fs_hz=200 retains 1000 Hz COP, excludes 100 Hz CoM with skip reason 'com_below_min_fs', and derives COGv from COP
    pub_root = tmp_path / "pub12"
    con = duckdb.connect()
    t_cop = np.arange(22_000, dtype=np.float64) * 0.001  # 22 s @ 1000 Hz
    t_com = np.arange(2_200, dtype=np.float64) * 0.01  # 22 s @ 100 Hz
    con.execute("CREATE TABLE m12_subj AS SELECT 'p01' AS subject, 25.0 AS age, 'F' AS sex, 1.70 AS height, 65.0 AS mass")
    con.execute(
        "CREATE TABLE m12_trials AS SELECT 'p01_t1' AS trial, 'p01' AS subject, 'rigid' AS surface, 'quiet' AS task, "
        "TRUE AS qc_cop_valid, TRUE AS qc_com_valid, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons"
    )
    con.register(
        "m12_cop",
        pa.table(
            {
                "trial": ["p01_t1"] * len(t_cop),
                "time": t_cop,
                "cop_x": 0.005 * np.sin(2 * math.pi * 0.3 * t_cop),
                "cop_y": 0.008 * np.cos(2 * math.pi * 0.3 * t_cop),
            }
        ),
    )
    con.register(
        "m12_com",
        pa.table(
            {
                "trial": ["p01_t1"] * len(t_com),
                "time": t_com,
                "com_x": 0.003 * np.sin(2 * math.pi * 0.3 * t_com),
                "com_y": 0.005 * np.cos(2 * math.pi * 0.3 * t_com),
                "com_z": np.full(len(t_com), 0.95),
            }
        ),
    )
    _write_synthetic_public_export(
        pub_root,
        "mangalam25",
        {"subjects": "m12_subj", "trials": "m12_trials", "cop": "m12_cop", "com": "m12_com"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "m12_subj", {"subject": {"description": "s"}, "age": {"description": "a", "unit": "a"}, "sex": {"description": "s"}, "height": {"description": "h", "unit": "m"}, "mass": {"description": "m", "unit": "kg"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "m12_trials", {"trial": {"description": "t"}, "subject": {"description": "s"}, "surface": {"description": "sf"}, "task": {"description": "tk"}, "qc_cop_valid": {"description": "v"}, "qc_com_valid": {"description": "v"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "cop": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m12_cop", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "cop_x": {"description": "x", "unit": "m"}, "cop_y": {"description": "y", "unit": "m"}})},
            "com": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m12_com", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "com_x": {"description": "x", "unit": "m"}, "com_y": {"description": "y", "unit": "m"}, "com_z": {"description": "z", "unit": "m"}})},
        },
    )
    cfg200 = harm.HarmonizationConfig(min_fs_hz=200.0)
    out_m, summary_m = harm.run_harmonization(
        public_exports_root=pub_root,
        out_dir=tmp_path / "harm_m12",
        datasets=["mangalam25"],
        config=cfg200,
    )
    row = con.sql(
        f"SELECT has_cop, has_com, cogv_method FROM read_parquet('{out_m}/records.parquet')"
    ).fetchall()[0]
    con.close()
    assert row[0] is True  # 1000 Hz COP retained
    assert row[1] is False  # 100 Hz CoM excluded at min_fs_hz=200
    assert row[2] == "caron_1997"  # COGv falls back cleanly to eligible COP
    assert summary_m["physics_summary"]["mangalam25"]["skip_reasons"].get("com_below_min_fs") == 1


def test_claude_c2_c9_mangalam_align_demean_and_strict_surface_height(tmp_path: Path):
    """C-2: Staggered COP/CoM clocks align to lag 0 and re-demean COP; C-9: unknown surface/height unit never silently defaults."""
    import math

    import numpy as np
    import pyarrow as pa

    from ihds_balance import harmonization as harm

    # --- C-9: _norm_surface returns 'unknown' for unrecognized explicit values and unknown datasets ---
    assert harm._norm_surface("santos16", {"surface": "Firm"}) == "rigid"
    assert harm._norm_surface("santos16", {"surface": "sway_referenced"}) == "unknown"
    assert harm._norm_surface("unknown_future_ds", {}) == "unknown"
    assert harm._norm_surface("wang20", {}) == "rigid"

    # --- C-2: Mangalam25-style staggered COP (t0=0.001 s @ 1000 Hz) & CoM (t0=0.010 s @ 100 Hz) ---
    pub_root = tmp_path / "pub_c2"
    con = duckdb.connect()
    t_cop = 0.001 + np.arange(25_000, dtype=np.float64) * 0.001  # 25 s @ 1000 Hz, starts at 0.001 s
    t_com = 0.010 + np.arange(2_500, dtype=np.float64) * 0.010  # 25 s @ 100 Hz, starts at 0.010 s
    # Multi-frequency sway with DC offset (re-demeaning + zero-lag alignment check)
    cop_ap = 0.010 * np.sin(2.0 * math.pi * 0.35 * t_cop) + 0.004 * np.cos(2.0 * math.pi * 1.1 * t_cop) + 0.025
    cop_ml = 0.006 * np.cos(2.0 * math.pi * 0.25 * t_cop) + 0.003 * np.sin(2.0 * math.pi * 0.9 * t_cop) - 0.015
    com_ap = 0.008 * np.sin(2.0 * math.pi * 0.35 * t_com) + 0.0032 * np.cos(2.0 * math.pi * 1.1 * t_com)
    com_ml = 0.005 * np.cos(2.0 * math.pi * 0.25 * t_com) + 0.0025 * np.sin(2.0 * math.pi * 0.9 * t_com)
    con.execute("CREATE TABLE c2_subj AS SELECT 'p01' AS subject, 25.0 AS age, 'F' AS sex, 1.70 AS height, 65.0 AS mass")
    con.execute(
        "CREATE TABLE c2_trials AS SELECT 'p01_t1' AS trial, 'p01' AS subject, 'rigid' AS surface, 'quiet' AS task, "
        "TRUE AS qc_cop_valid, TRUE AS qc_com_valid, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons"
    )
    con.register("c2_cop", pa.table({"trial": ["p01_t1"] * len(t_cop), "time": t_cop, "cop_x": cop_ml, "cop_y": cop_ap}))
    con.register("c2_com", pa.table({"trial": ["p01_t1"] * len(t_com), "time": t_com, "com_x": com_ml, "com_y": com_ap, "com_z": np.full(len(t_com), 0.95)}))
    _write_synthetic_public_export(
        pub_root,
        "mangalam25",
        {"subjects": "c2_subj", "trials": "c2_trials", "cop": "c2_cop", "com": "c2_com"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "c2_subj", {"subject": {"description": "s"}, "age": {"description": "a", "unit": "a"}, "sex": {"description": "s"}, "height": {"description": "h", "unit": "m"}, "mass": {"description": "m", "unit": "kg"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "c2_trials", {"trial": {"description": "t"}, "subject": {"description": "s"}, "surface": {"description": "sf"}, "task": {"description": "tk"}, "qc_cop_valid": {"description": "v"}, "qc_com_valid": {"description": "v"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "cop": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "c2_cop", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "cop_x": {"description": "x", "unit": "m"}, "cop_y": {"description": "y", "unit": "m"}})},
            "com": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "c2_com", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "com_x": {"description": "x", "unit": "m"}, "com_y": {"description": "y", "unit": "m"}, "com_z": {"description": "z", "unit": "m"}})},
        },
    )
    out_c2, _ = harm.run_harmonization(
        public_exports_root=pub_root,
        out_dir=tmp_path / "harm_c2",
        datasets=["mangalam25"],
    )
    cop_df = con.sql(f"SELECT cop_ml, cop_ap FROM read_parquet('{out_c2}/cop_signals.parquet') ORDER BY sample").fetchnumpy()
    com_df = con.sql(f"SELECT com_ml, com_ap FROM read_parquet('{out_c2}/com_signals.parquet') ORDER BY sample").fetchnumpy()
    con.close()
    assert len(cop_df["cop_ap"]) == len(com_df["com_ap"])
    assert abs(float(np.mean(cop_df["cop_ap"]))) < 1e-2
    assert abs(float(np.mean(cop_df["cop_ml"]))) < 1e-2
    # Zero-lag correlation must beat +/- 1 sample lag
    c0 = float(np.corrcoef(cop_df["cop_ap"], com_df["com_ap"])[0, 1])
    cp1 = float(np.corrcoef(cop_df["cop_ap"][1:], com_df["com_ap"][:-1])[0, 1])
    cm1 = float(np.corrcoef(cop_df["cop_ap"][:-1], com_df["com_ap"][1:])[0, 1])
    assert c0 > 0.99 and c0 >= cp1 and c0 >= cm1

    # --- C-9: Missing height unit must raise ValueError rather than assuming meters ---
    pub_bad_h = tmp_path / "pub_bad_h"
    con2 = duckdb.connect()
    con2.execute("CREATE TABLE bh_s AS SELECT 's1' AS subject, 175.0 AS height")
    _write_synthetic_public_export(
        pub_bad_h,
        "wang20",
        {"subjects": "bh_s"},
        con2,
        resource_meta={"subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con2, "bh_s", {"subject": {"description": "s"}, "height": {"description": "h"}})}},
    )
    man_bh = json.loads((pub_bad_h / "wang20" / "metadata.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="explicit recognized length unit"):
        harm._load_subjects_for_dataset(con2, "wang20", pub_bad_h / "wang20", man_bh, {})
    con2.close()


def test_v110_lag_guard_unsync_com_vision_and_schema_12(tmp_path: Path) -> None:
    """Synthetic CI regression test for D-3 lag guard, D-4 unsynchronized CoM, D-12 vision, H-1/H-3/H-4."""
    import math

    import numpy as np
    import pyarrow as pa

    from ihds_balance import harmonization as harm

    # D-12: _norm_vision distinguishes moving VR and rejects silent fallback on unrecognized explicit values
    assert harm._norm_vision("streepey21", {"vision": "vr_translating_0_1hz"}) == "vr_moving"
    assert harm._norm_vision("streepey21", {"vision": "vr_static"}) == "open"
    assert harm._norm_vision("wang20", {"vision": "strobe_goggles"}) == "unknown"
    assert harm._norm_vision("wang20", {}) == "open"

    # H-1: unhandled confirmed overlap pair raises ValueError
    fake_root = tmp_path / "fake_repo"
    (fake_root / "catalog").mkdir(parents=True)
    (fake_root / "catalog" / "participant_overlap.json").write_text(
        json.dumps({"confirmed_overlaps": [{"pair_id": "new_unhandled_pair", "subject_pairs": []}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unhandled confirmed participant overlap"):
        harm._load_overlap_maps(fake_root)

    # H-3: unsupported mass / age unit raises ValueError
    con_u = duckdb.connect()
    pub_u = tmp_path / "pub_u"
    con_u.execute("CREATE TABLE bu_s AS SELECT 's1' AS subject, 1.75 AS height, 150.0 AS mass, 30.0 AS age")
    _write_synthetic_public_export(
        pub_u,
        "wang20",
        {"subjects": "bu_s"},
        con_u,
        resource_meta={
            "subjects": {
                "primary_key": ["subject"],
                "columns": ihds.column_dictionary(
                    con_u,
                    "bu_s",
                    {
                        "subject": {"description": "s"},
                        "height": {"description": "h", "unit": "m"},
                        "mass": {"description": "m", "unit": "lb"},
                        "age": {"description": "a", "unit": "a"},
                    },
                ),
            }
        },
    )
    man_u = json.loads((pub_u / "wang20" / "metadata.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="unsupported mass unit"):
        harm._load_subjects_for_dataset(con_u, "wang20", pub_u / "wang20", man_u, {})
    con_u.close()

    # D-3 generic lag guard + D-4 unsynchronized CoM + H-4 schema_version == 1.2
    pub_root = tmp_path / "pub_v110"
    con = duckdb.connect()
    t_cop = 0.001 + np.arange(25_000, dtype=np.float64) * 0.001  # 25 s @ 1000 Hz
    t_com = 0.010 + np.arange(2_500, dtype=np.float64) * 0.010  # 25 s @ 100 Hz
    # Multi-frequency signal so a +1.2 s shift destroys zero-lag r while peak lag r > 0.99
    def sig(t: np.ndarray) -> np.ndarray:
        return 0.012 * np.sin(2.0 * math.pi * 0.35 * t) + 0.008 * np.cos(2.0 * math.pi * 0.85 * t)
    con.execute("CREATE TABLE m_s AS SELECT 'p01' AS subject, 25.0 AS age, 'F' AS sex, 1.70 AS height, 65.0 AS mass")
    con.execute(
        "CREATE TABLE m_t AS "
        "SELECT 'p01_ok' AS trial, 'p01' AS subject, 'rigid' AS surface, 'none' AS task, TRUE AS qc_cop_valid, TRUE AS qc_com_valid, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons "
        "UNION ALL "
        "SELECT 'p01_shift' AS trial, 'p01' AS subject, 'rigid' AS surface, 'none' AS task, TRUE AS qc_cop_valid, TRUE AS qc_com_valid, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons"
    )
    con.register(
        "m_cop",
        pa.table(
            {
                "trial": ["p01_ok"] * len(t_cop) + ["p01_shift"] * len(t_cop),
                "time": np.concatenate([t_cop, t_cop]),
                "cop_x": np.concatenate([0.5 * sig(t_cop), 0.5 * sig(t_cop)]),
                "cop_y": np.concatenate([sig(t_cop), sig(t_cop)]),
            }
        ),
    )
    con.register(
        "m_com",
        pa.table(
            {
                "trial": ["p01_ok"] * len(t_com) + ["p01_shift"] * len(t_com),
                "time": np.concatenate([t_com, t_com]),
                "com_x": np.concatenate([0.5 * sig(t_com), 0.5 * sig(t_com + 1.2)]),
                "com_y": np.concatenate([sig(t_com), sig(t_com + 1.2)]),
                "com_z": np.full(2 * len(t_com), 0.95),
            }
        ),
    )
    _write_synthetic_public_export(
        pub_root,
        "mangalam25",
        {"subjects": "m_s", "trials": "m_t", "cop": "m_cop", "com": "m_com"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "m_s", {"subject": {"description": "s"}, "age": {"description": "a", "unit": "a"}, "sex": {"description": "s"}, "height": {"description": "h", "unit": "m"}, "mass": {"description": "m", "unit": "kg"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "m_t", {"trial": {"description": "t"}, "subject": {"description": "s"}, "surface": {"description": "sf"}, "task": {"description": "tk"}, "qc_cop_valid": {"description": "v"}, "qc_com_valid": {"description": "v"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "cop": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m_cop", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "cop_x": {"description": "x", "unit": "m"}, "cop_y": {"description": "y", "unit": "m"}})},
            "com": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "m_com", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "com_x": {"description": "x", "unit": "m"}, "com_y": {"description": "y", "unit": "m"}, "com_z": {"description": "z", "unit": "m"}})},
        },
    )

    # D-4 synthetic engel25 with -0.32 s CoM lag: retains has_com=True, publishes cop_com_lag_s, uses caron_1997
    t_e = np.arange(1_250, dtype=np.float64) * 0.02  # 25 s @ 50 Hz
    con.execute("CREATE TABLE e_s AS SELECT 'E01' AS subject, 'HC' AS group, 65.0 AS age, 'M' AS sex, 175.0 AS height, 75.0 AS mass")
    con.execute("CREATE TABLE e_t AS SELECT 'E01_t1' AS trial, 'E01' AS subject, TRUE AS has_com, TRUE AS qc_recommended_include, []::VARCHAR[] AS qc_reasons")
    con.register("e_cop", pa.table({"trial": ["E01_t1"] * len(t_e), "time": t_e, "cop_ml": 100.0 * 0.5 * sig(t_e), "cop_ap": 100.0 * sig(t_e)}))
    # engel25 com_ap has net_sign=-1 in harmonization_map.json; lag CoM behind COP by 0.32 s -> sig(t - 0.32)
    con.register(
        "e_com",
        pa.table(
            {
                "trial": ["E01_t1"] * len(t_e),
                "time": t_e,
                "com_ml": 0.5 * sig(t_e - 0.32),
                "com_ap": -sig(t_e - 0.32),
                "com_si": np.full(len(t_e), 0.95),
            }
        ),
    )
    _write_synthetic_public_export(
        pub_root,
        "engel25",
        {"subjects": "e_s", "trials": "e_t", "cop": "e_cop", "com": "e_com"},
        con,
        resource_meta={
            "subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "e_s", {"subject": {"description": "s"}, "group": {"description": "g"}, "age": {"description": "a", "unit": "a"}, "sex": {"description": "s"}, "height": {"description": "h", "unit": "cm"}, "mass": {"description": "m", "unit": "kg"}})},
            "trials": {"primary_key": ["trial"], "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}], "columns": ihds.column_dictionary(con, "e_t", {"trial": {"description": "t"}, "subject": {"description": "s"}, "has_com": {"description": "hc"}, "qc_recommended_include": {"description": "i"}, "qc_reasons": {"description": "r"}})},
            "cop": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "e_cop", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "cop_ml": {"description": "ml", "unit": "cm"}, "cop_ap": {"description": "ap", "unit": "cm"}})},
            "com": {"primary_key": ["trial", "time"], "columns": ihds.column_dictionary(con, "e_com", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "com_ml": {"description": "ml", "unit": "m"}, "com_ap": {"description": "ap", "unit": "m"}, "com_si": {"description": "si", "unit": "m"}})},
        },
    )

    out_dir, summary = harm.run_harmonization(
        public_exports_root=pub_root,
        out_dir=tmp_path / "harm_v110",
        datasets=["mangalam25", "engel25"],
    )
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["schema_version"] == "1.2"
    assert summary["physics_summary"]["mangalam25"]["skip_reasons"].get("cop_com_clock_lag_mismatch") == 1

    recs = {
        r[0]: r[1:]
        for r in con.sql(
            f"SELECT record_id, has_com, cogv_method, cop_com_lag_s FROM read_parquet('{out_dir}/records.parquet')"
        ).fetchall()
    }
    con.close()
    assert recs["mangalam25__p01_ok"][0] is True
    assert recs["mangalam25__p01_ok"][1] == "kinematic_com_projection"
    assert abs(recs["mangalam25__p01_ok"][2]) <= 0.02
    # Shifted trial had CoM dropped by generic lag guard and fell back to caron_1997
    assert recs["mangalam25__p01_shift"] == (False, "caron_1997", None)
    # Unsynchronized engel25 kept has_com=True, published -0.32 s lag, and used caron_1997 for cogv
    assert recs["engel25__E01_t1"][0] is True
    assert recs["engel25__E01_t1"][1] == "caron_1997"
    assert abs(recs["engel25__E01_t1"][2] - (-0.32)) <= 0.02



