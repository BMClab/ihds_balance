"""Unit and integration tests for Phase Z1a local Option-A public exporter & privacy scanner."""

from __future__ import annotations

import json
import os
from pathlib import Path

import duckdb
import pytest

from ihds_balance import integration as ihds
from ihds_balance.public_export import (
    _redact_string,
    export_dataset_public,
    load_privacy_policy,
    scan_public_export,
)

REPO = Path(__file__).resolve().parents[1]
PUBLIC_EXPORTS_DIR = REPO / "data" / "public_exports"
REQUIRE_ALL_RELEASES = os.environ.get("IHDS_REQUIRE_ALL_RELEASES", "").lower() in {"1", "true", "yes"}


def test_public_export_synthetic_drop_coarsen_opaque_and_scanner(tmp_path):
    """Verify drop, coarsen_int_years, opaque_id, redact_opaque_id, metadata sanitization, and negative scanner checks."""
    con = duckdb.connect()
    con.execute("CREATE TABLE subjects (subject VARCHAR, recording_date VARCHAR, age DOUBLE)")
    con.execute("INSERT INTO subjects VALUES ('XX', '2022-02-28', 25.7), ('YY', '2022-03-04', 31.2), ('Pilot', NULL, 29.0)")
    con.execute(
        "CREATE TABLE trials (trial VARCHAR, subject VARCHAR, stabilometer_file VARCHAR, emg_file VARCHAR, "
        "emg_recorded_at VARCHAR, qc_recommended_include BOOLEAN, qc_reasons VARCHAR[])"
    )
    con.execute(
        "INSERT INTO trials VALUES "
        "('XX_T01', 'XX', 'XX_stab.txt', 'XX_Trial_1.txt', '2022-02-28T09:59:14', TRUE, []), "
        "('YY_T01', 'YY', 'YY_stab.txt', 'YY_Trial_1.txt', '2022-03-04T11:56:28', TRUE, [])"
    )
    con.execute("CREATE TABLE signals (trial VARCHAR, time DOUBLE, angle DOUBLE)")
    con.execute("INSERT INTO signals VALUES ('YY_T01', 0.0, 2.0), ('XX_T01', 0.0, 1.0)")
    con.execute("CREATE TABLE emg (trial VARCHAR, sample BIGINT, emg_ta DOUBLE)")
    con.execute("INSERT INTO emg VALUES ('YY_T01', 1, 0.3), ('XX_T01', 0, 0.1), ('YY_T01', 0, 0.2)")
    con.execute("CREATE TABLE sources (file VARCHAR, role VARCHAR, bytes BIGINT, sha256 VARCHAR)")
    con.execute("INSERT INTO sources VALUES ('YY_Trial_1.txt', 'emg', 10, '1111'), ('XX_Trial_1.txt', 'emg', 10, '0000')")

    int_root = tmp_path / "integrated"
    src_dir = int_root / "oreilly25"
    src_dir.mkdir(parents=True)
    ws = {
        "subjects": ihds.write_parquet(con, "subjects", src_dir / "subjects.parquet"),
        "trials": ihds.write_parquet(con, "trials", src_dir / "trials.parquet"),
        "signals": ihds.write_parquet(con, "signals", src_dir / "signals.parquet"),
        "emg": ihds.write_parquet(con, "emg", src_dir / "emg.parquet"),
        "sources": ihds.write_parquet(con, "sources", src_dir / "sources.parquet"),
    }
    o25_src = ihds.manifest_source_block("oreilly25")
    ihds.write_manifest(
        src_dir,
        ws,
        dataset="oreilly25",
        stage="integration",
        producer="ihds_balance notebooks/oreilly25_integration.py",
        source=o25_src,
        coordinate_system={"convention": "Stabilometer pitch angle (XX/YY test note)", "axes": {"angle": "pitch"}},
        resource_meta={
            "subjects": {
                "primary_key": ["subject"],
                "columns": ihds.column_dictionary(
                    con, "subjects", {"subject": {"description": "XX/YY id"}, "recording_date": {"description": "d"}, "age": {"description": "a", "unit": "a"}}
                ),
            },
            "trials": {
                "primary_key": ["trial"],
                "foreign_keys": [{"columns": ["subject"], "ref_table": "subjects", "ref_columns": ["subject"]}],
                "columns": ihds.column_dictionary(
                    con,
                    "trials",
                    {
                        "trial": {"description": "t"},
                        "subject": {"description": "s"},
                        "stabilometer_file": {"description": "sf"},
                        "emg_file": {"description": "ef"},
                        "emg_recorded_at": {"description": "ts"},
                        "qc_recommended_include": {"description": "inc"},
                        "qc_reasons": {"description": "r"},
                    },
                ),
            },
            "signals": {
                "primary_key": ["trial", "time"],
                "foreign_keys": [{"columns": ["trial"], "ref_table": "trials", "ref_columns": ["trial"]}],
                "columns": ihds.column_dictionary(con, "signals", {"trial": {"description": "t"}, "time": {"description": "s", "unit": "s"}, "angle": {"description": "ang", "unit": "deg"}}),
            },
            "emg": {
                "primary_key": ["trial", "sample"],
                "foreign_keys": [{"columns": ["trial"], "ref_table": "trials", "ref_columns": ["trial"]}],
                "columns": ihds.column_dictionary(con, "emg", {"trial": {"description": "t"}, "sample": {"description": "n", "unit": "1"}, "emg_ta": {"description": "ta", "unit": "uV"}}),
            },
            "sources": {
                "primary_key": ["file"],
                "columns": ihds.column_dictionary(
                    con, "sources", {"file": {"description": "f"}, "role": {"description": "r"}, "bytes": {"description": "b", "unit": "By"}, "sha256": {"description": "h"}}
                ),
            },
        },
        extra={"references": {"data": f"https://doi.org/{o25_src['doi_data']}"}},
    )

    pub_root = tmp_path / "public_exports"
    dst, checks = export_dataset_public("oreilly25", integrated_root=int_root, out_root=pub_root, link_unchanged=False)
    assert all(c.ok for c in checks)
    assert (dst / "oreilly25__subjects.parquet").is_file()
    assert (dst / "README.md").is_file()

    # REL-04: verify rewritten Parquet tables are physically sorted by declared primary_key
    emg_rows = con.sql(f"SELECT trial, sample FROM read_parquet('{dst}/oreilly25__emg.parquet')").fetchall()
    assert emg_rows == [("oreilly25_s01_T01", 0), ("oreilly25_s02_T01", 0), ("oreilly25_s02_T01", 1)]

    # REL-01: exporter provenance recorded
    pub_meta = json.loads((dst / "metadata.json").read_text(encoding="utf-8"))
    prov = pub_meta["public_export_provenance"]
    assert "exporter_sha256" in prov and len(prov["exporter_sha256"]) == 64
    assert "exporter_git_commit" in prov

    subjs = [r[0] for r in con.sql(f"SELECT subject FROM read_parquet('{dst}/oreilly25__subjects.parquet') ORDER BY 1").fetchall()]
    assert subjs == ["Pilot", "oreilly25_s01", "oreilly25_s02"]
    srcs = [r[0] for r in con.sql(f"SELECT file FROM read_parquet('{dst}/oreilly25__sources.parquet') ORDER BY 1").fetchall()]
    assert srcs == ["oreilly25_s01_Trial_1.txt", "oreilly25_s02_Trial_1.txt"]

    # Negative scanner check: injecting a leaked code in README.md must fail scan_public_export
    (dst / "README.md").write_text("Leaked subject XX here\n", encoding="utf-8")
    neg = [c for c in scan_public_export(dst, "oreilly25") if not c.ok]
    assert any("metadata.json & README.md" in c.name for c in neg)

    # H-4: injecting a wall-clock date into README.md must also fail scan_public_export
    (dst / "README.md").write_text("Recorded on 2022-02-28\n", encoding="utf-8")
    neg_date = [c for c in scan_public_export(dst, "oreilly25") if not c.ok]
    assert any("date:README.md" in str(c.observed) for c in neg_date)


def test_mac_redaction_adjacent_and_filename():
    """H-1: adjacent MAC addresses and underscore-separated MAC filenames are fully redacted."""
    assert _redact_string("AA:BB:CC:DD:EE:FF,11:22:33:44:55:66", dataset="x", opaque_maps={}) == "[redacted-mac],[redacted-mac]"
    assert _redact_string("AA_BB_CC_DD_EE_FF.txt", dataset="x", opaque_maps={}) == "[redacted-mac].txt"
    assert _redact_string("dev=aa-bb-cc-dd-ee-ff;aa:bb:cc:dd:ee:ff", dataset="x", opaque_maps={}) == "dev=[redacted-mac];[redacted-mac]"


def test_privacy_policy_validation_rejects_bad_actions_duplicates_and_unmatched_rules(tmp_path):
    """H-3: load_privacy_policy validates schema/actions/duplicates; export rejects unmatched modifying rules."""
    bad_action = tmp_path / "bad_action.json"
    bad_action.write_text(
        json.dumps({"rules": [{"dataset": "santos16", "resource": "subjects", "column": "age", "action": "drp"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown action"):
        load_privacy_policy(bad_action)

    dup_rule = tmp_path / "dup_rule.json"
    dup_rule.write_text(
        json.dumps(
            {
                "rules": [
                    {"dataset": "santos16", "resource": "subjects", "column": "age", "action": "drop"},
                    {"dataset": "santos16", "resource": "subjects", "column": "age", "action": "coarsen_int_years"},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate privacy policy rule"):
        load_privacy_policy(dup_rule)

    # Unmatched modifying rule on an existing minimal synthetic release must raise ValueError
    con = duckdb.connect()
    con.execute("CREATE TABLE subjects (subject VARCHAR, age DOUBLE)")
    con.execute("INSERT INTO subjects VALUES ('S1', 30.0)")
    int_root = tmp_path / "integrated"
    src_dir = int_root / "santos16"
    src_dir.mkdir(parents=True)
    ws = {"subjects": ihds.write_parquet(con, "subjects", src_dir / "subjects.parquet")}
    s16_src = ihds.manifest_source_block("santos16")
    ihds.write_manifest(
        src_dir,
        ws,
        dataset="santos16",
        stage="integration",
        producer="test",
        source=s16_src,
        resource_meta={"subjects": {"primary_key": ["subject"], "columns": ihds.column_dictionary(con, "subjects", {"subject": {"description": "s"}, "age": {"description": "a", "unit": "a"}})}},
    )
    unmatched = tmp_path / "unmatched.json"
    unmatched.write_text(
        json.dumps({"rules": [{"dataset": "santos16", "resource": "subjects", "column": "nonexistent_col", "action": "drop"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing column"):
        export_dataset_public("santos16", integrated_root=int_root, out_root=tmp_path / "out", policy_path=unmatched)


def test_scanner_catches_date_column_varchar_age_and_path_traversal(tmp_path):
    """H-4 & H-9: scanner flags DATE/TIMESTAMP columns, VARCHAR ages > 89, and path traversal."""
    con = duckdb.connect()
    con.execute("CREATE TABLE subjects (subject VARCHAR, age_raw VARCHAR, visit_date DATE)")
    con.execute("INSERT INTO subjects VALUES ('S1', '92', DATE '2022-05-01')")
    exp_dir = tmp_path / "pub"
    exp_dir.mkdir()
    w = ihds.write_parquet(con, "subjects", exp_dir / "santos16__subjects.parquet")
    manifest = {
        "dataset": "santos16",
        "release_tier": "public_export",
        "resources": {"subjects": {"path": "santos16__subjects.parquet", "rows": w.rows}},
    }
    (exp_dir / "metadata.json").write_text(json.dumps(manifest), encoding="utf-8")
    (exp_dir / "README.md").write_text("# clean readme\n", encoding="utf-8")

    empty_policy = tmp_path / "empty_policy.json"
    empty_policy.write_text(json.dumps({"rules": []}), encoding="utf-8")
    checks = scan_public_export(exp_dir, "santos16", policy_path=empty_policy)
    by_name = {c.name: c for c in checks}
    assert not by_name["privacy scan: 0 numeric ages > 89"].ok
    assert not by_name["privacy scan: 0 PII/date/MAC/code patterns in Parquet tables"].ok
    assert "temporal_type:" in str(by_name["privacy scan: 0 PII/date/MAC/code patterns in Parquet tables"].observed)

    # H-9: path traversal in manifest resource path must raise ValueError
    manifest["resources"]["subjects"]["path"] = "../outside.parquet"
    (exp_dir / "metadata.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe manifest resource path"):
        scan_public_export(exp_dir, "santos16", policy_path=empty_policy)


def test_no_hardcoded_oreilly25_subject_literals_in_source_and_tests():
    """PRIV-02: ensure public source/notebook/test/doc files do not embed literal private short subject codes."""
    import re as _re

    # 1. Offline check: no tracked code/test file defines a hardcoded 3-code 2-letter regex alternation
    literal_alt_pat = _re.compile(r"\(\?:[A-Z]{2}\|[A-Z]{2}\|[A-Z]{2}\)")
    for rel in (
        "src/ihds_balance/public_export.py",
        "notebooks/oreilly25_integration.py",
        "tests/test_public_export.py",
        "tests/test_releases.py",
    ):
        text = (REPO / rel).read_text(encoding="utf-8")
        assert literal_alt_pat.search(text) is None, f"Found literal 2-letter code alternation in {rel}"

    # 2. Runtime-derived check when local private integrated oreilly25 is present
    priv_subj = REPO / "data" / "integrated" / "oreilly25" / "subjects.parquet"
    if priv_subj.is_file():
        con = duckdb.connect()
        codes = [
            str(r[0]).strip()
            for r in con.sql(f"SELECT DISTINCT subject FROM read_parquet('{priv_subj}') ORDER BY 1").fetchall()
            if r[0] is not None and _re.fullmatch(r"[A-Z]{2}", str(r[0]).strip())
        ]
        assert codes, "Expected 2-letter private subject codes in local data/integrated/oreilly25/subjects.parquet"
        code_pat = _re.compile(r"(?<![\[A-Za-z0-9])(?:" + "|".join(_re.escape(c) for c in codes) + r")(?![\]A-Za-z0-9])")
        scan_roots = ("src", "tests", "notebooks", "examples", "catalog", "docs", "scripts", "benchmarks")
        for root_name in scan_roots:
            base = REPO / root_name
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*")):
                if not p.is_file():
                    continue
                rel_p = p.relative_to(REPO).as_posix()
                if (
                    rel_p.startswith("docs/audits/")
                    or "__marimo__" in p.parts
                    or "__pycache__" in p.parts
                    or p.suffix.lower() not in {".py", ".json", ".md", ".bib", ".toml", ".yml", ".yaml", ".csv"}
                ):
                    continue
                content = p.read_text(encoding="utf-8", errors="ignore")
                assert code_pat.search(content) is None, f"Private oreilly25 code leaked in tracked file {rel_p}"
        readme_text = (REPO / "README.md").read_text(encoding="utf-8")
        assert code_pat.search(readme_text) is None, "Private oreilly25 code leaked in README.md"


@pytest.mark.slow
def test_materialized_public_exports_all_26_valid_and_clean():
    """When data/public_exports/ is materialized, verify all 26 pass public_export profile + full privacy scan."""
    if not PUBLIC_EXPORTS_DIR.is_dir():
        if REQUIRE_ALL_RELEASES:
            pytest.fail("IHDS_REQUIRE_ALL_RELEASES is set but data/public_exports is missing")
        pytest.skip("data/public_exports not materialized locally")

    cat = json.loads((REPO / "catalog" / "datasets.json").read_text(encoding="utf-8"))
    included = [str(d["id"]) for d in cat["datasets"] if d["status"] == "included"]
    checked = 0
    for ds in included:
        pdir = PUBLIC_EXPORTS_DIR / ds
        if not (pdir / "metadata.json").is_file():
            if REQUIRE_ALL_RELEASES:
                pytest.fail(f"Missing public export for {ds}")
            continue
        checked += 1
        checks = ihds.validate_release(pdir, strict=True, profile="public_export", expected_dataset=ds, check_canonical_source=True)
        checks += scan_public_export(pdir, ds)
        failed = [(c.name, c.expected, c.observed) for c in checks if not c.ok]
        assert not failed, f"Public export {ds} failed: {failed}"
    if checked == 0:
        pytest.skip("data/public_exports holds no dataset exports (only staging folders)")


def test_claude_c6_privacy_scanner_widened_patterns(tmp_path: Path):
    """C-6: Catch compact/dotted dates, Cisco/unseparated MACs, age_years/age strings >89, and leaked dates in oslo trial."""
    from ihds_balance import public_export as pe

    def _run_scan(ds: str, sql: str, extra_cols: dict[str, dict[str, str]]) -> dict[str, bool]:
        d = tmp_path / f"scan_{ds}_{abs(hash(sql)) % 100000}"
        d.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect()
        con.execute(f"CREATE TABLE t AS {sql}")
        written = ihds.write_parquet(con, "t", d / f"{ds}__trials.parquet")
        ihds.write_manifest(
            d,
            {"trials": written},
            dataset=ds,
            stage="public_export",
            producer="test",
            source={"repository": "test", "license_spdx": "CC0-1.0"},
            resource_meta={"trials": {"primary_key": ["trial"], "columns": ihds.column_dictionary(con, "t", extra_cols)}},
            auto_catalog=False,
        )
        con.close()
        return {c.name: c.ok for c in pe.scan_public_export(d, ds)}

    # 1. Compact YYYYMMDD date & dotted DD.MM.YYYY date
    res_compact = _run_scan("santos16", "SELECT 't1' AS trial, '20190105' AS note", {"trial": {"description": "t"}, "note": {"description": "n"}})
    assert res_compact["privacy scan: 0 PII/date/MAC/code patterns in Parquet tables"] is False
    res_dotted = _run_scan("santos16", "SELECT 't1' AS trial, '05.01.2019' AS note", {"trial": {"description": "t"}, "note": {"description": "n"}})
    assert res_dotted["privacy scan: 0 PII/date/MAC/code patterns in Parquet tables"] is False

    # 2. Cisco dotted MAC and unseparated 12-hex MAC
    res_cisco = _run_scan("santos16", "SELECT 't1' AS trial, 'a1b2.c3d4.e5f6' AS dev", {"trial": {"description": "t"}, "dev": {"description": "d"}})
    assert res_cisco["privacy scan: 0 PII/date/MAC/code patterns in Parquet tables"] is False
    res_unsep = _run_scan("santos16", "SELECT 't1' AS trial, 'A1B2C3D4E5F6' AS dev", {"trial": {"description": "t"}, "dev": {"description": "d"}})
    assert res_unsep["privacy scan: 0 PII/date/MAC/code patterns in Parquet tables"] is False

    # 3. age_years numeric > 89 and string age range "90-94" / "90+"
    res_age_num = _run_scan("santos16", "SELECT 't1' AS trial, 92.0 AS age_years", {"trial": {"description": "t"}, "age_years": {"description": "a", "unit": "a"}})
    assert res_age_num["privacy scan: 0 numeric ages > 89"] is False
    res_age_str = _run_scan("santos16", "SELECT 't1' AS trial, '90-94' AS age_at_test", {"trial": {"description": "t"}, "age_at_test": {"description": "a"}})
    assert res_age_str["privacy scan: 0 numeric ages > 89"] is False

    # 4. Oslo trial allows nm2015_11_06 but catches real date 2022-05-14
    res_oslo_ok = _run_scan("oslo_standstill26", "SELECT 'nm2015_11_06' AS trial", {"trial": {"description": "t"}})
    assert res_oslo_ok["privacy scan: 0 PII/date/MAC/code patterns in Parquet tables"] is True
    res_oslo_bad = _run_scan("oslo_standstill26", "SELECT '2022-05-14' AS trial", {"trial": {"description": "t"}})
    assert res_oslo_bad["privacy scan: 0 PII/date/MAC/code patterns in Parquet tables"] is False

