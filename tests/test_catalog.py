"""Repository-level gates: canonical dataset catalog, license policy, bibliography, coverage metadata, and benchmark smoke checks."""

from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import pytest

from ihds_balance import integration as ihds

REPO = Path(__file__).resolve().parents[1]
CATALOG_PATH = REPO / "catalog" / "datasets.json"
OVERLAP_PATH = REPO / "catalog" / "participant_overlap.json"
BIB_PATH = REPO / "references.bib"
README_PATH = REPO / "README.md"
PRIVACY_PATH = REPO / "docs" / "privacy_review.md"
NOTEBOOKS_DIR = REPO / "notebooks"
INTEGRATED_DIR = REPO / "data" / "integrated"


def _load_catalog() -> dict[str, object]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def test_catalog_license_and_policy_gates():
    cat = _load_catalog()
    allowed = set(cat["allowed_permissive_licenses"])  # type: ignore[arg-type]
    assert allowed == {"CC0-1.0", "CC-BY-4.0", "ODC-BY-1.0"}
    assert cat.get("year_definition"), "catalog must define year_definition"

    allowed_pl = set(cat["allowed_processing_levels"])  # type: ignore[arg-type]
    assert allowed_pl >= {
        "sensor_raw",
        "uncalibrated_voltage",
        "filtered",
        "gap_filled",
        "resampled",
        "aligned",
        "plantar_pressure_grid",
        "derived_trajectory",
        "derived_events",
        "derived_inverse_dynamics",
        "summary_only",
    }

    datasets = cat["datasets"]  # type: ignore[assignment]
    ids = [d["id"] for d in datasets]
    assert len(ids) == len(set(ids)), "duplicate dataset IDs in catalog"

    included = [d for d in datasets if d["status"] == "included"]
    excluded = [d for d in datasets if d["status"] == "excluded"]
    assert len(included) == 26

    for d in datasets:
        assert d["processing_level"], f"{d['id']} missing processing_level"
        unknown_pl = set(d["processing_level"]) - allowed_pl
        assert not unknown_pl, f"{d['id']} has disallowed processing_level values: {unknown_pl}"
        by_mod = d.get("processing_level_by_modality", {})
        if d["status"] == "included" and len(d["processing_level"]) > 1:
            assert by_mod, f"META-01: multi-level dataset {d['id']} must declare processing_level_by_modality"
        for mod, mod_levels in by_mod.items():
            bad = set(mod_levels) - allowed_pl
            assert not bad, f"{d['id']}.{mod} has disallowed processing_level values: {bad}"
        # META-01: when materialized locally, processing_level_by_modality keys must match actual Parquet resources
        if d["status"] == "included" and by_mod:
            mpath = INTEGRATED_DIR / d["id"] / "metadata.json"
            if mpath.is_file():
                res_names = set(json.loads(mpath.read_text(encoding="utf-8"))["resources"].keys())
                unknown_res = set(by_mod.keys()) - res_names
                assert not unknown_res, f"META-01: {d['id']} processing_level_by_modality has unknown resources {unknown_res}"

    for d in included:
        assert ihds.is_snake_case(d["id"])
        assert d["license_permissive"] is True, f"{d['id']} is included but not marked permissive"
        assert d["license_spdx"] in allowed, f"{d['id']} license {d['license_spdx']!r} not in allowed permissive set"
        assert "NC" not in d["license_spdx"] and "ND" not in d["license_spdx"]
        assert d["doi_data"], f"{d['id']} missing doi_data"
        assert d["exclusion_reason"] is None

    for d in excluded:
        assert d["notebook"] is None, f"excluded dataset {d['id']} must not have a notebook"
        assert d["exclusion_reason"], f"excluded dataset {d['id']} must document exclusion_reason"
        assert not (NOTEBOOKS_DIR / f"{d['id']}_integration.py").exists()
        assert not (INTEGRATED_DIR / d["id"]).exists()

    # OSL-3: oslo_standstill26 umbrella concept DOI and 7 child editions recorded
    oslo = next(d for d in included if d["id"] == "oslo_standstill26")
    assert oslo["doi_data_concept"] == "10.5281/zenodo.21827101"
    assert len(oslo["editions"]) == 7


def test_catalog_notebooks_source_dirs_and_bibtex_in_sync():
    """BIB-1 & CAT-1: parser-based BibTeX verification + SOURCE_FOLDER vs local_source_dir sync."""
    cat = _load_catalog()
    datasets = cat["datasets"]  # type: ignore[assignment]
    included = [d for d in datasets if d["status"] == "included"]

    # Every included dataset has its integration notebook, and no stray integration notebooks exist.
    expected_nbs = {Path(d["notebook"]).name for d in included}
    actual_nbs = {p.name for p in NOTEBOOKS_DIR.glob("*_integration.py")}
    assert actual_nbs == expected_nbs

    # CAT-1: each notebook's SOURCE_FOLDER must match catalog local_source_dir prefix.
    for d in included:
        nb_text = (REPO / d["notebook"]).read_text(encoding="utf-8")
        m = re.search(r'SOURCE_FOLDER\s*=\s*"([^"]+)"', nb_text)
        assert m, f"{d['notebook']} missing SOURCE_FOLDER constant"
        sf = m.group(1)
        lsd = d["local_source_dir"]
        assert lsd and lsd.startswith(f"{sf}/") or lsd == sf, (
            f"{d['id']}: catalog local_source_dir={lsd!r} does not match notebook SOURCE_FOLDER={sf!r}"
        )

    # BIB-1: no duplicate keys, full key-set sync, every catalog doi_data & doi_article covered, README count synced.
    bib_text = BIB_PATH.read_text(encoding="utf-8")
    raw_keys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text)
    assert len(raw_keys) == len(set(raw_keys)), "duplicate BibTeX keys in references.bib"

    bib_entries = ihds.parse_bibtex(BIB_PATH)
    assert set(bib_entries.keys()) == set(raw_keys)
    expected_bib_keys = {k for d in included for k in d["bibtex_keys"]}
    assert expected_bib_keys == set(bib_entries.keys())

    all_bib_dois = {e.get("doi", "").strip().lower() for e in bib_entries.values() if e.get("doi")}
    for d in included:
        assert d["doi_data"].lower() in all_bib_dois, f"{d['id']} doi_data {d['doi_data']} missing from references.bib"
        if d["doi_article"]:
            assert d["doi_article"].lower() in all_bib_dois, (
                f"{d['id']} doi_article {d['doi_article']} missing from references.bib"
            )

    readme_text = README_PATH.read_text(encoding="utf-8")
    assert f"{len(bib_entries)} entries" in readme_text or f"{len(bib_entries)} CrossRef" in readme_text


def test_catalog_caveats_reference_real_trial_ids():
    """QC-1: trial IDs cited in catalog known_qc_caveats must exist in materialized trials.parquet."""
    cat = _load_catalog()
    by_id = {d["id"]: d for d in cat["datasets"] if d["status"] == "included"}  # type: ignore[index]

    # Guard against regression of previously misnamed trial IDs (BOA-2)
    boari_caveats = " ".join(by_id["boari21"]["known_qc_caveats"])
    assert "PDPDS11ONFO2" not in boari_caveats
    assert "PDPDS11ONFO3" not in boari_caveats

    expected_cited_trials = {
        "santos16": ["BDS00973", "BDS00974"],
        "santos17": ["PDS33CF3", "PDS34OF2", "PDS44OF2"],
        "wang20": ["Subj03_0001"],
        "aprigio21": ["S0006_pre_fatigue", "S0006_post_fatigue", "S0007_pre_fatigue", "S0007_post_fatigue", "S0035_pre_fatigue"],
        "kerkman18": ["FP_S2C1T1", "FP_S11C6T4", "FP_S3C2T1"],
        "boari21": ["PDPDS11_on_us ec_1", "PDPDS11_on_us ec_2"],
        "streepey21": ["S07_WL1", "S18_ECL1"],
        "maudsleybarton23": ["SPPB703_semi_tandem_balance", "SPPB60_tandem_balance"],
        "mangalam25": ["p10_WBNT_01", "p22_NBNT_01", "p38_WBNT_01", "p11_WBWT_02"],
        "copeland26": ["45_TRLGL_V2", "35_MNTRL_V4"],
        "lions16": ["S01A_FREE_STABLE_I8", "S02A_SEARCH_MOBILE_I3", "S07A_SEARCH_MOBILE_I3"],
    }
    con = duckdb.connect()
    checked = 0
    for ds_id, trial_ids in expected_cited_trials.items():
        caveat_blob = " ".join(by_id[ds_id]["known_qc_caveats"])
        for tid in trial_ids:
            assert tid in caveat_blob, f"{ds_id} caveat missing expected trial ID {tid!r}"
        tpath = INTEGRATED_DIR / ds_id / "trials.parquet"
        if not tpath.is_file():
            continue
        checked += 1
        actual_trials = {r[0] for r in con.sql(f"SELECT trial FROM read_parquet('{tpath}')").fetchall()}
        missing = [tid for tid in trial_ids if tid not in actual_trials]
        assert not missing, f"{ds_id} caveat cites nonexistent trial IDs: {missing}"
    if checked == 0:
        pytest.skip("no integrated datasets built locally")


def test_overlap_registry_and_privacy_review_present():
    """OVL-1 & PRIV-1 repository artifact checks."""
    assert OVERLAP_PATH.is_file()
    reg = json.loads(OVERLAP_PATH.read_text(encoding="utf-8"))
    assert reg["confirmed_overlaps"][0]["pair_id"] == "audiffren16_bargiotas21"
    assert reg["confirmed_overlaps"][0]["n_subjects"] == 9
    assert reg["confirmed_overlaps"][0]["n_trials"] == 18
    assert PRIVACY_PATH.is_file()
    priv_text = PRIVACY_PATH.read_text(encoding="utf-8")
    for ds in ("boari21", "santos16", "kerkman18", "oreilly25", "maudsleybarton23", "lau26"):
        assert ds in priv_text


def _load_script(path: Path, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_benchmarks_historical_archive_and_report(tmp_path):
    """BEN-1, BEN-01, BEN-03: historical Dec 2 archive, None-safe report.py, and order-safe interleaved features."""
    import numpy as np

    hist = REPO / "benchmarks" / "results" / "historical" / "2026-12-02-pre-snake-case"
    assert (hist / "santos16_layouts.json").is_file()
    assert (hist / "santos16_workloads.json").is_file()
    assert (hist / "santos17_size_projection.json").is_file()
    report = _load_script(REPO / "benchmarks" / "report.py", "bench_report")
    assert "Trials + signals Parquet (float64)" in report.layouts_table(hist)
    assert "72 of 72 measurements" in report.workloads_tables(hist)

    # BEN-03: non-Linux record with peak_extra_MiB=None renders 'n/a' without TypeError
    fake_dir = tmp_path / "non_linux_res"
    fake_dir.mkdir()
    (fake_dir / "santos16_workloads.json").write_text(
        json.dumps(
            {
                "environment": {"python": "3.14"},
                "cpu_count": 4,
                "records": [
                    {
                        "layout": "two_tables",
                        "reader": "polars",
                        "workload": "load_all",
                        "verified": True,
                        "detail": "ok",
                        "cold_s": 0.5,
                        "warm_median_s": 0.4,
                        "peak_extra_MiB": None,
                        "dataframe_MiB": 100.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rendered = report.workloads_tables(fake_dir)
    assert "0.5 / n/a / 100" in rendered

    # BEN-03: cache_eviction_status renders accurately on Linux vs non-Linux
    (fake_dir / "santos16_workloads.json").write_text(
        json.dumps(
            {
                "environment": {"python": "3.14"},
                "cpu_count": 4,
                "records": [
                    {
                        "layout": "two_tables",
                        "reader": "polars",
                        "workload": "counts",
                        "verified": True,
                        "detail": "ok",
                        "cold_s": 0.01,
                        "warm_median_s": 0.01,
                        "cache_eviction_status": "skipped_non_linux",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rendered_non_linux = report.workloads_tables(fake_dir)
    assert "cache eviction skipped on non-Linux platform" in rendered_non_linux
    assert "files evicted from the page cache" not in rendered_non_linux

    # BEN-01: interleaved/unsorted two-trial fixture yields exact COP speeds in both DuckDB and Polars
    rw = _load_script(REPO / "benchmarks" / "run_workloads.py", "bench_rw_interleaved")
    interleaved_pq = tmp_path / "interleaved_signals.parquet"
    trials_pq = tmp_path / "interleaved_trials.parquet"
    con = duckdb.connect()
    # Trial A: 3 samples at 100 Hz moving dx=1 per step -> path=2, dur=0.03s -> speed=66.666666...
    # Trial B: 3 samples at 100 Hz moving dx=2 per step -> path=4, dur=0.03s -> speed=133.333333...
    # Trial Z: 3 constant samples -> speed=0.0 (tests zero-magnitude verify!)
    con.execute(
        f"""
        COPY (
            SELECT trial, time::DOUBLE AS time, cop_x::DOUBLE AS cop_x, cop_y::DOUBLE AS cop_y
            FROM (VALUES
                ('B', 0.02, 4.0, 0.0), ('A', 0.01, 1.0, 0.0), ('Z', 0.00, 5.0, 5.0),
                ('A', 0.02, 2.0, 0.0), ('B', 0.00, 0.0, 0.0), ('Z', 0.02, 5.0, 5.0),
                ('A', 0.00, 0.0, 0.0), ('B', 0.01, 2.0, 0.0), ('Z', 0.01, 5.0, 5.0)
            ) AS v(trial, time, cop_x, cop_y)
        ) TO '{interleaved_pq}' (FORMAT parquet)
        """
    )
    con.execute(f"COPY (SELECT DISTINCT trial FROM read_parquet('{interleaved_pq}')) TO '{trials_pq}' (FORMAT parquet)")
    old_files = rw.LAYOUT_FILES["two_tables"]
    try:
        rw.LAYOUT_FILES["two_tables"] = [trials_pq, interleaved_pq]
        got_db = rw.run_duckdb("two_tables", "features")
        got_pl = rw.run_polars("two_tables", "features")
    finally:
        rw.LAYOUT_FILES["two_tables"] = old_files
    expected = {"A": 2.0 / 0.03, "B": 4.0 / 0.03, "Z": 0.0}
    for got in (got_db, got_pl):
        ok, detail = rw.verify("features", got, {"features": expected}, "two_tables")
        assert ok, f"Interleaved feature check failed: {got} vs {expected} ({detail})"
        assert np.isclose(got["A"], 2.0 / 0.03)
        assert np.isclose(got["B"], 4.0 / 0.03)
        assert got["Z"] == 0.0

    # P2-06: verify() explicitly rejects NaN (even in non-first position) and Inf
    ok_nan, detail_nan = rw.verify("features", {"A": 2.0 / 0.03, "B": float("nan"), "Z": 0.0}, {"features": expected}, "two_tables")
    assert not ok_nan and "non-finite" in detail_nan
    ok_inf, detail_inf = rw.verify("features", {"A": 2.0 / 0.03, "B": float("inf"), "Z": 0.0}, {"features": expected}, "two_tables")
    assert not ok_inf and "non-finite" in detail_inf


def test_p1_p2_catalog_factual_and_lions16_component_invariants():
    """P1-04, P2-02, P2-04: verify catalog sampling rates, column references, and lions16 S1/S2 component mapping."""
    import fnmatch

    cat = _load_catalog()
    by_id = {d["id"]: d for d in cat["datasets"] if d["status"] == "included"}  # type: ignore[index]

    # P1-04: priplata03 = 60 Hz shoulder marker; laboissiere16 = 100 Hz COP
    p03 = " ".join(by_id["priplata03"]["known_qc_caveats"])
    assert "60 Hz" in p03 and "90 Hz" not in p03 and "right-shoulder" in p03
    l16 = " ".join(by_id["laboissiere16"]["known_qc_caveats"])
    assert "100 Hz" in l16 and "40 Hz" not in l16

    # P2-04: no nonexistent column names cited in caveats; accurate cohort/processing metadata
    all_caveats = " ".join(" ".join(d["known_qc_caveats"]) for d in by_id.values())
    for ghost in ("qc_foot_swap", "qc_grf_status", "balance_clock_offset_s"):
        assert ghost not in all_caveats, f"Nonexistent column {ghost!r} cited in catalog caveats"
    assert "330 trials" in " ".join(by_id["engel25"]["known_qc_caveats"])
    assert "filtered" in by_id["engel25"]["processing_level_by_modality"]["com"]
    assert "filtered" in by_id["engel25"]["processing_level_by_modality"]["kinect"]
    assert "derived_trajectory" in by_id["santos17"]["processing_level"]
    assert "Three duplicate-kinematics" in " ".join(by_id["santos17"]["known_qc_caveats"])

    # P2-02: lions16 S1 = oculomotor (DATA_EYEBRAINN.xls), S2 = postural (pone.0164400.s002/DATA_FRAMIRAL/*.xls)
    comps = {c["component"]: c for c in by_id["lions16"]["component_sources"]}
    assert comps["S1"]["doi"] == "10.1371/journal.pone.0164400.s001"
    assert comps["S1"]["source_match"] == "DATA_EYEBRAINN.xls"
    assert comps["S2"]["doi"] == "10.1371/journal.pone.0164400.s002"
    assert comps["S2"]["source_match"] == "pone.0164400.s002/DATA_FRAMIRAL/*.xls"

    lions_src = INTEGRATED_DIR / "lions16" / "sources.parquet"
    if lions_src.is_file():
        con = duckdb.connect()
        files = [r[0] for r in con.sql(f"SELECT file FROM read_parquet('{lions_src}')").fetchall()]
        s1_hits = [f for f in files if fnmatch.fnmatch(f, comps["S1"]["source_match"])]
        s2_hits = [f for f in files if fnmatch.fnmatch(f, comps["S2"]["source_match"])]
        assert len(s1_hits) == 1
        assert len(s2_hits) == 144
        assert set(s1_hits) | set(s2_hits) == set(files)


def test_benchmarks_smoke_against_current_santos16(tmp_path):
    """Smoke-test benchmarks/run_workloads.py and benchmarks/interop/make_files.py when santos16 is built."""
    santos16_dir = INTEGRATED_DIR / "santos16"
    if not (santos16_dir / "signals.parquet").is_file():
        pytest.skip("data/integrated/santos16 not built locally")

    make_files = _load_script(REPO / "benchmarks" / "interop" / "make_files.py", "bench_make_files")
    run_workloads = _load_script(REPO / "benchmarks" / "run_workloads.py", "bench_run_workloads")

    arr_db = run_workloads.run_duckdb("two_tables", "one_trial")
    arr_pl = run_workloads.run_polars("two_tables", "one_trial")
    assert arr_db.shape == (6000, 9)
    assert (arr_db == arr_pl).all()
    counts = run_workloads.run_duckdb("two_tables", "counts")
    assert sum(counts.values()) == 1930

    make_files.main(tmp_path)
    assert (tmp_path / "signals_float64_v1.parquet").is_file()
    assert (tmp_path / "sample_v1.duckdb").is_file()


def test_h1_registries_qc_reasons_source_semantics_and_harmonization_map():
    """H-1', H-2', H-3', H-7', H-8: validate qc_reasons.json, source_semantics.json, and harmonization_map.json."""
    cat = _load_catalog()
    included_ids = {d["id"] for d in cat["datasets"] if d["status"] == "included"}

    qc_reg = json.loads((REPO / "catalog" / "qc_reasons.json").read_text(encoding="utf-8"))
    assert qc_reg["tags"], "qc_reasons.json must define tags"
    for tag, meta in qc_reg["tags"].items():
        assert ihds.is_snake_case(tag), f"qc_reasons tag {tag!r} must be snake_case"
        assert meta.get("scope") and meta.get("severity") and meta.get("description")

    src_sem = json.loads((REPO / "catalog" / "source_semantics.json").read_text(encoding="utf-8"))
    assert set(src_sem["datasets"].keys()) == included_ids
    for ds_id, entry in src_sem["datasets"].items():
        assert entry.get("frames"), f"{ds_id} missing frames in source_semantics.json"
        for fname, fdef in entry["frames"].items():
            assert fdef.get("handedness") in {"right_handed", "left_handed", "unverified", "undocumented", "2d_planar", "not_applicable", "sensor_grid"}
            for ax, d in fdef.get("axis_directions", {}).items():
                assert d in ihds.ALLOWED_POSITIVE_DIRECTIONS, f"{ds_id}.{fname}.{ax}={d!r}"
        for rname, cdict in entry.get("columns", {}).items():
            for cname, cspec in cdict.items():
                if "source_positive_direction" in cspec:
                    assert cspec["source_positive_direction"] in ihds.ALLOWED_POSITIVE_DIRECTIONS, (
                        f"{ds_id}.{rname}.{cname}={cspec['source_positive_direction']!r}"
                    )
        for rname, rmeta in entry.get("resources", {}).items():
            if "time_base" in rmeta:
                assert rmeta["time_base"] in ihds.ALLOWED_TIME_BASES
            if "force_polarity" in rmeta:
                assert rmeta["force_polarity"] in ihds.ALLOWED_FORCE_POLARITIES
            if "frame" in rmeta:
                assert rmeta["frame"] in entry["frames"], f"{ds_id}.{rname} references unknown frame {rmeta['frame']}"

    hmap = json.loads((REPO / "catalog" / "harmonization_map.json").read_text(encoding="utf-8"))
    assert hmap["canonical_frame"]["name"] == "ml_ap_v_rhs"
    harm_ids = set(hmap["harmonized_datasets"].keys())
    int_only_ids = set(hmap["integrated_only_datasets"].keys())
    assert len(harm_ids) == 17
    assert len(int_only_ids) == 9
    assert harm_ids & int_only_ids == set()
    assert harm_ids | int_only_ids == included_ids
    for ds_id, hspec in hmap["harmonized_datasets"].items():
        assert hspec["native_fs_hz"] >= 20
        assert hspec["grain"] in {"trial", "epoch"}
        assert any(k in hspec for k in ("cop", "com", "grf")), f"{ds_id} has no harmonized modality"
    assert "copeland26" in int_only_ids and "fukuchi26" in int_only_ids
    assert src_sem["datasets"]["copeland26"]["resources"]["grf"]["force_polarity"] == "on_plate"
    assert src_sem["datasets"]["hagio19"]["derivation_params"]["cop_kistler_9281b_nominal"]["a_mm"] == 120.0
    assert src_sem["datasets"]["wang20"]["derivation_params"]["cop_from_grf_moments"]["formula_cop_x_m"] == "fp1_mom_z / fp1_for_y"

    # Claude H1 P1 #1/#2 & P2 #8: every 3D axis mapping from a right-handed source frame MUST be a proper SO(3) rotation (det == +1)
    import numpy as np

    for ds_id, hspec in hmap["harmonized_datasets"].items():
        sem_ds = src_sem["datasets"][ds_id]
        for mod in ("com", "grf"):
            m = hspec.get(mod)
            if not isinstance(m, dict) or m.get("vertical_only") or any(not isinstance(m.get(a), dict) for a in ("ml", "ap", "v")):
                continue
            rname = m["resource"]
            fname = sem_ds["resources"][rname].get("frame")
            if not fname or sem_ds["frames"][fname].get("handedness") != "right_handed":
                continue
            # Build 3x3 signed permutation matrix mapping source (x,y,z) -> canonical (ml, ap, v)
            # For on_plate GRF, action->reaction negation (-I) has det(-I) = -1, so net_sign matrix has det = -1 iff spatial rotation has det = +1!
            cols_info = sem_ds.get("columns", {}).get(rname, {})
            src_axes = []
            signs = []
            for canon_ax in ("ml", "ap", "v"):
                spec = m[canon_ax]
                col = spec.get("col") or (spec["cols"][0] if spec.get("cols") else None)
                assert col, f"{ds_id}.{mod}.{canon_ax} missing col/cols"
                # Resolve source axis (x/y/z)
                if col in cols_info and cols_info[col].get("source_axis") in {"x", "y", "z"}:
                    sax = cols_info[col]["source_axis"]
                elif col.endswith(("_x", "fx", "fx12")):
                    sax = "x"
                elif col.endswith(("_y", "fy", "fy14")):
                    sax = "y"
                elif col.endswith(("_z", "fz", "fz1")):
                    sax = "z"
                elif col == "com_ml":
                    sax = "x"
                elif col == "com_si":
                    sax = "y"
                elif col == "com_ap":
                    sax = "z"
                else:
                    raise AssertionError(f"Cannot resolve 3D source axis for {ds_id}.{mod}.{col}")
                src_axes.append(sax)
                signs.append(int(spec["net_sign"]))
            idx = {"x": 0, "y": 1, "z": 2}
            R = np.zeros((3, 3), dtype=float)
            for row_i, (sax, sgn) in enumerate(zip(src_axes, signs, strict=True)):
                R[row_i, idx[sax]] = sgn
            det = round(float(np.linalg.det(R)))
            expected_det = -1 if (mod == "grf" and m.get("source_force_polarity") == "on_plate") else 1
            assert det == expected_det, (
                f"{ds_id}.{mod}: improper 3D transform det(R)={det}, expected {expected_det} "
                f"(src_axes={src_axes}, net_signs={signs}, polarity={m.get('source_force_polarity')})"
            )


def test_protocol_metadata_catalog_valid_and_in_sync():
    """Verify catalog/protocol_metadata.json schema v1.1, shared validator, and source-backed spot checks."""
    from ihds_balance import _resources

    pm_path = REPO / "catalog" / "protocol_metadata.json"
    assert pm_path.is_file(), f"Missing {pm_path}"
    pm = json.loads(pm_path.read_text(encoding="utf-8"))
    cat = _load_catalog()
    hmap = json.loads((REPO / "catalog" / "harmonization_map.json").read_text(encoding="utf-8"))

    assert pm.get("schema_version") == "1.1"
    included_ids = [d["id"] for d in cat["datasets"] if d["status"] == "included"]  # type: ignore[index]
    harmonized_ids = set(hmap["harmonized_datasets"].keys())

    # Shared strict validator enforces exact keys, vocabularies, types (rejecting bool), and landmark/reference invariants
    by_id = _resources.validate_protocol_metadata(
        pm,
        expected_dataset_ids=included_ids,
        harmonized_ids=harmonized_ids,
    )
    assert [r["dataset"] for r in pm["datasets"]] == included_ids, (
        "protocol_metadata.json dataset order must match catalog/datasets.json"
    )

    # Source-backed regression checks from primary articles & reviews
    assert by_id["priplata03"]["foot_placement_class"] == "standardized_template"
    assert by_id["priplata03"]["foot_heel_distance_cm"] == 8.0
    assert by_id["priplata03"]["foot_distance_landmark"] == "heels"
    assert by_id["priplata03"]["foot_angle_deg"] == 40.0
    assert by_id["priplata03"]["foot_angle_reference"] == "between_feet"
    assert by_id["priplata03"]["footwear"] == "on_insoles"

    assert by_id["aprigio21"]["foot_heel_distance_cm"] is None
    assert by_id["aprigio21"]["foot_distance_landmark"] == "medial_malleoli"
    assert by_id["aprigio21"]["instruction_class"] == "quiet_unspecified"

    assert by_id["laboissiere16"]["foot_heel_distance_cm"] is None
    assert by_id["laboissiere16"]["foot_distance_landmark"] == "qualitative_close_together"
    assert by_id["maudsleybarton23"]["foot_heel_distance_cm"] is None
    assert by_id["maudsleybarton23"]["protocol_scope"] == "quiet_standing_baseline_trials"

    assert by_id["lau26"]["foot_angle_deg"] is None
    assert by_id["lau26"]["foot_angle_reference"] == "toe_out_from_midline"
    assert by_id["engel25"]["foot_angle_deg"] is None
    assert by_id["engel25"]["foot_angle_reference"] == "qualitative_parallel"
    assert by_id["engel25"]["instruction_class"] == "explicit_relaxed"
    assert "22:29" in by_id["engel25"]["primary_source"]

    assert by_id["hagio19"]["instruction_class"] == "explicit_relaxed"
    assert by_id["wang20"]["instruction_class"] == "quiet_unspecified"
    assert "12:1311" in by_id["mangalam25"]["primary_source"]

    # Negative check: validator rejects bool numeric fields and wrong landmarks
    bad_bool = json.loads(json.dumps(pm))
    bad_bool["datasets"][0]["foot_heel_distance_cm"] = True
    with pytest.raises(ValueError, match="float/int or null"):
        _resources.validate_protocol_metadata(bad_bool)

    bad_lm = json.loads(json.dumps(pm))
    bad_lm["datasets"][0]["foot_distance_landmark"] = "medial_malleoli"
    with pytest.raises(ValueError, match="foot_distance_landmark"):
        _resources.validate_protocol_metadata(bad_lm)

