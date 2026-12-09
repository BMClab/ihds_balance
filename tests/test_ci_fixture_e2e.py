"""Offline CI end-to-end tests against the committed synthetic mini_harmonized fixture (P-1, QA-01, N-1)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ihds_balance import confidence, features, query, windowing
from ihds_balance import data as ihds_data
from ihds_balance import integration as ihds

REPO = Path(__file__).resolve().parents[1]
MINI_HARM = REPO / "tests" / "fixtures" / "mini_harmonized"


def test_mini_harmonized_fixture_strict_validation_and_end_to_end_api() -> None:
    """P-1 / QA-01: exercise validation, loader, query, windowing, features, confidence, and citations without local data/."""
    assert (MINI_HARM / "metadata.json").is_file()
    checks = ihds.validate_release(
        MINI_HARM,
        strict=True,
        profile="harmonization",
        expected_dataset="ihds_balance_harmonized",
    )
    failed = [(c.name, c.expected, c.observed) for c in checks if not c.ok]
    assert not failed, f"Synthetic mini_harmonized fixture failed validation: {failed}"

    with pytest.warns(UserWarning, match="differs from pinned Zenodo release"):
        h = ihds_data.load_harmonized(source=MINI_HARM)
    assert h.info.source_kind == "local"
    assert h.info.matches_pinned is False
    assert h.subjects.height == 16
    assert h.records.height == 28
    assert h.features.height == 28

    # Query + overlap deduplication + sex normalization
    sel_pool = query.select_cohort(h, deduplicate_overlaps="pool_include")
    sel_none = query.select_cohort(h, deduplicate_overlaps="none")
    assert sel_pool.df.height == 27  # 1 duplicate audiffren16 trial excluded
    assert sel_none.df.height == 28

    sel_f = query.select_cohort(h, sex="female")
    assert sel_f.df.height > 0 and set(sel_f.df["sex"].to_list()) == {"F"}

    # Subject aggregation + overlap-purged LODO and K-fold CV
    agg = query.aggregate_by_subject(sel_none.df, by=("dataset", "vision", "surface"), agg="median")
    folds = {f.test_dataset: f for f in query.leave_one_dataset_out(agg)}
    assert folds["audiffren16"].n_purged_overlap == 1
    assert folds["bargiotas21"].n_purged_overlap == 1
    splits = query.subject_group_split(agg, n_splits=3, seed=0)
    assert len(splits) == 3

    # Windowing + multi-preset features on santos16
    s16_open = query.filter_records(h, datasets="santos16", vision="open")
    w20_core = windowing.compute_windowed_features(s16_open, h.cop_signals, window_s=20.0, mode="first", preset="core")
    assert w20_core.height == 6 and float(w20_core["actual_window_s"][0]) == 20.0
    w20_nl = windowing.compute_windowed_features(
        s16_open.head(2), h.cop_signals, window_s=20.0, mode="first", preset="nonlinear"
    )
    assert w20_nl.height == 2 and w20_nl["cop_dfa_alpha_ap"].null_count() == 0

    # Paired Romberg quotient & anthropometric normalization
    s16_all = query.filter_records(h, datasets="santos16")
    rq = features.romberg_quotient(s16_all)
    assert rq.height == 6 and float(rq["cop_rms_ap_romberg"].median()) > 1.0  # type: ignore[arg-type]
    norm = features.anthropometric_normalize(s16_all)
    assert "cop_rms_ap_norm_h" in norm.columns

    # Cohort confidence on eyes-open rigid stratum across santos16 + boari21
    eo_rigid = query.filter_records(h, datasets=["santos16", "boari21"], vision="open", surface="rigid")
    rep = confidence.assess_cohort_confidence(eo_rigid, "cop_mean_vel_2d", log_scale=True, min_subjects_per_dataset=5)
    assert rep.n_datasets == 2 and rep.n_unique_persons == 12

    # SO(3) frame rotation
    cop_sub = h.signals("cop", lazy=False, record_ids=[str(s16_open["record_id"][0])])
    assert isinstance(cop_sub, pl.DataFrame)
    rot = ihds_data.to_frame(cop_sub, "isb_y_up_rhs", modality="cop")
    assert {"cop_x", "cop_y", "cop_z", "cop_frame"} <= set(rot.columns)

    # Provenance-aware citations for local unmatched handle
    bib = query.export_bibtex(h)
    assert "ihds_balance_harmonized_local" in bib


def test_examples_and_integration_notebooks_import_and_execute_offline() -> None:
    """N-1 / C-3: import-smoke all 26 integration notebooks + all examples offline (example 00 executes offline below)."""
    pytest.importorskip("marimo")
    cat = json.loads((REPO / "catalog" / "datasets.json").read_text(encoding="utf-8"))
    n_included = sum(1 for d in cat["datasets"] if d.get("status") == "included")
    int_nbs = sorted((REPO / "notebooks").glob("*_integration.py"))
    ex_nbs = sorted((REPO / "examples").glob("0*.py"))
    assert len(int_nbs) == n_included
    assert len(ex_nbs) >= 6
    nb_files = int_nbs + ex_nbs
    for nb_path in nb_files:
        spec = importlib.util.spec_from_file_location(f"_smoke_{nb_path.stem}", nb_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert hasattr(mod, "app"), f"{nb_path.name} missing marimo `app`"


def _build_offline_examples_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Build a compact offline harmonized + public_exports fixture exercising examples 01..04 without network or data/."""
    import math

    rng = np.random.default_rng(42)
    hdir = tmp_path / "ihds_harmonized"
    pub_root = tmp_path / "public_exports"
    hdir.mkdir(parents=True)
    pub_root.mkdir(parents=True)

    fs = 100.0
    subj_rows: list[dict[str, object]] = []
    rec_rows: list[dict[str, object]] = []
    feat_rows: list[dict[str, object]] = []
    cop_chunks: list[pl.DataFrame] = []
    grf_chunks: list[pl.DataFrame] = []

    def _add_trial(
        ds: str,
        sid_raw: str,
        tid_raw: str,
        *,
        age: float | None,
        sex: str | None,
        cg: str,
        vision: str,
        surface: str,
        cond_raw: str,
        dur_s: float,
        with_grf: bool = False,
        ovl_id: str | None = None,
        pool_inc: bool = True,
        amp_scale: float = 1.0,
    ) -> None:
        sid = f"{ds}__{sid_raw}"
        rid = f"{ds}__{tid_raw}"
        if not any(s["subject_id"] == sid for s in subj_rows):
            subj_rows.append(
                {
                    "subject_id": sid,
                    "dataset": ds,
                    "source_subject_id": sid_raw,
                    "age_years": age,
                    "sex": sex,
                    "height_m": 1.70,
                    "mass_kg": 70.0,
                    "clinical_group": cg,
                    "overlap_group_id": ovl_id,
                }
            )
        n = int(round(dur_s * fs))
        t = np.arange(n, dtype=np.float64) / fs
        ml = amp_scale * (4.0 * np.sin(2.0 * math.pi * 0.25 * t) + rng.normal(0.0, 0.25, n))
        ap = amp_scale * (7.0 * np.cos(2.0 * math.pi * 0.35 * t) + rng.normal(0.0, 0.35, n))
        ml = ml - float(np.mean(ml))
        ap = ap - float(np.mean(ap))
        fdict = features.compute_planar_sway_features(ml, ap, fs, prefix="cop")
        rec = {
            "record_id": rid,
            "dataset": ds,
            "subject_id": sid,
            "source_trial_id": tid_raw,
            "grain": "trial",
            "vision": vision,
            "surface": surface,
            "clinical_group": cg,
            "condition_raw": cond_raw,
            "native_fs_hz": 100.0,
            "harmonized_fs_hz": fs,
            "is_upsampled": False,
            "n_samples": n,
            "duration_s": dur_s,
            "has_cop": True,
            "has_cop_2d": True,
            "has_com": False,
            "has_grf": with_grf,
            "has_grf_3d": with_grf,
            "cogv_method": "caron_1997",
            "cop_lpf_status": "butterworth_o4_10hz",
            "cop_com_corr_ap": None,
            "cop_com_corr_ml": None,
            "raw_cop_mean_ml_mm": None if ds == "boari21" else 2.5,
            "raw_cop_mean_ap_mm": None if ds == "boari21" else -4.0,
            "raw_grf_mean_ml_n": 0.5 if with_grf else None,
            "raw_grf_mean_ap_n": -0.8 if with_grf else None,
            "overlap_group_id": ovl_id,
            "duplicate_of": None if pool_inc else f"bargiotas21__{tid_raw}",
            "pool_include": pool_inc,
        }
        rec_rows.append(rec)
        feat_rows.append(
            {
                "record_id": rid,
                "dataset": ds,
                "subject_id": sid,
                "source_trial_id": tid_raw,
                "vision": vision,
                "surface": surface,
                "condition_raw": cond_raw,
                "age_years": age,
                "sex": sex,
                "height_m": 1.70,
                "mass_kg": 70.0,
                "clinical_group": cg,
                "duration_s": dur_s,
                "overlap_group_id": ovl_id,
                "pool_include": pool_inc,
                **fdict,
            }
        )
        cop_chunks.append(
            pl.DataFrame(
                {
                    "record_id": [rid] * n,
                    "sample": np.arange(n, dtype=np.int64),
                    "time": t,
                    "cop_ml": ml,
                    "cop_ap": ap,
                    "cogv_ml": ml * 0.85,
                    "cogv_ap": ap * 0.85,
                }
            )
        )
        if with_grf:
            gml = -2.0 * np.sin(2.0 * math.pi * 0.6 * t) + rng.normal(0.0, 0.1, n)
            gap = -3.0 * np.cos(2.0 * math.pi * 0.7 * t) + rng.normal(0.0, 0.1, n)
            gv = np.full(n, 686.0) + rng.normal(0.0, 0.3, n)
            grf_chunks.append(
                pl.DataFrame(
                    {
                        "record_id": [rid] * n,
                        "sample": np.arange(n, dtype=np.int64),
                        "time": t,
                        "grf_ml": gml,
                        "grf_ap": gap,
                        "grf_v": gv,
                    }
                )
            )

    # santos16: 3 young (20-29) + 3 older (65-72), 60 s with GRF
    s16_trials_rows = []
    for i, age in enumerate((22.0, 25.0, 28.0, 64.0, 68.0, 72.0), start=1):
        sid = f"S{i:02d}"
        tid = f"BDS{i:05d}"
        _add_trial("santos16", sid, tid, age=age, sex="F" if i % 2 else "M", cg="community_adult", vision="open", surface="rigid", cond_raw="open_rigid", dur_s=60.0, with_grf=(i == 4))
        s16_trials_rows.append({"trial": tid, "subject": sid, "ipaq_s": "High", "falls_12m": 0, "n_medication": 1, "illness": "No", "disability": "No"})

    # santos17: 2 subjects with EO/EC x rigid/foam (20 s) for Romberg & surface ratios
    s17_trials_rows = []
    for i in range(1, 3):
        sid = f"S{i:02d}"
        for vis, surf, scale in (("open", "rigid", 1.0), ("closed", "rigid", 1.4), ("open", "foam", 1.5)):
            tid = f"S17_{i}_{vis}_{surf}"
            _add_trial("santos17", sid, tid, age=24.0 + i, sex="M", cg="community_adult", vision=vis, surface=surf, cond_raw=f"{vis}_{surf}", dur_s=20.0, amp_scale=scale)
            s17_trials_rows.append({"trial": tid, "subject": sid, "physical_activity": 4, "falls_12m": 0, "n_medication": 0, "illness": "No", "disability": "No"})

    # boari21: 3 PD med-on subjects (30 s)
    b21_subj_rows, b21_trial_rows = [], []
    for i in range(1, 4):
        sid = f"PD{i:02d}"
        tid = f"PD{i:02d}_on"
        _add_trial("boari21", sid, tid, age=65.0 + i, sex="M", cg="parkinsons", vision="open", surface="rigid", cond_raw="med_on_rigid_open", dur_s=30.0)
        b21_subj_rows.append({"id": sid, "on_updrs_iii": 18.0 + i, "off_updrs_iii": 30.0 + i})
        b21_trial_rows.append({"trial": tid, "id": sid, "medication": "on"})

    # Screened-healthy baseline datasets (aprigio21 + hagio19, 5 subjects each in decade 20-29, 20 s)
    for i in range(1, 6):
        _add_trial("aprigio21", f"A{i:02d}", f"A{i:02d}_pre", age=22.0 + i, sex="F" if i % 2 else "M", cg="healthy", vision="open", surface="rigid", cond_raw="pre_fatigue", dur_s=20.0)
        _add_trial("aprigio21", f"A{i:02d}", f"A{i:02d}_post", age=22.0 + i, sex="F" if i % 2 else "M", cg="healthy", vision="open", surface="rigid", cond_raw="post_fatigue", dur_s=20.0, amp_scale=1.2)
        _add_trial("hagio19", f"H{i:02d}", f"H{i:02d}_qst", age=21.0 + i, sex="M" if i % 2 else "F", cg="healthy", vision="open", surface="rigid", cond_raw="QSt", dur_s=20.0)
        _add_trial("hagio19", f"H{i:02d}", f"H{i:02d}_mast", age=21.0 + i, sex="M" if i % 2 else "F", cg="healthy", vision="open", surface="rigid", cond_raw="MASt", dur_s=20.0, amp_scale=0.9)

    # audiffren16 <-> bargiotas21 overlap pair for LODO purge
    _add_trial("audiffren16", "faller_00", "faller_00_open", age=None, sex=None, cg="elderly_faller", vision="open", surface="rigid", cond_raw="open_rigid", dur_s=20.0, ovl_id="OVL_AUD_BARG_001", pool_inc=False)
    _add_trial("bargiotas21", "faller_09", "faller_09_open", age=None, sex=None, cg="parkinsonian_syndrome", vision="open", surface="rigid", cond_raw="open_rigid", dur_s=20.0, ovl_id="OVL_AUD_BARG_001", pool_inc=True)

    # Write harmonized tables + manifest
    tables_map = {
        "subjects": pl.DataFrame(subj_rows),
        "records": pl.DataFrame(rec_rows),
        "features": pl.DataFrame(feat_rows),
        "cop_signals": pl.concat(cop_chunks),
        "grf_signals": pl.concat(grf_chunks),
    }
    res_block = {}
    for name, df_t in tables_map.items():
        p = hdir / f"{name}.parquet"
        df_t.write_parquet(p)
        res_block[name] = {"path": p.name, "rows": df_t.height}
    (hdir / "metadata.json").write_text(
        json.dumps({"dataset": "ihds_balance_harmonized", "stage": "harmonization", "release_tier": "harmonized", "resources": res_block}),
        encoding="utf-8",
    )

    # Write minimal synthetic public exports for santos16, santos17, boari21
    for ds_id, tbls in (
        ("santos16", {"trials": pl.DataFrame(s16_trials_rows)}),
        ("santos17", {"trials": pl.DataFrame(s17_trials_rows)}),
        ("boari21", {"subjects": pl.DataFrame(b21_subj_rows), "trials": pl.DataFrame(b21_trial_rows)}),
    ):
        ddir = pub_root / ds_id
        ddir.mkdir(parents=True)
        rm = {}
        for tname, df_t in tbls.items():
            pq = ddir / f"{ds_id}__{tname}.parquet"
            df_t.write_parquet(pq)
            rm[tname] = {"path": pq.name, "rows": df_t.height}
        (ddir / "metadata.json").write_text(
            json.dumps({"dataset": ds_id, "release_tier": "public_export", "resources": rm}),
            encoding="utf-8",
        )
    return hdir, pub_root


def test_all_examples_execute_offline_end_to_end(tmp_path: Path) -> None:
    """Audit #8 / E-10: execute all tutorial examples (00..05) offline without Zenodo or local data/."""
    pytest.importorskip("marimo")
    hdir, pub_root = _build_offline_examples_fixture(tmp_path)

    # Inject a tiny sitecustomize redirecting load_harmonized/load_dataset to tmp_path offline
    site_dir = tmp_path / "site"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(
        "import os\n"
        "from pathlib import Path\n"
        "import ihds_balance as _ihds\n"
        "from ihds_balance import data as _d, query as _q\n"
        "_orig_lh = _d.load_harmonized\n"
        "_orig_ld = _d.load_dataset\n"
        "_HDIR = Path(os.environ['IHDS_OFFLINE_HARM_DIR'])\n"
        "_PDIR = Path(os.environ['IHDS_OFFLINE_PUB_DIR'])\n"
        "def _lh(source='auto', **kw):\n"
        "    return _orig_lh(source=_HDIR if source == 'auto' else source, **kw)\n"
        "def _ld(ds, source='auto', **kw):\n"
        "    return _orig_ld(ds, source=(_PDIR / ds) if source == 'auto' else source, **kw)\n"
        "_d.load_harmonized = _lh\n"
        "_d.load_dataset = _ld\n"
        "_ihds.load_harmonized = _lh\n"
        "_ihds.load_dataset = _ld\n"
        "_orig_att = _q.attach_integrated_covariates\n"
        "def _att(data_or_df, **kw):\n"
        "    kw.setdefault('source', _PDIR)\n"
        "    return _orig_att(data_or_df, **kw)\n"
        "_q.attach_integrated_covariates = _att\n"
        "_ihds.attach_integrated_covariates = _att\n",
        encoding="utf-8",
    )

    has_mpl = importlib.util.find_spec("matplotlib") is not None
    env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "IHDS_OFFLINE_HARM_DIR": str(hdir),
        "IHDS_OFFLINE_PUB_DIR": str(pub_root),
        "PYTHONPATH": str(site_dir) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
    }

    examples = [
        "00_polars_for_pandas_users.py",
        "01_quickstart_and_filtering.py",
        "02_duration_windowing_and_cohorts.py",
    ]
    if has_mpl:
        examples.extend(
            [
                "03_quijoux_yamamoto_and_nonlinear.py",
                "04_pooling_and_lodo_benchmark.py",
                "05_interactive_balance_explorer.py",
            ]
        )

    for ex_name in examples:
        ex_path = REPO / "examples" / ex_name
        proc = subprocess.run(
            [sys.executable, str(ex_path)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert proc.returncode == 0, f"Offline execution of {ex_name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
