"""IHDS Balance paper analysis — single source of truth for manuscript quantities, tables, and figures.

Run from a checkout of BMClab/ihds_balance with the ``paper`` dependency group::

    uv run --group paper python paper/paper_notebook.py

Outputs (``_variables.yml``, ``generated/tables``, ``generated/figures``) are written to
``paper/output/`` unless ``IHDS_PAPER_OUT`` names another directory. See ``paper/README.md``.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import hashlib
    import json
    import math
    import os
    import platform
    from datetime import UTC, datetime
    from importlib.metadata import version as package_version
    from pathlib import Path

    import ihds_balance as ib
    import marimo as mo
    import matplotlib
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from matplotlib import ticker as mticker
    import numpy as np
    import polars as pl
    from scipy import optimize as sp_optimize, signal as sp_signal, stats as sp_stats
    import yaml
    from ihds_balance import plotting

    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": "#1f1f1f",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "ihds-balance-paper-v1",
        }
    )

    PDF_SAVE_META = {"CreationDate": None, "Creator": "IHDS Balance paper_notebook.py"}
    SVG_SAVE_META = {"Date": None}

    SCRIPT_PATH = Path(__file__).resolve()
    SCRIPT_DIR = SCRIPT_PATH.parent
    # This notebook lives in paper/ of a BMClab/ihds_balance checkout, whose catalog/ and
    # benchmarks/results/ it reads. IHDS_REPO_ROOT overrides the checkout location and
    # IHDS_PAPER_OUT the output directory (default: paper/output/).
    _env_repo = os.environ.get("IHDS_REPO_ROOT", "").strip()
    SIBLING_REPO = Path(_env_repo).expanduser().resolve() if _env_repo else SCRIPT_DIR.parent

    _env_out = os.environ.get("IHDS_PAPER_OUT", "").strip()
    MANUSCRIPT_DIR = Path(_env_out).expanduser().resolve() if _env_out else SCRIPT_DIR / "output"

    software_citation = yaml.safe_load((SIBLING_REPO / "CITATION.cff").read_text(encoding="utf-8"))
    if str(software_citation["version"]) != package_version("ihds-balance"):
        raise RuntimeError("CITATION.cff version does not match the installed ihds_balance version")

    from tempfile import TemporaryDirectory

    MANUSCRIPT_DIR.parent.mkdir(parents=True, exist_ok=True)
    manuscript_stage = TemporaryDirectory(dir=MANUSCRIPT_DIR.parent, prefix=".ihds-paper-")
    _stage = Path(manuscript_stage.name)
    TABLES_DIR = _stage / "generated" / "tables"
    FIGURES_DIR = _stage / "generated" / "figures"
    VARIABLES_PATH = _stage / "_variables.yml"
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return (
        FIGURES_DIR,
        MANUSCRIPT_DIR,
        manuscript_stage,
        software_citation,
        PDF_SAVE_META,
        Path,
        SCRIPT_DIR,
        SCRIPT_PATH,
        SIBLING_REPO,
        SVG_SAVE_META,
        TABLES_DIR,
        UTC,
        VARIABLES_PATH,
        datetime,
        hashlib,
        ib,
        json,
        math,
        mo,
        mpatches,
        mticker,
        np,
        os,
        package_version,
        pl,
        platform,
        plotting,
        plt,
        sp_optimize,
        sp_signal,
        sp_stats,
        yaml,
    )


@app.cell
def _(Path, SIBLING_REPO, hashlib, ib, mo, os):
    # Locate the harmonized release:
    # 1. Explicit IHDS_BALANCE_DATA environment variable
    # 2. Local repo data/harmonized directory
    # 3. Automatic resolution (checksum-verified cache or Zenodo 10.5281/zenodo.25021565)
    _env_dir = os.environ.get("IHDS_BALANCE_DATA", "").strip()
    _sibling_harmonized = SIBLING_REPO / "data" / "harmonized"
    allow_unverified = os.environ.get("IHDS_ALLOW_UNVERIFIED", "").strip() == "1"

    # Terminal runs say where the data come from; the toolkit reports any
    # download on stderr. Skipped in the marimo editor and HTML export, whose snapshot would embed local paths.
    def _status(message: str) -> None:
        if not mo.running_in_notebook():
            print(f"[notebook] {message}", flush=True)

    if _env_dir:
        _status(f"Harmonized data: IHDS_BALANCE_DATA={_env_dir} (verifying checksums)")
        harmonized = ib.load_harmonized(Path(_env_dir))
    elif (_sibling_harmonized / "metadata.json").is_file():
        _status(f"Harmonized data: local copy at {_sibling_harmonized} (verifying checksums)")
        harmonized = ib.load_harmonized(_sibling_harmonized)
    else:
        _pinned = ib.data._load_prod_releases()["harmonized"]
        _release_mb = sum(int(_fmeta["size"]) for _fmeta in _pinned["files"].values()) / 1e6
        _status(
            f"Harmonized data: no local copy, so using the cache at "
            f"{ib.default_cache_dir(_pinned['record_id'])}; any missing file is downloaded from Zenodo "
            f"{_pinned['version_doi']} ({_release_mb:.0f} MB in total) and checksum-verified. "
            "Set IHDS_BALANCE_DATA=/path/to/harmonized to use a local copy instead."
        )
        harmonized = ib.load_harmonized("auto", download=True)
    _status(f"Harmonized data ready: {harmonized.info.location}")

    repo_root = SIBLING_REPO if (SIBLING_REPO / "catalog").is_dir() else None
    prod_releases = ib.data._load_prod_releases(repo_root=repo_root)
    datasets_json = ib.data._load_catalog(repo_root=repo_root)
    overlap_registry = ib._resources.read_registry_json("participant_overlap.json", repo_root=repo_root)
    datasets_catalog = ib.list_datasets(repo_root=repo_root)

    _meta_path = Path(harmonized.info.location) / "metadata.json"
    metadata_sha256 = (
        hashlib.sha256(_meta_path.read_bytes()).hexdigest()
        if _meta_path.is_file()
        else str(prod_releases["harmonized"]["files"]["metadata.json"]["sha256"])
    )

    is_verified_release = bool(harmonized.info.content_verified) and bool(harmonized.info.matches_pinned)
    if not is_verified_release and not allow_unverified:
        raise RuntimeError(
            "Harmonized release at "
            f"{harmonized.info.location!r} failed pinned checksum verification "
            f"(content_verified={harmonized.info.content_verified}, "
            f"matches_pinned={harmonized.info.matches_pinned}, "
            f"metadata_sha256={metadata_sha256[:16]}). "
            "Refusing to overwrite publication artifacts from an unverified or modified input. "
            "Restore the verified Zenodo v1.1.0 release or set IHDS_ALLOW_UNVERIFIED=1 for a "
            "clearly marked non-publication exploratory run."
        )

    return (
        allow_unverified,
        datasets_catalog,
        datasets_json,
        harmonized,
        is_verified_release,
        metadata_sha256,
        overlap_registry,
        prod_releases,
        repo_root,
    )


@app.cell(hide_code=True, expand_output=True)
def _(
    Path,
    SCRIPT_PATH,
    UTC,
    datetime,
    harmonized,
    unverified_inputs,
    hashlib,
    ib,
    is_verified_release,
    metadata_sha256,
    mo,
    package_version,
    platform,
):
    _started = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    notebook_sha256 = hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest()

    _pkg_root = Path(ib.__file__).resolve().parent
    _pkg_hasher = hashlib.sha256()
    for _py_file in sorted(_pkg_root.rglob("*.py")):
        _rel = f"ihds_balance/{_py_file.relative_to(_pkg_root).as_posix()}"
        _pkg_hasher.update(_rel.encode() + b"\0" + _py_file.read_bytes() + b"\0")
    toolkit_sha256 = _pkg_hasher.hexdigest()

    _versions = ", ".join(
        f"{name} {package_version(name)}"
        for name in (
            "marimo",
            "polars",
            "duckdb",
            "pyarrow",
            "readdata",
            "numpy",
            "scipy",
            "matplotlib",
        )
    )
    _info = harmonized.info
    _verified_label = (
        "checksum-verified against pinned Zenodo release"
        if is_verified_release
        else "UNVERIFIED LOCAL COPY (IHDS_ALLOW_UNVERIFIED=1 — NOT FOR PUBLICATION)"
    )

    mo.md(f"""
    # IHDS Balance — Integrated and Harmonized Open Datasets for Human Quiet-Standing Balance

    **Reproducing the IHDS Balance Manuscript** · Harmonized release v{_info.version} ·
    Python toolkit `ihds_balance` {package_version("ihds-balance")} (source SHA-256 `{toolkit_sha256[:12]}`)

    **Analysis inputs:** {", ".join(sorted(unverified_inputs)) + " (unverified)" if unverified_inputs else "checksum-verified"}.

    **Run record.** These outputs were generated by a run started on **{_started}**,
    from `{SCRIPT_PATH.name}` (SHA-256 `{notebook_sha256[:16]}`), on
    {platform.system()} {platform.machine()} with Python {platform.python_version()}, {_versions}.
    The harmonized data correspond to Zenodo record `{_info.record_id if is_verified_release else "unverified"}`
    ([DOI {_info.version_doi}](https://doi.org/{_info.version_doi}) — {_verified_label}),
    identified by `metadata.json` SHA-256 `{metadata_sha256[:16]}`.

    Run `uv run --group paper python paper/{SCRIPT_PATH.name}`
    to regenerate all variables, tables, and figures.
    """)
    return notebook_sha256, toolkit_sha256


@app.cell
def _(
    Path,
    allow_unverified,
    is_verified_release,
    datasets_catalog,
    datasets_json,
    harmonized,
    ib,
    json,
    mo,
    np,
    os,
    pl,
    prod_releases,
    repo_root,
):
    subjects = harmonized.subjects
    records = harmonized.records
    features = harmonized.features

    # Harmonized release file sizes: derived from the single pinned Zenodo registry
    # (verified byte-for-byte against local files when is_verified_release is True).
    _h_files = prod_releases["harmonized"]["files"]
    _h_dir = Path(harmonized.info.location)
    if not is_verified_release and _h_dir.is_dir():
        _h_total_bytes = sum(p.stat().st_size for p in _h_dir.iterdir() if p.is_file())
        features_parquet_mb = (_h_dir / "features.parquet").stat().st_size / 1e6
        features_csv_mb = (_h_dir / "features.csv").stat().st_size / 1e6
    else:
        _h_total_bytes = sum(int(f["size"]) for f in _h_files.values())
        features_parquet_mb = int(_h_files["features.parquet"]["size"]) / 1e6
        features_csv_mb = int(_h_files["features.csv"]["size"]) / 1e6
    harmonized_total_gb = _h_total_bytes / 1e9

    # Single-source pinned collection-level counts from prod_releases["datasets"] (zenodo_releases.json)
    _prod_datasets = prod_releases["datasets"]
    _included_entries = [d for d in datasets_json["datasets"] if d.get("status") == "included"]
    n_excluded_candidates = sum(1 for d in datasets_json["datasets"] if d.get("status") == "excluded")
    assert set(_prod_datasets) == {str(d["id"]) for d in _included_entries}, (
        "Mismatch between catalog/datasets.json included datasets and catalog/zenodo_releases.json prod datasets"
    )

    n_integrated_datasets = len(_included_entries)
    n_harmonized_datasets = int(datasets_catalog.filter(pl.col("in_harmonized")).height)
    n_non_harmonized_datasets = n_integrated_datasets - n_harmonized_datasets

    _tot_int_bytes = sum(
        int(fmeta["size"]) for rec in _prod_datasets.values() for fmeta in rec["files"].values()
    )
    integrated_total_gb = _tot_int_bytes / 1e9
    integrated_total_files = sum(len(rec["files"]) for rec in _prod_datasets.values())
    _tot_pq_tables = sum(
        sum(1 for fname in rec["files"] if fname.endswith(".parquet"))
        for rec in _prod_datasets.values()
    )

    _lic_counts = {
        row["license_spdx"]: int(row["count"])
        for row in datasets_catalog["license_spdx"].value_counts().to_dicts()
    }
    _repo_map = {str(d["id"]): str(d["repository"]) for d in _included_entries}
    n_repositories = len(set(_repo_map.values()))

    # Optional local public_exports root (when materialized, completeness and checksums are strictly verified;
    # when absent on a fresh checkout, only the ~913 KB of pinned manifests/metadata Parquets are fetched & SHA-256 verified from Zenodo).
    _env_pub = os.environ.get("IHDS_PUBLIC_EXPORTS", "").strip()
    if _env_pub:
        _pub_root: Path | None = Path(_env_pub).expanduser().resolve()
    elif repo_root is not None and (repo_root / "data" / "public_exports").is_dir():
        _pub_root = repo_root / "data" / "public_exports"
    else:
        _pub_root = None

    unverified_inputs = set()
    if not is_verified_release:
        unverified_inputs.add("harmonized")

    def _get_verified_integrated_file(ds_id: str, filename: str) -> Path:
        _rec = _prod_datasets[ds_id]
        _fmeta = _rec["files"][filename]
        if _pub_root is not None and (_pub_root / ds_id).is_dir():
            _local_ds = _pub_root / ds_id
            # Verify completeness of every pinned file in a materialized local export directory
            if not allow_unverified:
                _missing_files = [
                    fn for fn in sorted(_rec["files"]) if not (_local_ds / fn).is_file()
                ]
                if _missing_files:
                    raise RuntimeError(
                        f"Incomplete local public export for {ds_id!r} at {_local_ds}: "
                        f"missing pinned file(s) {_missing_files}."
                    )
                for fn, fm in _rec["files"].items():
                    _p = _local_ds / fn
                    if _p.stat().st_size != int(fm["size"]):
                        raise RuntimeError(
                            f"Local public export size mismatch for {ds_id}/{fn}: "
                            f"expected {fm['size']} B, got {_p.stat().st_size} B."
                        )
            _cand = _local_ds / filename
            if not _cand.is_file():
                raise FileNotFoundError(f"Missing local export file: {_cand}")
            if not ib.data._verify_file_against_entry(_cand, _fmeta):
                if not allow_unverified:
                    raise RuntimeError(
                        f"Checksum mismatch for local integrated file {_cand} vs pinned Zenodo release {_rec['version_doi']}"
                    )
                unverified_inputs.add(f"{ds_id}/{filename}")
            return _cand

        # Fresh checkout without local 15.65 GB public_exports: download & SHA-256 verify only this tiny file into cache
        _cache_dest = ib.default_cache_dir(_rec["record_id"]) / filename
        return ib.data._download_zenodo_file(
            str(_rec["record_id"]),
            filename,
            _cache_dest,
            expected_meta=_fmeta,
        )

    # Detailed per-dataset integrated metadata (all 26 datasets)
    _PRIMARY_BIB_KEYS = {
        "priplata03": "priplata03_article",
        "audiffren16": "audiffren16_article",
        "funato16": "funato16_article",
        "laboissiere16": "laboissiere16_article",
        "lions16": "lions16_article",
        "santos16": "santos16_article",
        "santos17": "santos17_article",
        "kerkman18": "kerkman18_data",
        "hagio19": "hagio19_article",
        "wang20": "wang20_article",
        "aprigio21": "aprigio21_article",
        "bargiotas21": "bargiotas21_article",
        "boari21": "boari21_article",
        "streepey21": "streepey21_article",
        "maudsleybarton23": "maudsleybarton23_data",
        "engel25": "engel25_article",
        "mangalam25": "mangalam25_article",
        "oreilly25": "oreilly25_article",
        "cherian26": "cherian26_data",
        "copeland26": "copeland26_article",
        "fukuchi26": "fukuchi26_data",
        "jensenius26": "jensenius26_article",
        "lau26": "lau26_article",
        "leeuwis26": "leeuwis26_article",
        "oslo_standstill26": "oslo_standstill26_data",
        "wang26": "wang26_article",
    }
    _INTEGRATED_ONLY_REASON = {
        "priplata03": "shoulder marker",
        "kerkman18": "uncalibrated voltages",
        "maudsleybarton23": "3-joint CoM proxy",
        "oreilly25": "1D board angle",
        "copeland26": "single-leg survival",
        "fukuchi26": "10 Hz / 10 s",
        "jensenius26": "irregular WBB clock",
        "oslo_standstill26": "head marker / IMU",
        "wang26": "bursty ~19 Hz clock",
    }
    # Recorded signal channels (distinct from task descriptors; e.g. kerkman18 exports 8 FP voltage channels)
    _MODALITY_SUMMARY = {
        "priplata03": "Shoulder marker",
        "audiffren16": "COP (WBB)",
        "funato16": "COP (1D AP)",
        "laboissiere16": "COP",
        "lions16": "COP, incl., eye events",
        "santos16": "COP, GRF (3D)",
        "santos17": "COP, GRF (3D), CoM, mocap",
        "kerkman18": "Raw FP voltages (8 ch.)",
        "hagio19": "GRF (3D), angles, resp.",
        "wang20": "GRF (3D), mocap, inv. dyn.",
        "aprigio21": "COP, sEMG",
        "bargiotas21": "COP (WBB)",
        "boari21": "COP, GRF",
        "streepey21": "COP, GRF (V)",
        "maudsleybarton23": "Kinect skeleton, CoM proxy",
        "engel25": "COP (WBB), CoM, Kinect",
        "mangalam25": "COP, GRF, CoM, angles, pointer",
        "oreilly25": "Board angle, sEMG",
        "cherian26": "CoM, optical/markerless",
        "copeland26": "COP, GRF, mocap (OLST)",
        "fukuchi26": "Plantar pressure, COP",
        "jensenius26": "WBB, mocap, IMU, resp.",
        "lau26": "CoM, raw FP, sEMG",
        "leeuwis26": "COP, GRF (3D), mocap, sEMG",
        "oslo_standstill26": "Head marker, head IMU",
        "wang26": "Plantar pressure, COP",
    }

    # Per-dataset harmonized aggregations
    _subj_agg = subjects.group_by("dataset").agg(
        pl.len().alias("h_subjects"),
        pl.col("age_years").min().alias("age_min"),
        pl.col("age_years").max().alias("age_max"),
    )
    _rec_agg = records.group_by("dataset").agg(
        pl.len().alias("h_records"),
        pl.col("pool_include").sum().alias("h_pool_include"),
        pl.col("duration_s").median().alias("dur_med_s"),
        pl.col("duration_s").min().alias("dur_min_s"),
        pl.col("duration_s").max().alias("dur_max_s"),
        pl.col("native_fs_hz").min().alias("fs_min_hz"),
        pl.col("native_fs_hz").max().alias("fs_max_hz"),
        pl.col("has_cop").any().alias("has_cop"),
        pl.col("has_grf").any().alias("has_grf"),
        pl.col("has_com").any().alias("has_com"),
    )
    _harm_lookup = {
        r["dataset"]: r
        for r in _subj_agg.join(_rec_agg, on="dataset", how="left").to_dicts()
    }

    _int_rows = []
    _tot_int_rows = 0
    _tot_int_trials = 0
    _cat_harm_map = {r["dataset"]: bool(r["in_harmonized"]) for r in datasets_catalog.to_dicts()}
    _cat_lic_map = {r["dataset"]: str(r["license_spdx"]) for r in datasets_catalog.to_dicts()}

    # Audit QC-1 column availability and sex/gender provenance directly across all 26 pinned manifests
    _qc_col_counts: dict[str, int] = {
        "qc_recommended_include": 0,
        "qc_reasons": 0,
        "qc_cop_valid": 0,
        "qc_com_valid": 0,
        "qc_grf_valid": 0,
        "qc_window_start_s": 0,
        "qc_window_end_s": 0,
    }
    _gender_source_datasets: set[str] = set()
    oreilly25_doc_subjects = 0
    oreilly25_doc_trials = 0
    oreilly25_undoc_trials = 0

    for _entry in _included_entries:
        _ds = str(_entry["id"])
        _rec_prod = _prod_datasets[_ds]
        _ds_size_mb = sum(int(f["size"]) for f in _rec_prod["files"].values()) / 1e6
        _n_pq = sum(1 for fname in _rec_prod["files"] if fname.endswith(".parquet"))

        _meta_file = _get_verified_integrated_file(_ds, "metadata.json")
        _meta = json.loads(_meta_file.read_text(encoding="utf-8"))
        _n_rows = sum(int(r["rows"]) for r in _meta["resources"].values())

        # Audit QC-1 columns in trials manifest
        _tcols = _meta.get("resources", {}).get("trials", {}).get("columns", {})
        _tcol_names = (
            [c["name"] if isinstance(c, dict) else str(c) for c in _tcols]
            if isinstance(_tcols, list)
            else list(_tcols.keys())
        )
        for _qk in _qc_col_counts:
            if _qk in _tcol_names:
                _qc_col_counts[_qk] += 1

        # Audit whether harmonized sex comes from a source 'gender' column
        for _rinfo in _meta.get("resources", {}).values():
            _rcols = _rinfo.get("columns", {})
            if isinstance(_rcols, dict) and "gender" in _rcols and "sex" not in _rcols:
                _gender_source_datasets.add(_ds)

        _n_subj: int | None = None
        _n_trials: int | None = None
        if "subjects" in _meta["resources"]:
            _n_subj = int(_meta["resources"]["subjects"]["rows"])
        if "trials" in _meta["resources"]:
            _n_trials = int(_meta["resources"]["trials"]["rows"])
            if _n_subj is None:
                _tfile = _meta["resources"]["trials"].get("path") or _meta["resources"]["trials"].get("file")
                _tdf = pl.read_parquet(_get_verified_integrated_file(_ds, str(_tfile)))
                for _cand in ("subject", "subject_id", "participant", "participant_id", "id"):
                    if _cand in _tdf.columns:
                        _n_subj = int(_tdf[_cand].n_unique())
                        break

        # Reconcile documented vs undocumented cohorts in oreilly25 directly from oreilly25__subjects.parquet
        if _ds == "oreilly25":
            _osub_file = _meta["resources"]["subjects"].get("path") or "oreilly25__subjects.parquet"
            _osub = pl.read_parquet(_get_verified_integrated_file("oreilly25", str(_osub_file)))
            oreilly25_doc_subjects = int(_osub.filter(pl.col("is_documented_cohort")).height)
            oreilly25_doc_trials = int(_osub.filter(pl.col("is_documented_cohort"))["n_trials"].sum())
            oreilly25_undoc_trials = int(_osub.filter(~pl.col("is_documented_cohort"))["n_trials"].sum())
            assert oreilly25_doc_subjects == 3 and oreilly25_doc_trials == 30 and oreilly25_undoc_trials == 20
            _n_subj = oreilly25_doc_subjects

        assert _n_trials is not None, f"Missing trials count in verified manifest for {_ds}"
        _tot_int_rows += _n_rows
        _tot_int_trials += _n_trials

        _hinfo = _harm_lookup.get(_ds, {})
        _in_h = _cat_harm_map.get(_ds, False)
        _int_rows.append(
            {
                "dataset": _ds,
                "year": int(_entry["year"]),
                "citekey": _PRIMARY_BIB_KEYS[_ds],
                "repository": _repo_map.get(_ds, ""),
                "license_spdx": _cat_lic_map.get(_ds, _entry["license_spdx"]),
                "in_harmonized": _in_h,
                "int_parquet_tables": _n_pq,
                "int_subjects": _n_subj,
                "int_trials": _n_trials,
                "int_rows": _n_rows,
                "size_mb": round(_ds_size_mb, 2),
                "modalities_label": _MODALITY_SUMMARY[_ds],
                "h_subjects": _hinfo.get("h_subjects"),
                "h_records": _hinfo.get("h_records"),
                "h_pool_include": _hinfo.get("h_pool_include"),
                "age_min": _hinfo.get("age_min"),
                "age_max": _hinfo.get("age_max"),
                "dur_med_s": _hinfo.get("dur_med_s"),
                "fs_min_hz": _hinfo.get("fs_min_hz"),
                "fs_max_hz": _hinfo.get("fs_max_hz"),
                "has_cop": bool(_hinfo.get("has_cop", False)),
                "has_grf": bool(_hinfo.get("has_grf", False)),
                "has_com": bool(_hinfo.get("has_com", False)),
                "non_harm_reason": _INTEGRATED_ONLY_REASON.get(_ds, ""),
            }
        )

    integrated_summary_df = pl.DataFrame(_int_rows)
    harmonized_dataset_summary = (
        integrated_summary_df.filter(pl.col("in_harmonized")).sort("dataset")
    )

    # Harmonized subject counts & exact 5-category health breakdown (preserving conflicts)
    _subj_health = ib.query.add_health_status(subjects, healthy_includes_community=False)
    _health_counts = {
        row["health_status"]: int(row["count"])
        for row in _subj_health["health_status"].value_counts().to_dicts()
    }
    _clin_sub = {
        row["clinical_group"]: int(row["count"])
        for row in _subj_health.filter(pl.col("health_status") == "clinical")["clinical_group"]
        .value_counts()
        .to_dicts()
    }
    n_subject_rows = int(subjects.height)
    assert (
        _health_counts.get("healthy", 0)
        + _health_counts.get("community", 0)
        + _health_counts.get("clinical", 0)
        + _health_counts.get("unknown", 0)
        + _health_counts.get("conflict", 0)
        == n_subject_rows
    ), "Health status categories must reconcile to all subject rows"

    n_subjects_with_records = int(subjects.filter(pl.col("has_retained_records")).height)
    n_subjects_unique_pool = int(subjects.filter(pl.col("subject_pool_include")).height)
    n_overlap_groups = int(subjects["overlap_group_id"].drop_nulls().n_unique())
    n_overlap_subject_rows = int(
        subjects.filter(pl.col("overlap_group_id").is_not_null()).height
    )

    _ages = subjects["age_years"].drop_nulls().to_numpy()
    n_age_reported = int(len(_ages))
    pct_age_reported = 100.0 * n_age_reported / n_subject_rows
    age_min = float(np.min(_ages))
    age_max = float(np.max(_ages))
    age_median = float(np.median(_ages))
    age_q25 = float(np.percentile(_ages, 25))
    age_q75 = float(np.percentile(_ages, 75))

    _sex_counts = {
        row["sex"]: int(row["count"])
        for row in subjects["sex"].value_counts().to_dicts()
    }
    n_female = _sex_counts.get("F", 0)
    n_male = _sex_counts.get("M", 0)
    n_sex_reported = n_female + n_male
    pct_sex_reported = 100.0 * n_sex_reported / n_subject_rows
    pct_female_of_reported = 100.0 * n_female / n_sex_reported if n_sex_reported else 0.0
    n_sex_from_gender_field = int(
        subjects.filter(
            pl.col("sex").is_not_null() & pl.col("dataset").is_in(sorted(_gender_source_datasets))
        ).height
    )

    # Record-level counts
    n_records = int(records.height)
    n_trials = int(records.filter(pl.col("grain") == "trial").height)
    n_epochs = int(records.filter(pl.col("grain") == "epoch").height)
    n_pool_include = int(records.filter(pl.col("pool_include")).height)
    n_pool_excluded = n_records - n_pool_include

    total_duration_s = float(records["duration_s"].sum())
    total_duration_h = total_duration_s / 3600.0
    _durs = records["duration_s"].drop_nulls().to_numpy()
    duration_min_s = float(np.min(_durs))
    duration_max_s = float(np.max(_durs))
    duration_median_s = float(np.median(_durs))
    duration_q25_s = float(np.percentile(_durs, 25))
    duration_q75_s = float(np.percentile(_durs, 75))
    _ds_meds = harmonized_dataset_summary["dur_med_s"].drop_nulls().to_numpy()
    ds_dur_med_min_s = float(np.min(_ds_meds))
    ds_dur_med_max_s = float(np.max(_ds_meds))

    native_fs_min_hz = float(records["native_fs_hz"].min())
    native_fs_max_hz = float(records["native_fs_hz"].max())
    harmonized_fs_hz = int(records["harmonized_fs_hz"].median())
    n_feature_columns = int(features.width)

    _vision = {
        row["vision"]: int(row["count"])
        for row in records["vision"].value_counts().to_dicts()
    }
    _surface = {
        row["surface"]: int(row["count"])
        for row in records["surface"].value_counts().to_dicts()
    }
    _lpf = {
        row["cop_lpf_status"]: int(row["count"])
        for row in records["cop_lpf_status"].value_counts().to_dicts()
    }

    # COP anatomical orientation verification coverage (reconciled to all has_cop records)
    _cop_recs = records.filter(pl.col("has_cop"))
    n_has_cop = int(_cop_recs.height)
    n_cop_orient_verified = int(
        _cop_recs.filter(
            (pl.col("cop_axis_confidence") == "verified")
            & (pl.col("cop_polarity_confidence") == "verified")
        ).height
    )
    n_cop_axis_only_verified = int(
        _cop_recs.filter(
            (pl.col("cop_axis_confidence") == "verified")
            & (pl.col("cop_polarity_confidence") != "verified")
        ).height
    )
    n_cop_axis_unverified = int(
        _cop_recs.filter(pl.col("cop_axis_confidence") != "verified").height
    )
    n_cop_polarity_unverified = int(
        _cop_recs.filter(pl.col("cop_polarity_confidence") != "verified").height
    )
    assert n_cop_orient_verified + n_cop_polarity_unverified == n_has_cop
    assert n_cop_orient_verified + n_cop_axis_only_verified + n_cop_axis_unverified == n_has_cop

    # COGv estimator x surface reconciliation (all 5,313 records)
    n_cogv_kinematic = int(records.filter(pl.col("cogv_method") == "kinematic_com_projection").height)
    n_cogv_caron_rigid = int(
        records.filter((pl.col("cogv_method") == "caron_1997") & (pl.col("surface") == "rigid")).height
    )
    n_cogv_caron_foam = int(
        records.filter((pl.col("cogv_method") == "caron_1997") & (pl.col("surface") == "foam")).height
    )
    n_cogv_caron_total = int(records.filter(pl.col("cogv_method") == "caron_1997").height)
    n_cogv_suppressed = int(
        records.filter(pl.col("cogv_method") == "not_applicable_nonrigid_surface").height
    )
    assert n_cogv_caron_rigid + n_cogv_caron_foam == n_cogv_caron_total
    assert n_cogv_kinematic + n_cogv_caron_total + n_cogv_suppressed == n_records

    n_has_cop_2d = int(records.filter(pl.col("has_cop_2d")).height)
    n_has_grf = int(records.filter(pl.col("has_grf")).height)
    n_has_grf_3d = int(records.filter(pl.col("has_grf_3d")).height)
    n_has_com = int(records.filter(pl.col("has_com")).height)
    n_cop_datasets = int(_cop_recs["dataset"].n_unique())
    n_grf_datasets = int(records.filter(pl.col("has_grf"))["dataset"].n_unique())
    n_com_datasets = int(records.filter(pl.col("has_com"))["dataset"].n_unique())

    corpus_stats = {
        "n_integrated_datasets": n_integrated_datasets,
        "n_excluded_candidates": n_excluded_candidates,
        "n_harmonized_datasets": n_harmonized_datasets,
        "n_non_harmonized_datasets": n_non_harmonized_datasets,
        "n_repositories": n_repositories,
        "n_lic_ccby": _lic_counts.get("CC-BY-4.0", 0),
        "n_lic_cc0": _lic_counts.get("CC0-1.0", 0),
        "n_lic_odcby": _lic_counts.get("ODC-BY-1.0", 0),
        "integrated_total_gb": round(integrated_total_gb, 2),
        "integrated_total_parquet_tables": _tot_pq_tables,
        "integrated_total_files": integrated_total_files,
        "integrated_total_rows_m": round(_tot_int_rows / 1e6, 1),
        "integrated_total_trials": _tot_int_trials,
        "oreilly25_doc_subjects": oreilly25_doc_subjects,
        "oreilly25_doc_trials": oreilly25_doc_trials,
        "oreilly25_undoc_trials": oreilly25_undoc_trials,
        "qc_n_recommended_include": _qc_col_counts["qc_recommended_include"],
        "qc_n_reasons": _qc_col_counts["qc_reasons"],
        "qc_n_window": _qc_col_counts["qc_window_start_s"],
        "qc_n_grf_valid": _qc_col_counts["qc_grf_valid"],
        "qc_n_cop_valid": _qc_col_counts["qc_cop_valid"],
        "qc_n_com_valid": _qc_col_counts["qc_com_valid"],
        "harmonized_total_gb": round(harmonized_total_gb, 2),
        "features_parquet_mb": round(features_parquet_mb, 2),
        "features_csv_mb": round(features_csv_mb, 2),
        "n_subject_rows": n_subject_rows,
        "n_subjects_with_records": n_subjects_with_records,
        "n_subjects_unique_pool": n_subjects_unique_pool,
        "n_overlap_groups": n_overlap_groups,
        "n_overlap_subject_rows": n_overlap_subject_rows,
        "n_subj_healthy": _health_counts.get("healthy", 0),
        "n_subj_community": _health_counts.get("community", 0),
        "n_subj_clinical": _health_counts.get("clinical", 0),
        "n_subj_clinical_disability": _clin_sub.get("community_adult_with_disability", 0),
        "n_subj_unknown": _health_counts.get("unknown", 0),
        "n_subj_conflict": _health_counts.get("conflict", 0),
        "n_age_reported": n_age_reported,
        "pct_age_reported": round(pct_age_reported, 1),
        "age_min": int(round(age_min)),
        "age_max": int(round(age_max)),
        "age_median": round(age_median, 1),
        "age_q25": round(age_q25, 1),
        "age_q75": round(age_q75, 1),
        "n_female": n_female,
        "n_male": n_male,
        "n_sex_reported": n_sex_reported,
        "n_sex_from_gender_field": n_sex_from_gender_field,
        "pct_sex_reported": round(pct_sex_reported, 1),
        "pct_female_of_reported": round(pct_female_of_reported, 1),
        "n_records": n_records,
        "n_trials": n_trials,
        "n_epochs": n_epochs,
        "n_pool_include": n_pool_include,
        "n_pool_excluded": n_pool_excluded,
        "total_duration_h": round(total_duration_h, 1),
        "duration_min_s": int(round(duration_min_s)),
        "duration_max_s": int(round(duration_max_s)),
        "ds_dur_med_min_s": round(ds_dur_med_min_s, 2),
        "ds_dur_med_max_s": int(round(ds_dur_med_max_s)),
        "duration_median_s": int(round(duration_median_s)),
        "duration_q25_s": int(round(duration_q25_s)),
        "duration_q75_s": int(round(duration_q75_s)),
        "native_fs_min_hz": int(round(native_fs_min_hz)),
        "native_fs_max_hz": int(round(native_fs_max_hz)),
        "harmonized_fs_hz": harmonized_fs_hz,
        "n_feature_columns": n_feature_columns,
        "n_vision_open": _vision.get("open", 0),
        "n_vision_closed": _vision.get("closed", 0),
        "n_vision_vr_moving": _vision.get("vr_moving", 0),
        "n_surface_rigid": _surface.get("rigid", 0),
        "n_surface_foam": _surface.get("foam", 0),
        "n_surface_other": (
            _surface.get("wobble_board", 0)
            + _surface.get("mobile_platform", 0)
            + _surface.get("rotational_platform", 0)
        ),
        "n_has_cop": n_has_cop,
        "n_cop_orient_verified": n_cop_orient_verified,
        "n_cop_axis_only_verified": n_cop_axis_only_verified,
        "n_cop_axis_unverified": n_cop_axis_unverified,
        "n_cop_polarity_unverified": n_cop_polarity_unverified,
        "n_has_cop_2d": n_has_cop_2d,
        "n_has_grf": n_has_grf,
        "n_has_grf_3d": n_has_grf_3d,
        "n_has_com": n_has_com,
        "n_cop_datasets": n_cop_datasets,
        "n_grf_datasets": n_grf_datasets,
        "n_com_datasets": n_com_datasets,
        "n_cogv_kinematic": n_cogv_kinematic,
        "n_cogv_caron_rigid": n_cogv_caron_rigid,
        "n_cogv_caron_foam": n_cogv_caron_foam,
        "n_cogv_caron_total": n_cogv_caron_total,
        "n_cogv_suppressed": n_cogv_suppressed,
        "n_lpf_newly_filtered": _lpf.get("butterworth_o4_10hz", 0),
        "n_lpf_upstream_10hz": _lpf.get("skipped_upstream_lpf_10hz", 0),
        "n_lpf_upstream_794hz": _lpf.get("skipped_upstream_lpf_7.94hz", 0),
        "n_lpf_not_applicable": _lpf.get("not_applicable", 0),
    }

    mo.output.replace(
        mo.md(
            f"### Corpus Inventory & Integrity Check\n\n"
            f"- **Integrated tier (Zenodo pinned registry):** {n_integrated_datasets} datasets, "
            f"{integrated_total_gb:.2f} GB, {_tot_pq_tables} Parquet tables ({integrated_total_files} files), "
            f"{_tot_int_rows / 1e6:.1f}M rows, {_tot_int_trials:,} trials.\n"
            f"- **Harmonized tier (v{harmonized.info.version}):** {n_harmonized_datasets} datasets, "
            f"{n_subject_rows:,} subject rows ({n_subjects_unique_pool:,} unique canonical), "
            f"{n_records:,} records ({total_duration_h:.1f} h).\n"
            f"- **COP orientation coverage:** {n_cop_orient_verified:,} verified axis+polarity, "
            f"{n_cop_axis_only_verified:,} verified axis/unverified polarity, "
            f"{n_cop_axis_unverified:,} unverified axis+polarity (`laboissiere16`).\n"
            f"- **COGv method × surface:** {n_cogv_kinematic:,} kinematic CoM projection, "
            f"{n_cogv_caron_rigid:,} Caron (rigid), {n_cogv_caron_foam:,} Caron (foam), "
            f"{n_cogv_suppressed:,} suppressed on unstable/moving surfaces."
        )
    )
    return (
        corpus_stats,
        features,
        harmonized_dataset_summary,
        integrated_summary_df,
        unverified_inputs,
        records,
        subjects,
    )


@app.cell
def _(SCRIPT_DIR, features, harmonized, hashlib, ib, json, mo, pl, records, repo_root):
    # 1. Required archived integrated-tier storage & engine benchmark artifacts (no silent fallbacks)
    if repo_root is None:
        raise FileNotFoundError(
            "Companion ihds_balance repository (with benchmarks/results/historical/2026-12-02-pre-snake-case/) "
            "is required to load the archived storage/engine benchmark JSON artifacts."
        )
    _bench_dir = repo_root / "benchmarks" / "results" / "historical" / "2026-12-02-pre-snake-case"
    _wl_path = _bench_dir / "santos16_workloads.json"
    _ly_path = _bench_dir / "santos16_layouts.json"
    if not _wl_path.is_file() or not _ly_path.is_file():
        raise FileNotFoundError(
            f"Missing required benchmark artifact(s): {_wl_path} and/or {_ly_path}."
        )
    _wl = json.loads(_wl_path.read_text(encoding="utf-8"))
    _ly = json.loads(_ly_path.read_text(encoding="utf-8"))
    _rec_map = {(r["layout"], r["reader"], r["workload"]): r for r in _wl["records"]}
    _ly_map = _ly["layouts"]
    _pub = _wl["published_check"]

    # 2. Live harmonized-release santos16 COPvelo parity check (both pre-rounding features and 0.001 mm rounded COP signals)
    _raw_bds = repo_root / "datasets" / "Santos16" / "data" / "BDSinfoCOP.txt"
    _ref_csv = SCRIPT_DIR / "reference" / "santos16_published_copvelo.csv"
    _ref_meta_path = SCRIPT_DIR / "reference" / "santos16_published_copvelo.meta.json"
    _EXPECTED_BDS_SHA256 = "735f96325a75240ac7015b6fd580d8c3698788e868747e68da31ed0179988e45"

    if _raw_bds.is_file():
        _bds_sha = hashlib.sha256(_raw_bds.read_bytes()).hexdigest()
        if _bds_sha != _EXPECTED_BDS_SHA256:
            raise RuntimeError(
                f"BDSinfoCOP.txt SHA-256 mismatch: expected {_EXPECTED_BDS_SHA256}, got {_bds_sha}"
            )
        _ref_s16 = pl.read_csv(_raw_bds, separator="\t", null_values=["NA", "NaN", ""]).select(
            [pl.col("Trial").alias("trial"), pl.col("COPvelo").alias("cop_velo_cm_s")]
        )
    elif _ref_csv.is_file() and _ref_meta_path.is_file():
        _rmeta = json.loads(_ref_meta_path.read_text(encoding="utf-8"))
        _csv_sha = hashlib.sha256(_ref_csv.read_bytes()).hexdigest()
        if _csv_sha != str(_rmeta["csv_sha256"]):
            raise RuntimeError(
                f"santos16_published_copvelo.csv SHA-256 mismatch: expected {_rmeta['csv_sha256']}, got {_csv_sha}"
            )
        _ref_s16 = pl.read_csv(_ref_csv)
    else:
        raise FileNotFoundError(
            "Missing Santos16 published COPvelo reference: expected either "
            f"{_raw_bds} or {_ref_csv} (+ .meta.json)."
        )

    _s16_joined = (
        features.filter(pl.col("dataset") == "santos16")
        .join(
            records.filter(pl.col("dataset") == "santos16").select(["record_id", "source_trial_id"]),
            on="record_id",
            how="inner",
        )
        .join(_ref_s16, left_on="source_trial_id", right_on="trial", how="inner")
    )
    _excluded_s16 = sorted(set(_ref_s16["trial"].to_list()) - set(_s16_joined["source_trial_id"].to_list()))
    assert _excluded_s16 == ["BDS00974"], f"Unexpected excluded santos16 trials: {_excluded_s16}"

    _feat_rel = (
        (_s16_joined["cop_mean_vel_2d"] / 10.0 - _s16_joined["cop_velo_cm_s"]).abs()
        / _s16_joined["cop_velo_cm_s"]
    )
    _harm_feat_max_rel = float(_feat_rel.max())
    assert _harm_feat_max_rel <= 1e-12, f"Harmonized feature parity failed: {_harm_feat_max_rel:.3e}"

    _s16_cop = harmonized.signals(
        "cop", lazy=False, record_ids=_s16_joined["record_id"].to_list()
    ).sort(["record_id", "sample"])
    _s16_recalc = _s16_cop.group_by("record_id").agg(
        (
            (pl.col("cop_ml").diff().pow(2) + pl.col("cop_ap").diff().pow(2)).sqrt().sum()
            / (pl.len() / 100.0)
        ).alias("recalc_vel_mm_s")
    )
    _s16_sig_j = _s16_joined.join(_s16_recalc, on="record_id", how="inner")
    assert _s16_sig_j.height == _s16_joined.height
    _sig_rel = (
        (_s16_sig_j["recalc_vel_mm_s"] / 10.0 - _s16_sig_j["cop_velo_cm_s"]).abs()
        / _s16_sig_j["cop_velo_cm_s"]
    )
    _harm_sig_max_rel = float(_sig_rel.max())
    assert _harm_sig_max_rel <= 5e-4, f"Rounded COP parity exceeded 0.05%: {_harm_sig_max_rel:.3e}"

    # 3. Variable set of Quijoux et al. (2021) versus their Table 7, computed live on the harmonized release by
    #    the toolkit's own benchmark script (which asserts the exact published cohort before comparing)
    import importlib.util as _ilu

    _q_path = repo_root / "benchmarks" / "verify_quijoux21_santos16.py"
    _q_spec = _ilu.spec_from_file_location("_verify_quijoux21_santos16", _q_path)
    _q_mod = _ilu.module_from_spec(_q_spec)
    _q_spec.loader.exec_module(_q_mod)
    _q_df = _q_mod.run_benchmark(
        psd_scaling="integrated", nfft=None, sda_fit_mode="chiari_independent", harmonized=harmonized
    )
    _q_with_sd = _q_df.filter(pl.col("std_diff_sd").is_not_null())
    _q_cohort = ib.select_cohort(
        harmonized, datasets="santos16", age_range=(60.0, None), vision="open", surface="rigid"
    ).df

    # Variables outside 0.25 published SD, grouped by the estimator convention that explains them
    _q_out = _q_with_sd.filter(pl.col("std_diff_sd").abs() > 0.25)
    _q_spec = _q_out.filter(pl.col("column").str.contains("total_power|energy"))
    _q_zc = _q_out.filter(pl.col("column").str.contains("zero_crossings"))
    _q_fd = _q_out.filter(pl.col("column").str.contains("fractal_dim"))
    _q_sda = _q_out.filter(pl.col("column").str.contains("sda_hs"))
    # Text claims: these four groups account for every discrepancy, and the spectral variables differ by
    # a near-constant scale factor (their SD ratios agree within a factor of two)
    assert _q_spec.height + _q_zc.height + _q_fd.height + _q_sda.height == _q_out.height
    assert (_q_zc.height, _q_fd.height) == (2, 1)
    assert _q_spec["sd_ratio"].max() / _q_spec["sd_ratio"].min() < 2.0
    _q_zc_abs = _q_zc["std_diff_sd"].abs()
    _q_sda_abs = _q_sda["std_diff_sd"].abs()

    bench_stats = {
        "quijoux_n_outside": int(_q_out.height),
        "quijoux_n_spectral": int(_q_spec.height),
        # Published-to-computed SD ratio from unrounded values, reported to the nearest ten ("about 60-fold")
        "quijoux_spectral_scale": f"{round(float((_q_spec['pub_sd'] / _q_spec['obs_sd']).median()), -1):.0f}",
        "quijoux_n_reference": int(_q_df.height),
        "quijoux_zc_sd_range": f"{_q_zc_abs.min():.1f}–{_q_zc_abs.max():.1f}",
        "quijoux_fd_sd": f"{abs(float(_q_fd['std_diff_sd'][0])):.1f}",
        "quijoux_n_sda": int(_q_sda.height),
        "quijoux_sda_sd_range": f"{_q_sda_abs.min():.1f}–{_q_sda_abs.max():.1f}",
        "quijoux_n_subjects": int(_q_cohort["subject_id"].n_unique()),
        "quijoux_n_trials": int(_q_cohort.height),
        "quijoux_n_vars": int(_q_with_sd.height),
        "quijoux_n_within": int(_q_with_sd.filter(pl.col("std_diff_sd").abs() <= 0.25).height),
        "santos16_int_trials_compared": int(_pub["trials_compared"]),
        "santos16_int_copvelo_max_rel_diff": f"{float(_pub['max_relative_difference']):.1e}",
        "santos16_harm_trials_compared": int(_s16_joined.height),
        "santos16_harm_excluded_trial": _excluded_s16[0],
        "santos16_harm_feat_max_rel_diff": f"{_harm_feat_max_rel:.1e}",
        "santos16_harm_sig_max_rel_diff": f"{_harm_sig_max_rel:.2e}",
        "santos16_harm_sig_max_rel_pct": f"{100.0 * _harm_sig_max_rel:.3f}",
        "two_tables_mb": int(round(_ly_map["two_tables"]["bytes"] / 1e6)),
        "denorm_mb": int(round(_ly_map["single"]["bytes"] / 1e6)),
        "duckdb_mb": int(round(_ly_map["duckdb_file"]["bytes"] / 1e6)),
        "decimal_mb": int(round(_ly_map["two_tables_decimal"]["bytes"] / 1e6)),
        "legacy_one_trial_min_ms": int(
            round(1000.0 * _rec_map[("legacy_single", "polars", "one_trial")]["cold_s"])
        ),
        "legacy_one_trial_max_ms": int(
            round(1000.0 * _rec_map[("legacy_single", "duckdb", "one_trial")]["cold_s"])
        ),
        "two_tables_one_trial_polars_ms": int(
            round(1000.0 * _rec_map[("two_tables", "polars", "one_trial")]["cold_s"])
        ),
        "two_tables_one_trial_duckdb_ms": int(
            round(1000.0 * _rec_map[("two_tables", "duckdb", "one_trial")]["cold_s"])
        ),
        "two_tables_counts_polars_ms": int(
            round(1000.0 * _rec_map[("two_tables", "polars", "counts")]["cold_s"])
        ),
        "two_tables_counts_pandas_ms": int(
            round(1000.0 * _rec_map[("two_tables", "pandas", "counts")]["cold_s"])
        ),
        "denorm_counts_pandas_s": round(
            _rec_map[("single", "pandas", "counts")]["cold_s"], 1
        ),
        "two_tables_peak_polars_gib": round(
            _rec_map[("two_tables", "polars", "load_all")]["peak_extra_MiB"] / 1024.0, 1
        ),
        "denorm_peak_polars_gib": round(
            _rec_map[("single", "polars", "load_all")]["peak_extra_MiB"] / 1024.0, 1
        ),
        "two_tables_peak_pandas_gib": round(
            _rec_map[("two_tables", "pandas", "load_all")]["peak_extra_MiB"] / 1024.0, 1
        ),
        "denorm_peak_pandas_gib": round(
            _rec_map[("single", "pandas", "load_all")]["peak_extra_MiB"] / 1024.0, 1
        ),
        "two_tables_features_duckdb_ms": int(
            round(1000.0 * _rec_map[("two_tables", "duckdb", "features")]["cold_s"])
        ),
        "two_tables_features_polars_ms": int(
            round(1000.0 * _rec_map[("two_tables", "polars", "features")]["cold_s"])
        ),
    }

    mo.output.replace(
        mo.md(
            "### `santos16` Published `COPvelo` Parity (By Tier & Processing Stage)\n\n"
            f"- **Integrated/native tier (archived benchmark):** {bench_stats['santos16_int_trials_compared']:,} trials, "
            f"max rel. diff `{bench_stats['santos16_int_copvelo_max_rel_diff']}`.\n"
            f"- **Harmonized `features.parquet` (pre-rounding):** {bench_stats['santos16_harm_trials_compared']:,} trials "
            f"(`{bench_stats['santos16_harm_excluded_trial']}` excluded as `duplicate_trial`), "
            f"max rel. diff `{bench_stats['santos16_harm_feat_max_rel_diff']}`.\n"
            f"- **Harmonized `cop_signals.parquet` (0.001 mm rounded, recalculated):** "
            f"{bench_stats['santos16_harm_trials_compared']:,} trials, "
            f"max rel. diff `{bench_stats['santos16_harm_sig_max_rel_diff']}` ({bench_stats['santos16_harm_sig_max_rel_pct']}%)."
        )
    )
    return (bench_stats,)


@app.cell
def _(features, harmonized, ib, mo, overlap_registry, pl, records, repo_root):
    # --- Technical Validation & Cross-Dataset Usage Demonstrations ---

    # 1. Multimodal COP-CoM alignment verification (santos17, mangalam25, engel25)
    mm_alignment = (
        records.filter(pl.col("has_cop") & pl.col("has_com"))
        .group_by("dataset")
        .agg(
            pl.len().alias("n_records"),
            pl.col("cop_com_corr_ap").median().alias("med_r_ap"),
            pl.col("cop_com_corr_ap").quantile(0.25).alias("q25_r_ap"),
            pl.col("cop_com_corr_ap").quantile(0.75).alias("q75_r_ap"),
            pl.col("cop_com_corr_ml").median().alias("med_r_ml"),
            pl.col("cop_com_lag_s").median().alias("med_lag_s"),
            pl.col("cop_com_lag_s").quantile(0.10).alias("p10_lag_s"),
            pl.col("cop_com_lag_s").quantile(0.90).alias("p90_lag_s"),
        )
        .sort("dataset")
    )
    _mm_map = {r["dataset"]: r for r in mm_alignment.to_dicts()}
    from ihds_balance.protocol import LAB_FAMILY_MAP as _ibp_labs

    # 2. Overlap-purged Leave-One-Dataset-Out (LODO) CV verification + explicit disjointness assertion
    _all_undup = ib.filter_records(harmonized, deduplicate_overlaps="none")
    _agg_lodo = ib.aggregate_by_subject(
        _all_undup, by=("dataset", "vision", "surface"), agg="median"
    )
    lodo_folds = ib.leave_one_dataset_out(_agg_lodo, target_col="health_status")
    _lodo_canon = _agg_lodo.select(
        pl.coalesce(pl.col("overlap_group_id"), pl.col("subject_id")).alias("pk")
    )["pk"].to_list()
    for _fold in lodo_folds:
        _train_keys = {_lodo_canon[int(i)] for i in _fold.train_indices}
        _test_keys = {_lodo_canon[int(i)] for i in _fold.test_indices}
        _shared_keys = _train_keys & _test_keys
        assert not _shared_keys, (
            f"LODO fold {_fold.test_dataset!r} leaked canonical person(s): {sorted(_shared_keys)}"
        )
    _lodo_purged_map = {f.test_dataset: int(f.n_purged_overlap) for f in lodo_folds}
    _n_overlap_trial_pairs = sum(
        int(entry.get("n_trials", 0)) for entry in overlap_registry.get("confirmed_overlaps", [])
    )

    # 3. Clean paired within-subject sensory contrasts:
    #    - Romberg quotient (EC/EO on rigid surface; restrict streepey21 to silent WON/ECN
    #      and boari21 to ON-medication via attach_integrated_covariates for clean protocol matching)
    _rq_base = ib.filter_records(
        harmonized, surface="rigid", modalities=["cop_2d"], deduplicate_overlaps="pool_include"
    ).filter(
        ~((pl.col("dataset") == "streepey21") & (~pl.col("condition_raw").is_in(["WON", "ECN"])))
    )
    _rq_boari_mask = pl.col("dataset") == "boari21"
    _rq_other = _rq_base.filter(~_rq_boari_mask).with_columns(
        pl.lit("na").alias("medication_state")
    )
    _rq_boari, _ = ib.attach_integrated_covariates(
        _rq_base.filter(_rq_boari_mask),
        covariates=("medication_state",),
        repo_root=repo_root,
        download=True,
        require_verified=True,
    )
    _rq_boari_on = _rq_boari.filter(pl.col("medication_state") == "on")
    _rq_clean = pl.concat([_rq_other, _rq_boari_on], how="vertical_relaxed")
    romberg_df = ib.romberg_quotient(
        _rq_clean,
        feature_cols=["cop_mean_vel_2d", "cop_ellipse_area_95"],
        by=("dataset", "surface", "medication_state"),
    ).sort(["dataset", "person_key"])
    romberg_by_ds = (
        romberg_df.group_by("dataset")
        .agg(
            pl.len().alias("n_subjects"),
            pl.col("cop_mean_vel_2d_romberg").median().alias("med_rq_vel"),
            pl.col("cop_mean_vel_2d_romberg").quantile(0.25).alias("q25_rq_vel"),
            pl.col("cop_mean_vel_2d_romberg").quantile(0.75).alias("q75_rq_vel"),
            pl.col("cop_ellipse_area_95_romberg").median().alias("med_rq_area"),
        )
        .sort(["med_rq_vel", "dataset"])
    )

    #    - Surface ratio (foam/rigid, eyes open; boari21 ON-medication)
    _sr_base = ib.filter_records(
        harmonized, vision="open", modalities=["cop_2d"], deduplicate_overlaps="pool_include"
    )
    _sr_other = _sr_base.filter(pl.col("dataset") != "boari21").with_columns(
        pl.lit("na").alias("medication_state")
    )
    _sr_boari, _ = ib.attach_integrated_covariates(
        _sr_base.filter(pl.col("dataset") == "boari21"),
        covariates=("medication_state",),
        repo_root=repo_root,
        download=True,
        require_verified=True,
    )
    _sr_boari_on = _sr_boari.filter(pl.col("medication_state") == "on")
    _sr_clean = pl.concat([_sr_other, _sr_boari_on], how="vertical_relaxed")
    surface_ratio_df = ib.surface_ratio(
        _sr_clean,
        feature_cols=["cop_mean_vel_2d", "cop_ellipse_area_95"],
        by=("dataset", "vision", "medication_state"),
    ).sort(["dataset", "person_key"])
    surface_ratio_by_ds = (
        surface_ratio_df.group_by("dataset")
        .agg(
            pl.len().alias("n_subjects"),
            pl.col("cop_mean_vel_2d_surface_ratio").median().alias("med_sr_vel"),
            pl.col("cop_mean_vel_2d_surface_ratio").quantile(0.25).alias("q25_sr_vel"),
            pl.col("cop_mean_vel_2d_surface_ratio").quantile(0.75).alias("q75_sr_vel"),
            pl.col("cop_ellipse_area_95_surface_ratio").median().alias("med_sr_area"),
        )
        .sort(["med_sr_vel", "dataset"])
    )

    # 4. Multi-dataset REML+HKSJ IPD pooling & matched 20 s duration windowing (+ window-position sensitivity)
    # Single-task baseline conditions come from the toolkit (ib.EO_RIGID_BASELINE_CONDITIONS)
    eo_healthy_baseline = ib.filter_records(
        harmonized,
        health_status="healthy",
        healthy_includes_community=False,
        baseline_only=True,
        vision="open",
        surface="rigid",
        modalities=["cop_2d"],
        deduplicate_overlaps="pool_include",
    )
    eo_comm_baseline = ib.filter_records(
        harmonized,
        health_status="healthy",
        healthy_includes_community=True,
        baseline_only=True,
        vision="open",
        surface="rigid",
        modalities=["cop_2d"],
        deduplicate_overlaps="pool_include",
    )

    rep_vel_healthy = ib.assess_cohort_confidence(
        eo_healthy_baseline,
        "cop_mean_vel_2d",
        log_scale=True,
        tau2_method="reml",
        min_subjects_per_dataset=5,
    )
    rep_area_unmatched = ib.assess_cohort_confidence(
        eo_healthy_baseline,
        "cop_ellipse_area_95",
        log_scale=True,
        tau2_method="reml",
        min_subjects_per_dataset=5,
    )

    _cop_base = harmonized.signals(
        "cop", lazy=False, record_ids=eo_healthy_baseline["record_id"].to_list()
    )
    _win_cols = [
        "record_id",
        "dataset",
        "subject_id",
        "overlap_group_id",
        "vision",
        "surface",
        "condition_raw",
        "clinical_group",
        "age_years",
        "sex",
        "is_upsampled",
    ]
    win20_baseline = ib.compute_windowed_features(
        eo_healthy_baseline.select(_win_cols),
        _cop_base,
        window_s=20.0,
        mode="first",
        preset="core",
    )
    win20_center = ib.compute_windowed_features(
        eo_healthy_baseline.select(_win_cols),
        _cop_base,
        window_s=20.0,
        mode="center",
        preset="core",
    )
    win20_end = ib.compute_windowed_features(
        eo_healthy_baseline.select(_win_cols),
        _cop_base,
        window_s=20.0,
        mode="end",
        preset="core",
    )
    rep_area_matched = ib.assess_cohort_confidence(
        win20_baseline,
        "cop_ellipse_area_95",
        log_scale=True,
        tau2_method="reml",
        min_subjects_per_dataset=5,
    )
    rep_area_center = ib.assess_cohort_confidence(
        win20_center,
        "cop_ellipse_area_95",
        log_scale=True,
        tau2_method="reml",
        min_subjects_per_dataset=5,
    )
    rep_area_end = ib.assess_cohort_confidence(
        win20_end,
        "cop_ellipse_area_95",
        log_scale=True,
        tau2_method="reml",
        min_subjects_per_dataset=5,
    )
    rep_vel_matched = ib.assess_cohort_confidence(
        win20_baseline,
        "cop_mean_vel_2d",
        log_scale=True,
        tau2_method="reml",
        min_subjects_per_dataset=5,
    )

    # 5. Representative santos16 older participant (age >= 60, matching Fig. 3e and the Quijoux benchmark):
    #    the participant whose per-condition median areas lie closest to the cohort medians. The displayed
    #    record is that participant's trial nearest their own condition median (not simply the first trial,
    #    which can be an atypical repetition).
    _cond_grp = ["subject_id", "vision", "surface"]
    _s16_old = (
        features.filter(
            (pl.col("dataset") == "santos16") & (pl.col("age_years") >= 60) & pl.col("pool_include")
        )
        .with_columns(
            (pl.col("cop_ellipse_area_95") - pl.col("cop_ellipse_area_95").median().over(_cond_grp))
            .abs()
            .alias("_area_dev")
        )
        .sort([*_cond_grp, "_area_dev", "record_id"])
    )
    _s16_piv = _s16_old.group_by(_cond_grp, maintain_order=True).agg(
        pl.col("cop_mean_vel_2d").median().alias("vel"),
        pl.col("cop_ellipse_area_95").median().alias("area"),
        pl.col("record_id").first().alias("rid"),
    )
    _eo_r = _s16_piv.filter(
        (pl.col("vision") == "open") & (pl.col("surface") == "rigid")
    ).rename({"vel": "vel_eo_r", "area": "area_eo_r", "rid": "rid_eo_r"})
    _ec_f = _s16_piv.filter(
        (pl.col("vision") == "closed") & (pl.col("surface") == "foam")
    ).rename({"vel": "vel_ec_f", "area": "area_ec_f", "rid": "rid_ec_f"})
    _s16_paired = _eo_r.join(_ec_f, on="subject_id")
    _emp_med_eo_r = float(_s16_paired["area_eo_r"].median())
    _emp_med_ec_f = float(_s16_paired["area_ec_f"].median())
    _rep_subj = (
        _s16_paired.with_columns(
            (
                (pl.col("area_eo_r") - _emp_med_eo_r).abs() / _emp_med_eo_r
                + (pl.col("area_ec_f") - _emp_med_ec_f).abs() / _emp_med_ec_f
            ).alias("dist")
        )
        .sort(["dist", "subject_id"])
        .row(0, named=True)
    )
    sample_pair_meta = {
        "subject_id": str(_rep_subj["subject_id"]),
        "rid_eo_rigid": str(_rep_subj["rid_eo_r"]),
        "rid_ec_foam": str(_rep_subj["rid_ec_f"]),
        "n_older_paired": int(_s16_paired.height),
        "emp_med_area_eo_rigid": round(_emp_med_eo_r, 1),
        "emp_med_area_ec_foam": round(_emp_med_ec_f, 1),
    }

    # 6. Fig. 3e exact cohort composition counts (deterministic subject-level audit)
    #    Reference (non-clinical) strata use single-task baseline conditions only
    _eo_fig3e = ib.filter_records(
        harmonized,
        baseline_only=True,
        vision="open",
        surface="rigid",
        modalities=["cop_2d"],
        deduplicate_overlaps="pool_include",
    )
    _f3e_young = (
        _eo_fig3e.filter(
            (pl.col("clinical_group").is_in(["healthy", "community_adult"]))
            & (pl.col("age_years") < 40.0)
        )
        .group_by("subject_id")
        .agg(pl.col("clinical_group").first().alias("cg"))
    )
    _f3e_older = (
        _eo_fig3e.filter(
            (pl.col("clinical_group").is_in(["healthy", "community_adult", "elderly_nonfaller"]))
            & ((pl.col("age_years") >= 60.0) | (pl.col("clinical_group") == "elderly_nonfaller"))
        )
        .group_by("subject_id")
        .agg(pl.col("age_years").first().alias("age"), pl.col("clinical_group").first().alias("cg"))
    )

    # Same selection without the single-task baseline restriction (reported for comparison)
    _eo_healthy_broad = ib.filter_records(
        harmonized,
        health_status="healthy",
        vision="open",
        surface="rigid",
        modalities=["cop_2d"],
        deduplicate_overlaps="pool_include",
    )
    _area_full = float(rep_area_unmatched.pooled_estimate)
    _area_first20 = float(rep_area_matched.pooled_estimate)

    analysis_stats = {
        "example_broad_records": int(_eo_healthy_broad.height),
        "example_broad_n": int(_eo_healthy_broad["subject_id"].n_unique()),
        "pool_dur_min_s": float(eo_healthy_baseline["duration_s"].min()),
        "pool_dur_max_s": float(eo_healthy_baseline["duration_s"].max()),
        "pool_area_first20_reduction_pct": round(100.0 * (1.0 - _area_first20 / _area_full)),
        "pool_area_full_inflation_pct": round(100.0 * (_area_full / _area_first20 - 1.0)),
        "mm_santos17_n": int(_mm_map["santos17"]["n_records"]),
        "mm_santos17_r_ap": round(float(_mm_map["santos17"]["med_r_ap"]), 2),
        "mm_santos17_r_ml": round(float(_mm_map["santos17"]["med_r_ml"]), 2),
        "mm_santos17_lag_s": round(float(_mm_map["santos17"]["med_lag_s"]), 2),
        "mm_mangalam25_n": int(_mm_map["mangalam25"]["n_records"]),
        "mm_mangalam25_r_ap": round(float(_mm_map["mangalam25"]["med_r_ap"]), 2),
        "mm_mangalam25_r_ml": round(float(_mm_map["mangalam25"]["med_r_ml"]), 2),
        "mm_mangalam25_lag_s": round(float(_mm_map["mangalam25"]["med_lag_s"]), 2),
        "mm_engel25_n": int(_mm_map["engel25"]["n_records"]),
        "mm_engel25_r_ap": round(float(_mm_map["engel25"]["med_r_ap"]), 2),
        "mm_engel25_r_ml": round(float(_mm_map["engel25"]["med_r_ml"]), 2),
        "mm_engel25_lag_s": round(float(_mm_map["engel25"]["med_lag_s"]), 2),
        # Records per dataset before the pipeline's COP-CoM quality control (denominators of the alignment summary)
        **{
            f"mm_{_ds}_total": int(records.filter(pl.col("dataset") == _ds).height)
            for _ds in ("santos17", "mangalam25", "engel25")
        },
        # Independent laboratories behind the paired sensory contrasts (same-laboratory datasets count once)
        "rq_n_labs": len({_ibp_labs.get(_d, _d) for _d in romberg_by_ds["dataset"].to_list()}),
        "sr_n_labs": len({_ibp_labs.get(_d, _d) for _d in surface_ratio_by_ds["dataset"].to_list()}),
        "lodo_n_folds": len(lodo_folds),
        "lodo_purged_audiffren16": _lodo_purged_map.get("audiffren16", 0),
        "lodo_purged_bargiotas21": _lodo_purged_map.get("bargiotas21", 0),
        "n_overlap_trial_pairs": _n_overlap_trial_pairs,
        "rq_n_datasets": int(romberg_by_ds.height),
        "rq_n_subjects": int(romberg_df.height),
        "rq_vel_median": round(float(romberg_df["cop_mean_vel_2d_romberg"].median()), 2),
        "rq_vel_q25": round(float(romberg_df["cop_mean_vel_2d_romberg"].quantile(0.25)), 2),
        "rq_vel_q75": round(float(romberg_df["cop_mean_vel_2d_romberg"].quantile(0.75)), 2),
        "sr_n_datasets": int(surface_ratio_by_ds.height),
        "sr_n_subjects": int(surface_ratio_df.height),
        "sr_vel_median": round(float(surface_ratio_df["cop_mean_vel_2d_surface_ratio"].median()), 2),
        "sr_vel_q25": round(float(surface_ratio_df["cop_mean_vel_2d_surface_ratio"].quantile(0.25)), 2),
        "sr_vel_q75": round(float(surface_ratio_df["cop_mean_vel_2d_surface_ratio"].quantile(0.75)), 2),
        "pool_vel_k": int(rep_vel_healthy.n_datasets),
        "pool_vel_n": int(rep_vel_healthy.n_unique_persons),
        "pool_vel_records": int(eo_healthy_baseline.height),
        "pool_vel_est": round(float(rep_vel_healthy.pooled_estimate), 2),
        "pool_vel_ci_lo": round(float(rep_vel_healthy.ci95[0]), 2),
        "pool_vel_ci_hi": round(float(rep_vel_healthy.ci95[1]), 2),
        "pool_vel_pi_lo": round(float(rep_vel_healthy.pi95[0]), 2),
        "pool_vel_pi_hi": round(float(rep_vel_healthy.pi95[1]), 2),
        "pool_vel_i2": round(float(rep_vel_healthy.i2_pct), 1),
        "pool_vel_tau_ratio": round(float(rep_vel_healthy.tau_over_within_sd), 2),
        "pool_vel_20s_est": round(float(rep_vel_matched.pooled_estimate), 2),
        "pool_area_unmatched_est": round(float(rep_area_unmatched.pooled_estimate), 1),
        "pool_area_unmatched_ci_lo": round(float(rep_area_unmatched.ci95[0]), 1),
        "pool_area_unmatched_ci_hi": round(float(rep_area_unmatched.ci95[1]), 1),
        "pool_area_unmatched_tau": round(float(rep_area_unmatched.tau_over_within_sd), 2),
        "pool_area_unmatched_i2": round(float(rep_area_unmatched.i2_pct), 1),
        "pool_area_matched_est": round(float(rep_area_matched.pooled_estimate), 1),
        "pool_area_matched_ci_lo": round(float(rep_area_matched.ci95[0]), 1),
        "pool_area_matched_ci_hi": round(float(rep_area_matched.ci95[1]), 1),
        "pool_area_matched_tau": round(float(rep_area_matched.tau_over_within_sd), 2),
        "pool_area_matched_i2": round(float(rep_area_matched.i2_pct), 1),
        "pool_area_center_est": round(float(rep_area_center.pooled_estimate), 1),
        "pool_area_end_est": round(float(rep_area_end.pooled_estimate), 1),
        "fig3e_young_n": int(_f3e_young.height),
        "fig3e_young_healthy_n": int(_f3e_young.filter(pl.col("cg") == "healthy").height),
        "fig3e_young_comm_n": int(_f3e_young.filter(pl.col("cg") == "community_adult").height),
        "fig3e_older_n": int(_f3e_older.height),
        "fig3e_older_aged_n": int(_f3e_older.filter(pl.col("age").is_not_null()).height),
        "fig3e_older_noage_nonfaller_n": int(_f3e_older.filter(pl.col("age").is_null()).height),
    }

    mo.output.replace(
        mo.md(
            "### Multi-Dataset Validation & Pooling Summary\n\n"
            f"- **Baseline EO rigid COP velocity (REML+HKSJ):** $k = {analysis_stats['pool_vel_k']}$, "
            f"$N = {analysis_stats['pool_vel_n']}$ ({analysis_stats['pool_vel_records']} records) → "
            f"**{analysis_stats['pool_vel_est']:.2f} mm/s** (95% CI {analysis_stats['pool_vel_ci_lo']:.2f}–{analysis_stats['pool_vel_ci_hi']:.2f}, "
            f"$I^2 = {analysis_stats['pool_vel_i2']:.1f}\\%$, $\\tau/\\sigma = {analysis_stats['pool_vel_tau_ratio']:.2f}$).\n"
            f"- **Duration-windowed 95% ellipse area:** unmatched full = {analysis_stats['pool_area_unmatched_est']:.1f} mm²; "
            f"first 20 s = {analysis_stats['pool_area_matched_est']:.1f} mm²; "
            f"center 20 s = {analysis_stats['pool_area_center_est']:.1f} mm²; "
            f"end 20 s = {analysis_stats['pool_area_end_est']:.1f} mm².\n"
            f"- **LODO CV disjointness:** asserted zero shared canonical persons across all {analysis_stats['lodo_n_folds']} folds.\n"
            f"- **Representative older adult (`santos16`, $N = {sample_pair_meta['n_older_paired']}$):** "
            f"`{sample_pair_meta['subject_id']}` (`{sample_pair_meta['rid_eo_rigid']}`, `{sample_pair_meta['rid_ec_foam']}`)."
        )
    )
    return (
        analysis_stats,
        eo_comm_baseline,
        eo_healthy_baseline,
        mm_alignment,
        rep_area_matched,
        rep_area_unmatched,
        rep_vel_healthy,
        rep_vel_matched,
        romberg_by_ds,
        romberg_df,
        sample_pair_meta,
        surface_ratio_by_ds,
        surface_ratio_df,
    )


@app.cell
def _(
    FIGURES_DIR,
    PDF_SAVE_META,
    SVG_SAVE_META,
    TABLES_DIR,
    eo_healthy_baseline,
    mo,
    np,
    pl,
    plt,
    rep_vel_healthy,
    sp_optimize,
    sp_stats,
):
    # Exploratory dataset-level meta-regression: do the acquisition descriptors recorded for every harmonized
    # record explain the between-dataset heterogeneity of baseline screened-healthy EO rigid mean COP velocity?
    # Full-trial COP ellipse area is omitted here because it is mechanically duration-dependent (assessed
    # directly within-study via matched 20 s windowing) and duration co-varies with native sampling rate.
    # Two-stage model on the analysis (log) scale: y_i = b0 + b1 * x_i + u_i + e_i, u_i ~ N(0, tau^2),
    # e_i ~ N(0, v_i); REML tau^2; modified Knapp-Hartung inference (t distribution, k - p d.f.).
    _ds = rep_vel_healthy.dataset_table.sort("dataset")["dataset"].to_list()
    _k = len(_ds)
    _mod = (
        eo_healthy_baseline.filter(pl.col("dataset").is_in(_ds))
        .group_by("dataset")
        .agg(
            pl.col("native_fs_hz").first(),
            pl.col("native_fs_hz").n_unique().alias("n_fs"),
            pl.col("cop_lpf_status").first(),
            pl.col("cop_lpf_status").n_unique().alias("n_lpf"),
            pl.col("duration_s").median().alias("dur_med_s"),
        )
        .sort("dataset")
    )
    assert _mod["dataset"].to_list() == _ds
    assert int(_mod["n_fs"].max()) == 1 and int(_mod["n_lpf"].max()) == 1  # moderators are dataset-level constants

    def _reml_metareg(y, v, X):
        k, p = X.shape
        scale = float(np.var(y, ddof=1) + np.mean(v))

        def _fit(t2):
            w = 1.0 / (v + t2)
            xtw = X.T * w
            a = xtw @ X
            b = np.linalg.solve(a, xtw @ y)
            return w, a, b, y - X @ b

        def _nll(t2n):
            w, a, _b, r = _fit(t2n * scale)
            return 0.5 * (
                float(np.sum(np.log(v + t2n * scale))) + float(np.linalg.slogdet(a)[1]) + float(np.sum(w * r * r))
            )

        res = sp_optimize.minimize_scalar(_nll, bounds=(0.0, 100.0), method="bounded", options={"xatol": 1e-12})
        t2 = 0.0 if _nll(0.0) <= _nll(float(res.x)) else float(res.x) * scale
        w, a, b, r = _fit(t2)
        s2 = max(1.0, float(np.sum(w * r * r)) / (k - p))  # modified Knapp-Hartung scale factor
        se = np.sqrt(np.diag(np.linalg.inv(a)) * s2)
        tcrit = float(sp_stats.t.ppf(0.975, k - p))
        w0 = 1.0 / v
        proj = np.diag(w0) - (w0[:, None] * X) @ np.linalg.inv((X.T * w0) @ X) @ (X.T * w0)
        return {
            "tau2": t2,
            "b": b,
            "lo": b - tcrit * se,
            "hi": b + tcrit * se,
            "p": 2.0 * sp_stats.t.sf(np.abs(b / se), k - p),
            "i2": 100.0 * t2 / (t2 + (k - p) / float(np.trace(proj))),
        }

    _fs_hz = _mod["native_fs_hz"].to_numpy()
    _up = _mod["cop_lpf_status"].str.starts_with("skipped_upstream").cast(pl.Float64).to_numpy()
    _dur = _mod["dur_med_s"].to_numpy()
    _specs = (
        ("fs", "Native sampling frequency", r"per tenfold increase ($\log_{10}\text{ Hz}$)", np.log10(_fs_hz)),
        ("lpf", "Upstream low-pass filtering", f"filtered upstream ({int(_up.sum())}) vs. filtered here ({int(_k - _up.sum())})", _up),
        ("dur", "Median recording duration", r"per tenfold increase ($\log_{10}\text{ s}$)", np.log10(_dur)),
    )
    metareg_stats = {"k": _k, "n_upstream": int(_up.sum())}

    def _pfmt(_p):
        # Two decimals, three when a two-decimal value would hide which side of 0.05 the P value falls on
        return f"{_p:.3f}" if _p < 0.095 else f"{_p:.2f}"

    _dt = rep_vel_healthy.dataset_table.sort("dataset")
    assert _dt["dataset"].to_list() == _ds
    _y = _dt["mean_analysis_scale"].to_numpy()
    _v = _dt["var_mean"].to_numpy()
    _null = _reml_metareg(_y, _v, np.ones((_k, 1)))
    # The intercept-only fit must reproduce the toolkit's pooled model
    assert abs(_null["tau2"] - float(rep_vel_healthy.tau2_analysis_scale)) < 1e-5 * max(
        1.0, float(rep_vel_healthy.tau2_analysis_scale)
    )
    assert abs(_null["i2"] - float(rep_vel_healthy.i2_pct)) < 1e-3

    _fits = {}
    _st = {"null_tau2": float(_null["tau2"]), "null_i2": float(_null["i2"])}
    _rows = [f"| Intercept only | — | — | — | {_null['tau2']:.3f} | — | {_null['i2']:.1f} |"]
    for _key, _label, _coding, _x in _specs:
        _m = _reml_metareg(_y, _v, np.column_stack([np.ones(_k), _x]))
        _r2 = 100.0 * max(0.0, 1.0 - _m["tau2"] / _null["tau2"])
        _fits[_key] = (_x, _m)
        _st[_key] = {
            "ratio": float(np.exp(_m["b"][1])),
            "ci_lo": float(np.exp(_m["lo"][1])),
            "ci_hi": float(np.exp(_m["hi"][1])),
            "p": float(_m["p"][1]),
            "p_str": _pfmt(float(_m["p"][1])),
            "tau2": float(_m["tau2"]),
            "r2": float(_r2),
            "i2": float(_m["i2"]),
        }
        _rows.append(
            f"| {_label} | {_coding} | {np.exp(_m['b'][1]):.2f} ({np.exp(_m['lo'][1]):.2f}–{np.exp(_m['hi'][1]):.2f}) "
            f"| {_pfmt(float(_m['p'][1]))} | {_m['tau2']:.3f} | {_r2:.0f} | {_m['i2']:.1f} |"
        )
    _st["max_r2"] = max(_st[_key]["r2"] for _key, *_rest in _specs)
    _st["min_p"] = min(_st[_key]["p"] for _key, *_rest in _specs)
    _st["min_p_str"] = _pfmt(_st["min_p"])
    metareg_stats["vel"] = _st

    _tbl = "\n".join(
        [
            "<!-- AUTO-GENERATED BY paper/paper_notebook.py — DO NOT EDIT BY HAND -->",
            "",
            "| Moderator | Coding | Ratio (95% CI) | *P* | Residual $\\tau^2$ | $R^2$ (%) | Residual $I^2$ (%) |",
            "|---|---|---:|---:|---:|---:|---:|",
            *_rows,
            "",
            ": Exploratory univariable meta-regressions of screened-healthy baseline eyes-open, rigid-surface "
            "mean COP velocity on dataset-level acquisition descriptors "
            "($k = {{< var analysis.pool_vel_k >}}$ datasets, $N = {{< var analysis.pool_vel_n >}}$ participants). "
            "Each row is a separate random-effects model on the log scale (REML $\\tau^2$; modified Knapp–Hartung 95% CI "
            "and two-sided *P* with $k - 2$ degrees of freedom, unadjusted for multiple testing across the three "
            "exploratory models). Ratio is the multiplicative change in the dataset geometric mean of velocity per unit "
            "of the coded moderator; $R^2$ is the proportion of the intercept-only $\\tau^2$ explained (truncated at zero). "
            "{#tbl-supp-metaregression tbl-colwidths=\"[22,28,16,6,10,8,10]\"}",
            "",
        ]
    )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "tbl_supp_metaregression.qmd").write_text(_tbl, encoding="utf-8")

    # Deterministic small horizontal dodging for coincident/near-coincident x values so all 9 studies remain legible
    def _dodge_x(_xvals, *, is_log: bool, tol: float, step: float):
        _xv = np.asarray(_xvals, dtype=float)
        _ref = np.log10(_xv) if is_log else _xv.copy()
        _order = np.argsort(_ref, kind="mergesort")
        _out = _ref.copy()
        _clusters: list[list[int]] = []
        for _idx in _order:
            if not _clusters or abs(_ref[_idx] - _ref[_clusters[-1][0]]) > tol:
                _clusters.append([int(_idx)])
            else:
                _clusters[-1].append(int(_idx))
        for _cl in _clusters:
            if len(_cl) <= 1:
                continue
            # Order within a cluster by outcome value so neighboring error bars separate cleanly
            _cl_sorted = sorted(_cl, key=lambda i: float(_y[i]))
            _mid = 0.5 * (len(_cl_sorted) - 1)
            for _pos, _idx in enumerate(_cl_sorted):
                _out[_idx] = _ref[_idx] + (_pos - _mid) * step
        return 10.0**_out if is_log else _out

    # Supplementary figure (1 x 3 at final size: 180 mm wide)
    _fig, _axes = plt.subplots(1, 3, figsize=(7.09, 2.55), sharey=True)
    _cols = (
        ("fs", "Native sampling frequency", "Native sampling frequency (Hz)", _fs_hz, (50, 100, 1000), 0.02, 0.038),
        ("lpf", "Upstream low-pass filtering", "", _up, None, 0.05, 0.065),
        ("dur", "Median recording duration", "Median recording duration (s)", _dur, (30, 60, 100, 300), 0.02, 0.032),
    )
    _est = np.exp(_y)
    _ci_lo = np.exp(_y - 1.96 * np.sqrt(_v))
    _ci_hi = np.exp(_y + 1.96 * np.sqrt(_v))
    for _ci, (_key, _title, _xlabel, _xraw, _xticks, _tol, _step) in enumerate(_cols):
        _ax = _axes[_ci]
        _is_log = _xticks is not None
        _x, _m = _fits[_key]
        _xplot = _dodge_x(_xraw, is_log=_is_log, tol=_tol, step=_step)
        _ax.errorbar(
            _xplot, _est, yerr=[_est - _ci_lo, _ci_hi - _est], fmt="o", ms=4.2, color="#2563eb",
            ecolor="#2563eb", elinewidth=0.9, capsize=1.8, markeredgecolor="white", markeredgewidth=0.4, zorder=3,
        )
        _xg = np.linspace(float(_x.min()), float(_x.max()), 50)
        _line = np.exp(_m["b"][0] + _m["b"][1] * _xg)
        _ax.plot(10.0**_xg if _is_log else _xg, _line, color="#e64b35", lw=1.1, ls="--", zorder=2)
        if _is_log:
            _ax.set_xscale("log")
            _ax.set_xticks(list(_xticks))
            _ax.set_xticklabels([f"{_t:,}" for _t in _xticks])
            _ax.xaxis.set_minor_formatter(plt.NullFormatter())
            _ax.set_xlim(0.72 * float(_xraw.min()), 1.38 * float(_xraw.max()))
            _ax.set_xlabel(_xlabel, fontsize=6.5)
        else:
            _ax.set_xlim(-0.55, 1.55)
            _ax.set_xticks([0, 1])
            _ax.set_xticklabels(["Filtered here\n(10 Hz)", "Filtered upstream\n(≤10 Hz)"])
        _ax.set_yscale("log")
        _ax.set_ylim(3.8, 45.0)
        _ax.set_yticks([5, 10, 20, 40])
        _ax.set_yticklabels(["5", "10", "20", "40"])
        _ax.yaxis.set_minor_formatter(plt.NullFormatter())
        _ax.tick_params(labelsize=6.0, length=2.5, width=0.6)
        _ax.set_title(f"{'abc'[_ci]}  {_title}", loc="left", fontsize=7.0, fontweight="bold")
        _stv = metareg_stats["vel"][_key]
        _ax.text(
            0.04, 0.97,
            f"ratio {_stv['ratio']:.2f} ({_stv['ci_lo']:.2f}–{_stv['ci_hi']:.2f})\n$P$ = {_stv['p_str']}, $R^2$ = {_stv['r2']:.0f}%",
            transform=_ax.transAxes, fontsize=5.8, va="top", ha="left", color="#334155",
        )
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.grid(True, which="major", alpha=0.22, lw=0.5)
    _axes[0].set_ylabel("Dataset mean COP velocity (mm/s)", fontsize=6.5)
    _fig.tight_layout(pad=0.4, w_pad=1.0)
    fig_metareg_png = FIGURES_DIR / "fig_supp_metaregression.png"
    _fig.savefig(FIGURES_DIR / "fig_supp_metaregression.pdf", metadata=PDF_SAVE_META)
    _fig.savefig(FIGURES_DIR / "fig_supp_metaregression.svg", metadata=SVG_SAVE_META)
    _fig.savefig(fig_metareg_png, dpi=300)
    plt.close(_fig)
    mo.output.replace(
        mo.vstack(
            [
                mo.md("### Supplementary — exploratory meta-regression of baseline COP velocity"),
                mo.md("\n".join(_tbl.splitlines()[2 : 4 + len(_rows)])),
                mo.image(src=fig_metareg_png, width=880),
            ]
        )
    )
    return (metareg_stats,)


@app.cell
def _(TABLES_DIR, harmonized, hashlib, json, mo, pl, repo_root):
    # Exploratory protocol-effects analysis: do verbal instruction and foot placement, compiled for every
    # dataset in the protocol registry, explain between-dataset differences in COP sway?
    # Cohort construction and the single-moderator REML + modified HKSJ meta-regressions (with
    # Benjamini-Hochberg adjustment across the seven features of each contrast) are those of the toolkit
    # (ihds_balance.protocol), the same code used by its benchmark and by tutorial notebook 06.
    from ihds_balance import protocol as _ibp

    _reg = _ibp.protocol_table(repo_root=repo_root)
    _n_reg = _reg.height

    def _cnt(_col, *_vals):
        return int(_reg.filter(pl.col(_col).is_in(list(_vals))).height)

    _res = _ibp.analyze_protocol_effects(
        harmonized,
        protocol_df=_reg,
        axis_conf_df=_ibp.cop_axis_confidence_table(repo_root=repo_root),
        round_output=False,
    )
    _hc = _res["healthy_community_30s"]
    _al = _res["all_adults_20s"]
    _STANCE = "stance_narrow_vs_wider"
    _INSTR = "instruction_still_vs_non_still"
    _FOOT = "foot_control_standardized_vs_unstandardized"
    _PRIMARY = (_STANCE, _INSTR, _FOOT)

    def _pfmt(_p):
        # Same rule as the acquisition meta-regression: three decimals below 0.095, otherwise two
        return f"{_p:.3f}" if _p < 0.095 else f"{_p:.2f}"

    def _f(_cohort, _contrast, _feat):
        return _cohort["meta_regression"][_contrast]["features"][_feat]

    def _ratio(_x):
        return f"{_x['gmr']:.2f}"

    def _ci(_x):
        return f"{_x['gmr_lo']:.2f}–{_x['gmr_hi']:.2f}"

    # --- Supplementary Table 2: three primary contrasts x four features in the primary cohort ---
    _contrast_labels = {
        _STANCE: "Narrow versus wider stance",
        _INSTR: "Still as possible versus relaxed or unspecified",
        _FOOT: "Standardized versus unstandardized foot placement",
    }
    _feat_labels = {
        "cop_rms_ml": "ML RMS",
        "cop_rms_ap": "AP RMS",
        "cop_ellipse_area_95": "95% ellipse area",
        "cop_mean_vel_2d": "Mean velocity",
    }
    _rows = []
    for _c in _PRIMARY:
        _m = _hc["meta_regression"][_c]
        for _i, (_feat, _flabel) in enumerate(_feat_labels.items()):
            _x = _m["features"][_feat]
            _lead = f"{_contrast_labels[_c]} ($k = {_m['k_total']}$, $N = {_m['n_subjects']}$)" if _i == 0 else ""
            _rows.append(
                f"| {_lead} | {_flabel} | {_ratio(_x)} ({_ci(_x)}) | {_pfmt(_x['p_hksj'])} | {_pfmt(_x['q_bh'])} "
                f"| {_x['r2_pct']:.0f} | {_x['i2_res_pct']:.0f} |"
            )
    _tbl = "\n".join(
        [
            "<!-- AUTO-GENERATED BY paper/paper_notebook.py — DO NOT EDIT BY HAND -->",
            "",
            "| Contrast | Feature | Ratio (95% CI) | *P* | *q* | $R^2$ (%) | Residual $I^2$ (%) |",
            "|---|---|---:|---:|---:|---:|---:|",
            *_rows,
            "",
            ": Exploratory univariable meta-regressions of COP features on dataset-level protocol factors in the "
            "primary cohort (healthy and community participants, first 30 s, eyes open, rigid surface). Ratios are "
            "geometric mean ratios of the first level to the second; *P* values use the modified Knapp–Hartung "
            "adjustment and *q* values the Benjamini–Hochberg adjustment across the seven features tested per "
            "contrast (four shown). RMS, root-mean-square displacement. "
            '{#tbl-supp-protocol tbl-colwidths="[30,16,18,8,8,8,12]"}',
            "",
        ]
    )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "tbl_supp_protocol.qmd").write_text(_tbl, encoding="utf-8")

    # --- Supplementary Table 3: leave-one-laboratory-out refits of the associations discussed in the text ---
    # Datasets of the same laboratory are removed together (ihds_balance.protocol.LAB_FAMILY_MAP).
    _lolo_specs = [
        ("stance_ml", _hc, "Primary", _STANCE, "cop_rms_ml"),
        ("stance_area", _hc, "Primary", _STANCE, "cop_ellipse_area_95"),
        ("instr_mlap", _hc, "Primary", _INSTR, "cop_ml_ap_ratio"),
        ("foot_vel", _hc, "Primary", _FOOT, "cop_mean_vel_2d"),
        ("broad_foot_ap", _al, "Broad", _FOOT, "cop_rms_ap"),
        ("broad_foot_vel", _al, "Broad", _FOOT, "cop_mean_vel_2d"),
    ]
    _lolo_feat_labels = {**_feat_labels, "cop_ml_ap_ratio": "ML/AP RMS ratio"}
    _BMCLAB = "bmclab_ufabc"
    _lolo = {}
    _lolo_rows = []
    for _key, _coh, _coh_label, _c, _feat in _lolo_specs:
        _full = _f(_coh, _c, _feat)
        _refits = {_lab: _r["features"][_feat] for _lab, _r in _coh["leave_one_lab_out"][_c].items()}
        assert all(_x["gmr"] is not None for _x in _refits.values()), (_key, "non-estimable refit")
        _gmrs = [_x["gmr"] for _x in _refits.values()]
        _n_ci = sum(1 for _x in _refits.values() if (_x["gmr_lo"] > 1.0 or _x["gmr_hi"] < 1.0))
        _n_q = sum(1 for _x in _refits.values() if _x["q_bh"] < 0.05)
        _bm = _refits[_BMCLAB]
        _lolo[_key] = {
            "n_labs": len(_refits),
            "range": f"{min(_gmrs):.2f}–{max(_gmrs):.2f}",
            "n_ci": _n_ci,
            "n_q": _n_q,
            "same_direction": all((_g > 1.0) == (_full["gmr"] > 1.0) for _g in _gmrs),
            "bmclab_ratio": _ratio(_bm),
            "bmclab_ci": _ci(_bm),
            "bmclab_q": _pfmt(_bm["q_bh"]),
        }
        _lolo_rows.append(
            f"| {_contrast_labels[_c]} | {_lolo_feat_labels[_feat]} | {_coh_label} | {_ratio(_full)} ({_ci(_full)}) "
            f"| {_lolo[_key]['range']} | {_n_ci} / {len(_refits)} | {_n_q} / {len(_refits)} "
            f"| {_ratio(_bm)} ({_ci(_bm)}) |"
        )
    _lolo_tbl = "\n".join(
        [
            "<!-- AUTO-GENERATED BY paper/paper_notebook.py — DO NOT EDIT BY HAND -->",
            "",
            "| Contrast | Feature | Cohort | All laboratories | Range of ratios | CI excludes 1 | *q* < 0.05 | Without authors' laboratory |",
            "|---|---|---|---:|---:|---:|---:|---:|",
            *_lolo_rows,
            "",
            ": Leave-one-laboratory-out sensitivity of the protocol associations. Each model was refitted with one "
            "laboratory removed at a time, datasets from the same laboratory being removed together. Columns give the "
            "geometric mean ratio (95% CI) with all laboratories, the range of ratios across the refits, the number "
            "of refits whose 95% CI excludes 1 and whose Benjamini–Hochberg *q* is below 0.05, and the estimate "
            "without the datasets contributed by the authors' laboratory. Cohorts as in Supplementary Note 7. "
            '{#tbl-supp-protocol-lolo tbl-colwidths="[22,12,8,15,11,9,8,15]"}',
            "",
        ]
    )
    (TABLES_DIR / "tbl_supp_protocol_lolo.qmd").write_text(_lolo_tbl, encoding="utf-8")
    # Text claims: every association keeps its direction; the stance association loses its nominal
    # support without the authors' laboratory; the one FDR-significant association is not robust to
    # the removal of single laboratories.
    assert all(_v["same_direction"] for _v in _lolo.values())
    assert _lolo["stance_ml"]["n_ci"] == _lolo["stance_ml"]["n_labs"] - 1
    assert _hc["leave_one_lab_out"][_STANCE][_BMCLAB]["features"]["cop_rms_ml"]["gmr_lo"] < 1.0
    assert 0 < _lolo["broad_foot_ap"]["n_q"] < _lolo["broad_foot_ap"]["n_labs"]
    assert _lolo["broad_foot_ap"]["n_ci"] == _lolo["broad_foot_ap"]["n_labs"]

    # --- Statements made in the text, asserted so that a rerun cannot silently contradict the prose.
    # These are consistency checks between this release's results and the manuscript wording, not
    # computational invariants: if one fails, the text must be revised, not the analysis. ---
    _st_ml, _st_area = _f(_hc, _STANCE, "cop_rms_ml"), _f(_hc, _STANCE, "cop_ellipse_area_95")
    _ft_vel = _f(_hc, _FOOT, "cop_mean_vel_2d")
    _s1_ml = _f(_hc, "stance_narrow_vs_wider_verified_axis", "cop_rms_ml")
    _s3_ml = _f(_hc, "stance_narrow_vs_wider_lions_narrow", "cop_rms_ml")
    _br_ml = _f(_al, _STANCE, "cop_rms_ml")
    for _x in (_st_ml, _st_area):  # nominal association that does not survive multiple-testing adjustment
        assert _x["gmr_lo"] > 1.0 and _x["q_bh"] > 0.05
    assert max(_s1_ml["gmr"], _s3_ml["gmr"], _br_ml["gmr"]) < _st_ml["gmr"]  # weaker in every sensitivity analysis
    assert _ft_vel["gmr"] < 1.0 < _ft_vel["gmr_hi"]  # suggestive only
    _vel_r2 = max(_f(_hc, _c, "cop_mean_vel_2d")["r2_pct"] for _c in (_STANCE, _INSTR))
    _vel_i2 = [_f(_hc, _c, "cop_mean_vel_2d")["i2_res_pct"] for _c in _PRIMARY]
    _all_i2 = [
        _x["i2_res_pct"] for _coh in (_hc, _al) for _c in _PRIMARY for _x in _coh["meta_regression"][_c]["features"].values()
    ]
    _all_k = [_m["k_total"] for _coh in (_hc, _al) for _m in _coh["meta_regression"].values()]
    # The only model with a feature below q = 0.05 is foot-placement control in the broad cohort
    _sig = sorted(
        {
            (_lab, _name)
            for _lab, _coh in _res.items()
            for _name, _m in _coh["meta_regression"].items()
            for _x in _m["features"].values()
            if _x["q_bh"] is not None and _x["q_bh"] < 0.05
        }
    )
    assert _sig == [("all_adults_20s", _FOOT)], _sig

    _still = _hc["datasets"].filter(pl.col("instruction_class") == "still_as_possible")
    _n_still_narrow = int(_still.filter(pl.col("stance_width_category") == "narrow").height)
    _area = dict(zip(_hc["datasets"]["dataset"].to_list(), _hc["datasets"]["cop_ellipse_area_95_gm"].to_list()))
    _noinstr = _hc["datasets"].filter(pl.col("instruction_class") == "no_postural_instruction")["dataset"].to_list()
    assert _noinstr == ["mangalam25"]
    _others = [_v for _k, _v in _area.items() if _k != "mangalam25"]
    assert _area["mangalam25"] > max(_others)

    # --- Archived toolkit benchmark: must agree with the values computed here; it also supplies the
    # leave-one-dataset-out / leave-one-laboratory-out classifier results, which are not recomputed. ---
    if repo_root is None:
        raise FileNotFoundError(
            "Companion ihds_balance repository (with benchmarks/results/protocol_effects_summary.json) is required "
            "to cross-check the protocol-effects analysis and to load its archived classifier results."
        )
    _arch_path = repo_root / "benchmarks" / "results" / "protocol_effects_summary.json"
    _arch = json.loads(_arch_path.read_text(encoding="utf-8"))
    _prov = _arch["provenance"]
    assert _prov["harmonized_version"] == harmonized.info.version, (
        f"Archived protocol benchmark was run on harmonized v{_prov['harmonized_version']}, "
        f"not v{harmonized.info.version}: rerun benchmarks/analyze_protocol_effects.py in the toolkit."
    )
    _reg_sha = hashlib.sha256((repo_root / "catalog" / "protocol_metadata.json").read_bytes()).hexdigest()
    assert _prov["protocol_metadata_sha256"] == _reg_sha, (
        "Archived protocol benchmark used a different protocol_metadata.json: rerun "
        "benchmarks/analyze_protocol_effects.py in the toolkit."
    )
    _n_checked = 0
    for _lab, _coh in _res.items():
        _ac = _arch["cohorts"][_lab]
        assert (_coh["n_subjects"], _coh["n_datasets"]) == (_ac["n_subjects"], _ac["n_datasets"])
        _am = {_m["contrast"]: _m for _m in _ac["meta_regression"]}
        assert set(_am) == set(_coh["meta_regression"])
        for _name, _m in _coh["meta_regression"].items():
            assert (_m["k_total"], _m["n_subjects"]) == (_am[_name]["k_total"], _am[_name]["n_subjects"])
            for _feat, _vals in _m["features"].items():
                for _key, _val in _vals.items():
                    # The archive stores rounded values: ratios to 3 decimals, P and q to 4, percentages to 1
                    _nd = 3 if _key.startswith("gmr") else 4 if _key in ("p_hksj", "q_bh") else 1
                    _ref = _am[_name]["features"][_feat][_key]
                    assert (_val is None) == (_ref is None), (_lab, _name, _feat, _key)
                    if _val is not None:
                        assert abs(_val - _ref) <= 0.6 * 10.0**-_nd, (_lab, _name, _feat, _key, _val, _ref)
                    _n_checked += 1
    # Additional sensitivity analyses use the same seven-feature adjustment as the primary fits.
    # RMS and power do not depend on sign, but AP/ML labels depend on axis assignment.
    _specs = {_spec["name"]: _spec for _spec in _ibp.META_CONTRASTS}
    _axis_rows = []
    _axis_fits = {}
    for _label, _cohort in (("Primary", _hc), ("Broad", _al)):
        for _contrast, _short in zip(_PRIMARY, ("Stance", "Instruction", "Placement"), strict=True):
            _fit = _ibp.run_meta_contrast(
                _cohort["datasets"], **_specs[_contrast], require_verified_axis=True, round_output=False
            )
            _axis_fits[_label, _contrast] = _fit
            if _contrast == _STANCE:
                assert _fit["features"] == _cohort["meta_regression"][_STANCE + "_verified_axis"]["features"]
            _cells = []
            for _key in ("cop_rms_ap", "cop_rms_ml", "cop_ml_ap_ratio", "cop_mean_vel_2d"):
                _v = _fit["features"][_key]
                _cells.append(f"{_ratio(_v)} ({_ci(_v)}), {_pfmt(_v['q_bh'])}")
            _axis_rows.append(
                f"| {_label} | {_short} | {_fit['k_total']} / {_fit['n_subjects']} | " + " | ".join(_cells) + " |"
            )
    _axis_tbl = "\n".join([
        "<!-- AUTO-GENERATED BY paper/paper_notebook.py — DO NOT EDIT BY HAND -->", "",
        "| Cohort | Contrast | $k$ / $N$ | AP RMS | ML RMS | ML/AP RMS | Mean velocity |",
        "|---|---|---:|---:|---:|---:|---:|", *_axis_rows, "",
        ": Sensitivity to restricting analyses to verified COP axis assignments. Contrasts follow "
        "Supplementary Table 2 in the same direction. Each cell gives the geometric mean ratio "
        "(95% CI) and Benjamini–Hochberg *q* across seven features per contrast and cohort (four shown). "
        "$k$, datasets. $N$, participants. "
        '{#tbl-supp-axis tbl-colwidths="[10,13,9,17,17,17,17]"}', "",
    ])
    (TABLES_DIR / "tbl_supp_axis.qmd").write_text(_axis_tbl, encoding="utf-8")
    _verified_foot = _axis_fits["Broad", _FOOT]
    _tasks = {_t["task"]: _t for _t in _arch["cohorts"]["healthy_community_30s"]["classifiers"]}
    _clf = {_name: _t["models"]["logistic_l2"] for _name, _t in _tasks.items()}
    _verified_task = _STANCE + "_verified_axis"
    for _name in (_STANCE, _verified_task):
        _model = _hc["meta_regression"][_name]
        for _key in ("n_subjects", "pos_datasets", "neg_datasets"):
            assert _tasks[_name][_key] == _model[_key], (_name, _key)
    # Participant-level AUCs of the same classifier under three validation schemes (comparable units)
    _clf_st = _clf[_STANCE]
    assert _clf_st["naive_5fold_subj_auc"] > _clf_st["lodo_subj_auc"] > _clf_st["lolo_subj_auc"] > 0.5

    _foot_br = _al["meta_regression"][_FOOT]
    _instr_ratio = _f(_hc, _INSTR, "cop_ml_ap_ratio")
    protocol_stats = {
        # Registry (all included datasets)
        "reg_n_still": _cnt("instruction_class", "still_as_possible"),
        "reg_n_relaxed": _cnt("instruction_class", "explicit_relaxed"),
        "reg_n_quiet": _cnt("instruction_class", "quiet_unspecified"),
        "reg_n_task": _cnt("instruction_class", "task_constrained"),
        "reg_n_none": _cnt("instruction_class", "no_postural_instruction"),
        "reg_n_instr_unreported": _cnt("instruction_class", "unreported"),
        "reg_n_instr_missing": _cnt("instruction_evidence", "inferred_absent", "unreported"),
        "reg_n_narrow": _cnt("stance_width_category", "narrow"),
        "reg_n_medium": _cnt("stance_width_category", "medium_standardized"),
        "reg_n_shoulder": _cnt("stance_width_category", "shoulder_width"),
        "reg_n_self": _cnt("stance_width_category", "self_selected"),
        "reg_n_single": _cnt("stance_width_category", "single_leg"),
        "reg_n_edition": _cnt("stance_width_category", "edition_dependent"),
        "reg_n_stance_unreported": _cnt("stance_width_category", "unreported"),
        "reg_n_foot_unreported": _cnt("foot_placement_class", "unreported"),
        "reg_n_heel_distance": int(_reg["foot_heel_distance_cm"].is_not_null().sum()),
        "reg_n_foot_angle": int(_reg["foot_angle_deg"].is_not_null().sum()),
        # Cohorts
        "hc_k": _hc["n_datasets"],
        "hc_n": _hc["n_subjects"],
        "hc_n_age_missing": _hc["n_subjects"] - _hc["n_age_known"],
        "all_k": _al["n_datasets"],
        "all_n": _al["n_subjects"],
        # Primary cohort
        "stance_ml_ratio": _ratio(_st_ml),
        "stance_ml_ci": _ci(_st_ml),
        "stance_area_ratio": _ratio(_st_area),
        "stance_area_ci": _ci(_st_area),
        "vel_r2_stance_instr": f"{_vel_r2:.0f}",
        "vel_i2_floor": f"{int(min(_vel_i2))}",
        "vel_i2_range": f"{min(_vel_i2):.0f}–{max(_vel_i2):.0f}",
        "foot_vel_ratio": _ratio(_ft_vel),
        "foot_vel_ci": _ci(_ft_vel),
        "n_still": int(_still.height),
        "n_still_narrow": _n_still_narrow,
        "instr_mlap_ratio": _ratio(_instr_ratio),
        "instr_mlap_ci": _ci(_instr_ratio),
        "instr_mlap_p": _pfmt(_instr_ratio["p_hksj"]),
        "instr_mlap_q": _pfmt(_instr_ratio["q_bh"]),
        "relaxed_k": _hc["meta_regression"]["instruction_still_vs_explicit_relaxed"]["k_total"],
        "noinstr_area": f"{_area['mangalam25']:.0f}",
        "others_area_range": f"{min(_others):.0f}–{max(_others):.0f}",
        "noinstr_area_fold": f"{_area['mangalam25'] / max(_others):.0f}–{_area['mangalam25'] / min(_others):.0f}",
        # Sensitivity analyses of the stance contrast (ML RMS)
        "s1_ml_ratio": _ratio(_s1_ml),
        "s1_ml_ci": _ci(_s1_ml),
        "s1_ml_p": _pfmt(_s1_ml["p_hksj"]),
        "s3_ml_ratio": _ratio(_s3_ml),
        "s3_ml_ci": _ci(_s3_ml),
        "s3_ml_p": _pfmt(_s3_ml["p_hksj"]),
        "broad_stance_k": _al["meta_regression"][_STANCE]["k_total"],
        "broad_stance_n": _al["meta_regression"][_STANCE]["n_subjects"],
        "broad_stance_ml_ratio": _ratio(_br_ml),
        "broad_stance_ml_ci": _ci(_br_ml),
        "broad_stance_ml_p": _pfmt(_br_ml["p_hksj"]),
        # Foot-placement control in the broad cohort
        "broad_foot_k": _foot_br["k_total"],
        "broad_foot_n": _foot_br["n_subjects"],
        "broad_foot_ap_ratio": _ratio(_foot_br["features"]["cop_rms_ap"]),
        "broad_foot_ap_ci": _ci(_foot_br["features"]["cop_rms_ap"]),
        "broad_foot_ap_q": _pfmt(_foot_br["features"]["cop_rms_ap"]["q_bh"]),
        "broad_foot_vel_ratio": _ratio(_foot_br["features"]["cop_mean_vel_2d"]),
        "broad_foot_vel_ci": _ci(_foot_br["features"]["cop_mean_vel_2d"]),
        "broad_foot_vel_q": _pfmt(_foot_br["features"]["cop_mean_vel_2d"]["q_bh"]),
        "axis_foot_ap_q": f"{_verified_foot['features']['cop_rms_ap']['q_bh']:.4f}",
        "axis_foot_vel_q": f"{_verified_foot['features']['cop_mean_vel_2d']['q_bh']:.4f}",
        "axis_foot_n": _verified_foot["n_subjects"],
        "axis_foot_k": _verified_foot["k_total"],
        "clf_n": _tasks[_STANCE]["n_subjects"],
        "clf_labs": _tasks[_STANCE]["n_labs"],
        "clf_axis_n": _tasks[_verified_task]["n_subjects"],
        "clf_axis_labs": _tasks[_verified_task]["n_labs"],
        "clf_axis_lolo_auc": f"{_clf[_verified_task]['lolo_subj_auc']:.3f}",
        # Across models
        "i2_range": f"{min(_all_i2):.0f}–{max(_all_i2):.0f}",
        "k_range": f"{min(_all_k)}–{max(_all_k)}",
        # Archived classifier results (regularized logistic regression, primary cohort)
        "clf_stance_naive_auc": f"{_clf_st['naive_5fold_subj_auc']:.2f}",
        "clf_stance_lodo_auc": f"{_clf_st['lodo_subj_auc']:.2f}",
        "clf_stance_lolo_auc": f"{_clf_st['lolo_subj_auc']:.3f}",
        # Leave-one-laboratory-out refits (Supplementary Table 3)
        "lolo_stance_n_labs": _lolo["stance_ml"]["n_labs"],
        "lolo_stance_ml_range": _lolo["stance_ml"]["range"],
        "lolo_stance_ml_n_ci": _lolo["stance_ml"]["n_ci"],
        "lolo_stance_ml_bmclab_ratio": _lolo["stance_ml"]["bmclab_ratio"],
        "lolo_stance_ml_bmclab_ci": _lolo["stance_ml"]["bmclab_ci"],
        "lolo_broad_foot_n_labs": _lolo["broad_foot_ap"]["n_labs"],
        "lolo_broad_foot_ap_range": _lolo["broad_foot_ap"]["range"],
        "lolo_broad_foot_ap_n_q": _lolo["broad_foot_ap"]["n_q"],
    }
    assert sum(
        protocol_stats[_k]
        for _k in ("reg_n_still", "reg_n_relaxed", "reg_n_quiet", "reg_n_task", "reg_n_none", "reg_n_instr_unreported")
    ) == _n_reg
    assert sum(
        protocol_stats[_k]
        for _k in (
            "reg_n_narrow", "reg_n_medium", "reg_n_shoulder", "reg_n_self",
            "reg_n_single", "reg_n_edition", "reg_n_stance_unreported",
        )
    ) == _n_reg

    mo.output.replace(
        mo.vstack(
            [
                mo.md(
                    "### Supplementary — protocol factors (verbal instruction and foot placement)\n\n"
                    f"- Registry: **{_n_reg}** datasets. Primary cohort (30 s): **{_hc['n_subjects']}** participants in "
                    f"**{_hc['n_datasets']}** datasets; broad cohort (20 s): **{_al['n_subjects']}** in **{_al['n_datasets']}**.\n"
                    f"- Agreement with the archived toolkit benchmark: **{_n_checked}** estimates checked "
                    f"(harmonized v{_prov['harmonized_version']})."
                ),
                mo.md("\n".join(_tbl.splitlines()[2 : 4 + len(_rows)])),
                mo.md("\n".join(_lolo_tbl.splitlines()[2 : 4 + len(_lolo_rows)])),
                mo.md("\n".join(_axis_tbl.splitlines()[2 : 4 + len(_axis_rows)])),
            ]
        )
    )
    return (protocol_stats,)


@app.cell
def _(
    FIGURES_DIR,
    PDF_SAVE_META,
    SVG_SAVE_META,
    corpus_stats,
    mo,
    mpatches,
    package_version,
    plt,
):
    # Figure is drawn at final size (180 mm wide): design-space sizes are multiplied by _K and
    # fonts are floored at 5.0 pt so that no label falls below journal minimums.
    _K = 7.09 / 11.89

    def _fs(_pt):
        return max(5.0, round(_pt * _K, 2))

    # Figure 1: High-impact four-part architecture & two-tier integration/harmonization workflow
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _c = corpus_stats
    _tk_ver = package_version("ihds-balance")
    _fig, _ax = plt.subplots(figsize=(12.2 * _K, 6.2 * _K))
    _ax.set_xlim(0, 112)
    _ax.set_ylim(0, 62)
    _ax.axis("off")

    def _card(x, y, w, h, title, subtitle_pills, body, header_c, fill_c, border_c):
        _ax.add_patch(
            mpatches.FancyBboxPatch(
                (x + 0.45, y - 0.45),
                w,
                h,
                boxstyle="round,pad=0.3,rounding_size=1.3",
                facecolor="#cbd5e1",
                edgecolor="none",
                alpha=0.45,
                zorder=1,
            )
        )
        _ax.add_patch(
            mpatches.FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.3,rounding_size=1.3",
                facecolor=fill_c,
                edgecolor=border_c,
                linewidth=1.5 * _K,
                zorder=2,
            )
        )
        _hh = 4.3
        _ax.add_patch(
            mpatches.FancyBboxPatch(
                (x + 0.15, y + h - _hh - 0.05),
                w - 0.3,
                _hh,
                boxstyle="round,pad=0.15,rounding_size=1.0",
                facecolor=header_c,
                edgecolor="none",
                zorder=3,
            )
        )
        _ax.text(
            x + 1.4,
            y + h - _hh / 2.0 - 0.05,
            title,
            fontsize=_fs(8.9),
            fontweight="bold",
            color="white",
            va="center",
            ha="left",
            zorder=4,
        )
        _px = x + 1.4
        _py = y + h - _hh - 2.4
        for _pill_txt, _pill_bg, _pill_fg in subtitle_pills:
            # Pill width follows the rendered (floored) font size, not the design size.
            _pw = 0.56 * len(_pill_txt) * _fs(7.0) / (7.0 * _K) + 1.2
            _ax.add_patch(
                mpatches.FancyBboxPatch(
                    (_px, _py - 1.1),
                    _pw,
                    2.3,
                    boxstyle="round,pad=0.15,rounding_size=0.7",
                    facecolor=_pill_bg,
                    edgecolor="none",
                    zorder=3,
                )
            )
            _ax.text(
                _px + _pw / 2.0,
                _py + 0.05,
                _pill_txt,
                fontsize=_fs(7.0),
                fontweight="bold",
                color=_pill_fg,
                va="center",
                ha="center",
                zorder=4,
            )
            _px += _pw + 0.8
        _body_top = _py - 2.4 if subtitle_pills else y + h - _hh - 1.5
        _ax.text(
            x + 1.4,
            _body_top,
            body,
            fontsize=_fs(7.65),
            color="#1e293b",
            va="top",
            ha="left",
            linespacing=1.42 * 7.65 * _K / _fs(7.65),
            zorder=4,
        )

    def _flow_arrow(x0, y0, x1, y1, label, color, dy=1.5):
        _ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "-|>,head_length=0.65,head_width=0.38",
                "mutation_scale": 10.0 * _K,
                "lw": 2.4 * _K,
                "color": color,
            },
            zorder=5,
        )
        _ax.text(
            0.5 * (x0 + x1),
            0.5 * (y0 + y1) + dy,
            label,
            fontsize=_fs(7.6),
            fontweight="bold",
            color=color,
            ha="center",
            va="bottom",
            zorder=5,
        )

    _card(
        1.2,
        32.0,
        25.6,
        28.0,
        "Open Data Deposits",
        [
            (f"{_c['n_integrated_datasets']} datasets", "#e2e8f0", "#1e293b"),
            (f"{_c['n_repositories']} repos", "#e2e8f0", "#1e293b"),
            (f"{_c['n_excluded_candidates']} excl.", "#fee2e2", "#991b1b"),
        ],
        (
            "Zenodo · Figshare · PhysioNet · Dryad\n"
            "Mendeley · PLOS ONE · DataverseNL\n"
            "Borealis\n"
            "• File-per-trial heterogeneous trees\n"
            "• Varied coordinate frames & units\n"
            "• Native fs (10–2,000 Hz) & durations\n"
            "• Permissive SPDX licenses verified\n"
            f"  ({_c['n_lic_ccby']} CC-BY · {_c['n_lic_cc0']} CC0 · {_c['n_lic_odcby']} ODC-BY)"
        ),
        header_c="#334155",
        fill_c="#f8fafc",
        border_c="#64748b",
    )

    _card(
        35.4,
        32.0,
        32.6,
        28.0,
        "Part 1 · Integrated Data (Zenodo)",
        [
            (f"{_c['integrated_total_gb']:.2f} GB", "#dbeafe", "#1d4ed8"),
            (f"{_c['integrated_total_parquet_tables']} Parquets", "#dbeafe", "#1d4ed8"),
            (f"{_c['integrated_total_rows_m']:.0f}M rows", "#dbeafe", "#1d4ed8"),
        ],
        (
            f"{_c['n_integrated_datasets']} flat Zenodo records (1 per dataset)\n\n"
            "• Raw measured values strictly unchanged\n"
            "• Native fs, units & axes in metadata.json\n"
            "• Auxiliary channels kept (sEMG, mocap,\n"
            "  plantar pressure, eye events, respiration)\n"
            "• Standardized QC-1 flags & trim windows\n"
            "• Privacy minimization; source licenses kept"
        ),
        header_c="#2563eb",
        fill_c="#eff6ff",
        border_c="#2563eb",
    )

    _card(
        77.0,
        32.0,
        33.8,
        28.0,
        "Part 2 · Harmonized Data (Zenodo)",
        [
            (f"{_c['harmonized_total_gb']:.2f} GB", "#ccfbf1", "#0f766e"),
            (f"{_c['n_subjects_unique_pool']:,} subj.", "#ccfbf1", "#0f766e"),
            (f"{_c['n_records']:,} rec.", "#ccfbf1", "#0f766e"),
            (f"{_c['total_duration_h']:.0f} h", "#ccfbf1", "#0f766e"),
        ],
        (
            f"{_c['n_harmonized_datasets']} uniform-clock datasets (T ≥ 20 s, fs ≥ 20 Hz)\n\n"
            "• Right-handed ML/AP/V frame (confidence tracked)\n"
            "• 10 Hz zero-phase LPF (no double-filter)\n"
            "• 100 Hz COP, GRF & CoM time series\n"
            f"• Flat {_c['n_feature_columns']}-col features ({_c['features_parquet_mb']:.1f} MB / CSV)\n"
            "• Overlap deduplicated (pool_include)\n"
            "• Linked via Catalog & Release Index"
        ),
        header_c="#00a087",
        fill_c="#f0fdfa",
        border_c="#00a087",
    )

    _flow_arrow(27.5, 46.0, 34.8, 46.0, f"Integrate\n({_c['n_integrated_datasets']} / {_c['n_integrated_datasets']})", "#2563eb", dy=1.2)
    _flow_arrow(68.8, 46.0, 76.4, 46.0, f"Harmonize\n({_c['n_harmonized_datasets']} / {_c['n_integrated_datasets']})", "#00a087", dy=1.2)

    _ax.add_patch(
        mpatches.FancyBboxPatch(
            (36.8, 33.3),
            29.8,
            4.4,
            boxstyle="round,pad=0.2,rounding_size=0.9",
            facecolor="#fef2f2",
            edgecolor="#e64b35",
            linewidth=1.1 * _K,
            zorder=3,
        )
    )
    _ax.text(
        51.7,
        36.45,
        f"{_c['n_non_harmonized_datasets']} integrated-only datasets remain in Part 1",
        fontsize=_fs(6.85),
        fontweight="bold",
        color="#b91c1c",
        ha="center",
        va="center",
        zorder=4,
    )
    _ax.text(
        51.7,
        34.55,
        "irregular clock, <20 Hz / <20 s, no COP/CoM/GRF",
        fontsize=_fs(6.85),
        color="#b91c1c",
        ha="center",
        va="center",
        zorder=4,
    )

    _card(
        1.2,
        1.5,
        52.5,
        20.8,
        f"Part 3 · ihds_balance Python Toolkit (MIT · v{_tk_ver})",
        [
            ("Polars + DuckDB", "#fef3c7", "#b45309"),
            ("40+ sway metrics", "#fef3c7", "#b45309"),
            ("REML + HKSJ", "#fef3c7", "#b45309"),
            ("Cite Both", "#fef3c7", "#b45309"),
        ],
        (
            "• Release-pinned local, cached, or remote Zenodo HTTP range reads (readdata)\n"
            "• Exact SO(3) frame rotation (to_frame: ISB, AMTI/Bertec, ISO 8855, Kinect)\n"
            "• Cohort filtering, integrated covariate joins & clock-validated duration windowing\n"
            "• Literature presets (prieto96, quijoux21, yamamoto15, nonlinear) & plotting\n"
            "• CINeMA/GRADE IPD confidence assessment & overlap-purged LODO CV"
        ),
        header_c="#d97706",
        fill_c="#fffbeb",
        border_c="#d97706",
    )

    _card(
        58.0,
        1.5,
        52.8,
        20.8,
        "Part 4 · Documentation & Reproducibility (GitHub / Zenodo)",
        [
            (f"{_c['n_integrated_datasets']} integration nbs", "#ede9fe", "#6d28d9"),
            ("7 WASM tutorials", "#ede9fe", "#6d28d9"),
            ("R / MATLAB tested", "#ede9fe", "#6d28d9"),
        ],
        (
            f"• {_c['n_integrated_datasets']} per-dataset marimo integration notebooks & declarative harmonization map\n"
            "• 7 interactive tutorial notebooks (local Python, browser WASM & molab)\n"
            "• Machine-readable catalogs (datasets, source semantics, QC, overlap, privacy, DOIs)\n"
            "• Automated pytest suites, R/MATLAB interop checks & Quijoux Table 7 benchmarks\n"
            "• Open community curation guide for onboarding new standing-balance datasets"
        ),
        header_c="#7c3aed",
        fill_c="#f5f3ff",
        border_c="#7c3aed",
    )

    # Bus connector: the toolkit (Part 3) and documentation (Part 4) both serve both data tiers (Parts 1 and 2).
    # A shared bus avoids the crossing diagonals that a pairwise Part 3/4 <-> Part 1/2 layout necessarily produces.
    _bus_y, _bus_c = 27.1, "#64748b"
    _ax.plot([27.0, 93.5], [_bus_y, _bus_y], color=_bus_c, lw=1.35 * _K, ls="--", alpha=0.85, zorder=2)
    for _xs, _ye in ((52.0, 31.4), (93.5, 31.4), (27.0, 22.8), (84.0, 22.8)):
        _ax.annotate(
            "",
            xy=(_xs, _ye),
            xytext=(_xs, _bus_y),
            arrowprops={
                "arrowstyle": "->,head_length=0.45,head_width=0.26",
                "mutation_scale": 10.0 * _K,
                "lw": 1.35 * _K,
                "color": _bus_c,
                "ls": "--",
                "alpha": 0.85,
            },
            zorder=2,
        )
    _ax.text(
        68.0,
        _bus_y + 0.5,
        "load · query · validate · reproduce",
        fontsize=_fs(6.9),
        style="italic",
        color=_bus_c,
        ha="center",
        va="bottom",
        zorder=3,
    )

    for _axx in _fig.axes:
        for _sp in _axx.spines.values():
            _sp.set_linewidth(0.8 * _K)
        for _axis in (_axx.xaxis, _axx.yaxis):
            for _which, _len0, _wid0 in (("major", 3.5, 0.8), ("minor", 2.0, 0.6)):
                _cur = _axis.get_tick_params(which=_which).get("length", _len0)
                _axis.set_tick_params(which=_which, length=_cur * _K, width=_wid0 * _K, pad=3.5 * _K)
    _fig.tight_layout(pad=0.25 * _K)
    fig_arch_pdf = FIGURES_DIR / "fig_architecture.pdf"
    fig_arch_svg = FIGURES_DIR / "fig_architecture.svg"
    fig_arch_png = FIGURES_DIR / "fig_architecture.png"
    _fig.savefig(fig_arch_pdf, bbox_inches="tight", metadata=PDF_SAVE_META)
    _fig.savefig(fig_arch_svg, bbox_inches="tight", metadata=SVG_SAVE_META)
    _fig.savefig(fig_arch_png, dpi=300, bbox_inches="tight")
    plt.close(_fig)
    mo.output.replace(
        mo.vstack([mo.md("### Figure 1 — Four-part architecture"), mo.image(src=fig_arch_png, width=880)])
    )
    return fig_arch_pdf, fig_arch_png


@app.cell
def _(
    FIGURES_DIR,
    PDF_SAVE_META,
    SVG_SAVE_META,
    harmonized,
    harmonized_dataset_summary,
    ib,
    mo,
    mticker,
    np,
    pl,
    plt,
    records,
    subjects,
):
    # Figure is drawn at final size (180 mm wide): design-space sizes are multiplied by _K and
    # fonts are floored at 5.5 pt so that no label falls below journal minimums.
    _K = 7.09 / 11.72

    def _fs(_pt):
        return max(5.5, round(_pt * _K, 2))

    # Figure 2 (2x2): Multi-level corpus landscape — records/modalities, age distribution,
    # fs x T protocol heterogeneity, and 17-dataset condition/metadata coverage heatmap
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # Use the exact 5-category health mapping from add_health_status (preserving 'conflict' rows)
    _subj_h = ib.query.add_health_status(subjects, healthy_includes_community=False).rename(
        {"health_status": "pop_group"}
    )
    _rec_h = records.join(_subj_h.select(["subject_id", "pop_group"]), on="subject_id", how="left")

    _ds_order = (
        harmonized_dataset_summary.sort(["h_records", "dataset"], descending=[False, False])["dataset"].to_list()
    )
    _harm_map_local = {r["dataset"]: r for r in harmonized_dataset_summary.to_dicts()}
    _rec_piv = (
        _rec_h.group_by(["dataset", "pop_group"])
        .len()
        .pivot(on="pop_group", index="dataset", values="len")
        .fill_null(0)
    )
    for _col in ("healthy", "community", "clinical", "conflict", "unknown"):
        if _col not in _rec_piv.columns:
            _rec_piv = _rec_piv.with_columns(pl.lit(0).alias(_col))
    _piv_map = {r["dataset"]: r for r in _rec_piv.to_dicts()}

    _fig, ((_ax1, _ax2), (_ax3, _ax4)) = plt.subplots(
        2, 2, figsize=(11.4 * _K, 8.6 * _K), gridspec_kw={"width_ratios": [1.18, 1.0], "height_ratios": [1.05, 1.0]}
    )
    for _axx in _fig.axes:
        _axx.tick_params(labelsize=_fs(8.2))

    # Panel a: Vibrant stacked bars + inline modality badge dots (COP / GRF / CoM)
    _y = np.arange(len(_ds_order))
    _palette = {
        "healthy": "#2563eb",
        "community": "#00b4d8",
        "clinical": "#e64b35",
        "conflict": "#f59e0b",
        "unknown": "#94a3b8",
    }
    _labels = {
        "healthy": "Screened healthy",
        "community": "Community / non-faller",
        "clinical": "Clinical (PD / faller / disab.)",
        "conflict": "Label conflict",
        "unknown": "Unannotated",
    }
    _left = np.zeros(len(_ds_order), dtype=float)
    for _cat in ("healthy", "community", "clinical", "conflict", "unknown"):
        _vals = np.array([_piv_map[d][_cat] for d in _ds_order], dtype=float)
        _ax1.barh(
            _y,
            _vals,
            left=_left,
            height=0.72,
            color=_palette[_cat],
            edgecolor="white",
            linewidth=0.4 * _K,
            label=_labels[_cat],
        )
        _left += _vals

    _dot_xs = (-690.0, -420.0, -150.0)
    _mod_specs = (
        ("has_cop", "#00a087", "COP"),
        ("has_grf", "#f59e0b", "GRF"),
        ("has_com", "#7c3aed", "CoM"),
    )
    for _mx, (_mflag, _mcol, _mlbl) in zip(_dot_xs, _mod_specs, strict=True):
        _ax1.text(_mx, len(_ds_order) - 0.1, _mlbl, fontsize=_fs(6.6), fontweight="bold", color=_mcol, ha="center", va="bottom")
        for _i, _ds in enumerate(_ds_order):
            _present = bool(_harm_map_local[_ds][_mflag])
            _ax1.scatter(
                _mx,
                _i,
                s=(36 if _present else 14) * _K**2,
                color=_mcol if _present else "#e2e8f0",
                edgecolors="#1e293b" if _present else "none",
                linewidths=0.45 * _K,
                zorder=5,
            )
    _ax1.axvline(0.0, color="#334155", lw=0.9 * _K, zorder=3)
    _ax1.set_yticks(_y)
    _ax1.set_yticklabels(_ds_order, fontsize=_fs(8.0), fontweight="normal")
    _ax1.set_xticks([0, 500, 1000, 1500, 2000, 2500])
    _ax1.set_xlabel("Harmonized standing records (n)", fontsize=_fs(9.0), fontweight="normal")
    _ax1.set_title("a  Records, cohorts & harmonized modalities", loc="left", fontsize=_fs(10.2), fontweight="bold")
    _ax1.spines[["top", "right"]].set_visible(False)
    for _i, _ds in enumerate(_ds_order):
        _ns = int(_harm_map_local[_ds]["h_subjects"])
        _ax1.text(
            _left[_i] + 40,
            _i,
            f"{int(_left[_i]):,} (N={_ns})",
            va="center",
            fontsize=_fs(7.3),
            color="#1e293b",
        )
    _ax1.set_xlim(-840, max(_left) * 1.40)
    _ax1.set_ylim(-0.7, len(_ds_order) + 0.4)
    _ax1.legend(loc="lower right", frameon=True, fontsize=_fs(7.5), framealpha=0.95, edgecolor="#cbd5e1")
    _ax1.grid(True, axis="x", alpha=0.2)

    # Panel b: Vibrant 3-group stacked age histogram with midlife gap highlight & median pill
    _age_h = _subj_h.filter(pl.col("pop_group") == "healthy")["age_years"].drop_nulls().to_numpy()
    _age_cm = _subj_h.filter(pl.col("pop_group") == "community")["age_years"].drop_nulls().to_numpy()
    _age_cl = _subj_h.filter(pl.col("pop_group") == "clinical")["age_years"].drop_nulls().to_numpy()
    _all_ages = np.concatenate([_age_h, _age_cm, _age_cl])
    _bins = np.arange(15, 90, 5)
    _ax2.axvspan(40, 60, color="#fef3c7", alpha=0.60, zorder=0)
    _ax2.text(50, 47, "Midlife\ndata gap", fontsize=_fs(7.5), fontweight="bold", color="#b45309", ha="center", va="top")
    _ax2.hist(
        [_age_h, _age_cm, _age_cl],
        bins=_bins,
        stacked=True,
        color=["#2563eb", "#00b4d8", "#e64b35"],
        edgecolor="white",
        linewidth=0.7 * _K,
        zorder=3,
        label=[
            f"Healthy (n={len(_age_h)})",
            f"Community (n={len(_age_cm)})",
            f"Clinical (n={len(_age_cl)})",
        ],
    )
    _med_age = float(np.median(_all_ages))
    _ax2.axvline(_med_age, color="#0f172a", ls="--", lw=1.2 * _K, zorder=4)
    _ax2.text(
        _med_age + 1.5,
        96,
        f"Median {_med_age:.0f} yr\n(IQR {np.percentile(_all_ages, 25):.0f}–{np.percentile(_all_ages, 75):.0f})",
        fontsize=_fs(7.3),
        fontweight="bold",
        color="#0f172a",
        va="top",
    )
    _ax2.set_ylim(0, 104)
    _ax2.set_xlabel("Participant age (years)", fontsize=_fs(9.0), fontweight="normal")
    _ax2.set_ylabel("Subject rows (n)", fontsize=_fs(9.0), fontweight="normal")
    _ax2.set_title(
        f"b  Lifespan age distribution (n={len(_all_ages)} reported)",
        loc="left",
        fontsize=_fs(10.2),
        fontweight="bold",
    )
    _ax2.spines[["top", "right"]].set_visible(False)
    _ax2.legend(loc="upper right", frameon=True, fontsize=_fs(7.5), framealpha=0.95, edgecolor="#cbd5e1")
    _ax2.grid(True, axis="y", alpha=0.2)

    # Panel c: Vibrant fs x T protocol heterogeneity landscape with shaded resampling zones
    _ax3.axvspan(16, 100, color="#fef2f2", alpha=0.48, zorder=0)
    _ax3.axvspan(100, 1650, color="#f0fdfa", alpha=0.52, zorder=0)
    _ax3.axvline(100, color="#0f766e", ls="--", lw=1.25 * _K, zorder=1)
    _ax3.text(42, 470, "Upsampled (<100 Hz)", fontsize=_fs(7.2), fontweight="bold", color="#b91c1c", ha="center", va="top")
    _ax3.text(420, 470, "Downsampled (>100 Hz)", fontsize=_fs(7.2), fontweight="bold", color="#0f766e", ha="center", va="top")

    _df_c = harmonized_dataset_summary.to_dicts()
    _mod_seen: set[str] = set()
    for _r in _df_c:
        if _r["has_cop"] and _r["has_com"]:
            _mkey, _mod_color = "COP + CoM (±GRF)", "#00a087"
        elif _r["has_cop"] and _r["has_grf"]:
            _mkey, _mod_color = "COP + GRF", "#2563eb"
        elif _r["has_cop"]:
            _mkey, _mod_color = "COP only", "#00b4d8"
        else:
            _mkey, _mod_color = "CoM only", "#7c3aed"
        _sz = 42 + 16 * np.sqrt(_r["h_records"])
        _ax3.scatter(
            _r["fs_min_hz"],
            _r["dur_med_s"],
            s=_sz * _K**2,
            color=_mod_color,
            alpha=0.88,
            edgecolors="#0f172a",
            linewidths=0.8 * _K,
            zorder=4,
            label=_mkey if _mkey not in _mod_seen else None,
        )
        _mod_seen.add(_mkey)

    _label_specs = {
        "audiffren16": (18.5, 17.5, "left"),
        "bargiotas21": (18.5, 36.5, "left"),
        "cherian26": (30.0, 77.0, "center"),
        "lions16": (47.0, 47.0, "center"),
        "engel25": (52.0, 19.5, "center"),
        "laboissiere16": (175.0, 39.0, "left"),
        "boari21": (175.0, 22.0, "left"),
        "santos16": (195.0, 78.0, "left"),
        "santos17": (195.0, 50.0, "left"),
        "wang20": (66.0, 310.0, "right"),
        "funato16": (210.0, 265.0, "center"),
        "lau26": (235.0, 158.0, "center"),
        "hagio19": (735.0, 34.0, "right"),
        "streepey21": (700.0, 60.0, "right"),
        "aprigio21": (740.0, 118.0, "right"),
        "leeuwis26": (740.0, 180.0, "right"),
        "mangalam25": (690.0, 300.0, "right"),
    }
    for _r in _df_c:
        _tx, _ty, _ha = _label_specs[_r["dataset"]]
        _use_arrow = _r["dataset"] in (
            "audiffren16", "bargiotas21", "lions16", "engel25",
            "laboissiere16", "boari21", "santos16", "santos17", "funato16",
        )
        _ax3.annotate(
            _r["dataset"],
            xy=(_r["fs_min_hz"], _r["dur_med_s"]),
            xytext=(_tx, _ty),
            ha=_ha,
            va="center",
            fontsize=_fs(6.9),
            fontweight="normal",
            color="#0f172a",
            arrowprops={"arrowstyle": "-", "lw": 0.65 * _K, "color": "#64748b"} if _use_arrow else None,
        )
    _ax3.text(106, 15.6, "100 Hz target", fontsize=_fs(7.0), fontweight="bold", color="#0f766e", va="bottom")
    _ax3.set_xscale("log")
    _ax3.set_yscale("log")
    _ax3.set_xticks([25, 50, 100, 200, 1000])
    _ax3.set_xticklabels(["25", "50", "100", "200", "1000"], fontsize=_fs(8.2))
    _ax3.xaxis.set_minor_formatter(mticker.NullFormatter())
    _ax3.set_yticks([20, 30, 60, 120, 300])
    _ax3.set_yticklabels(["20", "30", "60", "120", "300"], fontsize=_fs(8.2))
    _ax3.yaxis.set_minor_formatter(mticker.NullFormatter())
    _ax3.set_xlim(16, 1650)
    _ax3.set_ylim(13.5, 520)
    _ax3.set_xlabel("Native sampling rate (Hz)", fontsize=_fs(9.0), fontweight="normal")
    _ax3.set_ylabel("Median trial duration (s)", fontsize=_fs(9.0), fontweight="normal")
    _ax3.set_title("c  Acquisition heterogeneity (fs × T)", loc="left", fontsize=_fs(10.2), fontweight="bold")
    _ax3.spines[["top", "right"]].set_visible(False)
    _ax3.grid(True, which="major", alpha=0.22)
    _ax3.legend(
        loc="center left",
        bbox_to_anchor=(0.01, 0.675),
        frameon=True,
        fontsize=_fs(6.3),
        markerscale=0.48,
        framealpha=0.95,
        edgecolor="#cbd5e1",
    )

    # Panel d: Multi-dimensional protocol & metadata coverage heatmap across all 17 harmonized datasets
    _ds_heat = list(reversed(_ds_order))  # largest record count at top
    _cond_cols = [
        ("EO\nrigid", lambda r, s: int(r.filter((pl.col("vision") == "open") & (pl.col("surface") == "rigid")).height)),
        ("EC\nrigid", lambda r, s: int(r.filter((pl.col("vision") == "closed") & (pl.col("surface") == "rigid")).height)),
        ("EO\nfoam", lambda r, s: int(r.filter((pl.col("vision") == "open") & (pl.col("surface") == "foam")).height)),
        ("EC\nfoam", lambda r, s: int(r.filter((pl.col("vision") == "closed") & (pl.col("surface") == "foam")).height)),
        ("Unstab.\n/ VR", lambda r, s: int(r.filter((pl.col("vision") == "vr_moving") | (~pl.col("surface").is_in(["rigid", "foam"]))).height)),
        ("Age", lambda r, s: int(round(100.0 * float((s["age_years"].is_not_null()).mean())))),
        ("Sex /\ngender", lambda r, s: int(round(100.0 * float((s["sex"].is_not_null()).mean())))),
        ("Height", lambda r, s: int(round(100.0 * float((s["height_m"].is_not_null()).mean())))),
    ]
    _mat_val = np.zeros((len(_ds_heat), len(_cond_cols)), dtype=float)
    _mat_norm = np.zeros_like(_mat_val)
    for _ri, _dsn in enumerate(_ds_heat):
        _r_sub = records.filter(pl.col("dataset") == _dsn)
        _s_sub = subjects.filter(pl.col("dataset") == _dsn)
        for _ci, (_, _fn) in enumerate(_cond_cols):
            _v = _fn(_r_sub, _s_sub)
            _mat_val[_ri, _ci] = _v
            if _ci < 5:
                _mat_norm[_ri, _ci] = np.log1p(_v) / np.log1p(550.0) if _v > 0 else np.nan
            else:
                _mat_norm[_ri, _ci] = _v / 100.0 if _v > 0 else np.nan

    # Draw left 5 columns (condition counts) in vibrant YlGnBu / Teal-Blue, right 3 columns (% metadata) in vibrant Purples/Amber-Teal
    _cmap_cnt = plt.get_cmap("YlGnBu").copy()
    _cmap_cnt.set_bad("#f1f5f9")
    _cmap_pct = plt.get_cmap("PuBuGn").copy()
    _cmap_pct.set_bad("#fef2f2")

    _left_m = np.full_like(_mat_norm, np.nan)
    _left_m[:, :5] = np.clip(_mat_norm[:, :5], 0.0, 1.0)
    _right_m = np.full_like(_mat_norm, np.nan)
    _right_m[:, 5:] = np.clip(_mat_norm[:, 5:], 0.0, 1.0)

    _ax4.imshow(_left_m, aspect="auto", cmap=_cmap_cnt, vmin=0.0, vmax=1.0, zorder=2)
    _ax4.imshow(
        _right_m,
        aspect="auto",
        cmap=plt.get_cmap("YlOrRd").copy() if False else plt.get_cmap("BuPu").copy(),
        vmin=0.0,
        vmax=1.0,
        zorder=3,
    )
    # Paint missing cells explicitly so left vs right missingness colors stay crisp
    for _ri in range(len(_ds_heat)):
        for _ci in range(len(_cond_cols)):
            _v = int(_mat_val[_ri, _ci])
            if _v == 0:
                _bg = "#f8fafc" if _ci < 5 else "#fef2f2"
                _ax4.add_patch(
                    plt.Rectangle((_ci - 0.5, _ri - 0.5), 1.0, 1.0, facecolor=_bg, edgecolor="white", lw=0.8 * _K, zorder=4)
                )
                _ax4.text(
                    _ci,
                    _ri,
                    "—" if _ci < 5 else "0%",
                    ha="center",
                    va="center",
                    fontsize=_fs(6.5),
                    color="#94a3b8" if _ci < 5 else "#dc2626",
                    zorder=5,
                )
            else:
                _ax4.add_patch(
                    plt.Rectangle((_ci - 0.5, _ri - 0.5), 1.0, 1.0, facecolor="none", edgecolor="white", lw=0.8 * _K, zorder=4)
                )
                _txt = f"{_v:,}" if _ci < 5 else f"{_v}%"
                _dark = _mat_norm[_ri, _ci] > 0.58
                _ax4.text(
                    _ci,
                    _ri,
                    _txt,
                    ha="center",
                    va="center",
                    fontsize=_fs(6.4),
                    fontweight="bold" if _dark else "normal",
                    color="white" if _dark else "#0f172a",
                    zorder=5,
                )

    _ax4.axvline(4.5, color="#0f172a", lw=1.6 * _K, zorder=6)
    _ax4.set_xticks(np.arange(len(_cond_cols)))
    _ax4.set_xticklabels([c[0] for c in _cond_cols], fontsize=_fs(7.4), fontweight="normal")
    _ax4.set_yticks(np.arange(len(_ds_heat)))
    _ax4.set_yticklabels(_ds_heat, fontsize=_fs(7.6))
    _ax4.set_title("d  Condition counts & metadata completeness (%)", loc="left", fontsize=_fs(10.2), fontweight="bold")
    _ax4.tick_params(length=0)
    for _sp in _ax4.spines.values():
        _sp.set_visible(False)

    for _axx in _fig.axes:
        for _sp in _axx.spines.values():
            _sp.set_linewidth(0.8 * _K)
        for _axis in (_axx.xaxis, _axx.yaxis):
            for _which, _len0, _wid0 in (("major", 3.5, 0.8), ("minor", 2.0, 0.6)):
                _cur = _axis.get_tick_params(which=_which).get("length", _len0)
                _axis.set_tick_params(which=_which, length=_cur * _K, width=_wid0 * _K, pad=3.5 * _K)
    _fig.tight_layout(w_pad=2.0 * _K, h_pad=2.2 * _K)
    fig_overview_pdf = FIGURES_DIR / "fig_corpus_overview.pdf"
    fig_overview_svg = FIGURES_DIR / "fig_corpus_overview.svg"
    fig_overview_png = FIGURES_DIR / "fig_corpus_overview.png"
    _fig.savefig(fig_overview_pdf, bbox_inches="tight", metadata=PDF_SAVE_META)
    _fig.savefig(fig_overview_svg, bbox_inches="tight", metadata=SVG_SAVE_META)
    _fig.savefig(fig_overview_png, dpi=300, bbox_inches="tight")
    plt.close(_fig)
    mo.output.replace(
        mo.vstack([mo.md("### Figure 2 — Harmonized corpus landscape"), mo.image(src=fig_overview_png, width=880)])
    )
    return fig_overview_pdf, fig_overview_png


@app.cell
def _(
    FIGURES_DIR,
    PDF_SAVE_META,
    SVG_SAVE_META,
    features,
    harmonized,
    ib,
    mm_alignment,
    mo,
    mpatches,
    mticker,
    np,
    pl,
    plt,
    records,
    repo_root,
    romberg_by_ds,
    romberg_df,
    sample_pair_meta,
    sp_signal,
    surface_ratio_by_ds,
    surface_ratio_df,
):
    # Figure is drawn at final size (180 mm wide): design-space sizes are multiplied by _K and
    # fonts are floored at 5.5 pt so that no label falls below journal minimums.
    _K = 7.09 / 9.81

    def _fs(_pt):
        return max(5.5, round(_pt * _K, 2))

    # Figure 3 (3x2): Multi-level analytical showcase sized for crisp print readability —
    # Row 1: a) 2D stabilogram (santos16__108), b) 60 s AP & ML time series
    # Row 2: c) log-log Welch PSD, d) paired Romberg & surface ratios (full log range, zero clipping)
    # Row 3: e) lifespan, clinical & medication cohorts, f) multimodal COP-CoM synchronization
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _rng = np.random.default_rng(42)
    _fig, ((_ax1, _ax2), (_ax3, _ax4), (_ax5, _ax6)) = plt.subplots(
        3,
        2,
        figsize=(9.8 * _K, 9.3 * _K),
        gridspec_kw={"width_ratios": [1.0, 1.08], "height_ratios": [1.0, 1.05, 1.05]},
    )

    # Fetch representative paired trials once for Panels a, b, c (selected by empirical older-adult medians)
    _rids = [sample_pair_meta["rid_eo_rigid"], sample_pair_meta["rid_ec_foam"]]
    _sig = harmonized.signals("cop", lazy=False, record_ids=_rids).sort(["record_id", "sample"])
    _s_eo = _sig.filter(pl.col("record_id") == _rids[0])
    _s_ec = _sig.filter(pl.col("record_id") == _rids[1])

    _ml_ec, _ap_ec = _s_ec["cop_ml"].to_numpy(), _s_ec["cop_ap"].to_numpy()
    _ml_eo, _ap_eo = _s_eo["cop_ml"].to_numpy(), _s_eo["cop_ap"].to_numpy()
    _t_eo = np.arange(len(_ap_eo), dtype=float) / 100.0
    _t_ec = np.arange(len(_ap_ec), dtype=float) / 100.0
    _ell_ec = ib.confidence_ellipse(_ml_ec, _ap_ec, level=0.95, method="chi2", angle_mode="signed_ml")
    _ell_eo = ib.confidence_ellipse(_ml_eo, _ap_eo, level=0.95, method="chi2", angle_mode="signed_ml")
    _vel_map = {
        r["record_id"]: float(r["cop_mean_vel_2d"])
        for r in features.filter(pl.col("record_id").is_in(_rids))
        .select(["record_id", "cop_mean_vel_2d"])
        .to_dicts()
    }
    _vel_eo = _vel_map[_rids[0]]
    _vel_ec = _vel_map[_rids[1]]

    # Panel a: Canonical 2D COP stabilogram with filled 95% prediction (dispersion) ellipses
    for _ell, _fc, _ec in (
        (_ell_ec, "#e64b35", "#b91c1c"),
        (_ell_eo, "#2563eb", "#1d4ed8"),
    ):
        _ax1.add_patch(
            mpatches.Ellipse(
                (0.0, 0.0),
                width=2.0 * _ell["major"],
                height=2.0 * _ell["minor"],
                angle=_ell["angle_deg"],
                facecolor=_fc,
                alpha=0.14,
                edgecolor=_ec,
                lw=2.0 * _K,
                zorder=3,
            )
        )
    _ax1.plot(_ml_ec, _ap_ec, color="#e64b35", lw=0.75 * _K, alpha=0.65, zorder=2, label=f"EC foam ({_ell_ec['area']:.0f} mm²)")
    _ax1.plot(_ml_eo, _ap_eo, color="#2563eb", lw=0.95 * _K, alpha=0.95, zorder=4, label=f"EO rigid ({_ell_eo['area']:.0f} mm²)")
    _ax1.axhline(0, color="#64748b", ls=":", lw=0.7 * _K)
    _ax1.axvline(0, color="#64748b", ls=":", lw=0.7 * _K)
    _ax1.text(
        0.97,
        0.04,
        f"Area ×{_ell_ec['area'] / _ell_eo['area']:.1f}\nVel. ×{_vel_ec / _vel_eo:.1f}",
        transform=_ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=_fs(8.3),
        fontweight="bold",
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#fef2f2", "edgecolor": "#fca5a5", "lw": 0.9 * _K},
    )
    _ax1.set_aspect("equal", adjustable="datalim")
    _ax1.tick_params(labelsize=_fs(8.5))
    _ax1.set_xlabel("COP ML (mm, +right)", fontsize=_fs(9.5), fontweight="normal")
    _ax1.set_ylabel("COP AP (mm, +anterior)", fontsize=_fs(9.5), fontweight="normal")
    _ax1.set_title("a  COP stabilogram & 95% ellipses", loc="left", fontsize=_fs(10.6), fontweight="bold")
    _ax1.spines[["top", "right"]].set_visible(False)
    _ax1.legend(loc="upper left", frameon=True, fontsize=_fs(8.3), framealpha=0.95, edgecolor="#cbd5e1")
    _ax1.grid(True, alpha=0.2)

    # Panel b: Paired 60 s AP & ML sway time series with zero sample clipping (verified programmatically)
    # Lane geometry is derived from the plotted signals so the no-clipping guarantee holds for any selected trial
    _peak_mm = max(float(np.max(np.abs(_arr))) for _arr in (_ap_ec, _ml_ec, _ap_eo, _ml_eo))
    _half_mm = 10.0 * float(np.ceil(1.05 * _peak_mm / 10.0))
    _tick_mm = 30.0 if _half_mm >= 40.0 else (20.0 if _half_mm >= 25.0 else 10.0)
    _ap_off = _half_mm
    _ml_off = -_half_mm
    _y_lo = -2.0 * _half_mm
    _y_hi = 2.35 * _half_mm
    assert float(np.max(_ap_ec + _ap_off)) < _y_hi and float(np.min(_ap_ec + _ap_off)) > 0.0
    assert float(np.max(_ml_ec + _ml_off)) < 0.0 and float(np.min(_ml_ec + _ml_off)) > _y_lo
    _ax2.plot(_t_ec, _ap_ec + _ap_off, color="#e64b35", lw=0.95 * _K, alpha=0.85, label="EC foam")
    _ax2.plot(_t_eo, _ap_eo + _ap_off, color="#2563eb", lw=1.05 * _K, alpha=0.95, label="EO rigid")
    _ax2.plot(_t_ec, _ml_ec + _ml_off, color="#e64b35", lw=0.95 * _K, alpha=0.85)
    _ax2.plot(_t_eo, _ml_eo + _ml_off, color="#2563eb", lw=1.05 * _K, alpha=0.95)
    _ax2.axhline(_ap_off, color="#94a3b8", ls=":", lw=0.65 * _K)
    _ax2.axhline(_ml_off, color="#94a3b8", ls=":", lw=0.65 * _K)
    _ax2.axhline(0.0, color="#cbd5e1", ls="-", lw=0.85 * _K)
    _ax2.text(1.2, _y_hi - 4.0, "AP (+anterior)", fontsize=_fs(8.4), fontweight="bold", color="#334155", va="top")
    _ax2.text(1.2, -3.5, "ML (+right)", fontsize=_fs(8.4), fontweight="bold", color="#334155", va="top")
    _ax2.set_xlim(0, 60)
    _ax2.set_ylim(_y_lo, _y_hi)
    _ax2.set_yticks(
        [_ml_off - _tick_mm, _ml_off, _ml_off + _tick_mm, _ap_off - _tick_mm, _ap_off, _ap_off + _tick_mm]
    )
    _ax2.set_yticklabels(
        [f"−{_tick_mm:.0f}", "0", f"+{_tick_mm:.0f}", f"−{_tick_mm:.0f}", "0", f"+{_tick_mm:.0f}"], fontsize=_fs(8.5)
    )
    _ax2.tick_params(axis="x", labelsize=_fs(8.5))
    _ax2.set_xlabel("Time (s, harmonized 100 Hz grid)", fontsize=_fs(9.5), fontweight="normal")
    _ax2.set_ylabel("COP displacement (mm)", fontsize=_fs(9.5), fontweight="normal")
    _ax2.set_title("b  Harmonized 100 Hz time series", loc="left", fontsize=_fs(10.6), fontweight="bold")
    _ax2.spines[["top", "right"]].set_visible(False)
    _ax2.legend(loc="upper right", frameon=True, fontsize=_fs(8.3), ncol=2, framealpha=0.95, edgecolor="#cbd5e1")
    _ax2.grid(True, axis="x", alpha=0.2)

    # Panel c: Log-log Welch Power Spectral Density (AP & ML, 0.1–8 Hz)
    _f_eo, _p_eo_ap = sp_signal.welch(_ap_eo, fs=100.0, nperseg=1000, detrend="constant")
    _, _p_eo_ml = sp_signal.welch(_ml_eo, fs=100.0, nperseg=1000, detrend="constant")
    _f_ec, _p_ec_ap = sp_signal.welch(_ap_ec, fs=100.0, nperseg=1000, detrend="constant")
    _, _p_ec_ml = sp_signal.welch(_ml_ec, fs=100.0, nperseg=1000, detrend="constant")
    _m_f = (_f_eo >= 0.1) & (_f_eo <= 8.0)

    _ax3.axvspan(0.15, 5.0, color="#f0fdfa", alpha=0.65, zorder=0)
    _ax3.loglog(_f_ec[_m_f], _p_ec_ap[_m_f], color="#e64b35", lw=1.7 * _K, label="EC foam AP")
    _ax3.loglog(_f_ec[_m_f], _p_ec_ml[_m_f], color="#f59e0b", lw=1.35 * _K, ls="--", label="EC foam ML")
    _ax3.loglog(_f_eo[_m_f], _p_eo_ap[_m_f], color="#2563eb", lw=1.7 * _K, label="EO rigid AP")
    _ax3.loglog(_f_eo[_m_f], _p_eo_ml[_m_f], color="#00b4d8", lw=1.35 * _K, ls="--", label="EO rigid ML")
    _ax3.axvline(5.0, color="#0f766e", ls=":", lw=1.0 * _K)
    _ax3.text(0.17, 2.5e-4, "Postural band\n(0.15–5 Hz)", fontsize=_fs(8.2), fontweight="bold", color="#0f766e", va="bottom")
    _ax3.set_xlim(0.09, 8.5)
    _shown = np.stack([_psd[_m_f] for _psd in (_p_eo_ap, _p_eo_ml, _p_ec_ap, _p_ec_ml)])
    if not np.all(np.isfinite(_shown) & (_shown > 0)):
        raise ValueError("Displayed Welch spectra must be finite and positive on the log scale")
    _ax3.set_ylim(float(_shown.min()) / 1.5, float(_shown.max()) * 1.5)
    _bottom, _top = _ax3.get_ylim()
    assert np.all((_shown > _bottom) & (_shown < _top))
    _ax3.set_xticks([0.1, 0.5, 1.0, 2.0, 5.0])
    _ax3.set_xticklabels(["0.1", "0.5", "1", "2", "5"], fontsize=_fs(8.5))
    _ax3.tick_params(axis="y", labelsize=_fs(8.5))
    _ax3.xaxis.set_minor_formatter(mticker.NullFormatter())
    _ax3.set_xlabel("Frequency (Hz, log scale)", fontsize=_fs(9.5), fontweight="normal")
    _ax3.set_ylabel("Welch PSD (mm²/Hz)", fontsize=_fs(9.5), fontweight="normal")
    _ax3.set_title("c  Spectral sway shift (Welch PSD)", loc="left", fontsize=_fs(10.6), fontweight="bold")
    _ax3.spines[["top", "right"]].set_visible(False)
    _ax3.legend(loc="upper right", frameon=True, fontsize=_fs(8.1), framealpha=0.95, edgecolor="#cbd5e1")
    _ax3.grid(True, which="major", alpha=0.22)

    # Panel d: Individual participant jitter + bold median/IQR for Romberg quotient & Surface ratio
    # Full log range exposes all 509 Romberg ratios and all 241 surface ratios with zero clipped points.
    _rq_rows = romberg_by_ds.to_dicts()
    _sr_rows = surface_ratio_by_ds.to_dicts()
    _y_rq = np.arange(len(_rq_rows))
    _y_sr = np.arange(len(_sr_rows)) + len(_rq_rows) + 1.15
    _d_xmin, _d_xmax = 0.24, 7.2

    _ax4.axvspan(0.95, 1.05, color="#f1f5f9", alpha=0.9, zorder=0)
    _ax4.axvline(1.0, color="#475569", ls="--", lw=1.0 * _K, zorder=1)
    for _i, _r in enumerate(_rq_rows):
        _pts = (
            romberg_df.filter(pl.col("dataset") == _r["dataset"])
            .sort("person_key")["cop_mean_vel_2d_romberg"]
            .to_numpy()
        )
        assert float(np.min(_pts)) > _d_xmin and float(np.max(_pts)) < _d_xmax
        _jit = _y_rq[_i] + _rng.uniform(-0.22, 0.22, size=len(_pts))
        _ax4.scatter(_pts, _jit, s=13 * _K**2, color="#38bdf8", alpha=0.35, edgecolors="none", zorder=2)
        _ax4.errorbar(
            _r["med_rq_vel"],
            _y_rq[_i],
            xerr=[[_r["med_rq_vel"] - _r["q25_rq_vel"]], [_r["q75_rq_vel"] - _r["med_rq_vel"]]],
            fmt="o",
            color="#1d4ed8",
            ecolor="#1d4ed8",
            markeredgecolor="white",
            markeredgewidth=0.6 * _K,
            capsize=3 * _K,
            lw=1.7 * _K,
            ms=6.6 * _K,
            zorder=4,
            label="Romberg (EC / EO)" if _i == 0 else None,
        )
    for _i, _r in enumerate(_sr_rows):
        _pts = (
            surface_ratio_df.filter(pl.col("dataset") == _r["dataset"])
            .sort("person_key")["cop_mean_vel_2d_surface_ratio"]
            .to_numpy()
        )
        assert float(np.min(_pts)) > _d_xmin and float(np.max(_pts)) < _d_xmax
        _jit = _y_sr[_i] + _rng.uniform(-0.22, 0.22, size=len(_pts))
        _ax4.scatter(_pts, _jit, s=13 * _K**2, color="#fb923c", alpha=0.35, edgecolors="none", zorder=2)
        _ax4.errorbar(
            _r["med_sr_vel"],
            _y_sr[_i],
            xerr=[[_r["med_sr_vel"] - _r["q25_sr_vel"]], [_r["q75_sr_vel"] - _r["med_sr_vel"]]],
            fmt="s",
            color="#dc2626",
            ecolor="#dc2626",
            markeredgecolor="white",
            markeredgewidth=0.6 * _K,
            capsize=3 * _K,
            lw=1.7 * _K,
            ms=6.4 * _K,
            zorder=4,
            label="Surface (foam / rigid)" if _i == 0 else None,
        )
    _ax4.axhline(len(_rq_rows) + 0.08, color="#cbd5e1", ls="-", lw=0.9 * _K)
    _ylabels = [f"{r['dataset']} (n={r['n_subjects']})" for r in _rq_rows] + [
        f"{r['dataset']} (n={r['n_subjects']})" for r in _sr_rows
    ]
    _ax4.set_xscale("log")
    _ax4.set_xlim(_d_xmin, _d_xmax)
    _ax4.set_xticks([0.3, 0.5, 1.0, 2.0, 4.0, 6.0])
    _ax4.set_xticklabels(["0.3", "0.5", "1", "2", "4", "6"], fontsize=_fs(8.5))
    _ax4.xaxis.set_minor_formatter(mticker.NullFormatter())
    _ax4.set_yticks(list(_y_rq) + list(_y_sr))
    _ax4.set_yticklabels(_ylabels, fontsize=_fs(8.4))
    _ax4.set_xlabel("Paired 2D COP velocity ratio (log scale, median & IQR)", fontsize=_fs(9.3), fontweight="normal")
    _ax4.set_title("d  Paired sensory ratios across studies", loc="left", fontsize=_fs(10.6), fontweight="bold")
    _ax4.spines[["top", "right"]].set_visible(False)
    _ax4.set_ylim(-0.7, float(_y_sr[-1]) + 1.15)
    _ax4.text(
        _d_xmin * 1.06, float(_y_sr[-1]) + 0.72, "Foam / rigid (EO)",
        fontsize=_fs(8.3), fontweight="bold", color="#dc2626", ha="left", va="center",
    )
    _ax4.text(
        _d_xmin * 1.06, len(_rq_rows) - 0.36, "EC / EO (rigid)",
        fontsize=_fs(8.3), fontweight="bold", color="#1d4ed8", ha="left", va="center",
    )
    _ax4.grid(True, axis="x", which="major", alpha=0.22)

    # Panel e: Cross-cohort & integrated-covariate clinical stratification (EO rigid subject medians)
    # Labels explicitly document broader cohort composition (healthy + community; aged >=60 + older non-fallers).
    _eo_all = ib.filter_records(
        harmonized, vision="open", surface="rigid", modalities=["cop_2d"], deduplicate_overlaps="pool_include"
    )
    _b_enr, _ = ib.attach_integrated_covariates(
        _eo_all.filter(pl.col("dataset") == "boari21"),
        covariates=("medication_state",),
        repo_root=repo_root,
        download=True,
        require_verified=True,
    )
    # Non-clinical reference strata: single-task baseline conditions only (as in the pooled analyses)
    _eo_ref = ib.filter_records(
        harmonized,
        baseline_only=True,
        vision="open",
        surface="rigid",
        modalities=["cop_2d"],
        deduplicate_overlaps="pool_include",
    )
    _strata_defs = [
        (
            "Young <40 y\n(healthy + comm.)",
            _eo_ref.filter((pl.col("clinical_group").is_in(["healthy", "community_adult"])) & (pl.col("age_years") < 40.0)),
            "#2563eb",
        ),
        (
            "Older ≥60 y / non-fallers\n(non-clinical)",
            _eo_ref.filter(
                (pl.col("clinical_group").is_in(["healthy", "community_adult", "elderly_nonfaller"]))
                & ((pl.col("age_years") >= 60.0) | (pl.col("clinical_group") == "elderly_nonfaller"))
            ),
            "#00b4d8",
        ),
        (
            "PD med-ON\n(boari21)",
            _b_enr.filter(pl.col("medication_state") == "on"),
            "#00a087",
        ),
        (
            "PD med-OFF\n(boari21)",
            _b_enr.filter(pl.col("medication_state") == "off"),
            "#f59e0b",
        ),
        (
            "PD VR-tunnel\n(engel25)",
            _eo_all.filter((pl.col("dataset") == "engel25") & (pl.col("clinical_group") == "parkinsons")),
            "#7c3aed",
        ),
        (
            "Parkinsonian\n(bargiotas21)",
            _eo_all.filter(pl.col("dataset") == "bargiotas21"),
            "#e64b35",
        ),
    ]
    _y_e = np.arange(len(_strata_defs))
    _e_labels = []
    for _i, (_lbl, _df_st, _col) in enumerate(_strata_defs):
        # Sort by subject_id before RNG jitter for cross-process determinism
        _s_vals = (
            _df_st.group_by("subject_id")
            .agg(pl.col("cop_mean_vel_2d").median().alias("v"))
            .filter(pl.col("v").is_not_null())
            .sort("subject_id")["v"]
            .to_numpy()
        )
        _jit = _y_e[_i] + _rng.uniform(-0.22, 0.22, size=len(_s_vals))
        _ax5.scatter(_s_vals, _jit, s=15 * _K**2, color=_col, alpha=0.36, edgecolors="none", zorder=2)
        _q25, _med, _q75 = np.percentile(_s_vals, [25, 50, 75])
        _ax5.errorbar(
            _med,
            _y_e[_i],
            xerr=[[_med - _q25], [_q75 - _med]],
            fmt="D",
            color=_col,
            ecolor="#0f172a",
            markeredgecolor="white",
            markeredgewidth=0.6 * _K,
            capsize=3 * _K,
            lw=1.6 * _K,
            ms=6.8 * _K,
            zorder=4,
        )
        _lbl_lines = _lbl.splitlines()
        _e_labels.append(f"{_lbl_lines[0]}\n{_lbl_lines[1]} (n={len(_s_vals)})")
    _ax5.set_xscale("log")
    _ax5.set_xticks([3, 5, 10, 20, 40, 80])
    _ax5.set_xticklabels(["3", "5", "10", "20", "40", "80"], fontsize=_fs(8.5))
    _ax5.xaxis.set_minor_formatter(mticker.NullFormatter())
    _ax5.set_yticks(_y_e)
    _ax5.set_yticklabels(_e_labels, fontsize=_fs(8.1))
    _ax5.set_xlim(2.5, 95)
    _ax5.set_xlabel("Subject median EO rigid COP velocity (mm/s, log)", fontsize=_fs(9.3), fontweight="normal")
    _ax5.set_title("e  Lifespan, clinical & medication cohorts", loc="left", fontsize=_fs(10.6), fontweight="bold")
    _ax5.spines[["top", "right"]].set_visible(False)
    _ax5.grid(True, axis="x", which="major", alpha=0.22)

    # Panel f: Multimodal COP-CoM correlation distributions (bars + IQR whiskers + lag badges)
    _mm_rows = mm_alignment.to_dicts()
    _mm_raw = records.filter(pl.col("has_cop") & pl.col("has_com"))
    _x = np.arange(len(_mm_rows))
    _w = 0.34
    _r_ap = [r["med_r_ap"] for r in _mm_rows]
    _r_ml = [r["med_r_ml"] for r in _mm_rows]
    _ax6.bar(_x - _w / 2, _r_ap, width=_w, color="#00a087", alpha=0.88, edgecolor="#065f46", linewidth=0.7 * _K, label="AP correlation")
    _ax6.bar(_x + _w / 2, _r_ml, width=_w, color="#00b4d8", alpha=0.88, edgecolor="#0369a1", linewidth=0.7 * _K, label="ML correlation")
    for _i, _r in enumerate(_mm_rows):
        _sub_mm = _mm_raw.filter(pl.col("dataset") == _r["dataset"])
        for _col_name, _dx in (("cop_com_corr_ap", -_w / 2), ("cop_com_corr_ml", _w / 2)):
            _vals = _sub_mm[_col_name].drop_nulls().to_numpy()
            _q25, _q75 = np.percentile(_vals, [25, 75])
            _ax6.plot([_x[_i] + _dx, _x[_i] + _dx], [_q25, _q75], color="#0f172a", lw=1.8 * _K, zorder=5)
            _ax6.scatter([_x[_i] + _dx], [np.median(_vals)], s=18 * _K**2, color="white", edgecolors="#0f172a", lw=0.9 * _K, zorder=6)
        _is_lag = abs(_r["med_lag_s"]) > 0.1
        _ax6.text(
            _x[_i],
            max(_r["med_r_ap"], _r["med_r_ml"]) + 0.055,
            f"lag {_r['med_lag_s']:+.2f} s".replace("-", "\u2212"),
            ha="center",
            va="bottom",
            fontsize=_fs(8.3),
            fontweight="bold",
            color="#b91c1c" if _is_lag else "#065f46",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "#fef2f2" if _is_lag else "#ecfdf5",
                "edgecolor": "#fca5a5" if _is_lag else "#6ee7b7",
                "lw": 0.9 * _K,
            },
        )
    _ax6.set_xticks(_x)
    _ax6.set_xticklabels(
        [f"{r['dataset']}\n(n={r['n_records']})" for r in _mm_rows], fontsize=_fs(8.6), fontweight="normal"
    )
    _ax6.tick_params(axis="y", labelsize=_fs(8.5))
    _ax6.set_ylim(0.0, 1.20)
    _ax6.set_ylabel("COP–CoM correlation (r, median & IQR)", fontsize=_fs(9.5), fontweight="normal")
    _ax6.set_title("f  Multimodal COP–CoM synchronization", loc="left", fontsize=_fs(10.6), fontweight="bold")
    _ax6.spines[["top", "right"]].set_visible(False)
    _ax6.legend(loc="lower right", frameon=True, fontsize=_fs(8.2), framealpha=0.95, edgecolor="#cbd5e1")
    _ax6.grid(True, axis="y", alpha=0.22)

    for _axx in _fig.axes:
        for _sp in _axx.spines.values():
            _sp.set_linewidth(0.8 * _K)
        for _axis in (_axx.xaxis, _axx.yaxis):
            for _which, _len0, _wid0 in (("major", 3.5, 0.8), ("minor", 2.0, 0.6)):
                _cur = _axis.get_tick_params(which=_which).get("length", _len0)
                _axis.set_tick_params(which=_which, length=_cur * _K, width=_wid0 * _K, pad=3.5 * _K)
    _fig.tight_layout(w_pad=1.8 * _K, h_pad=2.0 * _K)
    fig_usage_pdf = FIGURES_DIR / "fig_usage_signal_conditions.pdf"
    fig_usage_svg = FIGURES_DIR / "fig_usage_signal_conditions.svg"
    fig_usage_png = FIGURES_DIR / "fig_usage_signal_conditions.png"
    _fig.savefig(fig_usage_pdf, bbox_inches="tight", metadata=PDF_SAVE_META)
    _fig.savefig(fig_usage_svg, bbox_inches="tight", metadata=SVG_SAVE_META)
    _fig.savefig(fig_usage_png, dpi=300, bbox_inches="tight")
    plt.close(_fig)
    mo.output.replace(
        mo.vstack([mo.md("### Figure 3 — Multi-level analytical showcase"), mo.image(src=fig_usage_png, width=820)])
    )
    return fig_usage_pdf, fig_usage_png


@app.cell
def _(
    FIGURES_DIR,
    PDF_SAVE_META,
    SVG_SAVE_META,
    eo_comm_baseline,
    harmonized,
    ib,
    math,
    mo,
    mticker,
    np,
    pl,
    plotting,
    plt,
    rep_area_matched,
    rep_area_unmatched,
    rep_vel_healthy,
    repo_root,
    sp_stats,
):
    # Figure is drawn at final size (180 mm wide): design-space sizes are multiplied by _K and
    # fonts are floored at 5.5 pt so that no label falls below journal minimums.
    _K = 7.09 / 11.27

    def _fs(_pt):
        return max(5.5, round(_pt * _K, 2))

    # Figure 4 (2x2): Multi-level IPD synthesis & confidence diagnostics —
    # a) REML+HKSJ forest plot, b) duration windowing shift (first 20 s vs full),
    # c) discrete age-decade pooling, d) 17-dataset 4-domain CINeMA/GRADE confidence heatmap
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    _fig, ((_ax1, _ax2), (_ax3, _ax4)) = plt.subplots(
        2, 2, figsize=(11.4 * _K, 8.6 * _K), gridspec_kw={"width_ratios": [1.12, 1.0], "height_ratios": [1.0, 1.05]}
    )
    for _axx in _fig.axes:
        _axx.tick_params(labelsize=_fs(8.2))

    # Panel a: Custom vibrant forest plot with shaded pooled 95% CI ribbon & heterogeneity badge
    _ftbl = rep_vel_healthy.dataset_table
    _k = _ftbl.height
    _y_f = np.arange(_k, dtype=float)[::-1]
    _ax1.axvspan(rep_vel_healthy.ci95[0], rep_vel_healthy.ci95[1], color="#fee2e2", alpha=0.55, zorder=0)
    _ax1.axvline(rep_vel_healthy.pooled_estimate, color="#e64b35", ls=":", lw=1.1 * _K, zorder=1)

    _flabels = []
    for _idx, _row in enumerate(_ftbl.iter_rows(named=True)):
        _m = float(_row["mean_analysis_scale"])
        _se = float(_row["se_analysis_scale"])
        _tc = float(sp_stats.t.ppf(0.975, max(int(_row["n_subjects"]) - 1, 1)))
        _est, _lo, _hi = math.exp(_m), math.exp(_m - _tc * _se), math.exp(_m + _tc * _se)
        _ax1.errorbar(
            _est,
            _y_f[_idx],
            xerr=[[_est - _lo], [_hi - _est]],
            fmt="o",
            color="#2563eb",
            ecolor="#2563eb",
            markeredgecolor="white",
            markeredgewidth=0.6 * _K,
            capsize=3 * _K,
            lw=1.6 * _K,
            ms=6.4 * _K,
            zorder=4,
        )
        _flabels.append(f"{_row['dataset']} (N={_row['n_subjects']}, {_row['weight_pct']:.1f}%)")

    _y_pool = -1.25
    _ax1.axhline(-0.55, color="#cbd5e1", ls="-", lw=0.9 * _K)
    _ax1.plot(
        [rep_vel_healthy.pi95[0], rep_vel_healthy.pi95[1]],
        [_y_pool, _y_pool],
        color="#e64b35",
        lw=1.5 * _K,
        ls="--",
        zorder=3,
        label="95% PI (new dataset mean)",
    )
    _ax1.errorbar(
        rep_vel_healthy.pooled_estimate,
        _y_pool,
        xerr=[
            [rep_vel_healthy.pooled_estimate - rep_vel_healthy.ci95[0]],
            [rep_vel_healthy.ci95[1] - rep_vel_healthy.pooled_estimate],
        ],
        fmt="D",
        color="#e64b35",
        ecolor="#e64b35",
        markeredgecolor="white",
        markeredgewidth=0.6 * _K,
        ms=7.5 * _K,
        lw=2.3 * _K,
        capsize=4 * _K,
        zorder=5,
        label="REML+HKSJ 95% CI",
    )
    _ax1.set_xscale("log")
    _ax1.set_xticks([3, 5, 10, 20])
    _ax1.set_xticklabels(["3", "5", "10", "20"], fontsize=_fs(8.2))
    _ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    _ax1.set_yticks(list(_y_f) + [_y_pool])
    _ax1.set_yticklabels(_flabels + ["Pooled (geom. mean)"], fontsize=_fs(7.9))
    _ax1.set_ylim(-4.4, _k + 1.5)
    _ax1.set_xlabel("COP mean velocity (mm/s, log scale)", fontsize=_fs(9.0), fontweight="normal")
    _ax1.set_title("a  Baseline EO rigid COP velocity (REML+HKSJ)", loc="left", fontsize=_fs(10.2), fontweight="bold")
    _ax1.text(
        0.97,
        0.97,
        f"$I^2$ = {rep_vel_healthy.i2_pct:.1f}% · $\\tau/\\sigma$ = {rep_vel_healthy.tau_over_within_sd:.2f}",
        transform=_ax1.transAxes,
        ha="right",
        va="top",
        fontsize=_fs(7.3),
        fontweight="bold",
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#fef2f2", "edgecolor": "#fca5a5", "lw": 0.85 * _K},
    )
    _ax1.spines[["top", "right"]].set_visible(False)
    _ax1.legend(loc="lower right", frameon=True, fontsize=_fs(7.2), framealpha=0.95, edgecolor="#cbd5e1")
    _ax1.grid(True, axis="x", which="major", alpha=0.22)

    # Panel b: Vibrant duration-windowing dumbbell plot with directional shift & reduction callout
    _un_tbl = rep_area_unmatched.dataset_table.sort("dataset")
    _ma_tbl = rep_area_matched.dataset_table.sort("dataset")
    _ds_b = _un_tbl["dataset"].to_list()
    _y_b = np.arange(len(_ds_b))
    _un_est = _un_tbl["estimate_natural"].to_numpy()
    _ma_est = _ma_tbl["estimate_natural"].to_numpy()

    for _i in range(len(_ds_b)):
        _ax2.annotate(
            "",
            xy=(_ma_est[_i] * 1.07, _y_b[_i]),
            xytext=(_un_est[_i] * 0.94, _y_b[_i]),
            arrowprops={"arrowstyle": "-|>,head_length=0.38,head_width=0.22", "mutation_scale": 10.0 * _K, "lw": 1.35 * _K, "color": "#64748b"},
            zorder=2,
        )
    _ax2.scatter(
        _un_est, _y_b, color="#e64b35", edgecolors="white", linewidths=0.6 * _K, s=56 * _K**2, zorder=4, label="Unmatched (30–310 s)"
    )
    _ax2.scatter(
        _ma_est, _y_b, color="#00a087", marker="s", edgecolors="white", linewidths=0.6 * _K, s=52 * _K**2, zorder=4, label="Matched first 20 s"
    )

    _y_p = -1.25
    _ax2.axhline(-0.55, color="#cbd5e1", ls="-", lw=0.9 * _K)
    _ax2.errorbar(
        rep_area_unmatched.pooled_estimate,
        _y_p + 0.25,
        xerr=[
            [rep_area_unmatched.pooled_estimate - rep_area_unmatched.ci95[0]],
            [rep_area_unmatched.ci95[1] - rep_area_unmatched.pooled_estimate],
        ],
        fmt="D",
        color="#e64b35",
        markeredgecolor="white",
        markeredgewidth=0.5 * _K,
        ms=6.5 * _K,
        lw=1.9 * _K,
        capsize=3 * _K,
    )
    _ax2.errorbar(
        rep_area_matched.pooled_estimate,
        _y_p - 0.25,
        xerr=[
            [rep_area_matched.pooled_estimate - rep_area_matched.ci95[0]],
            [rep_area_matched.ci95[1] - rep_area_matched.pooled_estimate],
        ],
        fmt="D",
        color="#00a087",
        markeredgecolor="white",
        markeredgewidth=0.5 * _K,
        ms=6.5 * _K,
        lw=1.9 * _K,
        capsize=3 * _K,
    )
    _pct_drop = 100.0 * (1.0 - rep_area_matched.pooled_estimate / rep_area_unmatched.pooled_estimate)
    _ax2.text(
        0.97,
        0.46,
        f"Pooled: −{_pct_drop:.0f}%\n({rep_area_unmatched.pooled_estimate:.0f} → {rep_area_matched.pooled_estimate:.0f} mm²)\n$\\tau/\\sigma$: {rep_area_unmatched.tau_over_within_sd:.2f} → {rep_area_matched.tau_over_within_sd:.2f}",
        transform=_ax2.transAxes,
        ha="right",
        va="center",
        fontsize=_fs(7.1),
        fontweight="bold",
        color="#065f46",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#ecfdf5", "edgecolor": "#6ee7b7", "lw": 0.85 * _K},
    )
    _ax2.set_xscale("log")
    _ax2.set_xticks([30, 50, 100, 200, 500, 1000])
    _ax2.set_xticklabels(["30", "50", "100", "200", "500", "1000"], fontsize=_fs(8.2))
    _ax2.xaxis.set_minor_formatter(mticker.NullFormatter())
    _ax2.set_yticks(list(_y_b) + [_y_p])
    _ax2.set_yticklabels(_ds_b + ["Pooled REML"], fontsize=_fs(7.9))
    _ax2.set_ylim(-4.7, len(_ds_b) - 0.3)
    _ax2.set_xlabel("95% COP ellipse area (mm², log scale)", fontsize=_fs(9.0), fontweight="normal")
    _ax2.set_title("b  Equal-duration windowing (first 20 s vs full)", loc="left", fontsize=_fs(10.2), fontweight="bold")
    _ax2.spines[["top", "right"]].set_visible(False)
    _ax2.legend(loc="lower right", frameon=True, fontsize=_fs(7.2), framealpha=0.95, edgecolor="#cbd5e1")
    _ax2.grid(True, axis="x", which="major", alpha=0.22)

    # Panel c: Exploratory age-decade distribution with vivid palette & sparse-band shading
    _tmp_fig, _tmp_ax = plt.subplots()
    _, _, age_decade_table = plotting.plot_normative_by_age(
        eo_comm_baseline,
        "cop_mean_vel_2d",
        log_scale=True,
        min_datasets_per_decade=2,
        min_subjects_per_dataset=5,
        max_dominance_pct=75.0,
        ax=_tmp_ax,
        title="",
    )
    plt.close(_tmp_fig)

    _ax3.axvspan(40, 60, color="#f1f5f9", alpha=0.88, zorder=0)
    _ax3.axvspan(70, 90, color="#f1f5f9", alpha=0.88, zorder=0)
    _ax3.text(50, 2.3, "Sparse\n(suppressed)", fontsize=_fs(7.3), color="#64748b", ha="center", va="bottom", style="italic")
    _ax3.text(80, 2.3, "<2 qualifying\nstudies (n≥5)", fontsize=_fs(7.3), color="#64748b", ha="center", va="bottom", style="italic")

    _subj_age = (
        eo_comm_baseline.filter(
            pl.col("age_years").is_not_null() & pl.col("cop_mean_vel_2d").is_not_null()
        )
        .group_by(["dataset", "subject_id"])
        .agg(
            pl.col("age_years").median().alias("age_years"),
            pl.col("cop_mean_vel_2d").median().alias("cop_mean_vel_2d"),
        )
        .sort(["dataset", "subject_id"])
    )
    _vivid_ds = {
        "laboissiere16": "#2563eb",
        "leeuwis26": "#7c3aed",
        "mangalam25": "#e64b35",
        "santos16": "#f59e0b",
        "santos17": "#00a087",
        "wang20": "#ec4899",
    }
    for _dsn in sorted(_subj_age["dataset"].unique().to_list()):
        _sd = _subj_age.filter(pl.col("dataset") == _dsn)
        _ax3.scatter(
            _sd["age_years"].to_numpy(),
            _sd["cop_mean_vel_2d"].to_numpy(),
            s=22 * _K**2,
            alpha=0.62,
            color=_vivid_ds.get(_dsn, "#00b4d8"),
            edgecolors="white",
            linewidths=0.4 * _K,
            zorder=3,
            label=f"{_dsn} (n={_sd.height})",
        )

    _plotted_ci = False
    _plotted_ri = False
    for _drow in age_decade_table.to_dicts():
        if _drow["status"] != "supported":
            continue
        _lo_age = int(_drow["decade"].split("-")[0])
        _ctr = _lo_age + 5.0
        _est_v = float(_drow["pooled_estimate"])
        _ci_l, _ci_h = float(_drow["ci95_lo"]), float(_drow["ci95_hi"])
        if _drow["approx_indiv_ref95_lo"] is not None:
            _ax3.vlines(
                _ctr,
                float(_drow["approx_indiv_ref95_lo"]),
                float(_drow["approx_indiv_ref95_hi"]),
                colors="#e64b35",
                lw=7.5 * _K,
                alpha=0.25,
                zorder=4,
                label=None if _plotted_ri else "Approx. 95% indiv. RI (k≥5)",
            )
            _plotted_ri = True
        _ax3.errorbar(
            [_ctr],
            [_est_v],
            yerr=[[_est_v - _ci_l], [_ci_h - _est_v]],
            fmt="s",
            color="#0f172a",
            markeredgecolor="white",
            markeredgewidth=0.6 * _K,
            lw=2.1 * _K,
            ms=6.8 * _K,
            capsize=4 * _K,
            zorder=6,
            label=None if _plotted_ci else "Pooled REML+HKSJ (95% CI)",
        )
        _plotted_ci = True

    _ax3.set_yscale("log")
    _ax3.set_yticks([2, 3, 5, 10, 20, 30, 50])
    _ax3.set_yticklabels(["2", "3", "5", "10", "20", "30", "50"], fontsize=_fs(8.2))
    _ax3.yaxis.set_minor_formatter(mticker.NullFormatter())
    _ax3.set_xlim(15, 89)
    _ax3.set_ylim(2.0, 125.0)
    _ax3.set_title("c  Age-decade pooling (healthy + community)", loc="left", fontsize=_fs(10.2), fontweight="bold")
    _ax3.set_xlabel("Participant age (years)", fontsize=_fs(9.0), fontweight="normal")
    _ax3.set_ylabel("COP mean velocity (mm/s, log scale)", fontsize=_fs(9.0), fontweight="normal")
    _ax3.spines[["top", "right"]].set_visible(False)
    _ax3.legend(loc="upper left", frameon=True, fontsize=_fs(6.7), ncol=2, framealpha=0.95, edgecolor="#cbd5e1")
    _ax3.grid(True, which="major", alpha=0.22)

    # Panel d: 17-dataset CINeMA/GRADE-inspired 4-domain confidence matrix
    _conf_tbl = ib.dataset_confidence_table(
        harmonized, harmonized_only=True, repo_root=repo_root
    ).sort("dataset")
    _dom_cols = [
        ("signal_domain_concern", "Signal"),
        ("coordinate_domain_concern", "Coordinates"),
        ("metadata_domain_concern", "Metadata"),
        ("independence_domain_concern", "Independence"),
    ]
    _lvl_style = {
        "no_concerns": ("#00a087", "white", "Low"),
        "some_concerns": ("#f59e0b", "#0f172a", "Some"),
        "major_concerns": ("#e64b35", "white", "Major"),
        "not_assessed": ("#cbd5e1", "#334155", "N/A"),
    }
    _ds_conf = _conf_tbl["dataset"].to_list()
    _ax4.set_xlim(-0.5, len(_dom_cols) - 0.5)
    _ax4.set_ylim(len(_ds_conf) - 0.5, -0.5)
    for _ri, _crow in enumerate(_conf_tbl.to_dicts()):
        for _ci, (_dcol, _) in enumerate(_dom_cols):
            _lvl = str(_crow[_dcol])
            _bg, _fg, _short = _lvl_style.get(_lvl, ("#cbd5e1", "#334155", _lvl))
            _ax4.add_patch(
                plt.Rectangle(
                    (_ci - 0.46, _ri - 0.42),
                    0.92,
                    0.84,
                    facecolor=_bg,
                    edgecolor="white",
                    lw=1.2 * _K,
                    zorder=2,
                )
            )
            _ax4.text(
                _ci,
                _ri,
                _short,
                ha="center",
                va="center",
                fontsize=_fs(7.0),
                fontweight="bold",
                color=_fg,
                zorder=3,
            )
    _ax4.set_xticks(np.arange(len(_dom_cols)))
    _ax4.set_xticklabels([c[1] for c in _dom_cols], fontsize=_fs(8.0), fontweight="normal")
    _ax4.set_yticks(np.arange(len(_ds_conf)))
    _ax4.set_yticklabels(_ds_conf, fontsize=_fs(7.8))
    _ax4.tick_params(length=0)
    for _sp in _ax4.spines.values():
        _sp.set_visible(False)
    _ax4.set_title("d  Dataset confidence matrix", loc="left", fontsize=_fs(10.2), fontweight="bold")

    for _axx in _fig.axes:
        for _sp in _axx.spines.values():
            _sp.set_linewidth(0.8 * _K)
        for _axis in (_axx.xaxis, _axx.yaxis):
            for _which, _len0, _wid0 in (("major", 3.5, 0.8), ("minor", 2.0, 0.6)):
                _cur = _axis.get_tick_params(which=_which).get("length", _len0)
                _axis.set_tick_params(which=_which, length=_cur * _K, width=_wid0 * _K, pad=3.5 * _K)
    _fig.tight_layout(w_pad=2.0 * _K, h_pad=2.2 * _K)
    fig_pool_pdf = FIGURES_DIR / "fig_pooling_confidence.pdf"
    fig_pool_svg = FIGURES_DIR / "fig_pooling_confidence.svg"
    fig_pool_png = FIGURES_DIR / "fig_pooling_confidence.png"
    _fig.savefig(fig_pool_pdf, bbox_inches="tight", metadata=PDF_SAVE_META)
    _fig.savefig(fig_pool_svg, bbox_inches="tight", metadata=SVG_SAVE_META)
    _fig.savefig(fig_pool_png, dpi=300, bbox_inches="tight")
    plt.close(_fig)
    mo.output.replace(
        mo.vstack([mo.md("### Figure 4 — IPD pooling & confidence diagnostics"), mo.image(src=fig_pool_png, width=880)])
    )

    _supported_decades = age_decade_table.filter(
        age_decade_table["status"] == "supported"
    )["decade"].to_list()
    age_decade_summary = {
        "n_supported_decades": len(_supported_decades),
        "supported_decades_str": ", ".join(_d.replace("-", "\u2013") for _d in _supported_decades),
    }
    for _row in age_decade_table.to_dicts():
        if _row["decade"] == "20-29" and _row["pooled_estimate"] is not None and math.isfinite(_row["pooled_estimate"]):
            age_decade_summary["dec_20_29_est"] = f"{_row['pooled_estimate']:.2f}"
            age_decade_summary["dec_20_29_n"] = int(_row["n_subjects"])
            age_decade_summary["dec_20_29_k"] = int(_row["k_datasets"])
        if _row["decade"] == "60-69" and _row["pooled_estimate"] is not None and math.isfinite(_row["pooled_estimate"]):
            age_decade_summary["dec_60_69_est"] = f"{_row['pooled_estimate']:.2f}"
            age_decade_summary["dec_60_69_n"] = int(_row["n_subjects"])
            age_decade_summary["dec_60_69_k"] = int(_row["k_datasets"])

    # Laboratory support of each supported decade: qualifying datasets (>= 5 participants) and the
    # number of independent laboratories behind them (same-laboratory datasets count once)
    from ihds_balance.protocol import LAB_FAMILY_MAP as _lab_map

    _dec_subj = (
        eo_comm_baseline.filter(pl.col("age_years").is_not_null())
        .group_by(["dataset", "subject_id"])
        .agg(pl.col("age_years").first())
        .with_columns((pl.col("age_years") // 10 * 10).cast(pl.Int64).alias("dec_lo"))
        .group_by(["dec_lo", "dataset"])
        .len()
        .filter(pl.col("len") >= 5)
    )
    _dec_support = {}
    for _d in _supported_decades:
        _ds_q = sorted(_dec_subj.filter(pl.col("dec_lo") == int(_d.split("-")[0]))["dataset"].to_list())
        _dec_support[_d] = (_ds_q, len({_lab_map.get(_x, _x) for _x in _ds_q}))
    _single_lab = [_d for _d, (_ds_q, _n_labs) in _dec_support.items() if _n_labs == 1]
    # Text claim: exactly one supported decade rests on a single laboratory (60-69: santos16, santos17)
    assert _single_lab == ["60-69"] and _dec_support["60-69"][0] == ["santos16", "santos17"], _dec_support
    age_decade_summary["dec_60_69_labs"] = _dec_support["60-69"][1]

    return age_decade_summary, age_decade_table, fig_pool_pdf, fig_pool_png


@app.cell
def _(
    MANUSCRIPT_DIR,
    TABLES_DIR,
    VARIABLES_PATH,
    manuscript_stage,
    hashlib,
    json,
    software_citation,
    unverified_inputs,
    publish_manuscript_outputs,
    age_decade_summary,
    analysis_stats,
    bench_stats,
    corpus_stats,
    fig_arch_pdf,
    fig_overview_pdf,
    fig_pool_pdf,
    fig_usage_pdf,
    harmonized,
    integrated_summary_df,
    is_verified_release,
    metadata_sha256,
    metareg_stats,
    mo,
    notebook_sha256,
    package_version,
    prod_releases,
    protocol_stats,
    sample_pair_meta,
    toolkit_sha256,
    yaml,
):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Table 1: Complete 26-dataset integrated & harmonized inventory
    _t1_rows = []
    for _row in integrated_summary_df.to_dicts():
        _ds = str(_row["dataset"])
        _ds_lbl = f"`{_ds}` [@{_row['citekey']}]"
        if _ds == "oreilly25":
            _subj_str = f"{_row['int_subjects']}†"
            _rec_str = f"{corpus_stats['oreilly25_doc_trials']} (+{corpus_stats['oreilly25_undoc_trials']}†)"
        elif _ds == "oslo_standstill26":
            _subj_str = f"{_row['int_trials']:,}*"
            _rec_str = f"{_row['int_trials']:,}"
        else:
            _subj_str = f"{_row['int_subjects']:,}"
            _rec_str = (
                f"{_row['h_records']:,} ({_row['int_trials']:,})"
                if _row["in_harmonized"] and _row["h_records"] != _row["int_trials"]
                else (f"{_row['h_records']:,}" if _row["in_harmonized"] else f"{_row['int_trials']:,}")
            )
        if _row["in_harmonized"]:
            _fs = (
                f"{_row['fs_min_hz']:.0f}"
                if _row["fs_min_hz"] == _row["fs_max_hz"]
                else f"{_row['fs_min_hz']:.0f}–{_row['fs_max_hz']:.0f}"
            )
            _status = f"Harmonized ({_fs}\u00a0Hz, {_row['dur_med_s']:.0f}\u00a0s)"
        else:
            _status = f"Integrated only ({_row['non_harm_reason']})"
        _lic_str = str(_row["license_spdx"]).replace("-", "\u2011")
        _t1_rows.append(
            f"| {_ds_lbl} | {_row['repository']} | {_subj_str} | {_rec_str} "
            f"| {_row['modalities_label']} | {_row['size_mb']:,.1f} | {_lic_str} | {_status} |"
        )

    # Five largest integrated records (inline prose), derived from the same inventory as Table 1
    _top5_sizes = "; ".join(
        f"`{_r['dataset']}`, {_r['size_mb'] / 1e3:.2f} GB"
        for _r in sorted(integrated_summary_df.to_dicts(), key=lambda _r: -_r["size_mb"])[:5]
    )

    _t1_qmd = "\n".join(
        [
            "<!-- AUTO-GENERATED BY paper/paper_notebook.py — DO NOT EDIT BY HAND -->",
            "",
            "| Dataset | Repo. | Subj. | Records (int.) | Modalities | MB | License | Tier (native $f_s$, med. $T$ / exclusion) |",
            "|---|---|---:|---:|---|---:|---|---|",
            *_t1_rows,
            "",
            ": Summary of all {{< var corpus.n_integrated_datasets >}} permissively licensed open balance datasets integrated in IHDS Balance ({{< var corpus.n_harmonized_datasets >}} harmonized in v{{< var release.harmonized_version >}}, {{< var corpus.n_non_harmonized_datasets >}} integrated-only). Records shows the harmonized record count, with the integrated trial count in parentheses when they differ (for example, QC exclusions or epoch slicing); MB is the integrated record size. COP, center of pressure; GRF, ground reaction force (3D, three components; V, vertical only); CoM, whole-body center of mass; WBB, Wii Balance Board; FP, force plate; mocap, marker-based motion capture; sEMG, surface electromyography; IMU, inertial measurement unit; incl., platform inclination; resp., respiration; inv. dyn., inverse dynamics; OLST, one-leg standing test; $f_s$, sampling frequency; $T$, recording duration. *`oslo_standstill26` comprises 721 anonymous per-edition participant recordings across seven Championship editions. †`oreilly25` comprises {{< var corpus.oreilly25_doc_subjects >}} documented participants ({{< var corpus.oreilly25_doc_trials >}} trials) plus {{< var corpus.oreilly25_undoc_trials >}} undocumented `Pilot`/`Unlabeled` trials excluded from participant-level pooling. {#tbl-integrated-datasets tbl-colwidths=\"[18,11,7,11,15,7,11,20]\"}",
            "",
        ]
    )
    tbl_integrated_path = TABLES_DIR / "tbl_integrated_datasets.qmd"
    tbl_integrated_path.write_text(_t1_qmd, encoding="utf-8")

    # Table 2: Technical validation, duration windowing, and multi-dataset pooling benchmarks
    _a = analysis_stats
    _b = bench_stats
    _t2_rows = [
        f"| Published feature parity (`santos16` `COPvelo`, integrated tier) | 1 / {_b['santos16_int_trials_compared']:,} trials | Max rel. diff `{_b['santos16_int_copvelo_max_rel_diff']}` (archived) | Exact native-tier reproduction |",
        f"| Published feature parity (`santos16` `COPvelo`, harmonized tier) | 1 / {_b['santos16_harm_trials_compared']:,} trials | `{_b['santos16_harm_feat_max_rel_diff']}` (features); `{_b['santos16_harm_sig_max_rel_diff']}` ({_b['santos16_harm_sig_max_rel_pct']}%, rounded COP) | `{_b['santos16_harm_excluded_trial']}` excl. (duplicate); within 0.05% rounding budget |",
        f"| Multimodal COP–CoM alignment (`santos17` / `mangalam25`) | 2 / {_a['mm_santos17_n'] + _a['mm_mangalam25_n']:,} rec. | Median $r_{{\\mathrm{{AP}}}}$ = {min(_a['mm_santos17_r_ap'], _a['mm_mangalam25_r_ap']):.2f}–{max(_a['mm_santos17_r_ap'], _a['mm_mangalam25_r_ap']):.2f}, lag {_a['mm_santos17_lag_s']:.2f} to {_a['mm_mangalam25_lag_s']:.2f} s |".replace("-0.", "\u22120.") + " Synchronized COP–CoM alignment verified (2 dual-modality datasets) |",
        f"| Unsynchronized COP–CoM lag detection (`engel25`) | 1 / {_a['mm_engel25_n']:,} rec. | Median $r_{{\\mathrm{{AP}}}}$ = {_a['mm_engel25_r_ap']:.2f}, lag {f"{_a['mm_engel25_lag_s']:+.2f}".replace("-", "\u2212")} s | Flagged in `cop_com_lag_s`; Caron COGv used |",
        f"| Overlap-purged LODO CV (`audiffren16` ↔ `bargiotas21`) | {_a['lodo_n_folds']} folds | {_a['lodo_purged_audiffren16']} / {_a['lodo_purged_bargiotas21']} duplicate subject-strata purged | Zero known cross-dataset leakage verified (disjoint persons asserted) |",
        f"| Paired Romberg quotient (EC / EO, rigid `cop_mean_vel_2d`) | {_a['rq_n_datasets']} / N = {_a['rq_n_subjects']:,} | Median {_a['rq_vel_median']:.2f} (IQR {_a['rq_vel_q25']:.2f}–{_a['rq_vel_q75']:.2f}) | Consistent visual-removal destabilization |",
        f"| Paired surface ratio (foam / rigid, EO `cop_mean_vel_2d`) | {_a['sr_n_datasets']} / N = {_a['sr_n_subjects']:,} | Median {_a['sr_vel_median']:.2f} (IQR {_a['sr_vel_q25']:.2f}–{_a['sr_vel_q75']:.2f}) | Consistent compliant-surface destabilization |",
        f"| Baseline EO rigid `cop_mean_vel_2d` (REML+HKSJ, full $T$) | {_a['pool_vel_k']} / N = {_a['pool_vel_n']:,} | {_a['pool_vel_est']:.2f} mm/s (95% CI {_a['pool_vel_ci_lo']:.2f}–{_a['pool_vel_ci_hi']:.2f}; PI {_a['pool_vel_pi_lo']:.2f}–{_a['pool_vel_pi_hi']:.2f}) | $I^2$ = {_a['pool_vel_i2']:.1f}%, $\\tau/\\sigma$ = {_a['pool_vel_tau_ratio']:.2f} (high lab heterogeneity) |",
        f"| Meta-regression of baseline velocity on acquisition descriptors | {_a['pool_vel_k']} / N = {_a['pool_vel_n']:,} | $R^2$ = {metareg_stats['vel']['fs']['r2']:.0f}% (sampling frequency), {metareg_stats['vel']['lpf']['r2']:.0f}% (upstream filter), {metareg_stats['vel']['dur']['r2']:.0f}% (duration), all $P \\ge$ {metareg_stats['vel']['min_p_str']} | No clear association detected with the recorded acquisition descriptors |",
        f"| Baseline EO rigid `cop_ellipse_area_95` (unmatched 30–310 s) | {_a['pool_vel_k']} / N = {_a['pool_vel_n']:,} | {_a['pool_area_unmatched_est']:.1f} mm² (95% CI {_a['pool_area_unmatched_ci_lo']:.1f}–{_a['pool_area_unmatched_ci_hi']:.1f}) | $\\tau/\\sigma$ = {_a['pool_area_unmatched_tau']:.2f}; indirectness: major concerns |",
        f"| Baseline EO rigid `cop_ellipse_area_95` (matched first 20 s) | {_a['pool_vel_k']} / N = {_a['pool_vel_n']:,} | {_a['pool_area_matched_est']:.1f} mm² (95% CI {_a['pool_area_matched_ci_lo']:.1f}–{_a['pool_area_matched_ci_hi']:.1f}) | $\\tau/\\sigma$ = {_a['pool_area_matched_tau']:.2f}; center 20 s {_a['pool_area_center_est']:.1f}, end 20 s {_a['pool_area_end_est']:.1f} mm² |",
    ]
    _t2_qmd = "\n".join(
        [
            "<!-- AUTO-GENERATED BY paper/paper_notebook.py — DO NOT EDIT BY HAND -->",
            "",
            "| Benchmark / analytical demonstration | Scope (datasets / N) | Quantitative result | Interpretation |",
            "|---|---|---|---|",
            *_t2_rows,
            "",
            ": Technical validation checks and multi-dataset analytical demonstrations executed programmatically on IHDS Balance v{{< var release.harmonized_version >}} (`ihds_balance` v{{< var provenance.toolkit_version >}}). {#tbl-validation-pooling tbl-colwidths=\"[28,14,29,29]\"}",
            "",
        ]
    )
    tbl_validation_path = TABLES_DIR / "tbl_validation_pooling.qmd"
    tbl_validation_path.write_text(_t2_qmd, encoding="utf-8")

    # Export _variables.yml
    # Release DOIs come from the checkout's pinned catalog and CITATION.cff, so they follow each release.
    _index_release = prod_releases["index"]
    _c = corpus_stats
    _info = harmonized.info
    _variables = {
        "provenance": {
            "notebook": "paper/paper_notebook.py",
            "notebook_sha256": notebook_sha256[:16],
            "toolkit_version": package_version("ihds-balance"),
            "toolkit_sha256": toolkit_sha256[:12],
            "metadata_sha256": metadata_sha256[:16],
            "unverified_inputs": sorted(unverified_inputs),
            "verification_status": (
                "UNVERIFIED LOCAL COPY" if unverified_inputs else "checksum-verified"
            ),
        },
        "release": {
            "harmonized_version": _info.version if is_verified_release else f"{_info.version}-unverified",
            "harmonized_record_id": str(_info.record_id) if is_verified_release else "unverified",
            "harmonized_version_doi": _info.version_doi if is_verified_release else "UNVERIFIED_LOCAL_COPY",
            "harmonized_concept_doi": _info.concept_doi,
            "index_version": str(_index_release["version"]),
            "index_version_doi": str(_index_release["version_doi"]),
            "index_concept_doi": str(_index_release["concept_doi"]),
            # CITATION.cff gains the version DOI only after Zenodo archives the tagged release
            "software_doi": str(software_citation.get("doi", "10.5281/zenodo.25022883")),
            "software_concept_doi": "10.5281/zenodo.25022883",
        },
        "corpus": {
            "n_integrated_datasets": _c["n_integrated_datasets"],
            "n_excluded_candidates": _c["n_excluded_candidates"],
            "n_harmonized_datasets": _c["n_harmonized_datasets"],
            "n_non_harmonized_datasets": _c["n_non_harmonized_datasets"],
            "n_repositories": _c["n_repositories"],
            "n_lic_ccby": _c["n_lic_ccby"],
            "n_lic_cc0": _c["n_lic_cc0"],
            "n_lic_odcby": _c["n_lic_odcby"],
            "integrated_total_gb": f"{_c['integrated_total_gb']:.2f}",
            "integrated_total_parquet_tables": f"{_c['integrated_total_parquet_tables']:,}",
            "integrated_total_files": f"{_c['integrated_total_files']:,}",
            "integrated_total_rows_m": f"{_c['integrated_total_rows_m']:.1f}",
            "integrated_total_trials": f"{_c['integrated_total_trials']:,}",
            "integrated_top5_sizes": _top5_sizes,
            "oreilly25_doc_subjects": _c["oreilly25_doc_subjects"],
            "oreilly25_doc_trials": _c["oreilly25_doc_trials"],
            "oreilly25_undoc_trials": _c["oreilly25_undoc_trials"],
            "qc_n_recommended_include": _c["qc_n_recommended_include"],
            "qc_n_reasons": _c["qc_n_reasons"],
            "qc_n_window": _c["qc_n_window"],
            "qc_n_grf_valid": _c["qc_n_grf_valid"],
            "qc_n_cop_valid": _c["qc_n_cop_valid"],
            "qc_n_com_valid": _c["qc_n_com_valid"],
            "harmonized_total_gb": f"{_c['harmonized_total_gb']:.2f}",
            "features_parquet_mb": f"{_c['features_parquet_mb']:.2f}",
            "features_csv_mb": f"{_c['features_csv_mb']:.2f}",
            "n_subject_rows": f"{_c['n_subject_rows']:,}",
            "n_subjects_with_records": f"{_c['n_subjects_with_records']:,}",
            "n_subjects_unique_pool": f"{_c['n_subjects_unique_pool']:,}",
            "n_overlap_groups": _c["n_overlap_groups"],
            "n_overlap_subject_rows": _c["n_overlap_subject_rows"],
            "n_subj_healthy": f"{_c['n_subj_healthy']:,}",
            "n_subj_community": f"{_c['n_subj_community']:,}",
            "n_subj_clinical": f"{_c['n_subj_clinical']:,}",
            "n_subj_clinical_disability": f"{_c['n_subj_clinical_disability']:,}",
            "n_subj_unknown": f"{_c['n_subj_unknown']:,}",
            "n_subj_conflict": f"{_c['n_subj_conflict']:,}",
            "n_age_reported": f"{_c['n_age_reported']:,}",
            "pct_age_reported": f"{_c['pct_age_reported']:.1f}",
            "age_range": f"{_c['age_min']}–{_c['age_max']}",
            "age_median": f"{_c['age_median']:.1f}",
            "age_iqr": f"{_c['age_q25']:.1f}–{_c['age_q75']:.1f}",
            "n_female": f"{_c['n_female']:,}",
            "n_male": f"{_c['n_male']:,}",
            "n_sex_reported": f"{_c['n_sex_reported']:,}",
            "n_sex_from_gender_field": f"{_c['n_sex_from_gender_field']:,}",
            "pct_sex_reported": f"{_c['pct_sex_reported']:.1f}",
            "pct_female_of_reported": f"{_c['pct_female_of_reported']:.1f}",
            "n_records": f"{_c['n_records']:,}",
            "n_trials": f"{_c['n_trials']:,}",
            "n_epochs": f"{_c['n_epochs']:,}",
            "n_pool_include": f"{_c['n_pool_include']:,}",
            "n_pool_excluded": f"{_c['n_pool_excluded']:,}",
            "total_duration_h": f"{_c['total_duration_h']:.1f}",
            "duration_range_s": f"{_c['duration_min_s']}–{_c['duration_max_s']}",
            "ds_dur_med_range_s": f"{_c['ds_dur_med_min_s']:.2f}–{_c['ds_dur_med_max_s']}",
            "duration_median_s": _c["duration_median_s"],
            "duration_iqr_s": f"{_c['duration_q25_s']}–{_c['duration_q75_s']}",
            "native_fs_range_hz": f"{_c['native_fs_min_hz']}–{_c['native_fs_max_hz']:,}",
            "harmonized_fs_hz": _c["harmonized_fs_hz"],
            "n_feature_columns": _c["n_feature_columns"],
            "n_vision_open": f"{_c['n_vision_open']:,}",
            "n_vision_closed": f"{_c['n_vision_closed']:,}",
            "n_vision_vr_moving": f"{_c['n_vision_vr_moving']:,}",
            "n_surface_rigid": f"{_c['n_surface_rigid']:,}",
            "n_surface_foam": f"{_c['n_surface_foam']:,}",
            "n_surface_other": f"{_c['n_surface_other']:,}",
            "n_has_cop": f"{_c['n_has_cop']:,}",
            "n_cop_orient_verified": f"{_c['n_cop_orient_verified']:,}",
            "n_cop_axis_only_verified": f"{_c['n_cop_axis_only_verified']:,}",
            "n_cop_axis_unverified": f"{_c['n_cop_axis_unverified']:,}",
            "n_cop_polarity_unverified": f"{_c['n_cop_polarity_unverified']:,}",
            "n_has_cop_2d": f"{_c['n_has_cop_2d']:,}",
            "n_has_grf": f"{_c['n_has_grf']:,}",
            "n_has_grf_3d": f"{_c['n_has_grf_3d']:,}",
            "n_has_com": f"{_c['n_has_com']:,}",
            "n_cop_datasets": _c["n_cop_datasets"],
            "n_grf_datasets": _c["n_grf_datasets"],
            "n_com_datasets": _c["n_com_datasets"],
            "n_cogv_kinematic": f"{_c['n_cogv_kinematic']:,}",
            "n_cogv_caron_rigid": f"{_c['n_cogv_caron_rigid']:,}",
            "n_cogv_caron_foam": f"{_c['n_cogv_caron_foam']:,}",
            "n_cogv_caron_total": f"{_c['n_cogv_caron_total']:,}",
            "n_cogv_suppressed": f"{_c['n_cogv_suppressed']:,}",
            "n_lpf_newly_filtered": f"{_c['n_lpf_newly_filtered']:,}",
            "n_lpf_upstream_10hz": f"{_c['n_lpf_upstream_10hz']:,}",
            "n_lpf_upstream_794hz": f"{_c['n_lpf_upstream_794hz']:,}",
            "n_lpf_not_applicable": f"{_c['n_lpf_not_applicable']:,}",
        },
        "bench": {
            "quijoux_n_subjects": _b["quijoux_n_subjects"],
            "quijoux_n_trials": _b["quijoux_n_trials"],
            "quijoux_n_vars": _b["quijoux_n_vars"],
            "quijoux_n_within": _b["quijoux_n_within"],
            **{
                _k: _b[_k]
                for _k in (
                    "quijoux_n_reference", "quijoux_n_outside", "quijoux_n_spectral", "quijoux_spectral_scale",
                    "quijoux_zc_sd_range",
                    "quijoux_fd_sd", "quijoux_n_sda", "quijoux_sda_sd_range",
                )
            },
            "santos16_int_trials_compared": f"{_b['santos16_int_trials_compared']:,}",
            "santos16_int_copvelo_max_rel_diff": _b["santos16_int_copvelo_max_rel_diff"],
            "santos16_harm_trials_compared": f"{_b['santos16_harm_trials_compared']:,}",
            "santos16_harm_excluded_trial": _b["santos16_harm_excluded_trial"],
            "santos16_harm_feat_max_rel_diff": _b["santos16_harm_feat_max_rel_diff"],
            "santos16_harm_sig_max_rel_diff": _b["santos16_harm_sig_max_rel_diff"],
            "santos16_harm_sig_max_rel_pct": _b["santos16_harm_sig_max_rel_pct"],
            "two_tables_mb": _b["two_tables_mb"],
            "denorm_mb": _b["denorm_mb"],
            "duckdb_mb": _b["duckdb_mb"],
            "decimal_mb": _b["decimal_mb"],
            "legacy_one_trial_range_ms": f"{_b['legacy_one_trial_min_ms']}–{_b['legacy_one_trial_max_ms']:,}",
            "two_tables_one_trial_polars_ms": _b["two_tables_one_trial_polars_ms"],
            "two_tables_one_trial_duckdb_ms": _b["two_tables_one_trial_duckdb_ms"],
            "two_tables_counts_range_ms": f"{_b['two_tables_counts_polars_ms']}–{_b['two_tables_counts_pandas_ms']}",
            "denorm_counts_pandas_s": f"{_b['denorm_counts_pandas_s']:.1f}",
            "two_tables_peak_polars_gib": f"{_b['two_tables_peak_polars_gib']:.1f}",
            "denorm_peak_polars_gib": f"{_b['denorm_peak_polars_gib']:.1f}",
            "two_tables_peak_pandas_gib": f"{_b['two_tables_peak_pandas_gib']:.1f}",
            "denorm_peak_pandas_gib": f"{_b['denorm_peak_pandas_gib']:.1f}",
            "two_tables_features_duckdb_ms": _b["two_tables_features_duckdb_ms"],
            "two_tables_features_polars_ms": _b["two_tables_features_polars_ms"],
        },
        "analysis": {
            "mm_santos17_r_ap": f"{_a['mm_santos17_r_ap']:.2f}",
            "mm_santos17_r_ml": f"{_a['mm_santos17_r_ml']:.2f}",
            "mm_mangalam25_r_ap": f"{_a['mm_mangalam25_r_ap']:.2f}",
            "mm_mangalam25_r_ml": f"{_a['mm_mangalam25_r_ml']:.2f}",
            "mm_engel25_r_ap": f"{_a['mm_engel25_r_ap']:.2f}",
            "mm_engel25_lag_s": f"{_a['mm_engel25_lag_s']:.2f}".replace("-", "\u2212"),
            "lodo_n_folds": _a["lodo_n_folds"],
            "lodo_purged_audiffren16": _a["lodo_purged_audiffren16"],
            "lodo_purged_bargiotas21": _a["lodo_purged_bargiotas21"],
            "n_overlap_trial_pairs": _a["n_overlap_trial_pairs"],
            "mm_santos17_n": f"{_a['mm_santos17_n']:,}",
            "mm_santos17_total": f"{_a['mm_santos17_total']:,}",
            "mm_mangalam25_n": f"{_a['mm_mangalam25_n']:,}",
            "mm_mangalam25_total": f"{_a['mm_mangalam25_total']:,}",
            "mm_engel25_n": f"{_a['mm_engel25_n']:,}",
            "mm_engel25_total": f"{_a['mm_engel25_total']:,}",
            "rq_n_labs": _a["rq_n_labs"],
            "sr_n_labs": _a["sr_n_labs"],
            "rq_n_datasets": _a["rq_n_datasets"],
            "rq_n_subjects": f"{_a['rq_n_subjects']:,}",
            "rq_vel_median": f"{_a['rq_vel_median']:.2f}",
            "rq_vel_iqr": f"{_a['rq_vel_q25']:.2f}–{_a['rq_vel_q75']:.2f}",
            "sr_n_datasets": _a["sr_n_datasets"],
            "sr_n_subjects": f"{_a['sr_n_subjects']:,}",
            "sr_vel_median": f"{_a['sr_vel_median']:.2f}",
            "sr_vel_iqr": f"{_a['sr_vel_q25']:.2f}–{_a['sr_vel_q75']:.2f}",
            "pool_vel_k": _a["pool_vel_k"],
            "pool_vel_n": f"{_a['pool_vel_n']:,}",
            "pool_vel_records": f"{_a['pool_vel_records']:,}",
            "pool_vel_est": f"{_a['pool_vel_est']:.2f}",
            "pool_vel_ci": f"{_a['pool_vel_ci_lo']:.2f}–{_a['pool_vel_ci_hi']:.2f}",
            "pool_vel_pi": f"{_a['pool_vel_pi_lo']:.2f}–{_a['pool_vel_pi_hi']:.2f}",
            "pool_vel_i2": f"{_a['pool_vel_i2']:.1f}",
            "pool_vel_tau_ratio": f"{_a['pool_vel_tau_ratio']:.2f}",
            "pool_vel_20s_est": f"{_a['pool_vel_20s_est']:.2f}",
            "pool_area_unmatched_est": f"{_a['pool_area_unmatched_est']:.1f}",
            "pool_area_unmatched_ci": f"{_a['pool_area_unmatched_ci_lo']:.1f}–{_a['pool_area_unmatched_ci_hi']:.1f}",
            "pool_area_unmatched_tau": f"{_a['pool_area_unmatched_tau']:.2f}",
            "pool_area_matched_est": f"{_a['pool_area_matched_est']:.1f}",
            "pool_area_matched_ci": f"{_a['pool_area_matched_ci_lo']:.1f}–{_a['pool_area_matched_ci_hi']:.1f}",
            "pool_area_matched_tau": f"{_a['pool_area_matched_tau']:.2f}",
            "pool_area_center_est": f"{_a['pool_area_center_est']:.1f}",
            "pool_area_end_est": f"{_a['pool_area_end_est']:.1f}",
            "pool_area_first20_reduction_pct": _a["pool_area_first20_reduction_pct"],
            "pool_area_full_inflation_pct": _a["pool_area_full_inflation_pct"],
            "pool_dur_range_s": f"{_a['pool_dur_min_s']:.0f}–{_a['pool_dur_max_s']:.0f}",
            "example_broad_records": f"{_a['example_broad_records']:,}",
            "example_broad_n": f"{_a['example_broad_n']:,}",
            **{
                f"mr_{_mk}_{_mf}": _mv
                for _mk in ("fs", "lpf", "dur")
                for _mf, _mv in (
                    ("ratio", f"{metareg_stats['vel'][_mk]['ratio']:.2f}"),
                    ("ci", f"{metareg_stats['vel'][_mk]['ci_lo']:.2f}–{metareg_stats['vel'][_mk]['ci_hi']:.2f}"),
                    ("p", metareg_stats["vel"][_mk]["p_str"]),
                    ("r2", f"{metareg_stats['vel'][_mk]['r2']:.0f}"),
                )
            },
            "mr_max_r2": f"{metareg_stats['vel']['max_r2']:.0f}",
            "mr_min_p": metareg_stats["vel"]["min_p_str"],
            "mr_n_upstream": metareg_stats["n_upstream"],
            "n_supported_decades": age_decade_summary["n_supported_decades"],
            "supported_decades": age_decade_summary["supported_decades_str"],
            "dec_20_29_est": age_decade_summary.get("dec_20_29_est", "n/a"),
            "dec_60_69_est": age_decade_summary.get("dec_60_69_est", "n/a"),
            "dec_60_69_labs": age_decade_summary["dec_60_69_labs"],
            "sample_subject_id": sample_pair_meta["subject_id"],
            "sample_rid_eo_rigid": sample_pair_meta["rid_eo_rigid"],
            "sample_rid_ec_foam": sample_pair_meta["rid_ec_foam"],
            "sample_n_older_paired": sample_pair_meta["n_older_paired"],
            "sample_emp_med_eo_rigid": f"{sample_pair_meta['emp_med_area_eo_rigid']:,.1f}",
            "sample_emp_med_ec_foam": f"{sample_pair_meta['emp_med_area_ec_foam']:,.1f}",
            "fig3e_young_n": _a["fig3e_young_n"],
            "fig3e_young_healthy_n": _a["fig3e_young_healthy_n"],
            "fig3e_young_comm_n": _a["fig3e_young_comm_n"],
            "fig3e_older_n": _a["fig3e_older_n"],
            "fig3e_older_aged_n": _a["fig3e_older_aged_n"],
            "fig3e_older_noage_nonfaller_n": _a["fig3e_older_noage_nonfaller_n"],
        },
        "protocol": dict(protocol_stats),
    }
    _header = (
        "# AUTO-GENERATED BY paper/paper_notebook.py — DO NOT EDIT BY HAND.\n"
        "# Regenerate via `uv run --group paper python paper/paper_notebook.py`.\n\n"
    )
    VARIABLES_PATH.parent.mkdir(parents=True, exist_ok=True)
    VARIABLES_PATH.write_text(
        _header + yaml.safe_dump(_variables, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    _t1_preview = "\n".join(
        [
            "### Table 1 — Integrated & Harmonized Corpus Inventory",
            "",
            "| Dataset | Repository | Subj. | Records (int.) | Modalities | MB | License | Tier |",
            "|---|---|---:|---:|---|---:|---|---|",
            *_t1_rows,
        ]
    )
    _t2_preview = "\n".join(
        [
            "### Table 2 — Technical Validation & Multi-Dataset Pooling",
            "",
            "| Benchmark / analytical demonstration | Scope (datasets / N) | Quantitative result | Interpretation |",
            "|---|---|---|---|",
            *_t2_rows,
        ]
    )
    mo.output.replace(
        mo.md(
            f"{_t1_preview}\n\n{_t2_preview}\n\n"
            "### Exported Manuscript Artifacts\n\n"
            f"- **Variables:** `{VARIABLES_PATH.name}`\n"
            f"- **Tables:** `{tbl_integrated_path.name}`, `{tbl_validation_path.name}`\n"
            f"- **Figures:** `{fig_arch_pdf.name}`, `{fig_overview_pdf.name}`, "
            f"`{fig_usage_pdf.name}`, `{fig_pool_pdf.name}`\n"
        )
    )

    # Bind the variables and all generated displays to this successful run.
    _root = VARIABLES_PATH.parent
    _manifest = {
        _file.relative_to(_root).as_posix(): hashlib.sha256(_file.read_bytes()).hexdigest()
        for _file in sorted(_root.rglob("*"))
        if _file.is_file() and _file.suffix in {".yml", ".qmd", ".svg", ".png", ".pdf"}
    }
    (_root / "generated" / "manifest.json").write_text(
        json.dumps(_manifest, indent=2) + "\n", encoding="utf-8"
    )
    publish_manuscript_outputs(manuscript_stage.name, MANUSCRIPT_DIR)


@app.function
def publish_manuscript_outputs(stage, destination):
    """Install a completed generation, retaining unrelated files and rolling back failed promotions."""
    import os
    import shutil
    from pathlib import Path

    stage = Path(stage)
    destination = Path(destination)
    transaction = destination.parent / f".{destination.name}.publishing"
    transaction.mkdir()  # Exclusive across concurrent publishers; also preserves interrupted backups.
    previous = transaction / "previous"
    replacement = transaction / "replacement"
    installed = []
    saved = []
    try:
        shutil.copytree(stage, replacement)
        files = [p.relative_to(stage) for p in sorted(stage.rglob("*")) if p.is_file()]
        # Install the variables file last. Remove the former table name only on success.
        files.remove(Path("_variables.yml"))
        files.extend([Path("generated/tables/tbl_harmonized_datasets.qmd"), Path("_variables.yml")])
        for rel in files:
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() or target.is_symlink():
                backup = previous / rel
                backup.parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, backup)
                saved.append(rel)
            if (replacement / rel).is_file():
                os.replace(replacement / rel, target)
                installed.append(rel)
    except BaseException:
        for rel in reversed(installed):
            (destination / rel).unlink()
        for rel in reversed(saved):
            os.replace(previous / rel, destination / rel)
        shutil.rmtree(transaction)
        raise
    shutil.rmtree(transaction)


if __name__ == "__main__":
    app.run()
