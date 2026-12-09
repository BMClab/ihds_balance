import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="maudsleybarton23 integration")

with app.setup:
    import csv
    import hashlib
    import os
    from collections import defaultdict
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    import numpy as np
    import pyarrow as pa
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `maudsleybarton23` (KINECAL v1.0.3) dataset

    **Integration** gathers all static-balance trajectory files of KINECAL v1.0.3 into typed,
    validated Parquet tables while keeping raw signal values, sampling rate (30 Hz), and
    coordinate system unchanged. Column names use unit-free lowercase `snake_case`, and every
    modification—along with source units, coordinate/axis conventions, deduplicated filenames,
    and selective-download scope—is recorded in `metadata.json`.

    > Maudsley-Barton S, Yap MH (2023) KINECAL (version 1.0.3). *PhysioNet*.
    > <https://doi.org/10.13026/vvkp-ct80> (CC0 1.0 Public Domain Dedication)

    From the repository root:

    ```sh
    uv run marimo edit notebooks/maudsleybarton23_integration.py
    uv run python notebooks/maudsleybarton23_integration.py
    uv run python notebooks/maudsleybarton23_integration.py -- --datasets DIR --out DIR
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    **KINECAL v1.0.3** provides Microsoft Kinect v2 3D skeleton trajectories from **90 adults aged
    23–84 years plus one HIPAA top-coded `>89` participant (`SPPB307`)** across four clinical/falls-history
    cohorts (`HA` healthy adults = 33, `NF` older non-fallers = 33, `FHs` single-fallers = 15,
    `FHm` multiple-fallers = 9), recorded in both laboratory and informal settings
    (`recorded_in_the_lab`), with `age`, `sex`, `height`, `weight`, `bmi`, and
    `clinically_at_risk` metadata in `register.csv`.

    - **Included static-balance subset (446 unique trials across 90 participants):**
      All pre-stacked unfiltered 30 Hz raw skeleton arrays (`*_cached_stacked_raw_XYZ_*.npy`, shape
      `(3, 26, n_frames)`, `float64`, meters relative to dropped pre-start reference `SpineBase`)
      across **6 static standing conditions**:
      `Quiet-Standing-Eyes-Open` (85), `Quiet-Standing-Eyes-Closed` (87),
      `Foam-Quiet-Standing-Eyes-Open` (57), `Foam-Quiet-Standing-Eyes-Closed` (57),
      `Semi-Tandem-Balance` (83), and `Tandem-Balance` (77). Joint 25 (`com.parquet`) is a
      pelvic/trunk **CoM proxy** equal to the exact centroid of `SpineMid`, `HipLeft`, and
      `HipRight` (`sway_utils/recordings.py:1008-1031`).
    - **Trial QC (`MAU-1`, `MAU-2`):** `SPPB703_semi_tandem_balance` (1,189 frames, no
      `start_end.csv`) contains a foot swap at ~20 s and a step-off near 39.5 s (`qc_max_1s_com_shift`
      = 0.1624 m vs <= 0.077 m in all other trials); it is preserved verbatim with
      `qc_recommended_include = false` and a recommended quiet window of frames `0..599` (0–19.97 s,
      inside which 1-s-mean `com_ap` range is 0.0165 m). `start_end.csv` bounds are validated and
      converted to frame/second windows (`SPPB60_tandem_balance` starts at `3.0 s` / frame `90`),
      with `qc_shorter_than_window` flagging trials substantially shorter than declared `end_sec`.
    - **Deduplication of misspelled/duplicate upstream exports:** 17 trial directories contain two
      `.npy` files (e.g., misspelled `Eyes-Oepn.npy` alongside `Eyes-Open.npy`, or cross-named
      copies). Every pair is verified to be **100% byte-identical**; the canonical filename is
      required and ingested while the duplicate file is recorded in `ignored` and
      `trials.n_duplicate_npy_files`.
    - **Documented selective-download exceptions:** Depth images (`.bin`, ~86 GB), dynamic tasks
      (`STS-5`, `3m-walk-*`, `TUG*`), derived `sway_metrics.csv` summaries, verbose
      `cached_skeletons*.csv` duplicates, and `Unilateral-Stance-*` / `Ramp-*` directories (which
      have **no upstream `.npy` cache** and exist only as tens of thousands of per-frame
      `skel/*.txt` files) are omitted and documented in `metadata.json`.
    - **Integrity:** Every local source file is verified against PhysioNet's official
      `SHA256SUMS.txt`.
    """)
    return


@app.cell
def _():
    DATASET = "maudsleybarton23"
    SOURCE_FOLDER = "MaudsleyBarton23"
    REFERENCES = {
        "data": "https://doi.org/10.13026/vvkp-ct80",
        "data_concept": "https://doi.org/10.13026/8bsb-ch59",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 30

    # 25 Kinect v2 joints (indices 0..24); index 25 is CoM proxy (centroid of SpineMid, HipLeft, HipRight)
    KINECT_JOINTS = (
        "spine_base",
        "spine_mid",
        "neck",
        "head",
        "shoulder_left",
        "elbow_left",
        "wrist_left",
        "hand_left",
        "shoulder_right",
        "elbow_right",
        "wrist_right",
        "hand_right",
        "hip_left",
        "knee_left",
        "ankle_left",
        "foot_left",
        "hip_right",
        "knee_right",
        "ankle_right",
        "foot_right",
        "spine_shoulder",
        "hand_tip_left",
        "thumb_left",
        "hand_tip_right",
        "thumb_right",
    )

    CONDITION_MAP = {
        "Quiet-Standing-Eyes-Open": ("quiet_standing_eyes_open", "firm", "open", "bipedal"),
        "Quiet-Standing-Eyes-Closed": ("quiet_standing_eyes_closed", "firm", "closed", "bipedal"),
        "Foam-Quiet-Standing-Eyes-Open": ("foam_quiet_standing_eyes_open", "foam", "open", "bipedal"),
        "Foam-Quiet-Standing-Eyes-Closed": ("foam_quiet_standing_eyes_closed", "foam", "closed", "bipedal"),
        "Semi-Tandem-Balance": ("semi_tandem_balance", "firm", "open", "semi_tandem"),
        "Tandem-Balance": ("tandem_balance", "firm", "open", "tandem"),
    }

    COORDINATE_SYSTEM = {
        "convention": (
            "Microsoft Kinect v2 camera-frame 3D skeleton coordinates translated relative to the "
            "dropped reference skeleton SpineBase (sway_utils/recordings.py): +x participant right, "
            "+y camera-up (untilted), +z posterior (away from Kinect camera)"
        ),
        "axes": {
            "com_ml": "medio-lateral CoM proxy (+x participant right; centroid of SpineMid, HipLeft, HipRight; m)",
            "com_si": "superior-inferior CoM proxy (+y camera-up, untilted; centroid of SpineMid, HipLeft, HipRight; m)",
            "com_ap": "antero-posterior CoM proxy (+z posterior; centroid of SpineMid, HipLeft, HipRight; m)",
            "<joint>_x": "medio-lateral joint coordinate (+x participant right, m)",
            "<joint>_y": "superior-inferior joint coordinate (+y camera-up, untilted, m)",
            "<joint>_z": "antero-posterior joint coordinate (+z posterior, m)",
        },
        "origin": (
            "Upstream subtracted the initial reference skeleton SpineBase and then dropped that "
            "reference frame, so stored t=0 (first retained frame) SpineBase is near zero (up to "
            "16.7 mm offset across 446 trials), not identically zero."
        ),
        "notes": (
            "Trajectories come directly from unfiltered *_cached_stacked_raw_XYZ_*.npy arrays "
            "(shape 3 x 26 x n_frames, float64, meters) at nominal 30 Hz (sway_utils/recordings.py "
            "fs=30). Sample timestamps are reconstructed as frame_index / 30.0 s because the NPY "
            "caches omit explicit timestamps (so Kinect frame drops are undetectable). Joint 25 is "
            "a 3-joint CoM proxy = (SpineMid + HipLeft + HipRight) / 3, verified to 0.0 error. "
            "Source start_end.csv bounds (inferred seconds) are preserved and mapped to frame windows."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant identifier from register.csv (SPPB2..SPPB708).", "source_name": "part_id"},
        "folder_id": {"description": "Numeric folder name under kinecal/ (2..708)."},
        "group": {"description": "Cohort label ('HA' healthy adult, 'NF' non-faller, 'FHs' single-faller, 'FHm' multiple-faller)."},
        "age": {"description": "Participant chronological age (NULL for HIPAA top-coded '>89' on SPPB307; see age_raw and age_censored_over_89).", "unit": "a"},
        "age_raw": {"description": "Verbatim age string from register.csv ('23'..'>89').", "source_name": "age"},
        "age_censored_over_89": {"description": "True when age is HIPAA top-coded as '>89' (SPPB307)."},
        "sex": {"description": "Participant biological sex ('m' or 'f')."},
        "height": {"description": "Participant height.", "unit": "m"},
        "weight": {"description": "Participant body mass.", "unit": "kg"},
        "bmi": {"description": "Body mass index.", "unit": "kg/m2", "source_name": "BMI"},
        "recorded_in_the_lab": {"description": "True if recorded in laboratory, False in informal setting."},
        "clinically_at_risk": {"description": "True if marked clinically at risk in register.csv.", "source_name": "clinically-at-risk"},
        "n_trials": {"description": "Number of integrated static-balance trials for this participant (1..6).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<condition>)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "condition": {"description": "Static balance condition (snake_case)."},
        "source_task": {"description": "Original KINECAL task directory suffix."},
        "surface": {"description": "Support surface ('firm' or 'foam')."},
        "vision": {"description": "Visual condition ('open' or 'closed')."},
        "stance": {"description": "Foot stance configuration ('bipedal', 'semi_tandem', or 'tandem')."},
        "n_frames": {"description": "Total 30 Hz frames in the source NPY array (294..1,189).", "unit": "1"},
        "duration": {"description": "Elapsed trial duration from first to last frame at 30 Hz.", "unit": "s"},
        "start_sec": {"description": "Start time from start_end.csv (inferred unit s; NULL if start_end.csv absent).", "unit": "s"},
        "end_sec": {"description": "End time from start_end.csv (inferred unit s; NULL if start_end.csv absent).", "unit": "s"},
        "window_source_status": {"description": "Provenance of qc_window_start_frame/stop_frame ('source_start_end_csv' when start_end.csv is present; 'inferred_full_recording' when start_end.csv is absent)."},
        "qc_window_start_frame": {"description": "Recommended quiet-standing window inclusive start frame (0-based; derived from start_sec*30).", "unit": "1"},
        "qc_window_stop_frame": {"description": "Recommended quiet-standing window inclusive end frame (0-based; capped at n_frames-1, or 599 for SPPB703 foot-swap).", "unit": "1"},
        "qc_window_start_s": {"description": "Recommended quiet-standing window start time (qc_window_start_frame / 30.0).", "unit": "s"},
        "qc_window_end_s": {"description": "Recommended quiet-standing window end time (qc_window_stop_frame / 30.0).", "unit": "s"},
        "qc_shorter_than_window": {"description": "True when start_end.csv declares end_sec and n_frames < round(end_sec * 30) - 10 (> 0.33 s shorter than declared window)."},
        "qc_max_1s_com_shift": {"description": "Range (max - min) of 1-second-mean com_ap across the full trial (m; > 0.10 m flags SPPB703 foot swap/step-off).", "unit": "m"},
        "qc_recommended_include": {"description": "True when full trial is stationary static balance without major step-off/foot-swap (false for SPPB703_semi_tandem_balance)."},
        "qc_reasons": {"description": "Machine-readable QC tags for this trial (foot_swap_step_off, shorter_than_declared_window, non_zero_start_sec)."},
        "n_duplicate_npy_files": {"description": "Count of byte-identical duplicate NPY files skipped in this trial folder (0 or 1).", "unit": "1"},
        "source_file": {"description": "Canonical NPY path relative to datasets/MaudsleyBarton23/data/."},
    }
    COM_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at nominal 30 Hz (frame_index / 30.0 s; dropped frames undetectable).", "unit": "s"},
        "com_ml": {"description": "Medio-lateral CoM proxy (centroid of SpineMid, HipLeft, HipRight; +x right).", "unit": "m", "axis": "ml", "positive_direction": "right", "source_name": "npy[0, 25, :]"},
        "com_si": {"description": "Superior-inferior CoM proxy (centroid of SpineMid, HipLeft, HipRight; +y camera-up).", "unit": "m", "axis": "si", "positive_direction": "up", "source_name": "npy[1, 25, :]"},
        "com_ap": {"description": "Antero-posterior CoM proxy (centroid of SpineMid, HipLeft, HipRight; +z posterior).", "unit": "m", "axis": "ap", "positive_direction": "posterior", "source_name": "npy[2, 25, :]"},
    }
    KINECT_COLUMN_SPECS: dict[str, dict[str, object]] = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at nominal 30 Hz (frame_index / 30.0 s).", "unit": "s"},
    }
    for _j_idx, _j_name in enumerate(KINECT_JOINTS):
        for _ax_idx, (_ax_chr, _ax_code, _ax_desc, _pos_dir) in enumerate(
            [
                ("x", "ml", "medio-lateral", "right"),
                ("y", "si", "superior-inferior", "up"),
                ("z", "ap", "antero-posterior", "posterior"),
            ]
        ):
            KINECT_COLUMN_SPECS[f"{_j_name}_{_ax_chr}"] = {
                "description": f"Kinect v2 joint {_j_idx} ({_j_name}) {_ax_desc} displacement relative to dropped reference SpineBase (+{_ax_chr} {_pos_dir}).",
                "unit": "m",
                "axis": _ax_code,
                "positive_direction": _pos_dir,
                "source_name": f"npy[{_ax_idx}, {_j_idx}, :]",
            }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/MaudsleyBarton23/data/."},
        "role": {"description": "File role in integration ('metadata', 'npy', or 'start_end')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file (verified against PhysioNet SHA256SUMS.txt)."},
    }
    return (
        COM_COLUMN_SPECS,
        CONDITION_MAP,
        COORDINATE_SYSTEM,
        DATASET,
        KEY,
        KINECT_COLUMN_SPECS,
        KINECT_JOINTS,
        REFERENCES,
        SAMPLING_RATE_HZ,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        SUBJECT_COLUMN_SPECS,
        SUBJECT_KEY,
        TIME,
        TRIAL_COLUMN_SPECS,
    )


@app.cell
def _(DATASET, SOURCE_FOLDER):
    _args = mo.cli_args()
    _repo = mo.notebook_dir().parent
    _datasets = _args.get("datasets") or os.environ.get("IHDS_DATASETS") or _repo / "datasets"
    source_dir = Path(_datasets).expanduser() / SOURCE_FOLDER / "data"
    out_dir = Path(_args.get("out") or _repo / "data" / "integrated").expanduser() / DATASET
    write_without_button = "write" in _args
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"{DATASET} not found at {source_dir}. Link the dataset collection at <repo>/datasets, "
            "set IHDS_DATASETS, or pass `-- --datasets DIR`."
        )
    _env = ihds.environment() | {"run": datetime.now().isoformat(timespec="seconds")}
    mo.md(
        f"""
    | | |
    |---|---|
    | Source | `{source_dir}` |
    | Output | `{out_dir}` |
    | Environment | {" · ".join(f"{k} {v}" for k, v in _env.items())} |
    """
    )
    return out_dir, source_dir, write_without_button


@app.cell
def _():
    con = duckdb.connect()
    return (con,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Source files & PhysioNet SHA-256 verification
    """)
    return


@app.cell
def _(CONDITION_MAP, con, source_dir):
    # Parse official PhysioNet SHA256SUMS.txt
    _official_sha: dict[str, str] = {}
    for _line in (source_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if _line.strip():
            _h, _rel = _line.strip().split(None, 1)
            _official_sha[_rel] = _h

    # Group all local .npy files by trial directory and resolve the 17 byte-identical duplicate pairs
    _npy_by_dir: dict[Path, list[Path]] = defaultdict(list)
    for _p in sorted((source_dir / "kinecal").rglob("*.npy")):
        _npy_by_dir[_p.parent].append(_p)

    _canonical_npys: dict[Path, Path] = {}
    _dup_npy_counts: dict[Path, int] = {}
    _ignored_files: dict[str, str] = {}
    _non_identical_dups: list[str] = []

    _missing_ideal_npys: list[str] = []
    for _tdir, _files in sorted(_npy_by_dir.items()):
        _shas = {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in _files}
        if len(set(_shas.values())) != 1:
            _non_identical_dups.append(_tdir.relative_to(source_dir).as_posix())
        # Require exact match "<subj>_cached_stacked_raw_XYZ_<task>.npy" (no silent fallback)
        _subj_num = _tdir.parent.name
        _task_name = _tdir.name.split("_", 1)[1]
        _ideal = f"{_subj_num}_cached_stacked_raw_XYZ_{_task_name}.npy"
        _matches = [f for f in _files if f.name == _ideal]
        if not _matches:
            _missing_ideal_npys.append(_tdir.relative_to(source_dir).as_posix())
            continue
        _chosen = _matches[0]
        _canonical_npys[_tdir] = _chosen
        _dup_npy_counts[_tdir] = len(_files) - 1
        for _f in _files:
            if _f != _chosen:
                _ignored_files[_f.relative_to(source_dir).as_posix()] = (
                    f"Byte-identical duplicate of {_chosen.name} in the same trial directory"
                )

    # Mark sway_metrics.csv and start_end.csv in directories without canonical NPY (e.g., Unilateral/Ramp) as ignored
    for _p in sorted((source_dir / "kinecal").rglob("*")):
        if not _p.is_file():
            continue
        _rel = _p.relative_to(source_dir).as_posix()
        if _p.name == "sway_metrics.csv":
            _ignored_files[_rel] = "Upstream derived sway summary metrics (raw trajectories ingested from .npy)"
        elif _p.name == "start_end.csv" and _p.parent not in _canonical_npys:
            _ignored_files[_rel] = "Boundary file for uncached Unilateral-Stance/Ramp/backup folder without .npy cache"

    # Build source inventory explicitly and verify every local file (except SHA256SUMS.txt itself) against PhysioNet SHA256SUMS.txt
    _canonical_npy_rels = {p.relative_to(source_dir).as_posix() for p in _canonical_npys.values()}
    _start_end_rels = {
        (tdir / "start_end.csv").relative_to(source_dir).as_posix()
        for tdir in _canonical_npys
        if (tdir / "start_end.csv").exists()
    }
    _meta_files = (
        "LICENSE.txt",
        "SHA256SUMS.txt",
        "register.csv",
        "sway_utils/metrics.py",
        "sway_utils/recordings.py",
    )

    _sha_mismatches: list[str] = []
    _missing_in_official: list[str] = []
    _unexpected_local: list[str] = []
    _src_rows: list[tuple[str, str, int, str]] = []

    for _p in sorted(source_dir.rglob("*")):
        if not _p.is_file():
            continue
        _rel = _p.relative_to(source_dir).as_posix()
        _sha = hashlib.sha256(_p.read_bytes()).hexdigest()
        if _rel != "SHA256SUMS.txt":
            if _rel not in _official_sha:
                _missing_in_official.append(_rel)
            elif _official_sha[_rel] != _sha:
                _sha_mismatches.append(_rel)
        if _rel in _ignored_files:
            continue
        if _rel in _meta_files:
            _role = "metadata"
        elif _rel in _canonical_npy_rels:
            _role = "npy"
        elif _rel in _start_end_rels:
            _role = "start_end"
        else:
            _unexpected_local.append(_rel)
            continue
        _src_rows.append((_rel, _role, _p.stat().st_size, _sha))

    # Also verify every static-condition NPY listed in PhysioNet SHA256SUMS.txt is present locally
    _expected_official_npys = {
        rel
        for rel in _official_sha
        if rel.startswith("kinecal/")
        and rel.endswith(".npy")
        and any(task in rel.split("/")[2] for task in CONDITION_MAP)
    }
    _local_all_npys = {p.relative_to(source_dir).as_posix() for p in (source_dir / "kinecal").rglob("*.npy")}
    _missing_official_npys = sorted(_expected_official_npys - _local_all_npys)

    _src_arrow = pa.table(
        {
            "file": pa.array([r[0] for r in _src_rows], type=pa.string()),
            "role": pa.array([r[1] for r in _src_rows], type=pa.string()),
            "bytes": pa.array([r[2] for r in _src_rows], type=pa.int64()),
            "sha256": pa.array([r[3] for r in _src_rows], type=pa.string()),
        }
    )
    con.register("_src_arrow", _src_arrow)
    con.execute("CREATE OR REPLACE TABLE sources AS SELECT * FROM _src_arrow ORDER BY role, file")
    con.unregister("_src_arrow")
    sources = "sources"

    canonical_npys = _canonical_npys
    dup_npy_counts = _dup_npy_counts
    ignored_files = _ignored_files

    inventory_checks = [
        ihds.Check.equal("unexpected local files", [], _unexpected_local),
        ihds.Check.equal("trial dirs missing canonical ideal NPY filename", [], _missing_ideal_npys),
        ihds.Check.equal("non-identical duplicate NPY pairs", [], _non_identical_dups),
        ihds.Check.equal("local files absent from PhysioNet SHA256SUMS.txt", [], _missing_in_official),
        ihds.Check.equal("PhysioNet SHA-256 mismatches", [], _sha_mismatches),
        ihds.Check.equal("all official static-balance NPYs present locally", [], _missing_official_npys),
        ihds.Check.equal("canonical static-balance NPY trials", 446, len(canonical_npys)),
    ]
    mo.vstack(
        [
            con.sql(
                f"SELECT role, count(*) AS files, round(sum(bytes) / 1e6, 2) AS MB FROM {sources} GROUP BY role ORDER BY role"
            ).pl(),
            mo.ui.table(ihds.checks_table(inventory_checks), selection=None),
        ]
    )
    return canonical_npys, dup_npy_counts, ignored_files, inventory_checks, sources


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Parse `register.csv` and static-balance `.npy` trajectories (`subjects`, `trials`, `com`, `kinect`)
    """)
    return


@app.cell
def _(
    CONDITION_MAP,
    KINECT_JOINTS,
    SAMPLING_RATE_HZ,
    canonical_npys,
    con,
    dup_npy_counts,
    source_dir,
):
    # Parse register.csv
    _reg_by_folder: dict[str, dict[str, object]] = {}
    with (source_dir / "register.csv").open("r", encoding="utf-8-sig", newline="") as _fh:
        for _r in csv.DictReader(_fh):
            _pid = (_r.get("part_id") or "").strip()
            if not _pid:
                continue
            _fid = _pid.removeprefix("SPPB")
            _age_raw = _r["age"].strip()
            _age_censored = _age_raw.startswith(">")
            _age_val = None if _age_censored else float(_age_raw)
            _reg_by_folder[_fid] = {
                "subject": _pid,
                "folder_id": _fid,
                "group": _r["group"].strip(),
                "age": _age_val,
                "age_raw": _age_raw,
                "age_censored_over_89": _age_censored,
                "sex": _r["sex"].strip(),
                "height": float(_r["height"]),
                "weight": float(_r["weight"]),
                "bmi": float(_r["BMI"]),
                "recorded_in_the_lab": _r["recorded_in_the_lab"].strip() == "1",
                "clinically_at_risk": _r["clinically-at-risk"].strip() == "1",
                "n_trials": 0,
            }

    _trial_rows: list[dict[str, object]] = []
    _trial_chunks: list[pa.Array] = []
    _time_chunks: list[np.ndarray] = []
    _com_ml_chunks: list[np.ndarray] = []
    _com_si_chunks: list[np.ndarray] = []
    _com_ap_chunks: list[np.ndarray] = []
    _kin_col_chunks: dict[str, list[np.ndarray]] = {
        f"{j}_{ax}": [] for j in KINECT_JOINTS for ax in ("x", "y", "z")
    }
    _bad_shapes: list[str] = []
    _unknown_tasks: list[str] = []
    _malformed_start_end: list[str] = []
    _com_proxy_max_err = 0.0

    for _tdir, _npy_path in sorted(canonical_npys.items()):
        _fid = _tdir.parent.name
        _source_task = _tdir.name.split("_", 1)[1]
        if _source_task not in CONDITION_MAP:
            _unknown_tasks.append(_source_task)
            continue
        _cond, _surface, _vision, _stance = CONDITION_MAP[_source_task]
        _sid = str(_reg_by_folder[_fid]["subject"])
        _tid = f"{_sid}_{_cond}"

        _arr = np.load(_npy_path)
        if _arr.ndim != 3 or _arr.shape[0] != 3 or _arr.shape[1] != 26:
            _bad_shapes.append(f"{_npy_path.name}: {_arr.shape}")
            continue
        _arr = np.asarray(_arr, dtype=np.float64)
        _n_frames = int(_arr.shape[2])
        _t_vec = np.arange(_n_frames, dtype=np.float64) / float(SAMPLING_RATE_HZ)

        # MAU-3: verify joint 25 == centroid(SpineMid[1], HipLeft[12], HipRight[16])
        _centroid = (_arr[:, 1, :] + _arr[:, 12, :] + _arr[:, 16, :]) / 3.0
        _com_proxy_max_err = max(_com_proxy_max_err, float(np.max(np.abs(_arr[:, 25, :] - _centroid))))

        _start_sec = None
        _end_sec = None
        _se_path = _tdir / "start_end.csv"
        if _se_path.exists():
            _se_lines = [l.strip() for l in _se_path.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
            if len(_se_lines) < 2:
                _malformed_start_end.append(f"{_tid}: too few lines")
            else:
                _parts = [p.strip() for p in _se_lines[1].split(",")]
                if len(_parts) < 3:
                    _malformed_start_end.append(f"{_tid}: too few columns")
                else:
                    try:
                        _start_sec = float(_parts[1])
                        _end_sec = float(_parts[2])
                    except ValueError:
                        _malformed_start_end.append(f"{_tid}: non-numeric bounds {_parts[1:3]}")

        # MAU-1: 1-second-mean com_ap range (bins with >= 15 frames)
        _com_ap_vec = _arr[2, 25, :]
        _sec_bins = np.floor(_t_vec).astype(np.int64)
        _bin_means = []
        for _b in np.unique(_sec_bins):
            _mask_b = _sec_bins == _b
            if int(_mask_b.sum()) >= 15:
                _bin_means.append(float(np.mean(_com_ap_vec[_mask_b])))
        _max_1s_shift = float(max(_bin_means) - min(_bin_means)) if len(_bin_means) >= 2 else 0.0
        _is_foot_swap = _max_1s_shift > 0.10

        # MAU-2: validated frame bounds & short-trial flag
        _win_source_status = "source_start_end_csv" if _start_sec is not None else "inferred_full_recording"
        _win_start_f = int(round(_start_sec * SAMPLING_RATE_HZ)) if _start_sec is not None else 0
        _win_start_f = max(0, min(_win_start_f, _n_frames - 1))
        if _is_foot_swap and _tid == "SPPB703_semi_tandem_balance":
            _win_stop_f = min(599, _n_frames - 1)
        elif _end_sec is not None:
            _win_stop_f = min(int(round(_end_sec * SAMPLING_RATE_HZ)) - 1, _n_frames - 1)
        else:
            _win_stop_f = _n_frames - 1
        _shorter_than_win = bool(_end_sec is not None and _n_frames < int(round(_end_sec * SAMPLING_RATE_HZ)) - 10)

        _qc_reasons: list[str] = []
        if _is_foot_swap:
            _qc_reasons.append("foot_swap_step_off")
        if _shorter_than_win:
            _qc_reasons.append("shorter_than_declared_window")
        if _start_sec is not None and _start_sec > 0.0:
            _qc_reasons.append("non_zero_start_sec")

        _trial_chunks.append(pa.array([_tid] * _n_frames, type=pa.string()))
        _time_chunks.append(_t_vec)
        _com_ml_chunks.append(_arr[0, 25, :])
        _com_si_chunks.append(_arr[1, 25, :])
        _com_ap_chunks.append(_com_ap_vec)
        for _j_idx, _j_name in enumerate(KINECT_JOINTS):
            for _ax_idx, _ax_chr in enumerate(("x", "y", "z")):
                _kin_col_chunks[f"{_j_name}_{_ax_chr}"].append(_arr[_ax_idx, _j_idx, :])

        _reg_by_folder[_fid]["n_trials"] = int(_reg_by_folder[_fid]["n_trials"]) + 1
        _trial_rows.append(
            {
                "trial": _tid,
                "subject": _sid,
                "condition": _cond,
                "source_task": _source_task,
                "surface": _surface,
                "vision": _vision,
                "stance": _stance,
                "n_frames": _n_frames,
                "duration": float(_t_vec[-1]),
                "start_sec": _start_sec,
                "end_sec": _end_sec,
                "window_source_status": _win_source_status,
                "qc_window_start_frame": _win_start_f,
                "qc_window_stop_frame": _win_stop_f,
                "qc_window_start_s": float(_win_start_f / float(SAMPLING_RATE_HZ)),
                "qc_window_end_s": float(_win_stop_f / float(SAMPLING_RATE_HZ)),
                "qc_shorter_than_window": _shorter_than_win,
                "qc_max_1s_com_shift": _max_1s_shift,
                "qc_recommended_include": not _is_foot_swap,
                "qc_reasons": _qc_reasons,
                "n_duplicate_npy_files": dup_npy_counts[_tdir],
                "source_file": _npy_path.relative_to(source_dir).as_posix(),
            }
        )

    _subj_rows = sorted(_reg_by_folder.values(), key=lambda r: int(str(r["folder_id"])))
    _subj_arrow = pa.table(
        {
            "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
            "folder_id": pa.array([r["folder_id"] for r in _subj_rows], type=pa.string()),
            "group": pa.array([r["group"] for r in _subj_rows], type=pa.string()),
            "age": pa.array([r["age"] for r in _subj_rows], type=pa.float64()),
            "age_raw": pa.array([r["age_raw"] for r in _subj_rows], type=pa.string()),
            "age_censored_over_89": pa.array([r["age_censored_over_89"] for r in _subj_rows], type=pa.bool_()),
            "sex": pa.array([r["sex"] for r in _subj_rows], type=pa.string()),
            "height": pa.array([r["height"] for r in _subj_rows], type=pa.float64()),
            "weight": pa.array([r["weight"] for r in _subj_rows], type=pa.float64()),
            "bmi": pa.array([r["bmi"] for r in _subj_rows], type=pa.float64()),
            "recorded_in_the_lab": pa.array([r["recorded_in_the_lab"] for r in _subj_rows], type=pa.bool_()),
            "clinically_at_risk": pa.array([r["clinically_at_risk"] for r in _subj_rows], type=pa.bool_()),
            "n_trials": pa.array([r["n_trials"] for r in _subj_rows], type=pa.int64()),
        }
    )
    con.register("_subj_arrow", _subj_arrow)
    con.execute("CREATE OR REPLACE TABLE subjects AS SELECT * FROM _subj_arrow ORDER BY subject")
    con.unregister("_subj_arrow")
    subjects = "subjects"

    _trial_arrow = pa.table(
        {
            "trial": pa.array([r["trial"] for r in _trial_rows], type=pa.string()),
            "subject": pa.array([r["subject"] for r in _trial_rows], type=pa.string()),
            "condition": pa.array([r["condition"] for r in _trial_rows], type=pa.string()),
            "source_task": pa.array([r["source_task"] for r in _trial_rows], type=pa.string()),
            "surface": pa.array([r["surface"] for r in _trial_rows], type=pa.string()),
            "vision": pa.array([r["vision"] for r in _trial_rows], type=pa.string()),
            "stance": pa.array([r["stance"] for r in _trial_rows], type=pa.string()),
            "n_frames": pa.array([r["n_frames"] for r in _trial_rows], type=pa.int64()),
            "duration": pa.array([r["duration"] for r in _trial_rows], type=pa.float64()),
            "start_sec": pa.array([r["start_sec"] for r in _trial_rows], type=pa.float64()),
            "end_sec": pa.array([r["end_sec"] for r in _trial_rows], type=pa.float64()),
            "window_source_status": pa.array([r["window_source_status"] for r in _trial_rows], type=pa.string()),
            "qc_window_start_frame": pa.array([r["qc_window_start_frame"] for r in _trial_rows], type=pa.int64()),
            "qc_window_stop_frame": pa.array([r["qc_window_stop_frame"] for r in _trial_rows], type=pa.int64()),
            "qc_window_start_s": pa.array([r["qc_window_start_s"] for r in _trial_rows], type=pa.float64()),
            "qc_window_end_s": pa.array([r["qc_window_end_s"] for r in _trial_rows], type=pa.float64()),
            "qc_shorter_than_window": pa.array([r["qc_shorter_than_window"] for r in _trial_rows], type=pa.bool_()),
            "qc_max_1s_com_shift": pa.array([r["qc_max_1s_com_shift"] for r in _trial_rows], type=pa.float64()),
            "qc_recommended_include": pa.array([r["qc_recommended_include"] for r in _trial_rows], type=pa.bool_()),
            "qc_reasons": pa.array([r["qc_reasons"] for r in _trial_rows], type=pa.list_(pa.string())),
            "n_duplicate_npy_files": pa.array([r["n_duplicate_npy_files"] for r in _trial_rows], type=pa.int64()),
            "source_file": pa.array([r["source_file"] for r in _trial_rows], type=pa.string()),
        }
    )
    con.register("_trial_arrow", _trial_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY trial")
    con.unregister("_trial_arrow")
    trials = "trials"

    _trial_col = pa.chunked_array(_trial_chunks)
    _time_col = pa.array(np.concatenate(_time_chunks), type=pa.float64())

    _com_arrow = pa.table(
        {
            "trial": _trial_col,
            "time": _time_col,
            "com_ml": pa.array(np.concatenate(_com_ml_chunks), type=pa.float64()),
            "com_si": pa.array(np.concatenate(_com_si_chunks), type=pa.float64()),
            "com_ap": pa.array(np.concatenate(_com_ap_chunks), type=pa.float64()),
        }
    )
    con.register("_com_arrow", _com_arrow)
    con.execute("CREATE OR REPLACE TABLE com AS SELECT * FROM _com_arrow ORDER BY trial, time")
    con.unregister("_com_arrow")
    com = "com"

    _kin_cols_arrow: dict[str, pa.Array | pa.ChunkedArray] = {
        "trial": _trial_col,
        "time": _time_col,
    }
    for _cname, _chunks in _kin_col_chunks.items():
        _kin_cols_arrow[_cname] = pa.array(np.concatenate(_chunks), type=pa.float64())
    _kin_arrow = pa.table(_kin_cols_arrow)
    con.register("_kin_arrow", _kin_arrow)
    con.execute("CREATE OR REPLACE TABLE kinect AS SELECT * FROM _kin_arrow ORDER BY trial, time")
    con.unregister("_kin_arrow")
    kinect = "kinect"

    parse_checks = [
        ihds.Check.equal("unexpected NPY shapes", [], _bad_shapes),
        ihds.Check.equal("unknown task names", [], _unknown_tasks),
        ihds.Check.equal("malformed start_end.csv files", [], _malformed_start_end),
        ihds.Check.equal("MAU-3: joint 25 == centroid(SpineMid, HipLeft, HipRight) to 0.0", 0.0, _com_proxy_max_err),
        ihds.Check.equal("subjects parsed from register.csv", 90, len(_subj_rows)),
        ihds.Check.equal("static-balance trials parsed", 446, len(_trial_rows)),
        ihds.Check.equal("every subject has >= 1 trial", 0, sum(1 for r in _subj_rows if int(r["n_trials"]) == 0)),
        ihds.Check.equal(
            "MAU-1: foot-swap/step-off excluded set",
            ["SPPB703_semi_tandem_balance"],
            sorted(str(r["trial"]) for r in _trial_rows if not r["qc_recommended_include"]),
        ),
    ]
    mo.vstack(
        [
            mo.md(
                f"{len(_time_col):,} frames (30 Hz) loaded from {len(_trial_rows)} static-balance "
                f"trials across {len(_subj_rows)} participants."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT condition, count(*) AS trials, min(n_frames) AS min_frames, max(n_frames) AS max_frames FROM trials GROUP BY condition ORDER BY condition").pl(),
        ]
    )
    return com, kinect, parse_checks, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(KEY, SAMPLING_RATE_HZ, SUBJECT_KEY, TIME, com, con, kinect, parse_checks, sources, subjects, trials):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    data_checks = (
        parse_checks
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, com)
        + ihds.check_column_names(con, kinect)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, com, KEY, label="com")
        + ihds.check_keys(con, trials, kinect, KEY, label="kinect")
        + ihds.check_signals(
            con,
            com,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            start_time=0.0,
            tolerance=1e-9,
            label="com (30 Hz)",
        )
        + ihds.check_signals(
            con,
            kinect,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            start_time=0.0,
            tolerance=1e-9,
            label="kinect (30 Hz)",
        )
    )
    mo.ui.table(ihds.checks_table(data_checks), selection=None)
    return (data_checks,)


@app.cell
def _():
    write_button = mo.ui.run_button(label="Write Parquet files", kind="success")
    return (write_button,)


@app.cell(hide_code=True)
def _(write_button):
    mo.md(f"""
    ## 4. Write

    Nothing is written unless every check above passed. In the editor, writing waits for this
    button: {write_button}
    """)
    return


@app.cell
def _(
    COM_COLUMN_SPECS,
    COORDINATE_SYSTEM,
    DATASET,
    KEY,
    KINECT_COLUMN_SPECS,
    REFERENCES,
    SAMPLING_RATE_HZ,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    com,
    con,
    data_checks,
    ignored_files,
    inventory_checks,
    kinect,
    out_dir,
    sources,
    subjects,
    trials,
    write_button,
    write_without_button,
):
    ihds.require(inventory_checks + data_checks)
    mo.stop(
        mo.app_meta().mode == "edit" and not (write_button.value or write_without_button),
        mo.md(f"All checks passed. Click **Write Parquet files** to write to `{out_dir}`."),
    )
    _metadata = ihds.provenance(
        DATASET,
        "integration",
        "ihds_balance notebooks/maudsleybarton23_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _com_cols = ihds.column_dictionary(con, com, COM_COLUMN_SPECS)
    _kin_cols = ihds.column_dictionary(con, kinect, KINECT_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "time_reconstruction",
            "description": (
                "Reconstructed uniform 30 Hz timestamps (time = frame_index / 30.0 s) per "
                "sway_utils/recordings.py (fs=30) from the NPY frame axis."
            ),
        },
        {
            "kind": "deduplication",
            "description": (
                "Skipped 17 within-directory byte-identical duplicate NPY exports (including "
                "misspelled Eyes-Oepn.npy files); recorded in trials.n_duplicate_npy_files."
            ),
        },
        {
            "kind": "selective_scope",
            "description": (
                "Ingested all 446 pre-stacked unfiltered static-balance NPY trials across 6 core "
                "conditions (Quiet-Standing EO/EC, Foam EO/EC, Semi-Tandem, Tandem). Excluded "
                "~86 GB depth images (.bin), dynamic tasks (STS-5, 3m-walk, TUG), derived "
                "sway_metrics.csv summaries, verbose cached_skeletons*.csv duplicates, and "
                "uncached Unilateral-Stance/Ramp per-frame text folders."
            ),
            "ignored_local_file_count": len(ignored_files),
        },
    ]

    with ihds.ReleaseStaging(out_dir) as _staging:
        _sd = _staging.stage_dir
        written = {
            "subjects": ihds.write_parquet(
                con, subjects, _sd / "subjects.parquet", order_by=[SUBJECT_KEY], metadata=_metadata
            ),
            "trials": ihds.write_parquet(
                con, trials, _sd / "trials.parquet", order_by=[KEY], metadata=_metadata
            ),
            "com": ihds.write_parquet(
                con, com, _sd / "com.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "kinect": ihds.write_parquet(
                con, kinect, _sd / "kinect.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "sources": ihds.write_parquet(
                con, sources, _sd / "sources.parquet", order_by=["role", "file"], metadata=_metadata
            ),
        }
        ihds.write_manifest(
            _sd,
            written,
            dataset=DATASET,
            stage="integration",
            producer="ihds_balance notebooks/maudsleybarton23_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "90 adults aged 23-84 plus one HIPAA top-coded '>89' (SPPB307) across HA (33), NF (33), FHs (15), and FHm (9) cohorts from register.csv.",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "446 unique static-balance trials across 6 conditions (firm/foam EO/EC, semi-tandem, tandem) with validated start_end.csv windows and MAU-1/2 QC flags.",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "com": {
                    "description": f"Unfiltered 3D CoM proxy trajectory (joint 25 = centroid of SpineMid, HipLeft, HipRight; m relative to dropped reference SpineBase) at nominal {SAMPLING_RATE_HZ} Hz across all 446 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _com_cols,
                },
                "kinect": {
                    "description": f"Unfiltered 25 Microsoft Kinect v2 3D joint trajectories (joints 0..24 in m relative to dropped reference SpineBase) at nominal {SAMPLING_RATE_HZ} Hz across all 446 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _kin_cols,
                },
                "sources": {
                    "description": "Inventory of canonical NPY files, start_end.csv files, register.csv, and scripts verified against PhysioNet SHA256SUMS.txt.",
                    "primary_key": ["file"],
                    "columns": _src_cols,
                },
            },
            extra={
                "references": REFERENCES,
                "naming_convention": "lowercase snake_case without embedded units (UCUM units in column metadata)",
            },
        )
        release_checks = _staging.commit()
    manifest = out_dir / "metadata.json"
    mo.vstack(
        [
            mo.ui.table([w.summary() for w in written.values()], selection=None),
            mo.ui.table(ihds.checks_table(list(c for w in written.values() for c in w.checks) + release_checks), selection=None),
        ]
    )
    return manifest, modifications, release_checks, written


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Using the integrated tables
    """)
    return


@app.cell
def _(manifest, out_dir):
    _ = manifest
    release = Release.local(out_dir)
    release.verify(require_hash=True)
    query_con = release.connect()
    return query_con, release


@app.cell
def _(query_con):
    _df = mo.sql(
        """
        -- Quiet-standing CoM sway SD (mm) applying qc_recommended_include (excluding the
        -- flagged foot-swap/step-off recording) AND each trial's declared qc_window_start_s..qc_window_end_s
        -- (full unfiltered signals remain preserved in com.parquet).
        WITH group_totals AS (
            SELECT t.condition,
                   s."group",
                   count(*) AS total_trials,
                   sum(CASE WHEN t.qc_recommended_include THEN 1 ELSE 0 END) AS qc_included_trials
            FROM trials AS t
            JOIN subjects AS s USING (subject)
            GROUP BY t.condition, s."group"
        ),
        qc_com AS (
            SELECT c.trial,
                   tr.condition,
                   s."group",
                   count(*) AS qc_samples,
                   stddev_samp(c.com_ml) AS sd_ml,
                   stddev_samp(c.com_ap) AS sd_ap
            FROM com AS c
            JOIN trials AS tr USING (trial)
            JOIN subjects AS s USING (subject)
            WHERE tr.qc_recommended_include
              AND (tr.qc_window_start_s IS NULL OR c.time >= tr.qc_window_start_s)
              AND (tr.qc_window_end_s IS NULL OR c.time <= tr.qc_window_end_s)
            GROUP BY c.trial, tr.condition, s."group"
        )
        SELECT gt.condition,
               gt."group",
               gt.total_trials,
               count(q.trial) AS qc_trials_analyzed,
               sum(q.qc_samples) AS qc_samples,
               round(avg(q.sd_ml) * 1000.0, 2) AS mean_sd_com_ml_mm,
               round(avg(q.sd_ap) * 1000.0, 2) AS mean_sd_com_ap_mm
        FROM group_totals AS gt
        LEFT JOIN qc_com AS q USING (condition, "group")
        GROUP BY gt.condition, gt."group", gt.total_trials
        ORDER BY gt.condition, gt."group"
        """,
        engine=query_con,
    )
    return


@app.cell(hide_code=True)
def _(data_checks, inventory_checks, written):
    _all = inventory_checks + data_checks + [c for w in written.values() for c in w.checks]
    _passed = sum(c.ok for c in _all)
    mo.md(
        f"""
    ## Summary

    {_passed} of {len(_all)} checks passed. Written:
    {", ".join(f"`{w.path.name}` ({w.rows:,} rows, {w.bytes / 1e6:.2f} MB)" for w in written.values())}.
    """
    )
    return


if __name__ == "__main__":
    app.run()
