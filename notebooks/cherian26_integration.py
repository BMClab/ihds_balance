import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="cherian26 integration")

with app.setup:
    import io
    import os
    import zipfile
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `cherian26` dataset

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping raw signal values, sampling rates and coordinate system unchanged. To make access
    uniform across SQL, Python, R and MATLAB, column names use unit-free lowercase `snake_case`,
    and every modification—along with source units, coordinate/axis conventions and original headers—
    is recorded in `metadata.json`. **Harmonization** is a later step.

    > Cherian A, Matthis JS, et al. (2026) *FreeMoCap Validation Dataset: Multi-Camera Markerless
    > Motion Capture of Treadmill Gait and Standing Balance (Version 1.0).* Zenodo.
    > <https://doi.org/10.5281/zenodo.23041223>
    >
    > Validation configs & pipeline: `freemocap/validation` (software DOI:
    > <https://doi.org/10.5281/zenodo.22131400>).

    From the repository root:

    ```sh
    uv run marimo edit notebooks/cherian26_integration.py              # interactive
    uv run python notebooks/cherian26_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/cherian26_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/cherian26_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Cherian26/data` in the repository (a local link to the
    dataset collection), from `$IHDS_DATASETS/Cherian26/data`, or from `--datasets`. Outputs go to
    `data/integrated/cherian26/`, which git ignores, or to `<--out>/cherian26/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Multi-camera markerless motion-capture validation dataset (6 participants, `sub-001`–`sub-006`)
    comparing three open-source pose-estimation backends (**MediaPipe**, **RTMPose**, **ViTPose**)
    against a marker-based **Qualisys** optical reference system during two tasks:

    - **Included (standing balance, mCTSIB):** 2 continuous trials per participant
      (`task-balance_trial-01`, `task-balance_trial-02`, **12 trials total** at **30 Hz**), each
      containing four 1,600-frame (53.33 s) quiet-standing epochs:
      1. `eyes_open_solid` (Eyes Open / Solid Ground)
      2. `eyes_closed_solid` (Eyes Closed / Solid Ground)
      3. `eyes_open_foam` (Eyes Open / Foam)
      4. `eyes_closed_foam` (Eyes Closed / Foam)
    - **Excluded (out of scope):** `task-treadmill_trial-01` and `task-treadmill_trial-02`
      (treadmill gait, non-stationary).

    Each participant archive (`freemocap_validation_dataset_v1.0_sub-00X.zip`) is read directly
    without extracting treadmill files. Exact mCTSIB epoch frame boundaries as half-open intervals
    `[start_frame, end_frame)` (1,600 frames each) and `sampling_rate = 30.0 Hz` are transcribed
    from `freemocap/validation` commit `39207e112a9fb79ee71e15f061bd98b6ac4cbdce`
    (`configs/sub-00X/task-balance_trial-0Y.yaml`).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | 6 participants (`sub-001`..`sub-006`), `n_trials`, `n_epochs` |
    | `trials.parquet` | trial | `trial` | 12 continuous standing-balance trials (`sub-001_bal01`..`sub-006_bal02`) with `n_frames`, `duration` (`s`), `source_zip` |
    | `epochs.parquet` | mCTSIB epoch | `(trial, condition)` | **Primary analysis unit**: 48 quiet-standing mCTSIB condition windows (`start_frame`, `end_frame`, `start_time`, `end_time`, `vision`, `surface`) |
    | `com.parquet` | sample × tracker | `(trial, tracker, frame)` | Total-body 3D center of mass (`x`, `y`, `z` in `mm` at 30 Hz) across all 4 trackers (continuous trials include transitions; join `epochs` for quiet-standing analyses) |
    | `qualisys.parquet` | frame × point | `(trial, frame, trajectory, keypoint)` | Marker-based Qualisys reference 3D joint-centre / segment-CoM trajectories (`3d_xyz`, `segment_center_of_mass`, `total_body_center_of_mass`) |
    | `mediapipe.parquet` | frame × point | `(trial, frame, trajectory, keypoint)` | FreeMoCap MediaPipe aligned 3D trajectories |
    | `rtmpose.parquet` | frame × point | `(trial, frame, trajectory, keypoint)` | FreeMoCap RTMPose aligned 3D trajectories |
    | `vitpose.parquet` | frame × point | `(trial, frame, trajectory, keypoint)` | FreeMoCap ViTPose aligned 3D trajectories |
    | `sources.parquet` | source file | `file` | Relative path, role, byte size and SHA-256 of the 6 participant zips (verified against `SHA256SUMS.txt`) + `README.md` |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes), coordinate conventions and modifications |

    **Changes relative to the source:** none to 3D trajectory values, units (`mm`), or sampling rate
    (`30 Hz`). Treadmill gait trials are excluded under the quiet-standing scope; the identically
    all-NULL `reprojection_error` column in the aligned 3D Parquet exports is omitted (verified 0
    non-nulls across all 48 source Parquets); an explicit `time = frame / 30.0` column is added;
    and total-body CoM is additionally gathered into `com.parquet` across all four trackers.
    """)
    return


@app.cell
def _():
    DATASET = "cherian26"
    SOURCE_FOLDER = "Cherian26"
    REFERENCES = {
        "data": "https://doi.org/10.5281/zenodo.23041223",
        "software": "https://doi.org/10.5281/zenodo.22131400",
        "validation_repo": "https://github.com/freemocap/validation",
        "validation_repo_commit": "39207e112a9fb79ee71e15f061bd98b6ac4cbdce",
    }
    METADATA_FILES = ("README.md",)
    DATA_PATTERNS = {
        "subject_zip": r"freemocap_validation_dataset_v1\.0_sub-00[1-6]\.zip",
    }
    IGNORED_FILES = {
        "SHA256SUMS.txt": "Zenodo release checksum manifest (used for verification, not a data table)",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 30
    TRACKERS = ("qualisys", "mediapipe", "rtmpose", "vitpose")

    # Transcribed verbatim from github.com/freemocap/validation configs/sub-00X/task-balance_trial-0Y.yaml
    MCTSIB_EPOCHS: dict[str, list[tuple[str, str, str, int, int]]] = {
        "sub-001_bal01": [
            ("eyes_open_solid", "open", "solid", 800, 2400),
            ("eyes_closed_solid", "closed", "solid", 3050, 4650),
            ("eyes_open_foam", "open", "foam", 6200, 7800),
            ("eyes_closed_foam", "closed", "foam", 8500, 10100),
        ],
        "sub-001_bal02": [
            ("eyes_open_solid", "open", "solid", 925, 2525),
            ("eyes_closed_solid", "closed", "solid", 3250, 4850),
            ("eyes_open_foam", "open", "foam", 6030, 7630),
            ("eyes_closed_foam", "closed", "foam", 8400, 10000),
        ],
        "sub-002_bal01": [
            ("eyes_open_solid", "open", "solid", 1050, 2650),
            ("eyes_closed_solid", "closed", "solid", 3900, 5500),
            ("eyes_open_foam", "open", "foam", 6820, 8420),
            ("eyes_closed_foam", "closed", "foam", 9400, 11000),
        ],
        "sub-002_bal02": [
            ("eyes_open_solid", "open", "solid", 750, 2350),
            ("eyes_closed_solid", "closed", "solid", 3150, 4750),
            ("eyes_open_foam", "open", "foam", 6000, 7600),
            ("eyes_closed_foam", "closed", "foam", 8300, 9900),
        ],
        "sub-003_bal01": [
            ("eyes_open_solid", "open", "solid", 1150, 2750),
            ("eyes_closed_solid", "closed", "solid", 3600, 5200),
            ("eyes_open_foam", "open", "foam", 6750, 8350),
            ("eyes_closed_foam", "closed", "foam", 9100, 10700),
        ],
        "sub-003_bal02": [
            ("eyes_open_solid", "open", "solid", 1100, 2700),
            ("eyes_closed_solid", "closed", "solid", 3450, 5050),
            ("eyes_open_foam", "open", "foam", 6300, 7900),
            ("eyes_closed_foam", "closed", "foam", 8600, 10200),
        ],
        "sub-004_bal01": [
            ("eyes_open_solid", "open", "solid", 1280, 2880),
            ("eyes_closed_solid", "closed", "solid", 3900, 5500),
            ("eyes_open_foam", "open", "foam", 6800, 8400),
            ("eyes_closed_foam", "closed", "foam", 9200, 10800),
        ],
        "sub-004_bal02": [
            ("eyes_open_solid", "open", "solid", 1150, 2750),
            ("eyes_closed_solid", "closed", "solid", 3575, 5175),
            ("eyes_open_foam", "open", "foam", 6250, 7850),
            ("eyes_closed_foam", "closed", "foam", 8530, 10130),
        ],
        "sub-005_bal01": [
            ("eyes_open_solid", "open", "solid", 1600, 3200),
            ("eyes_closed_solid", "closed", "solid", 4200, 5800),
            ("eyes_open_foam", "open", "foam", 7100, 8700),
            ("eyes_closed_foam", "closed", "foam", 9400, 11000),
        ],
        "sub-005_bal02": [
            ("eyes_open_solid", "open", "solid", 1250, 2850),
            ("eyes_closed_solid", "closed", "solid", 3500, 5100),
            ("eyes_open_foam", "open", "foam", 6500, 8100),
            ("eyes_closed_foam", "closed", "foam", 8800, 10400),
        ],
        "sub-006_bal01": [
            ("eyes_open_solid", "open", "solid", 1600, 3200),
            ("eyes_closed_solid", "closed", "solid", 3950, 5550),
            ("eyes_open_foam", "open", "foam", 6600, 8200),
            ("eyes_closed_foam", "closed", "foam", 8900, 10500),
        ],
        "sub-006_bal02": [
            ("eyes_open_solid", "open", "solid", 1800, 3400),
            ("eyes_closed_solid", "closed", "solid", 4150, 5750),
            ("eyes_open_foam", "open", "foam", 6850, 8450),
            ("eyes_closed_foam", "closed", "foam", 9100, 10700),
        ],
    }

    COORDINATE_SYSTEM = {
        "convention": "Qualisys laboratory global frame (all markerless trackers spatially aligned to Qualisys reference)",
        "axes": {
            "x": "medio-lateral (+x toward participant's right, verified from left_shoulder vs right_shoulder)",
            "y": "antero-posterior (+y anterior, verified from left_heel vs left_foot_index)",
            "z": "vertical (+z upward, floor ~0 mm, verified from heel ~34 mm vs head ~1,696 mm)",
        },
        "origin": "Qualisys calibrated laboratory origin on floor plane",
        "notes": (
            "All 3D trajectories (3d_xyz, rigid_3d_xyz, segment_center_of_mass, total_body_center_of_mass) "
            "are expressed in millimeters at 30 Hz and spatially/temporally aligned across Qualisys, "
            "MediaPipe, RTMPose, and ViTPose."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant identifier (sub-001..sub-006)."},
        "n_trials": {"description": "Number of continuous standing-balance recordings (2 per participant).", "unit": "1"},
        "n_epochs": {"description": "Number of labeled mCTSIB quiet-standing epochs (8 per participant).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique balance trial identifier (<subject>_bal<01|02>)."},
        "subject": {"description": "Participant identifier (sub-001..sub-006)."},
        "trial_number": {"description": "Standing-balance trial index (1 or 2).", "unit": "1"},
        "n_frames": {"description": "Total number of 30 Hz frames in the continuous recording.", "unit": "1"},
        "duration": {"description": "Recording duration (n_frames - 1) / 30.0.", "unit": "s"},
        "source_zip": {"description": "Zenodo participant zip filename containing this trial."},
        "qc_recommended_include": {"description": "Default trial inclusion flag (True for all 12 continuous balance trials; all 48 mCTSIB epochs are clean across all 4 trackers)."},
        "qc_reasons": {"description": "List of machine-readable QC caveat tags from catalog/qc_reasons.json (empty list for all 12 clean trials)."},
    }
    EPOCH_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "condition": {"description": "mCTSIB condition label ('eyes_open_solid', 'eyes_closed_solid', 'eyes_open_foam', 'eyes_closed_foam')."},
        "vision": {"description": "Visual condition ('open' or 'closed')."},
        "surface": {"description": "Support surface ('solid' or 'foam')."},
        "start_frame": {"description": "Inclusive starting 30 Hz frame index from freemocap/validation YAML config.", "unit": "1"},
        "end_frame": {"description": "Exclusive ending 30 Hz frame index from freemocap/validation YAML config.", "unit": "1"},
        "start_time": {"description": "Epoch start time (start_frame / 30.0).", "unit": "s"},
        "end_time": {"description": "Epoch end time (end_frame / 30.0).", "unit": "s"},
        "n_frames": {"description": "Number of frames in [start_frame, end_frame) (1,600 = 53.33 s).", "unit": "1"},
    }
    COM_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "tracker": {"description": "Tracking system ('qualisys', 'mediapipe', 'rtmpose', or 'vitpose')."},
        "frame": {"description": "Zero-based 30 Hz frame index.", "unit": "1"},
        "time": {"description": "Elapsed time (frame / 30.0).", "unit": "s"},
        "x": {"description": "Medio-lateral total-body center of mass position (+x right).", "unit": "mm", "axis": "x"},
        "y": {"description": "Antero-posterior total-body center of mass position (+y anterior).", "unit": "mm", "axis": "y"},
        "z": {"description": "Vertical total-body center of mass position (+z upward).", "unit": "mm", "axis": "z"},
    }
    TRACKER_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "frame": {"description": "Zero-based 30 Hz frame index.", "unit": "1"},
        "time": {"description": "Elapsed time (frame / 30.0).", "unit": "s"},
        "trajectory": {"description": "Trajectory family ('3d_xyz', 'rigid_3d_xyz', 'segment_center_of_mass', or 'total_body_center_of_mass')."},
        "keypoint": {"description": "Anatomical joint, landmark, or body-segment name."},
        "x": {"description": "Medio-lateral 3D coordinate (+x right).", "unit": "mm", "axis": "x"},
        "y": {"description": "Antero-posterior 3D coordinate (+y anterior).", "unit": "mm", "axis": "y"},
        "z": {"description": "Vertical 3D coordinate (+z upward).", "unit": "mm", "axis": "z"},
        "model": {"description": "Tracker model identifier from source Parquet (e.g., 'qualisys.body', 'vitpose_wholebody.body')."},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Cherian26/data/."},
        "role": {"description": "File role in integration ('metadata' or 'subject_zip')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file (verified against Zenodo SHA256SUMS.txt)."},
    }
    return (
        COM_COLUMN_SPECS,
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        EPOCH_COLUMN_SPECS,
        IGNORED_FILES,
        KEY,
        MCTSIB_EPOCHS,
        METADATA_FILES,
        REFERENCES,
        SAMPLING_RATE_HZ,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        SUBJECT_COLUMN_SPECS,
        SUBJECT_KEY,
        TIME,
        TRACKERS,
        TRACKER_COLUMN_SPECS,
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
    ## 1. Source files & Zenodo SHA-256 verification
    """)
    return


@app.cell
def _(DATA_PATTERNS, IGNORED_FILES, METADATA_FILES, con, source_dir):
    inv = ihds.inventory(
        source_dir,
        metadata=METADATA_FILES,
        data_patterns=DATA_PATTERNS,
        ignored=IGNORED_FILES,
        recursive=False,
    )
    sources = ihds.source_manifest(con, inv)

    _expected_sums: dict[str, str] = {}
    for _line in (source_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if _line.strip():
            _sha, _rel = _line.strip().split(None, 1)
            _expected_sums[_rel.lstrip("*")] = _sha.lower()
    _actual_rows = con.sql(f"SELECT file, sha256 FROM {sources}").fetchall()
    _mismatched = [
        f for f, sha in _actual_rows if f in _expected_sums and _expected_sums[f] != sha
    ]
    _missing_in_sums = [
        f for f in inv.groups["subject_zip"] if f not in _expected_sums
    ]

    inventory_checks = inv.checks() + [
        ihds.Check.equal("participant zip archives matched", 6, len(inv.groups["subject_zip"])),
        ihds.Check.equal("all participant zips listed in SHA256SUMS.txt", [], _missing_in_sums),
        ihds.Check.equal("Zenodo SHA256SUMS mismatches", [], _mismatched),
    ]
    mo.vstack(
        [
            con.sql(
                f"SELECT role, count(*) AS files, round(sum(bytes) / 1e6, 2) AS MB FROM {sources} GROUP BY role ORDER BY role"
            ).pl(),
            mo.ui.table(ihds.checks_table(inventory_checks), selection=None),
        ]
    )
    return inv, inventory_checks, sources


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Extract standing-balance trials from participant zip archives

    For each of the 6 participant archives, only `task-balance_trial-01` and
    `task-balance_trial-02` are read across all 4 tracking systems (`qualisys`, `mediapipe`,
    `rtmpose`, `vitpose`), writing directly into DuckDB tables.
    """)
    return


@app.cell
def _(MCTSIB_EPOCHS, SAMPLING_RATE_HZ, TRACKERS, con, inv, source_dir):
    _reproj_nonnull = 0
    _frame_mismatches: list[str] = []
    _trial_meta: list[tuple[str, str, int, int, float, str]] = []
    _tracker_tables: dict[str, list[pa.Table]] = {tr: [] for tr in TRACKERS}
    _com_tables: list[pa.Table] = []

    for _zip_name in sorted(inv.groups["subject_zip"]):
        _subj = _zip_name.removeprefix("freemocap_validation_dataset_v1.0_").removesuffix(".zip")
        with zipfile.ZipFile(source_dir / _zip_name) as _zf:
            for _tnum in (1, 2):
                _trial_id = f"{_subj}_bal{_tnum:02d}"
                _n_frames_by_tracker: dict[str, int] = {}
                for _tr in TRACKERS:
                    _inner = f"{_subj}/task-balance_trial-{_tnum:02d}/{_tr}/aligned_3d_data/freemocap_data_by_frame.parquet"
                    _raw = pq.read_table(io.BytesIO(_zf.read(_inner)))
                    _reproj_nonnull += pc.count(_raw["reprojection_error"]).as_py()
                    _frames = pc.cast(_raw["frame"], pa.int64())
                    _min_f = pc.min(_frames).as_py()
                    _max_f = pc.max(_frames).as_py()
                    _n_frames = _max_f - _min_f + 1
                    _n_unique_f = pc.count_distinct(_frames).as_py()
                    if _min_f != 0 or _n_unique_f != _n_frames:
                        _frame_mismatches.append(
                            f"{_trial_id}/{_tr}: min_frame={_min_f}, span={_n_frames}, unique={_n_unique_f}"
                        )
                    _n_frames_by_tracker[_tr] = _n_frames
                    _n_rows = _raw.num_rows
                    _time = pc.divide(pc.cast(_frames, pa.float64()), pa.scalar(float(SAMPLING_RATE_HZ), type=pa.float64()))
                    _clean = pa.table(
                        {
                            "trial": pa.array([_trial_id] * _n_rows, type=pa.string()),
                            "frame": _frames,
                            "time": _time,
                            "trajectory": pc.cast(_raw["trajectory"], pa.string()),
                            "keypoint": pc.cast(_raw["keypoint"], pa.string()),
                            "x": pc.cast(_raw["x"], pa.float64()),
                            "y": pc.cast(_raw["y"], pa.float64()),
                            "z": pc.cast(_raw["z"], pa.float64()),
                            "model": pc.cast(_raw["model"], pa.string()),
                        }
                    )
                    _tracker_tables[_tr].append(_clean)

                    _com_mask = pc.equal(_clean["trajectory"], "total_body_center_of_mass")
                    _com_sub = _clean.filter(_com_mask)
                    _com_tables.append(
                        pa.table(
                            {
                                "trial": _com_sub["trial"],
                                "tracker": pa.array([_tr] * _com_sub.num_rows, type=pa.string()),
                                "frame": _com_sub["frame"],
                                "time": _com_sub["time"],
                                "x": _com_sub["x"],
                                "y": _com_sub["y"],
                                "z": _com_sub["z"],
                            }
                        )
                    )

                if len(set(_n_frames_by_tracker.values())) != 1:
                    _frame_mismatches.append(f"{_trial_id}: {_n_frames_by_tracker}")
                _nf = _n_frames_by_tracker["qualisys"]
                _trial_meta.append(
                    (_trial_id, _subj, _tnum, _nf, (_nf - 1) / float(SAMPLING_RATE_HZ), _zip_name)
                )

    # Register tables in DuckDB (compute n_trials and n_epochs dynamically)
    _epoch_rows = []
    for _tid, _cond_list in sorted(MCTSIB_EPOCHS.items()):
        _subj = _tid.split("_")[0]
        for _cond, _vis, _surf, _sf, _ef in _cond_list:
            _epoch_rows.append(
                (_tid, _subj, _cond, _vis, _surf, _sf, _ef, _sf / float(SAMPLING_RATE_HZ), _ef / float(SAMPLING_RATE_HZ), _ef - _sf)
            )
    _subj_names = sorted({r[1] for r in _trial_meta})
    _trials_per_subj = {s: sum(1 for r in _trial_meta if r[1] == s) for s in _subj_names}
    _epochs_per_subj = {s: sum(1 for r in _epoch_rows if r[1] == s) for s in _subj_names}
    _subj_arrow = pa.table(
        {
            "subject": pa.array(_subj_names, type=pa.string()),
            "n_trials": pa.array([_trials_per_subj[s] for s in _subj_names], type=pa.int64()),
            "n_epochs": pa.array([_epochs_per_subj[s] for s in _subj_names], type=pa.int64()),
        }
    )
    con.register("_subj_arrow", _subj_arrow)
    con.execute("CREATE OR REPLACE TABLE subjects AS SELECT * FROM _subj_arrow ORDER BY subject")
    con.unregister("_subj_arrow")
    subjects = "subjects"

    _trial_arrow = pa.table(
        {
            "trial": pa.array([r[0] for r in _trial_meta], type=pa.string()),
            "subject": pa.array([r[1] for r in _trial_meta], type=pa.string()),
            "trial_number": pa.array([r[2] for r in _trial_meta], type=pa.int64()),
            "n_frames": pa.array([r[3] for r in _trial_meta], type=pa.int64()),
            "duration": pa.array([r[4] for r in _trial_meta], type=pa.float64()),
            "source_zip": pa.array([r[5] for r in _trial_meta], type=pa.string()),
            "qc_recommended_include": pa.array([True] * len(_trial_meta), type=pa.bool_()),
            "qc_reasons": pa.array([[] for _ in _trial_meta], type=pa.list_(pa.string())),
        }
    )
    con.register("_trial_arrow", _trial_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY subject, trial_number")
    con.unregister("_trial_arrow")
    trials = "trials"

    _epoch_arrow = pa.table(
        {
            "trial": pa.array([r[0] for r in _epoch_rows], type=pa.string()),
            "subject": pa.array([r[1] for r in _epoch_rows], type=pa.string()),
            "condition": pa.array([r[2] for r in _epoch_rows], type=pa.string()),
            "vision": pa.array([r[3] for r in _epoch_rows], type=pa.string()),
            "surface": pa.array([r[4] for r in _epoch_rows], type=pa.string()),
            "start_frame": pa.array([r[5] for r in _epoch_rows], type=pa.int64()),
            "end_frame": pa.array([r[6] for r in _epoch_rows], type=pa.int64()),
            "start_time": pa.array([r[7] for r in _epoch_rows], type=pa.float64()),
            "end_time": pa.array([r[8] for r in _epoch_rows], type=pa.float64()),
            "n_frames": pa.array([r[9] for r in _epoch_rows], type=pa.int64()),
        }
    )
    con.register("_epoch_arrow", _epoch_arrow)
    con.execute("CREATE OR REPLACE TABLE epochs AS SELECT * FROM _epoch_arrow ORDER BY trial, start_frame")
    con.unregister("_epoch_arrow")
    epochs = "epochs"

    _com_all = pa.concat_tables(_com_tables)
    con.register("_com_all", _com_all)
    con.execute("CREATE OR REPLACE TABLE com AS SELECT * FROM _com_all ORDER BY trial, tracker, frame")
    con.unregister("_com_all")
    com = "com"

    for _tr in TRACKERS:
        _all = pa.concat_tables(_tracker_tables[_tr])
        con.register(f"_{_tr}_all", _all)
        con.execute(f"CREATE OR REPLACE TABLE {_tr} AS SELECT * FROM _{_tr}_all")
        con.unregister(f"_{_tr}_all")
    qualisys, mediapipe, rtmpose, vitpose = TRACKERS

    parse_checks = [
        ihds.Check.equal("subjects found", 6, len(_subj_names)),
        ihds.Check.equal("standing-balance trials found", 12, len(_trial_meta)),
        ihds.Check.equal("mCTSIB epochs defined", 48, len(_epoch_rows)),
        ihds.Check.equal("all trackers match frame counts per trial", [], _frame_mismatches),
        ihds.Check.equal("source reprojection_error non-null count (all NULL)", 0, _reproj_nonnull),
    ]
    mo.vstack(
        [
            mo.md(
                f"Loaded **{len(_trial_meta)}** standing-balance trials (**{len(_epoch_rows)}** mCTSIB epochs), "
                f"**{con.sql('SELECT count(*) FROM com').fetchall()[0][0]:,}** total-body CoM rows across 4 trackers, "
                f"and full 3D trajectories (`qualisys`: {con.sql('SELECT count(*) FROM qualisys').fetchall()[0][0]:,}, "
                f"`mediapipe`: {con.sql('SELECT count(*) FROM mediapipe').fetchall()[0][0]:,}, "
                f"`rtmpose`: {con.sql('SELECT count(*) FROM rtmpose').fetchall()[0][0]:,}, "
                f"`vitpose`: {con.sql('SELECT count(*) FROM vitpose').fetchall()[0][0]:,})."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT * FROM trials").pl(),
        ]
    )
    return com, epochs, mediapipe, parse_checks, qualisys, rtmpose, subjects, trials, vitpose


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(
    KEY,
    SAMPLING_RATE_HZ,
    SUBJECT_KEY,
    TIME,
    TRACKERS,
    com,
    con,
    epochs,
    mediapipe,
    parse_checks,
    qualisys,
    rtmpose,
    sources,
    subjects,
    trials,
    vitpose,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    _epochs_in_bounds = con.sql(
        """
        SELECT count(*) FROM epochs e
        JOIN trials t USING (trial)
        WHERE e.start_frame < 0 OR e.end_frame > t.n_frames OR e.end_frame <= e.start_frame
        """
    ).fetchall()[0][0]
    _tracker_null_or_nonfinite = {}
    for _tr in TRACKERS:
        _tracker_null_or_nonfinite[_tr] = con.sql(
            f"""
            SELECT count(*) FROM {_tr}
            WHERE trial IS NULL OR frame IS NULL OR time IS NULL OR trajectory IS NULL
               OR keypoint IS NULL OR model IS NULL
               OR x IS NULL OR y IS NULL OR z IS NULL
               OR NOT isfinite(x) OR NOT isfinite(y) OR NOT isfinite(z)
            """
        ).fetchall()[0][0]

    _com_key_view = "(SELECT trial || '__' || tracker AS series_key, time, x, y, z FROM com)"
    data_checks = (
        parse_checks
        + [
            ihds.Check.equal("all mCTSIB epochs fall within trial frame bounds", 0, _epochs_in_bounds),
            *[
                ihds.Check.equal(f"{tr}: null or non-finite values", 0, cnt)
                for tr, cnt in _tracker_null_or_nonfinite.items()
            ],
        ]
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, epochs)
        + ihds.check_column_names(con, com)
        + ihds.check_column_names(con, qualisys)
        + ihds.check_column_names(con, mediapipe)
        + ihds.check_column_names(con, rtmpose)
        + ihds.check_column_names(con, vitpose)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, epochs, KEY, label="epochs")
        + ihds.check_keys(con, trials, com, KEY, label="com")
        + ihds.check_keys(con, trials, qualisys, KEY, label="qualisys")
        + ihds.check_keys(con, trials, mediapipe, KEY, label="mediapipe")
        + ihds.check_keys(con, trials, rtmpose, KEY, label="rtmpose")
        + ihds.check_keys(con, trials, vitpose, KEY, label="vitpose")
        + ihds.check_signals(
            con,
            _com_key_view,
            key="series_key",
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            start_time=0.0,
            tolerance=1e-9,
            label="com (12 trials x 4 trackers)",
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
    EPOCH_COLUMN_SPECS,
    KEY,
    REFERENCES,
    SAMPLING_RATE_HZ,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TRACKER_COLUMN_SPECS,
    TRIAL_COLUMN_SPECS,
    com,
    con,
    data_checks,
    epochs,
    inv,
    inventory_checks,
    mediapipe,
    out_dir,
    qualisys,
    rtmpose,
    sources,
    subjects,
    trials,
    vitpose,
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
        "ihds_balance notebooks/cherian26_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _epoch_cols = ihds.column_dictionary(con, epochs, EPOCH_COLUMN_SPECS)
    _com_cols = ihds.column_dictionary(con, com, COM_COLUMN_SPECS)
    _q_cols = ihds.column_dictionary(con, qualisys, TRACKER_COLUMN_SPECS)
    _mp_cols = ihds.column_dictionary(con, mediapipe, TRACKER_COLUMN_SPECS)
    _rtm_cols = ihds.column_dictionary(con, rtmpose, TRACKER_COLUMN_SPECS)
    _vit_cols = ihds.column_dictionary(con, vitpose, TRACKER_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "scope_subsetting",
            "description": (
                "Extracted only standing-balance trials (task-balance_trial-01 and task-balance_trial-02, "
                "12 trials total); excluded treadmill gait trials (task-treadmill_trial-01/02) under the "
                "quiet-standing study scope."
            ),
        },
        {
            "kind": "modality_table_split",
            "description": (
                "Stored each tracking system (qualisys, mediapipe, rtmpose, vitpose) in its own Parquet "
                "table and additionally collected total_body_center_of_mass across all four trackers into "
                "com.parquet for lightweight sway analysis."
            ),
        },
        {
            "kind": "added_epoch_and_time_metadata",
            "description": (
                "Added explicit time = frame / 30.0 (s) column and epochs.parquet (48 mCTSIB quiet-standing "
                "half-open [start_frame, end_frame) windows of 1,600 frames each, transcribed from "
                "github.com/freemocap/validation commit 39207e112a9fb79ee71e15f061bd98b6ac4cbdce)."
            ),
        },
        {
            "kind": "dropped_all_null_column",
            "description": (
                "Omitted source reprojection_error column from aligned 3D tracker tables after verifying "
                "0 non-null values across all 48 source balance Parquet files."
            ),
        },
        {
            "kind": "excluded_files",
            "description": "Excluded Zenodo checksum manifest from data tables (verified against sources).",
            "files": dict(inv.ignored),
        },
    ]

    with ihds.ReleaseStaging(out_dir) as _staging:
        _sd = _staging.stage_dir
        written = {
            "subjects": ihds.write_parquet(
                con, subjects, _sd / "subjects.parquet", order_by=[SUBJECT_KEY], metadata=_metadata
            ),
            "trials": ihds.write_parquet(
                con, trials, _sd / "trials.parquet", order_by=[SUBJECT_KEY, "trial_number"], metadata=_metadata
            ),
            "epochs": ihds.write_parquet(
                con, epochs, _sd / "epochs.parquet", order_by=[KEY, "start_frame"], metadata=_metadata
            ),
            "com": ihds.write_parquet(
                con, com, _sd / "com.parquet", order_by=[KEY, "tracker", "frame"], metadata=_metadata
            ),
            "qualisys": ihds.write_parquet(
                con, qualisys, _sd / "qualisys.parquet", order_by=[KEY, "trajectory", "keypoint", "frame"], metadata=_metadata
            ),
            "mediapipe": ihds.write_parquet(
                con, mediapipe, _sd / "mediapipe.parquet", order_by=[KEY, "trajectory", "keypoint", "frame"], metadata=_metadata
            ),
            "rtmpose": ihds.write_parquet(
                con, rtmpose, _sd / "rtmpose.parquet", order_by=[KEY, "trajectory", "keypoint", "frame"], metadata=_metadata
            ),
            "vitpose": ihds.write_parquet(
                con, vitpose, _sd / "vitpose.parquet", order_by=[KEY, "trajectory", "keypoint", "frame"], metadata=_metadata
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
            producer="ihds_balance notebooks/cherian26_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant index (6 participants, sub-001..sub-006).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Continuous standing-balance trial index (12 trials at 30 Hz).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "epochs": {
                    "description": "mCTSIB quiet-standing condition half-open [start_frame, end_frame) windows (48 epochs: 12 trials x 4 vision x surface conditions, 1,600 frames each).",
                    "primary_key": [KEY, "condition"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _epoch_cols,
                },
                "com": {
                    "description": f"Total-body 3D center of mass (mm) at {SAMPLING_RATE_HZ} Hz across all four tracking systems; join with epochs.parquet (frame >= start_frame AND frame < end_frame) to isolate quiet-standing mCTSIB windows.",
                    "primary_key": [KEY, "tracker", "frame"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _com_cols,
                },
                "qualisys": {
                    "description": f"Qualisys optical reference 3D joint-centre and segment-CoM trajectories (mm) at {SAMPLING_RATE_HZ} Hz.",
                    "primary_key": [KEY, "frame", "trajectory", "keypoint"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _q_cols,
                },
                "mediapipe": {
                    "description": f"FreeMoCap MediaPipe aligned 3D trajectories (mm) at {SAMPLING_RATE_HZ} Hz.",
                    "primary_key": [KEY, "frame", "trajectory", "keypoint"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _mp_cols,
                },
                "rtmpose": {
                    "description": f"FreeMoCap RTMPose aligned 3D trajectories (mm) at {SAMPLING_RATE_HZ} Hz.",
                    "primary_key": [KEY, "frame", "trajectory", "keypoint"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _rtm_cols,
                },
                "vitpose": {
                    "description": f"FreeMoCap ViTPose aligned 3D trajectories (mm) at {SAMPLING_RATE_HZ} Hz.",
                    "primary_key": [KEY, "frame", "trajectory", "keypoint"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _vit_cols,
                },
                "sources": {
                    "description": "Inventory of all 6 Zenodo participant zip archives (verified against SHA256SUMS.txt) and README.md (hashed directly).",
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
            mo.md("**Documented modifications from source**"),
            mo.ui.table(
                [{"kind": m["kind"], "description": m["description"]} for m in modifications],
                selection=None,
            ),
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
        -- Mean 3D CoM sway SD (mm) during each mCTSIB condition by tracker
        SELECT e.condition,
               c.tracker,
               count(DISTINCT e.trial) AS trials,
               round(avg(s.sd_ml), 2) AS mean_sd_ml_mm,
               round(avg(s.sd_ap), 2) AS mean_sd_ap_mm
        FROM epochs AS e
        JOIN (
            SELECT e2.trial, e2.condition, c2.tracker,
                   stddev_samp(c2.x) AS sd_ml,
                   stddev_samp(c2.y) AS sd_ap
            FROM epochs AS e2
            JOIN com AS c2
              ON c2.trial = e2.trial
             AND c2.frame >= e2.start_frame
             AND c2.frame < e2.end_frame
            GROUP BY e2.trial, e2.condition, c2.tracker
        ) AS s USING (trial, condition)
        JOIN (SELECT DISTINCT tracker FROM com) AS c ON c.tracker = s.tracker
        GROUP BY e.condition, c.tracker
        ORDER BY e.condition, c.tracker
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
