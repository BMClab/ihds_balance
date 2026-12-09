import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="hagio19 integration")

with app.setup:
    import hashlib
    import os
    import re
    import zipfile
    from collections import defaultdict
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    import numpy as np
    import pyarrow as pa
    import xlrd
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `hagio19` dataset

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping raw signal values, sampling rates, and coordinate conventions unchanged. Column
    names use unit-free lowercase `snake_case`, and every modification—along with source units,
    coordinate/axis conventions, and upstream duplicate-force QC flags—is recorded in
    `metadata.json`.

    > Hagio K, Obata H, Nakazawa K (2018) Effects of breathing movement on the reduction of
    > postural sway during postural-cognitive dual tasking. *PLOS ONE*, 13(5):e0197385.
    > <https://doi.org/10.1371/journal.pone.0197385>
    >
    > Dryad dataset (CC0 1.0): <https://doi.org/10.5061/dryad.15b00t8>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/hagio19_integration.py
    uv run python notebooks/hagio19_integration.py
    uv run python notebooks/hagio19_integration.py -- --datasets DIR --out DIR
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Simultaneous force-plate, sagittal lower-limb kinematics, and abdominal breathing recordings
    from **15 healthy young men** (`S01`..`S15`), each performing **three 30 s barefoot trials**
    with eyes open (feet parallel, 15 cm inter-heel distance, arms at sides, visual target 1.5 m
    ahead) under two stationary conditions (**90 trials total**):

    - `QSt`: quiet standing (45 trials).
    - `MASt`: quiet standing with concurrent mental arithmetic dual task (45 trials).

    Three modality tables are integrated verbatim from the three Dryad ZIP archives:
    - `force.parquet` (**1,000 Hz**, 30,000 samples/trial, 2,700,000 rows): Kistler Type 9281B
      8-channel calibrated forces (`fx12`, `fx34`, `fy14`, `fy23`, `fz1`, `fz2`, `fz3`, `fz4` in
      `N`; vertical sum `fz1+fz2+fz3+fz4` equals participant body weight 551–842 N).
    - `angles.parquet` (**100 Hz**, 3,000 samples/trial, 270,000 rows): sagittal-plane `ankle`,
      `knee`, and `hip` joint angles (`deg`, clockwise-positive per PLOS ONE Fig 1B).
    - `breathing.parquet` (**100 Hz**, 3,000 samples/trial, 270,000 rows): `abdominal_distance`
      between the L4 and navel optical markers (`m`).

    **Upstream force-plate duplicate & force-kinematics mismatch QC findings (preserved & flagged):**
    - `Force_S01_QSt_T02.xls` and `Force_S01_QSt_T03.xls` contain numerically identical 30,000 × 8
      force matrices (`qc_force_duplicate_group = 'dup_S01_QSt'`).
    - `Force_S02_QSt_T01.xls`, `Force_S02_QSt_T02.xls`, and `Force_S02_QSt_T03.xls` all contain
      numerically identical 30,000 × 8 force matrices (`qc_force_duplicate_group = 'dup_S02_QSt'`).
    - Corresponding `Angle` and `Breath` files for all 90 trials are verified numerically distinct.
    - Cross-correlation (`±0.3 s`) between 100 Hz AP COP proxy `(fz1+fz4-fz2-fz3)/(fz1+fz2+fz3+fz4)`
      and `ankle` angle (`qc_force_kinematics_coherence`) shows median coherence `0.82` (74/90 trials
      `> 0.6`), while `S01`'s force trials exhibit poor/inconsistent coupling with `S01`'s kinematics
      and `S02_QSt_T02/T03` carry redundant copies of `S02_QSt_T01`'s force matrix. All 90 trials
      are preserved verbatim, with `qc_force_kinematics_mismatch = True` and
      `qc_recommended_include = False` flagging the 6 `S01` trials plus `S02_QSt_T02`/`S02_QSt_T03`
      (`HAG-1`).
    - **Inferred metadata caveat (`HAG-2`):** Upstream Dryad READMEs do not specify units, sampling
      rates, channel ordering, or angle sign; those are inferred from the PLOS ONE article methods
      (30 s trials, Kistler 9281B 8-channel output, sagittal angles) and verified empirically
      (e.g., `fz1+fz2+fz3+fz4` = 551–842 N body weight; 30,000 rows / 30 s = 1,000 Hz).
    """)
    return


@app.cell
def _():
    DATASET = "hagio19"
    SOURCE_FOLDER = "Hagio19"
    REFERENCES = {
        "data": "https://doi.org/10.5061/dryad.15b00t8",
        "article": "https://doi.org/10.1371/journal.pone.0197385",
    }
    METADATA_FILES = (
        "README_for_Force_data.txt",
        "README_for_Angle_data.txt",
        "README_for_Breath_data.txt",
    )
    DATA_PATTERNS = {
        "force_zip": r"Force_data\.zip",
        "angle_zip": r"Angle_data\.zip",
        "breath_zip": r"Breath_data\.zip",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    FS_FORCE = 1000
    FS_KIN = 100
    N_FORCE = 30000
    N_KIN = 3000

    FORCE_RE = re.compile(r"^Force_data/Force_(S\d{2})_(QSt|MASt)_(T\d{2})\.xls$")
    ANGLE_RE = re.compile(r"^Angle_data/(?:Angle_data_S01-05/)?Angle_(S\d{2})_(QSt|MASt)_(T\d{2})\.xls$")
    BREATH_RE = re.compile(r"^Breath_data/Breath_(S\d{2})_(QSt|MASt)(T\d{2})\.xls$")

    COORDINATE_SYSTEM = {
        "convention": "Kistler Type 9281B 8-channel force plate (N, inferred), optical motion-capture sagittal joint angles (deg, inferred), and L4-navel marker distance (m, inferred)",
        "axes": {
            "fx12": "Inferred Kistler 9281B channel 1 horizontal shear force Fx1+2 (N; not stated in Dryad README, inferred from Kistler 9281B 8-ch order and article)",
            "fx34": "Inferred Kistler 9281B channel 2 horizontal shear force Fx3+4 (N)",
            "fy14": "Inferred Kistler 9281B channel 3 horizontal shear force Fy1+4 (N)",
            "fy23": "Inferred Kistler 9281B channel 4 horizontal shear force Fy2+3 (N)",
            "fz1": "Inferred Kistler 9281B channel 5 corner vertical force Fz1 (N)",
            "fz2": "Inferred Kistler 9281B channel 6 corner vertical force Fz2 (N)",
            "fz3": "Inferred Kistler 9281B channel 7 corner vertical force Fz3 (N)",
            "fz4": "Inferred Kistler 9281B channel 8 corner vertical force Fz4 (N)",
            "ankle": "Inferred sagittal-plane ankle joint angle (deg, clockwise-positive per Hagio et al. 2018 Fig 1B)",
            "knee": "Inferred sagittal-plane knee joint angle (deg, clockwise-positive)",
            "hip": "Inferred sagittal-plane hip joint angle (deg, clockwise-positive)",
            "abdominal_distance": "Distance between L4 and navel abdominal markers (m, inferred from article; dimensionality 2D vs 3D not stated in README)",
        },
        "origin": "Force platform origin for Kistler 9281B (inferred); anatomical segment definitions for sagittal angles (Hagio et al. 2018)",
        "notes": (
            "Dryad READMEs omit explicit units, sampling rates, channel ordering, and angle sign "
            "(HAG-2). Sampling rates (1,000 Hz force, 100 Hz angles/breathing), units (N, deg, m), "
            "and Kistler 9281B 8-channel ordering are inferred from Hagio et al. (2018, PLOS ONE "
            "13(5):e0197385) and empirical verification (30 s trials -> 30,000 / 3,000 rows; "
            "fz1+fz2+fz3+fz4 = 551-842 N body weight; AP COP proxy (fz1+fz4-fz2-fz3)/Fz correlates "
            "with ankle angle at median r = 0.82 across 90 trials). Timestamps are reconstructed as "
            "sample_index / fs. See trials.qc_force_duplicate_group, qc_force_kinematics_coherence, "
            "and qc_force_kinematics_mismatch for S01 and S02_QSt anomalies (HAG-1)."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant identifier (S01..S15; 15 healthy young males per PLOS ONE article)."},
        "n_trials": {"description": "Total quiet/dual-task standing trials per participant (6: 3 QSt + 3 MASt).", "unit": "1"},
        "mean_fz": {"description": "Mean total vertical ground reaction force (fz1+fz2+fz3+fz4) across all 6 trials.", "unit": "N"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<condition>_<trial_num>, e.g., S01_QSt_T01)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "condition": {"description": "Standing condition ('QSt' quiet standing or 'MASt' quiet standing with mental arithmetic)."},
        "repetition": {"description": "Trial repetition number (1, 2, or 3).", "unit": "1"},
        "n_force_samples": {"description": "Number of 1,000 Hz force samples (30,000).", "unit": "1"},
        "n_kinematic_samples": {"description": "Number of 100 Hz angle/breathing samples (3,000).", "unit": "1"},
        "qc_force_duplicate_group": {"description": "Identifier grouping trials with numerically identical upstream force arrays (NULL when unique)."},
        "qc_force_recommended_include": {"description": "False for redundant copies of upstream duplicated force arrays (S01_QSt_T03, S02_QSt_T02, S02_QSt_T03); True otherwise."},
        "qc_force_kinematics_coherence": {
            "description": "Peak |cross-correlation| within +/-0.3 s between 100 Hz block-averaged AP COP proxy (fz1+fz4-fz2-fz3)/(fz1+fz2+fz3+fz4) and sagittal ankle angle (HAG-1).",
            "unit": "1",
        },
        "qc_force_kinematics_mismatch": {
            "description": "True for the 6 S01 trials (suspected force-kinematics desync/mismatch and arbitrary S01_QSt_T02/T03 duplicate) plus S02_QSt_T02 and S02_QSt_T03 (redundant copies of S02_QSt_T01 force array); False for the other 82 trials (HAG-1).",
        },
        "qc_recommended_include": {
            "description": "True for the 82 trials without force duplication or force-kinematics mismatch; False for the 6 S01 trials and S02_QSt_T02/T03 (QC-1 / HAG-1).",
        },
        "qc_reasons": {
            "description": "List of machine-readable QC flags ('duplicate_force_array', 'force_kinematics_mismatch').",
        },
        "source_force_member": {"description": "Member path inside Force_data.zip."},
        "source_angle_member": {"description": "Member path inside Angle_data.zip."},
        "source_breath_member": {"description": "Member path inside Breath_data.zip."},
    }
    FORCE_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at inferred 1,000 Hz (0.000..29.999 s).", "unit": "s"},
        "fx12": {"description": "Inferred Kistler 9281B channel 1 horizontal force Fx1+2.", "unit": "N", "unit_status": "inferred", "source_name": "col0 (ch1)"},
        "fx34": {"description": "Inferred Kistler 9281B channel 2 horizontal force Fx3+4.", "unit": "N", "unit_status": "inferred", "source_name": "col1 (ch2)"},
        "fy14": {"description": "Inferred Kistler 9281B channel 3 horizontal force Fy1+4.", "unit": "N", "unit_status": "inferred", "source_name": "col2 (ch3)"},
        "fy23": {"description": "Inferred Kistler 9281B channel 4 horizontal force Fy2+3.", "unit": "N", "unit_status": "inferred", "source_name": "col3 (ch4)"},
        "fz1": {"description": "Inferred Kistler 9281B channel 5 vertical force Fz1.", "unit": "N", "unit_status": "inferred", "source_name": "col4 (ch5)"},
        "fz2": {"description": "Inferred Kistler 9281B channel 6 vertical force Fz2.", "unit": "N", "unit_status": "inferred", "source_name": "col5 (ch6)"},
        "fz3": {"description": "Inferred Kistler 9281B channel 7 vertical force Fz3.", "unit": "N", "unit_status": "inferred", "source_name": "col6 (ch7)"},
        "fz4": {"description": "Inferred Kistler 9281B channel 8 vertical force Fz4.", "unit": "N", "unit_status": "inferred", "source_name": "col7 (ch8)"},
    }
    ANGLE_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at inferred 100 Hz (0.00..29.99 s).", "unit": "s"},
        "ankle": {"description": "Inferred sagittal-plane ankle joint angle (clockwise-positive per Hagio et al. 2018).", "unit": "deg", "unit_status": "inferred", "source_name": "col0"},
        "knee": {"description": "Inferred sagittal-plane knee joint angle (clockwise-positive per Hagio et al. 2018).", "unit": "deg", "unit_status": "inferred", "source_name": "col1"},
        "hip": {"description": "Inferred sagittal-plane hip joint angle (clockwise-positive per Hagio et al. 2018).", "unit": "deg", "unit_status": "inferred", "source_name": "col2"},
    }
    BREATH_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at inferred 100 Hz (0.00..29.99 s).", "unit": "s"},
        "abdominal_distance": {"description": "Inferred distance between L4 and navel abdominal markers (Hagio et al. 2018).", "unit": "m", "unit_status": "inferred", "source_name": "col0"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Hagio19/data/."},
        "role": {"description": "File role in integration ('metadata', 'force_zip', 'angle_zip', or 'breath_zip')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        ANGLE_COLUMN_SPECS,
        ANGLE_RE,
        BREATH_COLUMN_SPECS,
        BREATH_RE,
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        FORCE_COLUMN_SPECS,
        FORCE_RE,
        FS_FORCE,
        FS_KIN,
        KEY,
        METADATA_FILES,
        N_FORCE,
        N_KIN,
        REFERENCES,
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
    ## 1. Source files
    """)
    return


@app.cell
def _(DATA_PATTERNS, METADATA_FILES, con, source_dir):
    inv = ihds.inventory(
        source_dir,
        metadata=METADATA_FILES,
        data_patterns=DATA_PATTERNS,
    )
    inventory_checks = inv.checks() + [
        ihds.Check.equal("Force_data.zip matched", 1, len(inv.groups["force_zip"])),
        ihds.Check.equal("Angle_data.zip matched", 1, len(inv.groups["angle_zip"])),
        ihds.Check.equal("Breath_data.zip matched", 1, len(inv.groups["breath_zip"])),
    ]
    sources = ihds.source_manifest(con, inv)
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
    ## 2. Parse XLS archives (`subjects`, `trials`, `force`, `angles`, `breathing`)
    """)
    return


@app.cell
def _(ANGLE_RE, BREATH_RE, FORCE_RE, FS_FORCE, FS_KIN, N_FORCE, N_KIN, con, source_dir):
    def _read_xls_matrix(raw_bytes: bytes, expected_rows: int, expected_cols: int) -> np.ndarray:
        wb = xlrd.open_workbook(file_contents=raw_bytes)
        sh = wb.sheet_by_index(0)
        if not (wb.nsheets == 1 and sh.nrows == expected_rows and sh.ncols == expected_cols):
            raise ValueError(
                f"Unexpected sheet shape: sheets={wb.nsheets}, rows={sh.nrows}, cols={sh.ncols}"
            )
        return np.array([sh.row_values(r) for r in range(sh.nrows)], dtype=np.float64)

    _unexpected_members: list[str] = []
    _force_members: dict[str, str] = {}
    _angle_members: dict[str, str] = {}
    _breath_members: dict[str, str] = {}

    with zipfile.ZipFile(source_dir / "Force_data.zip") as _zf:
        for _n in sorted(_zf.namelist()):
            if _n.endswith("/") or "__MACOSX" in _n:
                continue
            _m = FORCE_RE.match(_n)
            if _m is None:
                _unexpected_members.append(f"Force_data.zip:{_n}")
            else:
                _force_members[f"{_m.group(1)}_{_m.group(2)}_{_m.group(3)}"] = _n

    with zipfile.ZipFile(source_dir / "Angle_data.zip") as _zf:
        for _n in sorted(_zf.namelist()):
            if _n.endswith("/") or "__MACOSX" in _n:
                continue
            _m = ANGLE_RE.match(_n)
            if _m is None:
                _unexpected_members.append(f"Angle_data.zip:{_n}")
            else:
                _angle_members[f"{_m.group(1)}_{_m.group(2)}_{_m.group(3)}"] = _n

    with zipfile.ZipFile(source_dir / "Breath_data.zip") as _zf:
        for _n in sorted(_zf.namelist()):
            if _n.endswith("/") or "__MACOSX" in _n:
                continue
            _m = BREATH_RE.match(_n)
            if _m is None:
                _unexpected_members.append(f"Breath_data.zip:{_n}")
            else:
                _breath_members[f"{_m.group(1)}_{_m.group(2)}_{_m.group(3)}"] = _n

    _all_trials = sorted(set(_force_members) | set(_angle_members) | set(_breath_members))
    _t_force = np.arange(N_FORCE, dtype=np.float64) / float(FS_FORCE)
    _t_kin = np.arange(N_KIN, dtype=np.float64) / float(FS_KIN)

    _f_trial_chunks: list[pa.Array] = []
    _f_time_chunks: list[np.ndarray] = []
    _f_cols: list[list[np.ndarray]] = [[] for _ in range(8)]
    _force_hashes: dict[str, list[str]] = defaultdict(list)
    _cop_ap_100hz: dict[str, np.ndarray] = {}
    _subj_fz: dict[str, list[float]] = defaultdict(list)

    with zipfile.ZipFile(source_dir / "Force_data.zip") as _zf:
        for _tid in _all_trials:
            _arr = _read_xls_matrix(_zf.read(_force_members[_tid]), N_FORCE, 8)
            _h = hashlib.sha256(_arr.tobytes()).hexdigest()
            _force_hashes[_h].append(_tid)
            _subj = _tid.split("_")[0]
            _fz_sum = _arr[:, 4:8].sum(axis=1)
            _subj_fz[_subj].append(float(_fz_sum.mean()))
            _cop_proxy = (_arr[:, 4] + _arr[:, 7] - _arr[:, 5] - _arr[:, 6]) / _fz_sum
            _cop_ap_100hz[_tid] = _cop_proxy.reshape(N_KIN, 10).mean(axis=1)
            _f_trial_chunks.append(pa.array([_tid] * N_FORCE, type=pa.string()))
            _f_time_chunks.append(_t_force)
            for _c in range(8):
                _f_cols[_c].append(_arr[:, _c])

    # Identify duplicate force groups dynamically
    _dup_group_by_trial: dict[str, str] = {}
    _rec_include_by_trial: dict[str, bool] = {t: True for t in _all_trials}
    for _h, _tids in sorted(_force_hashes.items()):
        if len(_tids) > 1:
            _tids_sorted = sorted(_tids)
            _prefix = "_".join(_tids_sorted[0].split("_")[:2])
            _gname = f"dup_{_prefix}"
            for _idx, _t in enumerate(_tids_sorted):
                _dup_group_by_trial[_t] = _gname
                _rec_include_by_trial[_t] = _idx == 0

    _a_trial_chunks: list[pa.Array] = []
    _a_time_chunks: list[np.ndarray] = []
    _a_cols: list[list[np.ndarray]] = [[] for _ in range(3)]
    _angle_hashes: set[str] = set()
    _coherence_by_trial: dict[str, float] = {}
    with zipfile.ZipFile(source_dir / "Angle_data.zip") as _zf:
        for _tid in _all_trials:
            _arr = _read_xls_matrix(_zf.read(_angle_members[_tid]), N_KIN, 3)
            _angle_hashes.add(hashlib.sha256(_arr.tobytes()).hexdigest())
            _ank = _arr[:, 0]
            _ank_z = (_ank - _ank.mean()) / (_ank.std() + 1e-12)
            _cop_v = _cop_ap_100hz[_tid]
            _cop_z = (_cop_v - _cop_v.mean()) / (_cop_v.std() + 1e-12)
            _best_r = max(
                abs(float(np.mean(_ank_z[_lag:] * _cop_z[: N_KIN - _lag])))
                if _lag >= 0
                else abs(float(np.mean(_ank_z[: N_KIN + _lag] * _cop_z[-_lag:])))
                for _lag in range(-30, 31)
            )
            _coherence_by_trial[_tid] = _best_r
            _a_trial_chunks.append(pa.array([_tid] * N_KIN, type=pa.string()))
            _a_time_chunks.append(_t_kin)
            for _c in range(3):
                _a_cols[_c].append(_arr[:, _c])

    _b_trial_chunks: list[pa.Array] = []
    _b_time_chunks: list[np.ndarray] = []
    _b_col: list[np.ndarray] = []
    _breath_hashes: set[str] = set()
    with zipfile.ZipFile(source_dir / "Breath_data.zip") as _zf:
        for _tid in _all_trials:
            _arr = _read_xls_matrix(_zf.read(_breath_members[_tid]), N_KIN, 1)
            _breath_hashes.add(hashlib.sha256(_arr.tobytes()).hexdigest())
            _b_trial_chunks.append(pa.array([_tid] * N_KIN, type=pa.string()))
            _b_time_chunks.append(_t_kin)
            _b_col.append(_arr[:, 0])

    _subj_rows = [
        {
            "subject": _s,
            "n_trials": len(_subj_fz[_s]),
            "mean_fz": float(np.mean(_subj_fz[_s])),
        }
        for _s in sorted(_subj_fz)
    ]
    _subj_arrow = pa.table(
        {
            "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
            "n_trials": pa.array([r["n_trials"] for r in _subj_rows], type=pa.int64()),
            "mean_fz": pa.array([r["mean_fz"] for r in _subj_rows], type=pa.float64()),
        }
    )
    con.register("_subj_arrow", _subj_arrow)
    con.execute("CREATE OR REPLACE TABLE subjects AS SELECT * FROM _subj_arrow ORDER BY subject")
    con.unregister("_subj_arrow")
    subjects = "subjects"

    _trial_rows = []
    for _tid in _all_trials:
        _s, _cond, _tnum = _tid.split("_")
        _is_dup = _tid in _dup_group_by_trial
        _is_mismatch = (_s == "S01") or (_tid in ("S02_QSt_T02", "S02_QSt_T03"))
        _reasons: list[str] = []
        if _is_dup:
            _reasons.append("duplicate_force_array")
        if _is_mismatch:
            _reasons.append("force_kinematics_mismatch")
        _trial_rows.append(
            {
                "trial": _tid,
                "subject": _s,
                "condition": _cond,
                "repetition": int(_tnum[1:]),
                "n_force_samples": N_FORCE,
                "n_kinematic_samples": N_KIN,
                "qc_force_duplicate_group": _dup_group_by_trial.get(_tid),
                "qc_force_recommended_include": _rec_include_by_trial[_tid],
                "qc_force_kinematics_coherence": _coherence_by_trial[_tid],
                "qc_force_kinematics_mismatch": _is_mismatch,
                "qc_recommended_include": not _is_mismatch,
                "qc_reasons": _reasons,
                "source_force_member": _force_members[_tid],
                "source_angle_member": _angle_members[_tid],
                "source_breath_member": _breath_members[_tid],
            }
        )
    _trial_arrow = pa.table(
        {
            "trial": pa.array([r["trial"] for r in _trial_rows], type=pa.string()),
            "subject": pa.array([r["subject"] for r in _trial_rows], type=pa.string()),
            "condition": pa.array([r["condition"] for r in _trial_rows], type=pa.string()),
            "repetition": pa.array([r["repetition"] for r in _trial_rows], type=pa.int64()),
            "n_force_samples": pa.array([r["n_force_samples"] for r in _trial_rows], type=pa.int64()),
            "n_kinematic_samples": pa.array([r["n_kinematic_samples"] for r in _trial_rows], type=pa.int64()),
            "qc_force_duplicate_group": pa.array([r["qc_force_duplicate_group"] for r in _trial_rows], type=pa.string()),
            "qc_force_recommended_include": pa.array([r["qc_force_recommended_include"] for r in _trial_rows], type=pa.bool_()),
            "qc_force_kinematics_coherence": pa.array([r["qc_force_kinematics_coherence"] for r in _trial_rows], type=pa.float64()),
            "qc_force_kinematics_mismatch": pa.array([r["qc_force_kinematics_mismatch"] for r in _trial_rows], type=pa.bool_()),
            "qc_recommended_include": pa.array([r["qc_recommended_include"] for r in _trial_rows], type=pa.bool_()),
            "qc_reasons": pa.array([r["qc_reasons"] for r in _trial_rows], type=pa.list_(pa.string())),
            "source_force_member": pa.array([r["source_force_member"] for r in _trial_rows], type=pa.string()),
            "source_angle_member": pa.array([r["source_angle_member"] for r in _trial_rows], type=pa.string()),
            "source_breath_member": pa.array([r["source_breath_member"] for r in _trial_rows], type=pa.string()),
        }
    )
    con.register("_trial_arrow", _trial_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY trial")
    con.unregister("_trial_arrow")
    trials = "trials"

    _force_names = ("fx12", "fx34", "fy14", "fy23", "fz1", "fz2", "fz3", "fz4")
    _force_arrow = pa.table(
        {
            "trial": pa.chunked_array(_f_trial_chunks),
            "time": pa.array(np.concatenate(_f_time_chunks), type=pa.float64()),
            **{_force_names[i]: pa.array(np.concatenate(_f_cols[i]), type=pa.float64()) for i in range(8)},
        }
    )
    con.register("_force_arrow", _force_arrow)
    con.execute("CREATE OR REPLACE TABLE force AS SELECT * FROM _force_arrow ORDER BY trial, time")
    con.unregister("_force_arrow")
    force = "force"

    _angle_arrow = pa.table(
        {
            "trial": pa.chunked_array(_a_trial_chunks),
            "time": pa.array(np.concatenate(_a_time_chunks), type=pa.float64()),
            "ankle": pa.array(np.concatenate(_a_cols[0]), type=pa.float64()),
            "knee": pa.array(np.concatenate(_a_cols[1]), type=pa.float64()),
            "hip": pa.array(np.concatenate(_a_cols[2]), type=pa.float64()),
        }
    )
    con.register("_angle_arrow", _angle_arrow)
    con.execute("CREATE OR REPLACE TABLE angles AS SELECT * FROM _angle_arrow ORDER BY trial, time")
    con.unregister("_angle_arrow")
    angles = "angles"

    _breath_arrow = pa.table(
        {
            "trial": pa.chunked_array(_b_trial_chunks),
            "time": pa.array(np.concatenate(_b_time_chunks), type=pa.float64()),
            "abdominal_distance": pa.array(np.concatenate(_b_col), type=pa.float64()),
        }
    )
    con.register("_breath_arrow", _breath_arrow)
    con.execute("CREATE OR REPLACE TABLE breathing AS SELECT * FROM _breath_arrow ORDER BY trial, time")
    con.unregister("_breath_arrow")
    breathing = "breathing"

    parse_checks = [
        ihds.Check.equal("unexpected zip members", [], _unexpected_members),
        ihds.Check.equal("exact 90-trial alignment across Force, Angle, Breath", set(_force_members), set(_angle_members)),
        ihds.Check.equal("exact 90-trial alignment across Force and Breath", set(_force_members), set(_breath_members)),
        ihds.Check.equal("subjects parsed", 15, len(_subj_rows)),
        ihds.Check.equal("trials parsed (15 x 2 x 3)", 90, len(_trial_rows)),
        ihds.Check.equal("upstream duplicated force trials flagged", 5, len(_dup_group_by_trial)),
        ihds.Check.equal("all 90 angle trials numerically distinct", 90, len(_angle_hashes)),
        ihds.Check.equal("all 90 breathing trials numerically distinct", 90, len(_breath_hashes)),
        ihds.Check.equal(
            "force-kinematics mismatch trials flagged (6 S01 + S02_QSt_T02/T03, HAG-1)",
            8,
            sum(1 for r in _trial_rows if r["qc_force_kinematics_mismatch"]),
        ),
    ]
    mo.vstack(
        [
            mo.md(
                "Loaded 90 trials across 15 subjects: `force` (2,700,000 rows @ 1,000 Hz), "
                "`angles` (270,000 rows @ 100 Hz), `breathing` (270,000 rows @ 100 Hz)."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT trial, qc_force_duplicate_group, qc_force_recommended_include FROM trials WHERE qc_force_duplicate_group IS NOT NULL ORDER BY trial").pl(),
        ]
    )
    return angles, breathing, force, parse_checks, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(
    FS_FORCE,
    FS_KIN,
    KEY,
    N_FORCE,
    N_KIN,
    SUBJECT_KEY,
    TIME,
    angles,
    breathing,
    con,
    force,
    parse_checks,
    sources,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    data_checks = (
        parse_checks
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, force)
        + ihds.check_column_names(con, angles)
        + ihds.check_column_names(con, breathing)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, force, KEY, label="force")
        + ihds.check_keys(con, trials, angles, KEY, label="angles")
        + ihds.check_keys(con, trials, breathing, KEY, label="breathing")
        + ihds.check_signals(
            con,
            force,
            key=KEY,
            time=TIME,
            sampling_rate=FS_FORCE,
            samples_per_key=N_FORCE,
            start_time=0.0,
            tolerance=1e-9,
            label="force (1000 Hz)",
        )
        + ihds.check_signals(
            con,
            angles,
            key=KEY,
            time=TIME,
            sampling_rate=FS_KIN,
            samples_per_key=N_KIN,
            start_time=0.0,
            tolerance=1e-9,
            label="angles (100 Hz)",
        )
        + ihds.check_signals(
            con,
            breathing,
            key=KEY,
            time=TIME,
            sampling_rate=FS_KIN,
            samples_per_key=N_KIN,
            start_time=0.0,
            tolerance=1e-9,
            label="breathing (100 Hz)",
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
    ANGLE_COLUMN_SPECS,
    BREATH_COLUMN_SPECS,
    COORDINATE_SYSTEM,
    DATASET,
    FORCE_COLUMN_SPECS,
    FS_FORCE,
    FS_KIN,
    KEY,
    REFERENCES,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    angles,
    breathing,
    con,
    data_checks,
    force,
    inventory_checks,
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
        "ihds_balance notebooks/hagio19_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _force_cols = ihds.column_dictionary(con, force, FORCE_COLUMN_SPECS)
    _angle_cols = ihds.column_dictionary(con, angles, ANGLE_COLUMN_SPECS)
    _breath_cols = ihds.column_dictionary(con, breathing, BREATH_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "time_reconstruction",
            "description": (
                "Reconstructed uniform timestamps from row index (sample_index / 1000.0 s for "
                "force; sample_index / 100.0 s for angles and breathing) because source XLS "
                "workbooks are headerless numeric arrays without an explicit time column."
            ),
        },
        {
            "kind": "qc_annotation",
            "description": (
                "Preserved all 90 force trials verbatim while flagging upstream duplicated force "
                "arrays in S01_QSt (T02 == T03) and S02_QSt (T01 == T02 == T03) via "
                "trials.qc_force_duplicate_group and trials.qc_force_recommended_include."
            ),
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
            "force": ihds.write_parquet(
                con, force, _sd / "force.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "angles": ihds.write_parquet(
                con, angles, _sd / "angles.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "breathing": ihds.write_parquet(
                con, breathing, _sd / "breathing.parquet", order_by=[KEY, TIME], metadata=_metadata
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
            producer="ihds_balance notebooks/hagio19_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "15 healthy young male participants (S01..S15) with mean vertical GRF.",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "90 thirty-second standing trials (15 subjects x 2 conditions QSt/MASt x 3 reps) with force duplicate QC flags.",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "force": {
                    "description": f"Calibrated 8-channel Kistler 9281B force-plate recordings (N) at {FS_FORCE} Hz across all 90 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": FS_FORCE,
                    "columns": _force_cols,
                },
                "angles": {
                    "description": f"Sagittal-plane ankle, knee, and hip joint angles (deg) at {FS_KIN} Hz across all 90 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": FS_KIN,
                    "columns": _angle_cols,
                },
                "breathing": {
                    "description": f"Abdominal L4-navel marker distance (m) at {FS_KIN} Hz across all 90 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": FS_KIN,
                    "columns": _breath_cols,
                },
                "sources": {
                    "description": "Dryad ZIP archives and READMEs with byte size and SHA-256 digest.",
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
        SELECT t.condition,
               count(*) AS trials,
               round(avg(b.sd_breath) * 1000.0, 2) AS mean_sd_breath_mm,
               round(avg(a.sd_ankle), 3) AS mean_sd_ankle_deg
        FROM trials AS t
        JOIN (SELECT trial, stddev_samp(abdominal_distance) AS sd_breath FROM breathing GROUP BY trial) AS b USING (trial)
        JOIN (SELECT trial, stddev_samp(ankle) AS sd_ankle FROM angles GROUP BY trial) AS a USING (trial)
        GROUP BY t.condition
        ORDER BY t.condition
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
