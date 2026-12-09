import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="wang26 integration")

with app.setup:
    import os
    import re
    import struct
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    import numpy as np
    import openpyxl
    import pyarrow as pa
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `wang26` dataset

    **Integration** gathers all static quiet-standing plantar-pressure recordings of Wang et al.
    (2026) into typed, validated Parquet tables while preserving every raw non-zero sensor reading
    of the 32 × 64 flexible pressure array, exact arrival timestamps, and moment-balance COP
    trajectories. Column names use unit-free lowercase `snake_case`, and every modification—along
    with sensor dimensions, hardware packet verification, and omitted dynamic/heatmap files—is
    recorded in `metadata.json`.

    > Wang S, Guo J, Zhang Y, Liu H, Su H, Zhang Y (2026) Balance ability test dataset for stroke
    > patients based on flexible array pressure sensors. *Data in Brief*, 66:112751.
    > <https://doi.org/10.1016/j.dib.2026.112751>
    >
    > Mendeley Data v1 (CC BY 4.0): <https://doi.org/10.17632/kcym3ptsyw.1>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/wang26_integration.py
    uv run python notebooks/wang26_integration.py
    uv run python notebooks/wang26_integration.py -- --datasets DIR --out DIR
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Flexible array plantar-pressure recordings during static quiet standing from **51 adults**
    (**36 healthy controls** and **15 stroke patients**; ages 16–86 years, classified by Berg
    Balance Scale into `Normal Balance`, `Mild Balance Impairment`, and `Moderate Balance
    Impairment`). Two additional stroke patients in `Participant_Information.xlsx` (participants
    41 and 51) completed only dynamic tasks and have no static standing CSVs.

    - **Included static-balance subset (307 trials, 175,633 frames):**
      All `eyes_open_balance_data_*.csv` / `eye_open_balance_data_*.csv` (152 trials) and
      `eyes_closed_balance_data_*.csv` / `eye_closed_balance_data_*.csv` (155 trials; note subject
      53 uses singular `eye_` filenames). Each frame is a 2,056-byte hardware packet (`0xA55A`
      header, 32 × 64 `uint8` relative pressure lattice over **319.3 mm AP × 448.7 mm ML**,
      little-endian 16-bit checksum verified 100% across all 175,633 frames).
    - **Tables written:**
      - `subjects.parquet`: 51 participants with demographics, health status, and BBS level.
      - `trials.parquet`: 307 static quiet-standing trials (~30 s, 552–580 frames, endpoint rate
        `(n_frames - 1) / duration` **19.07–19.22 Hz**, OLS fitted slope **18.71–19.18 Hz**, vs
        20 Hz nominal; `time_uniform = False`).
      - `signals.parquet`: 175,633 frame-level records keyed by `(trial, frame_index)` with exact
        elapsed arrival `time` (`s`), moment-balance `cop_ml` & `cop_ap` (`mm`),
        `total_intensity`, `contact_cells`, and `peak_intensity`. Serial arrival timestamps are
        highly bursty (`W26-1`): of 175,326 intervals, 3,325 are `0 ms` and 56,813 are in
        `(0, 5] ms` (34% `<= 5 ms`), median `37 ms`, p95 `197 ms`, max `1,248 ms`, with
        frame-index vs time residuals up to `0.90 s`; therefore `frame_index` is the unique sample
        key, raw arrival `time` is preserved verbatim, and velocity/spectral analyses directly on
        arrival `time` (or assuming 20 Hz on `frame_index`) are invalid without accounting for
        burstiness and the ~19 Hz effective rate.
      - `pressure.parquet`: 83,701,665 sparse non-zero raw sensor readings `(trial, frame_index,
        row_idx, col_idx, intensity)` giving 100% lossless reconstruction of every 32 × 64 frame.
    - **Documented exclusions & manual extraction note:** The 307 static CSVs in
      `datasets/Wang26/data/static_csv/` were manually extracted from the Mendeley deposit's
      per-subject `.7z` archives (dynamic tasks `seat_to_stand`, `step_in_place`, and
      `eyes_closed_soft_mat`, plus ~4 GB of PNG preview heatmaps, were omitted from local
      extraction).
    """)
    return


@app.cell
def _():
    DATASET = "wang26"
    SOURCE_FOLDER = "Wang26"
    REFERENCES = {
        "data": "https://doi.org/10.17632/kcym3ptsyw.1",
        "article": "https://doi.org/10.1016/j.dib.2026.112751",
    }
    METADATA_FILES = ("Participant_Information.xlsx",)
    DATA_PATTERNS = {
        "static_csv": r"static_csv/S\d{2}/\d+_eyes?_(?:open|closed)_balance_data_\d+\.csv",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"

    # Effective plantar pressure sensing area per Wang et al. (2026, Data in Brief Fig. 7 & 10)
    N_ROWS = 32
    N_COLS = 64
    AP_SPAN_MM = 319.3
    ML_SPAN_MM = 448.7
    ROW_PITCH_MM = AP_SPAN_MM / N_ROWS
    COL_PITCH_MM = ML_SPAN_MM / N_COLS

    FILE_RE = re.compile(r"^static_csv/(S(\d{2}))/(\d+)_eyes?_(open|closed)_balance_data_(\d+)\.csv$")

    COORDINATE_SYSTEM = {
        "convention": "Flexible plantar pressure sensor lattice (MATRIX INNOVATION, 32 rows AP x 64 cols ML, effective area 319.3 mm x 448.7 mm from Data in Brief article)",
        "axes": {
            "cop_ml": "Medio-lateral COP computed from 32x64 moment balance along columns 0..63: sum(p * (col+0.5) * 448.7/64) / sum(p) (mm; left vs right sign unverified)",
            "cop_ap": "Antero-posterior COP computed from 32x64 moment balance along rows 0..31: sum(p * (row+0.5) * 319.3/32) / sum(p) (mm; +row_idx anterior, heels at low rows)",
            "row_idx": "Sensor lattice row index along AP axis (0..31; +anterior, heels at low rows; pitch = 319.3/32 = 9.978125 mm)",
            "col_idx": "Sensor lattice column index along ML axis (0..63; left/right polarity unverified; pitch = 448.7/64 = 7.0109375 mm)",
            "intensity": "Raw uint8 relative pressure intensity (1..255 in sparse pressure.parquet; stored as float64)",
        },
        "origin": "Sensor lattice corner (0, 0); cell centers at ((row_idx + 0.5)*ROW_PITCH_MM, (col_idx + 0.5)*COL_PITCH_MM)",
        "notes": (
            "Raw hardware packets (2,056 bytes: 0xA55A magic, 0x01 frame type, 2054 length LE in "
            "bytes 3-4, 0x01 packet type, 2048 uint8 intensities, 16-bit LE additive checksum) were "
            "verified bit-for-bit across all 175,633 frames. Sensor nominal rate is 20 Hz, whereas "
            "per-trial endpoint rates (n_frames-1)/duration are 19.07-19.22 Hz (OLS fitted slope "
            "18.70-19.18 Hz) and serial arrival timestamps are highly bursty (W26-1: 34% of intervals "
            "<= 5 ms including 3,325 zero-dt pairs, median 37 ms, "
            "p95 197 ms, max 1,248 ms, residuals vs frame_index up to 0.90 s; time_uniform = False). "
            "Effective sensing dimensions (448.7 x 319.3 mm) are transcribed from Wang et al. (2026, "
            "Data in Brief) and are not independently encoded in the binary packets."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Zero-padded participant identifier (S01..S53; 51 subjects with static trials; S41 & S51 had dynamic tasks only)."},
        "source_number": {"description": "Original integer Number column from Participant_Information.xlsx.", "unit": "1", "source_name": "Number"},
        "age": {"description": "Participant age.", "unit": "a", "source_name": "Age"},
        "sex": {"description": "Participant gender ('Female' or 'Male').", "source_name": "Gender"},
        "weight": {"description": "Participant body mass parsed from '<N>kg'.", "unit": "kg", "source_name": "Weight"},
        "height": {"description": "Participant standing height parsed from '<N>cm'.", "unit": "cm", "source_name": "Height"},
        "health_status": {"description": "Clinical cohort ('Healthy Person' or 'Stroke patient').", "source_name": "Health Status"},
        "bbs_balance_level": {"description": "Berg Balance Scale category ('Normal Balance', 'Mild Balance Impairment', or 'Moderate Balance Impairment').", "source_name": "Balance Ability Levels (based on the Berg Balance Scale)"},
        "n_trials": {"description": "Number of static EO/EC trials for this participant (2..8).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<open|closed>_<rep>)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "vision": {"description": "Visual condition ('open' or 'closed')."},
        "repetition": {"description": "Trial repetition number from source filename (1..4).", "unit": "1"},
        "n_frames": {"description": "Number of 32x64 plantar-pressure frames in this trial (552..580).", "unit": "1"},
        "duration": {"description": "Elapsed duration from first to last frame arrival timestamp.", "unit": "s"},
        "effective_rate_hz": {"description": "Observed endpoint mean frame rate (n_frames - 1) / duration (19.07..19.22 Hz vs 20 Hz nominal, W26-01).", "unit": "Hz"},
        "fitted_rate_hz": {"description": "OLS linear-fit slope of frame_index vs arrival time (18.70..19.18 Hz vs 20 Hz nominal, W26-01).", "unit": "Hz"},
        "time_uniform": {"description": "False for all trials: arrival timestamps exhibit severe serial burstiness (34% <= 5 ms, p95 197 ms, max 1,248 ms, W26-1)."},
        "n_dup_timestamps": {"description": "Count of zero-dt serial-burst timestamp pairs in this trial.", "unit": "1"},
        "n_nonzero_cells": {"description": "Total non-zero sensor readings stored in pressure.parquet for this trial.", "unit": "1"},
        "source_file": {"description": "Source CSV path relative to datasets/Wang26/data/."},
        "qc_recommended_include": {"description": "Default inclusion flag for positional COP summaries (True for all 307 trials; velocity/spectral metrics are invalid due to non_uniform_arrival_timestamps, W26-1)."},
        "qc_reasons": {"description": "List of machine-readable QC caveat tags from catalog/qc_reasons.json (non_uniform_arrival_timestamps for all 307 trials)."},
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "frame_index": {"description": "0-based sequential frame index within the trial.", "unit": "1"},
        "time": {"description": "Elapsed arrival timestamp relative to frame 0 (non-uniform/bursty; 19.07-19.22 Hz endpoint / 18.70-19.18 Hz OLS fitted vs 20 Hz nominal).", "unit": "s", "source_name": "timestamp"},
        "cop_ml": {"description": "Medio-lateral COP computed from 32x64 moment balance (left/right sign unverified).", "unit": "mm", "axis": "ml"},
        "cop_ap": {"description": "Antero-posterior COP computed from 32x64 moment balance (+anterior, heels at low row_idx).", "unit": "mm", "axis": "ap", "positive_direction": "anterior"},
        "total_intensity": {"description": "Sum of all 2,048 raw uint8 pressure intensities in this frame.", "unit": "1"},
        "contact_cells": {"description": "Number of non-zero pressure sensing cells in this frame (1..2048).", "unit": "1"},
        "peak_intensity": {"description": "Maximum single-cell raw uint8 intensity in this frame (1..255).", "unit": "1"},
    }
    PRESSURE_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "frame_index": {"description": "0-based sequential frame index matching signals.frame_index.", "unit": "1"},
        "row_idx": {"description": "AP sensor row index (0..31; +anterior, heels at low rows; cell center y = (row_idx + 0.5) * 319.3/32 mm).", "unit": "1", "axis": "ap", "positive_direction": "anterior"},
        "col_idx": {"description": "ML sensor column index (0..63; left/right sign unverified; cell center x = (col_idx + 0.5) * 448.7/64 mm).", "unit": "1", "axis": "ml"},
        "intensity": {"description": "Non-zero raw uint8 relative pressure intensity (1..255, stored as float64).", "unit": "1"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Wang26/data/."},
        "role": {"description": "File role in integration ('metadata' or 'static_csv')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        AP_SPAN_MM,
        COL_PITCH_MM,
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        FILE_RE,
        KEY,
        METADATA_FILES,
        ML_SPAN_MM,
        N_COLS,
        N_ROWS,
        PRESSURE_COLUMN_SPECS,
        REFERENCES,
        ROW_PITCH_MM,
        SIGNAL_COLUMN_SPECS,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        SUBJECT_COLUMN_SPECS,
        SUBJECT_KEY,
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
        recursive=True,
    )
    inventory_checks = inv.checks() + [
        ihds.Check.equal("static EO/EC CSV files matched", 307, len(inv.groups["static_csv"])),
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
    ## 2. Decode hardware pressure frames (`subjects`, `trials`, `signals`, `pressure`)
    """)
    return


@app.cell
def _(COL_PITCH_MM, FILE_RE, N_COLS, N_ROWS, ROW_PITCH_MM, con, inv, source_dir):
    # Parse Participant_Information.xlsx
    _wb = openpyxl.load_workbook(source_dir / "Participant_Information.xlsx", data_only=True)
    _pinfo: dict[int, dict[str, object]] = {}
    for _r in list(_wb.active.iter_rows(values_only=True))[1:]:
        if _r[0] is None:
            continue
        _num = int(_r[0])
        _pinfo[_num] = {
            "subject": f"S{_num:02d}",
            "source_number": _num,
            "age": float(_r[1]),
            "sex": str(_r[2]).strip(),
            "weight": float(str(_r[3]).strip().lower().removesuffix("kg")),
            "height": float(str(_r[4]).strip().lower().removesuffix("cm")),
            "health_status": str(_r[5]).strip(),
            "bbs_balance_level": str(_r[6]).strip(),
            "n_trials": 0,
        }

    _x_coords = (np.arange(N_COLS, dtype=np.float64) + 0.5) * COL_PITCH_MM
    _y_coords = (np.arange(N_ROWS, dtype=np.float64) + 0.5) * ROW_PITCH_MM

    # Create target pressure table in DuckDB and stream per-trial Arrow batches to keep RAM modest
    con.execute(
        """
        CREATE OR REPLACE TABLE pressure (
            trial VARCHAR,
            frame_index BIGINT,
            row_idx BIGINT,
            col_idx BIGINT,
            intensity DOUBLE
        )
        """
    )

    _trial_rows: list[dict[str, object]] = []
    _sig_trial: list[str] = []
    _sig_frame: list[int] = []
    _sig_time: list[float] = []
    _sig_cop_ml: list[float] = []
    _sig_cop_ap: list[float] = []
    _sig_tot: list[float] = []
    _sig_cells: list[int] = []
    _sig_peak: list[float] = []

    _bad_headers: list[str] = []
    _bad_packets = 0
    _bad_checksums = 0
    _zero_load_frames = 0
    _neg_dt_frames = 0
    _folder_file_subj_mismatches: list[str] = []

    for _rel in sorted(inv.groups["static_csv"]):
        _m = FILE_RE.match(_rel)
        if _m is None:
            raise ValueError(f"Unexpected static_csv path: {_rel}")
        _sid, _snum_s, _file_snum_s, _vis, _rep_s = _m.groups()
        _snum = int(_snum_s)
        if int(_file_snum_s) != _snum:
            _folder_file_subj_mismatches.append(_rel)
        _rep = int(_rep_s)
        _tid = f"{_sid}_{_vis}_{_rep}"

        _lines = (source_dir / _rel).read_text(encoding="utf-8-sig").splitlines()
        if not _lines or _lines[0].strip() != "timestamp,frame_data":
            _bad_headers.append(_rel)
            continue

        _t0 = None
        _prev_t = None
        _n_dup_ts = 0
        _frames_list: list[np.ndarray] = []
        _times_list: list[float] = []

        for _line in _lines[1:]:
            if not _line.strip():
                continue
            _ts_s, _hex_s = _line.split(",", 1)
            _b = bytes.fromhex(_hex_s.strip().replace('"', ""))
            if (
                len(_b) != 2056
                or _b[0] != 0xA5
                or _b[1] != 0x5A
                or _b[2] != 0x01
                or struct.unpack_from("<H", _b, 3)[0] != 2054
                or _b[5] != 0x01
            ):
                _bad_packets += 1
                continue
            _chk = struct.unpack_from("<H", _b, 2054)[0]
            if _chk != (sum(_b[:2054]) & 0xFFFF):
                _bad_checksums += 1
            _dt_obj = datetime.fromisoformat(_ts_s.strip())
            if _t0 is None:
                _t0 = _dt_obj
            _sec = (_dt_obj - _t0).total_seconds()
            if _prev_t is not None:
                if _sec == _prev_t:
                    _n_dup_ts += 1
                elif _sec < _prev_t:
                    _neg_dt_frames += 1
            _prev_t = _sec
            _times_list.append(_sec)
            _frames_list.append(np.frombuffer(_b[6:2054], dtype=np.uint8).reshape(N_ROWS, N_COLS))

        _arr3d = np.stack(_frames_list, axis=0)  # (T, 32, 64) uint8
        _n_frames = int(_arr3d.shape[0])

        # Vectorized frame-level COP & intensity metrics
        _f_sum = _arr3d.sum(axis=(1, 2), dtype=np.float64)
        _zero_load_frames += int(np.sum(_f_sum == 0.0))
        _col_sums = _arr3d.sum(axis=1, dtype=np.float64)  # (T, 64)
        _row_sums = _arr3d.sum(axis=2, dtype=np.float64)  # (T, 32)
        _cop_ml = (_col_sums @ _x_coords) / _f_sum
        _cop_ap = (_row_sums @ _y_coords) / _f_sum
        _cells = np.count_nonzero(_arr3d, axis=(1, 2))
        _peaks = _arr3d.max(axis=(1, 2)).astype(np.float64)

        _sig_trial.extend([_tid] * _n_frames)
        _sig_frame.extend(range(_n_frames))
        _sig_time.extend(_times_list)
        _sig_cop_ml.extend(_cop_ml.tolist())
        _sig_cop_ap.extend(_cop_ap.tolist())
        _sig_tot.extend(_f_sum.tolist())
        _sig_cells.extend(_cells.tolist())
        _sig_peak.extend(_peaks.tolist())

        # Extract sparse non-zero pressure readings and insert into DuckDB
        _nz_f, _nz_r, _nz_c = np.nonzero(_arr3d)
        _nz_v = _arr3d[_nz_f, _nz_r, _nz_c].astype(np.float64)
        _n_nz = int(len(_nz_v))
        _p_batch = pa.table(
            {
                "trial": pa.array([_tid] * _n_nz, type=pa.string()),
                "frame_index": pa.array(_nz_f.astype(np.int64), type=pa.int64()),
                "row_idx": pa.array(_nz_r.astype(np.int64), type=pa.int64()),
                "col_idx": pa.array(_nz_c.astype(np.int64), type=pa.int64()),
                "intensity": pa.array(_nz_v, type=pa.float64()),
            }
        )
        con.register("_p_batch", _p_batch)
        con.execute("INSERT INTO pressure SELECT * FROM _p_batch")
        con.unregister("_p_batch")

        _pinfo[_snum]["n_trials"] = int(_pinfo[_snum]["n_trials"]) + 1
        _dur = float(_times_list[-1])
        _eff_rate = (_n_frames - 1) / _dur if _dur > 0 else float("nan")
        _t_np = np.asarray(_times_list, dtype=np.float64)
        _f_np = np.arange(_n_frames, dtype=np.float64)
        _t_c = _t_np - _t_np.mean()
        _denom = float(np.dot(_t_c, _t_c))
        _fit_rate = float(np.dot(_t_c, _f_np - _f_np.mean()) / _denom) if _denom > 0 else float("nan")
        _trial_rows.append(
            {
                "trial": _tid,
                "subject": _sid,
                "vision": _vis,
                "repetition": _rep,
                "n_frames": _n_frames,
                "duration": _dur,
                "effective_rate_hz": _eff_rate,
                "fitted_rate_hz": _fit_rate,
                "time_uniform": False,
                "n_dup_timestamps": _n_dup_ts,
                "n_nonzero_cells": _n_nz,
                "source_file": _rel,
                "qc_recommended_include": True,
                "qc_reasons": ["non_uniform_arrival_timestamps"],
            }
        )

    # Retain only the 51 subjects who completed static standing trials (41 and 51 had dynamic tasks only)
    _subj_rows = [_pinfo[k] for k in sorted(_pinfo) if int(_pinfo[k]["n_trials"]) > 0]
    _excluded_dyn_only = sorted(k for k, v in _pinfo.items() if int(v["n_trials"]) == 0)

    _subj_arrow = pa.table(
        {
            "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
            "source_number": pa.array([r["source_number"] for r in _subj_rows], type=pa.int64()),
            "age": pa.array([r["age"] for r in _subj_rows], type=pa.float64()),
            "sex": pa.array([r["sex"] for r in _subj_rows], type=pa.string()),
            "weight": pa.array([r["weight"] for r in _subj_rows], type=pa.float64()),
            "height": pa.array([r["height"] for r in _subj_rows], type=pa.float64()),
            "health_status": pa.array([r["health_status"] for r in _subj_rows], type=pa.string()),
            "bbs_balance_level": pa.array([r["bbs_balance_level"] for r in _subj_rows], type=pa.string()),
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
            "vision": pa.array([r["vision"] for r in _trial_rows], type=pa.string()),
            "repetition": pa.array([r["repetition"] for r in _trial_rows], type=pa.int64()),
            "n_frames": pa.array([r["n_frames"] for r in _trial_rows], type=pa.int64()),
            "duration": pa.array([r["duration"] for r in _trial_rows], type=pa.float64()),
            "effective_rate_hz": pa.array([r["effective_rate_hz"] for r in _trial_rows], type=pa.float64()),
            "fitted_rate_hz": pa.array([r["fitted_rate_hz"] for r in _trial_rows], type=pa.float64()),
            "time_uniform": pa.array([r["time_uniform"] for r in _trial_rows], type=pa.bool_()),
            "n_dup_timestamps": pa.array([r["n_dup_timestamps"] for r in _trial_rows], type=pa.int64()),
            "n_nonzero_cells": pa.array([r["n_nonzero_cells"] for r in _trial_rows], type=pa.int64()),
            "source_file": pa.array([r["source_file"] for r in _trial_rows], type=pa.string()),
            "qc_recommended_include": pa.array([r["qc_recommended_include"] for r in _trial_rows], type=pa.bool_()),
            "qc_reasons": pa.array([r["qc_reasons"] for r in _trial_rows], type=pa.list_(pa.string())),
        }
    )
    con.register("_trial_arrow", _trial_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY trial")
    con.unregister("_trial_arrow")
    trials = "trials"

    _sig_arrow = pa.table(
        {
            "trial": pa.array(_sig_trial, type=pa.string()),
            "frame_index": pa.array(_sig_frame, type=pa.int64()),
            "time": pa.array(_sig_time, type=pa.float64()),
            "cop_ml": pa.array(_sig_cop_ml, type=pa.float64()),
            "cop_ap": pa.array(_sig_cop_ap, type=pa.float64()),
            "total_intensity": pa.array(_sig_tot, type=pa.float64()),
            "contact_cells": pa.array(_sig_cells, type=pa.int64()),
            "peak_intensity": pa.array(_sig_peak, type=pa.float64()),
        }
    )
    con.register("_sig_arrow", _sig_arrow)
    con.execute("CREATE OR REPLACE TABLE signals AS SELECT * FROM _sig_arrow ORDER BY trial, frame_index")
    con.unregister("_sig_arrow")
    signals = "signals"
    pressure = "pressure"

    parse_checks = [
        ihds.Check.equal("filename subject number matches folder subject", [], _folder_file_subj_mismatches),
        ihds.Check.equal("malformed CSV headers", [], _bad_headers),
        ihds.Check.equal("corrupted hardware packets (len/magic/payload_len==2054)", 0, _bad_packets),
        ihds.Check.equal("hardware 16-bit checksum mismatches", 0, _bad_checksums),
        ihds.Check.equal("zero-load frames", 0, _zero_load_frames),
        ihds.Check.equal("backward timestamps (dt < 0)", 0, _neg_dt_frames),
        ihds.Check.equal("subjects with static balance trials (36 healthy + 15 stroke)", 51, len(_subj_rows)),
        ihds.Check.equal("static EO/EC trials parsed", 307, len(_trial_rows)),
    ]
    mo.vstack(
        [
            mo.md(
                f"Decoded {len(_sig_trial):,} frames (`signals`) and "
                f"{con.sql('SELECT count(*) FROM pressure').fetchall()[0][0]:,} non-zero sensor readings "
                f"(`pressure`) across 307 static trials and 51 participants."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT health_status, bbs_balance_level, count(*) AS subjects, sum(n_trials) AS trials FROM subjects GROUP BY ALL ORDER BY ALL").pl(),
        ]
    )
    return parse_checks, pressure, signals, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(KEY, SUBJECT_KEY, con, parse_checks, pressure, signals, sources, subjects, trials):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    _sig_stats = con.sql(
        f"""
        WITH d AS (
            SELECT trial,
                   frame_index,
                   time,
                   cop_ml,
                   cop_ap,
                   frame_index - lag(frame_index) OVER (PARTITION BY trial ORDER BY frame_index) AS df,
                   time - lag(time) OVER (PARTITION BY trial ORDER BY frame_index) AS dt,
                   (NOT isfinite(time) OR NOT isfinite(cop_ml) OR NOT isfinite(cop_ap)
                    OR NOT isfinite(total_intensity) OR NOT isfinite(peak_intensity))::INT AS nonfin,
                   (trial IS NULL OR frame_index IS NULL OR time IS NULL OR cop_ml IS NULL
                    OR cop_ap IS NULL OR total_intensity IS NULL OR contact_cells IS NULL
                    OR peak_intensity IS NULL)::INT AS nulls
            FROM {signals}
        )
        SELECT sum(nulls),
               sum(nonfin),
               count(*) FILTER (WHERE df IS NOT NULL AND df <> 1),
               count(*) FILTER (WHERE dt IS NOT NULL AND dt < 0),
               count(*) FILTER (WHERE dt IS NOT NULL AND dt = 0),
               count(*) FILTER (WHERE dt IS NOT NULL AND dt <= 0.005)
        FROM d
        """
    ).fetchall()[0]
    _rate_range = con.sql(f"SELECT min(effective_rate_hz), max(effective_rate_hz) FROM {trials}").fetchall()[0]
    _p_stats = con.sql(
        f"""
        SELECT count(*) FILTER (WHERE trial IS NULL OR frame_index IS NULL OR row_idx IS NULL OR col_idx IS NULL OR intensity IS NULL),
               count(*) FILTER (WHERE NOT isfinite(intensity) OR intensity < 1 OR intensity > 255)
        FROM {pressure}
        """
    ).fetchall()[0]

    data_checks = (
        parse_checks
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, signals)
        + ihds.check_column_names(con, pressure)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, signals, KEY, label="signals")
        + ihds.check_keys(con, trials, pressure, KEY, label="pressure")
        + [
            ihds.Check.equal("signals: no NULLs", 0, _sig_stats[0]),
            ihds.Check.equal("signals: all floats finite", 0, _sig_stats[1]),
            ihds.Check.equal("signals: contiguous frame_index step == 1", 0, _sig_stats[2]),
            ihds.Check.equal("signals: non-decreasing arrival timestamps", 0, _sig_stats[3]),
            ihds.Check.equal("signals: documented zero-dt arrival bursts (W26-1)", 3325, _sig_stats[4]),
            ihds.Check(
                "trials: effective_rate_hz within documented [18.5, 19.5] Hz (W26-1)",
                "[18.5, 19.5] Hz",
                f"[{_rate_range[0]:.2f}, {_rate_range[1]:.2f}] Hz",
                18.5 <= _rate_range[0] and _rate_range[1] <= 19.5,
            ),
            ihds.Check.equal("pressure: no NULLs", 0, _p_stats[0]),
            ihds.Check.equal("pressure: all intensities finite in [1, 255]", 0, _p_stats[1]),
        ]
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
    COORDINATE_SYSTEM,
    DATASET,
    KEY,
    PRESSURE_COLUMN_SPECS,
    REFERENCES,
    SIGNAL_COLUMN_SPECS,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
    inventory_checks,
    out_dir,
    pressure,
    signals,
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
        "ihds_balance notebooks/wang26_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _sig_cols = ihds.column_dictionary(con, signals, SIGNAL_COLUMN_SPECS)
    _p_cols = ihds.column_dictionary(con, pressure, PRESSURE_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "task_subsetting",
            "description": (
                "Admitted static quiet-standing EO and EC trials only (307 trials across 51 "
                "participants, including S53 singular eye_open/eye_closed filenames). Excluded "
                "dynamic tasks (seat_to_stand, step_in_place, and eyes_closed_soft_mat stepping), "
                "~4 GB of PNG preview heatmaps, and dynamic-only participants 41 and 51."
            ),
        },
        {
            "kind": "packet_decoding_and_cop_extraction",
            "description": (
                "Decoded verified 2,056-byte hexadecimal hardware packets into lossless sparse "
                "non-zero 32x64 intensity readings (pressure.parquet) and computed frame-level "
                "moment-balance COP (cop_ml, cop_ap in mm) over the 448.7 mm x 319.3 mm effective "
                "sensing area in signals.parquet."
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
            "signals": ihds.write_parquet(
                con, signals, _sd / "signals.parquet", order_by=[KEY, "frame_index"], metadata=_metadata
            ),
            "pressure": ihds.write_parquet(
                con,
                pressure,
                _sd / "pressure.parquet",
                order_by=[KEY, "frame_index", "row_idx", "col_idx"],
                metadata=_metadata,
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
            producer="ihds_balance notebooks/wang26_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "51 participants (36 healthy controls, 15 stroke patients) with demographics and BBS balance ability level.",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "307 static quiet-standing EO/EC trials (~30 s, 552-580 frames at ~19.2 Hz effective / 20 Hz nominal).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": "Frame-level plantar-pressure COP (cop_ml, cop_ap in mm) and summary intensity metrics across all 175,633 static frames (20 Hz nominal; endpoint rate 19.07-19.22 Hz / OLS fitted slope 18.70-19.18 Hz with bursty arrival timestamps).",
                    "primary_key": [KEY, "frame_index"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": 20,
                    "sampling_rate_nominal": True,
                    "columns": _sig_cols,
                },
                "pressure": {
                    "description": "Lossless sparse non-zero raw 32x64 plantar-pressure readings (83.7M cells) across all 175,633 static frames (20 Hz nominal; non-uniform arrival timestamps).",
                    "primary_key": [KEY, "frame_index", "row_idx", "col_idx"],
                    "foreign_keys": [
                        {"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]},
                        {"columns": [KEY, "frame_index"], "ref_table": "signals", "ref_columns": [KEY, "frame_index"]},
                    ],
                    "sampling_rate_hz": 20,
                    "sampling_rate_nominal": True,
                    "columns": _p_cols,
                },
                "sources": {
                    "description": "All 307 extracted static EO/EC CSVs and Participant_Information.xlsx with byte size and SHA-256 digest.",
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
        SELECT s.health_status,
               t.vision,
               count(*) AS trials,
               round(avg(g.sd_ml), 2) AS mean_sd_cop_ml_mm,
               round(avg(g.sd_ap), 2) AS mean_sd_cop_ap_mm
        FROM trials AS t
        JOIN subjects AS s USING (subject)
        JOIN (
            SELECT trial,
                   stddev_samp(cop_ml) AS sd_ml,
                   stddev_samp(cop_ap) AS sd_ap
            FROM signals
            GROUP BY trial
        ) AS g USING (trial)
        GROUP BY ALL
        ORDER BY ALL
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
