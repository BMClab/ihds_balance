import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="lions16 integration")

with app.setup:
    import os
    import re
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
    # ihds_balance: integration of the `lions16` dataset

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping raw signal values, sampling rates and coordinate system unchanged. To make access
    uniform across SQL, Python, R and MATLAB, column names use unit-free lowercase `snake_case`,
    and every modification—along with source units, coordinate/axis conventions and original headers—
    is recorded in `metadata.json`. **Harmonization** is a later step.

    > Lions C, Bucci MP, Bonnet C (2016) Postural Control Can Be Well Maintained by Healthy, Young
    > Adults in Difficult Visual Task, Even in Sway-Referenced Dynamic Conditions. *PLOS ONE*,
    > 11(10):e0164400. <https://doi.org/10.1371/journal.pone.0164400>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/lions16_integration.py              # interactive
    uv run python notebooks/lions16_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/lions16_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/lions16_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Lions16/data` in the repository (a local link to the dataset
    collection), from `$IHDS_DATASETS/Lions16/data`, or from `--datasets`. Outputs go to
    `data/integrated/lions16/`, which git ignores, or to `<--out>/lions16/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Postural control recordings from **12 healthy young adults** (`S01`–`S12`, 17.3–34.1 years) on
    a Framiral Multitest Equilibre platform (feet standardized on footprints: 11 cm heel separation,
    30° abduction) under a 2 × 2 design:

    - **Visual task:** `free` viewing vs. `search` (locating a target in an image at 60 cm, 21°
      visual angle), across image catalogue `A` or `B` (images `I1`–`I12`).
    - **Platform condition:** `stable` (static) vs. `mobile` (sway-referenced dynamic free-float).
    - **Trials:** 3 repetitions per condition = 12 trials per subject (**144 trials total**), ~30.6 s
      each.
    - **Files (`pone.0164400.s002/DATA_FRAMIRAL/*.xls`, 144 Excel BIFF files):** each `.xls` sheet
      contains **two stacked tables** separated by a blank row:
      1. **COP & vertical load (`gravite X`, `gravite Y`, `Poids`):** 1,527–1,530 rows at **50 Hz**
         (`mm` and `kg`; stored as numeric strings in Excel).
      2. **Platform inclination (`inclinaison X`, `inclinaison Y`):** 305–306 rows at **10 Hz**
         (`deg`) in the 72 `mobile` trials, and 0 rows in the 72 `stable` trials.
    - **Eye-tracking (`DATA_EYEBRAINN.xls`, 11,007 rows × 19 cols):** simultaneous e(ye)BRAIN
      saccade and fixation events recorded during the `free`, `search`, and `fixation` visual
      conditions (its byte-identical duplicate under `pone.0164400.s001/` is excluded).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    Because the COP block (50 Hz) and platform inclination block (10 Hz, mobile trials only) have
    different sampling rates and scopes, they are split cleanly into separate tables:

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | 12 subjects (`S01`–`S12`), image `catalogue` (`A`/`B`), and `n_trials` |
    | `trials.parquet` | trial | `trial` | 144 trials parsed from filenames (`trial`, `subject`, `catalogue`, `task`, `platform`, `image`, `n_samples_cop`, `n_samples_inclination`) |
    | `signals.parquet` | sample | `(trial, time)` | 50 Hz COP (`cop_x`, `cop_y` in `mm`) and vertical load (`weight` in `kg`) across all 144 trials |
    | `inclination.parquet` | sample | `(trial, time)` | 10 Hz platform tilt (`inclination_x`, `inclination_y` in `deg`) across all 72 `mobile` trials |
    | `eye_tracking.parquet` | saccade event | `event_id` | 11,007 e(ye)BRAIN saccade/fixation records linked to `subjects` and `trials` (`trial` is `NULL` for `fixation` rows and 2 source label mismatches) |
    | `sources.parquet` | source file | `file` | Relative path, role, byte size and SHA-256 of all 145 source `.xls` files (144 Framiral + 1 e(ye)BRAIN) |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes, `source_name`), Framiral coordinate conventions and every modification from source |

    **Changes relative to the source:** none to numerical signal values, units or sampling rates.
    Each two-block Framiral `.xls` sheet is split into `signals.parquet` (50 Hz) and
    `inclination.parquet` (10 Hz), string-formatted numbers are parsed to `float64`, French headers
    in both Framiral and `DATA_EYEBRAINN.xls` are normalized to unit-free lowercase `snake_case`,
    `'-----'` / blank placeholders in `DATA_EYEBRAINN.xls` become `NULL`, explicit `time` columns
    are reconstructed at 50 Hz and 10 Hz, trial metadata is parsed from filenames, and the duplicate
    copy `pone.0164400.s001/DATA_EYEBRAINN.xls` is excluded.
    """)
    return


@app.cell
def _():
    DATASET = "lions16"
    SOURCE_FOLDER = "Lions16"
    REFERENCES = {
        "article": "https://doi.org/10.1371/journal.pone.0164400",
    }
    DATA_PATTERNS = {
        "framiral": r"pone\.0164400\.s002/DATA_FRAMIRAL/S\d{2}[AB]_(?:FREE|SEARCH)_(?:STABLE|MOBILE)_I\d+\.xls",
        "eye_tracking": r"DATA_EYEBRAINN\.xls",
    }
    FILENAME_RE = re.compile(r"^(S\d{2})([AB])_(FREE|SEARCH)_(STABLE|MOBILE)_I(\d+)\.xls$")
    IGNORED_FILES = {
        "pone.0164400.s001/DATA_EYEBRAINN.xls": "byte-identical duplicate copy of DATA_EYEBRAINN.xls inside Supporting Information s001",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    COP_SAMPLING_RATE_HZ = 50
    INC_SAMPLING_RATE_HZ = 10

    COP_HEADER = ("gravite X", "gravite Y", "Poids")
    INC_HEADER = ("inclinaison X", "inclinaison Y")
    SIGNAL_RENAMES = {
        "gravite X": "cop_x",
        "gravite Y": "cop_y",
        "Poids": "weight",
    }
    INCLINATION_RENAMES = {
        "inclinaison X": "inclination_x",
        "inclinaison Y": "inclination_y",
    }
    EYE_TRACKING_COLUMNS = [
        ("SUJET", "subject"),
        ("CATALOGUE", "catalogue"),
        ("VIEWING", "viewing"),
        ("CONDITION", "platform"),
        ("IMAGE", "image"),
        ("Position Label(ms)", "position_label"),
        ("Début Saccade(ms)", "saccade_start_time"),
        ("Début Saccade(°)", "saccade_start_angle"),
        ("Fin Saccade(ms)", "saccade_end_time"),
        ("Fin Saccade(°)", "saccade_end_angle"),
        ("Latence(ms)", "latency"),
        ("Vitesse Moyenne(°.s-1)", "mean_velocity"),
        ("Vitesse Max(°.s-1)", "max_velocity"),
        ("Numéro de la saccade", "saccade_number"),
        ("Description", "description"),
        ("Durée Fixation", "fixation_duration"),
        ("Amplitude saccades", "saccade_amplitude"),
        ("Amplitude saccades (ABS)", "saccade_amplitude_abs"),
        ("Direction", "direction"),
    ]
    EYE_TRACKING_RENAMES = {src: dst for src, dst in EYE_TRACKING_COLUMNS}
    COORDINATE_SYSTEM = {
        "convention": "Framiral Multitest Equilibre force platform (source coordinate system, unchanged)",
        "axes": {
            "x": "medio-lateral (gravite X / inclinaison X)",
            "y": "antero-posterior (gravite Y / inclinaison Y)",
        },
        "origin": "Framiral platform center (standardized foot placement: 11 cm heel spacing, 30 deg abduction)",
        "notes": (
            "COP displacement (gravite X, gravite Y) is in mm at 50 Hz; Poids is instantaneous "
            "vertical load in kg at 50 Hz. In dynamic sway-referenced ('mobile') trials, platform "
            "tilt (inclinaison X, inclinaison Y) is recorded in degrees at 10 Hz."
        ),
    }
    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant identifier parsed from filename (S01..S12)."},
        "catalogue": {"description": "Visual stimulus image catalogue assigned to participant ('A' or 'B')."},
        "n_trials": {"description": "Total number of postural trials recorded (12 per subject).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier equal to the source filename stem (e.g. 'S01A_FREE_MOBILE_I10')."},
        "subject": {"description": "Participant identifier matching subjects.subject (S01..S12)."},
        "catalogue": {"description": "Image catalogue ('A' or 'B')."},
        "task": {"description": "Visual task condition ('free' viewing or 'search')."},
        "platform": {"description": "Platform condition ('stable' static or 'mobile' sway-referenced dynamic)."},
        "image": {"description": "Stimulus image index parsed from I<n> suffix (1..12).", "unit": "1"},
        "n_samples_cop": {"description": "Number of 50 Hz COP samples in signals.parquet (1,527..1,530).", "unit": "1"},
        "n_samples_inclination": {"description": "Number of 10 Hz tilt samples in inclination.parquet (305..306 for mobile, 0 for stable).", "unit": "1"},
        "qc_recommended_include": {"description": "True for all 144 valid COP trials (H-2'; missing eye-tracking events are tagged in qc_reasons)."},
        "qc_reasons": {"description": "List of enumerated QC tags from catalog/qc_reasons.json (no_eye_events for 3 trials without linked saccade events)."},
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at 50 Hz (0.00 to (n-1)/50 s).", "unit": "s"},
        "cop_x": {"description": "Medio-lateral center-of-pressure position (source: gravite X).", "unit": "mm", "axis": "x"},
        "cop_y": {"description": "Antero-posterior center-of-pressure position (source: gravite Y).", "unit": "mm", "axis": "y"},
        "weight": {"description": "Instantaneous vertical load on the platform (source: Poids).", "unit": "kg"},
    }
    INCLINATION_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial (mobile trials only)."},
        "time": {"description": "Reconstructed elapsed time at 10 Hz (0.0 to (n-1)/10 s).", "unit": "s"},
        "inclination_x": {"description": "Platform tilt angle along x-axis (source: inclinaison X).", "unit": "deg", "axis": "x"},
        "inclination_y": {"description": "Platform tilt angle along y-axis (source: inclinaison Y).", "unit": "deg", "axis": "y"},
    }
    EYE_TRACKING_COLUMN_SPECS = {
        "event_id": {"description": "One-based row index of the saccade event in DATA_EYEBRAINN.xls (1..11007)."},
        "trial": {"description": "Matched Framiral trial identifier in trials.trial (NULL for fixation rows and 2 source label discrepancies)."},
        "trial_link_status": {
            "description": "Explicit join provenance for trial ('matched', 'not_applicable_fixation', or 'source_label_mismatch' for S02A_SEARCH_STABLE_I3 / S02B_SEARCH_MOBILE_I7).",
        },
        "subject": {"description": "Participant identifier (S01..S12)."},
        "catalogue": {"description": "Visual stimulus catalogue ('A' or 'B')."},
        "viewing": {"description": "Visual task ('free', 'search', or 'fixation')."},
        "platform": {"description": "Platform condition ('stable' or 'mobile')."},
        "image": {"description": "Stimulus image index (1..12; NULL for fixation rows)."},
        "position_label": {"description": "Stimulus/label reference timestamp from e(ye)BRAIN.", "unit": "ms"},
        "saccade_start_time": {"description": "Saccade onset timestamp.", "unit": "ms"},
        "saccade_start_angle": {"description": "Horizontal gaze angle at saccade onset.", "unit": "deg"},
        "saccade_end_time": {"description": "Saccade offset timestamp.", "unit": "ms"},
        "saccade_end_angle": {"description": "Horizontal gaze angle at saccade offset.", "unit": "deg"},
        "latency": {"description": "Saccade latency ('-----' parsed as NULL).", "unit": "ms"},
        "mean_velocity": {"description": "Mean saccade angular velocity.", "unit": "deg/s"},
        "max_velocity": {"description": "Peak saccade angular velocity.", "unit": "deg/s"},
        "saccade_number": {"description": "Sequential saccade index within the recording."},
        "description": {"description": "Event type label from e(ye)BRAIN ('saccade')."},
        "fixation_duration": {"description": "Fixation duration preceding/between saccades (blank parsed as NULL).", "unit": "ms"},
        "saccade_amplitude": {"description": "Signed saccade amplitude (source values preserved verbatim; see qc_amp_gt_90).", "unit": "deg"},
        "saccade_amplitude_abs": {"description": "Absolute saccade amplitude (source values preserved verbatim; see qc_amp_gt_90).", "unit": "deg"},
        "direction": {"description": "Saccade direction from e(ye)BRAIN ('Droite' = right, 'Gauche' = left)."},
        "qc_mean_vel_gt_1000": {"description": "True when |mean_velocity| > 1000 deg/s (upstream extreme-value screen; 133 rows, LIO-02)."},
        "qc_peak_vel_gt_1000": {"description": "True when |max_velocity| > 1000 deg/s (upstream extreme-value screen; 923 rows, LIO-02)."},
        "qc_peak_vel_gt_2000": {"description": "True when |max_velocity| > 2000 deg/s (upstream severe-outlier screen; 174 rows, LIO-02)."},
        "qc_peak_vel_gt_10000": {"description": "True when |max_velocity| > 10000 deg/s (upstream extreme-outlier screen; 6 rows up to 77,086 deg/s, LIO-02)."},
        "qc_amp_gt_90": {"description": "True when |saccade_amplitude| > 90 deg (upstream severe-outlier screen; 10 rows up to 234.18 deg vs ~21 deg stimulus, LIO-02)."},
        "qc_peak_below_mean": {"description": "True when |max_velocity| < |mean_velocity| (internal peak/mean inconsistency in source; 8 rows, LIO-02)."},
        "qc_any_outlier": {"description": "True when any LIO-02 extreme-event screen flag fires (mean_vel > 1000, peak_vel > 1000, amp > 90, or peak < mean)."},
        "qc_reasons": {"description": "List of triggered LIO-02 outlier screen tags (empty list when no screen fires)."},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Lions16/data/."},
        "role": {"description": "File role in integration ('framiral' or 'eye_tracking')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COORDINATE_SYSTEM,
        COP_HEADER,
        COP_SAMPLING_RATE_HZ,
        DATASET,
        DATA_PATTERNS,
        EYE_TRACKING_COLUMNS,
        EYE_TRACKING_COLUMN_SPECS,
        EYE_TRACKING_RENAMES,
        FILENAME_RE,
        IGNORED_FILES,
        INCLINATION_COLUMN_SPECS,
        INCLINATION_RENAMES,
        INC_HEADER,
        INC_SAMPLING_RATE_HZ,
        KEY,
        REFERENCES,
        SIGNAL_COLUMN_SPECS,
        SIGNAL_RENAMES,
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

    Every file under `datasets/Lions16/data/` must be one of the 144 Framiral `.xls` files, the
    integrated eye-tracker `.xls` file (`DATA_EYEBRAINN.xls`), or the ignored duplicate
    (`DATA_EYEBRAIN.xls`).
    """)
    return


@app.cell
def _(DATA_PATTERNS, IGNORED_FILES, con, source_dir):
    inv = ihds.inventory(
        source_dir,
        metadata=(),
        data_patterns=DATA_PATTERNS,
        ignored=IGNORED_FILES,
        recursive=True,
    )
    inventory_checks = inv.checks() + [
        ihds.Check.equal("framiral .xls files matched", 144, len(inv.groups["framiral"])),
        ihds.Check.equal("eye_tracking .xls file matched", 1, len(inv.groups["eye_tracking"])),
    ]
    sources = ihds.source_manifest(con, inv)
    mo.vstack(
        [
            con.sql(
                f"SELECT role, count(*) AS files, round(sum(bytes) / 1e6, 2) AS MB FROM {sources} GROUP BY role ORDER BY role"
            ).pl(),
            mo.md("**Left out**"),
            mo.ui.table([{"file": f, "reason": r} for f, r in inv.ignored.items()], selection=None),
            mo.ui.table(ihds.checks_table(inventory_checks), selection=None),
        ]
    )
    return inv, inventory_checks, sources


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Metadata & signals (`subjects`, `trials`, `signals`, `inclination`)

    Each of the 144 `.xls` files is read with `xlrd`, split at the blank separator row before
    `['inclinaison X', 'inclinaison Y']`, parsed from string values to `float64`, and loaded into
    `signals` (50 Hz) and `inclination` (10 Hz, mobile trials only).
    """)
    return


@app.cell
def _(
    COP_HEADER,
    COP_SAMPLING_RATE_HZ,
    EYE_TRACKING_COLUMNS,
    FILENAME_RE,
    INC_HEADER,
    INC_SAMPLING_RATE_HZ,
    con,
    inv,
):
    _subject_cats: dict[str, set[str]] = {}
    _subject_counts: dict[str, int] = {}
    _trial_rows: list[tuple[object, ...]] = []
    _bad_structure: list[str] = []

    _cop_trial_chunks: list[pa.Array] = []
    _cop_time_chunks: list[pa.Array] = []
    _cop_x_chunks: list[pa.Array] = []
    _cop_y_chunks: list[pa.Array] = []
    _weight_chunks: list[pa.Array] = []

    _inc_trial_chunks: list[pa.Array] = []
    _inc_time_chunks: list[pa.Array] = []
    _inc_x_chunks: list[pa.Array] = []
    _inc_y_chunks: list[pa.Array] = []

    for _rel in inv.groups["framiral"]:
        _fname = Path(_rel).name
        _m = FILENAME_RE.fullmatch(_fname)
        if _m is None:
            _bad_structure.append(f"{_fname}: bad filename")
            continue
        _subj, _cat, _task_raw, _plat_raw, _img_str = _m.groups()
        _trial = _fname[:-4]
        _task = _task_raw.lower()
        _plat = _plat_raw.lower()
        _img = int(_img_str)

        _wb = xlrd.open_workbook(str(inv.source_dir / _rel))
        _sh = _wb.sheet_by_index(0)
        _rows = [_sh.row_values(r) for r in range(_sh.nrows)]
        _inc_indices = [i for i, r in enumerate(_rows) if tuple(r[:2]) == INC_HEADER]
        if tuple(_rows[0]) != COP_HEADER or len(_inc_indices) != 1 or _rows[_inc_indices[0] - 1] != ["", "", ""]:
            _bad_structure.append(f"{_fname}: unexpected sheet layout")
            continue
        _idx = _inc_indices[0]
        _cop_rows = _rows[1 : _idx - 1]
        _inc_rows = _rows[_idx + 1 :]

        _cop_arr = np.array([[float(str(v).strip()) for v in r] for r in _cop_rows], dtype=np.float64)
        _n_cop = _cop_arr.shape[0]
        _cop_trial_chunks.append(pa.array([_trial] * _n_cop, type=pa.string()))
        _cop_time_chunks.append(pa.array(np.arange(_n_cop, dtype=np.float64) / COP_SAMPLING_RATE_HZ))
        _cop_x_chunks.append(pa.array(_cop_arr[:, 0]))
        _cop_y_chunks.append(pa.array(_cop_arr[:, 1]))
        _weight_chunks.append(pa.array(_cop_arr[:, 2]))

        _n_inc = len(_inc_rows)
        if _plat == "stable" and _n_inc != 0:
            _bad_structure.append(f"{_fname}: stable trial has {_n_inc} inclination rows")
        elif _plat == "mobile" and _n_inc == 0:
            _bad_structure.append(f"{_fname}: mobile trial has 0 inclination rows")
        if _n_inc > 0:
            _inc_arr = np.array([[float(str(r[0]).strip()), float(str(r[1]).strip())] for r in _inc_rows], dtype=np.float64)
            _inc_trial_chunks.append(pa.array([_trial] * _n_inc, type=pa.string()))
            _inc_time_chunks.append(pa.array(np.arange(_n_inc, dtype=np.float64) / INC_SAMPLING_RATE_HZ))
            _inc_x_chunks.append(pa.array(_inc_arr[:, 0]))
            _inc_y_chunks.append(pa.array(_inc_arr[:, 1]))

        _subject_cats.setdefault(_subj, set()).add(_cat)
        _subject_counts[_subj] = _subject_counts.get(_subj, 0) + 1
        _trial_rows.append((_trial, _subj, _cat, _task, _plat, _img, _n_cop, _n_inc))

    _multi_cat = [s for s, cats in _subject_cats.items() if len(cats) != 1]
    _subj_rows = [(s, next(iter(_subject_cats[s])), _subject_counts[s]) for s in sorted(_subject_cats)]
    con.execute("CREATE OR REPLACE TABLE subjects (subject VARCHAR, catalogue VARCHAR, n_trials BIGINT)")
    con.executemany("INSERT INTO subjects VALUES (?, ?, ?)", _subj_rows)
    subjects = "subjects"

    con.execute(
        "CREATE OR REPLACE TABLE trials ("
        "trial VARCHAR, subject VARCHAR, catalogue VARCHAR, task VARCHAR, platform VARCHAR, "
        "image BIGINT, n_samples_cop BIGINT, n_samples_inclination BIGINT)"
    )
    con.executemany("INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?, ?, ?)", _trial_rows)
    trials = "trials"

    _sig_arrow = pa.table(
        {
            "trial": pa.chunked_array(_cop_trial_chunks),
            "time": pa.chunked_array(_cop_time_chunks),
            "cop_x": pa.chunked_array(_cop_x_chunks),
            "cop_y": pa.chunked_array(_cop_y_chunks),
            "weight": pa.chunked_array(_weight_chunks),
        }
    )
    con.register("_sig_arrow", _sig_arrow)
    con.execute("CREATE OR REPLACE TABLE signals AS SELECT * FROM _sig_arrow")
    con.unregister("_sig_arrow")
    signals = "signals"

    _inc_arrow = pa.table(
        {
            "trial": pa.chunked_array(_inc_trial_chunks),
            "time": pa.chunked_array(_inc_time_chunks),
            "inclination_x": pa.chunked_array(_inc_x_chunks),
            "inclination_y": pa.chunked_array(_inc_y_chunks),
        }
    )
    con.register("_inc_arrow", _inc_arrow)
    con.execute("CREATE OR REPLACE TABLE inclination AS SELECT * FROM _inc_arrow")
    con.unregister("_inc_arrow")
    inclination = "inclination"

    # Read e(ye)BRAIN saccade/fixation eye-tracking table
    _eye_path = inv.source_dir / inv.groups["eye_tracking"][0]
    _eye_wb = xlrd.open_workbook(str(_eye_path))
    _eye_sh = _eye_wb.sheet_by_index(0)
    _eye_hdr = [_eye_sh.cell_value(0, c) for c in range(_eye_sh.ncols)]
    _expected_eye_hdr = [src for src, _ in EYE_TRACKING_COLUMNS]
    _valid_trials = {r[0] for r in _trial_rows}

    _eye_cols: dict[str, list[object]] = {
        "event_id": [],
        "trial": [],
        "trial_link_status": [],
        **{dst: [] for _, dst in EYE_TRACKING_COLUMNS},
    }
    _int_eye = {"image", "saccade_number"}
    _str_eye = {"subject", "catalogue", "viewing", "platform", "description", "direction"}
    for _r in range(1, _eye_sh.nrows):
        _eye_cols["event_id"].append(_r)
        _subj_e = str(_eye_sh.cell_value(_r, 0)).strip()
        _cat_e = str(_eye_sh.cell_value(_r, 1)).strip()
        _view_e = str(_eye_sh.cell_value(_r, 2)).strip().lower()
        _plat_e = str(_eye_sh.cell_value(_r, 3)).strip().lower()
        _img_raw = _eye_sh.cell_value(_r, 4)
        _img_e = None if _img_raw == "" else int(float(_img_raw))
        if _view_e == "fixation":
            _linked_trial = None
            _link_status = "not_applicable_fixation"
        else:
            _cand_trial = (
                f"{_subj_e}{_cat_e}_{_view_e.upper()}_{_plat_e.upper()}_I{_img_e}"
                if _img_e is not None and _view_e in ("free", "search")
                else None
            )
            if _cand_trial in _valid_trials:
                _linked_trial = _cand_trial
                _link_status = "matched"
            else:
                _linked_trial = None
                _link_status = "source_label_mismatch"
        _eye_cols["trial"].append(_linked_trial)
        _eye_cols["trial_link_status"].append(_link_status)
        _eye_cols["subject"].append(_subj_e)
        _eye_cols["catalogue"].append(_cat_e)
        _eye_cols["viewing"].append(_view_e)
        _eye_cols["platform"].append(_plat_e)
        _eye_cols["image"].append(_img_e)
        for _ci, (_, _dst) in enumerate(EYE_TRACKING_COLUMNS[5:], start=5):
            _val = _eye_sh.cell_value(_r, _ci)
            if _dst in _str_eye:
                _eye_cols[_dst].append(str(_val).strip())
            elif _dst in _int_eye:
                _eye_cols[_dst].append(None if _val == "" else int(float(_val)))
            else:
                if _val == "" or (isinstance(_val, str) and _val.strip() in ("", "-----")):
                    _eye_cols[_dst].append(None)
                else:
                    _eye_cols[_dst].append(float(_val))

    _eye_schema = pa.schema(
        [
            pa.field("event_id", pa.int64()),
            pa.field("trial", pa.string()),
            pa.field("trial_link_status", pa.string()),
            *[
                pa.field(dst, pa.string() if dst in _str_eye else (pa.int64() if dst in _int_eye else pa.float64()))
                for _, dst in EYE_TRACKING_COLUMNS
            ],
        ]
    )
    _eye_arrow = pa.table(_eye_cols, schema=_eye_schema)
    con.register("_eye_arrow", _eye_arrow)
    con.execute(
        """
        CREATE OR REPLACE TABLE eye_tracking AS
        WITH base AS (
            SELECT *,
                   abs(mean_velocity) > 1000.0 AS qc_mean_vel_gt_1000,
                   abs(max_velocity) > 1000.0 AS qc_peak_vel_gt_1000,
                   abs(max_velocity) > 2000.0 AS qc_peak_vel_gt_2000,
                   abs(max_velocity) > 10000.0 AS qc_peak_vel_gt_10000,
                   abs(saccade_amplitude) > 90.0 AS qc_amp_gt_90,
                   abs(max_velocity) < abs(mean_velocity) AS qc_peak_below_mean
            FROM _eye_arrow
        )
        SELECT *,
               (
                   coalesce(qc_mean_vel_gt_1000, false)
                   OR coalesce(qc_peak_vel_gt_1000, false)
                   OR coalesce(qc_amp_gt_90, false)
                   OR coalesce(qc_peak_below_mean, false)
               ) AS qc_any_outlier,
               list_filter(
                   [
                       CASE WHEN qc_mean_vel_gt_1000 THEN 'mean_vel_gt_1000' END,
                       CASE WHEN qc_peak_vel_gt_1000 THEN 'peak_vel_gt_1000' END,
                       CASE WHEN qc_peak_vel_gt_2000 THEN 'peak_vel_gt_2000' END,
                       CASE WHEN qc_peak_vel_gt_10000 THEN 'peak_vel_gt_10000' END,
                       CASE WHEN qc_amp_gt_90 THEN 'amp_gt_90' END,
                       CASE WHEN qc_peak_below_mean THEN 'peak_below_mean' END
                   ],
                   lambda x: x IS NOT NULL
               ) AS qc_reasons
        FROM base
        """
    )
    con.unregister("_eye_arrow")
    con.execute(
        """
        CREATE OR REPLACE TABLE trials AS
        SELECT
            t.*,
            NOT (t.task = 'search' AND coalesce(e.last_eye_ms, 999999.0) < 28000.0) AS qc_recommended_include,
            list_filter(
                [
                    CASE WHEN coalesce(e.n_eye, 0) = 0 THEN 'no_eye_events' END,
                    CASE WHEN t.task = 'search' AND coalesce(e.last_eye_ms, 999999.0) < 28000.0 THEN 'task_ended_early' END
                ],
                lambda x: x IS NOT NULL
            ) AS qc_reasons
        FROM trials AS t
        LEFT JOIN (
            SELECT trial, count(*) AS n_eye, max(saccade_end_time) AS last_eye_ms
            FROM eye_tracking
            WHERE trial IS NOT NULL
            GROUP BY trial
        ) AS e USING (trial)
        ORDER BY t.trial
        """
    )
    eye_tracking = "eye_tracking"

    parse_checks = [
        ihds.Check.equal("all 144 .xls files match expected two-block Framiral layout", [], _bad_structure),
        ihds.Check.equal("each subject has a single image catalogue", [], _multi_cat),
        ihds.Check.equal("subjects found", 12, len(_subj_rows)),
        ihds.Check.equal("trials found", 144, len(_trial_rows)),
        ihds.Check.equal("DATA_EYEBRAINN.xls headers match expected 19 columns", _expected_eye_hdr, _eye_hdr),
        ihds.Check.equal("eye_tracking rows parsed", 11007, _eye_sh.nrows - 1),
    ]
    mo.vstack(
        [
            mo.md(
                f"{con.sql(f'SELECT count(*) FROM {signals}').fetchall()[0][0]:,} COP samples (50 Hz), "
                f"{con.sql(f'SELECT count(*) FROM {inclination}').fetchall()[0][0]:,} inclination samples (10 Hz), and "
                f"{con.sql(f'SELECT count(*) FROM {eye_tracking}').fetchall()[0][0]:,} eye-tracking saccade events "
                f"read from {len(inv.data)} files."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql(f"SELECT * FROM {trials} LIMIT 5").pl(),
            con.sql(f"SELECT * FROM {eye_tracking} LIMIT 5").pl(),
        ]
    )
    return eye_tracking, inclination, parse_checks, signals, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks

    Every table uses valid lowercase `snake_case` names, keys match across `subjects`, `trials`,
    `signals` (all 144 trials at 50 Hz) and `inclination` (all 72 mobile trials at 10 Hz), with
    zero missing or non-finite values.
    """)
    return


@app.cell
def _(
    COP_SAMPLING_RATE_HZ,
    INC_SAMPLING_RATE_HZ,
    KEY,
    SUBJECT_KEY,
    TIME,
    con,
    eye_tracking,
    inclination,
    parse_checks,
    signals,
    sources,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    _mobile_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE platform = 'mobile')"
    _eye_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {eye_tracking})"
    _eye_orphan_trials = con.sql(
        f"SELECT count(*) FROM {eye_tracking} WHERE trial IS NOT NULL AND trial NOT IN (SELECT trial FROM {trials})"
    ).fetchall()[0][0]
    _link_counts = dict(
        con.sql(f"SELECT trial_link_status, count(*) FROM {eye_tracking} GROUP BY 1").fetchall()
    )
    _zero_eye_trials = [
        r[0]
        for r in con.sql(
            f"SELECT trial FROM {trials} WHERE trial NOT IN (SELECT DISTINCT trial FROM {eye_tracking} WHERE trial IS NOT NULL) ORDER BY 1"
        ).fetchall()
    ]
    _max_clock_diff = con.sql(
        f"""
        WITH c AS (SELECT trial, max(time) AS tc FROM {signals} GROUP BY 1),
             i AS (SELECT trial, max(time) AS ti FROM {inclination} GROUP BY 1)
        SELECT max(abs(tc - ti)) FROM c JOIN i USING (trial)
        """
    ).fetchall()[0][0]
    _eye_beyond_cop = con.sql(
        f"""
        WITH c AS (SELECT trial, max(time) AS tc FROM {signals} GROUP BY 1)
        SELECT count(*), count(DISTINCT e.trial)
        FROM {eye_tracking} AS e
        JOIN c USING (trial)
        WHERE (e.saccade_end_time / 1000.0) > (c.tc + 0.02)
        """
    ).fetchall()[0]
    _eye_outlier_counts = con.sql(
        f"""
        SELECT
            count(*) FILTER (WHERE qc_mean_vel_gt_1000),
            count(*) FILTER (WHERE qc_peak_vel_gt_1000),
            count(*) FILTER (WHERE qc_peak_vel_gt_2000),
            count(*) FILTER (WHERE qc_peak_vel_gt_10000),
            count(*) FILTER (WHERE qc_amp_gt_90),
            count(*) FILTER (WHERE qc_peak_below_mean)
        FROM {eye_tracking}
        """
    ).fetchall()[0]
    data_checks = (
        parse_checks
        + [
            ihds.Check.equal("eye_tracking non-null trial keys exist in trials", 0, _eye_orphan_trials),
            ihds.Check.equal(
                "eye_tracking link-status counts",
                {"matched": 10702, "not_applicable_fixation": 154, "source_label_mismatch": 151},
                _link_counts,
            ),
            ihds.Check.equal(
                "trials with 0 linked eye-tracking events documented",
                ["S01A_FREE_STABLE_I8", "S02A_SEARCH_MOBILE_I3", "S07A_SEARCH_MOBILE_I3"],
                _zero_eye_trials,
            ),
            ihds.Check(
                "cross-clock duration agreement (50 Hz COP vs 10 Hz inclination on 72 mobile trials <= 0.25 s)",
                "<= 0.25 s",
                f"{_max_clock_diff:.3f} s",
                _max_clock_diff is not None and _max_clock_diff <= 0.25,
            ),
            ihds.Check.equal(
                "LIO-01: eye events extending past max(cop.time)+20ms pinned (eye clock unverified vs COP)",
                (1787, 121),
                (int(_eye_beyond_cop[0]), int(_eye_beyond_cop[1])),
            ),
            ihds.Check.equal(
                "LIO-02: upstream eye-event outlier counts pinned (mean>1k, peak>1k/2k/10k, amp>90, peak<mean)",
                (133, 923, 174, 6, 10, 8),
                tuple(int(v) for v in _eye_outlier_counts),
            ),
        ]
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, signals)
        + ihds.check_column_names(con, inclination)
        + ihds.check_column_names(con, eye_tracking)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, subjects, _eye_subjects, SUBJECT_KEY, label="eye_tracking_subjects")
        + ihds.check_keys(con, trials, signals, KEY, label="signals")
        + ihds.check_keys(con, _mobile_trials, inclination, KEY, label="inclination")
        + ihds.check_signals(
            con,
            signals,
            key=KEY,
            time=TIME,
            sampling_rate=COP_SAMPLING_RATE_HZ,
            start_time=0.0,
            label="signals",
        )
        + ihds.check_signals(
            con,
            inclination,
            key=KEY,
            time=TIME,
            sampling_rate=INC_SAMPLING_RATE_HZ,
            start_time=0.0,
            label="inclination",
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
    COORDINATE_SYSTEM,
    COP_SAMPLING_RATE_HZ,
    DATASET,
    EYE_TRACKING_COLUMN_SPECS,
    EYE_TRACKING_RENAMES,
    INCLINATION_COLUMN_SPECS,
    INCLINATION_RENAMES,
    INC_SAMPLING_RATE_HZ,
    KEY,
    REFERENCES,
    SIGNAL_COLUMN_SPECS,
    SIGNAL_RENAMES,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
    eye_tracking,
    inclination,
    inv,
    inventory_checks,
    out_dir,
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
        "ihds_balance notebooks/lions16_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _sig_cols = ihds.column_dictionary(
        con, signals, SIGNAL_COLUMN_SPECS, source_names={v: k for k, v in SIGNAL_RENAMES.items()}
    )
    _inc_cols = ihds.column_dictionary(
        con, inclination, INCLINATION_COLUMN_SPECS, source_names={v: k for k, v in INCLINATION_RENAMES.items()}
    )
    _eye_cols = ihds.column_dictionary(
        con, eye_tracking, EYE_TRACKING_COLUMN_SPECS, source_names={v: k for k, v in EYE_TRACKING_RENAMES.items()}
    )
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "split_stacked_excel_blocks",
            "description": (
                "Split each Framiral .xls sheet at the blank separator row before 'inclinaison X' "
                "into signals.parquet (50 Hz COP + vertical load, all 144 trials) and "
                "inclination.parquet (10 Hz platform tilt, 72 mobile trials); parsed string-formatted "
                "numbers to float64."
            ),
        },
        {
            "kind": "eye_tracking_normalization",
            "description": (
                "Integrated DATA_EYEBRAINN.xls (11,007 saccade/fixation records) into "
                "eye_tracking.parquet: converted '-----' in Latence(ms) and blank cells in IMAGE "
                "and Duree Fixation to NULL, lowercased VIEWING and CONDITION to match trials, "
                "and linked trial when matching trials.trial with explicit trial_link_status "
                "('matched', 'not_applicable_fixation' for 154 FIXATION rows, or 'source_label_mismatch' "
                "for 2 source label discrepancies: S02A_SEARCH_STABLE_I3 and S02B_SEARCH_MOBILE_I7)."
            ),
        },
        {
            "kind": "column_renaming",
            "description": (
                "Normalized French Framiral and e(ye)BRAIN headers to unit-free lowercase "
                "snake_case; original headers are preserved in source_name."
            ),
            "tables": {
                "signals": SIGNAL_RENAMES,
                "inclination": INCLINATION_RENAMES,
                "eye_tracking": EYE_TRACKING_RENAMES,
            },
        },
        {
            "kind": "reconstructed_time_columns",
            "description": (
                "Generated explicit time columns at 50 Hz (signals.parquet) and 10 Hz "
                "(inclination.parquet) because the Framiral .xls exports omit timestamps."
            ),
        },
        {
            "kind": "metadata_from_filenames",
            "description": "Derived subjects.parquet (12 subjects) and trials.parquet (144 trials) from S<id><cat>_<task>_<platform>_I<img>.xls filenames.",
        },
        {
            "kind": "excluded_files",
            "description": "Excluded byte-identical duplicate copy of DATA_EYEBRAINN.xls.",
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
                con, trials, _sd / "trials.parquet", order_by=[SUBJECT_KEY, "image"], metadata=_metadata
            ),
            "signals": ihds.write_parquet(
                con, signals, _sd / "signals.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "inclination": ihds.write_parquet(
                con, inclination, _sd / "inclination.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "eye_tracking": ihds.write_parquet(
                con, eye_tracking, _sd / "eye_tracking.parquet", order_by=["event_id"], metadata=_metadata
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
            producer="ihds_balance notebooks/lions16_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant index and visual stimulus catalogue derived from filenames (12 subjects).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Trial index and 2x2 task x platform conditions parsed from filenames (144 trials).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": f"Framiral COP (mm) and vertical load (kg) at {COP_SAMPLING_RATE_HZ} Hz across all 144 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": COP_SAMPLING_RATE_HZ,
                    "columns": _sig_cols,
                },
                "inclination": {
                    "description": f"Framiral platform tilt angles (deg) at {INC_SAMPLING_RATE_HZ} Hz across the 72 mobile trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": INC_SAMPLING_RATE_HZ,
                    "columns": _inc_cols,
                },
                "eye_tracking": {
                    "description": (
                        "Derived e(ye)BRAIN saccade events (with associated fixation_duration fields; no separate blink "
                        "records) from DATA_EYEBRAINN.xls (11,007 rows). Eye-event clock synchronization with Framiral "
                        "COP is UNVERIFIED (1,787 matched events across 121 trials end past max(cop.time)+20 ms, up to "
                        "36.998 s vs 30.54-30.60 s COP; LIO-01). Severe upstream outliers preserved verbatim and "
                        "flagged via qc_* columns (LIO-02)."
                    ),
                    "clock_sync_status": "unverified",
                    "primary_key": ["event_id"],
                    "foreign_keys": [
                        {"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]},
                        {"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY], "allow_nulls": True},
                    ],
                    "columns": _eye_cols,
                },
                "sources": {
                    "description": "Inventory of all 145 source .xls files (144 Framiral + DATA_EYEBRAINN.xls), with byte size and SHA-256 digest.",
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

    The folder opens directly with `readdata.Release`, reproducing the higher medio-lateral COP
    range in `free` + `mobile` reported in Lions et al. (2016).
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
        -- Mean COP range (mm) by visual task and platform condition
        SELECT t.task, t.platform, count(*) AS trials,
               round(avg(s.range_x), 2) AS mean_ml_range_mm,
               round(avg(s.range_y), 2) AS mean_ap_range_mm
        FROM trials AS t
        JOIN (
            SELECT trial,
                   max(cop_x) - min(cop_x) AS range_x,
                   max(cop_y) - min(cop_y) AS range_y
            FROM signals
            GROUP BY trial
        ) AS s USING (trial)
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
