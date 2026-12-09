import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="funato16 integration")

with app.setup:
    import os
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
    # ihds_balance: integration of the `funato16` dataset

    **Integration** gathers all files of one dataset into typed, validated Parquet tables while
    keeping raw signal values, sampling rate and coordinate system unchanged. To make access
    uniform across SQL, Python, R and MATLAB, column names use unit-free lowercase `snake_case`,
    and every modification—along with source units, coordinate/axis conventions and checksums—is
    recorded in `metadata.json`. **Harmonization** is a later step.

    > Funato T, Aoi S, Tomita N, Tsuchiya K (2016) Smooth enlargement of human standing sway by
    > instability due to weak reaction floor and noise. *Royal Society Open Science*, 3:150570.
    > <https://doi.org/10.1098/rsos.150570>
    > Data (Dryad, 2015): <https://doi.org/10.5061/dryad.40j0j>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/funato16_integration.py              # interactive
    uv run python notebooks/funato16_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/funato16_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/funato16_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Funato15/data` in the repository (a local link to the dataset
    collection), from `$IHDS_DATASETS/Funato15/data`, or from `--datasets`. Outputs go to
    `data/integrated/funato16/`, which git ignores, or to `<--out>/funato16/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Sagittal-plane (anterior-posterior) center-of-pressure (COP) recordings from **9 healthy young
    adults** (`A`–`I`; 8 men, 1 woman; 21–25 years, height 153–180 cm, mass 42–76 kg) standing
    quietly for **360 s** per trial with eyes closed, arms crossed in front of the chest, legs at
    shoulder width, and sound-muffling ear protection.

    - **Conditions:** two floor stabilities — a **fixed** floor (`fixedFloor.xlsx`) and a 1-DOF
      sagittal **rotational** floor (`rotFloor.xlsx`) supported by four springs (10 N/mm each,
      roughly halving ankle-to-floor reaction torque).
    - **Trials:** subjects `A`–`F` completed 4 trials per floor condition (columns 1–24); subjects
      `G`–`I` completed 3 trials per floor condition (columns 25–33), giving **33 trials per floor
      (66 trials total)**.
    - **Signals:** measured on a Tec Gihan TF-4060-A force plate at **200 Hz** (72,000 samples per
      360 s trial, 4,752,000 samples total), stored in headerless `Sheet1` of each workbook in
      **millimeters (`mm`)**.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | 9 participants (`A`–`I`) and `n_trials_per_floor` (`4` or `3`) |
    | `trials.parquet` | trial | `trial` | 66 trials (`trial`, `subject`, `floor`, `rep`, `source_column`) mapped from the README column specification |
    | `signals.parquet` | sample | `(trial, time)` | Sagittal (anterior-posterior) COP (`mm`) at 200 Hz (4,752,000 rows) |
    | `sources.parquet` | source file | `file` | Name, role, byte size and SHA-256 of both READMEs and both `.xlsx` workbooks |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes), coordinate conventions and every modification from source |

    **Changes relative to the source:** none to numerical signal values, sampling rate (200 Hz) or
    units (`mm`). Wide 33-column Excel sheets are unpivoted into long `(trial, time, cop_ap)` form
    using the subject-to-column mapping in `README_for_*Floor.txt`, an explicit 200 Hz `time`
    column (`0.000` to `359.995` s) is generated, empty `Sheet2`/`Sheet3` tabs are ignored after
    verifying they are empty, and rows are sorted deterministically.
    """)
    return


@app.cell
def _():
    DATASET = "funato16"
    SOURCE_FOLDER = "Funato15"
    REFERENCES = {
        "article": "https://doi.org/10.1098/rsos.150570",
        "data": "https://doi.org/10.5061/dryad.40j0j",
    }
    METADATA_FILES = ("README_for_fixedFloor.txt", "README_for_rotFloor.txt")
    DATA_PATTERNS = {
        "fixed": r"fixedFloor\.xlsx",
        "rotational": r"rotFloor\.xlsx",
    }
    # Subject-to-column mapping from README_for_fixedFloor.txt and README_for_rotFloor.txt (1-based)
    SUBJECT_COLUMN_RANGES = [
        ("A", 1, 4),
        ("B", 5, 8),
        ("C", 9, 12),
        ("D", 13, 16),
        ("E", 17, 20),
        ("F", 21, 24),
        ("G", 25, 27),
        ("H", 28, 30),
        ("I", 31, 33),
    ]
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 200
    SAMPLES_PER_TRIAL = 72000  # 360 s at 200 Hz
    EXPECTED_COLUMNS_PER_SHEET = 33

    COORDINATE_SYSTEM = {
        "convention": "Tec Gihan TF-4060-A force plate sagittal axis (1D anterior-posterior COP, unchanged)",
        "axes": {
            "ap": "sagittal (anterior-posterior) direction along the force plate / rotational floor",
        },
        "origin": "force platform reference origin",
        "measurement_modality": "force_plate_cop_1d",
        "notes": (
            "Only 1D sagittal (anterior-posterior) COP in mm is published in the Dryad Excel "
            "workbooks (no medio-lateral COP or force channels). Standing posture: eyes closed, "
            "arms crossed in front of chest, feet at shoulder width, sound-muffling ear protection. "
            "Caveat: in the rotational-floor condition, 200 Hz rotary-encoder floor tilt was recorded "
            "during the study but is NOT included in the Dryad deposit, and the force plate's exact "
            "mounting offset relative to the rotating platform axis is unstated."
        ),
    }
    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant code from README_for_*Floor.txt ('A' through 'I')."},
        "n_trials_per_floor": {"description": "Number of 360 s trials per floor condition (4 for A..F, 3 for G..I).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier (<subject>_<floor>_<rep>, e.g. 'A_fixed_1')."},
        "subject": {"description": "Participant code matching subjects.subject ('A' through 'I')."},
        "floor": {"description": "Floor stability condition ('fixed' from fixedFloor.xlsx or 'rotational' from rotFloor.xlsx)."},
        "rep": {"description": "Trial repetition number within subject and floor condition (1..4 or 1..3).", "unit": "1"},
        "source_column": {"description": "1-based column index (1..33) in Sheet1 of the source Excel workbook.", "unit": "1"},
        "qc_recommended_include": {"description": "True for all 66 valid 360 s trials (H-2')."},
        "qc_reasons": {"description": "List of enumerated QC tags from catalog/qc_reasons.json (empty for all trials)."},
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at 200 Hz (0.000 to 359.995 s).", "unit": "s"},
        "cop_ap": {"description": "Sagittal (anterior-posterior) center-of-pressure position.", "unit": "mm", "axis": "ap"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file name inside datasets/Funato15/data/."},
        "role": {"description": "File role in integration ('metadata', 'fixed', or 'rotational')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        EXPECTED_COLUMNS_PER_SHEET,
        KEY,
        METADATA_FILES,
        REFERENCES,
        SAMPLES_PER_TRIAL,
        SAMPLING_RATE_HZ,
        SIGNAL_COLUMN_SPECS,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        SUBJECT_COLUMN_RANGES,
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

    Every file in `datasets/Funato15/data/` must be one of the two READMEs or the two floor Excel
    workbooks (`fixedFloor.xlsx`, `rotFloor.xlsx`).
    """)
    return


@app.cell
def _(DATA_PATTERNS, METADATA_FILES, con, source_dir):
    inv = ihds.inventory(
        source_dir, metadata=METADATA_FILES, data_patterns=DATA_PATTERNS
    )
    inventory_checks = inv.checks()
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
    ## 2. Metadata & signals (`subjects`, `trials`, `signals`)

    `Sheet1` of `fixedFloor.xlsx` and `rotFloor.xlsx` (each 72,000 × 33) are loaded with
    `openpyxl`, verified to have empty `Sheet2`/`Sheet3` tabs, and unpivoted into `(trial, time,
    cop_ap)` using the subject-column ranges from the READMEs.
    """)
    return


@app.cell
def _(
    EXPECTED_COLUMNS_PER_SHEET,
    SAMPLES_PER_TRIAL,
    SAMPLING_RATE_HZ,
    SUBJECT_COLUMN_RANGES,
    con,
    inv,
):
    _subj_rows = [(s, end - start + 1) for s, start, end in SUBJECT_COLUMN_RANGES]
    con.execute("CREATE OR REPLACE TABLE subjects (subject VARCHAR, n_trials_per_floor BIGINT)")
    con.executemany("INSERT INTO subjects VALUES (?, ?)", _subj_rows)
    subjects = "subjects"

    _col_to_meta: dict[int, tuple[str, int]] = {}
    for _subj, _start, _end in SUBJECT_COLUMN_RANGES:
        for _rep, _col in enumerate(range(_start, _end + 1), start=1):
            _col_to_meta[_col] = (_subj, _rep)

    _time_vec = np.arange(SAMPLES_PER_TRIAL, dtype=np.float64) / SAMPLING_RATE_HZ
    _trial_rows: list[tuple[object, ...]] = []
    _trial_chunks: list[pa.Array] = []
    _time_chunks: list[pa.Array] = []
    _cop_chunks: list[pa.Array] = []
    _shape_checks: list[ihds.Check] = []
    _extra_sheet_cells = 0

    for _floor in ("fixed", "rotational"):
        _fname = inv.groups[_floor][0]
        _wb = openpyxl.load_workbook(inv.source_dir / _fname, read_only=True, data_only=True)
        for _sheet in _wb.sheetnames:
            if _sheet != "Sheet1":
                for _r in _wb[_sheet].iter_rows(values_only=True):
                    _extra_sheet_cells += sum(1 for v in _r if v is not None)
        _arr = np.array(list(_wb["Sheet1"].iter_rows(values_only=True)), dtype=np.float64)
        _wb.close()
        _shape_checks.append(
            ihds.Check.equal(
                f"{_fname} Sheet1 shape",
                (SAMPLES_PER_TRIAL, EXPECTED_COLUMNS_PER_SHEET),
                _arr.shape,
            )
        )
        for _col_idx in range(1, _arr.shape[1] + 1):
            _subj, _rep = _col_to_meta[_col_idx]
            _trial = f"{_subj}_{_floor}_{_rep}"
            _trial_rows.append((_trial, _subj, _floor, _rep, _col_idx, True, []))
            _trial_chunks.append(pa.array([_trial] * _arr.shape[0], type=pa.string()))
            _time_chunks.append(pa.array(_time_vec))
            _cop_chunks.append(pa.array(_arr[:, _col_idx - 1]))

    con.execute(
        "CREATE OR REPLACE TABLE trials ("
        "trial VARCHAR, subject VARCHAR, floor VARCHAR, rep BIGINT, source_column BIGINT, "
        "qc_recommended_include BOOLEAN, qc_reasons VARCHAR[])"
    )
    con.executemany("INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?, ?)", _trial_rows)
    trials = "trials"

    _sig_arrow = pa.table(
        {
            "trial": pa.chunked_array(_trial_chunks),
            "time": pa.chunked_array(_time_chunks),
            "cop_ap": pa.chunked_array(_cop_chunks),
        }
    )
    con.register("_sig_arrow", _sig_arrow)
    con.execute("CREATE OR REPLACE TABLE signals AS SELECT * FROM _sig_arrow")
    con.unregister("_sig_arrow")
    signals = "signals"

    parse_checks = _shape_checks + [
        ihds.Check.equal("non-Sheet1 Excel tabs are empty", 0, _extra_sheet_cells),
        ihds.Check.equal("total trials (33 fixed + 33 rotational)", 66, len(_trial_rows)),
    ]
    mo.vstack(
        [
            mo.md(f"{con.sql(f'SELECT count(*) FROM {signals}').fetchall()[0][0]:,} samples read from 2 workbooks."),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql(f"SELECT * FROM {trials} LIMIT 5").pl(),
            con.sql(f"SELECT * FROM {signals} LIMIT 5").pl(),
        ]
    )
    return parse_checks, signals, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks

    Every table uses valid lowercase `snake_case` names, keys match across `subjects`, `trials` and
    `signals`, and every trial has 72,000 finite samples at 200 Hz starting at `time = 0.0` s.
    """)
    return


@app.cell
def _(
    KEY,
    SAMPLES_PER_TRIAL,
    SAMPLING_RATE_HZ,
    SUBJECT_KEY,
    TIME,
    con,
    parse_checks,
    signals,
    sources,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    data_checks = (
        parse_checks
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, signals)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, signals, KEY, label="signals")
        + ihds.check_signals(
            con,
            signals,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            samples_per_key=SAMPLES_PER_TRIAL,
            start_time=0.0,
            label="signals",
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
    DATASET,
    KEY,
    REFERENCES,
    SAMPLING_RATE_HZ,
    SIGNAL_COLUMN_SPECS,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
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
        "ihds_balance notebooks/funato16_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _sig_cols = ihds.column_dictionary(con, signals, SIGNAL_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "unpivot_excel_sheets",
            "description": (
                "Unpivoted the 33 headerless columns of Sheet1 in fixedFloor.xlsx and rotFloor.xlsx "
                "into long (trial, time, cop_ap) form using the subject-to-column mapping documented "
                "in README_for_fixedFloor.txt and README_for_rotFloor.txt; verified Sheet2 and Sheet3 are empty."
            ),
        },
        {
            "kind": "reconstructed_time_column",
            "description": "Generated an explicit time column at 200 Hz (0.000 to 359.995 s) from the documented 360 s duration and 200 Hz rate.",
        },
        {
            "kind": "row_ordering",
            "description": "Sorted subjects by subject, trials by (subject, floor, rep), signals by (trial, time), and sources by (role, file).",
        },
    ]

    with ihds.ReleaseStaging(out_dir) as _staging:
        _sd = _staging.stage_dir
        written = {
            "subjects": ihds.write_parquet(
                con, subjects, _sd / "subjects.parquet", order_by=[SUBJECT_KEY], metadata=_metadata
            ),
            "trials": ihds.write_parquet(
                con, trials, _sd / "trials.parquet", order_by=[SUBJECT_KEY, "floor", "rep"], metadata=_metadata
            ),
            "signals": ihds.write_parquet(
                con, signals, _sd / "signals.parquet", order_by=[KEY, TIME], metadata=_metadata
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
            producer="ihds_balance notebooks/funato16_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant index and trial count per floor condition from README_for_*Floor.txt (9 subjects).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Trial index mapping each Excel column (1..33) to subject, floor condition and repetition (66 trials).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": f"Sagittal (anterior-posterior) COP (mm) at {SAMPLING_RATE_HZ} Hz (4,752,000 samples).",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _sig_cols,
                },
                "sources": {
                    "description": "Inventory of both READMEs and both Excel workbooks, with byte size and SHA-256 digest.",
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

    The folder opens directly with `readdata.Release`, reproducing the ±22.6 mm (fixed) vs.
    ±41.0 mm (rotational) COP sway ranges reported in Funato et al. (2016).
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
        -- Mean COP range and half-range (mm) by floor condition (paper reports ±22.6 vs ±41.0 mm)
        SELECT t.floor, count(*) AS trials,
               round(avg(s.range_ap), 2) AS mean_range_mm,
               round(avg(s.range_ap) / 2, 2) AS mean_half_range_mm
        FROM trials AS t
        JOIN (
            SELECT trial, max(cop_ap) - min(cop_ap) AS range_ap
            FROM signals
            GROUP BY trial
        ) AS s USING (trial)
        GROUP BY t.floor
        ORDER BY t.floor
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
