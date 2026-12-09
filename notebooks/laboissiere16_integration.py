import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="laboissiere16 integration")

with app.setup:
    import csv
    import hashlib
    import io
    import os
    import re
    import zipfile
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    import pyarrow as pa
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `laboissiere16` dataset

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping raw signal values, sampling rates and coordinate system unchanged. To make access
    uniform across SQL, Python, R and MATLAB, column names use unit-free lowercase `snake_case`,
    and every modification—along with source units, coordinate/axis conventions and original headers—
    is recorded in `metadata.json`. **Harmonization** is a later step.

    > Laboissière R, Letievant JC, Ionescu E, Barraud PA, Mazzuca M, Cian C (2015) Relationship
    > between spectral characteristics of spontaneous postural sway and motion sickness
    > susceptibility. *PLOS ONE*, 10(12):e0144466. <https://doi.org/10.1371/journal.pone.0144466>
    >
    > Dryad dataset (CC0 1.0): <https://doi.org/10.5061/dryad.c1jr3>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/laboissiere16_integration.py              # interactive
    uv run python notebooks/laboissiere16_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/laboissiere16_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/laboissiere16_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Laboissiere16/data` in the repository (a local link to the
    dataset collection), from `$IHDS_DATASETS/Laboissiere16/data`, or from `--datasets`. Outputs go
    to `data/integrated/laboissiere16/`, which git ignores, or to `<--out>/laboissiere16/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Spontaneous quiet-standing posturography from **67 healthy adult participants** across two
    separate experiments (30 s per trial at **100 Hz**, 3,000 samples per trial, **110 trials
    total**):

    - **Experiment 1 (`Exp1`, 43 participants, 86 trials):** bipedal quiet standing with **eyes open**
      (`oe`) and **eyes closed** (`ce`), accompanied by `age`, `sex`, and Motion Sickness
      Susceptibility Questionnaire adult subscore (`MSB`).
    - **Experiment 2 (`Exp2`, 24 participants, 24 trials):** bipedal quiet standing with **eyes
      open** only (`oe`), accompanied by `age` and Simulator Sickness Questionnaire scores (`SSQ`,
      `nausea`, `visuomotor`, `disorientation`).
    - Because `Exp1` and `Exp2` reuse numeric codes (`S1`, `S2`, ...) for different individuals,
      participant IDs are prefixed by experiment (`exp1_S01`..`exp1_S51`, `exp2_S01`..`exp2_S34`),
      with the raw label preserved in `source_subject`.
    - **Signals (`time`, `CoP.AP`, `CoP.ML`):** `time` is stored in **milliseconds** (`0, 10, ...,
      29990 ms` at 100 Hz) and COP coordinates in **millimeters** (`mm`), preserved verbatim without
      unit conversion.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | 67 participants (`exp1_S01`..`exp2_S34`) with demographics and motion-sickness scores (`msb`, `ssq`, `nausea`, `visuomotor`, `disorientation`) |
    | `trials.parquet` | trial | `trial` | 110 quiet-standing trials (`exp1_S01_oe`..`exp2_S34_oe`) with `experiment`, `vision`, `n_samples`, `source_file` |
    | `signals.parquet` | sample | `(trial, time)` | 100 Hz posturography (`time` in `ms`, `cop_ap` and `cop_ml` in `mm`; 330,000 rows) |
    | `sources.parquet` | source file | `file` | Relative path, role, byte size and SHA-256 of all 112 unpacked CSV files + `README.pdf` |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes, `source_name`), conventions and modifications |

    **Changes relative to the source:** none to numerical signal values, units (`ms`, `mm`), or
    sampling rate (`100 Hz`). Headers (`time`, `CoP.AP`, `CoP.ML`, `MSB`, `SSQ`) are normalized to
    unit-free lowercase `snake_case`, experiment prefixes and zero-padding disambiguate `Exp1` and
    `Exp2` participant IDs, and the Dryad zip wrapper (`doi_10_5061_dryad_c1jr3__v20161130.zip`) is
    excluded from `sources` since its extracted contents are hashed individually.
    """)
    return


@app.cell
def _():
    DATASET = "laboissiere16"
    SOURCE_FOLDER = "Laboissiere16"
    REFERENCES = {
        "data": "https://doi.org/10.5061/dryad.c1jr3",
        "article": "https://doi.org/10.1371/journal.pone.0144466",
    }
    METADATA_FILES = (
        "support-info/README.pdf",
        "support-info/Exp1/exp1-subject-data.csv",
        "support-info/Exp2/exp2-subject-data.csv",
    )
    DATA_PATTERNS = {
        "exp1": r"support-info/Exp1/exp1-S\d+-(?:oe|ce)\.csv",
        "exp2": r"support-info/Exp2/exp2-S\d+\.csv",
    }
    IGNORED_FILES = {
        "doi_10_5061_dryad_c1jr3__v20161130.zip": "Dryad download archive containing posturography-ms-data.zip (unpacked into support-info/)",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 100
    EXPECTED_HEADER = '"time","CoP.AP","CoP.ML"'

    EXP1_RE = re.compile(r"^support-info/Exp1/exp1-(S(\d+))-(oe|ce)\.csv$")
    EXP2_RE = re.compile(r"^support-info/Exp2/exp2-(S(\d+))\.csv$")

    SIGNAL_RENAMES = {
        "time": "time",
        "CoP.AP": "cop_ap",
        "CoP.ML": "cop_ml",
    }
    COORDINATE_SYSTEM = {
        "convention": "Force platform COP coordinates (source axes and signs, unchanged)",
        "axes": {
            "cop_ap": "antero-posterior center of pressure displacement (source: CoP.AP)",
            "cop_ml": "medio-lateral center of pressure displacement (source: CoP.ML)",
        },
        "origin": "Force platform center (source coordinates)",
        "notes": (
            "Each trial spans 30 s at 100 Hz (3,000 samples). Source timestamps are stored in "
            "milliseconds (0, 10, ..., 29990 ms) and COP coordinates in millimeters (mm); both "
            "are preserved verbatim. Per Laboissiere et al. (2015, PLOS ONE), source COP signals "
            "were low-pass filtered at 10 Hz with a 2nd-order filter prior to deposit; Exp2 "
            "comprised all-male participants per the article text, whereas exp2-subject-data.csv "
            "omits a sex column (kept NULL in subjects.sex without backfilling)."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Unique experiment-prefixed, zero-padded participant ID (exp1_S01..exp2_S34)."},
        "experiment": {"description": "Experiment identifier ('exp1' or 'exp2')."},
        "source_subject": {"description": "Original subject label within experiment CSV (S1..S51)."},
        "age": {"description": "Participant age.", "unit": "a"},
        "sex": {"description": "Participant sex ('F' or 'M' in Exp1; NULL in Exp2 because exp2-subject-data.csv omits sex, although the PLOS ONE article notes Exp2 recruited males only)."},
        "msb": {"description": "Adult subscore of Motion Sickness Susceptibility Questionnaire (Exp1 only; NULL in Exp2).", "unit": "1", "source_name": "MSB"},
        "ssq": {"description": "Simulator Sickness Questionnaire total score (Exp2 only; NULL in Exp1).", "unit": "1", "source_name": "SSQ"},
        "nausea": {"description": "SSQ nausea subscale (Exp2 only; NULL in Exp1).", "unit": "1"},
        "visuomotor": {"description": "SSQ visuomotor/oculomotor subscale (Exp2 only; NULL in Exp1).", "unit": "1"},
        "disorientation": {"description": "SSQ disorientation subscale (Exp2 only; NULL in Exp1).", "unit": "1"},
        "n_trials": {"description": "Number of quiet-standing trials (2 in Exp1, 1 in Exp2).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<oe|ce>)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "experiment": {"description": "Experiment identifier ('exp1' or 'exp2')."},
        "vision": {"description": "Visual condition ('open' for oe / Exp2; 'closed' for ce)."},
        "n_samples": {"description": "Number of 100 Hz samples (3,000).", "unit": "1"},
        "qc_recommended_include": {"description": "True for all 110 valid 30 s trials (H-2')."},
        "qc_reasons": {"description": "List of enumerated QC tags from catalog/qc_reasons.json (empty for all trials)."},
        "source_file": {"description": "Relative path of the source CSV file in datasets/Laboissiere16/data/."},
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Elapsed time since trial start in milliseconds (0..29990 ms at 100 Hz).", "unit": "ms"},
        "cop_ap": {"description": "Antero-posterior center of pressure position.", "unit": "mm", "axis": "ap"},
        "cop_ml": {"description": "Medio-lateral center of pressure position.", "unit": "mm", "axis": "ml"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Laboissiere16/data/."},
        "role": {"description": "File role in integration ('metadata', 'exp1', or 'exp2')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        EXP1_RE,
        EXP2_RE,
        EXPECTED_HEADER,
        IGNORED_FILES,
        KEY,
        METADATA_FILES,
        REFERENCES,
        SAMPLING_RATE_HZ,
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
    """)
    return


@app.cell
def _(DATA_PATTERNS, IGNORED_FILES, METADATA_FILES, con, source_dir):
    inv = ihds.inventory(
        source_dir,
        metadata=METADATA_FILES,
        data_patterns=DATA_PATTERNS,
        ignored=IGNORED_FILES,
        recursive=True,
    )
    sources = ihds.source_manifest(con, inv)
    # Cross-check all 113 extracted files against the Dryad archive when present
    _dryad_zip = source_dir / "doi_10_5061_dryad_c1jr3__v20161130.zip"
    _zip_mismatches: list[str] = []
    if _dryad_zip.is_file():
        _src_hashes = dict(con.sql(f"SELECT file, sha256 FROM {sources}").fetchall())
        _inner_hashes: dict[str, str] = {}
        with zipfile.ZipFile(_dryad_zip) as _outer:
            with zipfile.ZipFile(io.BytesIO(_outer.read("posturography-ms-data.zip"))) as _inner:
                for _m in _inner.namelist():
                    if not _m.endswith("/"):
                        _inner_hashes[_m] = hashlib.sha256(_inner.read(_m)).hexdigest()
        for _rel, _sha in sorted(_src_hashes.items()):
            if _inner_hashes.get(_rel) != _sha:
                _zip_mismatches.append(_rel)
        for _rel in sorted(set(_inner_hashes) - set(_src_hashes)):
            _zip_mismatches.append(f"unextracted:{_rel}")

    inventory_checks = inv.checks() + [
        ihds.Check.equal("Exp1 trial CSV files matched", 86, len(inv.groups["exp1"])),
        ihds.Check.equal("Exp2 trial CSV files matched", 24, len(inv.groups["exp2"])),
        ihds.Check.equal("all 113 extracted files match Dryad archive byte-for-byte", [], _zip_mismatches),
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
    ## 2. Metadata & signals (`subjects`, `trials`, `signals`)
    """)
    return


@app.cell
def _(EXP1_RE, EXP2_RE, EXPECTED_HEADER, con, inv, source_dir):
    _subj_rows: list[dict[str, object]] = []
    with (source_dir / "support-info/Exp1/exp1-subject-data.csv").open("r", encoding="utf-8-sig", newline="") as _fh:
        for _r in csv.DictReader(_fh):
            _raw_s = _r["subject"].strip()
            _sid = f"exp1_S{int(_raw_s[1:]):02d}"
            _subj_rows.append(
                {
                    "subject": _sid,
                    "experiment": "exp1",
                    "source_subject": _raw_s,
                    "age": float(_r["age"]),
                    "sex": _r["sex"].strip(),
                    "msb": float(_r["MSB"]),
                    "ssq": None,
                    "nausea": None,
                    "visuomotor": None,
                    "disorientation": None,
                    "n_trials": 2,
                }
            )
    with (source_dir / "support-info/Exp2/exp2-subject-data.csv").open("r", encoding="utf-8-sig", newline="") as _fh:
        for _r in csv.DictReader(_fh):
            _raw_s = _r["subject"].strip()
            _sid = f"exp2_S{int(_raw_s[1:]):02d}"
            _subj_rows.append(
                {
                    "subject": _sid,
                    "experiment": "exp2",
                    "source_subject": _raw_s,
                    "age": float(_r["age"]),
                    "sex": None,
                    "msb": None,
                    "ssq": float(_r["SSQ"]),
                    "nausea": float(_r["nausea"]),
                    "visuomotor": float(_r["visuomotor"]),
                    "disorientation": float(_r["disorientation"]),
                    "n_trials": 1,
                }
            )

    _bad_headers: list[str] = []
    _map_rows: list[tuple[str, str, str, str, str, str]] = []
    _trials_per_subj: dict[str, int] = {}
    for _rel in sorted(inv.groups["exp1"]):
        _m = EXP1_RE.match(_rel)
        if _m is None:
            raise ValueError(f"Unexpected Exp1 file: {_rel}")
        _subj = f"exp1_S{int(_m.group(2)):02d}"
        _cond = _m.group(3)
        _vis = "open" if _cond == "oe" else "closed"
        _tid = f"{_subj}_{_cond}"
        _abs = (source_dir / _rel).as_posix()
        with (source_dir / _rel).open("r", encoding="utf-8-sig") as _fh:
            _hdr = _fh.readline().strip()
            if _hdr != EXPECTED_HEADER:
                _bad_headers.append(f"{_rel}: {_hdr!r}")
        _map_rows.append((_abs, _rel, _tid, _subj, "exp1", _vis))
        _trials_per_subj[_subj] = _trials_per_subj.get(_subj, 0) + 1

    for _rel in sorted(inv.groups["exp2"]):
        _m = EXP2_RE.match(_rel)
        if _m is None:
            raise ValueError(f"Unexpected Exp2 file: {_rel}")
        _subj = f"exp2_S{int(_m.group(2)):02d}"
        _tid = f"{_subj}_oe"
        _abs = (source_dir / _rel).as_posix()
        with (source_dir / _rel).open("r", encoding="utf-8-sig") as _fh:
            _hdr = _fh.readline().strip()
            if _hdr != EXPECTED_HEADER:
                _bad_headers.append(f"{_rel}: {_hdr!r}")
        _map_rows.append((_abs, _rel, _tid, _subj, "exp2", "open"))
        _trials_per_subj[_subj] = _trials_per_subj.get(_subj, 0) + 1

    for _sr in _subj_rows:
        _sr["n_trials"] = _trials_per_subj.get(str(_sr["subject"]), 0)
    _subj_arrow = pa.table(
        {
            "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
            "experiment": pa.array([r["experiment"] for r in _subj_rows], type=pa.string()),
            "source_subject": pa.array([r["source_subject"] for r in _subj_rows], type=pa.string()),
            "age": pa.array([r["age"] for r in _subj_rows], type=pa.float64()),
            "sex": pa.array([r["sex"] for r in _subj_rows], type=pa.string()),
            "msb": pa.array([r["msb"] for r in _subj_rows], type=pa.float64()),
            "ssq": pa.array([r["ssq"] for r in _subj_rows], type=pa.float64()),
            "nausea": pa.array([r["nausea"] for r in _subj_rows], type=pa.float64()),
            "visuomotor": pa.array([r["visuomotor"] for r in _subj_rows], type=pa.float64()),
            "disorientation": pa.array([r["disorientation"] for r in _subj_rows], type=pa.float64()),
            "n_trials": pa.array([r["n_trials"] for r in _subj_rows], type=pa.int64()),
        }
    )
    con.register("_subj_arrow", _subj_arrow)
    con.execute("CREATE OR REPLACE TABLE subjects AS SELECT * FROM _subj_arrow ORDER BY subject")
    con.unregister("_subj_arrow")
    subjects = "subjects"

    _map_arrow = pa.table(
        {
            "abs_path": pa.array([r[0] for r in _map_rows], type=pa.string()),
            "source_file": pa.array([r[1] for r in _map_rows], type=pa.string()),
            "trial": pa.array([r[2] for r in _map_rows], type=pa.string()),
            "subject": pa.array([r[3] for r in _map_rows], type=pa.string()),
            "experiment": pa.array([r[4] for r in _map_rows], type=pa.string()),
            "vision": pa.array([r[5] for r in _map_rows], type=pa.string()),
        }
    )
    con.register("_file_map", _map_arrow)

    con.execute(
        """
        CREATE OR REPLACE TABLE signals AS
        SELECT
            m.trial,
            r.time AS time,
            r."CoP.AP" AS cop_ap,
            r."CoP.ML" AS cop_ml
        FROM read_csv(
            ?,
            filename = true,
            header = true,
            columns = {'time': 'DOUBLE', 'CoP.AP': 'DOUBLE', 'CoP.ML': 'DOUBLE'}
        ) AS r
        JOIN _file_map AS m ON r.filename = m.abs_path
        """,
        [[r[0] for r in _map_rows]],
    )
    signals = "signals"

    con.execute(
        """
        CREATE OR REPLACE TABLE trials AS
        SELECT
            m.trial,
            m.subject,
            m.experiment,
            m.vision,
            s.n_samples,
            TRUE AS qc_recommended_include,
            CAST([] AS VARCHAR[]) AS qc_reasons,
            m.source_file
        FROM _file_map AS m
        JOIN (SELECT trial, count(*)::BIGINT AS n_samples FROM signals GROUP BY trial) AS s USING (trial)
        ORDER BY m.trial
        """
    )
    con.unregister("_file_map")
    trials = "trials"

    parse_checks = [
        ihds.Check.equal("all 110 CSVs match exact header", [], _bad_headers),
        ihds.Check.equal("subjects found (43 Exp1 + 24 Exp2)", 67, len(_subj_rows)),
        ihds.Check.equal("trials found (86 Exp1 + 24 Exp2)", 110, len(_map_rows)),
    ]
    mo.vstack(
        [
            mo.md(
                f"{con.sql('SELECT count(*) FROM signals').fetchall()[0][0]:,} samples (100 Hz, time in ms) "
                f"read from {len(_map_rows)} trials across {len(_subj_rows)} subjects."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT * FROM trials LIMIT 5").pl(),
        ]
    )
    return parse_checks, signals, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(KEY, SUBJECT_KEY, TIME, con, parse_checks, signals, sources, subjects, trials):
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
            sampling_rate=0.1,  # 100 Hz with time stored verbatim in ms (dt = 10.0 ms)
            samples_per_key=3000,
            start_time=0.0,
            tolerance=1e-9,
            label="signals (100 Hz, time in ms)",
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
    SIGNAL_RENAMES,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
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
        "ihds_balance notebooks/laboissiere16_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _sig_cols = ihds.column_dictionary(
        con, signals, SIGNAL_COLUMN_SPECS, source_names={v: k for k, v in SIGNAL_RENAMES.items()}
    )
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "column_renaming",
            "description": "Normalized CSV headers (time, CoP.AP, CoP.ML, MSB, SSQ) to unit-free lowercase snake_case.",
            "tables": {"signals": SIGNAL_RENAMES},
        },
        {
            "kind": "identifier_disambiguation",
            "description": (
                "Prefixed participant IDs with experiment ('exp1_S01'..'exp2_S34') because Exp1 and "
                "Exp2 reuse S1..S34 for distinct cohorts; original labels preserved in subjects.source_subject."
            ),
        },
        {
            "kind": "excluded_files",
            "description": "Excluded Dryad outer zip wrapper (unpacked contents hashed individually in sources.parquet).",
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
                con, trials, _sd / "trials.parquet", order_by=[KEY], metadata=_metadata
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
            producer="ihds_balance notebooks/laboissiere16_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant demographics and motion-sickness scores across Exp1 (n=43) and Exp2 (n=24).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Trial index (110 quiet-standing 30 s trials across Exp1 oe/ce and Exp2 oe).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": f"Quiet-standing COP (cop_ap, cop_ml in mm; source 10 Hz 2nd-order low-pass filtered) at {SAMPLING_RATE_HZ} Hz (time verbatim in ms) across all 110 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _sig_cols,
                },
                "sources": {
                    "description": "Inventory of all 112 unpacked CSV files and README.pdf with byte size and SHA-256 digest.",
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
        SELECT t.experiment,
               t.vision,
               count(*) AS trials,
               round(avg(s.sd_ap), 2) AS mean_sd_ap_mm,
               round(avg(s.sd_ml), 2) AS mean_sd_ml_mm
        FROM trials AS t
        JOIN (
            SELECT trial,
                   stddev_samp(cop_ap) AS sd_ap,
                   stddev_samp(cop_ml) AS sd_ml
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
