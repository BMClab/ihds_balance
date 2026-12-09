import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="priplata03 integration")

with app.setup:
    import os
    import re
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
    # ihds_balance: integration of the `priplata03` dataset

    **Integration** gathers all files of one dataset into typed, validated Parquet tables while
    keeping raw signal values, sampling rate and coordinate system unchanged. To make access
    uniform across SQL, Python, R and MATLAB, column names use unit-free lowercase `snake_case`,
    and every modification—along with source units, coordinate/axis conventions and checksums—is
    recorded in `metadata.json`. **Harmonization** is a later step.

    > Priplata AA, Niemi JB, Harry JD, Lipsitz LA, Collins JJ (2003) Vibrating insoles and balance
    > control in elderly people. *The Lancet*, 362(9390):1123–1124.
    > <https://doi.org/10.1016/S0140-6736(03)14470-4>
    > Data (PhysioNet, *Noise Enhancement of Sensorimotor Function* v1.0.0):
    > <https://doi.org/10.13026/C21S3G>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/priplata03_integration.py              # interactive
    uv run python notebooks/priplata03_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/priplata03_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/priplata03_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Priplata03/data` in the repository (a local link to the
    dataset collection), from `$IHDS_DATASETS/Priplata03/data`, or from `--datasets`. Outputs go
    to `data/integrated/priplata03/`, which git ignores, or to `<--out>/priplata03/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Whole-body postural sway from **15 healthy young** (mean age 23 ± 2 y, 10 men, 5 women, mean
    height 172 ± 9 cm, mean mass 70.3 ± 13.1 kg) and **12 healthy elderly** (mean age 73 ± 3 y,
    4 men, 8 women, mean height 161 ± 7.2 cm, mean mass 69.7 ± 10.9 kg) volunteers standing quietly
    with eyes closed on vibrating gel-based insoles (heels 8 cm apart, feet abducted 40°).

    - **Protocol:** 30 s trials with subsensory mechanical white-noise vibration (`STIM`, 90% of
      individual sensory threshold, 100 Hz low-pass filtered) vs. no vibration (`NULL`), randomized
      in pairs. Young subjects performed 20 trials (10 `NULL`, 10 `STIM`, 300 trials); elderly
      subjects performed 10 trials (5 `NULL`, 5 `STIM`, 120 trials), for **420 trials total**.
    - **Signals (`<group>/<subject>/<stimulus>/f<subject><trial_num>.txt`, 420 headerless files):**
      a Vicon optical motion capture system recorded **right-shoulder reflective marker**
      displacement at **60 Hz** (1,800 samples per 30 s trial) in two tab-separated columns:
      column 1 = mediolateral (`shoulder_ml`), column 2 = anteroposterior (`shoulder_ap`), labeled
      in **inferred millimeters (`mm`, `unit_status='inferred'`)**. *(Scale caveat: the PhysioNet
      description states the trajectories were normalized to shoulder-marker height, whereas
      empirical range ratios against the Lancet table—~1.45×—suggest unnormalized mm-scale
      displacements. Raw numbers are preserved verbatim; avoid unverified absolute-scale
      comparisons.)*
    - **Checksums (`SHA256SUMS.txt`):** PhysioNet provides official SHA-256 hashes for all 420
      data files, verified directly in this notebook.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | 27 subjects (`MT1415`–`MT1528`), `age_group` (`young`/`elderly`), and `n_trials` |
    | `trials.parquet` | trial | `trial` | 420 trials parsed from nested directory paths (`trial`, `subject`, `age_group`, `stimulus`, `trial_number`) |
    | `signals.parquet` | sample | `(trial, time)` | Right-shoulder marker mediolateral and anteroposterior displacement (`mm`) at 60 Hz (756,000 rows) |
    | `sources.parquet` | source file | `file` | Relative path, role, byte size and SHA-256 of `SHA256SUMS.txt` and all 420 data files |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes), Vicon shoulder-marker conventions and every modification from source |

    **Changes relative to the source:** none to numerical signal values, sampling rate (60 Hz) or
    units (`mm`). Nested directory paths are parsed into `subjects.parquet` and `trials.parquet`,
    explicit column names (`shoulder_ml`, `shoulder_ap`) and reconstructed `time` (`0, 1/60, ...,
    1799/60` s) are added to the headerless two-column text files, and rows are sorted
    deterministically.
    """)
    return


@app.cell
def _():
    DATASET = "priplata03"
    SOURCE_FOLDER = "Priplata03"
    REFERENCES = {
        "article": "https://doi.org/10.1016/S0140-6736(03)14470-4",
        "data": "https://doi.org/10.13026/C21S3G",
    }
    METADATA_FILE = "SHA256SUMS.txt"
    PINNED_SHA256SUMS = "265b5579dd379c06f4229fa81c9a2f11c742290af40dc1ff6620999653f5d502"
    DATA_FILE_PATTERN = r"(?:eh|yng)/MT\d{4}/(?:NULL|STIM)/fMT\d{4}\d{2}\.txt"
    PATH_RE = re.compile(r"^(eh|yng)/(MT\d{4})/(NULL|STIM)/(f(MT\d{4})(\d{2}))\.txt$")
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 60
    SAMPLES_PER_TRIAL = 1800  # 30 s at 60 Hz
    GROUP_LABELS = {"yng": "young", "eh": "elderly"}
    STIM_LABELS = {"NULL": "control", "STIM": "noise"}

    COORDINATE_SYSTEM = {
        "convention": "Vicon optical motion-capture marker on right shoulder (source coordinate system, unchanged)",
        "handedness": "unknown",
        "axes": {
            "ml": "mediolateral (side-to-side, column 1 of source files; sign undocumented)",
            "ap": "anteroposterior (front-to-back, column 2 of source files; sign undocumented)",
        },
        "origin": "Vicon laboratory coordinate origin (undocumented)",
        "measurement_modality": "optical_marker_displacement",
        "notes": (
            "Unlike force-platform datasets, Priplata et al. (2003) recorded 2D displacement of a "
            "single reflective marker on the right shoulder at 60 Hz. The PhysioNet page states that "
            "data were normalized to marker height, whereas empirical comparison against the Lancet "
            "Table supports unnormalized mm-scale ranges (mean young control ranges: 19.6 vs 13.5 ML, "
            "28.8 vs 19.9 AP — a ratio of ~1.45 corresponding to shoulder height in meters). Source "
            "numerical values are preserved unchanged; unit='mm' is marked unit_status='inferred' "
            "rather than explicitly annotated inside the headerless raw files. Upstream trial-index "
            "anomalies preserved verbatim: MT1509 has trials 01-06 and 08-11 (07 missing, 11 present); "
            "pair randomization is broken for MT1422 (15-16 both control, 17-18 both noise) and "
            "MT1433 (3-4 both control, 7-8 both noise)."
        ),
    }
    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Volunteer identifier from PhysioNet directory name (MT1415..MT1528)."},
        "age_group": {"description": "Age group ('young' from yng/ or 'elderly' from eh/)."},
        "n_trials": {"description": "Number of 30 s trials recorded (20 for young, 10 for elderly).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier equal to the source filename stem (e.g. 'fMT150201')."},
        "subject": {"description": "Volunteer identifier matching subjects.subject."},
        "age_group": {"description": "Age group ('young' or 'elderly')."},
        "stimulus": {"description": "Insole stimulation condition ('control' from NULL/ or 'noise' from STIM/)."},
        "trial_number": {"description": "Chronological trial index within the subject's session (1..20 or 1..10; MT1509 spans 1..6, 8..11).", "unit": "1"},
        "qc_recommended_include": {"description": "True for all 420 valid shoulder-marker trials (H-2')."},
        "qc_reasons": {"description": "List of enumerated QC tags from catalog/qc_reasons.json (empty for all trials)."},
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at 60 Hz (0 to 1799/60 s).", "unit": "s"},
        "shoulder_ml": {
            "description": "Right-shoulder reflective marker mediolateral position (source column 1; mm scaling inferred from Lancet Table).",
            "unit": "mm",
            "unit_status": "inferred",
            "axis": "ml",
        },
        "shoulder_ap": {
            "description": "Right-shoulder reflective marker anteroposterior position (source column 2; mm scaling inferred from Lancet Table).",
            "unit": "mm",
            "unit_status": "inferred",
            "axis": "ap",
        },
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Priplata03/data/."},
        "role": {"description": "File role in integration ('metadata' or 'data')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COORDINATE_SYSTEM,
        DATASET,
        DATA_FILE_PATTERN,
        GROUP_LABELS,
        KEY,
        METADATA_FILE,
        PATH_RE,
        PINNED_SHA256SUMS,
        REFERENCES,
        SAMPLES_PER_TRIAL,
        SAMPLING_RATE_HZ,
        SIGNAL_COLUMN_SPECS,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        STIM_LABELS,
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

    Every file under `datasets/Priplata03/data/` (nested across `eh/` and `yng/`) is inventoried,
    hashed into `sources.parquet`, and verified against PhysioNet's `SHA256SUMS.txt`.
    """)
    return


@app.cell
def _(DATA_FILE_PATTERN, METADATA_FILE, PINNED_SHA256SUMS, con, source_dir):
    inv = ihds.inventory(
        source_dir, metadata=[METADATA_FILE], data_pattern=DATA_FILE_PATTERN, recursive=True
    )
    sources = ihds.source_manifest(con, inv)

    _manifest_checks = ihds.check_checksum_manifest(
        "PRI-1: PhysioNet SHA256SUMS",
        source_dir / METADATA_FILE,
        source_dir,
        expected_manifest_sha256=PINNED_SHA256SUMS,
        file_pattern=DATA_FILE_PATTERN,
    )
    _expected_data = [
        line.split(None, 1)[1].strip()
        for line in (source_dir / METADATA_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip() and re.fullmatch(DATA_FILE_PATTERN, line.split(None, 1)[1].strip())
    ]

    inventory_checks = (
        inv.checks()
        + _manifest_checks
        + [
            ihds.check_expected_set("COV-1: exact 420 PhysioNet trial files on disk", _expected_data, inv.data),
            ihds.Check.equal("total trial files (15*20 + 12*10)", 420, len(inv.data)),
        ]
    )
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

    Each headerless two-column text file is parsed cleanly into `shoulder_ml` and `shoulder_ap`
    (`DOUBLE`) with reconstructed 60 Hz `time`, while the nested folder path provides `subject`,
    `age_group`, `stimulus` and `trial_number`.
    """)
    return


@app.cell
def _(
    GROUP_LABELS,
    PATH_RE,
    SAMPLES_PER_TRIAL,
    SAMPLING_RATE_HZ,
    STIM_LABELS,
    con,
    inv,
):
    _time_vec = np.arange(SAMPLES_PER_TRIAL, dtype=np.float64) / SAMPLING_RATE_HZ
    _trial_rows: list[tuple[object, ...]] = []
    _subject_groups: dict[str, str] = {}
    _subject_counts: dict[str, int] = {}
    _bad_paths: list[str] = []
    _bad_shapes: list[str] = []

    _trial_chunks: list[pa.Array] = []
    _time_chunks: list[pa.Array] = []
    _ml_chunks: list[pa.Array] = []
    _ap_chunks: list[pa.Array] = []

    for _rel in inv.data:
        _m = PATH_RE.fullmatch(_rel)
        if _m is None:
            _bad_paths.append(_rel)
            continue
        _grp_code, _subj_dir, _stim_code, _trial, _subj_file, _tnum_str = _m.groups()
        if _subj_dir != _subj_file:
            _bad_paths.append(_rel)
            continue
        _age_group = GROUP_LABELS[_grp_code]
        _stimulus = STIM_LABELS[_stim_code]
        _tnum = int(_tnum_str)
        _trial_rows.append((_trial, _subj_dir, _age_group, _stimulus, _tnum, True, []))
        _subject_groups[_subj_dir] = _age_group
        _subject_counts[_subj_dir] = _subject_counts.get(_subj_dir, 0) + 1

        _arr = np.loadtxt(inv.source_dir / _rel, dtype=np.float64)
        if _arr.shape != (SAMPLES_PER_TRIAL, 2):
            _bad_shapes.append(f"{_rel}: {_arr.shape}")
            continue
        _trial_chunks.append(pa.array([_trial] * SAMPLES_PER_TRIAL, type=pa.string()))
        _time_chunks.append(pa.array(_time_vec))
        _ml_chunks.append(pa.array(_arr[:, 0]))
        _ap_chunks.append(pa.array(_arr[:, 1]))

    _subj_rows = [(s, _subject_groups[s], _subject_counts[s]) for s in sorted(_subject_groups)]
    con.execute("CREATE OR REPLACE TABLE subjects (subject VARCHAR, age_group VARCHAR, n_trials BIGINT)")
    con.executemany("INSERT INTO subjects VALUES (?, ?, ?)", _subj_rows)
    subjects = "subjects"

    con.execute(
        "CREATE OR REPLACE TABLE trials ("
        "trial VARCHAR, subject VARCHAR, age_group VARCHAR, stimulus VARCHAR, trial_number BIGINT, "
        "qc_recommended_include BOOLEAN, qc_reasons VARCHAR[])"
    )
    con.executemany("INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?, ?)", _trial_rows)
    trials = "trials"

    _sig_arrow = pa.table(
        {
            "trial": pa.chunked_array(_trial_chunks),
            "time": pa.chunked_array(_time_chunks),
            "shoulder_ml": pa.chunked_array(_ml_chunks),
            "shoulder_ap": pa.chunked_array(_ap_chunks),
        }
    )
    con.register("_sig_arrow", _sig_arrow)
    con.execute("CREATE OR REPLACE TABLE signals AS SELECT * FROM _sig_arrow")
    con.unregister("_sig_arrow")
    signals = "signals"

    _cond_imbalances = con.sql(
        """
        SELECT subject, age_group,
               count(*) FILTER (WHERE stimulus = 'control') AS n_ctrl,
               count(*) FILTER (WHERE stimulus = 'noise') AS n_noise
        FROM trials
        GROUP BY subject, age_group
        HAVING (age_group = 'young' AND (n_ctrl <> 10 OR n_noise <> 10))
            OR (age_group = 'elderly' AND (n_ctrl <> 5 OR n_noise <> 5))
        ORDER BY subject
        """
    ).fetchall()
    parse_checks = [
        ihds.Check.equal("all nested paths match expected subject/condition pattern", [], _bad_paths),
        ihds.Check.equal("every file has shape (1800, 2)", [], _bad_shapes),
        ihds.Check.equal("subjects found (15 young + 12 elderly)", 27, len(_subj_rows)),
        ihds.Check.equal("total trials found", 420, len(_trial_rows)),
        ihds.Check.equal("PRI-1: per-subject condition balance (10+10 young, 5+5 elderly)", [], _cond_imbalances),
    ]
    mo.vstack(
        [
            mo.md(f"{con.sql(f'SELECT count(*) FROM {signals}').fetchall()[0][0]:,} samples read from {len(inv.data)} files."),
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
    `signals`, and every trial has 1,800 finite samples at 60 Hz starting at `time = 0.0` s.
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
        "ihds_balance notebooks/priplata03_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _sig_cols = ihds.column_dictionary(con, signals, SIGNAL_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "metadata_from_directory_structure",
            "description": (
                "Derived subjects.parquet (27 subjects) and trials.parquet (420 trials) from the "
                "PhysioNet nested directory hierarchy (<yng|eh>/<MTxxxx>/<NULL|STIM>/fMTxxxxxx.txt)."
            ),
        },
        {
            "kind": "explicit_headers_and_time",
            "description": (
                "Assigned unit-free snake_case column names (shoulder_ml, shoulder_ap) to the "
                "headerless 2-column text files and generated an explicit time column at 60 Hz "
                "(0 to 1799/60 s)."
            ),
        },
        {
            "kind": "row_ordering",
            "description": "Sorted subjects by subject, trials by (subject, trial_number), signals by (trial, time), and sources by (role, file).",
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
            producer="ihds_balance notebooks/priplata03_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Volunteer index and age group derived from PhysioNet directory hierarchy (27 subjects).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Trial index and insole stimulation condition derived from nested file paths (420 trials).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": f"Right-shoulder reflective marker mediolateral and anteroposterior positions (mm) at {SAMPLING_RATE_HZ} Hz.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _sig_cols,
                },
                "sources": {
                    "description": "Inventory of SHA256SUMS.txt and all 420 data files, verified against PhysioNet hashes.",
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

    The folder opens directly with `readdata.Release`, reproducing the young vs. elderly,
    control vs. noise sway reductions reported in Priplata et al. (2003).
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
        -- Mean right-shoulder sway range (mm) by age group and insole stimulation condition
        SELECT t.age_group, t.stimulus, count(*) AS trials,
               round(avg(s.range_ml), 2) AS mean_ml_range_mm,
               round(avg(s.range_ap), 2) AS mean_ap_range_mm
        FROM trials AS t
        JOIN (
            SELECT trial,
                   max(shoulder_ml) - min(shoulder_ml) AS range_ml,
                   max(shoulder_ap) - min(shoulder_ap) AS range_ap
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
