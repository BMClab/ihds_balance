import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="streepey21 integration")

with app.setup:
    import os
    import re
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
    # ihds_balance: integration of the `streepey21` dataset

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping raw signal values, sampling rates and coordinate system unchanged. To make access
    uniform across SQL, Python, R and MATLAB, column names use unit-free lowercase `snake_case`,
    and every modification—along with source units, coordinate/axis conventions and original headers—
    is recorded in `metadata.json`. **Harmonization** is a later step.

    > Dent S, Burger K, Stevens S, Smith BD, Streepey JW (2021) The effect of music on body sway
    > when standing in a moving virtual environment. *PLOS ONE*, 16(9):e0258000.
    > <https://doi.org/10.1371/journal.pone.0258000>
    >
    > Streepey JW, Dent S (2021) Body sway when standing and listening to music modified to
    > reinforce virtual reality environment motion (version 1.0.0). PhysioNet.
    > <https://doi.org/10.13026/x32c-cz47>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/streepey21_integration.py              # interactive
    uv run python notebooks/streepey21_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/streepey21_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/streepey21_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Streepey21/data` in the repository (a local link to the
    dataset collection), from `$IHDS_DATASETS/Streepey21/data`, or from `--datasets`. Outputs go to
    `data/integrated/streepey21/`, which git ignores, or to `<--out>/streepey21/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Quiet standing recordings from **28 healthy young adults** (`S1`–`S28`, 18–35 years) wearing an
    Oculus Rift VR head-mounted display while standing still for 60 s on a Bertec balance plate
    (**1,000 Hz**) under a 3 × 4 factorial sensory design:

    - **Visual / VR condition (3 levels):**
      - `EC` (`eyes_closed`): eyes closed
      - `WO` (`vr_static`): eyes open viewing a static VR environment
      - `W` (`vr_translating_0_1hz`): eyes open viewing the VR environment continuously translating
        antero-posteriorly at 0.1 Hz
    - **Auditory / music condition (4 levels):**
      - `N` (`none`): no music
      - `R` (`unmodified`): unmodified Mozart's *Jupiter* symphony
      - `L1` (`loudness_0_1hz`): Mozart's *Jupiter* with loudness modulated at 0.1 Hz
      - `L2` (`loudness_0_25hz`): Mozart's *Jupiter* with loudness modulated at 0.25 Hz
    - **Trials:** 335 CSV files total (`28 × 12 - 1`; `S19/ECR` was not collected, marked by the
      empty placeholder `S19/ECRNOTCOLLECTED.txt`).
    - **Source quirks preserved verbatim and documented:**
      - PhysioNet `README.txt` states `"Twenty-eight subjects (13 male; 18 female)"` (13 + 18 = 31
        vs 28 subject directories `S1`–`S28`; no per-subject sex column is provided in the dataset).
      - `S26/ecr.csv` uses lowercase filename `ecr` (normalized to trial ID `S26_ECR` / condition
        `ECR`, with exact source path preserved in `trials.source_file`).
      - `S7/WL1.csv` (`S07_WL1`) is truncated at `1,471` samples (`1.47 s`, flagged
        `qc_recommended_include = False`, `qc_reasons = ['short_truncated_1471']`); all other 334
        trials span `59,985`–`60,001` samples (`~60 s`).
      - `S18/ECL1.csv` (`S18_ECL1`) has a single 4 ms step on its very last sample (`59.999 s` →
        `60.003 s`, flagged in `qc_reasons = ['final_step_4ms_anomaly']`); all other 20,040,527
        intervals across all 335 trials equal `0.001 s` within `1e-6 s`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | 28 participants (`S01`–`S28`), `source_subject`, `n_trials` |
    | `trials.parquet` | trial | `trial` | 335 trials (`S01_ECL1`..`S28_WR`) with parsed `visual_condition`, `music_condition`, sample counts, duration, and `source_file` |
    | `signals.parquet` | sample | `(trial, time)` | 1,000 Hz Bertec balance-plate signals (`fz` in `N`, `mx`, `my` in `N.m`, `cop_x`, `cop_y` in `m`; 20,040,863 rows) |
    | `sources.parquet` | source file | `file` | Relative path, role, byte size and SHA-256 of all 335 CSVs + `README.txt`, verified against PhysioNet `SHA256SUMS.txt` |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes, `source_name`), Bertec conventions and modifications |

    **Changes relative to the source:** none to numerical signal values, units or sampling rates.
    Headers (`Time,Fz,Mx,My,CoPx,CoPy`) are normalized to unit-free lowercase `snake_case`,
    subject numbers are zero-padded (`S1` → `S01`) for clean sorting while preserving `source_subject`,
    lowercase `S26/ecr.csv` is mapped to condition `ECR`, and non-data files (`LICENSE.txt`,
    `SHA256SUMS.txt`, and the empty marker `S19/ECRNOTCOLLECTED.txt`) are excluded from data tables.
    """)
    return


@app.cell
def _():
    DATASET = "streepey21"
    SOURCE_FOLDER = "Streepey21"
    REFERENCES = {
        "data": "https://doi.org/10.13026/x32c-cz47",
        "article": "https://doi.org/10.1371/journal.pone.0258000",
    }
    METADATA_FILES = ("README.txt",)
    DATA_PATTERNS = {
        "balance": r"S\d+/(?:EC|WO|W)(?:L1|L2|N|R)\.csv|S26/ecr\.csv",
    }
    IGNORED_FILES = {
        "LICENSE.txt": "PhysioNet ODC-BY 1.0 license text",
        "SHA256SUMS.txt": "PhysioNet release checksum manifest (used for verification, not a data table)",
        "S19/ECRNOTCOLLECTED.txt": "Zero-byte placeholder marking that condition ECR was not collected for S19",
    }
    EXPECTED_SHA256SUMS_SHA256 = "dfd06bb7ed0eb6bea07c0a2b9ecb060abb9f03268b317ce8062d686f481e2040"
    EXPECTED_SUBJECTS = 28
    EXPECTED_MISSING_FILES = frozenset({"S19/ECR.csv"})
    EXPECTED_BALANCE_FILES = frozenset(
        "S26/ecr.csv" if (s == 26 and vis == "EC" and mus == "R") else f"S{s}/{vis}{mus}.csv"
        for s in range(1, EXPECTED_SUBJECTS + 1)
        for vis in ("EC", "WO", "W")
        for mus in ("L1", "L2", "N", "R")
    ) - EXPECTED_MISSING_FILES
    EXPECTED_TRUNCATED_TRIALS = {"S07_WL1": 1471}
    EXPECTED_FULL_MIN_SAMPLES = 59985
    EXPECTED_FULL_MAX_SAMPLES = 60001
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 1000

    EXPECTED_HEADER = "Time,Fz,Mx,My,CoPx,CoPy"
    SIGNAL_RENAMES = {
        "Time": "time",
        "Fz": "fz",
        "Mx": "mx",
        "My": "my",
        "CoPx": "cop_x",
        "CoPy": "cop_y",
    }
    VISUAL_MAP = {
        "EC": "eyes_closed",
        "WO": "vr_static",
        "W": "vr_translating_0_1hz",
    }
    MUSIC_MAP = {
        "N": "none",
        "R": "unmodified",
        "L1": "loudness_0_1hz",
        "L2": "loudness_0_25hz",
    }
    TRIAL_PATH_RE = re.compile(r"^(S(\d+))/((?:EC|WO|W)(?:L1|L2|N|R)|ecr)\.csv$")
    COND_RE = re.compile(r"^(EC|WO|W)(L1|L2|N|R)$")

    COORDINATE_SYSTEM = {
        "convention": "Bertec balance plate coordinate system (source axes and signs, unchanged)",
        "axes": {
            "x": "medio-lateral (CoPx = -My / Fz)",
            "y": "antero-posterior (CoPy = +Mx / Fz)",
            "z": "vertical (Fz positive upward/load)",
        },
        "origin": "Bertec balance plate center",
        "notes": (
            "All signals were collected at 1,000 Hz from a Bertec balance plate: Fz in Newtons, "
            "Mx (moment about medio-lateral axis) and My (moment about antero-posterior axis) in "
            "Newton-meters, and CoPx (medio-lateral) and CoPy (antero-posterior) in meters."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Zero-padded participant identifier (S01..S28)."},
        "source_subject": {"description": "Original directory name in PhysioNet release (S1..S28)."},
        "n_trials": {"description": "Number of collected balance trials (12 for all subjects except S19 with 11).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<condition>, e.g., S01_ECL1)."},
        "subject": {"description": "Zero-padded participant identifier (S01..S28)."},
        "condition": {"description": "Uppercase 2-factor condition code (ECL1..WR)."},
        "visual_condition": {"description": "Visual/VR manipulation ('eyes_closed', 'vr_static', or 'vr_translating_0_1hz')."},
        "music_condition": {"description": "Music/loudness manipulation ('none', 'unmodified', 'loudness_0_1hz', or 'loudness_0_25hz')."},
        "n_samples": {"description": "Number of 1,000 Hz samples in the trial (1,471 for truncated S07_WL1; 59,985..60,001 otherwise).", "unit": "1"},
        "duration": {"description": "Last timestamp minus first timestamp.", "unit": "s"},
        "source_file": {"description": "Relative path of the source CSV file in datasets/Streepey21/data/."},
        "qc_recommended_include": {"description": "True for full ~60 s trials (334 trials); False for the truncated 1.47 s trial S07_WL1."},
        "qc_reasons": {"description": "List of machine-readable QC flags (['short_truncated_1471'] for S07_WL1, ['final_step_4ms_anomaly'] for S18_ECL1; empty otherwise)."},
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Elapsed time since start of trial at 1,000 Hz.", "unit": "s"},
        "fz": {"description": "Vertical ground reaction force.", "unit": "N", "axis": "z"},
        "mx": {"description": "Moment about the medio-lateral axis.", "unit": "N.m", "axis": "x"},
        "my": {"description": "Moment about the antero-posterior axis.", "unit": "N.m", "axis": "y"},
        "cop_x": {"description": "Medio-lateral center of pressure position (-My / Fz).", "unit": "m", "axis": "x"},
        "cop_y": {"description": "Antero-posterior center of pressure position (+Mx / Fz).", "unit": "m", "axis": "y"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Streepey21/data/."},
        "role": {"description": "File role in integration ('metadata' or 'balance')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file (verified against PhysioNet SHA256SUMS.txt)."},
    }
    return (
        COND_RE,
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        EXPECTED_BALANCE_FILES,
        EXPECTED_FULL_MAX_SAMPLES,
        EXPECTED_FULL_MIN_SAMPLES,
        EXPECTED_HEADER,
        EXPECTED_MISSING_FILES,
        EXPECTED_SHA256SUMS_SHA256,
        EXPECTED_SUBJECTS,
        EXPECTED_TRUNCATED_TRIALS,
        IGNORED_FILES,
        KEY,
        METADATA_FILES,
        MUSIC_MAP,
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
        TRIAL_PATH_RE,
        VISUAL_MAP,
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

    Every file under `datasets/Streepey21/data/` is accounted for and verified against PhysioNet's
    `SHA256SUMS.txt`.
    """)
    return


@app.cell
def _(
    DATA_PATTERNS,
    EXPECTED_BALANCE_FILES,
    EXPECTED_MISSING_FILES,
    EXPECTED_SHA256SUMS_SHA256,
    IGNORED_FILES,
    METADATA_FILES,
    con,
    source_dir,
):
    inv = ihds.inventory(
        source_dir,
        metadata=METADATA_FILES,
        data_patterns=DATA_PATTERNS,
        ignored=IGNORED_FILES,
        recursive=True,
    )
    sources = ihds.source_manifest(con, inv)

    inventory_checks = (
        inv.checks()
        + ihds.check_checksum_manifest(
            "PhysioNet SHA256SUMS.txt",
            source_dir / "SHA256SUMS.txt",
            source_dir,
            expected_manifest_sha256=EXPECTED_SHA256SUMS_SHA256,
        )
        + [
            ihds.check_expected_set(
                "balance CSV files (28x12 minus S19/ECR.csv)",
                EXPECTED_BALANCE_FILES | EXPECTED_MISSING_FILES,
                inv.groups["balance"],
                allow_missing=EXPECTED_MISSING_FILES,
            )
        ]
    )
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
    ## 2. Metadata & signals (`subjects`, `trials`, `signals`)

    All 335 CSV files are verified to share the exact header `Time,Fz,Mx,My,CoPx,CoPy` and loaded
    directly via DuckDB `read_csv`.
    """)
    return


@app.cell
def _(
    COND_RE,
    EXPECTED_HEADER,
    MUSIC_MAP,
    TRIAL_PATH_RE,
    VISUAL_MAP,
    con,
    inv,
    source_dir,
):
    _bad_headers: list[str] = []
    _map_rows: list[tuple[str, str, str, str, str, str, str]] = []
    _subj_meta: dict[str, tuple[str, int]] = {}

    for _rel in sorted(inv.groups["balance"]):
        _m = TRIAL_PATH_RE.match(_rel)
        if _m is None:
            raise ValueError(f"Unexpected CSV path: {_rel}")
        _src_subj, _snum_str, _raw_cond = _m.group(1), _m.group(2), _m.group(3)
        _subj = f"S{int(_snum_str):02d}"
        _cond = _raw_cond.upper()
        _cm = COND_RE.match(_cond)
        if _cm is None:
            raise ValueError(f"Unexpected condition code: {_cond}")
        _vis = VISUAL_MAP[_cm.group(1)]
        _mus = MUSIC_MAP[_cm.group(2)]
        _trial = f"{_subj}_{_cond}"
        _abs = (source_dir / _rel).as_posix()

        with (source_dir / _rel).open("r", encoding="utf-8-sig") as _fh:
            _hdr = _fh.readline().strip()
            if _hdr != EXPECTED_HEADER:
                _bad_headers.append(f"{_rel}: {_hdr!r}")

        _map_rows.append((_abs, _rel, _trial, _subj, _cond, _vis, _mus))
        _prev = _subj_meta.get(_subj)
        _subj_meta[_subj] = (_src_subj, 1 if _prev is None else _prev[1] + 1)

    _map_arrow = pa.table(
        {
            "abs_path": pa.array([r[0] for r in _map_rows], type=pa.string()),
            "source_file": pa.array([r[1] for r in _map_rows], type=pa.string()),
            "trial": pa.array([r[2] for r in _map_rows], type=pa.string()),
            "subject": pa.array([r[3] for r in _map_rows], type=pa.string()),
            "condition": pa.array([r[4] for r in _map_rows], type=pa.string()),
            "visual_condition": pa.array([r[5] for r in _map_rows], type=pa.string()),
            "music_condition": pa.array([r[6] for r in _map_rows], type=pa.string()),
        }
    )
    con.register("_file_map", _map_arrow)

    _subj_names = sorted(_subj_meta.keys())
    _subj_arrow = pa.table(
        {
            "subject": pa.array(_subj_names, type=pa.string()),
            "source_subject": pa.array([_subj_meta[s][0] for s in _subj_names], type=pa.string()),
            "n_trials": pa.array([_subj_meta[s][1] for s in _subj_names], type=pa.int64()),
        }
    )
    con.register("_subj_arrow", _subj_arrow)
    con.execute("CREATE OR REPLACE TABLE subjects AS SELECT * FROM _subj_arrow ORDER BY subject")
    con.unregister("_subj_arrow")
    subjects = "subjects"

    _csv_paths = [r[0] for r in _map_rows]
    con.execute(
        """
        CREATE OR REPLACE TABLE signals AS
        SELECT
            m.trial,
            r.Time AS time,
            r.Fz AS fz,
            r.Mx AS mx,
            r.My AS my,
            r.CoPx AS cop_x,
            r.CoPy AS cop_y
        FROM read_csv(
            ?,
            filename = true,
            header = true,
            columns = {
                'Time': 'DOUBLE',
                'Fz': 'DOUBLE',
                'Mx': 'DOUBLE',
                'My': 'DOUBLE',
                'CoPx': 'DOUBLE',
                'CoPy': 'DOUBLE'
            }
        ) AS r
        JOIN _file_map AS m ON r.filename = m.abs_path
        """,
        [_csv_paths],
    )
    signals = "signals"

    con.execute(
        """
        CREATE OR REPLACE TABLE trials AS
        SELECT
            m.trial,
            m.subject,
            m.condition,
            m.visual_condition,
            m.music_condition,
            s.n_samples,
            s.duration,
            m.source_file,
            (s.n_samples >= 59985) AS qc_recommended_include,
            list_filter(
                [
                    CASE WHEN m.trial = 'S07_WL1' THEN 'short_truncated_1471' ELSE NULL END,
                    CASE WHEN m.trial = 'S18_ECL1' THEN 'final_step_4ms_anomaly' ELSE NULL END
                ],
                lambda x: x IS NOT NULL
            ) AS qc_reasons
        FROM _file_map AS m
        JOIN (
            SELECT
                trial,
                count(*)::BIGINT AS n_samples,
                max(time) - min(time) AS duration
            FROM signals
            GROUP BY trial
        ) AS s USING (trial)
        ORDER BY m.subject, m.condition
        """
    )
    con.unregister("_file_map")
    trials = "trials"

    parse_checks = [
        ihds.Check.equal("all 335 CSVs match exact header Time,Fz,Mx,My,CoPx,CoPy", [], _bad_headers),
        ihds.Check.equal("subjects found", 28, len(_subj_names)),
        ihds.Check.equal("trials found", 335, con.sql("SELECT count(*) FROM trials").fetchall()[0][0]),
    ]
    mo.vstack(
        [
            mo.md(
                f"{con.sql('SELECT count(*) FROM signals').fetchall()[0][0]:,} samples (1,000 Hz) "
                f"read from {len(_map_rows)} CSV files across {len(_subj_names)} subjects."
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

    Every table uses valid lowercase `snake_case` names, keys match across `subjects`, `trials`,
    and `signals`, all values are finite with zero NULLs, all 334 uniform trials satisfy exact
    1,000 Hz spacing within `1e-6 s`, and the single documented 4 ms final step in `S18_ECL1`
    (`59.999 s` → `60.003 s`) is verified explicitly.
    """)
    return


@app.cell
def _(
    EXPECTED_FULL_MAX_SAMPLES,
    EXPECTED_FULL_MIN_SAMPLES,
    EXPECTED_TRUNCATED_TRIALS,
    KEY,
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
    _uniform_signals = f"(SELECT * FROM {signals} WHERE trial <> 'S18_ECL1')"
    _observed_truncated = dict(
        con.sql(
            f"SELECT trial, n_samples FROM {trials} "
            f"WHERE n_samples < {EXPECTED_FULL_MIN_SAMPLES} OR n_samples > {EXPECTED_FULL_MAX_SAMPLES} "
            "ORDER BY trial"
        ).fetchall()
    )
    _s18_anomalies = con.sql(
        """
        WITH d AS (
            SELECT time, time - lag(time) OVER (ORDER BY time) AS dt
            FROM signals
            WHERE trial = 'S18_ECL1'
        )
        SELECT count(*), round(max(dt), 6), round(max(time), 6)
        FROM d
        WHERE dt IS NOT NULL AND abs(dt - 0.001) > 1e-6
        """
    ).fetchall()[0]
    _s18_nonfinite = con.sql(
        """
        SELECT count(*)
        FROM signals
        WHERE trial = 'S18_ECL1'
          AND (time IS NULL OR fz IS NULL OR mx IS NULL OR my IS NULL OR cop_x IS NULL OR cop_y IS NULL
               OR NOT isfinite(time) OR NOT isfinite(fz) OR NOT isfinite(mx) OR NOT isfinite(my)
               OR NOT isfinite(cop_x) OR NOT isfinite(cop_y))
        """
    ).fetchall()[0][0]
    data_checks = (
        parse_checks
        + [
            ihds.check_counts(
                "table row counts",
                {"subjects": 28, "trials": 335},
                {
                    "subjects": con.sql(f"SELECT count(*) FROM {subjects}").fetchall()[0][0],
                    "trials": con.sql(f"SELECT count(*) FROM {trials}").fetchall()[0][0],
                },
            )
        ]
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, signals)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, signals, KEY, label="signals")
        + ihds.check_signals(
            con,
            _uniform_signals,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            start_time=0.0,
            tolerance=1e-6,
            label="signals (334 uniform trials)",
        )
        + [
            ihds.Check.equal(
                f"trials outside [{EXPECTED_FULL_MIN_SAMPLES}, {EXPECTED_FULL_MAX_SAMPLES}] samples",
                EXPECTED_TRUNCATED_TRIALS,
                _observed_truncated,
            ),
            ihds.Check.equal("S18_ECL1 non-uniform step count", 1, _s18_anomalies[0]),
            ihds.Check.equal("S18_ECL1 final step dt (s)", 0.004, _s18_anomalies[1]),
            ihds.Check.equal("S18_ECL1 final anomaly time (s)", 60.003, _s18_anomalies[2]),
            ihds.Check.equal("S18_ECL1 null or non-finite values", 0, _s18_nonfinite),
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
        "ihds_balance notebooks/streepey21_integration.py",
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
            "description": "Normalized CSV headers (Time, Fz, Mx, My, CoPx, CoPy) to unit-free lowercase snake_case.",
            "tables": {"signals": SIGNAL_RENAMES},
        },
        {
            "kind": "identifier_normalization",
            "description": (
                "Zero-padded subject IDs (S1..S28 -> S01..S28; original preserved in subjects.source_subject) "
                "and normalized lowercase S26/ecr.csv to condition 'ECR' (trial S26_ECR; exact source path "
                "preserved in trials.source_file)."
            ),
        },
        {
            "kind": "metadata_from_paths",
            "description": (
                "Derived subjects.parquet (28 subjects) and trials.parquet (335 trials) with factored "
                "visual_condition and music_condition columns from PhysioNet directory/filename codes."
            ),
        },
        {
            "kind": "preserved_source_anomalies",
            "description": (
                "Preserved verbatim: S07_WL1 (S7/WL1.csv) is truncated at 1,471 samples (1.47 s); "
                "S18_ECL1 (S18/ECL1.csv) has a single 4 ms step on its final row (59.999 s -> 60.003 s); "
                "S19_ECR was not collected in the source study (S19/ECRNOTCOLLECTED.txt)."
            ),
        },
        {
            "kind": "excluded_files",
            "description": "Excluded PhysioNet license, checksum manifest, and empty S19/ECRNOTCOLLECTED.txt marker.",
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
                con, trials, _sd / "trials.parquet", order_by=[SUBJECT_KEY, "condition"], metadata=_metadata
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
            producer="ihds_balance notebooks/streepey21_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant index (28 healthy young adults, S01..S28).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Trial index (335 trials across 3 visual/VR x 4 music conditions).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": f"Bertec balance-plate vertical force (N), moments (N.m), and COP (m) at {SAMPLING_RATE_HZ} Hz across all 335 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _sig_cols,
                },
                "sources": {
                    "description": "Inventory of all 335 CSV files and README.txt, SHA-256 verified against PhysioNet SHA256SUMS.txt.",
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
        SELECT t.visual_condition,
               t.music_condition,
               count(*) AS trials,
               round(avg(s.sd_ap_mm), 2) AS mean_sd_cop_ap_mm,
               round(avg(s.sd_ml_mm), 2) AS mean_sd_cop_ml_mm
        FROM trials AS t
        JOIN (
            SELECT trial,
                   stddev_samp(cop_y) * 1000.0 AS sd_ap_mm,
                   stddev_samp(cop_x) * 1000.0 AS sd_ml_mm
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
