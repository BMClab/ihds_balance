import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="santos16 integration")

with app.setup:
    import os
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `santos16` dataset

    **Integration** gathers the metadata file and all data files of one dataset into typed,
    validated Parquet tables while keeping raw signal values, sampling rate and coordinate system
    unchanged. To make access uniform across SQL, Python, R and MATLAB, column names are normalized
    to unit-free lowercase `snake_case`, and every modification—along with source units,
    coordinate/axis conventions and original column names—is recorded in `metadata.json`.
    **Harmonization** (common names, units, coordinate system, rounding and sampling across
    datasets) is a later step.

    > Santos DA, Duarte M (2016) A public data set of human balance evaluations. *PeerJ* 4:e2648.
    > <https://doi.org/10.7717/peerj.2648>
    > Data: <https://doi.org/10.6084/m9.figshare.3394432.v2>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/santos16_integration.py              # interactive
    uv run python notebooks/santos16_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/santos16_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/santos16_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Santos16/data` in the repository (a local link to the dataset
    collection), from `$IHDS_DATASETS/Santos16/data`, or from `--datasets`. Outputs go to
    `data/integrated/santos16/`, which git ignores, or to `<--out>/santos16/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Quantitative and qualitative evaluations of human balance from 163 subjects (116 women and
    47 men, 18 to 85 years), each collected in a single session of one to two hours.

    **Posturography.** Subjects stood still, barefoot, arms at their sides and looking at a target,
    for 60 s on a force platform under four conditions with three trials each, in random order:
    rigid surface with eyes open or closed, and unstable surface (foam block) with eyes open or closed.
    The platform signals were sampled at 100 Hz and smoothed with a 10 Hz, 4th-order, zero-lag
    low-pass Butterworth filter. Each data file is tab-separated text with 6000 rows and the columns
    `Time[s]`, `Fx[N]`, `Fy[N]`, `Fz[N]`, `Mx[Nm]`, `My[Nm]`, `Mz[Nm]`, `COPx[cm]` and `COPy[cm]`,
    with six decimals (three for time).

    **Other evaluations.** Mini Balance Evaluation Systems Test (Mini-BESTest, 14 items), Short Falls
    Efficacy Scale International (Short FES-I, 7 items), International Physical Activity
    Questionnaire short version (IPAQ-SV) and Trail Making Test (TMT).

    **Subject information.** Age, gender, height, mass, BMI, foot length, nationality, skin colour,
    years of study, footwear, illnesses, medication, orthosis or prosthesis, disability and number of
    falls in the last 12 months.

    **Files.** One file per trial, `BDSxxxxx.txt`, and one metadata file, `BDSinfo.txt`, with one row
    per trial and 64 columns (trial, subject, condition, subject information and evaluation results).
    Most subjects have 12 trials; five have fewer, for 1930 trials in total. The figshare record
    holds the text files used here; PhysioNet holds the same data in binary (WFDB) format.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    | File | One row per | Content |
    |---|---|---|
    | `trials.parquet` | trial | `BDSinfo.txt` as a typed table with lowercase `snake_case` columns |
    | `signals.parquet` | sample | all `BDSxxxxx.txt` files stacked, with unit-free `snake_case` columns and the `trial` key, sorted by `trial` and `time` |
    | `sources.parquet` | source file | name, role, size and SHA-256 of every file used |
    | `metadata.json` | — | `readdata` manifest listing each output table, column dictionary (types, UCUM units, axes, `source_name`), coordinate conventions and all modifications from source |

    A file is written only if every check in this notebook passes, and it replaces an earlier
    version only after its content is verified against the source. Each file's Parquet footer records
    the dataset, the stage, the producer and the creation time.

    **Changes relative to the source:** none to numerical values, sampling rate or coordinate system.
    All column names in `trials` and `signals` are normalized to unit-free lowercase `snake_case`
    (with original headers preserved under `source_name` in `metadata.json`), the `trial` key is
    derived from each data filename stem, rows are sorted deterministically, and duplicate/derived
    files are excluded with documented reasons. Numbers are read as integers or doubles; every other
    column stays text, including `Yes`/`No` answers, the session `date` and durations such as
    `ipaq_4a = 05:00:00`, so that their interpretation is decided once, in harmonization.

    **Changes relative to the earlier pandas notebook (2025):** metadata and signals are two tables
    joined by `trial` instead of one table that repeats the 64 metadata columns on each of the
    11.58 million samples (the join is shown at the end); column names are lowercase `snake_case`
    without embedded units; numeric columns are no longer converted to categories; files are
    compressed with zstd (Parquet v1 pages); integrity checks, source SHA-256 manifests and
    structured units/axes/modifications metadata were added; outputs are written to this repository
    instead of the source folder.
    """)
    return


@app.cell
def _():
    DATASET = "santos16"
    SOURCE_FOLDER = "Santos16"
    REFERENCES = {
        "article": "https://doi.org/10.7717/peerj.2648",
        "data": "https://doi.org/10.6084/m9.figshare.3394432.v2",
    }
    METADATA_FILE = "BDSinfo.txt"
    DATA_FILE_PATTERN = r"BDS\d{5}\.txt"  # one file per trial, named after the trial
    IGNORED_FILES = {
        "BDSinfo.xlsx": "spreadsheet version of the metadata file",
        "BDSinfoCOP.txt": "metadata plus COP area, velocity and mean frequency computed by the authors' analysis code",
        "BDSinfoCOP.xlsx": "spreadsheet version of BDSinfoCOP.txt",
        "santos16.parquet": "output of the earlier pandas notebook, used only for comparison",
    }
    KEY = "trial"
    TIME = "time"
    SOURCE_SIGNAL_COLUMNS = (
        "Time[s]",
        "Fx[N]",
        "Fy[N]",
        "Fz[N]",
        "Mx[Nm]",
        "My[Nm]",
        "Mz[Nm]",
        "COPx[cm]",
        "COPy[cm]",
    )
    SIGNAL_COLUMN_MAP = {
        "Time[s]": "time",
        "Fx[N]": "fx",
        "Fy[N]": "fy",
        "Fz[N]": "fz",
        "Mx[Nm]": "mx",
        "My[Nm]": "my",
        "Mz[Nm]": "mz",
        "COPx[cm]": "cop_x",
        "COPy[cm]": "cop_y",
    }
    TRIAL_COLUMN_OVERRIDES = {
        "Ystudy": "y_study",
        "Illness2": "illness_2",
        "Nmedication": "n_medication",
        "Ortho-Prosthesis2": "ortho_prosthesis_2",
        "Disability2": "disability_2",
        "Falls12m": "falls_12m",
    }
    COORDINATE_SYSTEM = {
        "convention": "AMTI Optima force platform (source coordinate system, unchanged)",
        "handedness": "right",
        "axes": {
            "x": "anterior (forward)",
            "y": "right (medio-lateral)",
            "z": "down (vertical)",
        },
        "origin": "center of the force platform surface",
        "force_polarity": "applied_by_subject_on_platform",
        "cop_formula": {"cop_x_cm": "-100 * my / fz", "cop_y_cm": "100 * mx / fz"},
        "notes": (
            "Forces (N) and moments (N.m) are expressed in the AMTI force platform frame as applied "
            "by the subject onto the platform (inverse of ground reaction forces by Newton's third "
            "law); COP is in cm (factor 100 converts N.m/N = m to cm). Source signals were smoothed "
            "with a 10 Hz, 4th-order, zero-lag low-pass Butterworth filter."
        ),
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier derived from the source data filename stem (BDSxxxxx)."},
        "time": {"description": "Elapsed time within the 60 s trial.", "unit": "s"},
        "fx": {"description": "Anterior-posterior force applied on the platform.", "unit": "N", "axis": "x"},
        "fy": {"description": "Medio-lateral force applied on the platform.", "unit": "N", "axis": "y"},
        "fz": {"description": "Vertical force applied on the platform.", "unit": "N", "axis": "z"},
        "mx": {"description": "Moment of force about the x-axis applied on the platform.", "unit": "N.m", "axis": "x"},
        "my": {"description": "Moment of force about the y-axis applied on the platform.", "unit": "N.m", "axis": "y"},
        "mz": {"description": "Moment of force about the z-axis applied on the platform.", "unit": "N.m", "axis": "z"},
        "cop_x": {"description": "Anterior-posterior center of pressure (-100 * my / fz, cm).", "unit": "cm", "axis": "x"},
        "cop_y": {"description": "Medio-lateral center of pressure (100 * mx / fz, cm).", "unit": "cm", "axis": "y"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier (BDS00001 to BDS01956)."},
        "subject": {"description": "Subject identifier (1 to 163)."},
        "vision": {"description": "Visual condition (Open or Closed)."},
        "surface": {"description": "Support surface condition (Firm or Foam)."},
        "age": {"description": "Subject's age in years.", "unit": "a"},
        "age_group": {"description": "Age group (Young: age < 60; Old: age >= 60)."},
        "gender": {"description": "Self-reported gender (F or M)."},
        "height": {"description": "Subject's height measured with a calibrated stadiometer.", "unit": "cm"},
        "weight": {"description": "Subject's body mass measured with a calibrated scale.", "unit": "kg"},
        "bmi": {"description": "Body mass index.", "unit": "kg/m2"},
        "foot_len": {"description": "Mean length of both feet measured with a calibrated caliper.", "unit": "cm"},
        "nationality": {"description": "Country where the subject was born."},
        "skin_color": {"description": "Self-reported skin color."},
        "y_study": {"description": "Years of regular study.", "unit": "a"},
        "footwear": {"description": "Most common daily footwear."},
        "illness": {"description": "Whether the subject self-reported any illness (Yes or No)."},
        "illness_2": {"description": "Type of self-reported illness ('No' if none)."},
        "n_medication": {"description": "Total number of medications taken per day.", "unit": "1"},
        "medication": {"description": "Name(s) of medications taken ('No' if none)."},
        "ortho_prosthesis": {"description": "Whether the subject wears any orthosis or prosthesis (Yes or No)."},
        "ortho_prosthesis_2": {"description": "Name of orthosis or prosthesis worn ('No' if none)."},
        "disability": {"description": "Whether the subject self-reported any deficit/disability (Yes or No)."},
        "disability_2": {"description": "Name of self-reported disability ('No' if none)."},
        "falls_12m": {"description": "Number of unintentional falls in the last 12 months.", "unit": "1"},
        **{f"fes_{i}": {"description": f"Short FES-I item {i} score.", "unit": "1"} for i in range(1, 8)},
        "fes_t": {"description": "Short FES-I total score.", "unit": "1"},
        "fes_s": {"description": "Short FES-I concern category."},
        "ipaq_1a": {"description": "IPAQ-SV question 1a response."},
        "ipaq_1b": {"description": "IPAQ-SV question 1b response."},
        "ipaq_2a": {"description": "IPAQ-SV question 2a response."},
        "ipaq_2b": {"description": "IPAQ-SV question 2b response."},
        "ipaq_3a": {"description": "IPAQ-SV question 3a response."},
        "ipaq_3b": {"description": "IPAQ-SV question 3b response."},
        "ipaq_4a": {"description": "IPAQ-SV question 4a response (duration string as in source)."},
        "ipaq_4b": {"description": "IPAQ-SV question 4b response (duration string as in source)."},
        "ipaq_s": {"description": "IPAQ-SV physical activity category (Low, Moderate, or High)."},
        "tmt_time_a": {"description": "Trail Making Test part A completion time (capped at 300 s).", "unit": "s"},
        "tmt_errors_a": {"description": "Trail Making Test part A error count.", "unit": "1"},
        "tmt_time_b": {"description": "Trail Making Test part B completion time (capped at 300 s).", "unit": "s"},
        "tmt_errors_b": {"description": "Trail Making Test part B error count.", "unit": "1"},
        "best_1": {"description": "Mini-BESTest item 1 score.", "unit": "1"},
        "best_2": {"description": "Mini-BESTest item 2 score.", "unit": "1"},
        "best_3l": {"description": "Mini-BESTest item 3 (left side) score.", "unit": "1"},
        "best_3r": {"description": "Mini-BESTest item 3 (right side) score.", "unit": "1"},
        "best_4": {"description": "Mini-BESTest item 4 score.", "unit": "1"},
        "best_5": {"description": "Mini-BESTest item 5 score.", "unit": "1"},
        "best_6l": {"description": "Mini-BESTest item 6 (left side) score.", "unit": "1"},
        "best_6r": {"description": "Mini-BESTest item 6 (right side) score.", "unit": "1"},
        **{f"best_{i}": {"description": f"Mini-BESTest item {i} score.", "unit": "1"} for i in range(7, 15)},
        "best_t": {"description": "Mini-BESTest total score.", "unit": "1"},
        "date": {"description": "Evaluation date and time (yyyy-mm-dd hh:mm:ss.sss, local time, kept as text)."},
        "qc_duplicate_group": {
            "description": "Group label for trials whose source data files are byte-identical (e.g., 'BDS00973_BDS00974'; NULL when unique).",
        },
        "qc_recommended_include": {
            "description": "True for unique trials and the first copy of a byte-identical duplicate pair; False for subsequent identical copies (BDS00974).",
        },
        "qc_reasons": {
            "description": "Machine-readable QC tag list ([] for clean trials; ['duplicate_trial'] for BDS00974).",
        },
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file name inside the dataset folder."},
        "role": {"description": "File role in integration ('metadata' or 'data')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    SAMPLING_RATE_HZ = 100
    SAMPLES_PER_TRIAL = 6000  # 60 s at 100 Hz
    return (
        COORDINATE_SYSTEM,
        DATASET,
        DATA_FILE_PATTERN,
        IGNORED_FILES,
        KEY,
        METADATA_FILE,
        REFERENCES,
        SAMPLES_PER_TRIAL,
        SAMPLING_RATE_HZ,
        SIGNAL_COLUMN_MAP,
        SIGNAL_COLUMN_SPECS,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        SOURCE_SIGNAL_COLUMNS,
        TIME,
        TRIAL_COLUMN_OVERRIDES,
        TRIAL_COLUMN_SPECS,
    )


@app.cell
def _(DATASET, SOURCE_FOLDER):
    _args = mo.cli_args()
    _repo = mo.notebook_dir().parent
    _datasets = _args.get("datasets") or os.environ.get("IHDS_DATASETS") or _repo / "datasets"
    source_dir = Path(_datasets).expanduser() / SOURCE_FOLDER / "data"
    out_dir = Path(_args.get("out") or _repo / "data" / "integrated").expanduser() / DATASET
    legacy_file = Path(_args.get("legacy") or source_dir / f"{DATASET}.parquet").expanduser()
    write_without_button = "write" in _args  # e.g. for `marimo export ... -- --write`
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
    | Earlier output, for comparison | `{legacy_file}`{"" if legacy_file.is_file() else " (not found: comparison skipped)"} |
    | Environment | {" · ".join(f"{k} {v}" for k, v in _env.items())} |
    """
    )
    return legacy_file, out_dir, source_dir, write_without_button


@app.cell
def _():
    con = duckdb.connect()
    return (con,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 1. Source files

    Every file in the source folder must be either used or listed, with a reason, as left out. A
    new or renamed file therefore stops the integration instead of being skipped silently. The size
    and SHA-256 of each file used are recorded in `sources.parquet`.
    """)
    return


@app.cell
def _(DATA_FILE_PATTERN, IGNORED_FILES, METADATA_FILE, con, source_dir):
    inv = ihds.inventory(
        source_dir, metadata=[METADATA_FILE], data_pattern=DATA_FILE_PATTERN, ignored=IGNORED_FILES
    )
    inventory_checks = inv.checks()
    sources = ihds.source_manifest(con, inv)
    mo.vstack(
        [
            con.sql(
                f"SELECT role, count(*) AS files, round(sum(bytes) / 1e6, 1) AS MB FROM {sources} GROUP BY role ORDER BY role"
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
    ## 2. Metadata

    `BDSinfo.txt` is read with types inferred from all its rows, restricted to integers, doubles
    and text. The file is then read again with Python's `csv` module, and every cell must equal its
    text parsed exactly (`int`, correctly rounded `float`, or the text itself; an empty field is
    missing).
    """)
    return


@app.cell
def _(METADATA_FILE, TRIAL_COLUMN_OVERRIDES, con, inv, sources):
    con.execute(
        "CREATE OR REPLACE TABLE trials_raw AS SELECT * FROM read_csv(?, delim='\t', header=true, "
        f"sample_size=-1, auto_type_candidates={list(ihds.TEXT_TYPE_CANDIDATES)}, encoding='utf-8')",
        [str(inv.source_dir / METADATA_FILE)],
    )
    _raw_cols = [c for c, _ in ihds.describe(con, "trials_raw")]
    trial_column_map = {c: TRIAL_COLUMN_OVERRIDES.get(c, ihds.to_snake_case(c)) for c in _raw_cols}
    trial_renames = ihds.rename_table(con, "trials_raw", "trials_src", trial_column_map)
    con.execute("DROP TABLE trials_raw")
    metadata_checks = ihds.check_text_table(
        con, "trials_src", inv.source_dir / METADATA_FILE, column_map=trial_column_map
    )
    # Detect byte-identical source data files (e.g., BDS00973.txt == BDS00974.txt) without deleting raw rows.
    con.execute(
        f"""
        CREATE OR REPLACE TABLE trials AS
        WITH dup_files AS (
            SELECT regexp_replace(file, '\\.txt$', '') AS trial,
                   sha256,
                   string_agg(regexp_replace(file, '\\.txt$', ''), '_' ORDER BY file) OVER (PARTITION BY sha256) AS grp,
                   row_number() OVER (PARTITION BY sha256 ORDER BY file) AS rn,
                   count(*) OVER (PARTITION BY sha256) AS cnt
            FROM {sources}
            WHERE role = 'data'
        )
        SELECT t.*,
               CASE WHEN d.cnt > 1 THEN d.grp ELSE NULL END AS qc_duplicate_group,
               coalesce(d.rn = 1, true) AS qc_recommended_include,
               CASE WHEN d.cnt > 1 AND d.rn > 1 THEN ['duplicate_trial']::VARCHAR[] ELSE []::VARCHAR[] END AS qc_reasons
        FROM trials_src AS t
        LEFT JOIN dup_files AS d USING (trial)
        """
    )
    con.execute("DROP TABLE trials_src")
    trials = "trials"
    metadata_checks = metadata_checks + ihds.check_column_names(con, trials)
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Table": mo.ui.table(con.table(trials).pl(), page_size=10, selection=None),
                    "Columns": mo.ui.table(con.sql(f"SUMMARIZE {trials}").pl(), page_size=64, selection=None),
                    "Renamed columns": mo.ui.table(
                        [{"source_name": k, "name": v} for k, v in trial_renames.items()],
                        page_size=20,
                        selection=None,
                    ),
                }
            ),
            mo.ui.table(ihds.checks_table(metadata_checks), selection=None),
        ]
    )
    return metadata_checks, trial_column_map, trial_renames, trials


@app.cell
def _(KEY, con, trials):
    _columns = [c for c, _ in ihds.describe(con, trials) if c not in (KEY, "subject")]
    _distinct = ", ".join(
        f"max(n{i}) AS {ihds.sql_identifier(c)}" for i, c in enumerate(_columns)
    )
    _per_subject = ", ".join(
        f"count(DISTINCT {ihds.sql_identifier(c)}) + max(({ihds.sql_identifier(c)} IS NULL)::INT) AS n{i}"
        for i, c in enumerate(_columns)
    )
    _row = con.sql(
        f"SELECT {_distinct} FROM (SELECT subject, {_per_subject} FROM {trials} GROUP BY subject)"
    )
    _varying = [c for c, n in zip(_row.columns, _row.fetchall()[0]) if n > 1]
    mo.md(
        f"Columns that vary within a subject: {', '.join(f'`{c}`' for c in _varying)}. "
        f"The other {len(_columns) - len(_varying)} columns are constant for each subject and could "
        "form a subjects table in harmonization."
    )
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Signals

    All data files must have the documented header. They are then read in one pass with every
    signal column as a double, renamed to unit-free lowercase `snake_case`, and tagged with the
    `trial` key taken from the file name.
    """)
    return


@app.cell
def _(KEY, SIGNAL_COLUMN_MAP, SOURCE_SIGNAL_COLUMNS, con, inv):
    _headers = ihds.read_headers(inv.paths(inv.data))
    _expected = "\t".join(SOURCE_SIGNAL_COLUMNS)
    header_checks = [
        ihds.Check(
            "every data file has the documented header",
            " ".join(SOURCE_SIGNAL_COLUMNS),
            f"all {len(inv.data)} files"
            if list(_headers) == [_expected]
            else "; ".join(f"{h!r} in {len(f)} files" for h, f in _headers.items()),
            list(_headers) == [_expected],
        )
    ]
    ihds.require(header_checks)
    _select_signals = ", ".join(
        f"{ihds.sql_identifier(src)} AS {ihds.sql_identifier(SIGNAL_COLUMN_MAP[src])}"
        for src in SOURCE_SIGNAL_COLUMNS
    )
    con.execute(
        f"CREATE OR REPLACE TABLE signals AS "
        f"SELECT parse_filename(filename, true) AS {ihds.sql_identifier(KEY)}, {_select_signals} "
        "FROM read_csv(?, delim='\t', header=true, filename=true, encoding='utf-8', "
        f"columns={ihds.sql_struct(dict.fromkeys(SOURCE_SIGNAL_COLUMNS, 'DOUBLE'))})",
        [[str(p) for p in inv.paths(inv.data)]],
    )
    signals = "signals"
    signal_renames = {src: dst for src, dst in SIGNAL_COLUMN_MAP.items() if src != dst}
    mo.vstack(
        [
            mo.md(f"{con.sql(f'SELECT count(*) FROM {signals}').fetchall()[0][0]:,} samples read from {len(inv.data)} files."),
            con.sql(f"SELECT * FROM {signals} LIMIT 5").pl(),
        ]
    )
    return header_checks, signal_renames, signals


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Checks

    The metadata and the signals must describe the same trials, every table must use valid
    lowercase `snake_case` column names, and every trial must be a complete, regularly sampled
    recording.
    """)
    return


@app.cell
def _(
    KEY,
    SAMPLES_PER_TRIAL,
    SAMPLING_RATE_HZ,
    SIGNAL_COLUMN_MAP,
    SOURCE_SIGNAL_COLUMNS,
    TIME,
    con,
    header_checks,
    legacy_file,
    signals,
    sources,
    trial_column_map,
    trials,
):
    _dup_groups_obs = sorted(
        r[0]
        for r in con.sql(
            f"SELECT DISTINCT qc_duplicate_group FROM {trials} WHERE qc_duplicate_group IS NOT NULL"
        ).fetchall()
    )
    # Run legacy comparison BEFORE writing/committing any release
    legacy_checks: list[ihds.Check] = []
    if legacy_file.is_file():
        _old = f"read_parquet({ihds.sql_literal(legacy_file)})"
        _trial_select = ", ".join(
            f"{ihds.sql_identifier(new)} AS {ihds.sql_identifier(old)}"
            for old, new in trial_column_map.items()
        )
        _signal_select = ", ".join(
            [f'{ihds.sql_identifier("trial")} AS "Trial"']
            + [
                f"{ihds.sql_identifier(SIGNAL_COLUMN_MAP[old])} AS {ihds.sql_identifier(old)}"
                for old in SOURCE_SIGNAL_COLUMNS
            ]
        )
        _trials_v = f"(SELECT {_trial_select} FROM {trials})"
        _signals_v = f"(SELECT {_signal_select} FROM {signals})"
        _k = '"Trial"'
        _joined = f"(SELECT * FROM {_trials_v} AS t JOIN {_signals_v} AS s USING ({_k}))"
        _signal_list = ", ".join(ihds.sql_identifier(c) for c in SOURCE_SIGNAL_COLUMNS)
        _old_signals = f"(SELECT {_k}, {_signal_list} FROM {_old})"
        _old_trials = f"(SELECT DISTINCT * EXCLUDE ({_signal_list}) FROM {_old})"
        _columns = [(c, t) for c, t in ihds.describe(con, _trials_v) if c != "Trial"]
        _counts = []
        for _c, _t in _columns:
            _q = ihds.sql_identifier(_c)
            _differs = f"n.{_q} IS DISTINCT FROM o.{_q}"
            _one_ulp = f"coalesce(o.{_q} = nextafter(n.{_q}, o.{_q}), false)" if _t == "DOUBLE" else "false"
            _counts += [
                f"count(*) FILTER (WHERE {_differs})",
                f"count(*) FILTER (WHERE {_differs} AND NOT {_one_ulp})",
            ]
        _row = con.sql(
            f"SELECT count(*), {', '.join(_counts)} FROM {_trials_v} AS n JOIN {_old_trials} AS o USING ({_k})"
        ).fetchall()[0]
        _matched, _differ, _other = _row[0], _row[1::2], _row[2::2]
        _n_trials = con.sql(f"SELECT count(*) FROM {trials}").fetchall()[0][0]
        _old_rows = con.sql(f"SELECT count(*) FROM {_old_trials}").fetchall()[0][0]
        _ulp = {c: d - o for (c, _), d, o in zip(_columns, _differ, _other) if d - o}
        _other_cols = {c: o for (c, _), o in zip(_columns, _other) if o}
        _schema_new, _schema_old = ihds.describe(con, _joined), ihds.describe(con, _old)
        _same_signals = ihds.fingerprint(con, _old_signals) == ihds.fingerprint(con, _signals_v)
        _meta_parts = []
        if _ulp:
            _meta_parts.append(
                f"{sum(_ulp.values())} values one ulp away ("
                + ", ".join(f"{c}: {n}" for c, n in _ulp.items())
                + ")"
            )
        if _other_cols:
            _meta_parts.append(
                f"{sum(_other_cols.values())} other differences ("
                + ", ".join(f"{c}: {n}" for c, n in _other_cols.items())
                + ")"
            )
        legacy_checks = [
            ihds.Check(
                "legacy comparison: column names, order and types",
                f"{len(_schema_old)} columns of the earlier file",
                "identical" if _schema_new == _schema_old else "differ",
                _schema_new == _schema_old,
            ),
            ihds.Check(
                "legacy comparison: signals",
                "identical to the earlier file",
                "identical" if _same_signals else "differ",
                _same_signals,
            ),
            ihds.Check.equal("legacy comparison: trial count", _n_trials, _old_rows),
            ihds.Check.equal("legacy comparison: trials matched", _n_trials, _matched),
            ihds.Check(
                "legacy comparison: metadata values",
                "identical, or one ulp away",
                "; ".join(_meta_parts) if _meta_parts else "identical",
                not _other_cols,
            ),
        ]

    data_checks = (
        header_checks
        + [
            ihds.Check.equal(
                "observed byte-duplicate trial groups match BDS00973_BDS00974",
                ["BDS00973_BDS00974"],
                _dup_groups_obs,
            )
        ]
        + ihds.check_column_names(con, signals)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, trials, signals, KEY)
        + ihds.check_signals(
            con,
            signals,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            samples_per_key=SAMPLES_PER_TRIAL,
            start_time=1 / SAMPLING_RATE_HZ,
        )
        + legacy_checks
    )
    mo.ui.table(ihds.checks_table(data_checks), selection=None)
    return data_checks, legacy_checks


@app.cell
def _():
    write_button = mo.ui.run_button(label="Write Parquet files", kind="success")
    return (write_button,)


@app.cell(hide_code=True)
def _(write_button):
    mo.md(f"""
    ## 5. Write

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
    TIME,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
    inv,
    inventory_checks,
    metadata_checks,
    out_dir,
    signal_renames,
    signals,
    sources,
    trial_renames,
    trials,
    write_button,
    write_without_button,
):
    ihds.require(inventory_checks + metadata_checks + data_checks)
    mo.stop(
        mo.app_meta().mode == "edit" and not (write_button.value or write_without_button),
        mo.md(f"All checks passed. Click **Write Parquet files** to write to `{out_dir}`."),
    )
    _metadata = ihds.provenance(
        DATASET,
        "integration",
        "ihds_balance notebooks/santos16_integration.py",
        **REFERENCES,
    )
    _trial_cols = ihds.column_dictionary(
        con,
        trials,
        TRIAL_COLUMN_SPECS,
        source_names={new: old for old, new in trial_renames.items()},
    )
    _signal_cols = ihds.column_dictionary(
        con,
        signals,
        SIGNAL_COLUMN_SPECS,
        source_names={new: old for old, new in signal_renames.items()},
    )
    _source_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)
    modifications = [
        {
            "kind": "column_renaming",
            "description": (
                "Normalized all column names in trials and signals to lowercase snake_case and "
                "stripped embedded measurement units; original headers are preserved in each "
                "column's source_name field."
            ),
            "tables": {"trials": trial_renames, "signals": signal_renames},
        },
        {
            "kind": "duplicate_trial_qc_flags",
            "description": (
                "Added qc_duplicate_group and qc_recommended_include to trials.parquet by SHA-256 "
                "matching of source data files: BDS00973.txt and BDS00974.txt are byte-identical "
                "(same subject, Closed/Foam); both are preserved verbatim and BDS00974 is flagged "
                "qc_recommended_include = false."
            ),
        },
        {
            "kind": "trial_key_column",
            "description": "Added the trial key column to signals from each source data filename stem (BDSxxxxx.txt -> BDSxxxxx).",
        },
        {
            "kind": "row_ordering",
            "description": "Sorted trials by trial, signals by (trial, time), and sources by (role, file).",
        },
        {
            "kind": "excluded_files",
            "description": "Excluded duplicate or derived files present in the source directory.",
            "files": dict(inv.ignored),
        },
    ]
    with ihds.ReleaseStaging(out_dir) as _staging:
        _sd = _staging.stage_dir
        written = {
            "trials": ihds.write_parquet(con, trials, _sd / "trials.parquet", order_by=[KEY], metadata=_metadata),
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
            producer="ihds_balance notebooks/santos16_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "trials": {
                    "description": "Trial, subject and clinical evaluation metadata from BDSinfo.txt plus byte-duplicate QC flags (one row per trial).",
                    "primary_key": [KEY],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": f"Force platform time series from BDSxxxxx.txt at {SAMPLING_RATE_HZ} Hz (one row per sample).",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _signal_cols,
                },
                "sources": {
                    "description": "Inventory of every source file used, with byte size and SHA-256 digest.",
                    "primary_key": ["file"],
                    "columns": _source_cols,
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
    ## 6. Comparison with the earlier output

    Mapping the normalized `snake_case` column names back to the original headers and joining the
    new `trials` and `signals` tables must give the single table written by the earlier pandas
    notebook: the same 73 columns, in the same order and with the same types; identical signals;
    and the same metadata.

    One known difference: the earlier notebook read `BDSinfo.txt` without
    `float_precision='round_trip'`, and pandas' default parser is not always correctly rounded.
    Some `age`, `bmi` and `foot_len` values in the earlier file are therefore one unit in the last
    place (about 1e-16 relative) away from the number written in the source. The values here equal
    the source text exactly (section 2). The check below accepts these differences and no others.
    """)
    return


@app.cell
def _(legacy_checks, legacy_file):
    _out = (
        mo.ui.table(ihds.checks_table(legacy_checks), selection=None)
        if legacy_checks
        else mo.md(f"`{legacy_file}` not found: comparison skipped.")
    )
    _out
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 7. Using the integrated tables

    The folder opens directly with `readdata.Release` (or with DuckDB, Polars, R, or MATLAB
    `parquetread`). Because all column names are lowercase `snake_case` without units, no quoting
    is needed in SQL; units and coordinate conventions live in `release.metadata`.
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
        -- Trials and subjects per age group and condition
        SELECT age_group, vision, surface, count(*) AS trials, count(DISTINCT subject) AS subjects
        FROM trials
        GROUP BY ALL
        ORDER BY ALL
        """,
        engine=query_con,
    )
    return


@app.cell
def _(query_con):
    _df = mo.sql(
        """
        -- Older adults: mean range of the centre of pressure per condition (units in metadata: cm)
        SELECT t.vision, t.surface, count(*) AS trials,
               round(avg(s.range_x), 2) AS mean_cop_x_range_cm,
               round(avg(s.range_y), 2) AS mean_cop_y_range_cm
        FROM trials AS t
        JOIN (
            SELECT trial,
                   max(cop_x) - min(cop_x) AS range_x,
                   max(cop_y) - min(cop_y) AS range_y
            FROM signals
            GROUP BY trial
        ) AS s USING (trial)
        WHERE t.age_group = 'Old'
        GROUP BY ALL
        ORDER BY ALL
        """,
        engine=query_con,
    )
    return


@app.cell
def _(query_con):
    _df = mo.sql(
        """
        -- The single table of the earlier notebook, as a join
        SELECT *
        FROM trials
        JOIN signals USING (trial)
        LIMIT 100
        """,
        engine=query_con,
    )
    return


@app.cell(hide_code=True)
def _(data_checks, inventory_checks, legacy_checks, metadata_checks, written):
    ihds.require(legacy_checks)
    _all = (
        inventory_checks
        + metadata_checks
        + data_checks
        + [c for w in written.values() for c in w.checks]
        + legacy_checks
    )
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
