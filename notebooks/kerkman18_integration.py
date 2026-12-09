import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="kerkman18 integration")

with app.setup:
    import os
    import re
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `kerkman18` dataset

    **Integration** gathers the metadata and force-platform data files of one dataset into typed,
    validated Parquet tables while keeping raw signal values, sampling rate and coordinate system
    unchanged. To make access uniform across SQL, Python, R and MATLAB, column names are normalized
    to unit-free lowercase `snake_case`, and every modification—along with source units,
    coordinate/axis conventions and original column names—is recorded in `metadata.json`.
    **Harmonization** (converting transducer voltages to forces/COP, common units, axes and
    sampling across datasets) is a later step.

    > Kerkman J, Daffertshofer A, Boonstra T (2018) Muscle activity, ground reaction forces and
    > pointing performance during postural control tasks in healthy adults [Data set]. *Zenodo*.
    > <https://doi.org/10.5281/zenodo.1185196>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/kerkman18_integration.py              # interactive
    uv run python notebooks/kerkman18_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/kerkman18_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/kerkman18_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Kerkman18/data` in the repository (a local link to the
    dataset collection), from `$IHDS_DATASETS/Kerkman18/data`, or from `--datasets`. Outputs go to
    `data/integrated/kerkman18/`, which git ignores, or to `<--out>/kerkman18/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Postural control recordings from 14 healthy adults (7 women, 7 men, 19.8–53.8 years, 10
    right-handed, 4 left-handed) in a 3 × 3 full-factorial design varying **stability** (normal
    standing on a 13.5 cm block, anterior-posterior balance board, or medial-lateral balance board,
    height 14 cm) and **pointing** (no pointing, unimanual, or bimanual laser pointing), with 6
    thirty-second repetitions per condition (738 recorded trials; subjects 4 and 5 each have 45
    instead of 54 trials).

    - **Force platform (`FP_S<subject>C<condition>T<rep>.csv`, 738 files):** raw transducer
      voltages (`x1`, `x2`, `y1`, `y2`, `z1`, `z2`, `z3`, `z4`, in **Volts**) from a Kistler 9281B
      force platform (quoted verbatim from `InformationData.pdf`: *"a Kistler force platform
      (9281B, 0.12×0.20m) and sampled at 200 Hz"* — note on a Kistler 9281B 400×600 mm plate,
      `a = 0.12 m` and `b = 0.20 m` are standard transducer half-offsets from center, i.e. full
      sensor separation `0.24 × 0.40 m`; treating `0.12 × 0.20 m` as full separation would 2×
      mis-scale COP). Six thousand samples per 30 s trial (`time = 0.005` to `30.000` s).
      Sensor-to-foot vertical distance is `0.205 m` in normal standing and `0.195 m` in
      instability conditions.
    - **Coverage & voltage-offset QC (`KER-1`, `KER-2`):** Although `InformationData.pdf` Table 1
      says *"one missing trial"* for subjects 3, 4, and 5, observed force-platform files are
      complete for S3 (54 trials) while S4 and S5 each lack rep `T6` across all 9 conditions (45
      trials each; reconciled in `subjects.n_trials_observed` and `coverage_reconciliation_note`).
      Twelve trials exhibit summed vertical voltage (`z1+z2+z3+z4`) deviating >5% below the
      subject median (−6.8% to −40.8%; `FP_S2C1T1` has `z3 < 0` across all 6,000 samples) and are
      flagged via `trials.qc_voltage_offset_anomaly`.
    - **Excluded modalities:** EMG (`2 kHz`, 36 muscles) and laser-pointing video (`29.97 Hz`) from
      the full Zenodo archive are not part of this force-platform balance integration.
    - **Metadata (`InformationData.pdf`):** participant characteristics (Table 1) and condition
      mapping (Table 2) are provided only in PDF form and transcribed explicitly into
      `subjects.parquet` and `trials.parquet`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | Participant metadata transcribed from `InformationData.pdf` Table 1 (14 rows) |
    | `trials.parquet` | trial | `trial` | Trial index parsed from `FP_S*C*T*.csv` filenames joined with Table 2 conditions (738 rows) |
    | `signals.parquet` | sample | `(trial, time)` | Raw Kistler 9281B force-plate transducer voltages at 200 Hz (4,428,000 rows) |
    | `sources.parquet` | source file | `file` | Name, role, byte size and SHA-256 of all 739 source files used |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes), platform geometry and every modification from source |

    **Changes relative to the source:** none to signal values, units (Volts), sampling rate (200 Hz)
    or channel names (source headers are already lowercase `snake_case`). Only force-platform CSVs
    are integrated (EMG/video excluded); subject and condition tables are transcribed from
    `InformationData.pdf`; `trial` keys are added from filenames; rows are sorted deterministically;
    and legacy `kerkman18.parquet` is excluded.
    """)
    return


@app.cell
def _():
    DATASET = "kerkman18"
    SOURCE_FOLDER = "Kerkman18"
    REFERENCES = {
        "data": "https://doi.org/10.5281/zenodo.1185196",
    }
    METADATA_FILE = "InformationData.pdf"
    DATA_FILE_PATTERN = r"FP_S\d+C\d+T\d+\.csv"
    FILENAME_RE = re.compile(r"^FP_S(\d+)C(\d+)T(\d+)\.csv$")
    IGNORED_FILES = {
        "kerkman18.parquet": "output of the earlier 2025 pandas notebook (single denormalized file)",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 200
    SAMPLES_PER_TRIAL = 6000  # 30 s at 200 Hz
    SIGNAL_COLUMNS = ("time", "x1", "x2", "y1", "y2", "z1", "z2", "z3", "z4")

    # Transcribed verbatim from Table 1 of InformationData.pdf
    SUBJECTS_DATA = [
        (1, "female", 24.37, "right", None),
        (2, "male", 20.83, "right", None),
        (3, "male", 24.42, "right", "one missing trial"),
        (4, "female", 25.25, "right", "one missing trial"),
        (5, "female", 22.78, "right", "one missing trial"),
        (6, "male", 21.52, "right", None),
        (7, "female", 25.22, "left", None),
        (8, "female", 19.76, "left", None),
        (9, "female", 23.59, "right", None),
        (10, "male", 22.38, "left", None),
        (11, "male", 53.79, "right", None),
        (12, "male", 26.03, "right", None),
        (13, "female", 27.55, "left", None),
        (14, "male", 21.64, "right", None),
    ]
    # Transcribed verbatim from Table 2 of InformationData.pdf
    CONDITIONS = {
        1: ("normal standing", "no"),
        2: ("normal standing", "unimanual"),
        3: ("normal standing", "bimanual"),
        4: ("anterior-posterior instability", "no"),
        5: ("anterior-posterior instability", "unimanual"),
        6: ("anterior-posterior instability", "bimanual"),
        7: ("medial-lateral instability", "no"),
        8: ("medial-lateral instability", "unimanual"),
        9: ("medial-lateral instability", "bimanual"),
    }
    COORDINATE_SYSTEM = {
        "convention": "Kistler 9281B force platform raw transducer channels (uncalibrated Volt signals, unchanged)",
        "handedness": "right",
        "axes": {
            "x": "horizontal transducer axis x (channels x1, x2)",
            "y": "horizontal transducer axis y (channels y1, y2)",
            "z": "vertical transducer axis z (channels z1, z2, z3, z4)",
        },
        "origin": (
            "Kistler 9281B sensor center (InformationData.pdf verbatim: 'a Kistler force platform "
            "(9281B, 0.12x0.20m)'; per Kistler 9281B spec, a=0.12 m and b=0.20 m are half-offsets "
            "from plate center, giving full sensor separation 0.24 x 0.40 m)"
        ),
        "force_polarity": "raw_transducer_voltage",
        "notes": (
            "Channels x1..z4 are raw Kistler 9281B transducer outputs in Volts at 200 Hz, NOT "
            "calibrated to Newtons, and the Zenodo deposit does not supply amplifier gain / "
            "calibration factors needed to recover absolute force in N. Relative COP estimation from "
            "voltage ratios assumes matched gain and zero baseline offset across z1..z4 — it is "
            "biased on the 12 voltage-offset anomaly trials flagged by trials.qc_voltage_offset_anomaly "
            "(including FP_S2C1T1 where z3 < 0 for all 6,000 samples) and would be 2x mis-scaled if "
            "half-offsets 0.12 x 0.20 m were mistaken for full sensor separation. Distance between "
            "feet and force-plate sensors is 0.205 m in normal stability (block height 13.5 cm) and "
            "0.195 m in instability conditions (balance board height 14 cm)."
        ),
    }
    EXPECTED_MISSING_FILES = tuple(
        f"FP_S{s}C{c}T6.csv" for s in (4, 5) for c in range(1, 10)
    )
    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant identifier (1 to 14, from InformationData.pdf Table 1)."},
        "gender": {"description": "Participant's gender ('female' or 'male')."},
        "age": {"description": "Participant's age in years.", "unit": "a"},
        "handedness": {"description": "Dominant hand ('right' or 'left')."},
        "comments": {"description": "Verbatim notes from Table 1 of InformationData.pdf (NULL if blank)."},
        "n_trials_observed": {"description": "Observed count of integrated force-platform CSV trials (54 for S1-S3/S6-S14; 45 for S4-S5).", "unit": "1"},
        "coverage_reconciliation_note": {"description": "Reconciliation of InformationData.pdf Table 1 'one missing trial' note against observed force-platform CSVs."},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier equal to the CSV filename stem (e.g. 'FP_S1C1T1')."},
        "subject": {"description": "Participant identifier matching subjects.subject (1 to 14)."},
        "condition": {"description": "Experimental condition code (1 to 9, from InformationData.pdf Table 2).", "unit": "1"},
        "rep": {"description": "Trial repetition number within condition (1 to 6).", "unit": "1"},
        "stability": {"description": "Postural stability condition ('normal standing', 'anterior-posterior instability', or 'medial-lateral instability')."},
        "pointing": {"description": "Laser pointing condition ('no', 'unimanual', or 'bimanual')."},
        "z_sum_mean_v": {"description": "Trial mean summed vertical transducer voltage (z1+z2+z3+z4).", "unit": "V"},
        "z_sum_rel_dev_from_subj_median": {"description": "Relative deviation of z_sum_mean_v from the subject's median across trials.", "unit": "1"},
        "qc_voltage_offset_anomaly": {"description": "True when z_sum_rel_dev_from_subj_median < -0.05 (12 trials, -6.8% to -40.8%; biased for voltage-ratio COP)."},
        "qc_recommended_include": {"description": "True when trial has no vertical voltage-offset anomaly (not qc_voltage_offset_anomaly)."},
        "qc_reasons": {"description": "Machine-readable QC tags (voltage_offset_anomaly, negative_z3_all_samples)."},
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Elapsed time within the 30 s trial (0.005 to 30.000 s at 200 Hz).", "unit": "s"},
        "x1": {"description": "Kistler 9281B x-direction transducer channel 1 voltage.", "unit": "V", "axis": "x"},
        "x2": {"description": "Kistler 9281B x-direction transducer channel 2 voltage.", "unit": "V", "axis": "x"},
        "y1": {"description": "Kistler 9281B y-direction transducer channel 1 voltage.", "unit": "V", "axis": "y"},
        "y2": {"description": "Kistler 9281B y-direction transducer channel 2 voltage.", "unit": "V", "axis": "y"},
        "z1": {"description": "Kistler 9281B z-direction transducer channel 1 voltage.", "unit": "V", "axis": "z"},
        "z2": {"description": "Kistler 9281B z-direction transducer channel 2 voltage.", "unit": "V", "axis": "z"},
        "z3": {"description": "Kistler 9281B z-direction transducer channel 3 voltage.", "unit": "V", "axis": "z"},
        "z4": {"description": "Kistler 9281B z-direction transducer channel 4 voltage.", "unit": "V", "axis": "z"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file name inside the dataset folder."},
        "role": {"description": "File role in integration ('metadata' or 'data')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        CONDITIONS,
        COORDINATE_SYSTEM,
        DATASET,
        DATA_FILE_PATTERN,
        EXPECTED_MISSING_FILES,
        FILENAME_RE,
        IGNORED_FILES,
        KEY,
        METADATA_FILE,
        REFERENCES,
        SAMPLES_PER_TRIAL,
        SAMPLING_RATE_HZ,
        SIGNAL_COLUMNS,
        SIGNAL_COLUMN_SPECS,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        SUBJECTS_DATA,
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

    Every file in `datasets/Kerkman18/data` must be `InformationData.pdf`, a force-platform CSV
    matching `FP_S<subject>C<condition>T<rep>.csv`, or documented as ignored.
    """)
    return


@app.cell
def _(DATA_FILE_PATTERN, EXPECTED_MISSING_FILES, IGNORED_FILES, METADATA_FILE, con, source_dir):
    inv = ihds.inventory(
        source_dir, metadata=[METADATA_FILE], data_pattern=DATA_FILE_PATTERN, ignored=IGNORED_FILES
    )
    _expected_all = [
        f"FP_S{s}C{c}T{r}.csv" for s in range(1, 15) for c in range(1, 10) for r in range(1, 7)
    ]
    inventory_checks = inv.checks() + [
        ihds.check_expected_set(
            "COV-1/KER-1: exact 738 force-platform CSVs (14x9x6 minus S4/S5 T6)",
            _expected_all,
            inv.data,
            allow_missing=EXPECTED_MISSING_FILES,
        ),
    ]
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
    ## 2. Subject & trial metadata (`subjects`, `trials`)

    Subject characteristics are transcribed from Table 1 of `InformationData.pdf`, and the 738
    trial records are parsed from `FP_S*C*T*.csv` filenames and joined with Table 2 condition
    labels.
    """)
    return


@app.cell
def _(CONDITIONS, FILENAME_RE, SUBJECTS_DATA, con, inv):
    _trial_rows = []
    _obs_by_subj: dict[int, int] = {}
    _bad_names: list[str] = []
    for _fname in inv.data:
        _m = FILENAME_RE.fullmatch(_fname)
        if _m is None:
            _bad_names.append(_fname)
            continue
        _subj, _cond, _rep = (int(x) for x in _m.groups())
        _stab, _point = CONDITIONS[_cond]
        _trial_rows.append((_fname[:-4], _subj, _cond, _rep, _stab, _point))
        _obs_by_subj[_subj] = _obs_by_subj.get(_subj, 0) + 1

    _subj_rows = []
    for _sid, _gender, _age, _hand, _comm in SUBJECTS_DATA:
        _nobs = _obs_by_subj.get(_sid, 0)
        if _sid == 3:
            _note = "PDF Table 1 states 'one missing trial', but all 54 force-platform CSVs are present."
        elif _sid in (4, 5):
            _note = "PDF Table 1 states 'one missing trial', but rep T6 is absent across all 9 conditions (45/54 FP CSVs present)."
        else:
            _note = "Complete (54/54 FP CSVs)."
        _subj_rows.append((_sid, _gender, _age, _hand, _comm, _nobs, _note))

    con.execute(
        "CREATE OR REPLACE TABLE subjects ("
        "subject BIGINT, gender VARCHAR, age DOUBLE, handedness VARCHAR, comments VARCHAR, "
        "n_trials_observed BIGINT, coverage_reconciliation_note VARCHAR)"
    )
    con.executemany("INSERT INTO subjects VALUES (?, ?, ?, ?, ?, ?, ?)", _subj_rows)
    subjects = "subjects"

    con.execute(
        "CREATE OR REPLACE TABLE trials_base ("
        "trial VARCHAR, subject BIGINT, condition BIGINT, rep BIGINT, stability VARCHAR, pointing VARCHAR)"
    )
    con.executemany("INSERT INTO trials_base VALUES (?, ?, ?, ?, ?, ?)", _trial_rows)
    trials_base = "trials_base"

    _expected_subj_counts = {s: (45 if s in (4, 5) else 54) for s in range(1, 15)}
    metadata_checks = (
        [
            ihds.Check.equal("all CSV filenames match FP_S<subj>C<cond>T<rep>.csv", [], _bad_names),
            ihds.Check.equal("subjects transcribed from InformationData.pdf Table 1", 14, len(SUBJECTS_DATA)),
            ihds.check_counts("KER-1: observed trials per subject", _expected_subj_counts, _obs_by_subj),
        ]
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials_base)
    )
    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Subjects": mo.ui.table(con.table(subjects).pl(), page_size=14, selection=None),
                    "Trials (base)": mo.ui.table(con.table(trials_base).pl(), page_size=10, selection=None),
                }
            ),
            mo.ui.table(ihds.checks_table(metadata_checks), selection=None),
        ]
    )
    return metadata_checks, subjects, trials_base


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Signals (`signals`) & Voltage-Offset QC (`trials`)

    All 738 force-platform CSV files must share the header `time,x1,x2,y1,y2,z1,z2,z3,z4` (already
    lowercase `snake_case`). They are loaded in one pass as doubles, tagged with the `trial` key,
    and summarized for `KER-2` vertical voltage-offset anomalies (`> 5%` below subject median).
    """)
    return


@app.cell
def _(KEY, SIGNAL_COLUMNS, con, inv, trials_base):
    _headers = ihds.read_headers(inv.paths(inv.data))
    _expected = ",".join(SIGNAL_COLUMNS)
    header_checks = [
        ihds.Check(
            "every data file has the documented header",
            " ".join(SIGNAL_COLUMNS),
            f"all {len(inv.data)} files"
            if list(_headers) == [_expected]
            else "; ".join(f"{h!r} in {len(f)} files" for h, f in _headers.items()),
            list(_headers) == [_expected],
        )
    ]
    ihds.require(header_checks)
    con.execute(
        f"CREATE OR REPLACE TABLE signals AS "
        f"SELECT parse_filename(filename, true) AS {ihds.sql_identifier(KEY)}, * EXCLUDE (filename) "
        "FROM read_csv(?, delim=',', header=true, filename=true, encoding='utf-8', "
        f"columns={ihds.sql_struct(dict.fromkeys(SIGNAL_COLUMNS, 'DOUBLE'))})",
        [[str(p) for p in inv.paths(inv.data)]],
    )
    signals = "signals"
    con.execute(
        f"""
        CREATE OR REPLACE TABLE trials AS
        WITH per_trial AS (
            SELECT s.trial,
                   t.subject,
                   fsum((s.z1 + s.z2 + s.z3 + s.z4) ORDER BY s.time) / count(*) AS z_sum_mean_v,
                   max(s.z3) < 0 AS z3_all_neg
            FROM {signals} AS s
            JOIN {trials_base} AS t USING (trial)
            GROUP BY s.trial, t.subject
        ),
        med AS (
            SELECT subject, median(z_sum_mean_v) AS med_v
            FROM per_trial
            GROUP BY subject
        ),
        scored AS (
            SELECT p.trial,
                   p.z_sum_mean_v,
                   (p.z_sum_mean_v - m.med_v) / m.med_v AS z_sum_rel_dev_from_subj_median,
                   ((p.z_sum_mean_v - m.med_v) / m.med_v) < -0.05 AS qc_voltage_offset_anomaly,
                   p.z3_all_neg
            FROM per_trial AS p
            JOIN med AS m USING (subject)
        )
        SELECT tb.*,
               sc.z_sum_mean_v,
               sc.z_sum_rel_dev_from_subj_median,
               sc.qc_voltage_offset_anomaly,
               NOT sc.qc_voltage_offset_anomaly AS qc_recommended_include,
               list_filter(
                   [
                       CASE WHEN sc.qc_voltage_offset_anomaly THEN 'voltage_offset_anomaly' END,
                       CASE WHEN sc.z3_all_neg THEN 'negative_z3_all_samples' END
                   ],
                   lambda x: x IS NOT NULL
               ) AS qc_reasons
        FROM {trials_base} AS tb
        JOIN scored AS sc USING (trial)
        ORDER BY tb.subject, tb.condition, tb.rep
        """
    )
    trials = "trials"
    _flagged = [
        r[0]
        for r in con.sql("SELECT trial FROM trials WHERE qc_voltage_offset_anomaly ORDER BY trial").fetchall()
    ]
    header_checks.append(
        ihds.Check.equal(
            "KER-2: voltage-offset anomaly trial set (12 trials < -5% subject median)",
            sorted([
                "FP_S2C1T1", "FP_S2C6T1", "FP_S2C1T2", "FP_S3C1T6", "FP_S3C1T5", "FP_S2C4T2",
                "FP_S11C6T4", "FP_S11C6T3", "FP_S3C2T2", "FP_S3C2T1", "FP_S2C3T2", "FP_S2C4T1",
            ]),
            _flagged,
        )
    )
    mo.vstack(
        [
            mo.md(
                f"{con.sql(f'SELECT count(*) FROM {signals}').fetchall()[0][0]:,} samples read "
                f"from {len(inv.data)} files; {len(_flagged)} voltage-offset anomaly trials flagged."
            ),
            con.sql(f"SELECT * FROM {signals} LIMIT 5").pl(),
        ]
    )
    return header_checks, signals, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Checks

    Every table uses valid lowercase `snake_case` names, `subjects.subject` matches `trials.subject`,
    `trials.trial` matches `signals.trial`, and every trial has 6,000 finite samples at 200 Hz
    starting at `time = 0.005` s.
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
    header_checks,
    signals,
    sources,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    data_checks = (
        header_checks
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
            start_time=1 / SAMPLING_RATE_HZ,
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
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
    inv,
    inventory_checks,
    metadata_checks,
    out_dir,
    signals,
    sources,
    subjects,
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
        "ihds_balance notebooks/kerkman18_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _sig_cols = ihds.column_dictionary(con, signals, SIGNAL_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "approved_modality_exception_force_platform_only",
            "description": (
                "Integrated the 738 Kistler 9281B force-platform CSV files (200 Hz raw transducer "
                "voltages in Volts). Upstream EMG.zip (11.9 GB high-rate 36-channel sEMG) and video "
                "recordings on Zenodo are omitted as an approved storage-practicality exception."
            ),
        },
        {
            "kind": "metadata_transcribed_from_pdf",
            "description": (
                "Transcribed subject characteristics (Table 1) and experimental condition labels "
                "(Table 2) from InformationData.pdf into subjects.parquet and trials.parquet, "
                "joining trial keys parsed from FP_S<subject>C<condition>T<rep>.csv filenames."
            ),
        },
        {
            "kind": "trial_key_column",
            "description": "Added the trial key column to signals from each source CSV filename stem (FP_S*C*T*.csv).",
        },
        {
            "kind": "row_ordering",
            "description": "Sorted subjects by subject, trials by (subject, condition, rep), signals by (trial, time), and sources by (role, file).",
        },
        {
            "kind": "excluded_files",
            "description": "Excluded the legacy 2025 denormalized Parquet output.",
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
                con, trials, _sd / "trials.parquet", order_by=[SUBJECT_KEY, "condition", "rep"], metadata=_metadata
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
            producer="ihds_balance notebooks/kerkman18_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant characteristics transcribed from InformationData.pdf Table 1 (one row per subject).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Trial index and 3x3 stability x pointing conditions parsed from filenames and Table 2 (738 trials).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": f"Raw uncalibrated Kistler 9281B force-platform transducer voltages (V) at {SAMPLING_RATE_HZ} Hz (one row per sample).",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _sig_cols,
                },
                "sources": {
                    "description": "Inventory of every source file used, with byte size and SHA-256 digest.",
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
    ## 6. Using the integrated tables

    The folder opens directly with `readdata.Release` (or with DuckDB, Polars, R, or MATLAB
    `parquetread`), using clean unquoted SQL across `subjects`, `trials` and `signals`.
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
        -- Trial counts and mean sum of vertical transducer voltages (V) per condition
        SELECT t.condition, t.stability, t.pointing, count(*) AS trials,
               round(avg(s.mean_z_sum), 3) AS mean_z_sum_v
        FROM trials AS t
        JOIN (
            SELECT trial, avg(z1 + z2 + z3 + z4) AS mean_z_sum
            FROM signals
            GROUP BY trial
        ) AS s USING (trial)
        GROUP BY ALL
        ORDER BY t.condition
        """,
        engine=query_con,
    )
    return


@app.cell(hide_code=True)
def _(data_checks, inventory_checks, metadata_checks, written):
    _all = (
        inventory_checks
        + metadata_checks
        + data_checks
        + [c for w in written.values() for c in w.checks]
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
