import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="boari21 integration")

with app.setup:
    import csv
    import os
    import re
    import tempfile
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `boari21` dataset

    **Integration** gathers the metadata file and all data files of one dataset into typed,
    validated Parquet tables while keeping raw signal values, sampling rate and coordinate system
    unchanged. To make access uniform across SQL, Python, R and MATLAB, column names are normalized
    to unit-free lowercase `snake_case`, and every modification—along with source units,
    coordinate/axis conventions and original column names—is recorded in `metadata.json`.
    **Harmonization** (common names, units, coordinate system, rounding and sampling across
    datasets) is a later step.

    > Coelho DB (2022, orig. 2021) A dataset with ground reaction forces of human balance in Parkinson's disease
    > (Version 6). *figshare*. <https://doi.org/10.6084/m9.figshare.13530587.v6>
    > de Oliveira CEN et al. (2022) A Public Data Set With Ground Reaction Forces of Human Balance
    > in Individuals With Parkinson's Disease. *Frontiers in Neuroscience*, 16:865882.
    > <https://doi.org/10.3389/fnins.2022.865882>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/boari21_integration.py              # interactive
    uv run python notebooks/boari21_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/boari21_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/boari21_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Boari21/data` in the repository (a local link to the dataset
    collection), from `$IHDS_DATASETS/Boari21/data`, or from `--datasets`. Outputs go to
    `data/integrated/boari21/`, which git ignores, or to `<--out>/boari21/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Ground reaction forces (GRF), moments, free moment, and center of pressure (COP) from 32
    individuals with idiopathic Parkinson's disease (44–82 years in `PDPDSinfo.txt` [article text
    reports 44–81], Hoehn & Yahr 1–4, 13 labeled `freezers` in `PDPDSinfo.txt` [article text
    reports 14]), each evaluated under **ON** and **OFF** dopaminergic medication in four
    30 s quiet-standing conditions with three repetitions each: rigid (`rs`) or foam/unstable
    (`us`) surface, eyes open (`eo`) or eyes closed (`ec`).

    **Signals (`PDPDSXX_{on,off}_{rs,us} {eo,ec}_R.txt`, 767 files):** sampled at 100 Hz on an
    AMTI OPT4006001000 force platform (transformed to the motion-capture laboratory frame via
    Cortex 7.0) and smoothed with a 10 Hz 4th-order zero-lag low-pass Butterworth filter.
    Upstream, `COPap` and `COPml` are **mean-removed per trial** (mean $\approx 0$ to
    $< 10^{-14}\,\text{m}$), whereas moments (`Mml`, `Map`, `Mv`, `Mfree`) are not centered.
    765 trials last 30 s (3,000 samples); two trials of subject 11 (`PDPDS11_on_us ec_1`, 1,656
    samples; `PDPDS11_on_us ec_2`, 876 samples) were stopped early, and `PDPDS11_on_us ec_3` was
    not recorded (767 of 768 planned trials).

    **Metadata (`PDPDSinfo.txt`, 32 subjects × 39 columns):** demographics, disease history,
    L-Dopa equivalent dose, freezing-of-gait status/score, clinical subtype, and ON/OFF clinical
    assessments (Hoehn & Yahr, MoCA, UPDRS-II, UPDRS-III and subscores, Mini-BESTest, FES-I).
    The source file is Windows-1252 (`cp1252`) encoded and contains 72 blank trailing lines and
    2 empty trailing tab-separated columns from spreadsheet export.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    Because `PDPDSinfo.txt` has one row per subject (32 rows) while trial conditions live in the
    767 data filenames, subject metadata and trial indices are stored in separate tables linked by
    `id` / `trial`:

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `id` | `PDPDSinfo.txt` (32 rows × 39 `snake_case` columns) |
    | `trials.parquet` | trial | `trial` | Trial conditions parsed from filenames (`subject`, `id`, `medication`, `surface`, `vision`, `rep`, `n_samples`; 767 rows) |
    | `signals.parquet` | sample | `(trial, time)` | Force-platform GRF, moments, free moment and COP at 100 Hz (2,297,532 rows) |
    | `sources.parquet` | source file | `file` | Name, role, byte size and SHA-256 of all 768 source files used |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes, `source_name`), coordinate conventions and all modifications from source |

    **Changes relative to the source:** none to numerical values, sampling rate or coordinate system.
    Empty trailing lines/columns in `PDPDSinfo.txt` are verified empty and stripped, `cp1252` is
    decoded to UTF-8, column names are normalized to unit-free lowercase `snake_case`, trial
    metadata is parsed from filenames into `trials.parquet`, rows are sorted deterministically, and
    the legacy `boari21.parquet` file is excluded.
    """)
    return


@app.cell
def _():
    DATASET = "boari21"
    SOURCE_FOLDER = "Boari21"
    REFERENCES = {
        "article": "https://doi.org/10.3389/fnins.2022.865882",
        "data": "https://doi.org/10.6084/m9.figshare.13530587.v6",
    }
    METADATA_FILE = "PDPDSinfo.txt"
    DATA_FILE_PATTERN = r"PDPDS\d{2}_(?:on|off)_(?:rs|us) (?:eo|ec)_\d\.txt"
    FILENAME_RE = re.compile(r"^PDPDS(\d{2})_(on|off)_(rs|us) (eo|ec)_(\d)\.txt$")
    IGNORED_FILES = {
        "boari21.parquet": "output of the earlier 2024 pandas notebook (single denormalized file)",
    }
    KEY = "trial"
    SUBJECT_ID_KEY = "id"
    TIME = "time"
    SAMPLING_RATE_HZ = 100
    EXPECTED_SUBJECTS = 32
    EXPECTED_INFO_COLS = 39
    EXPECTED_TRAILING_BLANK_LINES = 72
    EXPECTED_FULL_TRIAL_SAMPLES = 3000  # 30 s at 100 Hz
    EXPECTED_MISSING_FILES = frozenset({"PDPDS11_on_us ec_3.txt"})
    EXPECTED_DATA_FILES = frozenset(
        f"PDPDS{s:02d}_{med}_{surf} {vis}_{rep}.txt"
        for s in range(1, EXPECTED_SUBJECTS + 1)
        for med in ("on", "off")
        for surf in ("rs", "us")
        for vis in ("eo", "ec")
        for rep in (1, 2, 3)
    ) - EXPECTED_MISSING_FILES
    EXPECTED_SHORT_TRIALS = {
        "PDPDS11_on_us ec_1": 1656,
        "PDPDS11_on_us ec_2": 876,
    }

    SOURCE_SIGNAL_COLUMNS = (
        "Time [s]",
        "GRFml [N]",
        "GRFap [N]",
        "GRFv [N]",
        "Mml [N.m]",
        "Map [N.m]",
        "Mv [N.m]",
        "Mfree [N.m]",
        "COPml [m]",
        "COPap [m]",
    )
    SIGNAL_COLUMN_MAP = {
        "Time [s]": "time",
        "GRFml [N]": "grf_ml",
        "GRFap [N]": "grf_ap",
        "GRFv [N]": "grf_v",
        "Mml [N.m]": "m_ml",
        "Map [N.m]": "m_ap",
        "Mv [N.m]": "m_v",
        "Mfree [N.m]": "m_free",
        "COPml [m]": "cop_ml",
        "COPap [m]": "cop_ap",
    }
    SUBJECT_COLUMN_MAP = {
        "ID": "id",
        "Gender": "gender",
        "Age": "age",
        "Height (cm)": "height",
        "Weight (kg)": "weight",
        "BMI (kg/m2)": "bmi",
        "Ortho-Prosthesis": "ortho_prosthesis",
        "Years of formal study": "years_of_formal_study",
        "Disease duration (years)": "disease_duration",
        "L-Dopa equivalent units (mg\u2022day-1)": "l_dopa_equivalent_units",
        "FoG group": "fog_group",
        "FoG-Q (score)": "fog_q",
        "PIGD or TD": "pigd_or_td",
        "Initial symptoms": "initial_symptoms",
        "Is there a family history of PD? Who?": "family_history_pd",
        "Do you feel improvement after using the antiparkinsonian medicine?": "medication_improvement",
        "Have you ever had any type of surgery? Which?": "surgery",
        "Any rehabilitation or physical activity?": "rehabilitation_or_physical_activity",
        "Other disease (cardiovascular, bone, etc.)": "other_disease",
        "ON - Hoehn & Yahr": "on_hoehn_yahr",
        "ON - MoCA": "on_moca",
        "ON - UPDRS-II": "on_updrs_ii",
        "ON - UPDRS-III": "on_updrs_iii",
        "ON - UPDRS-III - Rigidity": "on_updrs_iii_rigidity",
        "ON - UPDRS-III - Gait": "on_updrs_iii_gait",
        "ON - UPDRS-III - Bradykinesia": "on_updrs_iii_bradykinesia",
        "ON - UPDRS-III - Dyskinesia": "on_updrs_iii_dyskinesia",
        "ON - miniBESTest": "on_mini_bestest",
        "ON - FES-I": "on_fes_i",
        "OFF - Hoehn & Yahr": "off_hoehn_yahr",
        "OFF - MoCA": "off_moca",
        "OFF - UPDRS-II": "off_updrs_ii",
        "OFF - UPDRS-III": "off_updrs_iii",
        "OFF - UPDRS-III - Rigidity": "off_updrs_iii_rigidity",
        "OFF - UPDRS-III - Gait": "off_updrs_iii_gait",
        "OFF - UPDRS-III - Bradykinesia": "off_updrs_iii_bradykinesia",
        "OFF - UPDRS-III - Dyskinesia": "off_updrs_iii_dyskinesia",
        "OFF - miniBESTest": "off_mini_bestest",
        "OFF - FES-I": "off_fes_i",
    }
    COORDINATE_SYSTEM = {
        "convention": "Motion-capture laboratory coordinate system (AMTI OPT4006001000 transformed via Cortex 7.0; source frame, unchanged)",
        "handedness": "right",
        "axes": {
            "ml": "medio-lateral",
            "ap": "anterior-posterior",
            "v": "vertical (upward, positive GRFv)",
        },
        "origin": (
            "per-trial mean-centered (0, 0) for cop_ml and cop_ap (upstream mean removal to <1e-14 m); "
            "laboratory / force-platform reference via Cortex 7.0 (uncentered) for forces and moments"
        ),
        "force_polarity": "applied_to_subject",
        "notes": (
            "GRF, moments, free moment (around the vertical normal) and COP were transformed from "
            "the force-platform frame into the laboratory frame via Cortex 7.0 and smoothed with a "
            "10 Hz, 4th-order, zero-lag low-pass Butterworth filter. Positive vertical GRF (grf_v) "
            "corresponds to upward ground reaction force acting on the subject. Upstream, cop_ml and "
            "cop_ap are zero-meaned within every trial (max |mean| < 1e-14 m), so absolute foot "
            "position on the platform is not preserved in COP. Horizontal forces (grf_ml, grf_ap) and "
            "moments (m_ml, m_ap; uncentered, trial means up to ~97 N.m) exhibit an exact two-cohort "
            "frame rotation split at subject 19/20 (BOA-4, recorded in trials.force_moment_frame_cohort): "
            "for subjects_01_19 (PDPDS01..PDPDS19, 455 trials), m_ml/grf_v correlates with cop_ml "
            "(median r ~ +0.93) and m_ap/grf_v with cop_ap (+0.95); for subjects_20_32 "
            "(PDPDS20..PDPDS32, 312 trials), the axes are crossed (m_ml/grf_v vs cop_ap median r ~ -0.95, "
            "m_ap/grf_v vs cop_ml ~ +0.91). Original axis labels are preserved verbatim without "
            "re-deriving COP from moments."
        ),
    }
    SUBJECT_COLUMN_SPECS = {
        "id": {"description": "Participant identifier (PDPDS01 to PDPDS32)."},
        "gender": {"description": "Self-reported gender (F or M)."},
        "age": {"description": "Participant's age in years.", "unit": "a"},
        "height": {"description": "Participant's height.", "unit": "cm"},
        "weight": {"description": "Participant's body mass.", "unit": "kg"},
        "bmi": {"description": "Body mass index.", "unit": "kg/m2"},
        "ortho_prosthesis": {"description": "Orthosis or prosthesis worn ('No' if none)."},
        "years_of_formal_study": {"description": "Years of formal education.", "unit": "a"},
        "disease_duration": {"description": "Parkinson's disease duration in years.", "unit": "a"},
        "l_dopa_equivalent_units": {"description": "Levodopa equivalent daily dose.", "unit": "mg/d"},
        "fog_group": {"description": "Freezing of gait group ('freezers' or 'nonfreezers')."},
        "fog_q": {"description": "New Freezing of Gait Questionnaire (NFOG-Q) score.", "unit": "1"},
        "pigd_or_td": {"description": "Parkinson's clinical subtype (PIGD or TD)."},
        "initial_symptoms": {"description": "Initial Parkinson's symptoms reported."},
        "family_history_pd": {"description": "Family history of Parkinson's disease and relation."},
        "medication_improvement": {"description": "Self-reported improvement after antiparkinsonian medication."},
        "surgery": {"description": "History and type of surgery."},
        "rehabilitation_or_physical_activity": {"description": "Rehabilitation or regular physical activity."},
        "other_disease": {"description": "Other reported medical conditions (NULL if blank in source)."},
        "on_hoehn_yahr": {"description": "Hoehn & Yahr stage in ON medication state.", "unit": "1"},
        "on_moca": {"description": "Montreal Cognitive Assessment (MoCA) score in ON state.", "unit": "1"},
        "on_updrs_ii": {"description": "MDS-UPDRS Part II score in ON state.", "unit": "1"},
        "on_updrs_iii": {"description": "MDS-UPDRS Part III motor score in ON state.", "unit": "1"},
        "on_updrs_iii_rigidity": {"description": "MDS-UPDRS Part III rigidity subscore in ON state.", "unit": "1"},
        "on_updrs_iii_gait": {"description": "MDS-UPDRS Part III gait subscore in ON state.", "unit": "1"},
        "on_updrs_iii_bradykinesia": {"description": "MDS-UPDRS Part III bradykinesia subscore in ON state.", "unit": "1"},
        "on_updrs_iii_dyskinesia": {"description": "MDS-UPDRS Part III dyskinesia subscore in ON state.", "unit": "1"},
        "on_mini_bestest": {"description": "Mini-BESTest total score in ON state.", "unit": "1"},
        "on_fes_i": {"description": "FES-I total score in ON state.", "unit": "1"},
        "off_hoehn_yahr": {"description": "Hoehn & Yahr stage in OFF medication state.", "unit": "1"},
        "off_moca": {"description": "Montreal Cognitive Assessment (MoCA) score in OFF state.", "unit": "1"},
        "off_updrs_ii": {"description": "MDS-UPDRS Part II score in OFF state.", "unit": "1"},
        "off_updrs_iii": {"description": "MDS-UPDRS Part III motor score in OFF state.", "unit": "1"},
        "off_updrs_iii_rigidity": {"description": "MDS-UPDRS Part III rigidity subscore in OFF state.", "unit": "1"},
        "off_updrs_iii_gait": {"description": "MDS-UPDRS Part III gait subscore in OFF state.", "unit": "1"},
        "off_updrs_iii_bradykinesia": {"description": "MDS-UPDRS Part III bradykinesia subscore in OFF state.", "unit": "1"},
        "off_updrs_iii_dyskinesia": {"description": "MDS-UPDRS Part III dyskinesia subscore in OFF state.", "unit": "1"},
        "off_mini_bestest": {"description": "Mini-BESTest total score in OFF state.", "unit": "1"},
        "off_fes_i": {"description": "FES-I total score in OFF state.", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier equal to the source filename stem (e.g. 'PDPDS01_off_rs ec_1')."},
        "subject": {"description": "Integer subject number parsed from filename (1 to 32)."},
        "id": {"description": "Participant identifier matching subjects.id (PDPDS01 to PDPDS32)."},
        "medication": {"description": "Medication state parsed from filename ('on' or 'off')."},
        "surface": {"description": "Support surface condition parsed from filename ('rs' rigid or 'us' unstable/foam)."},
        "vision": {"description": "Visual condition parsed from filename ('eo' eyes open or 'ec' eyes closed)."},
        "rep": {"description": "Repetition number parsed from filename (1 to 3).", "unit": "1"},
        "n_samples": {"description": "Number of samples in the trial (3,000 for complete 30 s trials; shorter if stopped early).", "unit": "1"},
        "force_moment_frame_cohort": {
            "description": (
                "Horizontal force/moment frame cohort (BOA-4): 'subjects_01_19' (PDPDS01..19; "
                "m_ml/grf_v aligns with cop_ml, m_ap/grf_v with cop_ap) vs 'subjects_20_32' "
                "(PDPDS20..32; m_ml/grf_v aligns with -cop_ap, m_ap/grf_v with +cop_ml)."
            )
        },
        "qc_recommended_include": {"description": "True for complete 30 s (3,000-sample) quiet-standing trials; False for the two early-stopped trials of PDPDS11."},
        "qc_reasons": {"description": "List of machine-readable QC flags (['short_early_stop'] for PDPDS11_on_us ec_1 and PDPDS11_on_us ec_2; empty otherwise)."},
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Elapsed time within the trial.", "unit": "s"},
        "grf_ml": {"description": "Medio-lateral ground reaction force (cohort-dependent horizontal frame; see trials.force_moment_frame_cohort).", "unit": "N", "axis": "ml"},
        "grf_ap": {"description": "Anterior-posterior ground reaction force (cohort-dependent horizontal frame; see trials.force_moment_frame_cohort).", "unit": "N", "axis": "ap"},
        "grf_v": {"description": "Vertical ground reaction force.", "unit": "N", "axis": "v"},
        "m_ml": {
            "description": (
                "Source Mml moment (uncentered; cohort-dependent axis — correlates with +cop_ml for "
                "subjects_01_19 and with -cop_ap for subjects_20_32; preserved verbatim)."
            ),
            "unit": "N.m",
            "axis": "ml",
        },
        "m_ap": {
            "description": (
                "Source Map moment (uncentered; cohort-dependent axis — correlates with +cop_ap for "
                "subjects_01_19 and with +cop_ml for subjects_20_32; preserved verbatim)."
            ),
            "unit": "N.m",
            "axis": "ap",
        },
        "m_v": {"description": "Vertical moment of force.", "unit": "N.m", "axis": "v"},
        "m_free": {"description": "Vertical free moment of force.", "unit": "N.m", "axis": "v"},
        "cop_ml": {"description": "Medio-lateral center of pressure (per-trial mean-removed upstream; |mean| < 1e-14 m).", "unit": "m", "axis": "ml"},
        "cop_ap": {"description": "Anterior-posterior center of pressure (per-trial mean-removed upstream; |mean| < 1e-14 m).", "unit": "m", "axis": "ap"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file name inside the dataset folder."},
        "role": {"description": "File role in integration ('metadata' or 'data')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COORDINATE_SYSTEM,
        DATASET,
        DATA_FILE_PATTERN,
        EXPECTED_DATA_FILES,
        EXPECTED_FULL_TRIAL_SAMPLES,
        EXPECTED_INFO_COLS,
        EXPECTED_MISSING_FILES,
        EXPECTED_SHORT_TRIALS,
        EXPECTED_SUBJECTS,
        EXPECTED_TRAILING_BLANK_LINES,
        FILENAME_RE,
        IGNORED_FILES,
        KEY,
        METADATA_FILE,
        REFERENCES,
        SAMPLING_RATE_HZ,
        SIGNAL_COLUMN_MAP,
        SIGNAL_COLUMN_SPECS,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        SOURCE_SIGNAL_COLUMNS,
        SUBJECT_COLUMN_MAP,
        SUBJECT_COLUMN_SPECS,
        SUBJECT_ID_KEY,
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

    Every file in `datasets/Boari21/data` must be `PDPDSinfo.txt`, a trial signal file matching
    `PDPDSXX_{on,off}_{rs,us} {eo,ec}_R.txt`, or documented as ignored.
    """)
    return


@app.cell
def _(
    DATA_FILE_PATTERN,
    EXPECTED_DATA_FILES,
    EXPECTED_MISSING_FILES,
    IGNORED_FILES,
    METADATA_FILE,
    con,
    source_dir,
):
    inv = ihds.inventory(
        source_dir, metadata=[METADATA_FILE], data_pattern=DATA_FILE_PATTERN, ignored=IGNORED_FILES
    )
    inventory_checks = inv.checks() + [
        ihds.check_expected_set(
            "data files (32x2x2x2x3 minus PDPDS11_on_us ec_3)",
            EXPECTED_DATA_FILES | EXPECTED_MISSING_FILES,
            inv.data,
            allow_missing=EXPECTED_MISSING_FILES,
        )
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
    ## 2. Subject metadata (`subjects`)

    `PDPDSinfo.txt` is decoded from `cp1252`, verified to have only empty trailing lines (after row
    32) and empty trailing columns (after column 39), normalized to lowercase `snake_case`, and
    checked cell-by-cell against Python's `csv` parser.
    """)
    return


@app.cell
def _(
    EXPECTED_INFO_COLS,
    EXPECTED_SUBJECTS,
    EXPECTED_TRAILING_BLANK_LINES,
    METADATA_FILE,
    SUBJECT_COLUMN_MAP,
    con,
    inv,
):
    _raw_text = (inv.source_dir / METADATA_FILE).read_text(encoding="cp1252")
    _all_lines = _raw_text.splitlines()
    _nonempty_lines = [l for l in _all_lines if l.strip()]
    _trailing_blank_lines = len(_all_lines) - len(_nonempty_lines)
    _parsed_rows = list(csv.reader(_nonempty_lines, delimiter="\t"))
    _extra_nonempty_cells = sum(
        1 for row in _parsed_rows for cell in row[EXPECTED_INFO_COLS:] if cell.strip()
    )
    _raw_headers = _parsed_rows[0][:EXPECTED_INFO_COLS]
    _trimmed_headers = [c.strip() for c in _raw_headers]
    _trimmed_rows = [_trimmed_headers] + [
        row[:EXPECTED_INFO_COLS] for row in _parsed_rows[1:]
    ]
    _cleanup_checks = [
        ihds.Check.equal("PDPDSinfo.txt: non-empty subject rows", EXPECTED_SUBJECTS, len(_trimmed_rows) - 1),
        ihds.Check.equal("PDPDSinfo.txt: no data in trailing columns past col 39", 0, _extra_nonempty_cells),
        ihds.Check.equal(
            "PDPDSinfo.txt: trailing blank lines stripped",
            EXPECTED_TRAILING_BLANK_LINES,
            _trailing_blank_lines,
        ),
    ]
    ihds.require(_cleanup_checks)

    with tempfile.NamedTemporaryFile("w", suffix=".tsv", encoding="utf-8", delete=False, newline="") as _tf:
        _writer = csv.writer(_tf, delimiter="\t", lineterminator="\n")
        _writer.writerows(_trimmed_rows)
        _clean_path = Path(_tf.name)
    try:
        con.execute(
            "CREATE OR REPLACE TABLE subjects_raw AS SELECT * FROM read_csv(?, delim='\t', header=true, "
            f"sample_size=-1, auto_type_candidates={list(ihds.TEXT_TYPE_CANDIDATES)}, encoding='utf-8')",
            [str(_clean_path)],
        )
        _renames_trimmed = ihds.rename_table(con, "subjects_raw", "subjects", SUBJECT_COLUMN_MAP)
        # Preserve verbatim raw header strings (including trailing whitespace on Hoehn & Yahr headers)
        subject_renames = {
            raw: _renames_trimmed[trimmed]
            for raw, trimmed in zip(_raw_headers, _trimmed_headers, strict=True)
            if trimmed in _renames_trimmed
        }
        con.execute("DROP TABLE subjects_raw")
        subjects = "subjects"
        metadata_checks = (
            _cleanup_checks
            + ihds.check_text_table(con, subjects, _clean_path, column_map=SUBJECT_COLUMN_MAP)
            + ihds.check_column_names(con, subjects)
        )
    finally:
        _clean_path.unlink(missing_ok=True)

    mo.vstack(
        [
            mo.ui.tabs(
                {
                    "Table": mo.ui.table(con.table(subjects).pl(), page_size=10, selection=None),
                    "Columns": mo.ui.table(con.sql(f"SUMMARIZE {subjects}").pl(), page_size=40, selection=None),
                    "Renamed columns": mo.ui.table(
                        [{"source_name": k, "name": v} for k, v in subject_renames.items()],
                        page_size=20,
                        selection=None,
                    ),
                }
            ),
            mo.ui.table(ihds.checks_table(metadata_checks), selection=None),
        ]
    )
    return metadata_checks, subject_renames, subjects


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Signals & trial index (`signals`, `trials`)

    All 767 signal files must share the documented header. They are read in one pass, renamed to
    unit-free lowercase `snake_case`, and indexed in `trials` with the condition fields parsed from
    each filename (`subject`, `id`, `medication`, `surface`, `vision`, `rep`, `n_samples`).
    """)
    return


@app.cell
def _(EXPECTED_FULL_TRIAL_SAMPLES, FILENAME_RE, KEY, SIGNAL_COLUMN_MAP, SOURCE_SIGNAL_COLUMNS, con, inv):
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

    _counts = dict(con.sql(f"SELECT {KEY}, count(*) FROM {signals} GROUP BY {KEY}").fetchall())
    _trial_rows = []
    for _fname in inv.data:
        _m = FILENAME_RE.fullmatch(_fname)
        if _m is None:
            raise ValueError(f"Unexpected data filename: {_fname}")
        _subj_num, _med, _surf, _vis, _rep = _m.groups()
        _trial = _fname[:-4]
        _n = int(_counts[_trial])
        _is_full = _n == EXPECTED_FULL_TRIAL_SAMPLES
        _reasons = [] if _is_full else ["short_early_stop"]
        _subj_int = int(_subj_num)
        _cohort = "subjects_01_19" if _subj_int <= 19 else "subjects_20_32"
        _trial_rows.append(
            (
                _trial,
                _subj_int,
                f"PDPDS{_subj_num}",
                _med,
                _surf,
                _vis,
                int(_rep),
                _n,
                _cohort,
                _is_full,
                _reasons,
            )
        )
    con.execute(
        "CREATE OR REPLACE TABLE trials ("
        "trial VARCHAR, subject BIGINT, id VARCHAR, medication VARCHAR, "
        "surface VARCHAR, vision VARCHAR, rep BIGINT, n_samples BIGINT, "
        "force_moment_frame_cohort VARCHAR, "
        "qc_recommended_include BOOLEAN, qc_reasons VARCHAR[])"
    )
    con.executemany("INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", _trial_rows)
    trials = "trials"

    mo.vstack(
        [
            mo.md(
                f"{con.sql(f'SELECT count(*) FROM {signals}').fetchall()[0][0]:,} samples read "
                f"from {len(inv.data)} files."
            ),
            con.sql(f"SELECT * FROM {trials} LIMIT 5").pl(),
            con.sql(f"SELECT * FROM {signals} LIMIT 5").pl(),
        ]
    )
    return header_checks, signal_renames, signals, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Checks

    Every table uses valid lowercase `snake_case` names, `subjects.id` matches `trials.id`,
    `trials.trial` matches `signals.trial`, every trial is regularly sampled at 100 Hz starting at
    `time = 0.01` s with zero missing/non-finite values, and the only short trials are the two
    documented early-stopped trials of subject 11.
    """)
    return


@app.cell
def _(
    EXPECTED_DATA_FILES,
    EXPECTED_FULL_TRIAL_SAMPLES,
    EXPECTED_SHORT_TRIALS,
    EXPECTED_SUBJECTS,
    KEY,
    SAMPLING_RATE_HZ,
    SUBJECT_ID_KEY,
    TIME,
    con,
    header_checks,
    signals,
    sources,
    subjects,
    trials,
):
    _observed_short = dict(
        con.sql(
            f"SELECT {KEY}, n_samples FROM {trials} WHERE n_samples <> {EXPECTED_FULL_TRIAL_SAMPLES} ORDER BY {KEY}"
        ).fetchall()
    )
    _max_cop_ap_mean, _max_cop_ml_mean = con.sql(
        f"""
        SELECT max(abs(mean_ap)), max(abs(mean_ml))
        FROM (SELECT avg(cop_ap) AS mean_ap, avg(cop_ml) AS mean_ml FROM {signals} GROUP BY {KEY})
        """
    ).fetchall()[0]
    _cohort_same_axis_subjs = sorted(
        r[0]
        for r in con.sql(
            f"""
            WITH per_trial AS (
                SELECT
                    t.subject,
                    corr(s.m_ml / NULLIF(s.grf_v, 0), s.cop_ml) AS r_ml_ml,
                    corr(s.m_ml / NULLIF(s.grf_v, 0), s.cop_ap) AS r_ml_ap
                FROM {signals} s
                JOIN {trials} t USING ({KEY})
                GROUP BY t.subject, s.{KEY}
            )
            SELECT subject
            FROM per_trial
            GROUP BY subject
            HAVING median(abs(r_ml_ml)) > median(abs(r_ml_ap))
            ORDER BY subject
            """
        ).fetchall()
    )
    _trial_ids = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_ID_KEY)} FROM {trials})"
    data_checks = (
        header_checks
        + [
            ihds.check_counts(
                "table row counts",
                {"subjects": EXPECTED_SUBJECTS, "trials": len(EXPECTED_DATA_FILES)},
                {
                    "subjects": con.sql(f"SELECT count(*) FROM {subjects}").fetchall()[0][0],
                    "trials": con.sql(f"SELECT count(*) FROM {trials}").fetchall()[0][0],
                },
            )
        ]
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, signals)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_ids, SUBJECT_ID_KEY, label="subjects")
        + ihds.check_keys(con, trials, signals, KEY, label="signals")
        + ihds.check_signals(
            con,
            signals,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            start_time=1 / SAMPLING_RATE_HZ,
            label="signals",
        )
        + [
            ihds.Check.equal(
                "short trials match documented early stops",
                EXPECTED_SHORT_TRIALS,
                _observed_short,
            ),
            ihds.Check(
                "upstream per-trial COP mean removal verified (max |mean| < 1e-12 m)",
                "< 1e-12 m",
                f"ap={_max_cop_ap_mean:.2e} m, ml={_max_cop_ml_mean:.2e} m",
                _max_cop_ap_mean < 1e-12 and _max_cop_ml_mean < 1e-12,
            ),
            ihds.Check.equal(
                "BOA-4: same-axis m_ml/cop_ml cohort is exact subjects 1..19",
                list(range(1, 20)),
                _cohort_same_axis_subjs,
            ),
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
    SUBJECT_ID_KEY,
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
    subject_renames,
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
        "ihds_balance notebooks/boari21_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(
        con, subjects, SUBJECT_COLUMN_SPECS, source_names={v: k for k, v in subject_renames.items()}
    )
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _sig_cols = ihds.column_dictionary(
        con, signals, SIGNAL_COLUMN_SPECS, source_names={v: k for k, v in signal_renames.items()}
    )
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "metadata_file_cleanup",
            "description": (
                "Decoded PDPDSinfo.txt from cp1252 to UTF-8 and removed 72 blank trailing lines "
                "and 2 empty trailing tab-separated columns (all verified empty)."
            ),
        },
        {
            "kind": "column_renaming",
            "description": (
                "Normalized all column names in subjects and signals to lowercase snake_case "
                "without embedded units; original headers are preserved in each column's "
                "source_name field."
            ),
            "tables": {"subjects": subject_renames, "signals": signal_renames},
        },
        {
            "kind": "trial_index_from_filenames",
            "description": (
                "Created trials.parquet (767 rows) by parsing subject, id, medication, surface, "
                "vision and rep from the data filenames and recording n_samples per trial, keeping "
                "subject-level clinical metadata separate in subjects.parquet."
            ),
        },
        {
            "kind": "row_ordering",
            "description": "Sorted subjects by id, trials by trial, signals by (trial, time), and sources by (role, file).",
        },
        {
            "kind": "excluded_files",
            "description": "Excluded the legacy 2024 denormalized Parquet output.",
            "files": dict(inv.ignored),
        },
    ]

    with ihds.ReleaseStaging(out_dir) as _staging:
        _sd = _staging.stage_dir
        written = {
            "subjects": ihds.write_parquet(
                con, subjects, _sd / "subjects.parquet", order_by=[SUBJECT_ID_KEY], metadata=_metadata
            ),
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
            producer="ihds_balance notebooks/boari21_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant demographics, disease history and ON/OFF clinical scales from PDPDSinfo.txt (one row per subject).",
                    "primary_key": [SUBJECT_ID_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Trial index and experimental conditions parsed from the 767 signal filenames (one row per trial).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_ID_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_ID_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": f"Force platform GRF, moments, free moment and COP at {SAMPLING_RATE_HZ} Hz (one row per sample).",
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

    The folder opens directly with `readdata.Release`, joining `subjects`, `trials` and `signals`
    with clean unquoted SQL.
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
        -- Mean COP range (m) by FoG group, medication state, surface and vision
        SELECT sub.fog_group, t.medication, t.surface, t.vision, count(*) AS trials,
               round(avg(s.range_ap), 4) AS mean_cop_ap_range_m,
               round(avg(s.range_ml), 4) AS mean_cop_ml_range_m
        FROM trials AS t
        JOIN subjects AS sub USING (id)
        JOIN (
            SELECT trial,
                   max(cop_ap) - min(cop_ap) AS range_ap,
                   max(cop_ml) - min(cop_ml) AS range_ml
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
