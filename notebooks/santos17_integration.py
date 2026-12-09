import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="santos17 integration")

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
    # ihds_balance: integration of the `santos17` dataset

    **Integration** gathers the metadata file and all data files of one dataset into typed,
    validated Parquet tables while keeping raw signal values, sampling rate and coordinate system
    unchanged. To make access uniform across SQL, Python, R and MATLAB, column names are normalized
    to unit-free lowercase `snake_case`, and every modification—along with source units,
    coordinate/axis conventions and original column names—is recorded in `metadata.json`.
    **Harmonization** (common names, units, coordinate system, rounding and sampling across
    datasets) is a later step.

    > Dos Santos DA, Fukuchi CA, Fukuchi RK, Duarte M (2017) A data set with kinematic and ground
    > reaction forces of human balance. *PeerJ* 5:e3626. <https://doi.org/10.7717/peerj.3626>
    > Data: <https://doi.org/10.6084/m9.figshare.4525082.v1>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/santos17_integration.py              # interactive
    uv run python notebooks/santos17_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/santos17_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/santos17_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Santos17/data` in the repository (a local link to the dataset
    collection), from `$IHDS_DATASETS/Santos17/data`, or from `--datasets`. Outputs go to
    `data/integrated/santos17/`, which git ignores, or to `<--out>/santos17/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Three-dimensional whole-body kinematics and dual force-platform ground reaction forces (GRF)
    from 49 subjects (27 young adults, 18–40 years; 22 older adults, ≥ 60 years), each evaluated in
    a single session under four quiet-standing conditions with three 60 s repetitions each (588
    trials total): rigid or foam surface, eyes open or closed.

    **Measurements (all sampled at 100 Hz, 10 Hz 4th-order zero-lag low-pass Butterworth filter):**

    - **GRF (`PDSXXYYZgrf.txt`, 588 files, 6,000 rows × 21 cols):** left, right, and resultant
      (net) GRF (`N`) and COP (`m`), plus left and right vertical free moments (`N.m`), transformed
      into the ISB laboratory coordinate system (`+x` anterior, `+y` up, `+z` right).
    - **Angles (`PDSXXYYZang.txt`, 588 files, 6,000 rows × 74 cols):** 19 planar angles, 18 3D
      Cardan joint/segment angles (`deg`), and 6 acromion-to-thorax translations (`m`).
    - **Markers (`PDSXXYYZmkr.txt`, 588 files, 6,000 rows × 130 cols):** 3D positions of 42 body
      markers (including 6 virtual anatomical markers with suffix `v`) and whole-body center of
      gravity (`COG`), in `m`.
    - **Static calibration (`PDSXXstatic.txt`, 49 files, 300 rows × 127 cols):** 3 s standing
      calibration trial per subject with the 42 physical body markers in `m`.
    - **Metadata (`PDSinfo.txt`, 588 rows × 29 cols):** trial conditions, demographics,
      anthropometry, health/medication/falls history, physical activity and evaluation timestamp.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    Unlike the earlier single 5.4 GB denormalized pandas file, `santos17` is separated by role and
    modality so users who only need force-plate/COP data download ~0.35 GB (`grf.parquet`) instead
    of ~3.75 GB of full-body kinematics:

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `trials.parquet` | trial | `trial` | `PDSinfo.txt` as a typed table with lowercase `snake_case` columns (588 rows) |
    | `grf.parquet` | sample | `(trial, time)` | Dual-plate and net GRF, COP and free moments at 100 Hz (3,528,000 rows) |
    | `angles.parquet` | sample | `(trial, time)` | Segment/joint angles (`deg`) and acromion-thorax translations (`m`) at 100 Hz |
    | `markers.parquet` | sample | `(trial, time)` | 42 marker 3D trajectories and whole-body COG (`m`) at 100 Hz |
    | `static_markers.parquet` | sample | `(subject, time)` | 3 s standing calibration markers (`m`) per subject at 100 Hz (14,700 rows) |
    | `sources.parquet` | source file | `file` | Name, role, byte size and SHA-256 of all 1,814 source files used |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes, `source_name`), ISB coordinate conventions and every modification from source |

    **Changes relative to the source:** none to numerical values, sampling rate, missingness or
    coordinate system. Column names are normalized to unit-free lowercase `snake_case`, key columns
    (`trial` or `subject`) are derived from filenames, `static_markers` is kept as its own
    subject-keyed table (avoiding synthetic null rows in `trials`), rows are sorted
    deterministically, and the legacy `santos17.parquet` file is excluded.
    """)
    return


@app.cell
def _():
    DATASET = "santos17"
    SOURCE_FOLDER = "Santos17"
    REFERENCES = {
        "article": "https://doi.org/10.7717/peerj.3626",
        "data": "https://doi.org/10.6084/m9.figshare.4525082.v1",
    }
    METADATA_FILE = "PDSinfo.txt"
    DATA_PATTERNS = {
        "grf": r"PDS\d{2}[OC][FR]\dgrf\.txt",
        "angles": r"PDS\d{2}[OC][FR]\dang\.txt",
        "markers": r"PDS\d{2}[OC][FR]\dmkr\.txt",
        "static_markers": r"PDS\d{2}static\.txt",
    }
    IGNORED_FILES = {
        "santos17.parquet": "output of the earlier 2024 pandas notebook (single 5.4 GB denormalized file)",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 100
    SAMPLES_PER_TRIAL = 6000  # 60 s at 100 Hz
    SAMPLES_PER_STATIC = 300  # 3 s at 100 Hz

    TRIAL_COLUMN_OVERRIDES = {
        "Ystudy": "y_study",
        "Illness2": "illness_2",
        "Nmedication": "n_medication",
        "Ortho-Prosthesis2": "ortho_prosthesis_2",
        "Disability2": "disability_2",
        "Falls12m": "falls_12m",
    }
    GRF_COLUMN_MAP = {
        "Time": "time",
        "RGRF_X": "r_grf_x",
        "RGRF_Y": "r_grf_y",
        "RGRF_Z": "r_grf_z",
        "LGRF_X": "l_grf_x",
        "LGRF_Y": "l_grf_y",
        "LGRF_Z": "l_grf_z",
        "GRFNET_X": "grf_net_x",
        "GRFNET_Y": "grf_net_y",
        "GRFNET_Z": "grf_net_z",
        "RCOP_X": "r_cop_x",
        "RCOP_Y": "r_cop_y",
        "RCOP_Z": "r_cop_z",
        "LCOP_X": "l_cop_x",
        "LCOP_Y": "l_cop_y",
        "LCOP_Z": "l_cop_z",
        "COPNET_X": "cop_net_x",
        "COPNET_Y": "cop_net_y",
        "COPNET_Z": "cop_net_z",
        "RFREEMOMENT_Y": "r_free_moment_y",
        "LFREEMOMENT_Y": "l_free_moment_y",
    }
    COORDINATE_SYSTEM = {
        "convention": "ISB laboratory coordinate system (Wu & Cavanagh, 1995; source coordinate system, unchanged)",
        "handedness": "right",
        "axes": {
            "x": "anterior (forward)",
            "y": "up (vertical)",
            "z": "right (medio-lateral)",
        },
        "origin": "laboratory motion-capture origin (force-plate data transformed via Cortex 5.3)",
        "force_polarity": "applied_to_subject",
        "notes": (
            "GRF and COP were transformed from the dual force platforms into the motion-capture "
            "laboratory frame. Resultant GRF is the sum of left and right plates; resultant COP is "
            "the vertical-GRF-weighted mean of left and right COP (cop_net_y = 0). All GRF and "
            "marker signals were smoothed with a 10 Hz, 4th-order, zero-lag low-pass Butterworth filter."
        ),
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier (PDSXXYYZ: subject XX, condition YY, repetition Z)."},
        "subject": {"description": "Subject identifier (1 to 49)."},
        "vision": {"description": "Visual condition (Open or Closed)."},
        "surface": {"description": "Support surface condition (Rigid or Foam)."},
        "rep": {"description": "Trial repetition number within condition (1 to 3).", "unit": "1"},
        "age": {"description": "Subject's age in years.", "unit": "a"},
        "age_group": {"description": "Age group (Young: age < 60; Old: age >= 60)."},
        "gender": {"description": "Self-reported gender (F or M)."},
        "height": {"description": "Subject's height measured with a calibrated stadiometer.", "unit": "m"},
        "mass": {"description": "Subject's body mass measured with a calibrated scale.", "unit": "kg"},
        "bmi": {"description": "Body mass index.", "unit": "kg/m2"},
        "foot_len": {"description": "Mean length of both feet measured with a calibrated caliper.", "unit": "cm"},
        "dominant_leg": {"description": "Preferred self-reported leg for kicking a ball (Right or Left)."},
        "nationality": {"description": "Country where the subject was born."},
        "skin_color": {"description": "Self-reported skin color."},
        "y_study": {"description": "Years of formal education.", "unit": "a"},
        "footwear": {"description": "Most common daily footwear."},
        "illness": {"description": "Whether the subject self-reported any illness (Yes or No)."},
        "illness_2": {"description": "Type of self-reported illness ('No' if none)."},
        "n_medication": {"description": "Total number of medications taken per day.", "unit": "1"},
        "medication": {"description": "Name(s) of medications taken ('No' if none)."},
        "ortho_prosthesis": {"description": "Whether the subject wears any orthosis or prosthesis (Yes or No)."},
        "ortho_prosthesis_2": {"description": "Name of orthosis or prosthesis worn ('No' if none)."},
        "disability": {"description": "Whether the subject self-reported any disability (Yes or No)."},
        "disability_2": {"description": "Name of self-reported disability ('No' if none)."},
        "falls_12m": {"description": "Number of unintentional falls in the last 12 months.", "unit": "1"},
        "physical_activity": {"description": "Days per week practicing physical activity (0 to 7).", "unit": "d/wk"},
        "sequence": {"description": "Order in which the four stabilography conditions were performed."},
        "date": {"description": "Evaluation date and time (yyyy-mm-dd hh:mm:ss.sss, local time, kept as text)."},
        "qc_kinematics_duplicate_group": {
            "description": "Group label for trials sharing byte-identical source angles/markers files across different conditions (PDS41CF1..3 vs PDS41OF1..3; NULL otherwise). Note: grf files remain distinct.",
        },
        "qc_kinematics_valid": {
            "description": "True when trial angles and markers files are unique; False for PDS41CF1..3 and PDS41OF1..3 whose angles/markers files are pairwise byte-identical across opposite vision conditions (GRF remains valid).",
        },
        "has_cog": {
            "description": "True when whole-body center of gravity (cog_x/y/z) is present in markers.parquet; False for the 14 trials where COG is absent for the entire trial.",
        },
        "n_missing_marker_channels": {
            "description": "Number of marker coordinate columns (out of 129) that are entirely NULL for this trial (0 partial NULLs exist anywhere in markers.parquet).",
            "unit": "1",
        },
        "n_missing_angle_channels": {
            "description": "Number of angle/translation columns (out of 73) that are entirely NULL for this trial (0 partial NULLs exist anywhere in angles.parquet).",
            "unit": "1",
        },
        "qc_grf_valid": {
            "description": "True when trial force-plate GRF/COP signals are valid (True for all 588 trials; PDS41CF/OF kinematics duplication does not affect GRF).",
        },
        "qc_recommended_include": {
            "description": "Default primary-modality (GRF/COP) inclusion flag (True for all 588 trials; filter qc_kinematics_valid and has_cog for kinematic/CoG analyses).",
        },
        "qc_reasons": {
            "description": "List of machine-readable QC caveat tags from catalog/qc_reasons.json (duplicate_kinematics, missing_cog, missing_marker_channels, missing_angle_channels; empty when clean).",
        },
    }
    GRF_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier derived from filename (PDSXXYYZgrf.txt -> PDSXXYYZ)."},
        "time": {"description": "Elapsed time within the 60 s trial.", "unit": "s"},
        "r_grf_x": {"description": "Right force platform anterior-posterior GRF.", "unit": "N", "axis": "x"},
        "r_grf_y": {"description": "Right force platform vertical GRF.", "unit": "N", "axis": "y"},
        "r_grf_z": {"description": "Right force platform medio-lateral GRF.", "unit": "N", "axis": "z"},
        "l_grf_x": {"description": "Left force platform anterior-posterior GRF.", "unit": "N", "axis": "x"},
        "l_grf_y": {"description": "Left force platform vertical GRF.", "unit": "N", "axis": "y"},
        "l_grf_z": {"description": "Left force platform medio-lateral GRF.", "unit": "N", "axis": "z"},
        "grf_net_x": {"description": "Resultant (net) anterior-posterior GRF.", "unit": "N", "axis": "x"},
        "grf_net_y": {"description": "Resultant (net) vertical GRF.", "unit": "N", "axis": "y"},
        "grf_net_z": {"description": "Resultant (net) medio-lateral GRF.", "unit": "N", "axis": "z"},
        "r_cop_x": {"description": "Right force platform anterior-posterior COP.", "unit": "m", "axis": "x"},
        "r_cop_y": {"description": "Right force platform vertical COP.", "unit": "m", "axis": "y"},
        "r_cop_z": {"description": "Right force platform medio-lateral COP.", "unit": "m", "axis": "z"},
        "l_cop_x": {"description": "Left force platform anterior-posterior COP.", "unit": "m", "axis": "x"},
        "l_cop_y": {"description": "Left force platform vertical COP.", "unit": "m", "axis": "y"},
        "l_cop_z": {"description": "Left force platform medio-lateral COP.", "unit": "m", "axis": "z"},
        "cop_net_x": {"description": "Resultant (net) anterior-posterior COP.", "unit": "m", "axis": "x"},
        "cop_net_y": {"description": "Resultant (net) vertical COP (0 on platform plane).", "unit": "m", "axis": "y"},
        "cop_net_z": {"description": "Resultant (net) medio-lateral COP.", "unit": "m", "axis": "z"},
        "r_free_moment_y": {"description": "Right vertical free moment of force.", "unit": "N.m", "axis": "y"},
        "l_free_moment_y": {"description": "Left vertical free moment of force.", "unit": "N.m", "axis": "y"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file name inside the dataset folder."},
        "role": {"description": "File role in integration ('metadata', 'grf', 'angles', 'markers', or 'static_markers')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        GRF_COLUMN_MAP,
        GRF_COLUMN_SPECS,
        IGNORED_FILES,
        KEY,
        METADATA_FILE,
        REFERENCES,
        SAMPLES_PER_STATIC,
        SAMPLES_PER_TRIAL,
        SAMPLING_RATE_HZ,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        SUBJECT_KEY,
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

    Every file in `datasets/Santos17/data` must match one of the four data roles (`grf`, `angles`,
    `markers`, `static_markers`), `PDSinfo.txt`, or the explicit ignored list. File sizes and
    SHA-256 digests are recorded in `sources.parquet`.
    """)
    return


@app.cell
def _(DATA_PATTERNS, IGNORED_FILES, METADATA_FILE, con, source_dir):
    inv = ihds.inventory(
        source_dir, metadata=[METADATA_FILE], data_patterns=DATA_PATTERNS, ignored=IGNORED_FILES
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
    ## 2. Metadata (`trials`)

    `PDSinfo.txt` is read with types restricted to integers, doubles and text, renamed to lowercase
    `snake_case`, and verified cell-by-cell against Python's `csv` parser.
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
    # Detect byte-identical kinematics files across trials (PDS41CF1..3 vs PDS41OF1..3) without altering raw data.
    con.execute(
        f"""
        CREATE OR REPLACE TABLE trials AS
        WITH kin_dups AS (
            SELECT regexp_replace(file, '(ang|mkr)\\.txt$', '') AS trial,
                   string_agg(regexp_replace(file, '(ang|mkr)\\.txt$', ''), '_' ORDER BY file) OVER (PARTITION BY role, sha256) AS grp,
                   count(*) OVER (PARTITION BY role, sha256) AS cnt
            FROM {sources}
            WHERE role IN ('angles', 'markers')
        ), per_trial AS (
            SELECT trial,
                   max(CASE WHEN cnt > 1 THEN grp ELSE NULL END) AS qc_kinematics_duplicate_group,
                   bool_and(cnt = 1) AS qc_kinematics_valid
            FROM kin_dups
            GROUP BY trial
        )
        SELECT t.*,
               p.qc_kinematics_duplicate_group,
               coalesce(p.qc_kinematics_valid, true) AS qc_kinematics_valid
        FROM trials_src AS t
        LEFT JOIN per_trial AS p USING (trial)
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
                    "Columns": mo.ui.table(con.sql(f"SUMMARIZE {trials}").pl(), page_size=30, selection=None),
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


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Signal modalities (`grf`, `angles`, `markers`, `static_markers`)

    All files within each modality must share a single header. Each modality is exposed as a
    streaming DuckDB view over `read_csv(...)` with lowercase `snake_case` column names and its
    join key (`trial` for the 588 standing trials, `subject` for the 49 static calibration trials),
    keeping memory usage bounded even across 7.4 GB of text files.
    """)
    return


@app.cell
def _(GRF_COLUMN_MAP, KEY, SUBJECT_KEY, con, inv):
    def _build_view(role: str, key_expr: str, key_name: str, overrides: dict[str, str] | None = None):
        paths = inv.paths(inv.groups[role])
        headers = ihds.read_headers(paths)
        check = ihds.Check(
            f"{role}: every file has the same header",
            "1 header across all files",
            f"all {len(paths)} files ({len(next(iter(headers)).split(chr(9)))} cols)"
            if len(headers) == 1
            else f"{len(headers)} distinct headers",
            len(headers) == 1,
        )
        ihds.require([check])
        src_cols = next(iter(headers)).split("\t")
        overrides = overrides or {}
        col_map = {c: overrides.get(c, ihds.to_snake_case(c)) for c in src_cols}
        renames = {src: dst for src, dst in col_map.items() if src != dst}
        select_expr = ", ".join(
            f"{ihds.sql_identifier(src)} AS {ihds.sql_identifier(col_map[src])}" for src in src_cols
        )
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {ihds.sql_identifier(role)} AS "
            f"SELECT {key_expr} AS {ihds.sql_identifier(key_name)}, {select_expr} "
            f"FROM read_csv({ihds.sql_list(paths)}, delim='\t', header=true, filename=true, "
            f"encoding='utf-8', columns={ihds.sql_struct(dict.fromkeys(src_cols, 'DOUBLE'))})"
        )
        return check, col_map, renames

    _grf_chk, grf_col_map, grf_renames = _build_view(
        "grf", "regexp_replace(parse_filename(filename, true), 'grf$', '')", KEY, GRF_COLUMN_MAP
    )
    _ang_chk, ang_col_map, ang_renames = _build_view(
        "angles", "regexp_replace(parse_filename(filename, true), 'ang$', '')", KEY
    )
    _mkr_chk, mkr_col_map, mkr_renames = _build_view(
        "markers", "regexp_replace(parse_filename(filename, true), 'mkr$', '')", KEY
    )
    _sta_chk, static_col_map, static_renames = _build_view(
        "static_markers",
        "regexp_extract(parse_filename(filename, true), '^PDS(\\d{2})static$', 1)::BIGINT",
        SUBJECT_KEY,
    )
    header_checks = [_grf_chk, _ang_chk, _mkr_chk, _sta_chk]
    mo.vstack(
        [
            mo.ui.table(ihds.checks_table(header_checks), selection=None),
            mo.md("**Sample rows from `grf`**"),
            con.sql("SELECT * FROM grf LIMIT 5").pl(),
        ]
    )
    return (
        ang_col_map,
        ang_renames,
        grf_col_map,
        grf_renames,
        header_checks,
        mkr_col_map,
        mkr_renames,
        static_col_map,
        static_renames,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 4. Checks

    Every table must use valid lowercase `snake_case` names, every trial/subject key must match
    `trials`, and every recording must be sampled regularly at 100 Hz from `time = 0.0` s. `grf`
    must have zero missing values; optical kinematic tables (`angles`, `markers`, `static_markers`)
    contain **whole-trial absent channels** (never frame-level partial occlusions — verified to have
    0 partial-trial NULLs: 180 absent `(trial, col)` pairs across 26 trials in `markers` including
    14 trials lacking `cog_x/y/z`, 150 pairs across 20 trials in `angles`, and 3 columns for
    subject 49 `r_iliac_crest_x/y/z` in `static_markers`) while still requiring zero `NaN`/`Inf`
    and zero missing `time` or key values.
    """)
    return


@app.cell
def _(
    KEY,
    SAMPLES_PER_STATIC,
    SAMPLES_PER_TRIAL,
    SAMPLING_RATE_HZ,
    SUBJECT_KEY,
    TIME,
    con,
    header_checks,
    sources,
    trials,
):
    # S17-1: verify all NULLs in markers, angles, static_markers are whole-trial absent channels (0 partial)
    def _null_channel_audit(tbl: str, key_col: str, expected_n: int):
        cols = [c for c, _ in ihds.describe(con, tbl) if c not in (key_col, TIME)]
        exprs = ", ".join(f"count(*) FILTER (WHERE {ihds.sql_identifier(c)} IS NULL)" for c in cols)
        rows = con.sql(f"SELECT {ihds.sql_identifier(key_col)}, {exprs} FROM {tbl} GROUP BY 1").fetchall()
        full_pairs = 0
        partial_pairs = 0
        per_key_missing: dict[object, int] = {}
        cog_missing_trials: set[str] = set()
        cog_idx = cols.index("cog_x") if "cog_x" in cols else -1
        for r in rows:
            k = r[0]
            n_miss = 0
            for idx, cnt in enumerate(r[1:]):
                if cnt == expected_n:
                    full_pairs += 1
                    n_miss += 1
                    if idx == cog_idx:
                        cog_missing_trials.add(str(k))
                elif cnt > 0:
                    partial_pairs += 1
            per_key_missing[k] = n_miss
        return full_pairs, partial_pairs, per_key_missing, cog_missing_trials

    _mkr_full, _mkr_part, _mkr_miss_by_trial, _cog_missing = _null_channel_audit("markers", KEY, SAMPLES_PER_TRIAL)
    _ang_full, _ang_part, _ang_miss_by_trial, _ = _null_channel_audit("angles", KEY, SAMPLES_PER_TRIAL)
    _sta_full, _sta_part, _, _ = _null_channel_audit("static_markers", SUBJECT_KEY, SAMPLES_PER_STATIC)

    # Enrich trials with whole-trial channel availability summary columns (S17-1)
    con.execute("CREATE OR REPLACE TEMP TABLE _chan_avail (trial VARCHAR, has_cog BOOLEAN, n_missing_marker_channels BIGINT, n_missing_angle_channels BIGINT)")
    con.executemany(
        "INSERT INTO _chan_avail VALUES (?, ?, ?, ?)",
        [
            (str(t), str(t) not in _cog_missing, int(_mkr_miss_by_trial[t]), int(_ang_miss_by_trial[t]))
            for t in sorted(_mkr_miss_by_trial)
        ],
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {trials}_enriched AS
        SELECT t.*,
               a.has_cog,
               a.n_missing_marker_channels,
               a.n_missing_angle_channels,
               TRUE AS qc_grf_valid,
               TRUE AS qc_recommended_include,
               list_filter(
                   [
                       CASE WHEN NOT t.qc_kinematics_valid THEN 'duplicate_kinematics' END,
                       CASE WHEN NOT a.has_cog THEN 'missing_cog' END,
                       CASE WHEN a.n_missing_marker_channels > 0 THEN 'missing_marker_channels' END,
                       CASE WHEN a.n_missing_angle_channels > 0 THEN 'missing_angle_channels' END
                   ]::VARCHAR[],
                   lambda x: x IS NOT NULL
               ) AS qc_reasons
        FROM {trials} AS t
        JOIN _chan_avail AS a USING (trial)
        """
    )
    con.execute(f"DROP TABLE {trials}")
    con.execute(f"ALTER TABLE {trials}_enriched RENAME TO {trials}")
    con.execute("DROP TABLE _chan_avail")

    _dup_groups_obs = sorted(
        r[0]
        for r in con.sql(
            f"SELECT DISTINCT qc_kinematics_duplicate_group FROM {trials} WHERE qc_kinematics_duplicate_group IS NOT NULL"
        ).fetchall()
    )
    _subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    data_checks = (
        header_checks
        + [
            ihds.Check.equal("markers: 0 partial-trial NULL channels (S17-1)", 0, _mkr_part),
            ihds.Check.equal("markers: exact whole-trial absent (trial, col) pairs (S17-1)", 180, _mkr_full),
            ihds.Check.equal("markers: exact trials missing cog_x/y/z (S17-1)", 14, len(_cog_missing)),
            ihds.Check.equal("angles: 0 partial-trial NULL channels (S17-1)", 0, _ang_part),
            ihds.Check.equal("angles: exact whole-trial absent (trial, col) pairs (S17-1)", 150, _ang_full),
            ihds.Check.equal("static_markers: 0 partial-trial NULL channels (S17-1)", 0, _sta_part),
            ihds.Check.equal("static_markers: exact whole-trial absent (subject, col) pairs (S17-1)", 3, _sta_full),
            ihds.Check.equal(
                "observed kinematics duplicate groups match PDS41CF/OF 1..3",
                ["PDS41CF1_PDS41OF1", "PDS41CF2_PDS41OF2", "PDS41CF3_PDS41OF3"],
                _dup_groups_obs,
            ),
        ]
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, "grf")
        + ihds.check_column_names(con, "angles")
        + ihds.check_column_names(con, "markers")
        + ihds.check_column_names(con, "static_markers")
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, trials, "grf", KEY, label="grf")
        + ihds.check_keys(con, trials, "angles", KEY, label="angles")
        + ihds.check_keys(con, trials, "markers", KEY, label="markers")
        + ihds.check_keys(con, _subjects, "static_markers", SUBJECT_KEY, label="static_markers")
        + ihds.check_signals(
            con,
            "grf",
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            samples_per_key=SAMPLES_PER_TRIAL,
            start_time=0.0,
            label="grf",
        )
        + ihds.check_signals(
            con,
            "angles",
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            samples_per_key=SAMPLES_PER_TRIAL,
            start_time=0.0,
            allow_nulls=True,
            label="angles",
        )
        + ihds.check_signals(
            con,
            "markers",
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            samples_per_key=SAMPLES_PER_TRIAL,
            start_time=0.0,
            allow_nulls=True,
            label="markers",
        )
        + ihds.check_signals(
            con,
            "static_markers",
            key=SUBJECT_KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            samples_per_key=SAMPLES_PER_STATIC,
            start_time=0.0,
            allow_nulls=True,
            label="static_markers",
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
    GRF_COLUMN_SPECS,
    KEY,
    REFERENCES,
    SAMPLING_RATE_HZ,
    SOURCES_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    ang_col_map,
    ang_renames,
    con,
    data_checks,
    grf_renames,
    inv,
    inventory_checks,
    metadata_checks,
    mkr_col_map,
    mkr_renames,
    out_dir,
    sources,
    static_col_map,
    static_renames,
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
        "ihds_balance notebooks/santos17_integration.py",
        **REFERENCES,
    )
    def _axis_of(col: str) -> str | None:
        return col[-1] if col.endswith(("_x", "_y", "_z")) else None

    _ang_specs: dict[str, dict[str, object]] = {
        KEY: {"description": "Trial identifier derived from filename (PDSXXYYZang.txt -> PDSXXYYZ)."},
        TIME: {"description": "Elapsed time within the 60 s trial.", "unit": "s"},
    }
    for _src, _dst in ang_col_map.items():
        if _dst == TIME:
            continue
        _ax = _axis_of(_dst)
        if "_transl_" in _dst:
            _spec: dict[str, object] = {
                "description": f"Acromion-to-thorax translation ({_src}).",
                "unit": "m",
            }
        else:
            _spec = {
                "description": f"Segment or joint angle ({_src}).",
                "unit": "deg",
            }
        if _ax:
            _spec["axis"] = _ax
        _ang_specs[_dst] = _spec

    def _marker_specs(col_map: dict[str, str], key_name: str, key_desc: str) -> dict[str, dict[str, object]]:
        specs: dict[str, dict[str, object]] = {
            key_name: {"description": key_desc},
            TIME: {"description": "Elapsed time within the recording.", "unit": "s"},
        }
        for src, dst in col_map.items():
            if dst == TIME:
                continue
            ax = _axis_of(dst)
            if dst.startswith("cog_"):
                desc = f"Whole-body center of gravity {ax}-coordinate."
            else:
                landmark = src.rsplit("_", 1)[0]
                desc = f"3D position of marker {landmark} along the {ax}-axis."
            entry: dict[str, object] = {"description": desc, "unit": "m"}
            if ax:
                entry["axis"] = ax
            specs[dst] = entry
        return specs

    _mkr_specs = _marker_specs(
        mkr_col_map,
        KEY,
        "Trial identifier derived from filename (PDSXXYYZmkr.txt -> PDSXXYYZ).",
    )
    _sta_specs = _marker_specs(
        static_col_map,
        SUBJECT_KEY,
        "Subject identifier derived from filename (PDSXXstatic.txt -> integer subject ID).",
    )

    _trial_cols = ihds.column_dictionary(
        con, trials, TRIAL_COLUMN_SPECS, source_names={v: k for k, v in trial_renames.items()}
    )
    _grf_cols = ihds.column_dictionary(
        con, "grf", GRF_COLUMN_SPECS, source_names={v: k for k, v in grf_renames.items()}
    )
    _ang_cols = ihds.column_dictionary(
        con, "angles", _ang_specs, source_names={v: k for k, v in ang_renames.items()}
    )
    _mkr_cols = ihds.column_dictionary(
        con, "markers", _mkr_specs, source_names={v: k for k, v in mkr_renames.items()}
    )
    _sta_cols = ihds.column_dictionary(
        con, "static_markers", _sta_specs, source_names={v: k for k, v in static_renames.items()}
    )
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "column_renaming",
            "description": (
                "Normalized all column names across trials, grf, angles, markers and "
                "static_markers to lowercase snake_case without embedded units; original headers "
                "are preserved in each column's source_name field."
            ),
            "tables": {
                "trials": trial_renames,
                "grf": grf_renames,
                "angles": ang_renames,
                "markers": mkr_renames,
                "static_markers": static_renames,
            },
        },
        {
            "kind": "kinematics_duplicate_qc_flags",
            "description": (
                "Added qc_kinematics_duplicate_group and qc_kinematics_valid to trials.parquet by "
                "SHA-256 matching of source angles and markers files: PDS41CF1..3 and PDS41OF1..3 "
                "share pairwise byte-identical angles and markers files across opposite vision "
                "conditions while their GRF files are distinct; all raw rows are preserved verbatim "
                "and those 6 trials are flagged qc_kinematics_valid = false."
            ),
        },
        {
            "kind": "split_by_modality",
            "description": (
                "Stored each measurement modality in its own Parquet table (grf, angles, markers, "
                "static_markers) linked by trial or subject key, keeping static calibration trials "
                "separate from the 588 standing trials in trials.parquet."
            ),
        },
        {
            "kind": "key_columns_from_filenames",
            "description": (
                "Derived trial keys from PDSXXYYZ{grf,ang,mkr}.txt filenames and integer subject "
                "keys from PDSXXstatic.txt filenames."
            ),
        },
        {
            "kind": "row_ordering",
            "description": (
                "Sorted trials by trial; grf, angles and markers by (trial, time); static_markers "
                "by (subject, time); and sources by (role, file)."
            ),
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
            "trials": ihds.write_parquet(con, trials, _sd / "trials.parquet", order_by=[KEY], metadata=_metadata),
            "grf": ihds.write_parquet(con, "grf", _sd / "grf.parquet", order_by=[KEY, TIME], metadata=_metadata),
            "angles": ihds.write_parquet(
                con, "angles", _sd / "angles.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "markers": ihds.write_parquet(
                con, "markers", _sd / "markers.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "static_markers": ihds.write_parquet(
                con,
                "static_markers",
                _sd / "static_markers.parquet",
                order_by=[SUBJECT_KEY, TIME],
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
            producer="ihds_balance notebooks/santos17_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "trials": {
                    "description": "Trial conditions and subject metadata from PDSinfo.txt plus kinematics-duplicate QC flags (one row per standing trial).",
                    "primary_key": [KEY],
                    "columns": _trial_cols,
                },
                "grf": {
                    "description": f"Dual-plate and resultant GRF, COP and free moments at {SAMPLING_RATE_HZ} Hz.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _grf_cols,
                },
                "angles": {
                    "description": f"Segment/joint angles (deg) and acromion-thorax translations (m) at {SAMPLING_RATE_HZ} Hz; whole-trial absent channels (150 pairs across 20 trials, 0 partial) are NULL.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _ang_cols,
                },
                "markers": {
                    "description": f"3D positions of 42 body markers and whole-body COG (m) at {SAMPLING_RATE_HZ} Hz; whole-trial absent channels (180 pairs across 26 trials including 14 lacking COG, 0 partial) are NULL.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _mkr_cols,
                },
                "static_markers": {
                    "description": f"3 s standing calibration trials with 42 physical markers (m) at {SAMPLING_RATE_HZ} Hz; whole-trial absent channels (subject 49 lacks r_iliac_crest_x/y/z, 0 partial) are NULL.",
                    "primary_key": [SUBJECT_KEY, TIME],
                    "existence_keys": [{"columns": [SUBJECT_KEY], "ref_table": "trials", "ref_columns": [SUBJECT_KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _sta_cols,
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
    `parquetread`). Users who only need force-plate/COP signals touch only `trials.parquet` and
    `grf.parquet` without ever opening the 3.4 GB of kinematics.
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
        -- Mean resultant COP range (m) per age group and condition (ISB axes: x=AP, z=ML)
        SELECT t.age_group, t.vision, t.surface, count(*) AS trials,
               round(avg(g.range_x), 4) AS mean_cop_x_range_m,
               round(avg(g.range_z), 4) AS mean_cop_z_range_m
        FROM trials AS t
        JOIN (
            SELECT trial,
                   max(cop_net_x) - min(cop_net_x) AS range_x,
                   max(cop_net_z) - min(cop_net_z) AS range_z
            FROM grf
            GROUP BY trial
        ) AS g USING (trial)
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
