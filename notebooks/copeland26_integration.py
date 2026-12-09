import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="copeland26 integration")

with app.setup:
    import csv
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
    # ihds_balance: integration of the `copeland26` dataset

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping raw signal values, sampling rates and coordinate system unchanged. To make access
    uniform across SQL, Python, R and MATLAB, column names use unit-free lowercase `snake_case`,
    and every modification—along with source units, coordinate/axis conventions and original headers—
    is recorded in `metadata.json`. **Harmonization** is a later step.

    > Copeland DI, Zhang X, Linton E, Mori B, Lugaro H, Anthony BW (2026) One-Legged Stand Test:
    > Synchronized Motion Capture, Force Plate, and Radar Dataset for Fall-Risk. *Scientific Data*,
    > 13(1). <https://doi.org/10.1038/s41597-026-06831-1>
    >
    > PhysioNet dataset (Version 1.0, CC-BY 4.0): <https://doi.org/10.13026/46hn-6b25>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/copeland26_integration.py              # interactive
    uv run python notebooks/copeland26_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/copeland26_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/copeland26_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Copeland26/data` in the repository (a local link to the
    dataset collection), from `$IHDS_DATASETS/Copeland26/data`, or from `--datasets`. Outputs go to
    `data/integrated/copeland26/`, which git ignores, or to `<--out>/copeland26/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Synchronized One-Legged Stand Test (OLST) recordings from **32 healthy adults** (15 young
    ≤32 yr, 17 older ≥64 yr; IDs `01`–`56`) standing on dual Bertec force plates (**1,200 Hz**)
    under 100 Hz Qualisys optical motion capture across 4 conditions (**335 unique trials total**;
    333 with both force plates and MOCAP, `45_TRLGL_V2` force-plate only, `35_MNTRL_V4` MOCAP only):

    - **Protocols (`movement_code`):**
      - `MNTRL` / `MNTRR`: Mountain-to-Tree repeated short single-leg stance (left / right foot as base)
      - `TRLGL` / `TRLGR`: Tree-Long sustained 20-second single-leg stance (left / right foot as base)
    - **Labeled postural events (`attempts.parquet`, 1,241 attempts):** foot-lift (`t_foot_up`),
      start-of-stability (`t_stable`), end-of-stability (`t_break`), and attempt/window end
      (`t_end`). Of 1,089 attempts with positive stable intervals, **825** are break-terminated
      (`t_break IS NOT NULL`) and **264** are **right-censored** (`t_break IS NULL`, ending at the
      labeled observation boundary before touchdown; flagged via `is_stable_interval_censored` and
      `stable_end_reason`). `45_TRLGL_V2` has 0 labeled attempts (no MOCAP); `35_MNTRL_V4` has 5
      labeled attempts with MOCAP only (`has_forceplate = False`).
    - **Dual force plates (`grf.parquet`, 1,200 Hz, 668 CSVs = 334 × L/R, 32,064,000 rows):**
      local Bertec force-plate forces (`N`), moments (`N.m`), COP (`mm`), and `cop_speed` (`mm/s`).
      Unloaded-plate samples use an exact `(0, 0)` COP sentinel (8,306,253 rows, all with
      `fz <= 7.78 N`); 5,770 loaded rows (`fz >= 50 N`) fall outside the 400 × 600 mm plate
      bounds, and 44 rows (sample 48,000 across 22 captures) are `NULL`. For single-leg OLST
      analyses, use the stance plate (`plate = trials.stance_foot`) with `fz >= 50 N` and
      `|cop_x| <= 200 mm, |cop_y| <= 300 mm`.
    - **Optical motion capture (`markers.parquet`, 100 Hz, 334 CSVs, 1,336,000 rows):** 18 full-body
      anatomical markers + 1 `Actuator` sync marker in `mm` (179 frames across 6 trials contain
      upstream `(0, 0, 0)` zero-sentinel coordinates). In `Raw/MOCAP/10/10_MNTRR_MC_V3_pos.csv`,
      the `Actuator` marker columns are unnamed/blank and become `NULL`.
    - **Excluded non-tabular/proprietary archives (not downloaded):** `OLST_QTM/` (6.01 GB
      proprietary `.qtm` project files; note two trials — `12_MNTRL_V1` and `51_TRLGR_V3` — exist
      only in `OLST_QTM/` and not in exported CSVs) and `Processed/Radar_RDMs/` (4.95 GB 2D radar
      range-Doppler maps).
    """)
    return


@app.cell
def _():
    DATASET = "copeland26"
    SOURCE_FOLDER = "Copeland26"
    REFERENCES = {
        "data": "https://doi.org/10.13026/46hn-6b25",
        "article": "https://doi.org/10.1038/s41597-026-06831-1",
    }
    EXPECTED_SHA256SUMS_SHA256 = "ac177ee0c4771088d722d0ff03df5a9bcc0968d2546089d587d07e4750e00da8"
    EXPECTED_FP_HEADER = "SAMPLE,time,Force_X,Force_Y,Force_Z,Moment_X,Moment_Y,Moment_Z,COP_X,COP_Y,COP_Z,COP_speed"
    METADATA_FILES = (
        "README.txt",
        "Metadata/Participant_Demographics.csv",
        "Metadata/OLST_Attempts.csv",
        "Metadata/MOCAP_Markers_Locations.csv",
        "Metadata/ForcePlate_Settings.xlsx",
        "Metadata/MOCAP_Settings.xlsx",
        "Metadata/FMCWRadar_Settings.xlsx",
    )
    DATA_PATTERNS = {
        "forceplate": r"Raw/ForcePlate/\d{2}/\d{2}_(?:MNTRL|MNTRR|TRLGL|TRLGR)_FP_V\d+_(?:left|right)\.csv",
        "mocap": r"Raw/MOCAP/\d{2}/\d{2}_(?:MNTRL|MNTRR|TRLGL|TRLGR)_MC_V\d+_pos\.csv",
    }
    IGNORED_FILES = {
        "LICENSE.txt": "PhysioNet CC-BY 4.0 license text",
        "SHA256SUMS.txt": "PhysioNet release checksum manifest (used for verification, not a data table)",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    FP_SAMPLING_RATE_HZ = 1200
    MC_SAMPLING_RATE_HZ = 100

    FP_RE = re.compile(r"^Raw/ForcePlate/(\d{2})/(\d{2})_(MNTRL|MNTRR|TRLGL|TRLGR)_FP_(V\d+)_(left|right)\.csv$")
    MC_RE = re.compile(r"^Raw/MOCAP/(\d{2})/(\d{2})_(MNTRL|MNTRR|TRLGL|TRLGR)_MC_(V\d+)_pos\.csv$")

    MARKER_NAMES = (
        "Actuator",
        "Wrist_R", "Elbow_R", "Shoulder_R", "Shoulder_L", "Elbow_L", "Wrist_L",
        "Upper_Back", "Lower_Back", "Chest", "Belly",
        "Hip_R_Ant", "Hip_L_Ant", "Hip_R_Post", "Hip_L_Post",
        "Knee_R", "Knee_L", "Ankle_R", "Ankle_L",
    )
    MARKER_SPECS_DESC = {
        "Actuator": "Synchronization actuator reference marker",
        "Wrist_R": "Right wrist (ulnar head)",
        "Elbow_R": "Right elbow (lateral epicondyle)",
        "Shoulder_R": "Right shoulder (acromion process)",
        "Shoulder_L": "Left shoulder (acromion process)",
        "Elbow_L": "Left elbow (lateral epicondyle)",
        "Wrist_L": "Left wrist (ulnar head)",
        "Upper_Back": "Upper back (T3-T4 spinous process)",
        "Lower_Back": "Lower back (L3-L4 spinous process)",
        "Chest": "Chest (manubrium of sternum)",
        "Belly": "Belly (umbilicus midline)",
        "Hip_R_Ant": "Right anterior hip (ASIS)",
        "Hip_L_Ant": "Left anterior hip (ASIS)",
        "Hip_R_Post": "Right posterior hip (PSIS)",
        "Hip_L_Post": "Left posterior hip (PSIS)",
        "Knee_R": "Right knee (lateral epicondyle)",
        "Knee_L": "Left knee (lateral epicondyle)",
        "Ankle_R": "Right ankle (lateral malleolus)",
        "Ankle_L": "Left ankle (lateral malleolus)",
    }

    GRF_RENAMES = {
        "SAMPLE": "sample",
        "time": "time",
        "Force_X": "fx",
        "Force_Y": "fy",
        "Force_Z": "fz",
        "Moment_X": "mx",
        "Moment_Y": "my",
        "Moment_Z": "mz",
        "COP_X": "cop_x",
        "COP_Y": "cop_y",
        "COP_Z": "cop_z",
        "COP_speed": "cop_speed",
    }

    COORDINATE_SYSTEM = {
        "convention": "Qualisys global laboratory frame for MOCAP (mm); local Bertec force-plate coordinates for ForcePlate (N, N.m, mm)",
        "axes": {
            "x": "MOCAP: antero-posterior (+x anterior, verified from Hip_L_Ant 942 mm vs Hip_L_Post 762 mm); ForcePlate: local plate X (= lab -Y, toward participant right)",
            "y": "MOCAP: medio-lateral (+y left, verified from Shoulder_L 595 mm vs Shoulder_R 379 mm); ForcePlate: local plate Y (= lab -X, posterior)",
            "z": "MOCAP: vertical (+z upward, mm); ForcePlate: local vertical plate axis Z (+z downward into plate, on-plate action force positive during stance loading)",
        },
        "origin": "Qualisys laboratory origin for MOCAP; local plate center for each Bertec 400 x 600 mm plate (plate 1 = right, center lab (904.81, 199.84) mm; plate 2 = left, center lab (905.41, 602.85) mm)",
        "force_polarity": "on_plate",
        "plate_to_lab_transform": {
            "grf_lab": "(fy, fx, fz) for lab (+x anterior, +y left, +z up) reaction force on participant (from raw on-plate forces in local Z-down frame; plate-vs-lab horizontal alignment precision ~0.24 deg)",
            "cop_lab_mm": "(cx - cop_y, cy - cop_x)",
            "plate_centers_lab_mm": {"right": [904.81, 199.84], "left": [905.41, 602.85]},
            "local_cop_identities": "cop_x = -1000 * my / fz, cop_y = +1000 * mx / fz (verified on all 23,320,012 rows with fz > 50 N, max dev < 1e-4 mm)",
        },
        "notes": (
            "Dual Bertec force plates (400 x 600 mm) recorded at 1,200 Hz (48,000 samples / 40 s per "
            "file; time rounded to 5 decimal places). Qualisys MOCAP recorded at 100 Hz (4,000 frames / "
            "40 s per file). Raw local force channels follow Bertec Z-down on-plate sign convention "
            "(force_polarity='on_plate'); plate-to-lab transform resolved from ForcePlate_Settings.xlsx "
            "corners (~0.24 deg alignment precision vs exact 90 deg), malleolus markers, and pelvis "
            "acceleration vs shear yields reaction force on participant GRF_lab = (fy, fx, fz) and "
            "COP_lab = (cx - cop_y, cy - cop_x). Unloaded plates write exact (0, 0) COP sentinels "
            "(8,306,253 rows, all fz <= 7.78 N); 5,770 rows with fz >= 50 N lie outside |cop_x|<=200 "
            "or |cop_y|<=300 mm; 44 ForcePlate rows (sample 48,000 on 22 captures) are NULL; 179 MOCAP "
            "frames across 6 trials contain (0, 0, 0) zero-sentinel marker coordinates; 10_MNTRR_V3 "
            "lacks the Actuator marker. For OLST COP analyses, filter to the stance plate "
            "(plate = trials.stance_foot) with fz >= 50 N and |cop_x| <= 200, |cop_y| <= 300 mm."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Zero-padded participant identifier matching directory names ('01'..'56')."},
        "age": {"description": "Participant age.", "unit": "a", "source_name": "Age"},
        "sex": {"description": "Participant sex decoded from Gender (1=M, 2=F).", "source_name": "Gender (1=M,2=F)"},
        "height": {"description": "Participant height.", "unit": "[in_i]", "source_name": "Height (in)"},
        "weight": {"description": "Participant body weight.", "unit": "[lb_av]", "source_name": "Weight (lb)"},
        "bmi": {"description": "Body mass index.", "unit": "kg/m2", "source_name": "BMI"},
        "balance_self_assessment": {"description": "Self-reported balance score (1-5).", "unit": "1", "source_name": "Balance Self Assessment"},
        "age_group": {"description": "Age cohort ('Young' <=32y or 'Old' >=64y).", "source_name": "Age_Group"},
        "n_trials": {"description": "Total number of OLST trials for this participant.", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<movement_code>_<version>, e.g., 01_MNTRL_V1)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "movement_code": {"description": "Condition code ('MNTRL', 'MNTRR', 'TRLGL', 'TRLGR')."},
        "protocol": {"description": "OLST variant ('short_repeated' for MNT* or 'sustained_20s' for TRLG*)."},
        "stance_foot": {"description": "Weight-bearing base foot ('left' or 'right')."},
        "version": {"description": "Capture repeat identifier (V1..V4)."},
        "has_forceplate": {"description": "Whether dual left/right ForcePlate CSVs exist (False only for 35_MNTRL_V4)."},
        "has_mocap": {"description": "Whether Qualisys MOCAP CSV exists (False only for 45_TRLGL_V2)."},
        "n_attempts": {"description": "Number of labeled OLST attempts in attempts.parquet.", "unit": "1"},
        "qc_grf_valid": {"description": "True when dual force-plate CSVs exist for this trial (mirrors has_forceplate; False only for 35_MNTRL_V4)."},
        "qc_recommended_include": {"description": "Default inclusion flag for paired OLST force-plate + attempt analyses (True when has_forceplate and n_attempts > 0; False for 35_MNTRL_V4 and 45_TRLGL_V2)."},
        "qc_reasons": {"description": "List of machine-readable QC caveat tags from catalog/qc_reasons.json (missing_forceplate, no_attempts; empty otherwise)."},
    }
    ATTEMPT_COLUMN_SPECS = {
        "attempt_id": {"description": "Unique OLST attempt identifier.", "source_name": "OLST_attempt_id"},
        "trial": {"description": "Matched trial identifier in trials.trial."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "radar_capture": {"description": "Original radar capture filename stem.", "source_name": "RADAR_capture"},
        "attempt_number": {"description": "Sequential attempt index within the trial.", "unit": "1", "source_name": "an"},
        "is_attempt_final": {"description": "Whether this attempt is the final attempt in the capture."},
        "mocap_start_time": {"description": "MOCAP/ForcePlate start time aligned to radar window.", "unit": "s", "source_name": "MOCAP_Start_Time"},
        "mocap_end_time": {"description": "MOCAP/ForcePlate end time aligned to radar overlap window (note 7 positive stable endpoints extend up to 1.44 s beyond mocap_end_time while remaining inside the full MOCAP/ForcePlate recording, COP-01).", "unit": "s", "source_name": "MOCAP_End_Time"},
        "t_foot_up": {"description": "Foot-lift event timestamp in MOCAP/ForcePlate clock.", "unit": "s"},
        "t_stable": {"description": "Start-of-stability event timestamp (NULL if stability not achieved).", "unit": "s"},
        "t_break": {"description": "End-of-stability event timestamp (NULL if held to end of labeled observation window, i.e., right-censored).", "unit": "s"},
        "t_end": {"description": "End of attempt or labeled observation window (foot-touchdown for break-terminated attempts; right-censoring boundary when t_break is NULL).", "unit": "s"},
        "stable_duration": {
            "description": "Duration of stable single-leg stance interval coalesce(t_break, t_end) - t_stable (NULL when t_stable is NULL; right-censored lower bound when is_stable_interval_censored is True; note 204 of 1,089 positive intervals are < 1 s and require metric-specific minimum duration filtering for sway/spectral analyses, COP-01).",
            "unit": "s",
        },
        "has_positive_stable_interval": {
            "description": "True when stability was achieved with positive duration (t_stable IS NOT NULL AND coalesce(t_break, t_end) > t_stable; 1,089 of 1,241 attempts).",
        },
        "is_stable_interval_censored": {
            "description": "True when a positive stable interval ended without an observed balance break (has_positive_stable_interval AND t_break IS NULL; 264 of 1,089 positive intervals).",
        },
        "stable_end_reason": {
            "description": "How the stable interval ended: 'break' (825), 'right_censored' (264), or 'no_stable_interval' (152).",
        },
        "has_forceplate": {
            "description": "True when dual force-plate data exist for this attempt's trial (False only for the 5 attempts of 35_MNTRL_V4).",
        },
        "has_mocap": {
            "description": "True when Qualisys MOCAP data exist for this attempt's trial (True for all 1,241 labeled attempts; 45_TRLGL_V2 has 0 attempts).",
        },
        "radar_start_frame": {"description": "Radar window start frame index.", "unit": "1", "source_name": "RADAR_Start_Frame"},
        "radar_end_frame": {"description": "Radar window end frame index.", "unit": "1", "source_name": "RADAR_End_Frame"},
        "seconds_per_frame": {"description": "Radar frame period.", "unit": "s", "source_name": "Seconds_per_Frame"},
        "frame_foot_up": {"description": "Radar frame index of foot-lift.", "unit": "1"},
        "frame_stable": {"description": "Radar frame index of start-of-stability (NULL when absent).", "unit": "1"},
        "frame_break": {"description": "Radar frame index of end-of-stability (NULL when absent).", "unit": "1"},
        "frame_end": {"description": "Radar frame index of foot-touchdown.", "unit": "1"},
    }
    GRF_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "plate": {"description": "Bertec force plate ('left' = plate 2, 'right' = plate 1)."},
        "sample": {"description": "One-based sample index (1..48000).", "unit": "1"},
        "time": {"description": "Elapsed time at 1,200 Hz (0.0..39.99917 s).", "unit": "s"},
        "fx": {"description": "Force X in local force-plate frame.", "unit": "N", "axis": "x"},
        "fy": {"description": "Force Y in local force-plate frame.", "unit": "N", "axis": "y"},
        "fz": {"description": "Vertical ground reaction force Z.", "unit": "N", "axis": "z"},
        "mx": {"description": "Moment about local X axis.", "unit": "N.m", "axis": "x"},
        "my": {"description": "Moment about local Y axis.", "unit": "N.m", "axis": "y"},
        "mz": {"description": "Moment about local Z axis.", "unit": "N.m", "axis": "z"},
        "cop_x": {"description": "Center of pressure X in local plate frame (-1000*my/fz when loaded; exact (0,0) sentinel on 8,306,253 unloaded rows; filter fz>=50 N and |cop_x|<=200 mm for valid COP).", "unit": "mm", "axis": "x"},
        "cop_y": {"description": "Center of pressure Y in local plate frame (+1000*mx/fz when loaded; exact (0,0) sentinel on 8,306,253 unloaded rows; filter fz>=50 N and |cop_y|<=300 mm for valid COP).", "unit": "mm", "axis": "y"},
        "cop_z": {"description": "Center of pressure Z (plate surface = 0).", "unit": "mm", "axis": "z"},
        "cop_speed": {"description": "Instantaneous COP speed from source export.", "unit": "mm/s"},
    }
    MARKER_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "frame": {"description": "Zero-based 100 Hz Qualisys frame index (0..3999).", "unit": "1"},
        "time": {"description": "Elapsed time at 100 Hz (0.0..39.99 s).", "unit": "s"},
        **{
            f"{m.lower()}_{ax}": {
                "description": f"{MARKER_SPECS_DESC[m]} {ax.upper()} coordinate.",
                "unit": "mm",
                "axis": ax,
                "source_name": f"{m}_pos_{ax.upper()}",
            }
            for m in MARKER_NAMES
            for ax in ("x", "y", "z")
        },
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Copeland26/data/."},
        "role": {"description": "File role in integration ('metadata', 'forceplate', or 'mocap')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest verified against PhysioNet SHA256SUMS.txt."},
    }
    return (
        ATTEMPT_COLUMN_SPECS,
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        EXPECTED_FP_HEADER,
        EXPECTED_SHA256SUMS_SHA256,
        FP_RE,
        FP_SAMPLING_RATE_HZ,
        GRF_COLUMN_SPECS,
        GRF_RENAMES,
        IGNORED_FILES,
        KEY,
        MARKER_COLUMN_SPECS,
        MARKER_NAMES,
        MARKER_SPECS_DESC,
        MC_RE,
        MC_SAMPLING_RATE_HZ,
        METADATA_FILES,
        REFERENCES,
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
    ## 1. Source files & PhysioNet SHA-256 verification
    """)
    return


@app.cell
def _(DATA_PATTERNS, EXPECTED_SHA256SUMS_SHA256, IGNORED_FILES, METADATA_FILES, con, source_dir):
    inv = ihds.inventory(
        source_dir,
        metadata=METADATA_FILES,
        data_patterns=DATA_PATTERNS,
        ignored=IGNORED_FILES,
        recursive=True,
    )
    sources = ihds.source_manifest(con, inv)

    _manifest_sha = ihds.sha256_file(source_dir / "SHA256SUMS.txt")
    _expected_sums: dict[str, str] = {}
    for _line in (source_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if _line.strip():
            _sha, _rel = _line.strip().split(None, 1)
            _expected_sums[_rel] = _sha.lower()
    _actual_rows = con.sql(f"SELECT file, sha256 FROM {sources}").fetchall()
    _mismatched = [f for f, sha in _actual_rows if _expected_sums.get(f) != sha]

    inventory_checks = inv.checks() + [
        ihds.Check.equal("PhysioNet SHA256SUMS.txt manifest digest", EXPECTED_SHA256SUMS_SHA256, _manifest_sha),
        ihds.Check.equal("source files in manifest (7 metadata + 668 FP + 334 MOCAP)", 1009, len(_actual_rows)),
        ihds.Check.equal("ForcePlate CSV files matched", 668, len(inv.groups["forceplate"])),
        ihds.Check.equal("MOCAP CSV files matched", 334, len(inv.groups["mocap"])),
        ihds.Check.equal("PhysioNet SHA256SUMS mismatches", [], _mismatched),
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
    ## 2. Metadata, events, ForcePlate (`grf`), and MOCAP (`markers`)
    """)
    return


@app.cell
def _(EXPECTED_FP_HEADER, FP_RE, MARKER_NAMES, MC_RE, con, inv, source_dir):
    # 1. File maps & explicit header verification for ForcePlate and MOCAP
    _fp_map_rows: list[tuple[str, str, str, str, str, str]] = []
    _fp_trials: set[str] = set()
    _trial_meta: dict[str, tuple[str, str, str]] = {}
    _bad_fp_headers: list[str] = []

    for _rel in sorted(inv.groups["forceplate"]):
        _m = FP_RE.match(_rel)
        if _m is None:
            raise ValueError(f"Unexpected ForcePlate path: {_rel}")
        _dir_subj, _subj, _mcode, _ver, _plate = _m.group(1), _m.group(2), _m.group(3), _m.group(4), _m.group(5)
        if _dir_subj != _subj:
            raise ValueError(f"ForcePlate folder/filename subject mismatch: {_rel}")
        _p = source_dir / _rel
        with _p.open("r", encoding="utf-8-sig") as _fh:
            _hdr = _fh.readline().strip()
        if _hdr != EXPECTED_FP_HEADER:
            _bad_fp_headers.append(f"{_rel}: {_hdr!r}")
        _tid = f"{_subj}_{_mcode}_{_ver}"
        _fp_trials.add(_tid)
        _trial_meta[_tid] = (_subj, _mcode, _ver)
        _fp_map_rows.append((_p.as_posix(), _tid, _plate, _subj, _mcode, _ver))

    _expected_mc_canonical = ",".join(
        ["frame", "time", "participant_id"]
        + [f"{m}_pos_{ax}" for m in MARKER_NAMES for ax in ("X", "Y", "Z")]
    )
    _expected_mc_no_actuator = (
        ",".join(
            ["frame", "time", "participant_id"]
            + [f"{m}_pos_{ax}" for m in MARKER_NAMES if m != "Actuator" for ax in ("X", "Y", "Z")]
        )
        + ",,,"
    )
    _mc_map_rows: list[tuple[str, str, str]] = []
    _mc_trials: set[str] = set()
    _mc_no_actuator_files: list[str] = []
    _bad_mc_headers: list[str] = []
    for _rel in sorted(inv.groups["mocap"]):
        _m = MC_RE.match(_rel)
        if _m is None:
            raise ValueError(f"Unexpected MOCAP path: {_rel}")
        _dir_subj, _subj, _mcode, _ver = _m.group(1), _m.group(2), _m.group(3), _m.group(4)
        if _dir_subj != _subj:
            raise ValueError(f"MOCAP folder/filename subject mismatch: {_rel}")
        _p = source_dir / _rel
        with _p.open("r", encoding="utf-8-sig") as _fh:
            _hdr = _fh.readline().strip()
        if _hdr == _expected_mc_canonical:
            pass
        elif _hdr == _expected_mc_no_actuator:
            _mc_no_actuator_files.append(_rel)
        else:
            _bad_mc_headers.append(f"{_rel}: {_hdr[:80]!r}")
        _tid = f"{_subj}_{_mcode}_{_ver}"
        _mc_trials.add(_tid)
        _trial_meta[_tid] = (_subj, _mcode, _ver)
        _mc_map_rows.append((_p.as_posix(), _tid, _subj))

    # 2. Attempts table (Metadata/OLST_Attempts.csv)
    _opt_float = ihds.opt_float
    _opt_int = ihds.opt_int

    _att_rows: list[dict[str, object]] = []
    _att_counts: dict[str, int] = {}
    with (source_dir / "Metadata/OLST_Attempts.csv").open("r", encoding="utf-8-sig", newline="") as _fh:
        for _r in csv.DictReader(_fh):
            _rcap = _r["RADAR_capture"].strip()
            _tid = re.sub(r"_RR_", "_", _rcap)
            _subj = _tid.split("_")[0]
            _att_counts[_tid] = _att_counts.get(_tid, 0) + 1
            _t_stable = _opt_float(_r["t_stable"])
            _t_break = _opt_float(_r["t_break"])
            _t_end = _opt_float(_r["t_end"])
            _end_ref = _t_break if _t_break is not None else _t_end
            _stable_dur = (_end_ref - _t_stable) if (_t_stable is not None and _end_ref is not None) else None
            _has_pos = _stable_dur is not None and _stable_dur > 0
            _is_censored = _has_pos and (_t_break is None)
            _end_reason = (
                "no_stable_interval"
                if not _has_pos
                else ("right_censored" if _is_censored else "break")
            )
            _att_rows.append(
                {
                    "attempt_id": _r["OLST_attempt_id"].strip(),
                    "trial": _tid,
                    "subject": _subj,
                    "radar_capture": _rcap,
                    "attempt_number": int(_r["an"]),
                    "is_attempt_final": _r["is_attempt_final"].strip().lower() == "true",
                    "mocap_start_time": _opt_float(_r["MOCAP_Start_Time"]),
                    "mocap_end_time": _opt_float(_r["MOCAP_End_Time"]),
                    "t_foot_up": _opt_float(_r["t_foot_up"]),
                    "t_stable": _t_stable,
                    "t_break": _t_break,
                    "t_end": _t_end,
                    "stable_duration": _stable_dur,
                    "has_positive_stable_interval": _has_pos,
                    "is_stable_interval_censored": _is_censored,
                    "stable_end_reason": _end_reason,
                    "has_forceplate": _tid in _fp_trials,
                    "has_mocap": _tid in _mc_trials,
                    "radar_start_frame": _opt_int(_r["RADAR_Start_Frame"]),
                    "radar_end_frame": _opt_int(_r["RADAR_End_Frame"]),
                    "seconds_per_frame": _opt_float(_r["Seconds_per_Frame"]),
                    "frame_foot_up": _opt_int(_r["frame_foot_up"]),
                    "frame_stable": _opt_int(_r["frame_stable"]),
                    "frame_break": _opt_int(_r["frame_break"]),
                    "frame_end": _opt_int(_r["frame_end"]),
                }
            )

    _att_arrow = pa.table(
        {
            "attempt_id": pa.array([r["attempt_id"] for r in _att_rows], type=pa.string()),
            "trial": pa.array([r["trial"] for r in _att_rows], type=pa.string()),
            "subject": pa.array([r["subject"] for r in _att_rows], type=pa.string()),
            "radar_capture": pa.array([r["radar_capture"] for r in _att_rows], type=pa.string()),
            "attempt_number": pa.array([r["attempt_number"] for r in _att_rows], type=pa.int64()),
            "is_attempt_final": pa.array([r["is_attempt_final"] for r in _att_rows], type=pa.bool_()),
            "mocap_start_time": pa.array([r["mocap_start_time"] for r in _att_rows], type=pa.float64()),
            "mocap_end_time": pa.array([r["mocap_end_time"] for r in _att_rows], type=pa.float64()),
            "t_foot_up": pa.array([r["t_foot_up"] for r in _att_rows], type=pa.float64()),
            "t_stable": pa.array([r["t_stable"] for r in _att_rows], type=pa.float64()),
            "t_break": pa.array([r["t_break"] for r in _att_rows], type=pa.float64()),
            "t_end": pa.array([r["t_end"] for r in _att_rows], type=pa.float64()),
            "stable_duration": pa.array([r["stable_duration"] for r in _att_rows], type=pa.float64()),
            "has_positive_stable_interval": pa.array([r["has_positive_stable_interval"] for r in _att_rows], type=pa.bool_()),
            "is_stable_interval_censored": pa.array([r["is_stable_interval_censored"] for r in _att_rows], type=pa.bool_()),
            "stable_end_reason": pa.array([r["stable_end_reason"] for r in _att_rows], type=pa.string()),
            "has_forceplate": pa.array([r["has_forceplate"] for r in _att_rows], type=pa.bool_()),
            "has_mocap": pa.array([r["has_mocap"] for r in _att_rows], type=pa.bool_()),
            "radar_start_frame": pa.array([r["radar_start_frame"] for r in _att_rows], type=pa.int64()),
            "radar_end_frame": pa.array([r["radar_end_frame"] for r in _att_rows], type=pa.int64()),
            "seconds_per_frame": pa.array([r["seconds_per_frame"] for r in _att_rows], type=pa.float64()),
            "frame_foot_up": pa.array([r["frame_foot_up"] for r in _att_rows], type=pa.int64()),
            "frame_stable": pa.array([r["frame_stable"] for r in _att_rows], type=pa.int64()),
            "frame_break": pa.array([r["frame_break"] for r in _att_rows], type=pa.int64()),
            "frame_end": pa.array([r["frame_end"] for r in _att_rows], type=pa.int64()),
        }
    )
    con.register("_att_arrow", _att_arrow)
    con.execute("CREATE OR REPLACE TABLE attempts AS SELECT * FROM _att_arrow ORDER BY trial, attempt_number")
    con.unregister("_att_arrow")
    attempts = "attempts"

    # 3. Trials table (335 unique trials)
    _subj_trial_counts: dict[str, int] = {}
    _trial_rows: list[dict[str, object]] = []
    for _tid in sorted(_trial_meta.keys()):
        _subj, _mcode, _ver = _trial_meta[_tid]
        _subj_trial_counts[_subj] = _subj_trial_counts.get(_subj, 0) + 1
        _has_fp = _tid in _fp_trials
        _n_att = _att_counts.get(_tid, 0)
        _reasons: list[str] = []
        if not _has_fp:
            _reasons.append("missing_forceplate")
        if _n_att == 0:
            _reasons.append("no_attempts")
        _trial_rows.append(
            {
                "trial": _tid,
                "subject": _subj,
                "movement_code": _mcode,
                "protocol": "short_repeated" if _mcode.startswith("MNT") else "sustained_20s",
                "stance_foot": "left" if _mcode.endswith("L") else "right",
                "version": _ver,
                "has_forceplate": _has_fp,
                "has_mocap": _tid in _mc_trials,
                "n_attempts": _n_att,
                "qc_grf_valid": _has_fp,
                "qc_recommended_include": _has_fp and _n_att > 0,
                "qc_reasons": _reasons,
            }
        )
    _trial_arrow = pa.table(
        {
            "trial": pa.array([r["trial"] for r in _trial_rows], type=pa.string()),
            "subject": pa.array([r["subject"] for r in _trial_rows], type=pa.string()),
            "movement_code": pa.array([r["movement_code"] for r in _trial_rows], type=pa.string()),
            "protocol": pa.array([r["protocol"] for r in _trial_rows], type=pa.string()),
            "stance_foot": pa.array([r["stance_foot"] for r in _trial_rows], type=pa.string()),
            "version": pa.array([r["version"] for r in _trial_rows], type=pa.string()),
            "has_forceplate": pa.array([r["has_forceplate"] for r in _trial_rows], type=pa.bool_()),
            "has_mocap": pa.array([r["has_mocap"] for r in _trial_rows], type=pa.bool_()),
            "n_attempts": pa.array([r["n_attempts"] for r in _trial_rows], type=pa.int64()),
            "qc_grf_valid": pa.array([r["qc_grf_valid"] for r in _trial_rows], type=pa.bool_()),
            "qc_recommended_include": pa.array([r["qc_recommended_include"] for r in _trial_rows], type=pa.bool_()),
            "qc_reasons": pa.array([r["qc_reasons"] for r in _trial_rows], type=pa.list_(pa.string())),
        }
    )
    con.register("_trial_arrow", _trial_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY trial")
    con.unregister("_trial_arrow")
    trials = "trials"

    # 4. Subjects table (Metadata/Participant_Demographics.csv)
    _subj_rows: list[dict[str, object]] = []
    with (source_dir / "Metadata/Participant_Demographics.csv").open("r", encoding="utf-8-sig", newline="") as _fh:
        for _r in csv.DictReader(_fh):
            _sid = f"{int(_r['Participant_ID']):02d}"
            _g = int(_r["Gender (1=M,2=F)"])
            if _g not in (1, 2):
                raise ValueError(f"Unexpected gender code {_g!r} for participant {_sid}")
            _subj_rows.append(
                {
                    "subject": _sid,
                    "age": float(_r["Age"]),
                    "sex": "M" if _g == 1 else "F",
                    "height": float(_r["Height (in)"]),
                    "weight": float(_r["Weight (lb)"]),
                    "bmi": float(_r["BMI"]),
                    "balance_self_assessment": int(_r["Balance Self Assessment"]),
                    "age_group": _r["Age_Group"].strip(),
                    "n_trials": _subj_trial_counts[_sid],
                }
            )
    _subj_arrow = pa.table(
        {
            "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
            "age": pa.array([r["age"] for r in _subj_rows], type=pa.float64()),
            "sex": pa.array([r["sex"] for r in _subj_rows], type=pa.string()),
            "height": pa.array([r["height"] for r in _subj_rows], type=pa.float64()),
            "weight": pa.array([r["weight"] for r in _subj_rows], type=pa.float64()),
            "bmi": pa.array([r["bmi"] for r in _subj_rows], type=pa.float64()),
            "balance_self_assessment": pa.array([r["balance_self_assessment"] for r in _subj_rows], type=pa.int64()),
            "age_group": pa.array([r["age_group"] for r in _subj_rows], type=pa.string()),
            "n_trials": pa.array([r["n_trials"] for r in _subj_rows], type=pa.int64()),
        }
    )
    con.register("_subj_arrow", _subj_arrow)
    con.execute("CREATE OR REPLACE TABLE subjects AS SELECT * FROM _subj_arrow ORDER BY subject")
    con.unregister("_subj_arrow")
    subjects = "subjects"

    # 5. ForcePlate table (668 CSVs -> 32,064,000 rows @ 1,200 Hz)
    _fp_map = pa.table(
        {
            "abs_path": pa.array([r[0] for r in _fp_map_rows], type=pa.string()),
            "trial": pa.array([r[1] for r in _fp_map_rows], type=pa.string()),
            "plate": pa.array([r[2] for r in _fp_map_rows], type=pa.string()),
        }
    )
    con.register("_fp_map", _fp_map)
    con.execute(
        """
        CREATE OR REPLACE TABLE grf AS
        SELECT
            m.trial,
            m.plate,
            r.SAMPLE AS sample,
            r.time AS time,
            r.Force_X AS fx,
            r.Force_Y AS fy,
            r.Force_Z AS fz,
            r.Moment_X AS mx,
            r.Moment_Y AS my,
            r.Moment_Z AS mz,
            r.COP_X AS cop_x,
            r.COP_Y AS cop_y,
            r.COP_Z AS cop_z,
            r.COP_speed AS cop_speed
        FROM read_csv(
            ?,
            filename = true,
            header = true,
            columns = {
                'SAMPLE': 'BIGINT', 'time': 'DOUBLE',
                'Force_X': 'DOUBLE', 'Force_Y': 'DOUBLE', 'Force_Z': 'DOUBLE',
                'Moment_X': 'DOUBLE', 'Moment_Y': 'DOUBLE', 'Moment_Z': 'DOUBLE',
                'COP_X': 'DOUBLE', 'COP_Y': 'DOUBLE', 'COP_Z': 'DOUBLE',
                'COP_speed': 'DOUBLE'
            }
        ) AS r
        JOIN _fp_map AS m ON r.filename = m.abs_path
        """,
        [[r[0] for r in _fp_map_rows]],
    )
    con.unregister("_fp_map")
    grf = "grf"

    # 6. MOCAP table (334 CSVs -> 1,336,000 rows @ 100 Hz; headers already verified above)
    _mc_map = pa.table(
        {
            "abs_path": pa.array([r[0] for r in _mc_map_rows], type=pa.string()),
            "trial": pa.array([r[1] for r in _mc_map_rows], type=pa.string()),
            "expected_subject": pa.array([int(r[2]) for r in _mc_map_rows], type=pa.int64()),
        }
    )
    con.register("_mc_map", _mc_map)
    _mc_select = ", ".join(
        f'CAST(r."{m}_pos_{ax.upper()}" AS DOUBLE) AS {m.lower()}_{ax}'
        for m in MARKER_NAMES
        for ax in ("x", "y", "z")
    )
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _markers_raw AS
        SELECT
            m.trial,
            m.expected_subject,
            CAST(r.participant_id AS BIGINT) AS participant_id,
            CAST(r.frame AS BIGINT) AS frame,
            CAST(r.time AS DOUBLE) AS time,
            {_mc_select}
        FROM read_csv(
            ?,
            filename = true,
            header = true,
            union_by_name = true
        ) AS r
        JOIN _mc_map AS m ON r.filename = m.abs_path
        """,
        [[r[0] for r in _mc_map_rows]],
    )
    _mc_pid_mismatches = con.sql(
        "SELECT count(*) FROM _markers_raw WHERE participant_id IS NULL OR participant_id <> expected_subject"
    ).fetchall()[0][0]
    con.execute(
        "CREATE OR REPLACE TABLE markers AS SELECT * EXCLUDE (expected_subject, participant_id) FROM _markers_raw"
    )
    con.execute("DROP TABLE _markers_raw")
    con.unregister("_mc_map")
    markers = "markers"

    # D-11: Screen bilateral shoulder marker geometry after markers table is materialized
    _swapped_mk_trials = sorted(
        str(r[0])
        for r in con.execute(
            "SELECT trial FROM markers WHERE shoulder_l_y != 0 AND shoulder_r_y != 0 "
            "GROUP BY trial HAVING median(shoulder_l_y - shoulder_r_y) < 0"
        ).fetchall()
    )
    if _swapped_mk_trials:
        con.execute(
            "UPDATE trials SET qc_recommended_include = FALSE, "
            "qc_reasons = list_append(qc_reasons, 'marker_labels_swapped') "
            "WHERE trial = ANY(?)",
            [_swapped_mk_trials],
        )

    parse_checks = [
        ihds.Check.equal("ForcePlate CSV headers match expected", [], _bad_fp_headers),
        ihds.Check.equal("MOCAP CSV unexpected headers", [], _bad_mc_headers),
        ihds.Check.equal(
            "MOCAP CSV missing Actuator header matches 10_MNTRR_MC_V3_pos.csv",
            ["Raw/MOCAP/10/10_MNTRR_MC_V3_pos.csv"],
            _mc_no_actuator_files,
        ),
        ihds.Check.equal("MOCAP participant_id matches folder subject", 0, _mc_pid_mismatches),
        ihds.Check.equal("subjects found", 32, len(_subj_rows)),
        ihds.Check.equal("unique trials found", 335, len(_trial_rows)),
        ihds.Check.equal("labeled OLST attempts loaded", 1241, len(_att_rows)),
        ihds.Check.equal("ForcePlate rows loaded", 668 * 48000, con.sql("SELECT count(*) FROM grf").fetchall()[0][0]),
        ihds.Check.equal("MOCAP rows loaded", 334 * 4000, con.sql("SELECT count(*) FROM markers").fetchall()[0][0]),
    ]
    mo.vstack(
        [
            mo.md(
                f"Loaded **{len(_subj_rows)}** subjects, **{len(_trial_rows)}** trials, "
                f"**{len(_att_rows):,}** OLST attempts, **{con.sql('SELECT count(*) FROM grf').fetchall()[0][0]:,}** "
                f"ForcePlate rows (1,200 Hz), and **{con.sql('SELECT count(*) FROM markers').fetchall()[0][0]:,}** "
                f"MOCAP frames (100 Hz)."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT * FROM trials LIMIT 5").pl(),
        ]
    )
    return attempts, grf, markers, parse_checks, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(
    FP_SAMPLING_RATE_HZ,
    KEY,
    MARKER_NAMES,
    MC_SAMPLING_RATE_HZ,
    SUBJECT_KEY,
    TIME,
    attempts,
    con,
    grf,
    markers,
    parse_checks,
    sources,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    _fp_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE has_forceplate)"
    _mc_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE has_mocap)"
    _att_orphans = con.sql(
        f"SELECT count(*) FROM {attempts} WHERE trial NOT IN (SELECT trial FROM {trials})"
    ).fetchall()[0][0]
    _end_reasons = dict(
        con.sql(f"SELECT stable_end_reason, count(*) FROM {attempts} GROUP BY 1").fetchall()
    )
    _grf_null_rows, _grf_zero_cop_rows, _grf_oop_rows, _grf_cop_formula_max_dev = con.sql(
        f"""
        SELECT
            count(*) FILTER (WHERE fx IS NULL OR fy IS NULL OR fz IS NULL OR cop_x IS NULL OR cop_y IS NULL),
            count(*) FILTER (WHERE cop_x = 0 AND cop_y = 0),
            count(*) FILTER (WHERE fz >= 50 AND (abs(cop_x) > 200 OR abs(cop_y) > 300)),
            max(greatest(abs(cop_x - (-1000.0 * my / fz)), abs(cop_y - (1000.0 * mx / fz))))
                FILTER (WHERE fz IS NOT NULL AND fz > 50)
        FROM {grf}
        """
    ).fetchall()[0]
    _any_zero_mkr = " OR ".join(
        f"({m.lower()}_x = 0 AND {m.lower()}_y = 0 AND {m.lower()}_z = 0)" for m in MARKER_NAMES
    )
    _mkr_zero_frames = con.sql(f"SELECT count(*) FROM {markers} WHERE {_any_zero_mkr}").fetchall()[0][0]
    _grf_series_view = "(SELECT trial || '__' || plate AS series_key, time, fx, fy, fz, mx, my, mz, cop_x, cop_y, cop_z, cop_speed FROM grf)"

    data_checks = (
        parse_checks
        + [
            ihds.Check.equal("attempts trial keys exist in trials", 0, _att_orphans),
            ihds.Check.equal(
                "attempts stable_end_reason counts (COP-1: 825 break, 264 right-censored, 152 none)",
                {"break": 825, "right_censored": 264, "no_stable_interval": 152},
                _end_reasons,
            ),
            ihds.Check(
                "local COP identity cop_x=-1000*my/fz, cop_y=1000*mx/fz on fz>50 N (COP-2)",
                "< 1e-3 mm",
                f"{_grf_cop_formula_max_dev:.2e} mm",
                _grf_cop_formula_max_dev is not None and _grf_cop_formula_max_dev < 1e-3,
            ),
            ihds.Check.equal("documented NULL ForcePlate rows", 44, _grf_null_rows),
            ihds.Check.equal("documented unloaded (0,0) COP sentinel rows (COP-3)", 8306253, _grf_zero_cop_rows),
            ihds.Check.equal("documented loaded out-of-plate COP rows (fz>=50 N, COP-3)", 5770, _grf_oop_rows),
            ihds.Check.equal("documented (0,0,0) zero-sentinel marker frames", 179, _mkr_zero_frames),
        ]
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, attempts)
        + ihds.check_column_names(con, grf)
        + ihds.check_column_names(con, markers)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, _fp_trials, grf, KEY, label="grf")
        + ihds.check_keys(con, _mc_trials, markers, KEY, label="markers")
        + ihds.check_signals(
            con,
            _grf_series_view,
            key="series_key",
            time=TIME,
            sampling_rate=FP_SAMPLING_RATE_HZ,
            samples_per_key=48000,
            start_time=0.0,
            tolerance=2e-5,
            allow_nulls=True,
            label="grf (668 plate series @ 1,200 Hz)",
        )
        + ihds.check_signals(
            con,
            markers,
            key=KEY,
            time=TIME,
            sampling_rate=MC_SAMPLING_RATE_HZ,
            samples_per_key=4000,
            start_time=0.0,
            tolerance=1e-6,
            allow_nulls=True,
            label="markers (334 trials @ 100 Hz)",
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
    ATTEMPT_COLUMN_SPECS,
    COORDINATE_SYSTEM,
    DATASET,
    FP_SAMPLING_RATE_HZ,
    GRF_COLUMN_SPECS,
    GRF_RENAMES,
    KEY,
    MARKER_COLUMN_SPECS,
    MC_SAMPLING_RATE_HZ,
    REFERENCES,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    attempts,
    con,
    data_checks,
    grf,
    inv,
    inventory_checks,
    markers,
    out_dir,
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
        "ihds_balance notebooks/copeland26_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _att_cols = ihds.column_dictionary(con, attempts, ATTEMPT_COLUMN_SPECS)
    _grf_cols = ihds.column_dictionary(
        con, grf, GRF_COLUMN_SPECS, source_names={v: k for k, v in GRF_RENAMES.items()}
    )
    _mc_cols = ihds.column_dictionary(con, markers, MARKER_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "modality_table_split",
            "description": (
                "Integrated 1,200 Hz dual Bertec force-plate CSVs (668 files) into grf.parquet and "
                "100 Hz Qualisys optical motion-capture CSVs (334 files) into markers.parquet, along "
                "with 1,241 labeled OLST attempts in attempts.parquet (with derived stable_duration "
                "and has_positive_stable_interval flags: 1,089 positive stable intervals vs 152 "
                "without stability). Excluded proprietary OLST_QTM/ (6.01 GB .qtm) and "
                "Processed/Radar_RDMs/ (4.95 GB 2D radar imagery) from download."
            ),
        },
        {
            "kind": "column_renaming",
            "description": "Normalized ForcePlate, MOCAP, Demographics, and OLST_Attempts headers to unit-free lowercase snake_case; decoded Gender (1=M, 2=F) to 'M'/'F'.",
            "tables": {"grf": GRF_RENAMES},
        },
        {
            "kind": "missing_marker_alignment",
            "description": (
                "Aligned Raw/MOCAP/10/10_MNTRR_MC_V3_pos.csv (which omits Actuator_pos_X/Y/Z and has "
                "3 trailing empty columns) by column name, leaving actuator_x/y/z as NULL for 10_MNTRR_V3. "
                "Preserved source trial coverage asymmetry: 45_TRLGL_V2 has ForcePlate only, 35_MNTRL_V4 has MOCAP only."
            ),
        },
        {
            "kind": "excluded_files",
            "description": "Excluded PhysioNet license and checksum manifest from data tables (all 1,009 integrated files verified against pinned SHA256SUMS.txt).",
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
            "attempts": ihds.write_parquet(
                con, attempts, _sd / "attempts.parquet", order_by=[KEY, "attempt_number"], metadata=_metadata
            ),
            "grf": ihds.write_parquet(
                con, grf, _sd / "grf.parquet", order_by=[KEY, "plate", "sample"], metadata=_metadata
            ),
            "markers": ihds.write_parquet(
                con, markers, _sd / "markers.parquet", order_by=[KEY, "frame"], metadata=_metadata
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
            producer="ihds_balance notebooks/copeland26_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant demographics (32 healthy adults: 15 young <=32y, 17 older >=64y).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Trial index (335 unique OLST captures across MNTRL/MNTRR/TRLGL/TRLGR).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "attempts": {
                    "description": "Labeled One-Legged Stand Test attempt events (1,241 attempts: foot-lift, stable, break, touchdown, and stable_duration).",
                    "primary_key": ["attempt_id"],
                    "foreign_keys": [
                        {"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]},
                        {"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]},
                    ],
                    "columns": _att_cols,
                },
                "grf": {
                    "description": f"Dual Bertec force-plate forces (N), moments (N.m), COP (mm), and COP speed (mm/s) at {FP_SAMPLING_RATE_HZ} Hz across 334 trials (left + right plates).",
                    "primary_key": [KEY, "plate", "sample"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": FP_SAMPLING_RATE_HZ,
                    "columns": _grf_cols,
                },
                "markers": {
                    "description": f"Qualisys 3D optical motion capture (18 body markers + Actuator reference in mm) at {MC_SAMPLING_RATE_HZ} Hz across 334 trials.",
                    "primary_key": [KEY, "frame"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": MC_SAMPLING_RATE_HZ,
                    "columns": _mc_cols,
                },
                "sources": {
                    "description": "Inventory of all 1,009 PhysioNet metadata (7), ForcePlate (668), and MOCAP (334) files, verified against pinned SHA256SUMS.txt.",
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
        -- Stable OLST attempt durations (s) stratified by break-terminated vs right-censored (COP-1)
        SELECT s.age_group,
               t.protocol,
               a.stable_end_reason,
               count(*) AS attempts,
               round(median(a.stable_duration), 2) AS median_stable_duration_s
        FROM attempts AS a
        JOIN trials AS t USING (trial)
        JOIN subjects AS s ON s.subject = a.subject
        WHERE a.has_positive_stable_interval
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
