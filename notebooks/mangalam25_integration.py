import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="mangalam25 integration")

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
    import numpy as np
    import pyarrow as pa
    import pyarrow.csv as pcsv
    import pyarrow.parquet as pq
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `mangalam25` dataset

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping raw signal values, sampling rates and coordinate system unchanged. To make access
    uniform across SQL, Python, R and MATLAB, column names use unit-free lowercase `snake_case`,
    and every modification—along with source units, coordinate/axis conventions and original headers—
    is recorded in `metadata.json`. **Harmonization** is a later step.

    > Mangalam M, Barfi M, Deligiannis T, Schlattmann B (2025) A multimodal biomechanical and
    > eye-tracking dataset of suprapostural coordination in healthy young adults. *Scientific Data*,
    > 12:1234. <https://doi.org/10.1038/s41597-025-05642-0>
    >
    > Figshare dataset (CC-BY 4.0): <https://doi.org/10.6084/m9.figshare.28166939.v1>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/mangalam25_integration.py              # interactive
    uv run python notebooks/mangalam25_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/mangalam25_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/mangalam25_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Mangalam25/data` in the repository (a local link to the
    dataset collection), from `$IHDS_DATASETS/Mangalam25/data`, or from `--datasets`. Outputs go to
    `data/integrated/mangalam25/`, which git ignores, or to `<--out>/mangalam25/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Multimodal standing-balance and suprapostural coordination recordings from **48 healthy young
    adults** (`p01`–`p48`) performing 8 five-minute (`~300 s`) standing trials each (**384 trials
    total**) under a 2 × 2 design (2 repetitions per cell):

    - **Support surface:** `rigid` (`NB` = no balance board, standing on force plate) vs.
      `wobble_board` (`WB` = standing on a medio-lateral wobble/balance board).
    - **Suprapostural task:** `none` (`NT` = quiet standing without task) vs. `tmt` (`WT` = laser
      pointing Trail Making Test, scored in `TMTscores.csv`).
    - **Conditions:** `NBNT`, `WBNT`, `NBWT`, `WBWT` (`_01`, `_02`).
    - **Modalities integrated (6 core biomechanics/task zips; ~5.56 GB / 5.18 GiB Parquet total):**
      1. `cop.parquet` + `static_cop.parquet`: 1,000 Hz 3D center of pressure (`m`, 384 trials + 48 static).
      2. `grf.parquet` + `static_grf.parquet`: 1,000 Hz ground reaction forces (`N`) and moments (`N.m`, 384 trials + 48 static). **Source anomalies preserved verbatim and flagged (`MAN-1`, `MAN-2`):** `moment_x/y/z` in the Figshare deposit are exact copies of `force_x/y/z` (`qc_valid: false`); vertical force is not calibrated to body weight (`-mean(fz)/(mass*g)` median 1.651 [1.089–2.321] rigid, 1.702 wobble, 0.43–2.33 static); `p10_WBNT_01` has vertical load permuted into `fx` (`grf_qc = 'axis_permuted'`); `p38_WBNT_01`, `p11_WBWT_02`, and `p22_NBNT_01` contain unloaded stretches (`grf_qc = 'partial_unload'`); and static `p09` has an axis/offset defect (`static_grf_qc = 'axis_or_offset_defect'`).
      3. `com.parquet`: 100 Hz 3D total-body center of mass (`m`, 384 trials).
      4. `joint_angles.parquet`: 100 Hz 22 bilateral lower/upper-limb joint angles (`deg`, 383 trials; `p44_WBWT_02` absent in source).
      5. `pointer_projection.parquet`: 100 Hz 3D laser-pointer projection (`m`, 192 `WT` trials).
      6. `pointer_path.parquet`: 2D video pointer coordinates (`px`, 191 `WT` trials; `p02_NBWT_02` absent in source; stray 585 B `pointerPath/pointerProjection.mat` explicitly allowed and skipped).
    - **Excluded auxiliary archives (storage practicality, hashed in `sources.parquet` with `role='excluded'`):**
      `TMT.zip` (28.3 GB raw video, not downloaded), `eyeGaze.zip` (6.6 GB Parquet at 1,000 Hz;
      note this archive also contains 6 head-IMU channels `accelerometer_x/y/z` and `gyroscope_x/y/z`
      alongside gaze channels), `pupil.zip` (3.1 GB Parquet at 1,000 Hz), and `markerPosition.zip`
      (5.5 GB Parquet for 161 marker columns; full-body CoM and joint angles are already retained).
    """)
    return


@app.cell
def _():
    DATASET = "mangalam25"
    SOURCE_FOLDER = "Mangalam25"
    REFERENCES = {
        "data": "https://doi.org/10.6084/m9.figshare.28166939.v1",
        "article": "https://doi.org/10.1038/s41597-025-05642-0",
    }
    METADATA_FILES = ("participantCharacteristics.csv", "TMTscores.csv")
    DATA_PATTERNS = {
        "cop": r"CoP\.zip",
        "grf": r"groundReactionForce\.zip",
        "com": r"CoM\.zip",
        "joint_angles": r"jointAngle\.zip",
        "pointer_projection": r"pointerProjection\.zip",
        "pointer_path": r"pointerPath\.zip",
    }
    IGNORED_FILES = {
        "processBiomechanicsData.m": "Author MATLAB reference script shipped on Figshare",
        "eyeGaze.zip": "Excluded auxiliary 1,000 Hz eye-gaze + 6-channel head-IMU (accelerometer_x/y/z, gyroscope_x/y/z) archive (6.6 GB Parquet) for repository storage practicality",
        "pupil.zip": "Excluded auxiliary 1,000 Hz pupil archive (3.1 GB Parquet) for repository storage practicality",
        "markerPosition.zip": "Excluded auxiliary 161-column optical marker archive (5.5 GB Parquet; CoM and joint angles retained)",
    }
    EXPECTED_SHORT_COP = {
        "p11_WBWT_02": 202793,
        "p20_NBNT_02": 280650,
        "p22_NBNT_01": 299740,
        "p38_WBNT_01": 30000,
    }
    EXPECTED_SHORT_GRF = {
        "p20_NBNT_02": 280650,
    }
    EXPECTED_SHORT_COM = {
        "p03_NBWT_01": 29980,
        "p03_WBWT_02": 29806,
        "p07_NBNT_02": 29706,
        "p10_WBNT_01": 29999,
        "p14_NBWT_02": 29992,
        "p20_NBNT_02": 26569,
        "p23_WBNT_02": 29999,
        "p26_WBWT_02": 29998,
        "p30_WBNT_02": 29818,
        "p35_WBNT_01": 29914,
        "p40_WBNT_02": 29910,
        "p40_WBWT_01": 29870,
        "p40_WBWT_02": 29893,
        "p43_NBWT_01": 28489,
        "p44_WBWT_02": 29824,
        "p47_WBNT_01": 29995,
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"

    TRIAL_COND_RE = re.compile(r"^(p\d{2})_((NB|WB)(NT|WT))_(\d{2})_")
    STATIC_RE = re.compile(r"^(p\d{2})_.*Static\.txt$", re.IGNORECASE)

    COORDINATE_SYSTEM = {
        "convention": "Qualisys global laboratory coordinate frame (m), shared across CoP, CoM, and pointer_projection",
        "axes": {
            "x": "medio-lateral (+x right, verified from L.Shoulder 0.015 m vs R.Shoulder 0.386 m)",
            "y": "antero-posterior (+y anterior, verified from L.Heel 1.420 m vs L.Toe 1.622 m)",
            "z": "vertical (+z upward, verified from L.Heel 0.052 m vs L.Shoulder 1.342 m; force-plate surface at z ~ -0.004 m)",
        },
        "origin": "Laboratory global calibration origin on floor plane",
        "notes": (
            "CoP and GRF are sampled at 1,000 Hz (t0 = 0.001 s); CoM, joint angles, and pointer "
            "projection are at 100 Hz (t0 = 0.01 s). Source anomalies preserved verbatim: in "
            "groundReactionForce.zip, moment_x/y/z are identical copies of force_x/y/z (qc_valid=false); "
            "vertical force is not calibrated to body weight (-mean(fz)/(mass*g) median 1.651 [1.089-2.321] "
            "rigid, 1.702 wobble, 0.43-2.33 static, stable within subject); p10_WBNT_01 has vertical load "
            "permuted into fx (grf_qc='axis_permuted'); p38_WBNT_01, p11_WBWT_02, and p22_NBNT_01 have "
            "unloaded stretches (grf_qc='partial_unload'); static p09 has an axis/offset defect."
        ),
    }

    COP_RENAMES = {
        "time [s]": ("time", "s", None, "Elapsed time at 1,000 Hz."),
        "CoP_x [m]": ("cop_x", "m", "x", "Medio-lateral center of pressure position."),
        "CoP_y [m]": ("cop_y", "m", "y", "Antero-posterior center of pressure position."),
        "CoP_z [m]": ("cop_z", "m", "z", "Vertical center of pressure coordinate (force-plate plane)."),
    }
    GRF_RENAMES = {
        "time [s]": ("time", "s", None, "Elapsed time at 1,000 Hz."),
        "force_x [N]": ("fx", "N", "x", "Medio-lateral ground reaction force (permuted vertical load in p10_WBNT_01)."),
        "force_y [N]": ("fy", "N", "y", "Antero-posterior ground reaction force."),
        "force_z [N]": ("fz", "N", "z", "Vertical ground reaction force (negative downward; uncalibrated to body weight: -mean(fz)/(mass*g) median 1.651 rigid, 1.702 wobble; see trials.grf_qc)."),
        "moment_x [Nm]": ("mx", "N.m", "x", "Source moment_x column (source export anomaly: identical copy of force_x)."),
        "moment_y [Nm]": ("my", "N.m", "y", "Source moment_y column (source export anomaly: identical copy of force_y)."),
        "moment_z [Nm]": ("mz", "N.m", "z", "Source moment_z column (source export anomaly: identical copy of force_z)."),
    }
    COM_RENAMES = {
        "time [s]": ("time", "s", None, "Elapsed time at 100 Hz."),
        "CoM_x_Pos [m]": ("com_x", "m", "x", "Medio-lateral total-body center of mass position."),
        "CoM_y_Pos [m]": ("com_y", "m", "y", "Antero-posterior total-body center of mass position."),
        "CoM_z_Pos [m]": ("com_z", "m", "z", "Vertical total-body center of mass position."),
    }
    JOINT_ANGLE_RENAMES = {
        "time [s]": ("time", "s", None, "Elapsed time at 100 Hz."),
        "L.Ankle_x [deg]": ("l_ankle_x", "deg", "x", "Left ankle X angle."),
        "L.Ankle_y [deg]": ("l_ankle_y", "deg", "y", "Left ankle Y angle."),
        "L.Ankle_z [deg]": ("l_ankle_z", "deg", "z", "Left ankle Z angle."),
        "R.Ankle_x [deg]": ("r_ankle_x", "deg", "x", "Right ankle X angle."),
        "R.Ankle_y [deg]": ("r_ankle_y", "deg", "y", "Right ankle Y angle."),
        "R.Ankle_z [deg]": ("r_ankle_z", "deg", "z", "Right ankle Z angle."),
        "L.Knee_x [deg]": ("l_knee_x", "deg", "x", "Left knee X angle."),
        "L.Knee_y [deg]": ("l_knee_y", "deg", "y", "Left knee Y angle."),
        "L.Knee_z [deg]": ("l_knee_z", "deg", "z", "Left knee Z angle."),
        "R.Knee_x [deg]": ("r_knee_x", "deg", "x", "Right knee X angle."),
        "R.Knee_y [deg]": ("r_knee_y", "deg", "y", "Right knee Y angle."),
        "R.Knee_z [deg]": ("r_knee_z", "deg", "z", "Right knee Z angle."),
        "L.Hip_x [deg]": ("l_hip_x", "deg", "x", "Left hip X angle."),
        "L.Hip_y [deg]": ("l_hip_y", "deg", "y", "Left hip Y angle."),
        "L.Hip_z [deg]": ("l_hip_z", "deg", "z", "Left hip Z angle."),
        "R.Hip_x [deg]": ("r_hip_x", "deg", "x", "Right hip X angle."),
        "R.Hip_y [deg]": ("r_hip_y", "deg", "y", "Right hip Y angle."),
        "R.Hip_z [deg]": ("r_hip_z", "deg", "z", "Right hip Z angle."),
        "L.Shoulder_x [deg]": ("l_shoulder_x", "deg", "x", "Left shoulder X angle."),
        "R.Shoulder_x [deg]": ("r_shoulder_x", "deg", "x", "Right shoulder X angle."),
        "L.Elbow_x [deg]": ("l_elbow_x", "deg", "x", "Left elbow X angle."),
        "R.Elbow_x [deg]": ("r_elbow_x", "deg", "x", "Right elbow X angle."),
    }
    POINTER_PROJ_RENAMES = {
        "time [s]": ("time", "s", None, "Elapsed time at 100 Hz."),
        "pointer_x_Pos [m]": ("pointer_x", "m", "x", "3D laser pointer projection X position on screen."),
        "pointer_y_Pos [m]": ("pointer_y", "m", "y", "3D laser pointer projection Y position on screen."),
        "pointer_z_Pos [m]": ("pointer_z", "m", "z", "3D laser pointer projection Z position on screen."),
    }
    POINTER_PATH_RENAMES = {
        "frame": ("frame", "1", None, "Zero-based scene video frame index."),
        "pointer_x_Pos [px]": ("pointer_x", "1", "x", "2D laser pointer horizontal pixel position on TMT screen."),
        "pointer_y_Pos [px]": ("pointer_y", "1", "y", "2D laser pointer vertical pixel position on TMT screen."),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant identifier (p01..p48)."},
        "sex": {"description": "Self-reported sex ('female' or 'male')."},
        "age": {"description": "Participant age.", "unit": "a", "source_name": "age [years]"},
        "height": {"description": "Participant stature.", "unit": "cm", "source_name": "height [cm]"},
        "body_mass": {"description": "Participant body mass.", "unit": "kg", "source_name": "body mass [kg]"},
        "handedness": {"description": "Self-reported handedness ('right' or 'left').", "source_name": "self-reported handedness"},
        "n_trials": {"description": "Number of experimental trials (8 per participant).", "unit": "1"},
        "static_grf_n_loaded": {"description": "Number of static_grf samples with |fz| >= 50 N.", "unit": "1"},
        "static_grf_qc": {"description": "Static calibration GRF QC status ('ok' or 'axis_or_offset_defect' for p09 where |avg(fy)| > |avg(fz)|)."},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<condition>_<rep>, e.g., p01_NBNT_01)."},
        "subject": {"description": "Participant identifier (p01..p48)."},
        "condition": {"description": "Experimental condition code ('NBNT', 'WBNT', 'NBWT', 'WBWT')."},
        "surface": {"description": "Support surface ('rigid' for NB, 'wobble_board' for WB)."},
        "task": {"description": "Suprapostural task ('none' for NT, 'tmt' for WT)."},
        "repetition": {"description": "Repetition index within condition (1 or 2).", "unit": "1"},
        "trial_order": {"description": "Randomized presentation order within participant (1..8) from participantCharacteristics.csv.", "unit": "1"},
        "tmt_score": {"description": "Trail Making Test score from TMTscores.csv (NULL for NT trials).", "unit": "1"},
        "has_joint_angles": {"description": "Whether jointAngle.zip contains this trial (False only for p44_WBWT_02)."},
        "has_pointer_projection": {"description": "Whether pointerProjection.zip contains this trial (True for all 192 WT trials)."},
        "has_pointer_path": {"description": "Whether pointerPath.zip contains this trial (True for 191 WT trials; False for p02_NBWT_02)."},
        "n_samples_cop": {"description": "Number of 1,000 Hz samples in cop.parquet.", "unit": "1"},
        "n_samples_grf": {"description": "Number of 1,000 Hz samples in grf.parquet.", "unit": "1"},
        "n_samples_com": {"description": "Number of 100 Hz samples in com.parquet.", "unit": "1"},
        "n_samples_joint_angles": {"description": "Number of 100 Hz samples in joint_angles.parquet (NULL for p44_WBWT_02).", "unit": "1"},
        "n_missing_joint_angle_rows": {"description": "Number of rows in joint_angles.parquet with at least one NULL joint angle for this trial (NULL when has_joint_angles is False).", "unit": "1"},
        "n_missing_pointer_proj_rows": {"description": "Number of rows in pointer_projection.parquet with at least one NULL coordinate for this trial (NULL when has_pointer_projection is False).", "unit": "1"},
        "duration_cop": {"description": "COP recording duration (n_samples_cop / 1000.0; highlights truncated trials such as p38_WBNT_01 at 30.0 s).", "unit": "s"},
        "duration_com": {"description": "CoM recording duration (n_samples_com / 100.0; highlights short or CoP-mismatched trials such as p20_NBNT_02 at 265.69 s vs 280.65 s).", "unit": "s"},
        "grf_n_loaded": {"description": "Number of 1,000 Hz grf samples with |fz| >= 50 N (0 for axis-permuted p10_WBNT_01; partial for p11_WBWT_02, p22_NBNT_01, p38_WBNT_01).", "unit": "1"},
        "grf_last_loaded_s": {"description": "Timestamp of last grf sample with |fz| >= 50 N (NULL when grf_n_loaded == 0).", "unit": "s"},
        "grf_qc": {"description": "GRF trial QC status ('ok', 'axis_permuted', 'partial_unload', or 'unloaded')."},
        "qc_cop_valid": {"description": "True when trial COP signal is complete/valid for postural sway analysis (True for all 384 trials; independent of uncalibrated GRF defects)."},
        "qc_com_valid": {"description": "True when trial CoM trajectory is clock-aligned with COP (False for 6 trials with upstream leading/interior dropped CoM frames renumbered from 0.01 s: p03_NBWT_01, p14_NBWT_02, p40_WBNT_02, p40_WBWT_01, p40_WBWT_02, p44_WBWT_02)."},
        "qc_grf_valid": {"description": "True when grf_qc == 'ok' (False for axis-permuted p10_WBNT_01 and partially unloaded p11_WBWT_02, p22_NBNT_01, p38_WBNT_01)."},
        "qc_recommended_include": {"description": "True when grf_qc == 'ok' (false for axis-permuted p10_WBNT_01 and partially unloaded p11_WBWT_02, p22_NBNT_01, p38_WBNT_01); for COP/CoM-only harmonization use qc_cop_valid/qc_com_valid."},
        "qc_reasons": {"description": "Machine-readable QC tags (grf_axis_permuted, grf_partial_unload, short_cop, short_grf, short_com, com_clock_shifted_upstream, missing_joint_angles, missing_pointer_path)."},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Mangalam25/data/."},
        "role": {"description": "File role in integration ('metadata', modality name, or 'excluded' for hashed omitted archives)."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COM_RENAMES,
        COORDINATE_SYSTEM,
        COP_RENAMES,
        DATASET,
        DATA_PATTERNS,
        EXPECTED_SHORT_COM,
        EXPECTED_SHORT_COP,
        EXPECTED_SHORT_GRF,
        GRF_RENAMES,
        IGNORED_FILES,
        JOINT_ANGLE_RENAMES,
        KEY,
        METADATA_FILES,
        POINTER_PATH_RENAMES,
        POINTER_PROJ_RENAMES,
        REFERENCES,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        STATIC_RE,
        SUBJECT_COLUMN_SPECS,
        SUBJECT_KEY,
        TIME,
        TRIAL_COLUMN_SPECS,
        TRIAL_COND_RE,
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
        recursive=False,
    )
    inventory_checks = inv.checks() + [
        ihds.Check.equal("core biomechanics/task zip archives matched", 6, len(inv.data)),
    ]
    sources = ihds.source_manifest(con, inv)
    # MAN-4: also hash and inventory excluded auxiliary archives on disk with role='excluded'
    _excl_rows = []
    for _ef in sorted(inv.ignored):
        _ep = source_dir / _ef
        with _ep.open("rb") as _efh:
            _esha = hashlib.file_digest(_efh, "sha256").hexdigest()
        _excl_rows.append((_ef, "excluded", _ep.stat().st_size, _esha))
    if _excl_rows:
        con.executemany(f"INSERT INTO {sources} VALUES (?, ?, ?, ?)", _excl_rows)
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


@app.cell
def _():
    write_button = mo.ui.run_button(label="Stream & write Parquet files", kind="success")
    return (write_button,)


@app.cell(hide_code=True)
def _(write_button):
    mo.md(f"""
    ## 2. Stream zips to Parquet, validate, and write `metadata.json`

    Each zip archive is streamed trial-by-trial directly into a sorted Parquet v1 (`zstd`) file
    with `< 500 MB` peak RAM, followed by full DuckDB schema, key, and time-axis verification on
    the written Parquet files. In the editor, writing waits for: {write_button}
    """)
    return


@app.cell
def _(
    COM_RENAMES,
    COORDINATE_SYSTEM,
    COP_RENAMES,
    DATASET,
    EXPECTED_SHORT_COM,
    EXPECTED_SHORT_COP,
    EXPECTED_SHORT_GRF,
    GRF_RENAMES,
    JOINT_ANGLE_RENAMES,
    KEY,
    POINTER_PATH_RENAMES,
    POINTER_PROJ_RENAMES,
    REFERENCES,
    SOURCES_COLUMN_SPECS,
    STATIC_RE,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    TRIAL_COND_RE,
    con,
    inv,
    inventory_checks,
    out_dir,
    source_dir,
    sources,
    write_button,
    write_without_button,
):
    ihds.require(inventory_checks)
    mo.stop(
        mo.app_meta().mode == "edit" and not (write_button.value or write_without_button),
        mo.md(f"Inventory checks passed. Click **Stream & write Parquet files** to write to `{out_dir}`."),
    )

    _metadata = ihds.provenance(
        DATASET,
        "integration",
        "ihds_balance notebooks/mangalam25_integration.py",
        **REFERENCES,
    )
    _meta_bytes = {k.encode("utf-8"): v.encode("utf-8") for k, v in _metadata.items()}

    def _stream_zip_modality(
        zip_name: str,
        renames: dict[str, tuple[str, str, str | None, str]],
        key_col: str,
        out_path: Path,
        *,
        static_only: bool = False,
        int_cols: tuple[str, ...] = (),
        check_grf_qc: bool = False,
        allowed_extra_members: tuple[str, ...] = (),
    ) -> tuple[ihds.WrittenTable, dict[str, int], dict[str, dict[str, object]], list[str], int, int]:
        """Stream sorted CSV files inside a zip directly into Parquet v1 + zstd with content verification."""
        src_cols = list(renames.keys())
        dst_cols = [renames[c][0] for c in src_cols]
        col_types = {c: (pa.int64() if renames[c][0] in int_cols else pa.float64()) for c in src_cols}
        arrow_schema = pa.schema(
            [pa.field(key_col, pa.string())]
            + [pa.field(renames[c][0], col_types[c]) for c in src_cols],
            metadata=_meta_bytes,
        )
        read_opts = pcsv.ReadOptions()
        parse_opts = pcsv.ParseOptions(delimiter=",")
        conv_opts = pcsv.ConvertOptions(
            null_values=["", "NaN", "nan", "NULL"],
            column_types=col_types,
        )
        counts_by_key: dict[str, int] = {}
        null_rows_by_key: dict[str, int] = {}
        grf_qc_by_key: dict[str, dict[str, object]] = {}
        unexpected_members: list[str] = []
        allowed_extra = set(allowed_extra_members)
        expected_fps: dict[str, tuple[int, int]] = {}
        total_rows = 0
        grf_dup_files = 0
        grf_checked_files = 0
        partial = out_path.with_name(out_path.name + ".partial")

        try:
            with zipfile.ZipFile(source_dir / zip_name) as zf:
                entries: list[tuple[str, str]] = []
                for name in sorted(zf.namelist()):
                    if name.endswith("/"):
                        continue
                    base = name.split("/")[-1]
                    ms = STATIC_RE.match(base)
                    mt = TRIAL_COND_RE.match(base) if name.endswith(".txt") else None
                    if static_only:
                        if ms:
                            entries.append((ms.group(1), name))
                        elif mt is None and name not in allowed_extra:
                            unexpected_members.append(f"{zip_name}:{name}")
                    else:
                        if ms:
                            continue
                        if mt:
                            tid = f"{mt.group(1)}_{mt.group(2)}_{mt.group(5)}"
                            entries.append((tid, name))
                        elif name not in allowed_extra:
                            unexpected_members.append(f"{zip_name}:{name}")
                entries.sort(key=lambda x: x[0])

                with pq.ParquetWriter(
                    partial,
                    arrow_schema,
                    version="1.0",
                    compression="zstd",
                    use_dictionary=True,
                ) as writer:
                    for key_val, inner in entries:
                        raw = zf.read(inner)
                        tbl = pcsv.read_csv(
                            io.BytesIO(raw),
                            read_options=read_opts,
                            parse_options=parse_opts,
                            convert_options=conv_opts,
                        )
                        if tbl.column_names != src_cols:
                            raise ValueError(f"{zip_name}:{inner}: unexpected headers {tbl.column_names[:5]}")
                        n = tbl.num_rows
                        counts_by_key[key_val] = n
                        total_rows += n
                        any_null = np.zeros(n, dtype=bool)
                        for s_col in src_cols[1:]:
                            if tbl[s_col].null_count:
                                any_null |= tbl[s_col].is_null().to_numpy(zero_copy_only=False)
                        null_rows_by_key[key_val] = int(any_null.sum())
                        if check_grf_qc:
                            grf_checked_files += 1
                            t_arr = tbl["time [s]"].to_numpy(zero_copy_only=False)
                            fx = tbl["force_x [N]"].to_numpy(zero_copy_only=False)
                            fy = tbl["force_y [N]"].to_numpy(zero_copy_only=False)
                            fz = tbl["force_z [N]"].to_numpy(zero_copy_only=False)
                            mx = tbl["moment_x [Nm]"].to_numpy(zero_copy_only=False)
                            my = tbl["moment_y [Nm]"].to_numpy(zero_copy_only=False)
                            mz = tbl["moment_z [Nm]"].to_numpy(zero_copy_only=False)
                            if (
                                np.allclose(fx, mx, equal_nan=True)
                                and np.allclose(fy, my, equal_nan=True)
                                and np.allclose(fz, mz, equal_nan=True)
                            ):
                                grf_dup_files += 1
                            loaded_mask = np.abs(fz) >= 50.0
                            n_loaded = int(loaded_mask.sum())
                            last_loaded_s = float(t_arr[np.flatnonzero(loaded_mask)[-1]]) if n_loaded > 0 else None
                            m_fx = abs(float(np.nanmean(fx)))
                            m_fy = abs(float(np.nanmean(fy)))
                            m_fz = abs(float(np.nanmean(fz)))
                            if m_fx > m_fz or m_fy > m_fz:
                                qc_label = "axis_or_offset_defect" if static_only else "axis_permuted"
                            elif n_loaded == 0:
                                qc_label = "unloaded"
                            elif n_loaded < n:
                                qc_label = "partial_unload"
                            else:
                                qc_label = "ok"
                            grf_qc_by_key[key_val] = {
                                "n_loaded": n_loaded,
                                "last_loaded_s": last_loaded_s,
                                "qc": qc_label,
                            }
                        out_tbl = pa.table(
                            {
                                key_col: pa.array([key_val] * n, type=pa.string()),
                                **{dst: tbl[src] for src, dst in zip(src_cols, dst_cols, strict=True)},
                            },
                            schema=arrow_schema,
                        )
                        # MAN-01: bounded-memory exact per-trial keyed row fingerprint before writing
                        con.register("_stream_chunk", out_tbl)
                        try:
                            expected_fps[key_val] = ihds.fingerprint(con, "_stream_chunk")
                        finally:
                            con.unregister("_stream_chunk")
                        writer.write_table(out_tbl)
            os.replace(partial, out_path)
        finally:
            partial.unlink(missing_ok=True)

        pf = pq.ParquetFile(out_path)
        obs_rows = pf.metadata.num_rows
        obs_cols = pf.metadata.num_columns
        # MAN-01: exact keyed per-trial row-content fingerprint read-back (binds every row to key & channels)
        obs_fps = ihds.fingerprint_by_key(con, f"read_parquet({ihds.sql_literal(out_path)})", key_col)
        fp_diffs = [
            k for k in sorted(set(expected_fps) | set(obs_fps)) if expected_fps.get(k) != obs_fps.get(k)
        ]
        checks = ihds.require(
            [
                ihds.Check.equal(f"{out_path.name}: streamed row count", total_rows, obs_rows),
                ihds.Check.equal(f"{out_path.name}: column count", len(arrow_schema), obs_cols),
                ihds.Check.equal(
                    f"{out_path.name}: per-key row-content fingerprints match Parquet (MAN-01)",
                    [],
                    fp_diffs[:8],
                ),
            ]
        )
        return (
            ihds.WrittenTable(
                path=out_path,
                rows=obs_rows,
                columns=obs_cols,
                bytes=out_path.stat().st_size,
                row_groups=pf.metadata.num_row_groups,
                checks=checks,
            ),
            counts_by_key,
            null_rows_by_key,
            grf_qc_by_key,
            unexpected_members,
            grf_dup_files,
            grf_checked_files,
        )

    with ihds.ReleaseStaging(out_dir) as _staging:
        _sd = _staging.stage_dir
        # Stream core biomechanics and suprapostural pointer modalities into isolated staging dir
        w_cop, cop_counts, _, _, unexp_cop, _, _ = _stream_zip_modality("CoP.zip", COP_RENAMES, KEY, _sd / "cop.parquet")
        w_scop, scop_counts, _, _, unexp_scop, _, _ = _stream_zip_modality(
            "CoP.zip", COP_RENAMES, SUBJECT_KEY, _sd / "static_cop.parquet", static_only=True
        )
        w_grf, grf_counts, _, grf_qc_map, unexp_grf, grf_dup_n, grf_chk_n = _stream_zip_modality(
            "groundReactionForce.zip", GRF_RENAMES, KEY, _sd / "grf.parquet", check_grf_qc=True
        )
        w_sgrf, sgrf_counts, _, sgrf_qc_map, unexp_sgrf, sgrf_dup_n, sgrf_chk_n = _stream_zip_modality(
            "groundReactionForce.zip", GRF_RENAMES, SUBJECT_KEY, _sd / "static_grf.parquet", static_only=True, check_grf_qc=True
        )
        w_com, com_counts, _, _, unexp_com, _, _ = _stream_zip_modality("CoM.zip", COM_RENAMES, KEY, _sd / "com.parquet")
        w_ja, ja_counts, ja_null_rows, _, unexp_ja, _, _ = _stream_zip_modality("jointAngle.zip", JOINT_ANGLE_RENAMES, KEY, _sd / "joint_angles.parquet")
        w_pp, pp_counts, pp_null_rows, _, unexp_pp, _, _ = _stream_zip_modality("pointerProjection.zip", POINTER_PROJ_RENAMES, KEY, _sd / "pointer_projection.parquet")
        w_pth, pth_counts, _, _, unexp_pth, _, _ = _stream_zip_modality(
            "pointerPath.zip",
            POINTER_PATH_RENAMES,
            KEY,
            _sd / "pointer_path.parquet",
            int_cols=("frame",),
            allowed_extra_members=("pointerPath/pointerProjection.mat",),
        )
        _all_unexpected_members = sorted(
            set(unexp_cop + unexp_scop + unexp_grf + unexp_sgrf + unexp_com + unexp_ja + unexp_pp + unexp_pth)
        )

        # D-3: Detect short-CoM trials whose upstream time column was renumbered from 0.01 s
        # after leading or interior missing frames were deleted (causing COP-COM clock shift).
        _com_shifted_trials: set[str] = set()
        _short_com_tids = sorted(t for t, n in com_counts.items() if n < 30000)
        if _short_com_tids:
            _ja_val_cols = [dst for src, (dst, _, _, _) in JOINT_ANGLE_RENAMES.items() if dst != "time"]
            _ja_any_null = " OR ".join(f"{c} IS NULL" for c in _ja_val_cols)
            for _stid in _short_com_tids:
                _cop_y = con.sql(
                    f"SELECT cop_y FROM read_parquet({ihds.sql_literal(_sd / 'cop.parquet')}) "
                    f"WHERE trial = {ihds.sql_literal(_stid)} ORDER BY time"
                ).fetchnumpy()["cop_y"][9::10]
                _com_y = con.sql(
                    f"SELECT com_y FROM read_parquet({ihds.sql_literal(_sd / 'com.parquet')}) "
                    f"WHERE trial = {ihds.sql_literal(_stid)} ORDER BY time"
                ).fetchnumpy()["com_y"]
                _n_ov = min(len(_cop_y), len(_com_y))
                _best_lag_s = 0.0
                if _n_ov >= 1000:
                    _x = _cop_y[:_n_ov] - float(np.mean(_cop_y[:_n_ov]))
                    _y = _com_y[:_n_ov] - float(np.mean(_com_y[:_n_ov]))
                    _sx, _sy = float(np.std(_x)), float(np.std(_y))
                    if _sx > 0.0 and _sy > 0.0:
                        _best_r = float(np.mean(_x * _y) / (_sx * _sy))
                        _best_lag = 0
                        for _lag in range(-250, 251):
                            if _lag > 0:
                                _a, _b = _x[_lag:], _y[:-_lag]
                            elif _lag < 0:
                                _a, _b = _x[:_lag], _y[-_lag:]
                            else:
                                continue
                            _sa, _sb = float(np.std(_a)), float(np.std(_b))
                            if _sa > 0.0 and _sb > 0.0:
                                _r = float(np.mean(_a * _b) / (_sa * _sb))
                                if _r > _best_r:
                                    _best_r = _r
                                    _best_lag = _lag
                        _best_lag_s = _best_lag / 100.0
                _min_ja_null_t = con.sql(
                    f"SELECT min(time) FROM read_parquet({ihds.sql_literal(_sd / 'joint_angles.parquet')}) "
                    f"WHERE trial = {ihds.sql_literal(_stid)} AND ({_ja_any_null})"
                ).fetchall()[0][0]
                _n_miss_com = 30000 - com_counts[_stid]
                _dur_com = com_counts[_stid] / 100.0
                if abs(_best_lag_s) >= 0.10 or (
                    _min_ja_null_t is not None and float(_min_ja_null_t) < _dur_com - 1.0 and _n_miss_com >= 5
                ):
                    _com_shifted_trials.add(_stid)

        # Parse participantCharacteristics.csv and TMTscores.csv into subjects & trials
        _tmt_scores: dict[str, int] = {}
        with (source_dir / "TMTscores.csv").open("r", encoding="utf-8-sig", newline="") as _fh:
            for _row in csv.DictReader(_fh):
                _p = _row["participant"].strip()
                for _cond in ("NBWT_01", "NBWT_02", "WBWT_01", "WBWT_02"):
                    _v = _row[_cond].strip()
                    if _v:
                        _tmt_scores[f"{_p}_{_cond}"] = int(_v)

        _subj_rows: list[dict[str, object]] = []
        _trial_rows: list[dict[str, object]] = []
        with (source_dir / "participantCharacteristics.csv").open("r", encoding="utf-8-sig", newline="") as _fh:
            _reader = csv.DictReader(_fh)
            for _row in _reader:
                _clean_row = {k.strip(): v.strip() for k, v in _row.items()}
                _p = _clean_row["participant"]
                _sq = sgrf_qc_map[_p]
                _subj_rows.append(
                    {
                        "subject": _p,
                        "sex": _clean_row["sex"].lower(),
                        "age": float(_clean_row["age [years]"]),
                        "height": float(_clean_row["height [cm]"]),
                        "body_mass": float(_clean_row["body mass [kg]"]),
                        "handedness": _clean_row["self-reported handedness"].lower(),
                        "n_trials": 8,
                        "static_grf_n_loaded": int(_sq["n_loaded"]),
                        "static_grf_qc": str(_sq["qc"]),
                    }
                )
                for _ord in range(1, 9):
                    _code = _clean_row[f"trial {_ord}"]
                    _cond, _rep_s = _code.split("_")
                    _tid = f"{_p}_{_code}"
                    _ncop = cop_counts[_tid]
                    _ngrf = grf_counts[_tid]
                    _ncom = com_counts[_tid]
                    _gq = grf_qc_map[_tid]
                    _gqc = str(_gq["qc"])
                    _reasons: list[str] = []
                    if _gqc != "ok":
                        _reasons.append(f"grf_{_gqc}")
                    if _ncop != 300000:
                        _reasons.append("short_cop")
                    if _ngrf != 300000:
                        _reasons.append("short_grf")
                    if _ncom != 30000:
                        _reasons.append("short_com")
                    _com_shifted = _tid in _com_shifted_trials
                    if _com_shifted:
                        _reasons.append("com_clock_shifted_upstream")
                    if _tid not in ja_counts:
                        _reasons.append("missing_joint_angles")
                    if _cond.endswith("WT") and _tid not in pth_counts:
                        _reasons.append("missing_pointer_path")
                    _trial_rows.append(
                        {
                            "trial": _tid,
                            "subject": _p,
                            "condition": _cond,
                            "surface": "rigid" if _cond.startswith("NB") else "wobble_board",
                            "task": "none" if _cond.endswith("NT") else "tmt",
                            "repetition": int(_rep_s),
                            "trial_order": _ord,
                            "tmt_score": _tmt_scores.get(_tid),
                            "has_joint_angles": _tid in ja_counts,
                            "has_pointer_projection": _tid in pp_counts,
                            "has_pointer_path": _tid in pth_counts,
                            "n_samples_cop": _ncop,
                            "n_samples_grf": _ngrf,
                            "n_samples_com": _ncom,
                            "n_samples_joint_angles": ja_counts.get(_tid),
                            "n_missing_joint_angle_rows": ja_null_rows.get(_tid),
                            "n_missing_pointer_proj_rows": pp_null_rows.get(_tid),
                            "duration_cop": _ncop / 1000.0,
                            "duration_com": _ncom / 100.0,
                            "grf_n_loaded": int(_gq["n_loaded"]),
                            "grf_last_loaded_s": _gq["last_loaded_s"],
                            "grf_qc": _gqc,
                            "qc_cop_valid": True,
                            "qc_com_valid": not _com_shifted,
                            "qc_grf_valid": _gqc == "ok",
                            "qc_recommended_include": _gqc == "ok",
                            "qc_reasons": _reasons,
                        }
                    )

        _subj_arrow = pa.table(
            {
                "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
                "sex": pa.array([r["sex"] for r in _subj_rows], type=pa.string()),
                "age": pa.array([r["age"] for r in _subj_rows], type=pa.float64()),
                "height": pa.array([r["height"] for r in _subj_rows], type=pa.float64()),
                "body_mass": pa.array([r["body_mass"] for r in _subj_rows], type=pa.float64()),
                "handedness": pa.array([r["handedness"] for r in _subj_rows], type=pa.string()),
                "n_trials": pa.array([r["n_trials"] for r in _subj_rows], type=pa.int64()),
                "static_grf_n_loaded": pa.array([r["static_grf_n_loaded"] for r in _subj_rows], type=pa.int64()),
                "static_grf_qc": pa.array([r["static_grf_qc"] for r in _subj_rows], type=pa.string()),
            }
        )
        con.register("_subj_arrow", _subj_arrow)
        con.execute("CREATE OR REPLACE TABLE subjects AS SELECT * FROM _subj_arrow ORDER BY subject")
        con.unregister("_subj_arrow")
        subjects = "subjects"

        _trial_arrow = pa.table(
            {
                "trial": pa.array([r["trial"] for r in _trial_rows], type=pa.string()),
                "subject": pa.array([r["subject"] for r in _trial_rows], type=pa.string()),
                "condition": pa.array([r["condition"] for r in _trial_rows], type=pa.string()),
                "surface": pa.array([r["surface"] for r in _trial_rows], type=pa.string()),
                "task": pa.array([r["task"] for r in _trial_rows], type=pa.string()),
                "repetition": pa.array([r["repetition"] for r in _trial_rows], type=pa.int64()),
                "trial_order": pa.array([r["trial_order"] for r in _trial_rows], type=pa.int64()),
                "tmt_score": pa.array([r["tmt_score"] for r in _trial_rows], type=pa.int64()),
                "has_joint_angles": pa.array([r["has_joint_angles"] for r in _trial_rows], type=pa.bool_()),
                "has_pointer_projection": pa.array([r["has_pointer_projection"] for r in _trial_rows], type=pa.bool_()),
                "has_pointer_path": pa.array([r["has_pointer_path"] for r in _trial_rows], type=pa.bool_()),
                "n_samples_cop": pa.array([r["n_samples_cop"] for r in _trial_rows], type=pa.int64()),
                "n_samples_grf": pa.array([r["n_samples_grf"] for r in _trial_rows], type=pa.int64()),
                "n_samples_com": pa.array([r["n_samples_com"] for r in _trial_rows], type=pa.int64()),
                "n_samples_joint_angles": pa.array([r["n_samples_joint_angles"] for r in _trial_rows], type=pa.int64()),
                "n_missing_joint_angle_rows": pa.array([r["n_missing_joint_angle_rows"] for r in _trial_rows], type=pa.int64()),
                "n_missing_pointer_proj_rows": pa.array([r["n_missing_pointer_proj_rows"] for r in _trial_rows], type=pa.int64()),
                "duration_cop": pa.array([r["duration_cop"] for r in _trial_rows], type=pa.float64()),
                "duration_com": pa.array([r["duration_com"] for r in _trial_rows], type=pa.float64()),
                "grf_n_loaded": pa.array([r["grf_n_loaded"] for r in _trial_rows], type=pa.int64()),
                "grf_last_loaded_s": pa.array([r["grf_last_loaded_s"] for r in _trial_rows], type=pa.float64()),
                "grf_qc": pa.array([r["grf_qc"] for r in _trial_rows], type=pa.string()),
                "qc_cop_valid": pa.array([r["qc_cop_valid"] for r in _trial_rows], type=pa.bool_()),
                "qc_com_valid": pa.array([r["qc_com_valid"] for r in _trial_rows], type=pa.bool_()),
                "qc_grf_valid": pa.array([r["qc_grf_valid"] for r in _trial_rows], type=pa.bool_()),
                "qc_recommended_include": pa.array([r["qc_recommended_include"] for r in _trial_rows], type=pa.bool_()),
                "qc_reasons": pa.array([r["qc_reasons"] for r in _trial_rows], type=pa.list_(pa.string())),
            }
        )
        con.register("_trial_arrow", _trial_arrow)
        con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY subject, condition, repetition")
        con.unregister("_trial_arrow")
        trials = "trials"

        w_subjects = ihds.write_parquet(con, subjects, _sd / "subjects.parquet", order_by=[SUBJECT_KEY], metadata=_metadata)
        w_trials = ihds.write_parquet(con, trials, _sd / "trials.parquet", order_by=[SUBJECT_KEY, "condition", "repetition"], metadata=_metadata)
        w_sources = ihds.write_parquet(con, sources, _sd / "sources.parquet", order_by=["role", "file"], metadata=_metadata)

        _pq_tables = {
            "cop": _sd / "cop.parquet",
            "static_cop": _sd / "static_cop.parquet",
            "grf": _sd / "grf.parquet",
            "static_grf": _sd / "static_grf.parquet",
            "com": _sd / "com.parquet",
            "joint_angles": _sd / "joint_angles.parquet",
            "pointer_projection": _sd / "pointer_projection.parquet",
            "pointer_path": _sd / "pointer_path.parquet",
        }
        for _tname, _tpath in _pq_tables.items():
            con.execute(f"CREATE OR REPLACE VIEW {_tname} AS SELECT * FROM read_parquet({ihds.sql_literal(_tpath)})")

        _expected_subjs = [f"p{i:02d}" for i in range(1, 49)]
        _expected_trials = [
            f"{p}_{cond}_{rep:02d}"
            for p in _expected_subjs
            for cond in ("NBNT", "WBNT", "NBWT", "WBWT")
            for rep in (1, 2)
        ]
        _expected_wt_trials = [t for t in _expected_trials if "WT_" in t]
        _obs_short_cop = {k: v for k, v in cop_counts.items() if v != 300000}
        _obs_short_grf = {k: v for k, v in grf_counts.items() if v != 300000}
        _obs_short_com = {k: v for k, v in com_counts.items() if v != 30000}
        _bad_grf_trials = sorted(str(r["trial"]) for r in _trial_rows if r["grf_qc"] != "ok")
        _bad_sgrf_subjs = sorted(str(r["subject"]) for r in _subj_rows if r["static_grf_qc"] != "ok")

        _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
        _ja_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE has_joint_angles)"
        _pp_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE has_pointer_projection)"
        _pth_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE has_pointer_path)"

        data_checks = (
            [
                ihds.Check.equal("MAN-3: no unexpected ZIP members silently skipped", [], _all_unexpected_members),
                ihds.check_expected_set("MAN-3: CoP trial member set", _expected_trials, cop_counts.keys()),
                ihds.check_expected_set("MAN-3: static CoP subject member set", _expected_subjs, scop_counts.keys()),
                ihds.check_expected_set("MAN-3: GRF trial member set", _expected_trials, grf_counts.keys()),
                ihds.check_expected_set("MAN-3: static GRF subject member set", _expected_subjs, sgrf_counts.keys()),
                ihds.check_expected_set("MAN-3: CoM trial member set", _expected_trials, com_counts.keys()),
                ihds.check_expected_set("MAN-3: joint angles member set", _expected_trials, ja_counts.keys(), allow_missing=("p44_WBWT_02",)),
                ihds.check_expected_set("MAN-3: pointer projection WT member set", _expected_wt_trials, pp_counts.keys()),
                ihds.check_expected_set("MAN-3: pointer path WT member set", _expected_wt_trials, pth_counts.keys(), allow_missing=("p02_NBWT_02",)),
                ihds.Check.equal("MAN-3: short CoP series match documented table", EXPECTED_SHORT_COP, _obs_short_cop),
                ihds.Check.equal("MAN-3: short GRF series match documented table", EXPECTED_SHORT_GRF, _obs_short_grf),
                ihds.Check.equal("MAN-3: short CoM series match documented table", EXPECTED_SHORT_COM, _obs_short_com),
                ihds.Check.equal(
                    "MAN-1: GRF QC non-ok trial set",
                    ["p10_WBNT_01", "p11_WBWT_02", "p22_NBNT_01", "p38_WBNT_01"],
                    _bad_grf_trials,
                ),
                ihds.Check.equal(
                    "MAN-4: upstream shifted CoM clock trial set",
                    ["p03_NBWT_01", "p14_NBWT_02", "p40_WBNT_02", "p40_WBWT_01", "p40_WBWT_02", "p44_WBWT_02"],
                    sorted(_com_shifted_trials),
                ),
                ihds.Check.equal("MAN-1: static GRF QC non-ok subject set", ["p09"], _bad_sgrf_subjs),
                ihds.Check.equal(f"GRF trials with moment==force source bug ({grf_dup_n}/{grf_chk_n})", grf_chk_n, grf_dup_n),
                ihds.Check.equal(f"Static GRF files with moment==force source bug ({sgrf_dup_n}/{sgrf_chk_n})", sgrf_chk_n, sgrf_dup_n),
            ]
            + ihds.check_column_names(con, subjects)
            + ihds.check_column_names(con, trials)
            + ihds.check_column_names(con, sources)
            + [c for _tn in _pq_tables for c in ihds.check_column_names(con, _tn)]
            + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
            + ihds.check_keys(con, trials, "cop", KEY, label="cop")
            + ihds.check_keys(con, subjects, "static_cop", SUBJECT_KEY, label="static_cop")
            + ihds.check_keys(con, trials, "grf", KEY, label="grf")
            + ihds.check_keys(con, subjects, "static_grf", SUBJECT_KEY, label="static_grf")
            + ihds.check_keys(con, trials, "com", KEY, label="com")
            + ihds.check_keys(con, _ja_trials, "joint_angles", KEY, label="joint_angles")
            + ihds.check_keys(con, _pp_trials, "pointer_projection", KEY, label="pointer_projection")
            + ihds.check_keys(con, _pth_trials, "pointer_path", KEY, label="pointer_path")
            + ihds.check_signals(con, "cop", key=KEY, time=TIME, sampling_rate=1000, start_time=0.001, tolerance=1e-6, allow_nulls=True, label="cop")
            + ihds.check_signals(con, "static_cop", key=SUBJECT_KEY, time=TIME, sampling_rate=1000, start_time=0.001, tolerance=1e-6, allow_nulls=True, label="static_cop")
            + ihds.check_signals(con, "grf", key=KEY, time=TIME, sampling_rate=1000, start_time=0.001, tolerance=1e-6, allow_nulls=True, label="grf")
            + ihds.check_signals(con, "static_grf", key=SUBJECT_KEY, time=TIME, sampling_rate=1000, start_time=0.001, tolerance=1e-6, allow_nulls=True, label="static_grf")
            + ihds.check_signals(con, "com", key=KEY, time=TIME, sampling_rate=100, start_time=0.01, tolerance=1e-6, allow_nulls=True, label="com")
            + ihds.check_signals(con, "joint_angles", key=KEY, time=TIME, sampling_rate=100, start_time=0.01, tolerance=1e-6, allow_nulls=True, label="joint_angles")
            + ihds.check_signals(con, "pointer_projection", key=KEY, time=TIME, sampling_rate=100, start_time=0.01, tolerance=1e-6, allow_nulls=True, label="pointer_projection")
            + [
                ihds.Check.equal(
                    "pointer_path: no NaN or infinite pixel coordinates",
                    0,
                    con.sql(
                        "SELECT count(*) FROM pointer_path WHERE (pointer_x IS NOT NULL AND NOT isfinite(pointer_x)) "
                        "OR (pointer_y IS NOT NULL AND NOT isfinite(pointer_y)) OR frame IS NULL OR frame < 0"
                    ).fetchall()[0][0],
                ),
            ]
        )
        ihds.require(data_checks)

        def _specs_from_renames(
            key_col: str,
            key_desc: str,
            renames: dict[str, tuple[str, str, str | None, str]],
            *,
            invalid_cols: dict[str, str] | None = None,
        ) -> dict[str, dict[str, object]]:
            specs: dict[str, dict[str, object]] = {key_col: {"description": key_desc}}
            invalid_cols = invalid_cols or {}
            for src, (dst, unit, axis, desc) in renames.items():
                entry: dict[str, object] = {"description": desc, "unit": unit, "source_name": src}
                if axis is not None:
                    entry["axis"] = axis
                if dst in invalid_cols:
                    entry["qc_valid"] = False
                    entry["qc_note"] = invalid_cols[dst]
                specs[dst] = entry
            return specs

        _invalid_moments = {
            "mx": "Source export anomaly in groundReactionForce.zip: exact copy of fx across all rows.",
            "my": "Source export anomaly in groundReactionForce.zip: exact copy of fy across all rows.",
            "mz": "Source export anomaly in groundReactionForce.zip: exact copy of fz across all rows.",
        }

        written = {
            "subjects": w_subjects,
            "trials": w_trials,
            "cop": w_cop,
            "static_cop": w_scop,
            "grf": w_grf,
            "static_grf": w_sgrf,
            "com": w_com,
            "joint_angles": w_ja,
            "pointer_projection": w_pp,
            "pointer_path": w_pth,
            "sources": w_sources,
        }

        modifications = [
            {
                "kind": "modality_table_split",
                "description": (
                    "Integrated the 6 core biomechanics and suprapostural pointer Figshare zip archives into "
                    "separate Parquet tables by modality and sampling rate (cop, static_cop, grf, static_grf, "
                    "com, joint_angles, pointer_projection, pointer_path)."
                ),
            },
            {
                "kind": "column_renaming",
                "description": "Normalized all headers across all integrated modalities to unit-free lowercase snake_case, recording exact original headers in source_name.",
            },
            {
                "kind": "preserved_source_anomalies",
                "description": (
                    f"Preserved verbatim: (1) in groundReactionForce.zip, moment_x/y/z are identical copies of "
                    f"force_x/y/z in all {grf_dup_n}/{grf_chk_n} trial files and {sgrf_dup_n}/{sgrf_chk_n} static files "
                    "(marked qc_valid=false in metadata.json); (2) vertical force is uncalibrated to body weight "
                    "(-mean(fz)/(mass*g) median 1.651 [1.089-2.321] rigid, 1.702 wobble, 0.43-2.33 static); "
                    "(3) per-trial GRF defects flagged in trials.grf_qc: p10_WBNT_01 (axis_permuted: vertical load in fx), "
                    "p11_WBWT_02 / p22_NBNT_01 / p38_WBNT_01 (partial_unload), and static p09 (axis_or_offset_defect); "
                    "(4) missing source files: p44_WBWT_02 in jointAngle.zip and p02_NBWT_02 in pointerPath.zip; "
                    "(5) short series asserted via exact expected-length checks (4 CoP, 1 GRF, 16 CoM) and 6 trials "
                    "whose upstream CoM time column was renumbered from 0.01 s after leading/interior dropped frames "
                    "(p03_NBWT_01, p14_NBWT_02, p40_WBNT_02, p40_WBWT_01, p40_WBWT_02, p44_WBWT_02) flagged "
                    "qc_com_valid=False with qc_reasons=['com_clock_shifted_upstream']; "
                    "(6) stray 585-byte binary file pointerPath/pointerProjection.mat inside pointerPath.zip skipped."
                ),
            },
            {
                "kind": "approved_modality_exceptions",
                "description": (
                    "Excluded heavy auxiliary archives for repository storage practicality (28.3 GB TMT.zip raw "
                    "video, 6.6 GB eyeGaze.zip [note: includes 6 head-IMU accelerometer/gyroscope channels alongside "
                    "gaze], 3.1 GB pupil.zip, 5.5 GB markerPosition.zip) and processBiomechanicsData.m. All local "
                    "excluded archives are hashed in sources.parquet with role='excluded'."
                ),
                "files": dict(inv.ignored),
            },
        ]

        ihds.write_manifest(
            _sd,
            written,
            dataset=DATASET,
            stage="integration",
            producer="ihds_balance notebooks/mangalam25_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant demographics (48 healthy young adults, p01..p48).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS),
                },
                "trials": {
                    "description": "Trial index (384 trials across 2 surface x 2 task conditions) with presentation order, TMT scores, modality availability, sample counts, and durations.",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS),
                },
                "cop": {
                    "description": "Center of pressure (m) at 1,000 Hz across all 384 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": 1000,
                    "columns": ihds.column_dictionary(con, "cop", _specs_from_renames(KEY, "Trial identifier.", COP_RENAMES)),
                },
                "static_cop": {
                    "description": "Static calibration center of pressure (m) at 1,000 Hz across all 48 participants.",
                    "primary_key": [SUBJECT_KEY, TIME],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "sampling_rate_hz": 1000,
                    "columns": ihds.column_dictionary(con, "static_cop", _specs_from_renames(SUBJECT_KEY, "Participant identifier.", COP_RENAMES)),
                },
                "grf": {
                    "description": "Ground reaction forces (N) and moments (N.m; mx/my/mz marked qc_valid=false due to source moment==force bug) at 1,000 Hz across all 384 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": 1000,
                    "columns": ihds.column_dictionary(
                        con, "grf", _specs_from_renames(KEY, "Trial identifier.", GRF_RENAMES, invalid_cols=_invalid_moments)
                    ),
                },
                "static_grf": {
                    "description": "Static calibration ground reaction forces/moments (mx/my/mz marked qc_valid=false due to source moment==force bug) at 1,000 Hz across all 48 participants.",
                    "primary_key": [SUBJECT_KEY, TIME],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "sampling_rate_hz": 1000,
                    "columns": ihds.column_dictionary(
                        con, "static_grf", _specs_from_renames(SUBJECT_KEY, "Participant identifier.", GRF_RENAMES, invalid_cols=_invalid_moments)
                    ),
                },
                "com": {
                    "description": "Total-body 3D center of mass (m) at 100 Hz across all 384 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": 100,
                    "columns": ihds.column_dictionary(con, "com", _specs_from_renames(KEY, "Trial identifier.", COM_RENAMES)),
                },
                "joint_angles": {
                    "description": "22 bilateral joint angles (deg) at 100 Hz across 383 trials (p44_WBWT_02 absent in source).",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": 100,
                    "columns": ihds.column_dictionary(con, "joint_angles", _specs_from_renames(KEY, "Trial identifier.", JOINT_ANGLE_RENAMES)),
                },
                "pointer_projection": {
                    "description": "3D laser-pointer screen projection (m) at 100 Hz across all 192 TMT trials (NBWT, WBWT).",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": 100,
                    "columns": ihds.column_dictionary(con, "pointer_projection", _specs_from_renames(KEY, "Trial identifier.", POINTER_PROJ_RENAMES)),
                },
                "pointer_path": {
                    "description": "2D video-tracked laser pointer coordinates (px) across 191 TMT trials (p02_NBWT_02 absent in source).",
                    "primary_key": [KEY, "frame"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": ihds.column_dictionary(con, "pointer_path", _specs_from_renames(KEY, "Trial identifier.", POINTER_PATH_RENAMES)),
                },
                "sources": {
                    "description": "Inventory of the 6 integrated Figshare biomechanics/pointer zip archives and 2 metadata CSVs with byte size and SHA-256 digest.",
                    "primary_key": ["file"],
                    "columns": ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS),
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
            mo.ui.table(ihds.checks_table(data_checks + release_checks), selection=None),
        ]
    )
    return data_checks, manifest, modifications, release_checks, written


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Using the integrated tables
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
        -- Mean CoM sway SD (mm) by support surface and suprapostural task
        SELECT t.surface,
               t.task,
               count(*) AS trials,
               round(avg(s.sd_ml_mm), 2) AS mean_com_sd_ml_mm,
               round(avg(s.sd_ap_mm), 2) AS mean_com_sd_ap_mm
        FROM trials AS t
        JOIN (
            SELECT trial,
                   stddev_samp(com_x) * 1000.0 AS sd_ml_mm,
                   stddev_samp(com_y) * 1000.0 AS sd_ap_mm
            FROM com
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
