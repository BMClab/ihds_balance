import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="wang20 integration")

with app.setup:
    import hashlib
    import os
    from pathlib import Path

    import duckdb
    import marimo as mo
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `wang20` dataset

    **Integration** gathers the metadata and all data files of one dataset into typed, validated
    Parquet tables while keeping raw signal values, sampling rate and coordinate systems unchanged.
    To make access uniform across SQL, Python, R and MATLAB, column names are normalized to
    unit-free lowercase `snake_case`, and every modification—along with source units,
    coordinate/axis conventions and original column names—is recorded in `metadata.json`.
    **Harmonization** (common names, units, coordinate system, rounding and sampling across
    datasets) is a later step.

    > Wang H, van den Bogert A (2020) *Standing Balance Experiment with Long Duration Random Pulses
    > Perturbation (Version 1.0).* Zenodo. <https://doi.org/10.5281/zenodo.3819630>
    > Article: Wang H, van den Bogert AJ (2020) *Identification of the human postural control
    > system through stochastic trajectory optimization.* Journal of Neuroscience Methods,
    > 334:108580. <https://doi.org/10.1016/j.jneumeth.2020.108580>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/wang20_integration.py              # interactive
    uv run python notebooks/wang20_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/wang20_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/wang20_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Wang20/data/Processed_Data` in the repository (a local link
    to the dataset collection), from `$IHDS_DATASETS/Wang20/data/Processed_Data`, or from
    `--datasets`. Outputs go to `data/integrated/wang20/`, which git ignores, or to
    `<--out>/wang20/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Long-duration quiet and perturbed bipedal standing balance recordings collected at the Human
    Motion and Control Lab (Cleveland State University) on a 4-DOF Motek V-Gait instrumented
    treadmill with a 10-camera Motion Analysis Osprey optical motion-capture system (Cortex +
    D-Flow, **100 Hz**).

    Eight healthy adults were recorded overall, but participants 1 and 2 were excluded upstream as
    pilot subjects due to protocol deviations (different stance width / instruction protocol;
    `Standing_Balance_Experiment.pdf`, p. 34). The authors' processing pipeline
    (`code/Data_Processing_Main.m`, `subj = 3:8`) and the published `Processed_Data` archive
    therefore contain **6 final-protocol male participants (`Subj03`–`Subj08`, aged 18–35 years)**,
    each completing 4 five-minute trials (`Q1`, `P1`, `P2`, `Q2`, ~310 s each).

    Under the `ihds_balance` scope (**upright, stationary, unperturbed standing**), only the **12
    quiet-standing trials** (2 per participant, ~62 minutes total) are integrated:

    - **Trial 1 (`Q1`, quiet standing):** 5 min eyes-open quiet standing before perturbation.
    - **Trial 4 (`Q2`, quiet standing):** 5 min eyes-open quiet standing after perturbation.
    - **Excluded (`P1` Trial 2, `P2` Trial 3):** 5 min anterior–posterior random square-pulse
      treadmill perturbation trials (excluded because momentary mechanical perturbations were
      applied to investigate perturbation responses).

    **Source files integrated (36 files in `Processed_Data/Subj03`–`Subj08` + 4 documentation/code
    provenance files in `Wang20/`):**

    - **`Mocap0001.txt`, `Mocap0004.txt` (12 files, 31,002–31,004 rows × 104 cols):** D-Flow
      wall-clock `TimeStamp`, Cortex `FrameNumber`, PCHIP gap-filled 3D positions (`m`) of 32
      markers (27 body markers + 5 treadmill frame markers `T1`–`T5`), and 6-DOF treadmill force
      plate signals (`FP1.ForX/Y/Z` in `N`, `FP1.MomX/Y/Z` in `N.m`; note `FP1.MomY` is
      reconstructed from analog channels and evaluated at `time - 0.01 s` by upstream
      `RegainYm.m` in every trial).
    - **`Motion0001.txt`, `Motion0004.txt` (12 files, 31,002–31,004 rows × 16 cols):** 2D sagittal
      bilateral-averaged hip, knee, and ankle angles (`rad`), angular velocities (`rad/s`), moments
      (`N.m`), and joint contact forces (`N`) computed via Ton van den Bogert's `leg2d` inverse
      dynamics (16 Hz low-pass filter; mean of 2–8 s quiet standing subtracted from angles and
      moments).
    - **`Data_info0001.txt`, `Data_info0004.txt` (12 files):** pre-gap-fill marker missingness
      fractions and maximum consecutive gap durations (`marker_quality.parquet`).
    - **Metadata:** transcribed from `Standing_Balance_Experiment.pdf` Table I (gender, age,
      mass SD, global trial IDs `9`–`32`) and `code/Data_Processing_Main.m` `par_info` (measured
      height in `cm`, mass in `kg`, knee width in `cm`, ankle width in `cm`), both hashed in
      `sources.parquet` (`role = 'documentation'`).

    **Observed source data quirks (preserved verbatim, documented here and in `metadata.json`):**

    - **`Subj08/Mocap0001.txt` header:** uses generic marker headers `M1.PosX`..`M32.PosZ`
      instead of `T10.PosX`..`T5.PosZ`; verified by mean marker positions against
      `Subj08/Mocap0002.txt` (treadmill markers `T1`–`T5` agree to `< 3.5 mm`) and by positional
      indexing in `Data_Processing_Main.m` to be the identical 32-marker column order.
    - **`Subj03_0001` vertical GRF offset & single-frame spike (`W20-2`):** `FP1.ForY` averages
      `-2.21 N` (instead of `~776 N` body weight as in `Subj03_0004`), indicating the force plate
      was tared while Subject 3 stood on it before Trial 1, and contains a single-frame upstream
      spike of `+797.06 N` at `t = 226.76 s` (`Mocap0001.txt` line 22678). Raw values are
      preserved unchanged; `trials.qc_grf_valid = False` and `qc_recommended_include = False`
      flag `Subj03_0001` cleanly.
    - **`fp1_mom_y` upstream reconstruction & time shift (`W20-1`):** `Data_Processing_Main.m:100-101`
      replaces `FP1.MomY` in every trial via `RegainYm.m`, which recomputes vertical moment from
      analog channels and evaluates at `time - 0.01 s` (one-sample shift).
    - **`TimeStamp` jitter:** `Mocap*.txt` `TimeStamp` records host D-Flow receive timestamps with
      irregular packet-arrival intervals (`0.000–0.230 s`), whereas Cortex `FrameNumber` increments
      by exactly 1 per 100 Hz sample across all 12 quiet-standing trials and `Motion*.txt` provides
      the uniform 100 Hz `Time` (`0.00, 0.01, ... s`). Both `time` (uniform 100 Hz) and raw
      `timestamp` / `frame_number` are preserved.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    Separating modalities keeps force-plate and inverse-dynamics downloads compact while preserving
    all 32 marker trajectories cleanly:

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | Participant metadata (`Subj03`–`Subj08`, 6 rows) from Table I & `par_info` |
    | `trials.parquet` | trial | `trial` | Quiet-standing trial schedule (`Q1`, `Q2`), global ID, sample count, duration (12 rows) |
    | `grf.parquet` | sample | `(trial, time)` | 6-DOF treadmill GRF (`N`) and moments (`N.m`) plus `timestamp` and `frame_number` at 100 Hz (372,030 rows) |
    | `motion.parquet` | sample | `(trial, time)` | 2D sagittal hip, knee, and ankle angles, velocities, moments, and joint forces at 100 Hz (372,030 rows) |
    | `markers.parquet` | sample | `(trial, time)` | 3D trajectories (`m`) of 27 body markers and 5 treadmill markers at 100 Hz (372,030 rows) |
    | `marker_quality.parquet` | `(trial, marker, axis)` | `(trial, marker, axis)` | Pre-gap-fill marker missingness fraction and max gap duration (1,152 rows) |
    | `sources.parquet` | source file | `file` | Relative path, role, byte size and SHA-256 of all 36 quiet-standing source files + 4 upstream documentation/code files |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes, `source_name`), coordinate conventions and every modification from source |

    **Changes relative to the source:** none to numerical values, sampling rate or coordinate
    systems. Perturbed trials (`P1` Trial 2, `P2` Trial 3) are excluded under the unperturbed
    quiet-standing scope; column names are normalized to unit-free lowercase `snake_case`,
    `Subj08/Mocap0001.txt` generic `M1..M32` headers are aligned positionally to the canonical 32
    marker names, uniform 100 Hz `time` is added to `grf` and `markers` from `frame_number`
    (verified against `motion.time`), `Mocap*.txt` is split into `grf.parquet` and
    `markers.parquet`, `subjects` and `trials` are transcribed from Table I and
    `Data_Processing_Main.m`, and diagnostic `.txt`/`.fig` files are excluded.
    """)
    return


@app.cell
def _():
    DATASET = "wang20"
    SOURCE_FOLDER = "Wang20"
    REFERENCES = {
        "data": "https://doi.org/10.5281/zenodo.3819630",
        "article": "https://doi.org/10.1016/j.jneumeth.2020.108580",
        "thesis_chapter": "https://doi.org/10.5281/zenodo.3631958",
    }
    DATA_PATTERNS = {
        "mocap": r"Subj0[3-8]/Mocap000[14]\.txt",
        "motion": r"Subj0[3-8]/Motion000[14]\.txt",
        "marker_quality": r"Subj0[3-8]/Data_info000[14]\.txt",
    }
    IGNORED_FILES = {
        "Example_GRF_raw_compensated.fig": "MATLAB figure comparing raw vs. inertia-compensated GRF for Subj07 trial 3",
        "Example_Motion_Moment.fig": "MATLAB figure showing joint angles and moments for Subj07 trial 3",
        **{
            f"Subj0{s}/MotionAnalysis.fig": "MATLAB summary figure of mean +/- std joint angles across trials"
            for s in range(3, 9)
        },
        **{
            f"Subj0{s}/Data_info000{t}.txt": (
                "Perturbed standing trial (P1/P2) quality diagnostic file — excluded under "
                "ihds_balance unperturbed quiet-standing scope"
            )
            for s in range(3, 9)
            for t in (2, 3)
        },
        **{
            f"Subj0{s}/Mocap000{t}.txt": (
                "Perturbed standing trial (P1/P2, applied AP random square-pulse treadmill perturbations) — "
                "excluded under ihds_balance unperturbed quiet-standing scope"
            )
            for s in range(3, 9)
            for t in (2, 3)
        },
        **{
            f"Subj0{s}/Motion000{t}.txt": (
                "Perturbed standing trial (P1/P2, applied AP random square-pulse treadmill perturbations) — "
                "excluded under ihds_balance unperturbed quiet-standing scope"
            )
            for s in range(3, 9)
            for t in (2, 3)
        },
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 100

    # Transcribed from Standing_Balance_Experiment.pdf Table I and code/Data_Processing_Main.m par_info
    # Columns: subject, subject_number, gender, age [a], height [cm], mass [kg], mass_sd [kg], knee_width [cm], ankle_width [cm]
    SUBJECT_ROWS = [
        ("Subj03", 3, "male", 18, 180.34, 79.12, 0.20, 11.75, 7.40),
        ("Subj04", 4, "male", 27, 178.00, 63.10, 0.16, 9.65, 6.75),
        ("Subj05", 5, "male", 32, 179.00, 70.56, 0.19, 12.05, 7.45),
        ("Subj06", 6, "male", 35, 165.00, 58.24, 0.27, 10.70, 7.05),
        ("Subj07", 7, "male", 28, 175.26, 68.75, 0.17, 10.70, 6.95),
        ("Subj08", 8, "male", 27, 163.00, 60.33, 0.19, 10.75, 6.90),
    ]

    # Quiet-standing trials retained (Section 3.2.4 and Table I; Data_Processing_Main.m line 105)
    TRIAL_PROTOCOL = {
        1: ("quiet", "Q1", 1, False),
        4: ("quiet", "Q2", 2, False),
    }

    # Canonical 32 markers in exact Mocap*.txt column order (Table II of Standing_Balance_Experiment.pdf)
    MARKER_INFO = [
        ("T10", "body", "10th thoracic vertebra"),
        ("SACR", "body", "Sacral bone"),
        ("NAVE", "body", "Navel"),
        ("XYPH", "body", "Xiphoid process of the sternum"),
        ("STRN", "body", "Jugular notch of the sternum"),
        ("LASIS", "body", "Left anterior superior iliac spine"),
        ("RASIS", "body", "Right anterior superior iliac spine"),
        ("LPSIS", "body", "Left posterior superior iliac spine"),
        ("RPSIS", "body", "Right posterior superior iliac spine"),
        ("LGTRO", "body", "Left greater trochanter of the femur"),
        ("FLTHI", "body", "Left thigh (1/3 along LGTRO-LLEK)"),
        ("LLEK", "body", "Left lateral epicondyle of the knee"),
        ("LATI", "body", "Left anterior tibia (2/3 along LLEK-LLM)"),
        ("LLM", "body", "Left lateral malleolus of the ankle"),
        ("LHEE", "body", "Left heel (same height as toe)"),
        ("LTOE", "body", "Left big toe tip"),
        ("LMT5", "body", "Left 5th metatarsal head"),
        ("RGTRO", "body", "Right greater trochanter of the femur"),
        ("FRTHI", "body", "Right thigh (1/3 along RGTRO-RLEK)"),
        ("RLEK", "body", "Right lateral epicondyle of the knee"),
        ("RATI", "body", "Right anterior tibia (2/3 along RLEK-RLM)"),
        ("RLM", "body", "Right lateral malleolus of the ankle"),
        ("RHEE", "body", "Right heel (same height as toe)"),
        ("RTOE", "body", "Right big toe tip"),
        ("RMT5", "body", "Right 5th metatarsal head"),
        ("RACR", "body", "Right acromion (shoulder)"),
        ("LACR", "body", "Left acromion (shoulder)"),
        ("T1", "treadmill", "Treadmill frame marker 1 (left rear corner)"),
        ("T2", "treadmill", "Treadmill frame marker 2 (midpoint between T1 and T3)"),
        ("T3", "treadmill", "Treadmill frame marker 3 (left front corner)"),
        ("T4", "treadmill", "Treadmill frame marker 4 (right front corner)"),
        ("T5", "treadmill", "Treadmill frame marker 5 (right rear corner)"),
    ]

    CANONICAL_MOCAP_HEADER = tuple(
        ["TimeStamp", "FrameNumber"]
        + [f"{m}.Pos{ax}" for m, _, _ in MARKER_INFO for ax in ("X", "Y", "Z")]
        + ["FP1.ForX", "FP1.ForY", "FP1.ForZ", "FP1.MomX", "FP1.MomY", "FP1.MomZ"]
    )
    GENERIC_MOCAP_HEADER = tuple(
        ["TimeStamp", "FrameNumber"]
        + [f"M{i}.Pos{ax}" for i in range(1, len(MARKER_INFO) + 1) for ax in ("X", "Y", "Z")]
        + ["FP1.ForX", "FP1.ForY", "FP1.ForZ", "FP1.MomX", "FP1.MomY", "FP1.MomZ"]
    )
    MOTION_HEADER = (
        "Time",
        "HipA",
        "KneeA",
        "AnkleA",
        "HipV",
        "KneeV",
        "AnkleV",
        "HipM",
        "KneeM",
        "AnkleM",
        "HipFx",
        "HipFy",
        "KneeFx",
        "KneeFy",
        "AnkleFx",
        "AnkleFy",
    )

    GRF_RENAMES = {
        "TimeStamp": "timestamp",
        "FrameNumber": "frame_number",
        "FP1.ForX": "fp1_for_x",
        "FP1.ForY": "fp1_for_y",
        "FP1.ForZ": "fp1_for_z",
        "FP1.MomX": "fp1_mom_x",
        "FP1.MomY": "fp1_mom_y",
        "FP1.MomZ": "fp1_mom_z",
    }
    MARKER_RENAMES = {
        "TimeStamp": "timestamp",
        "FrameNumber": "frame_number",
        **{
            f"{m}.Pos{ax}": f"{m.lower()}_{ax.lower()}"
            for m, _, _ in MARKER_INFO
            for ax in ("X", "Y", "Z")
        },
    }
    MOTION_RENAMES = {
        "Time": "time",
        "HipA": "hip_angle",
        "KneeA": "knee_angle",
        "AnkleA": "ankle_angle",
        "HipV": "hip_angular_velocity",
        "KneeV": "knee_angular_velocity",
        "AnkleV": "ankle_angular_velocity",
        "HipM": "hip_moment",
        "KneeM": "knee_moment",
        "AnkleM": "ankle_moment",
        "HipFx": "hip_fx",
        "HipFy": "hip_fy",
        "KneeFx": "knee_fx",
        "KneeFy": "knee_fy",
        "AnkleFx": "ankle_fx",
        "AnkleFy": "ankle_fy",
    }

    COORDINATE_SYSTEM = {
        "convention": "Motek V-Gait / D-Flow laboratory frame (+x posterior, +y upward, +z left; subject faces -x) for grf/markers; 2D sagittal leg2d frame (+x anterior, +y upward) for motion",
        "axes": {
            "x": "anterior_posterior (+x posterior, -x anterior in grf/markers; +x anterior in motion)",
            "y": "vertical (+y upward)",
            "z": "mediolateral (+z left, -z right in grf/markers)",
        },
        "origin": "Motek V-Gait treadmill force-plate origin (grf/markers); 2D sagittal ankle/joint origin (motion)",
        "force_polarity": "applied_to_subject",
        "notes": (
            "FP1.ForY is positive upward (~570-780 N for standing body weight, except Subj03_0001 "
            "where the force plate was tared while loaded). Across the 11 clean quiet-standing trials, "
            "fp1_for_z carries a steady -12..-18 N baseline mediolateral shear offset (W20-3; demean "
            "horizontal GRF before pooling). FP1.MomY is reconstructed by RegainYm.m at time - 0.01 s "
            "(W20-1), whereas COP derived from (fp1_mom_z / fp1_for_y, -fp1_mom_x / fp1_for_y) does "
            "not use fp1_mom_y."
        ),
        "grf_and_markers": {
            "name": "Motek V-Gait / D-Flow laboratory frame",
            "frame": "right_handed",
            "axes": {
                "x": "anterior_posterior (+x posterior, -x anterior; subject faces -x)",
                "y": "vertical (+y upward)",
                "z": "mediolateral (+z left, -z right)",
            },
            "force_polarity": "applied_to_subject",
            "force_polarity_note": (
                "FP1.ForY is positive upward (~570-780 N for standing body weight, except "
                "Subj03_0001 where the force plate was tared while loaded and averages -2.21 N "
                "with a single-frame +797.06 N spike at t=226.76 s). FP1.MomX/Z follow r x F about "
                "the treadmill force-plate origin; FP1.MomY is reconstructed upstream from analog "
                "channels and evaluated at time - 0.01 s by RegainYm.m in every trial (W20-1)."
            ),
            "perturbation_axis": "x (anterior-posterior treadmill sway, +/-5 cm random square pulses)",
            "source_reference": (
                "Verified from Data_Processing_Main.m lines 136-151 (-PosX -> forward, +PosY -> up, "
                "-ForX -> anterior GRF, +ForY -> upward GRF, -MomZ -> sagittal moment) and empirical "
                "marker/GRF signs."
            ),
        },
        "motion": {
            "name": "2D sagittal leg2d inverse-dynamics frame (Ton van den Bogert / Winter 2005)",
            "axes": {
                "x": "anterior (+x forward, formed by negating lab x)",
                "y": "vertical (+y upward)",
            },
            "joint_angle_and_moment_sign": (
                "Positive = hip flexion, knee extension, ankle dorsiflexion (counterclockwise in "
                "Figure 8 of Standing_Balance_Experiment.pdf; knee and ankle signs negated after "
                "leg2d in Data_Processing_Main.m lines 172-179). Bilateral average of left and right legs."
            ),
            "baseline_subtraction": (
                "Mean of samples 200..800 (2-8 s) subtracted from joint angles and joint moments "
                "in each trial by Data_Processing_Main.m lines 167-170."
            ),
            "filtering": "16 Hz low-pass filter applied inside leg2d.m (options.freq = 16).",
        },
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant identifier matching folder name (Subj03..Subj08)"},
        "subject_number": {
            "source_name": "Id",
            "description": "Numeric participant ID from Table I (participants 1-2 were pilot trials omitted from Processed_Data)",
        },
        "gender": {
            "source_name": "Gender",
            "description": "Participant gender from Table I (all 6 final-protocol participants are male)",
        },
        "age": {"unit": "a", "source_name": "Age (yr)", "description": "Participant age in years from Table I"},
        "height": {
            "unit": "cm",
            "source_name": "par_info(:,1)",
            "description": "Measured standing height in cm from Data_Processing_Main.m par_info (matches Table I rounded to 0.01 m)",
        },
        "mass": {
            "unit": "kg",
            "source_name": "par_info(:,2)",
            "description": "Body mass in kg computed from mean vertical GRF in quiet standing (par_info and Table I)",
        },
        "mass_sd": {
            "unit": "kg",
            "source_name": "Mass (kg) SD",
            "description": "Standard deviation of the quiet-standing vertical GRF body mass estimate from Table I",
        },
        "knee_width": {
            "unit": "cm",
            "source_name": "par_info(:,3)",
            "description": "Measured knee width in cm from Data_Processing_Main.m par_info",
        },
        "ankle_width": {
            "unit": "cm",
            "source_name": "par_info(:,4)",
            "description": "Measured ankle width in cm from Data_Processing_Main.m par_info",
        },
    }

    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<0001..0004>)"},
        "subject": {"description": "Participant identifier (foreign key to subjects.subject)"},
        "trial_number": {"description": "Within-subject trial index (1..4) in chronological protocol order"},
        "dataset_trial_id": {
            "description": "Global trial number (9..32) from Table I of Standing_Balance_Experiment.pdf",
        },
        "condition": {
            "description": "Balance condition: quiet (trials 1 and 4) or perturbed (trials 2 and 3, AP random square pulses)",
        },
        "condition_code": {"description": "Protocol trial label from Table I (Q1, P1, P2, Q2)"},
        "repetition": {"description": "Repetition number within condition (1 for Q1/P1, 2 for Q2/P2)"},
        "inertia_compensated": {
            "description": "Whether treadmill inertial compensation (DoPitchSwayComp.m) was applied to GRF (true on P1/P2, false on Q1/Q2)",
        },
        "n_samples": {"description": "Number of 100 Hz samples recorded in both Mocap and Motion files"},
        "duration": {
            "unit": "s",
            "description": "Nominal trial duration from 0 to (n_samples - 1) / 100 s",
        },
        "qc_grf_valid": {
            "description": "False for Subj03_0001 (force plate tared while loaded: mean fp1_for_y = -2.21 N plus single-frame 797.06 N spike at t = 226.76 s); True for the other 11 quiet-standing trials.",
        },
        "qc_recommended_include": {
            "description": "True for trials with valid GRF and kinematics (11 of 12); False for Subj03_0001 (GRF unusable for COP/vertical-load analyses).",
        },
        "qc_reasons": {
            "description": "List of machine-readable QC flags (['loaded_tare_offset_and_single_frame_spike'] for Subj03_0001; empty otherwise).",
        },
    }

    GRF_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier (foreign key to trials.trial)"},
        "time": {
            "unit": "s",
            "description": "Nominal uniform 100 Hz time since start of trial, derived from (frame_number - first_frame) / 100 (matches motion.time)",
        },
        "timestamp": {
            "unit": "s",
            "description": "Raw D-Flow host wall-clock timestamp from Mocap*.txt (contains packet-arrival jitter)",
        },
        "frame_number": {
            "description": "Raw Cortex motion-capture frame counter from Mocap*.txt (increments by 1 per 100 Hz sample)",
        },
        "fp1_for_x": {
            "unit": "N",
            "axis": "x",
            "description": "Anterior-posterior ground reaction force on treadmill force plate FP1 (+x posterior, applied to subject)",
        },
        "fp1_for_y": {
            "unit": "N",
            "axis": "y",
            "description": "Vertical ground reaction force on treadmill force plate FP1 (+y upward, applied to subject; Subj03_0001 was tared while loaded: mean -2.21 N with single-frame +797.06 N spike at t=226.76 s, flagged qc_grf_valid=False)",
        },
        "fp1_for_z": {
            "unit": "N",
            "axis": "z",
            "description": "Mediolateral ground reaction force on treadmill force plate FP1 (+z left, applied to subject)",
        },
        "fp1_mom_x": {
            "unit": "N.m",
            "axis": "x",
            "description": "Ground reaction moment about laboratory x-axis (+x posterior) at force plate FP1 origin",
        },
        "fp1_mom_y": {
            "unit": "N.m",
            "axis": "y",
            "description": "Ground reaction moment about laboratory y-axis (+y upward) at force plate FP1 origin (reconstructed upstream from analog channels and evaluated at time - 0.01 s by RegainYm.m in all trials)",
            "qc_note": "Upstream Data_Processing_Main.m:100-101 replaces FP1.MomY via RegainYm.m using hard-coded analog calibration evaluated at time - 0.01 s (1-sample shift relative to other GRF channels).",
        },
        "fp1_mom_z": {
            "unit": "N.m",
            "axis": "z",
            "description": "Ground reaction moment about laboratory z-axis (+z left) at force plate FP1 origin",
        },
    }

    MARKER_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier (foreign key to trials.trial)"},
        "time": {
            "unit": "s",
            "description": "Nominal uniform 100 Hz time since start of trial, derived from (frame_number - first_frame) / 100 (matches motion.time)",
        },
        "timestamp": {
            "unit": "s",
            "description": "Raw D-Flow host wall-clock timestamp from Mocap*.txt (contains packet-arrival jitter)",
        },
        "frame_number": {
            "description": "Raw Cortex motion-capture frame counter from Mocap*.txt (increments by 1 per 100 Hz sample)",
        },
        **{
            f"{m.lower()}_{ax.lower()}": {
                "unit": "m",
                "axis": ax.lower(),
                "description": (
                    f"{desc} ({group} marker {m}) {ax}-coordinate in Motek V-Gait lab frame "
                    f"(PCHIP gap-filled)"
                ),
            }
            for m, group, desc in MARKER_INFO
            for ax in ("X", "Y", "Z")
        },
    }

    MOTION_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier (foreign key to trials.trial)"},
        "time": {"unit": "s", "description": "Uniform 100 Hz time since start of trial from Motion*.txt"},
        "hip_angle": {
            "unit": "rad",
            "description": "Bilateral-average sagittal hip angle (+ flexion, 2-8 s quiet-standing mean subtracted)",
        },
        "knee_angle": {
            "unit": "rad",
            "description": "Bilateral-average sagittal knee angle (+ extension, 2-8 s quiet-standing mean subtracted)",
        },
        "ankle_angle": {
            "unit": "rad",
            "description": "Bilateral-average sagittal ankle angle (+ dorsiflexion, 2-8 s quiet-standing mean subtracted)",
        },
        "hip_angular_velocity": {
            "unit": "rad/s",
            "description": "Bilateral-average sagittal hip angular velocity (+ flexion)",
        },
        "knee_angular_velocity": {
            "unit": "rad/s",
            "description": "Bilateral-average sagittal knee angular velocity (+ extension)",
        },
        "ankle_angular_velocity": {
            "unit": "rad/s",
            "description": "Bilateral-average sagittal ankle angular velocity (+ dorsiflexion)",
        },
        "hip_moment": {
            "unit": "N.m",
            "description": "Bilateral-average sagittal hip net joint moment (+ flexion, 2-8 s quiet-standing mean subtracted)",
        },
        "knee_moment": {
            "unit": "N.m",
            "description": "Bilateral-average sagittal knee net joint moment (+ extension, 2-8 s quiet-standing mean subtracted)",
        },
        "ankle_moment": {
            "unit": "N.m",
            "description": "Bilateral-average sagittal ankle net joint moment (+ dorsiflexion, 2-8 s quiet-standing mean subtracted)",
        },
        "hip_fx": {
            "unit": "N",
            "axis": "x",
            "description": "Sagittal hip joint contact force x-component in leg2d frame (+x anterior)",
        },
        "hip_fy": {
            "unit": "N",
            "axis": "y",
            "description": "Sagittal hip joint contact force y-component in leg2d frame (+y upward)",
        },
        "knee_fx": {
            "unit": "N",
            "axis": "x",
            "description": "Sagittal knee joint contact force x-component in leg2d frame (+x anterior)",
        },
        "knee_fy": {
            "unit": "N",
            "axis": "y",
            "description": "Sagittal knee joint contact force y-component in leg2d frame (+y upward)",
        },
        "ankle_fx": {
            "unit": "N",
            "axis": "x",
            "description": "Sagittal ankle joint contact force x-component in leg2d frame (+x anterior)",
        },
        "ankle_fy": {
            "unit": "N",
            "axis": "y",
            "description": "Sagittal ankle joint contact force y-component in leg2d frame (+y upward)",
        },
    }

    MARKER_QUALITY_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "marker": {"description": "Canonical 32-marker code (T10..T5)."},
        "axis": {"description": "Coordinate axis ('x', 'y', or 'z')."},
        "fraction_missing": {
            "unit": "1",
            "description": "Fraction of frames equal to 0 before PCHIP gap-filling (FillMarkerGap.m line 30: IZero(1, k)).",
        },
        "max_gap_s": {
            "unit": "s",
            "description": "Longest consecutive missing-marker gap in seconds before PCHIP gap-filling (FillMarkerGap.m line 45: IZero(2, k) = Gap_max / 100).",
        },
    }

    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Relative path of source file inside datasets/Wang20/ (data/Processed_Data/... for signals/marker_quality; Standing_Balance_Experiment.pdf and code/... for documentation, SRC-01)"},
        "role": {"description": "File role in integration (mocap, motion, marker_quality, or documentation)"},
        "bytes": {"unit": "By", "description": "Source file size in bytes"},
        "sha256": {"description": "SHA-256 hex digest of source file"},
    }
    return (
        CANONICAL_MOCAP_HEADER,
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        GENERIC_MOCAP_HEADER,
        GRF_COLUMN_SPECS,
        GRF_RENAMES,
        IGNORED_FILES,
        KEY,
        MARKER_COLUMN_SPECS,
        MARKER_INFO,
        MARKER_QUALITY_COLUMN_SPECS,
        MARKER_RENAMES,
        MOTION_COLUMN_SPECS,
        MOTION_HEADER,
        MOTION_RENAMES,
        REFERENCES,
        SAMPLING_RATE_HZ,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        SUBJECT_COLUMN_SPECS,
        SUBJECT_KEY,
        SUBJECT_ROWS,
        TIME,
        TRIAL_COLUMN_SPECS,
        TRIAL_PROTOCOL,
    )


@app.cell
def _(DATASET, SOURCE_FOLDER):
    _cli = mo.cli_args()
    _repo_root = Path(__file__).resolve().parent.parent
    _datasets_root = Path(_cli.get("datasets") or os.environ.get("IHDS_DATASETS") or _repo_root / "datasets")
    source_dir = _datasets_root / SOURCE_FOLDER / "data" / "Processed_Data"
    out_dir = Path(_cli.get("out") or _repo_root / "data" / "integrated") / DATASET
    write_without_button = "write" in _cli
    return out_dir, source_dir, write_without_button


@app.cell
def _():
    con = duckdb.connect()
    return (con,)


@app.cell(hide_code=True)
def _(out_dir, source_dir):
    mo.md(f"""
    ## 1. Source inventory

    - **Source:** `{source_dir}`
    - **Output:** `{out_dir}`
    """)
    return


@app.cell
def _(DATA_PATTERNS, IGNORED_FILES, con, source_dir):
    inv = ihds.inventory(
        source_dir,
        metadata=(),
        data_patterns=DATA_PATTERNS,
        ignored=IGNORED_FILES,
        recursive=True,
    )
    sources = ihds.source_manifest(con, inv)
    # SRC-01: normalize all source paths to one explicit base (datasets/Wang20/) with zero '..' traversal.
    con.execute(f"UPDATE {sources} SET file = 'data/Processed_Data/' || file")

    # W20-3: hash upstream documentation and MATLAB code used for metadata transcription / provenance
    _dataset_root = source_dir.parent.parent
    _doc_rel_paths = (
        "Standing_Balance_Experiment.pdf",
        "code/Data_Processing_Main.m",
        "code/FillMarkerGap.m",
        "code/Inertial Compensation/RegainYm.m",
    )
    _missing_docs = [r for r in _doc_rel_paths if not (_dataset_root / r).is_file()]
    _doc_rows = [
        (
            r,
            "documentation",
            (_dataset_root / r).stat().st_size,
            hashlib.sha256((_dataset_root / r).read_bytes()).hexdigest(),
        )
        for r in _doc_rel_paths
        if (_dataset_root / r).is_file()
    ]
    if _doc_rows:
        con.executemany(f"INSERT INTO {sources} VALUES (?, ?, ?, ?)", _doc_rows)

    inventory_checks = [
        ihds.Check.equal("source folder exists", True, source_dir.is_dir()),
        ihds.Check.equal("quiet-standing mocap files matched", 12, len(inv.groups["mocap"])),
        ihds.Check.equal("quiet-standing motion files matched", 12, len(inv.groups["motion"])),
        ihds.Check.equal("quiet-standing Data_info marker_quality files matched", 12, len(inv.groups["marker_quality"])),
        ihds.Check.equal("upstream documentation/code provenance files hashed (W20-3)", [], _missing_docs),
        ihds.Check.equal("documented ignored files (perturbed trials, .fig, perturbed Data_info)", 44, len(inv.ignored)),
        ihds.Check.equal("ambiguous files", {}, inv.ambiguous),
        ihds.Check.equal("unrecognized files", (), inv.unrecognized),
    ]
    _summary = con.execute(
        f"SELECT role, count(*) AS files, round(sum(bytes) / 1e6, 2) AS total_mb FROM {sources} GROUP BY role ORDER BY role"
    ).fetchall()
    mo.vstack(
        [
            mo.ui.table(ihds.checks_table(inventory_checks), selection=None),
            mo.md(
                "Source summary: "
                + ", ".join(f"**{role}**: {n} files ({mb} MB)" for role, n, mb in _summary)
                + f"; **{len(inv.ignored)}** ignored (`.fig` plots and `Data_info*.txt`)."
            ),
        ]
    )
    return inv, inventory_checks, sources


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Read and structure tables

    1. Verify every `Mocap*.txt` and `Motion*.txt` header token list explicitly (confirming the
       11 canonical headers, the single `Subj08/Mocap0001.txt` generic `M1..M32` header, and all
       12 identical `Motion*.txt` headers).
    2. Load `Mocap*.txt` with DuckDB `read_csv` using fixed positional `DOUBLE`/`BIGINT` column
       definitions, derive `trial` from path and uniform 100 Hz `time` from `frame_number`, and
       split into `grf` and `markers`.
    3. Load `Motion*.txt` with DuckDB `read_csv` and rename columns to descriptive lowercase
       `snake_case`.
    4. Build `subjects` (6 rows) and `trials` (12 rows) from Table I, `par_info`, and observed
       per-trial sample counts, plus `marker_quality` (1,152 rows) from `Data_info000[14].txt`.
    """)
    return


@app.cell
def _(
    CANONICAL_MOCAP_HEADER,
    GENERIC_MOCAP_HEADER,
    GRF_RENAMES,
    MARKER_INFO,
    MARKER_RENAMES,
    MOTION_HEADER,
    MOTION_RENAMES,
    SAMPLING_RATE_HZ,
    SUBJECT_ROWS,
    TRIAL_PROTOCOL,
    con,
    inv,
):
    # 1. Verify exact header tokens of all 48 text files
    _mocap_paths = inv.paths(inv.groups["mocap"])
    _motion_paths = inv.paths(inv.groups["motion"])

    _mocap_canonical = []
    _mocap_generic = []
    _mocap_unexpected = []
    for _rel, _p in zip(inv.groups["mocap"], _mocap_paths, strict=True):
        with _p.open(encoding="utf-8") as _f:
            _hdr = tuple(_f.readline().split())
        if _hdr == CANONICAL_MOCAP_HEADER:
            _mocap_canonical.append(_rel)
        elif _hdr == GENERIC_MOCAP_HEADER:
            _mocap_generic.append(_rel)
        else:
            _mocap_unexpected.append(_rel)

    _motion_unexpected = []
    for _rel, _p in zip(inv.groups["motion"], _motion_paths, strict=True):
        with _p.open(encoding="utf-8") as _f:
            _hdr = tuple(_f.readline().split())
        if _hdr != MOTION_HEADER:
            _motion_unexpected.append(_rel)

    # 2. Read Mocap*.txt into DuckDB with exact positional types
    _mocap_cols = {
        "timestamp": "DOUBLE",
        "frame_number": "BIGINT",
        **{
            f"{m.lower()}_{ax.lower()}": "DOUBLE"
            for m, _, _ in MARKER_INFO
            for ax in ("X", "Y", "Z")
        },
        "fp1_for_x": "DOUBLE",
        "fp1_for_y": "DOUBLE",
        "fp1_for_z": "DOUBLE",
        "fp1_mom_x": "DOUBLE",
        "fp1_mom_y": "DOUBLE",
        "fp1_mom_z": "DOUBLE",
    }
    _mocap_cols_sql = "{" + ", ".join(f"'{k}': '{v}'" for k, v in _mocap_cols.items()) + "}"
    _mocap_list = ihds.sql_list(_mocap_paths)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW mocap_raw AS
        SELECT
            regexp_extract(filename, '(Subj\\d{{2}})[/\\\\]Mocap(\\d{{4}})\\.txt$', 1)
                || '_' || regexp_extract(filename, '(Subj\\d{{2}})[/\\\\]Mocap(\\d{{4}})\\.txt$', 2) AS trial,
            * EXCLUDE (filename)
        FROM read_csv(
            {_mocap_list},
            delim=' ',
            header=false,
            skip=1,
            auto_detect=false,
            filename=true,
            columns={_mocap_cols_sql}
        )
        """
    )

    # Compute uniform 100 Hz time from Cortex frame_number so grf and markers align on (trial, time)
    _grf_value_cols = ["fp1_for_x", "fp1_for_y", "fp1_for_z", "fp1_mom_x", "fp1_mom_y", "fp1_mom_z"]
    _marker_value_cols = [
        f"{m.lower()}_{ax.lower()}" for m, _, _ in MARKER_INFO for ax in ("X", "Y", "Z")
    ]

    con.execute(
        f"""
        CREATE OR REPLACE TABLE grf AS
        SELECT
            trial,
            CAST(frame_number - MIN(frame_number) OVER (PARTITION BY trial) AS DOUBLE) / {SAMPLING_RATE_HZ}.0 AS time,
            timestamp,
            frame_number,
            {", ".join(_grf_value_cols)}
        FROM mocap_raw
        """
    )

    con.execute(
        f"""
        CREATE OR REPLACE TABLE markers AS
        SELECT
            trial,
            CAST(frame_number - MIN(frame_number) OVER (PARTITION BY trial) AS DOUBLE) / {SAMPLING_RATE_HZ}.0 AS time,
            timestamp,
            frame_number,
            {", ".join(_marker_value_cols)}
        FROM mocap_raw
        """
    )

    # 3. Read Motion*.txt into DuckDB with renamed snake_case columns
    _motion_cols = {MOTION_RENAMES[h]: "DOUBLE" for h in MOTION_HEADER}
    _motion_cols_sql = "{" + ", ".join(f"'{k}': '{v}'" for k, v in _motion_cols.items()) + "}"
    _motion_list = ihds.sql_list(_motion_paths)

    con.execute(
        f"""
        CREATE OR REPLACE TABLE motion AS
        SELECT
            regexp_extract(filename, '(Subj\\d{{2}})[/\\\\]Motion(\\d{{4}})\\.txt$', 1)
                || '_' || regexp_extract(filename, '(Subj\\d{{2}})[/\\\\]Motion(\\d{{4}})\\.txt$', 2) AS trial,
            * EXCLUDE (filename)
        FROM read_csv(
            {_motion_list},
            delim=' ',
            header=false,
            skip=1,
            auto_detect=false,
            filename=true,
            columns={_motion_cols_sql}
        )
        """
    )

    # 4. Build subjects and trials tables
    con.execute(
        """
        CREATE OR REPLACE TABLE subjects (
            subject VARCHAR,
            subject_number BIGINT,
            gender VARCHAR,
            age BIGINT,
            height DOUBLE,
            mass DOUBLE,
            mass_sd DOUBLE,
            knee_width DOUBLE,
            ankle_width DOUBLE
        )
        """
    )
    con.executemany("INSERT INTO subjects VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", SUBJECT_ROWS)

    _counts = dict(con.execute("SELECT trial, count(*) FROM grf GROUP BY trial").fetchall())
    _mean_fy = dict(con.execute("SELECT trial, avg(fp1_for_y) FROM grf GROUP BY trial").fetchall())
    # D-11: Screen bilateral acromion (L vs R) and sternum-above-xiphoid marker geometry per trial
    _mk_geom = {
        str(r[0]): (float(r[1]), float(r[2]))
        for r in con.execute(
            "SELECT trial, median(lacr_z - racr_z), median(strn_y - xyph_y) FROM markers GROUP BY trial"
        ).fetchall()
    }
    _trial_rows = []
    for _subj, _snum, *_ in SUBJECT_ROWS:
        for _tnum in sorted(TRIAL_PROTOCOL):
            _trial_id = f"{_subj}_{_tnum:04d}"
            _cond, _code, _rep, _comp = TRIAL_PROTOCOL[_tnum]
            _dataset_tid = (_snum - 1) * 4 + _tnum  # matches Table I: Subj03 -> 9, 12; ...; Subj08 -> 29, 32
            _n = int(_counts[_trial_id])
            _dur = (_n - 1) / float(SAMPLING_RATE_HZ)
            _grf_valid = float(_mean_fy[_trial_id]) > 400.0
            _qc_reasons: list[str] = [] if _grf_valid else ["loaded_tare_offset_and_single_frame_spike"]
            _d_acr, _d_sx = _mk_geom[_trial_id]
            if _d_acr < 0.0:
                _qc_reasons.append("marker_labels_swapped")
            if _d_sx < 0.0:
                _qc_reasons.append("marker_sternum_below_xiphoid")
            _trial_rows.append(
                (
                    _trial_id,
                    _subj,
                    _tnum,
                    _dataset_tid,
                    _cond,
                    _code,
                    _rep,
                    _comp,
                    _n,
                    _dur,
                    _grf_valid,
                    _grf_valid,
                    _qc_reasons,
                )
            )

    con.execute(
        """
        CREATE OR REPLACE TABLE trials (
            trial VARCHAR,
            subject VARCHAR,
            trial_number BIGINT,
            dataset_trial_id BIGINT,
            condition VARCHAR,
            condition_code VARCHAR,
            repetition BIGINT,
            inertia_compensated BOOLEAN,
            n_samples BIGINT,
            duration DOUBLE,
            qc_grf_valid BOOLEAN,
            qc_recommended_include BOOLEAN,
            qc_reasons VARCHAR[]
        )
        """
    )
    con.executemany(
        "INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        _trial_rows,
    )

    # 5. Parse 96-column marker-quality block from Data_info000[14].txt
    # Per FillMarkerGap.m lines 30 & 45 (note: Data_info line 0 prose reversed row order):
    #   row 1 (line index 3) = fraction of missing frames (0..1)
    #   row 2 (line index 4) = max consecutive missing gap in seconds (Gap_max / 100)
    _canonical_mq_hdr = tuple(f"{m}.Pos{ax}" for m, _, _ in MARKER_INFO for ax in ("X", "Y", "Z"))
    _generic_mq_hdr = tuple(f"M{i}.Pos{ax}" for i in range(1, len(MARKER_INFO) + 1) for ax in ("X", "Y", "Z"))
    _mq_rows: list[tuple[str, str, str, float, float]] = []
    _mq_bad: list[str] = []
    for _rel in sorted(inv.groups["marker_quality"]):
        _parts = _rel.split("/")
        _subj_q = _parts[0]
        _tnum_q = _parts[1].removeprefix("Data_info").removesuffix(".txt")
        _tid_q = f"{_subj_q}_{_tnum_q}"
        _lines = (inv.source_dir / _rel).read_text(encoding="utf-8").splitlines()
        _hdr = tuple(_lines[2].split()) if len(_lines) >= 5 else ()
        if _hdr not in (_canonical_mq_hdr, _generic_mq_hdr):
            _mq_bad.append(_rel)
            continue
        _r1 = [float(x) for x in _lines[3].split()]
        _r2 = [float(x) for x in _lines[4].split()]
        if len(_r1) != 96 or len(_r2) != 96:
            _mq_bad.append(_rel)
            continue
        for _idx, (_mcode, _, _) in enumerate(MARKER_INFO):
            for _ai, _ax in enumerate(("x", "y", "z")):
                _k = _idx * 3 + _ai
                _mq_rows.append((_tid_q, _mcode, _ax, _r1[_k], _r2[_k]))

    con.execute(
        """
        CREATE OR REPLACE TABLE marker_quality (
            trial VARCHAR,
            marker VARCHAR,
            axis VARCHAR,
            fraction_missing DOUBLE,
            max_gap_s DOUBLE
        )
        """
    )
    con.executemany("INSERT INTO marker_quality VALUES (?, ?, ?, ?, ?)", _mq_rows)
    marker_quality = "marker_quality"

    header_checks = [
        ihds.Check.equal("mocap canonical header files", 11, len(_mocap_canonical)),
        ihds.Check.equal(
            "mocap generic M1..M32 header files",
            ["Subj08/Mocap0001.txt"],
            _mocap_generic,
        ),
        ihds.Check.equal("mocap unexpected headers", [], _mocap_unexpected),
        ihds.Check.equal("motion unexpected headers", [], _motion_unexpected),
        ihds.Check.equal("marker_quality Data_info files parsed cleanly", [], _mq_bad),
        ihds.Check.equal("marker_quality rows (12 trials x 32 markers x 3 axes)", 1152, len(_mq_rows)),
    ]

    subjects = "subjects"
    trials = "trials"
    grf = "grf"
    markers = "markers"
    motion = "motion"

    _subj_preview = con.execute("SELECT * FROM subjects ORDER BY subject").fetchall()
    _subj_cols_names = [d[0] for d in con.description]
    _trial_preview = con.execute("SELECT * FROM trials ORDER BY trial").fetchall()
    _trial_cols_names = [d[0] for d in con.description]
    mo.vstack(
        [
            mo.md("### Subjects (6 final-protocol participants)"),
            mo.ui.table([dict(zip(_subj_cols_names, r)) for r in _subj_preview], selection=None),
            mo.md("### Trials (12 quiet-standing trials)"),
            mo.ui.table([dict(zip(_trial_cols_names, r)) for r in _trial_preview], selection=None),
        ]
    )
    return grf, header_checks, marker_quality, markers, motion, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Integrity checks

    Verify headers, unit-free `snake_case` naming across all 7 tables, key alignment (`subjects`,
    `trials`, `grf`, `markers`, `motion`, `marker_quality`), strict 1-frame Cortex counter
    increments, exact time alignment between `grf`/`markers` and `motion`, finiteness (0
    `NaN`/`NULL`/`Inf`), and exact 100 Hz uniform sampling.
    """)
    return


@app.cell
def _(
    KEY,
    SAMPLING_RATE_HZ,
    SUBJECT_KEY,
    TIME,
    con,
    grf,
    header_checks,
    marker_quality,
    markers,
    motion,
    sources,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"

    # Cross-table alignment checks between Mocap (grf/markers) and Motion
    _frame_diffs = con.sql(
        """
        WITH d AS (
            SELECT frame_number - LAG(frame_number) OVER (PARTITION BY trial ORDER BY frame_number) AS df
            FROM grf
        )
        SELECT min(df), max(df) FROM d WHERE df IS NOT NULL
        """
    ).fetchall()[0]

    _row_count_mismatches = con.sql(
        """
        WITH g AS (SELECT trial, count(*) AS ng FROM grf GROUP BY trial),
             k AS (SELECT trial, count(*) AS nk FROM markers GROUP BY trial),
             m AS (SELECT trial, count(*) AS nm FROM motion GROUP BY trial)
        SELECT count(*) FROM g JOIN k USING (trial) JOIN m USING (trial)
        WHERE ng <> nk OR ng <> nm
        """
    ).fetchall()[0][0]

    _max_time_diff = con.sql(
        """
        WITH g AS (
            SELECT trial, row_number() OVER (PARTITION BY trial ORDER BY frame_number) AS idx, time AS tg
            FROM grf
        ),
        m AS (
            SELECT trial, row_number() OVER (PARTITION BY trial ORDER BY time) AS idx, time AS tm
            FROM motion
        )
        SELECT max(abs(tg - tm)) FROM g JOIN m USING (trial, idx)
        """
    ).fetchall()[0][0]

    # Verify perturbation treadmill displacement matches condition label (quiet < 2 mm, perturbed > 90 mm)
    _pert_mismatch = con.sql(
        """
        WITH rng AS (
            SELECT trial, max(t1_x) - min(t1_x) AS dx FROM markers GROUP BY trial
        )
        SELECT count(*) FROM trials JOIN rng USING (trial)
        WHERE (condition = 'quiet' AND dx > 0.005)
           OR (condition = 'perturbed' AND dx < 0.09)
        """
    ).fetchall()[0][0]

    sync_checks = [
        ihds.Check.equal("cortex frame_number step is always 1", (1, 1), _frame_diffs),
        ihds.Check.equal("grf/markers/motion per-trial row count mismatches", 0, _row_count_mismatches),
        ihds.Check(
            "grf vs motion time alignment (< 1e-12 s)",
            "< 1e-12",
            f"{_max_time_diff:.3e}",
            _max_time_diff is not None and _max_time_diff < 1e-12,
        ),
        ihds.Check.equal("treadmill marker displacement matches condition", 0, _pert_mismatch),
    ]

    data_checks = (
        header_checks
        + sync_checks
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, grf)
        + ihds.check_column_names(con, markers)
        + ihds.check_column_names(con, motion)
        + ihds.check_column_names(con, marker_quality)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, grf, KEY, label="grf")
        + ihds.check_keys(con, trials, markers, KEY, label="markers")
        + ihds.check_keys(con, trials, motion, KEY, label="motion")
        + ihds.check_keys(con, trials, marker_quality, KEY, label="marker_quality")
        + ihds.check_signals(
            con,
            grf,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            start_time=0.0,
            label="grf",
        )
        + ihds.check_signals(
            con,
            markers,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            start_time=0.0,
            label="markers",
        )
        + ihds.check_signals(
            con,
            motion,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            start_time=0.0,
            label="motion",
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
    GRF_COLUMN_SPECS,
    GRF_RENAMES,
    KEY,
    MARKER_COLUMN_SPECS,
    MARKER_QUALITY_COLUMN_SPECS,
    MARKER_RENAMES,
    MOTION_COLUMN_SPECS,
    MOTION_RENAMES,
    REFERENCES,
    SAMPLING_RATE_HZ,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
    grf,
    inv,
    inventory_checks,
    marker_quality,
    markers,
    motion,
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
        "ihds_balance notebooks/wang20_integration.py",
        **REFERENCES,
    )

    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _grf_cols = ihds.column_dictionary(
        con, grf, GRF_COLUMN_SPECS, source_names={v: k for k, v in GRF_RENAMES.items()}
    )
    _marker_cols = ihds.column_dictionary(
        con, markers, MARKER_COLUMN_SPECS, source_names={v: k for k, v in MARKER_RENAMES.items()}
    )
    _motion_cols = ihds.column_dictionary(
        con, motion, MOTION_COLUMN_SPECS, source_names={v: k for k, v in MOTION_RENAMES.items()}
    )
    _mq_cols = ihds.column_dictionary(con, marker_quality, MARKER_QUALITY_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "split_mocap_by_modality",
            "description": (
                "Split the 104-column Mocap*.txt files into grf.parquet (6-DOF treadmill force "
                "plate forces and moments) and markers.parquet (32 3D marker trajectories), "
                "preserving timestamp and frame_number in both tables."
            ),
        },
        {
            "kind": "marker_quality_extraction",
            "description": (
                "Parsed the 96-column marker-quality block from all 12 quiet-standing Data_info000[14].txt "
                "files into marker_quality.parquet (fraction_missing and max_gap_s per FillMarkerGap.m "
                "lines 30 and 45, correcting the reversed row order in Data_info line 0 prose; e.g., "
                "Subj06_0001 XYPH had 32.7% missingness / 1.59 s max gap before upstream PCHIP gap-filling)."
            ),
        },
        {
            "kind": "align_generic_marker_header",
            "description": (
                "Aligned Subj08/Mocap0001.txt and Subj08/Data_info0001.txt generic marker headers "
                "(M1.PosX..M32.PosZ) positionally to the canonical 32 marker names (T10.PosX..T5.PosZ), "
                "verified by mean marker positions against Subj08/Mocap0002.txt and positional indexing "
                "in code/Data_Processing_Main.m."
            ),
            "files": ["Subj08/Mocap0001.txt", "Subj08/Data_info0001.txt"],
        },
        {
            "kind": "derived_uniform_time_column",
            "description": (
                "Added uniform 100 Hz time = (frame_number - first_frame) / 100 to grf.parquet "
                "and markers.parquet so all three 100 Hz tables share an exact (trial, time) key "
                "(verified < 1e-12 s vs. Motion*.txt Time), while keeping raw D-Flow TimeStamp "
                "(which has host packet-arrival jitter) and Cortex FrameNumber."
            ),
        },
        {
            "kind": "column_renaming",
            "description": (
                "Normalized column headers to unit-free lowercase snake_case across grf, markers, "
                "and motion; original source headers are preserved in source_name."
            ),
            "tables": {
                "grf": GRF_RENAMES,
                "motion": MOTION_RENAMES,
                "markers": "PosX/Y/Z headers mapped to <marker>_x/y/z (see markers column dictionary)",
            },
        },
        {
            "kind": "transcribed_metadata",
            "description": (
                "Transcribed subjects.parquet (Subj03-Subj08) from Standing_Balance_Experiment.pdf "
                "Table I and code/Data_Processing_Main.m par_info, and derived trials.parquet "
                "(12 quiet-standing trials: Q1 and Q2) from Table I, protocol order, and observed "
                "sample counts."
            ),
        },
        {
            "kind": "excluded_files_and_approved_modality_exception",
            "description": (
                "Excluded perturbed standing trials P1/P2 (Mocap, Motion, and Data_info files) under "
                "the ihds_balance unperturbed quiet-standing scope, plus MATLAB .fig plots (8 files). "
                "Pilot participants Subj01 and Subj02 were excluded by the upstream Processed_Data "
                "pipeline due to protocol deviations (Standing_Balance_Experiment.pdf, p. 34). "
                "Upstream Raw_Data.zip (2.9 GB, Zenodo MD5 2397b6a587e4adff394452ec2733d4a7, "
                "unfilled pre-processed captures including pilot subjects) is omitted as an approved "
                "storage/processing exception, with pre-gap-fill marker missingness preserved in "
                "marker_quality.parquet and upstream PDF/MATLAB provenance files hashed in sources.parquet."
            ),
            "files": dict(inv.ignored),
        },
        {
            "kind": "upstream_fp1_mom_y_reconstruction",
            "description": (
                "Documented upstream reconstruction and 1-sample (-0.01 s) time shift of fp1_mom_y "
                "(Data_Processing_Main.m:100-101 -> RegainYm.m:3-14) in GRF column provenance "
                "(W20-1); raw deposited values are preserved unchanged."
            ),
        },
        {
            "kind": "source_data_caveat_preserved",
            "description": (
                "Preserved Subj03_0001 vertical GRF as published (FP1.ForY averages -2.21 N instead "
                "of ~776 N body weight, indicating the force plate was tared while loaded before "
                "Trial 1, and contains a single-frame +797.06 N spike at t = 226.76 s / line 22678). "
                "No offset correction was applied; trials.qc_grf_valid = False and "
                "qc_recommended_include = False flag Subj03_0001 (W20-2)."
            ),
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
            "grf": ihds.write_parquet(
                con, grf, _sd / "grf.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "motion": ihds.write_parquet(
                con, motion, _sd / "motion.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "markers": ihds.write_parquet(
                con, markers, _sd / "markers.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "marker_quality": ihds.write_parquet(
                con, marker_quality, _sd / "marker_quality.parquet", order_by=[KEY, "marker", "axis"], metadata=_metadata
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
            producer="ihds_balance notebooks/wang20_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": (
                        "Participant anthropometrics and demographics for the 6 final-protocol "
                        "subjects (Subj03-Subj08), transcribed from Table I and Data_Processing_Main.m."
                    ),
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": (
                        "Quiet-standing trial schedule and metadata (12 five-minute trials: Q1 pre-perturbation "
                        "and Q2 post-perturbation per subject)."
                    ),
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "grf": {
                    "description": (
                        "6-DOF Motek V-Gait treadmill force plate ground reaction forces and moments "
                        "at 100 Hz during quiet standing (Q1, Q2; uncompensated)."
                    ),
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _grf_cols,
                },
                "motion": {
                    "description": (
                        "2D sagittal bilateral-averaged hip, knee, and ankle angles, angular velocities, "
                        "net joint moments, and joint contact forces at 100 Hz (leg2d inverse dynamics)."
                    ),
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _motion_cols,
                },
                "markers": {
                    "description": (
                        "PCHIP gap-filled 3D trajectories of 27 body markers and 5 treadmill frame "
                        "markers at 100 Hz in the Motek V-Gait laboratory frame (consult marker_quality.parquet "
                        "for pre-gap-fill missingness)."
                    ),
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _marker_cols,
                },
                "marker_quality": {
                    "description": (
                        "Pre-gap-fill marker missingness fraction and maximum consecutive gap duration (s) "
                        "from Data_info000[14].txt (12 trials x 32 markers x 3 axes = 1,152 rows)."
                    ),
                    "primary_key": [KEY, "marker", "axis"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _mq_cols,
                },
                "sources": {
                    "description": "Size and SHA-256 of all 36 quiet-standing source files plus 4 upstream documentation/code provenance files (40 files).",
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

    The folder opens directly with `readdata.Release`. The example query below verifies every
    table hash and compares quiet-standing joint-angle standard deviations across pre-perturbation
    (`Q1`) and post-perturbation (`Q2`) trials (perturbed trials `P1`/`P2` are excluded by scope).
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
        -- Mean joint-angle standard deviation (deg) by protocol condition (Q1, P1, P2, Q2)
        WITH per_trial AS (
            SELECT
                trial,
                stddev_samp(hip_angle) * 180.0 / pi() AS hip_sd_deg,
                stddev_samp(knee_angle) * 180.0 / pi() AS knee_sd_deg,
                stddev_samp(ankle_angle) * 180.0 / pi() AS ankle_sd_deg
            FROM motion
            WHERE time >= 20.0
            GROUP BY trial
        )
        SELECT
            t.condition_code,
            t.condition,
            count(*) AS trials,
            round(avg(p.hip_sd_deg), 2) AS mean_hip_sd_deg,
            round(avg(p.knee_sd_deg), 2) AS mean_knee_sd_deg,
            round(avg(p.ankle_sd_deg), 2) AS mean_ankle_sd_deg
        FROM trials AS t
        JOIN per_trial AS p USING (trial)
        GROUP BY t.condition_code, t.condition, t.trial_number
        ORDER BY t.trial_number
        """,
        engine=query_con,
    )
    return


if __name__ == "__main__":
    app.run()
