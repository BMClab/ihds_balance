import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="fukuchi26 integration")

with app.setup:
    import os
    from pathlib import Path

    import duckdb
    import marimo as mo
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `fukuchi26` (PPDS quiet standing) dataset

    **Integration** gathers the metadata and balance signal files of one dataset into typed,
    validated Parquet tables while keeping raw signal values, sampling rate and coordinate system
    unchanged. To make access uniform across SQL, Python, R and MATLAB, column names are normalized
    to unit-free lowercase `snake_case`, and every modification—along with source units,
    coordinate/axis conventions and original column names—is recorded in `metadata.json`.
    **Harmonization** (common names, units, coordinate system, rounding and sampling across
    datasets) is a later step.

    > Fukuchi RK, Fukuchi CA, Duarte M (2026) *PPDS: plantar pressure data set (Version 1.1.1,
    > quiet-standing balance subset).* Zenodo. <https://doi.org/10.5281/zenodo.24544934>
    > Code & documentation: <https://github.com/BMClab/ppds>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/fukuchi26_integration.py              # interactive
    uv run python notebooks/fukuchi26_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/fukuchi26_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/fukuchi26_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `--datasets` (accepting a PPDS v1.1.1 release folder directly,
    `<datasets>/Fukuchi26/data`, or `<datasets>/Fukuchi26`), `$IHDS_DATASETS/Fukuchi26`, or
    `datasets/Fukuchi26`. Pass `-- --ppds-cache` to opt into the local PPDS v1.1.1 Zenodo cache
    (`~/.cache/ppds/24544934`); explicit `--datasets` never falls back to the home cache. Both flat
    Zenodo filenames (`features_pressure_features.parquet`) and local nested paths
    (`features/pressure_features.parquet`) are supported. Outputs go to
    `data/integrated/fukuchi26/`, which git ignores, or to `<--out>/fukuchi26/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Quiet-standing (`condition = 'ss'`, eyes open) balance subset extracted from **PPDS v1.1.1**
    collected at the Laboratory of Biomechanics and Motor Control (Federal University of ABC,
    Brazil) on two end-to-end Zebris FDM-1.5 plantar pressure platforms (353 × 64 sensor grid,
    8.469 mm isotropic pitch, 5 kPa resolution).

    - **Participants (`95` adults, `s001`–`s095`):** younger adults (`Y`, 18.4–50.7 yr) and older
      adults (`O`, 59.2–87.1 yr), with comprehensive anthropometry (height, mass, BMI, leg length,
      left/right foot length and width, footwear size) and health/activity/orthosis questionnaires.
    - **Trials (`95` quiet-standing trials, 1 per participant):** final 10 s of each participant's
      eyes-open bipedal standing recording (**100 frames at 10 Hz**, 9,500 samples total).
    - **Measurements integrated (all quiet-standing pressure modalities from PPDS v1.1.1):**
      - **`signals.parquet` (from `pressure_features.parquet`, 9,500 rows at 10 Hz):** per-frame
        combined, left-foot, and right-foot vertical force (`grf_z*` in `N`), pressure-weighted
        center of pressure (`cop_x*`, `cop_y*` in `mm`), loaded contact area (`contact_area*` in
        `cm2`), and peak plantar pressure (`peak_pressure*` in `kPa`), with zero missing values.
      - **`standing_maps.parquet` (from `standing_maps.parquet`, 25,342 rows):** per-loaded-sensor
        peak pressure (`kPa`) and pressure–time integral (`kPa.s`) across the 10 s standing window.
      - **`pressure.parquet` (from `pressure.parquet` filtered to `condition = 'ss'`, 2,349,405
        rows):** full 10 Hz frame-by-frame sparse nonzero plantar pressure readings (`kPa`) with
        sensor coordinates `(y, x)` and anatomical foot `side` (`L`/`R`).
    - **Excluded:** gait conditions (`ws`, `wc`, `wf`, `rc`), gait contact/footprint tables, and
      3D STL foot meshes (`scans.zip`), which are non-balance modalities remaining canonically
      published in PPDS v1.1.1 (`10.5281/zenodo.24544934`).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | 33 participant demographic, anthropometric, footwear, and health columns (`s001`–`s095`, 95 rows) |
    | `trials.parquet` | trial | `trial` | Quiet-standing trial descriptors (`s001_ss_1`–`s095_ss_1`, 95 rows) |
    | `signals.parquet` | sample | `(trial, time)` | 10 Hz combined, left-foot, and right-foot vertical GRF, COP, contact area, and peak pressure (9,500 rows) |
    | `standing_maps.parquet` | loaded sensor | `(trial, y, x)` | Per-sensor peak pressure (`kPa`) and pressure–time integral (`kPa.s`) over the 10 s trial (25,342 rows) |
    | `pressure.parquet` | loaded sensor-frame | `(trial, frame, y, x)` | Sparse nonzero plantar pressure (`kPa`) at 10 Hz across all 95 quiet-standing trials (2,349,405 rows) |
    | `sources.parquet` | source file | `file` | Byte size and SHA-256 of the 4 PPDS v1.1.1 source Parquet files verified against the official release digests |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes, `source_name`), Zebris stance coordinate conventions, and all modifications from source |

    **Changes relative to the source:** none to numerical signal or metadata values. PPDS v1.1.1
    is filtered to `condition = 'ss'` (95 quiet-standing trials), participant attributes are
    separated into `subjects.parquet`, column names are normalized to unit-free lowercase
    `snake_case` (e.g. `PAfreq` → `pa_freq`, `MSKinjury` → `msk_injury`, `frequency_hz` →
    `sampling_rate`, `duration_s` → `duration`, `value` → `pressure`), unsigned integer types
    (`USMALLINT`/`UTINYINT`/`UINTEGER`) are widened to `BIGINT` for uniform SQL/R/MATLAB
    compatibility, explicit `time = frame / 10.0` is added to `signals.parquet` and
    `pressure.parquet`, and non-balance gait/mesh PPDS resources are excluded.
    """)
    return


@app.cell
def _():
    DATASET = "fukuchi26"
    SOURCE_FOLDER = "Fukuchi26"
    REFERENCES = {
        "data": "https://doi.org/10.5281/zenodo.24544934",
        "code": "https://github.com/BMClab/ppds",
    }
    # Official PPDS v1.1.1 Zenodo SHA-256 digests (from BMClab/ppds src/ppds/release_1_1_1.json)
    EXPECTED_SHA256 = {
        "trials": "709d738ad298d8ddbe4e6e7aa244019fcca8f53c161d43c4f70cac3b39946c64",
        "pressure_features": "e3b0b19945bbb221c2a8bde679a3d3610c57c19cd59fd62e25e120de613068d8",
        "standing_maps": "88fad2de9e8ed3ba2ebc751ae4c623312268e251545882e7d0cbf409f1a14e24",
        "pressure": "92936dc336c05305545e1540d78143f66e84b4c1517bebde0b1f71be06a44e8e",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 10
    EXPECTED_SUBJECTS = 95
    EXPECTED_TRIALS = 95
    SAMPLES_PER_TRIAL = 100

    # PPDS trials.parquet participant columns -> unit-free lowercase snake_case
    SUBJECT_COLUMN_MAP = {
        "subject": "subject",
        "Age": "age",
        "Height": "height",
        "Mass": "mass",
        "Gender": "gender",
        "DominantLeg": "dominant_leg",
        "PAfreq": "pa_freq",
        "PAtype": "pa_type",
        "Ortho-Prosthesis": "ortho_prosthesis",
        "Ortho-Prosthesis2": "ortho_prosthesis_2",
        "Footwear": "footwear",
        "FootwearSize": "footwear_size",
        "FootLenR": "foot_len_r",
        "FootLenL": "foot_len_l",
        "FootWidR": "foot_wid_r",
        "FootWidL": "foot_wid_l",
        "FootOrthosis": "foot_orthosis",
        "Illness": "illness",
        "Illness2": "illness_2",
        "Medication": "medication",
        "MedicationName": "medication_name",
        "MSKinjury": "msk_injury",
        "MSKinjuryNames": "msk_injury_names",
        "Surgery": "surgery",
        "SurgeryName": "surgery_name",
        "LegLength": "leg_length",
        "BMI": "bmi",
        "AgeGroup": "age_group",
        "TrialsWS": "trials_ws",
        "TrialsWC": "trials_wc",
        "TrialsWF": "trials_wf",
        "TrialsRC": "trials_rc",
        "TrialsStanding": "trials_standing",
    }

    TRIAL_COLUMN_MAP = {
        "trial_id": "source_trial_id",
        "subject": "subject",
        "condition": "condition",
        "trial": "trial_number",
        "n_frames": "n_frames",
        "frequency_hz": "sampling_rate",
        "duration_s": "duration",
        "n_cells": "n_cells",
    }

    COORDINATE_SYSTEM = {
        "convention": "Zebris FDM-1.5 plantar pressure platform stance frame (+x right, +y anterior, +z upward)",
        "name": "Zebris FDM-1.5 plantar pressure platform stance frame",
        "frame": "right_handed",
        "origin": "Platform corner cell (y=0, x=0) center on the 353 x 64 sensor grid (8.469 mm isotropic pitch).",
        "axes": {
            "x": "mediolateral (+x right; left foot occupies lower x band, right foot occupies higher x band)",
            "y": "anterior_posterior (+y anterior, from heel toward toes)",
            "z": "vertical (+z upward)",
        },
        "force_polarity": "applied_to_subject",
        "force_polarity_note": (
            "grf_z is the positive upward vertical force derived by summing sensor pressures "
            "(kPa * 1000 * sensor_area_m2). Two 176-row platforms lie end to end; Zebris fills "
            "junction row 176 with the mean of rows 175 and 177 rounded down to 5 kPa. "
            "For participant s020, the right heel reaches sensor row 0 (mean combined grf_z = "
            "1.02 x body weight, vs. cohort median 1.04)."
        ),
        "source_reference": "PPDS v1.1.1 data/README.md and docs/protocol/pressure_axes.md (BMClab/ppds).",
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant identifier (s001..s095)"},
        "age": {"unit": "a", "description": "Participant age in years at data collection (0.1 yr precision)"},
        "height": {"unit": "cm", "description": "Standing height measured with a calibrated stadiometer"},
        "mass": {"unit": "kg", "description": "Body mass measured with a calibrated scale"},
        "gender": {"description": "Participant gender (F or M)"},
        "dominant_leg": {"description": "Self-reported preferred kicking leg (R, L, or Ambidextrous)"},
        "pa_freq": {"unit": "1/wk", "description": "Physical activity frequency in days per week (0-7)"},
        "pa_type": {"description": "Type of physical activity practiced ('None' when pa_freq is 0)"},
        "ortho_prosthesis": {"description": "Whether participant wears any orthosis or prosthesis (Yes or No)"},
        "ortho_prosthesis_2": {"description": "Name of orthosis or prosthesis ('None' if none)"},
        "footwear": {"description": "Most common daily footwear type"},
        "footwear_size": {"description": "Footwear size in Brazilian sizing standard"},
        "foot_len_r": {"unit": "cm", "description": "Right foot length measured with calibrated caliper"},
        "foot_len_l": {"unit": "cm", "description": "Left foot length measured with calibrated caliper"},
        "foot_wid_r": {"unit": "cm", "description": "Right foot width measured with calibrated caliper"},
        "foot_wid_l": {"unit": "cm", "description": "Left foot width measured with calibrated caliper"},
        "foot_orthosis": {"description": "Type of foot orthosis worn in shoes (Insoles or None)"},
        "illness": {"description": "Whether participant reported any current illness (Yes or No)"},
        "illness_2": {"description": "Reported illness description ('None' when none; s022 has Yes + 'None')"},
        "medication": {"description": "Whether participant takes regular medication (Yes or No)"},
        "medication_name": {"description": "Reported medication name(s) ('None' when none; s095 has Yes + 'None')"},
        "msk_injury": {"description": "Musculoskeletal injury in the prior 12 months (Yes or No)"},
        "msk_injury_names": {"description": "Description of prior 12-month musculoskeletal injury ('None' if none)"},
        "surgery": {"description": "Surgical procedure in the prior 12 months (Yes or No)"},
        "surgery_name": {"description": "Description of prior 12-month surgery ('None' if none)"},
        "leg_length": {"unit": "cm", "description": "Average length of left and right legs measured with metric tape"},
        "bmi": {"unit": "kg/m2", "description": "Body mass index (mass / height_m^2, rounded to 0.1)"},
        "age_group": {"description": "Cohort age group: Y (younger adults, 18.4-50.7 yr) or O (older adults, 59.2-87.1 yr)"},
        "trials_ws": {"description": "Count of slow-walking trials in full PPDS release"},
        "trials_wc": {"description": "Count of comfortable-walking trials in full PPDS release"},
        "trials_wf": {"description": "Count of fast-walking trials in full PPDS release"},
        "trials_rc": {"description": "Count of comfortable-running trials in full PPDS release (0 if not performed)"},
        "trials_standing": {"description": "Count of quiet-standing trials in PPDS release (1 per subject)"},
    }

    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_ss_<trial_number>)"},
        "subject": {"description": "Participant identifier (foreign key to subjects.subject)"},
        "source_trial_id": {"description": "Original release-wide trial_id in PPDS v1.1.1"},
        "condition": {"description": "PPDS condition code ('ss' = quiet standing, eyes open)"},
        "trial_number": {"description": "One-based trial index within participant and condition (1)"},
        "n_frames": {"description": "Number of recorded 10 Hz frames (100, final 10 s of standing)"},
        "sampling_rate": {"unit": "Hz", "description": "Plantar pressure sampling frequency (10 Hz for standing)"},
        "duration": {"unit": "s", "description": "Observation window duration (n_frames / sampling_rate = 10.0 s)"},
        "n_cells": {"description": "Total count of nonzero pressure sensor readings across the 100 frames"},
        "qc_recommended_include": {"description": "Default trial inclusion flag (True for all 95 clean 10 s standing trials; excluded from harmonized cohort due to 10 Hz / 9.9 s thresholds)."},
        "qc_reasons": {"description": "List of machine-readable QC caveat tags from catalog/qc_reasons.json (empty list for all 95 clean trials)."},
    }

    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier (foreign key to trials.trial)"},
        "time": {"unit": "s", "description": "Trial-relative time (frame / 10.0, 0.0 to 9.9 s at 10 Hz)"},
        "frame": {"description": "Zero-based frame index from PPDS pressure_features (0..99)"},
        "grf_z": {"unit": "N", "axis": "z", "description": "Combined vertical ground reaction force from both feet (+z upward)"},
        "cop_x": {"unit": "mm", "axis": "x", "description": "Combined pressure-weighted center of pressure x-coordinate (+x right)"},
        "cop_y": {"unit": "mm", "axis": "y", "description": "Combined pressure-weighted center of pressure y-coordinate (+y anterior)"},
        "contact_area": {"unit": "cm2", "description": "Combined area of simultaneously loaded sensors under both feet"},
        "peak_pressure": {"unit": "kPa", "description": "Highest sensor pressure across both feet in the frame"},
        "grf_z_left": {"unit": "N", "axis": "z", "description": "Left-foot vertical ground reaction force (+z upward)"},
        "cop_x_left": {"unit": "mm", "axis": "x", "description": "Left-foot center of pressure x-coordinate (+x right)"},
        "cop_y_left": {"unit": "mm", "axis": "y", "description": "Left-foot center of pressure y-coordinate (+y anterior)"},
        "contact_area_left": {"unit": "cm2", "description": "Left-foot area of simultaneously loaded sensors"},
        "peak_pressure_left": {"unit": "kPa", "description": "Left-foot highest sensor pressure in the frame"},
        "grf_z_right": {"unit": "N", "axis": "z", "description": "Right-foot vertical ground reaction force (+z upward)"},
        "cop_x_right": {"unit": "mm", "axis": "x", "description": "Right-foot center of pressure x-coordinate (+x right)"},
        "cop_y_right": {"unit": "mm", "axis": "y", "description": "Right-foot center of pressure y-coordinate (+y anterior)"},
        "contact_area_right": {"unit": "cm2", "description": "Right-foot area of simultaneously loaded sensors"},
        "peak_pressure_right": {"unit": "kPa", "description": "Right-foot highest sensor pressure in the frame"},
    }

    STANDING_MAP_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier (foreign key to trials.trial)"},
        "side": {"description": "Anatomical foot side ('L' left or 'R' right)"},
        "y": {"description": "Sensor row index along platform anterior-posterior axis (0..352, 8.469 mm pitch, +y anterior)", "unit": "1", "axis": "y"},
        "x": {"description": "Sensor column index along platform mediolateral axis (0..63, 8.469 mm pitch, +x right)", "unit": "1", "axis": "x"},
        "peak_pressure": {"unit": "kPa", "description": "Highest pressure recorded at the sensor across the 10 s trial"},
        "pressure_time_integral": {"unit": "kPa.s", "description": "Sum of sensor pressures over all 100 frames divided by 10 Hz"},
    }

    PRESSURE_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier (foreign key to trials.trial)"},
        "time": {"unit": "s", "description": "Trial-relative time (frame / 10.0, 0.0 to 9.9 s at 10 Hz)"},
        "frame": {"description": "Zero-based frame index (0..99)"},
        "y": {"description": "Sensor row index along platform anterior-posterior axis (0..352, 8.469 mm pitch, +y anterior)", "unit": "1", "axis": "y"},
        "x": {"description": "Sensor column index along platform mediolateral axis (0..63, 8.469 mm pitch, +x right)", "unit": "1", "axis": "x"},
        "side": {"description": "Anatomical foot side ('L' left or 'R' right)"},
        "pressure": {"source_name": "value", "unit": "kPa", "description": "Nonzero plantar pressure at sensor (y, x) in frame (omitted sensors are 0 kPa)"},
    }

    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Relative path of PPDS v1.1.1 source Parquet file used"},
        "role": {"description": "File role in integration (metadata, pressure_features, standing_maps, or pressure)"},
        "bytes": {"unit": "By", "description": "Source file size in bytes"},
        "sha256": {"description": "SHA-256 hex digest of source file"},
    }
    return (
        COORDINATE_SYSTEM,
        DATASET,
        EXPECTED_SHA256,
        EXPECTED_SUBJECTS,
        EXPECTED_TRIALS,
        KEY,
        PRESSURE_COLUMN_SPECS,
        REFERENCES,
        SAMPLES_PER_TRIAL,
        SAMPLING_RATE_HZ,
        SIGNAL_COLUMN_SPECS,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        STANDING_MAP_COLUMN_SPECS,
        SUBJECT_COLUMN_MAP,
        SUBJECT_COLUMN_SPECS,
        SUBJECT_KEY,
        TIME,
        TRIAL_COLUMN_MAP,
        TRIAL_COLUMN_SPECS,
    )


@app.cell
def _(DATASET, SOURCE_FOLDER):
    _cli = mo.cli_args()
    _repo_root = Path(__file__).resolve().parent.parent

    # Locate PPDS v1.1.1 release files strictly from the selected source root (CAT-1):
    # ~/.cache/ppds/24544934 is opt-in via --ppds-cache and is NEVER used as a fallback
    # when --datasets is explicitly provided.
    _candidates: list[tuple[str, Path]] = []
    if _cli.get("datasets"):
        _arg = Path(_cli["datasets"]).expanduser()
        _candidates.extend(
            [
                ("explicit_datasets", _arg / SOURCE_FOLDER / "data"),
                ("explicit_datasets", _arg / SOURCE_FOLDER),
                ("explicit_datasets", _arg / "PPDS"),
                ("explicit_datasets", _arg),
            ]
        )
    elif "ppds-cache" in _cli:
        _candidates.append(("ppds_cache", Path.home() / ".cache" / "ppds" / "24544934"))
    else:
        if os.environ.get("IHDS_DATASETS"):
            _env = Path(os.environ["IHDS_DATASETS"]).expanduser()
            _candidates.extend(
                [
                    ("env_ihds_datasets", _env / SOURCE_FOLDER / "data"),
                    ("env_ihds_datasets", _env / SOURCE_FOLDER),
                    ("env_ihds_datasets", _env / "PPDS"),
                ]
            )
        _candidates.extend(
            [
                ("repo_datasets", _repo_root / "datasets" / SOURCE_FOLDER / "data"),
                ("repo_datasets", _repo_root / "datasets" / SOURCE_FOLDER),
                ("repo_datasets", _repo_root / "datasets" / "PPDS"),
            ]
        )

    _found = next(((kind, p) for kind, p in _candidates if (p / "trials.parquet").is_file()), None)
    if _found is None:
        _tried = ", ".join(str(p) for _, p in _candidates)
        raise FileNotFoundError(
            f"{DATASET} (PPDS v1.1.1 trials.parquet) not found in: {_tried}. "
            "Place PPDS v1.1.1 under datasets/Fukuchi26/data, pass `-- --datasets DIR`, "
            "or opt into the local Zenodo cache with `-- --ppds-cache`."
        )
    source_root_kind, source_dir = _found
    out_dir = Path(_cli.get("out") or _repo_root / "data" / "integrated") / DATASET
    write_without_button = "write" in _cli
    return out_dir, source_dir, source_root_kind, write_without_button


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
def _(EXPECTED_SHA256, con, source_dir):
    # Support both Zenodo flat naming and local nested features/ layout
    _pf_rel = (
        "features_pressure_features.parquet"
        if (source_dir / "features_pressure_features.parquet").is_file()
        else "features/pressure_features.parquet"
    )
    _sm_rel = (
        "features_standing_maps.parquet"
        if (source_dir / "features_standing_maps.parquet").is_file()
        else "features/standing_maps.parquet"
    )
    _ignored = {
        "metadata.json": "PPDS v1.1.1 release manifest (used as upstream schema reference)",
        "scans.zip": "190 binary STL 3D foot and lower-leg surface meshes (non-balance modality)",
        "features_contacts.parquet": "Gait foot-contact summaries (walking/running only; no standing contacts)",
        "features/contacts.parquet": "Gait foot-contact summaries (walking/running only; no standing contacts)",
        "features_contact_maps.parquet": "Per-contact gait pressure maps (walking/running only)",
        "features/contact_maps.parquet": "Per-contact gait pressure maps (walking/running only)",
        "features_footprints.parquet": "Registered walking peak-pressure footprints (walking only)",
        "features/footprints.parquet": "Registered walking peak-pressure footprints (walking only)",
    }
    inv = ihds.inventory(
        source_dir,
        metadata=("trials.parquet",),
        data_patterns={
            "pressure_features": r"(?:features_|features/)pressure_features\.parquet",
            "standing_maps": r"(?:features_|features/)standing_maps\.parquet",
            "pressure": r"pressure\.parquet",
        },
        ignored=_ignored,
        recursive=True,
    )
    sources = ihds.source_manifest(con, inv)

    _digests = dict(con.sql(f"SELECT file, sha256 FROM {sources}").fetchall())
    inventory_checks = [
        ihds.Check.equal("source folder exists", True, source_dir.is_dir()),
        ihds.Check.equal("trials.parquet present", ("trials.parquet",), inv.metadata),
        ihds.Check.equal("pressure_features parquet present", (_pf_rel,), inv.groups["pressure_features"]),
        ihds.Check.equal("standing_maps parquet present", (_sm_rel,), inv.groups["standing_maps"]),
        ihds.Check.equal("pressure parquet present", ("pressure.parquet",), inv.groups["pressure"]),
        ihds.Check.equal("ambiguous files", {}, inv.ambiguous),
        ihds.Check.equal("unrecognized files", (), inv.unrecognized),
        ihds.Check.equal(
            "trials.parquet matches PPDS v1.1.1 Zenodo SHA-256",
            EXPECTED_SHA256["trials"],
            _digests.get("trials.parquet"),
        ),
        ihds.Check.equal(
            "pressure_features.parquet matches PPDS v1.1.1 Zenodo SHA-256",
            EXPECTED_SHA256["pressure_features"],
            _digests.get(_pf_rel),
        ),
        ihds.Check.equal(
            "standing_maps.parquet matches PPDS v1.1.1 Zenodo SHA-256",
            EXPECTED_SHA256["standing_maps"],
            _digests.get(_sm_rel),
        ),
        ihds.Check.equal(
            "pressure.parquet matches PPDS v1.1.1 Zenodo SHA-256",
            EXPECTED_SHA256["pressure"],
            _digests.get("pressure.parquet"),
        ),
    ]
    pf_path = source_dir / _pf_rel
    sm_path = source_dir / _sm_rel
    pr_path = source_dir / "pressure.parquet"
    trials_path = source_dir / "trials.parquet"
    mo.ui.table(ihds.checks_table(inventory_checks), selection=None)
    return inv, inventory_checks, pf_path, pr_path, sm_path, sources, trials_path


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Extract quiet-standing subset (`condition = 'ss'`) and normalize schema

    Filter PPDS v1.1.1 `trials.parquet` to `condition = 'ss'` (95 eyes-open quiet-standing trials),
    split participant metadata into `subjects` and trial descriptors into `trials`, join
    `pressure_features` on `trial_id`, derive `time = frame / 10.0`, and widen unsigned integer
    types (`USMALLINT`, `UTINYINT`, `UINTEGER`) to `BIGINT`.
    """)
    return


@app.cell
def _(
    EXPECTED_SUBJECTS,
    EXPECTED_TRIALS,
    SAMPLING_RATE_HZ,
    SUBJECT_COLUMN_MAP,
    con,
    pf_path,
    pr_path,
    sm_path,
    trials_path,
):
    _trials_lit = ihds.sql_literal(trials_path)
    _pf_lit = ihds.sql_literal(pf_path)
    _sm_lit = ihds.sql_literal(sm_path)
    _pr_lit = ihds.sql_literal(pr_path)

    # 1. Subjects table (95 rows, 33 columns)
    _subj_select = ",\n        ".join(
        f"{ihds.sql_identifier(src)} AS {ihds.sql_identifier(dst)}"
        for src, dst in SUBJECT_COLUMN_MAP.items()
    )
    con.execute(
        f"""
        CREATE OR REPLACE TABLE subjects AS
        SELECT
            {_subj_select}
        FROM read_parquet({_trials_lit})
        WHERE condition = 'ss'
        ORDER BY subject
        """
    )

    # 2. Trials table (95 rows, 9 columns)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE trials AS
        SELECT
            subject || '_ss_' || CAST(trial AS VARCHAR) AS trial,
            subject,
            CAST(trial_id AS BIGINT) AS source_trial_id,
            condition,
            CAST(trial AS BIGINT) AS trial_number,
            CAST(n_frames AS BIGINT) AS n_frames,
            CAST(frequency_hz AS BIGINT) AS sampling_rate,
            CAST(duration_s AS DOUBLE) AS duration,
            CAST(n_cells AS BIGINT) AS n_cells,
            TRUE AS qc_recommended_include,
            CAST([] AS VARCHAR[]) AS qc_reasons
        FROM read_parquet({_trials_lit})
        WHERE condition = 'ss'
        ORDER BY trial
        """
    )

    # 3. Signals table (9,500 rows at 10 Hz, 18 columns)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE signals AS
        SELECT
            t.trial,
            CAST(f.frame AS DOUBLE) / {SAMPLING_RATE_HZ}.0 AS time,
            CAST(f.frame AS BIGINT) AS frame,
            CAST(f.grf_z AS DOUBLE) AS grf_z,
            CAST(f.cop_x AS DOUBLE) AS cop_x,
            CAST(f.cop_y AS DOUBLE) AS cop_y,
            CAST(f.contact_area AS DOUBLE) AS contact_area,
            CAST(f.peak_pressure AS BIGINT) AS peak_pressure,
            CAST(f.grf_z_left AS DOUBLE) AS grf_z_left,
            CAST(f.cop_x_left AS DOUBLE) AS cop_x_left,
            CAST(f.cop_y_left AS DOUBLE) AS cop_y_left,
            CAST(f.contact_area_left AS DOUBLE) AS contact_area_left,
            CAST(f.peak_pressure_left AS BIGINT) AS peak_pressure_left,
            CAST(f.grf_z_right AS DOUBLE) AS grf_z_right,
            CAST(f.cop_x_right AS DOUBLE) AS cop_x_right,
            CAST(f.cop_y_right AS DOUBLE) AS cop_y_right,
            CAST(f.contact_area_right AS DOUBLE) AS contact_area_right,
            CAST(f.peak_pressure_right AS BIGINT) AS peak_pressure_right
        FROM read_parquet({_pf_lit}) AS f
        JOIN trials AS t
          ON CAST(f.trial_id AS BIGINT) = t.source_trial_id
        ORDER BY t.trial, time
        """
    )

    # 4. Standing pressure maps (25,342 rows, 6 columns)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE standing_maps AS
        SELECT
            t.trial,
            CAST(m.side AS VARCHAR) AS side,
            CAST(m.y AS BIGINT) AS y,
            CAST(m.x AS BIGINT) AS x,
            CAST(m.peak_pressure AS BIGINT) AS peak_pressure,
            CAST(m.pressure_time_integral AS DOUBLE) AS pressure_time_integral
        FROM read_parquet({_sm_lit}) AS m
        JOIN trials AS t
          ON CAST(m.trial_id AS BIGINT) = t.source_trial_id
        ORDER BY t.trial, y, x
        """
    )

    # 5. Sparse frame-by-frame standing plantar pressure (2,349,405 rows at 10 Hz, 7 columns)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE pressure AS
        SELECT
            t.trial,
            CAST(p.frame AS DOUBLE) / {SAMPLING_RATE_HZ}.0 AS time,
            CAST(p.frame AS BIGINT) AS frame,
            CAST(p.y AS BIGINT) AS y,
            CAST(p.x AS BIGINT) AS x,
            CAST(p.side AS VARCHAR) AS side,
            CAST(p.value AS BIGINT) AS pressure
        FROM read_parquet({_pr_lit}) AS p
        JOIN trials AS t
          ON CAST(p.trial_id AS BIGINT) = t.source_trial_id
        ORDER BY t.trial, frame, y, x
        """
    )

    _n_subj = con.sql("SELECT count(*) FROM subjects").fetchall()[0][0]
    _n_trials = con.sql("SELECT count(*) FROM trials").fetchall()[0][0]
    _rates = con.sql("SELECT DISTINCT sampling_rate FROM trials").fetchall()
    parse_checks = [
        ihds.Check.equal("subject count", EXPECTED_SUBJECTS, _n_subj),
        ihds.Check.equal("quiet-standing trial count", EXPECTED_TRIALS, _n_trials),
        ihds.Check.equal("all standing trials sampled at 10 Hz", [(SAMPLING_RATE_HZ,)], _rates),
    ]

    subjects = "subjects"
    trials = "trials"
    signals = "signals"
    standing_maps = "standing_maps"
    pressure = "pressure"

    _preview = con.sql(
        """
        SELECT t.trial, s.age, s.gender, s.age_group, s.height, s.mass, t.n_frames, t.duration
        FROM trials AS t JOIN subjects AS s USING (subject)
        ORDER BY t.trial LIMIT 10
        """
    ).fetchall()
    mo.vstack(
        [
            mo.md(
                f"Extracted **{_n_subj}** subjects, **{_n_trials}** quiet-standing trials, "
                f"**{con.sql('SELECT count(*) FROM signals').fetchall()[0][0]:,}** 10 Hz feature frames, "
                f"**{con.sql('SELECT count(*) FROM standing_maps').fetchall()[0][0]:,}** standing-map sensors, and "
                f"**{con.sql('SELECT count(*) FROM pressure').fetchall()[0][0]:,}** sparse pressure readings."
            ),
            mo.ui.table(
                [dict(zip(["trial", "age", "gender", "age_group", "height", "mass", "n_frames", "duration"], r)) for r in _preview],
                selection=None,
            ),
        ]
    )
    return parse_checks, pressure, signals, standing_maps, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Integrity checks

    Verify unit-free lowercase `snake_case` columns across all tables, key integrity (`subjects`,
    `trials`, `signals`), additive vertical force consistency (`grf_z == grf_z_left + grf_z_right`),
    anatomical left/right foot ordering (`cop_x_left < cop_x_right`), finiteness (0 `NaN`/`NULL`/`Inf`),
    and exact 10 Hz sampling (`100` frames per trial, `0.0..9.9 s`).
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
    pressure,
    signals,
    source_root_kind,
    sources,
    standing_maps,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"

    # Physical consistency checks: left + right force == combined force, left foot x < right foot x,
    # sparse pressure cell count matches trials.n_cells, and zero nulls/non-positive pressures
    _max_force_diff = con.sql(
        "SELECT max(abs(grf_z - (grf_z_left + grf_z_right))) FROM signals"
    ).fetchall()[0][0]
    _side_order_violations = con.sql(
        "SELECT count(*) FROM signals WHERE cop_x_left >= cop_x_right"
    ).fetchall()[0][0]
    _expected_cells = con.sql("SELECT sum(n_cells) FROM trials").fetchall()[0][0]
    _observed_cells = con.sql("SELECT count(*) FROM pressure").fetchall()[0][0]
    _nonpos_pressure = con.sql("SELECT count(*) FROM pressure WHERE pressure IS NULL OR pressure <= 0").fetchall()[0][0]
    _null_maps = con.sql(
        "SELECT count(*) FROM standing_maps WHERE trial IS NULL OR side IS NULL OR y IS NULL OR x IS NULL OR peak_pressure IS NULL OR pressure_time_integral IS NULL"
    ).fetchall()[0][0]

    phys_checks = [
        ihds.Check(
            "grf_z equals grf_z_left + grf_z_right (< 1e-9 N)",
            "< 1e-9",
            f"{_max_force_diff:.3e}",
            _max_force_diff is not None and _max_force_diff < 1e-9,
        ),
        ihds.Check.equal("cop_x_left < cop_x_right in all frames", 0, _side_order_violations),
        ihds.Check.equal("sparse pressure row count equals sum(trials.n_cells)", _expected_cells, _observed_cells),
        ihds.Check.equal("all sparse pressure readings > 0 and non-null", 0, _nonpos_pressure),
        ihds.Check.equal("standing_maps has no NULL values", 0, _null_maps),
    ]

    data_checks = (
        parse_checks
        + phys_checks
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, signals)
        + ihds.check_column_names(con, standing_maps)
        + ihds.check_column_names(con, pressure)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, signals, KEY, label="signals")
        + ihds.check_keys(con, trials, standing_maps, KEY, label="standing_maps")
        + ihds.check_keys(con, trials, pressure, KEY, label="pressure")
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
    PRESSURE_COLUMN_SPECS,
    REFERENCES,
    SAMPLING_RATE_HZ,
    SIGNAL_COLUMN_SPECS,
    SOURCES_COLUMN_SPECS,
    STANDING_MAP_COLUMN_SPECS,
    SUBJECT_COLUMN_MAP,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_MAP,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
    inv,
    inventory_checks,
    out_dir,
    pressure,
    signals,
    source_root_kind,
    sources,
    standing_maps,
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
        "ihds_balance notebooks/fukuchi26_integration.py",
        **REFERENCES,
    )
    _subj_src = {dst: src for src, dst in SUBJECT_COLUMN_MAP.items() if src != dst}
    _trial_src = {dst: src for src, dst in TRIAL_COLUMN_MAP.items() if src != dst}
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS, source_names=_subj_src)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS, source_names=_trial_src)
    _sig_cols = ihds.column_dictionary(con, signals, SIGNAL_COLUMN_SPECS)
    _sm_cols = ihds.column_dictionary(con, standing_maps, STANDING_MAP_COLUMN_SPECS)
    _pr_cols = ihds.column_dictionary(con, pressure, PRESSURE_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "filtered_balance_subset",
            "description": (
                "Filtered PPDS v1.1.1 trials.parquet, pressure_features.parquet, standing_maps.parquet, "
                "and pressure.parquet to the 95 quiet-standing trials (condition = 'ss', 100 frames at "
                "10 Hz per participant); gait conditions (ws, wc, wf, rc) were excluded."
            ),
        },
        {
            "kind": "separated_subjects_and_trials",
            "description": (
                "Split PPDS's denormalized trials.parquet into subjects.parquet (33 participant "
                "columns, 95 rows) and trials.parquet (9 trial columns, 95 rows) with readable "
                "string key trial = <subject>_ss_<trial_number>."
            ),
        },
        {
            "kind": "derived_time_column",
            "description": (
                "Added explicit uniform 10 Hz time = frame / 10.0 (0.0..9.9 s) alongside source "
                "frame index in signals.parquet and pressure.parquet."
            ),
        },
        {
            "kind": "column_renaming_and_int_widening",
            "description": (
                "Normalized participant, trial, and pressure headers to unit-free lowercase snake_case "
                "(e.g. PAfreq -> pa_freq, MSKinjury -> msk_injury, frequency_hz -> sampling_rate, "
                "duration_s -> duration, value -> pressure) and widened unsigned integer types "
                "(USMALLINT/UTINYINT/UINTEGER) to BIGINT for cross-language SQL/R/MATLAB compatibility."
            ),
            "tables": {
                "subjects": {k: v for k, v in SUBJECT_COLUMN_MAP.items() if k != v},
                "trials": {k: v for k, v in TRIAL_COLUMN_MAP.items() if k != v},
                "pressure": {"value": "pressure"},
            },
        },
        {
            "kind": "excluded_files",
            "description": (
                "Excluded non-balance PPDS v1.1.1 resources (gait contact/footprint tables and "
                "3D STL foot scans); all remain published under DOI 10.5281/zenodo.24544934."
            ),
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
            "standing_maps": ihds.write_parquet(
                con, standing_maps, _sd / "standing_maps.parquet", order_by=[KEY, "y", "x"], metadata=_metadata
            ),
            "pressure": ihds.write_parquet(
                con, pressure, _sd / "pressure.parquet", order_by=[KEY, "frame", "y", "x"], metadata=_metadata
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
            producer="ihds_balance notebooks/fukuchi26_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": (
                        "Participant demographics, anthropometrics, footwear, and health metadata "
                        "for all 95 PPDS v1.1.1 participants (s001-s095)."
                    ),
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Quiet-standing trial descriptors (95 eyes-open 10 s trials at 10 Hz).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": (
                        "10 Hz combined, left-foot, and right-foot vertical force (N), center of "
                        "pressure (mm), contact area (cm2), and peak plantar pressure (kPa) from "
                        "PPDS v1.1.1 pressure_features.parquet."
                    ),
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _sig_cols,
                },
                "standing_maps": {
                    "description": (
                        "Per-loaded-sensor peak plantar pressure (kPa) and pressure-time integral "
                        "(kPa.s) over the 10 s quiet-standing trial (25,342 rows across 95 trials)."
                    ),
                    "primary_key": [KEY, "y", "x"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _sm_cols,
                },
                "pressure": {
                    "description": (
                        "Sparse 10 Hz frame-by-frame nonzero plantar pressure readings (kPa) on the "
                        "353 x 64 Zebris sensor grid for all 95 quiet-standing trials (2,349,405 rows)."
                    ),
                    "primary_key": [KEY, "frame", "y", "x"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _pr_cols,
                },
                "sources": {
                    "description": "Byte size and SHA-256 of the 4 PPDS v1.1.1 source Parquet files used.",
                    "primary_key": ["file"],
                    "columns": _src_cols,
                },
            },
            extra={
                "references": REFERENCES,
                "source_root_kind": source_root_kind,
                "upstream_release": {"dataset": "PPDS", "version": "1.1.1", "doi": "10.5281/zenodo.24544934"},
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

    Open with `readdata.Release`, verify SHA-256 hashes, and compare quiet-standing COP sway SD
    (`cop_x` ML, `cop_y` AP) and weight-bearing symmetry between younger (`Y`) and older (`O`)
    adults.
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
        -- Quiet-standing COP sway SD (mm) and left-foot load fraction by age group (Y vs O)
        WITH per_trial AS (
            SELECT
                trial,
                stddev_samp(cop_x) AS cop_ml_sd_mm,
                stddev_samp(cop_y) AS cop_ap_sd_mm,
                avg(grf_z_left / grf_z) AS left_load_frac,
                avg(grf_z) AS mean_grf_z_n
            FROM signals
            GROUP BY trial
        )
        SELECT
            s.age_group,
            count(*) AS subjects,
            round(avg(s.age), 1) AS mean_age_yr,
            round(avg(p.cop_ml_sd_mm), 2) AS mean_cop_ml_sd_mm,
            round(avg(p.cop_ap_sd_mm), 2) AS mean_cop_ap_sd_mm,
            round(avg(p.left_load_frac), 3) AS mean_left_load_frac,
            round(avg(p.mean_grf_z_n / (s.mass * 9.80665)), 3) AS mean_grf_bw
        FROM trials AS t
        JOIN subjects AS s USING (subject)
        JOIN per_trial AS p USING (trial)
        GROUP BY s.age_group
        ORDER BY s.age_group
        """,
        engine=query_con,
    )
    return


if __name__ == "__main__":
    app.run()
