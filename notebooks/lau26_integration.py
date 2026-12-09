import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="lau26 integration")

with app.setup:
    import os
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    import numpy as np
    import pyarrow as pa
    import scipy.io
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `lau26` dataset

    **Integration** gathers all quiet-standing recordings of one dataset into typed, validated
    Parquet tables while keeping deposited signal values, sampling rates (200 Hz kinematics,
    2,000 Hz analog force-plate/EMG), and coordinate conventions unchanged. Column names use
    unit-free lowercase `snake_case`, and every modification—along with source units,
    uncalibrated-ADC caveats, and de-identification exclusions—is recorded in `metadata.json`.

    > Lau K, Fok KL, Lee J, Masani K (2026) Comparison of methods for determining parameters
    > related to ankle joint quasi-stiffness during quiet standing. *PLOS ONE*, 21(4):e0338581.
    > <https://doi.org/10.1371/journal.pone.0338581>
    >
    > University of Toronto Borealis Dataverse (CC0 1.0): <https://doi.org/10.5683/SP3/KUDTGD>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/lau26_integration.py
    uv run python notebooks/lau26_integration.py
    uv run python notebooks/lau26_integration.py -- --datasets DIR --out DIR
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Multimodal quiet-standing biomechanics from **11 healthy young males** (`S01`..`S11`, age
    16–25 years, height 160–187 cm, body mass 56–89 kg), standing barefoot with arms crossed over
    the chest (heel spacing 11% of height, feet turned outward 14°) under **eyes open**
    (`quietopen`) and **eyes closed** (`quietclosed`) conditions (**22 trials**, 130 s per trial):

    - **Included quiet-standing modalities:**
      - `com.parquet` (**200 Hz**, 26,000 samples/trial, 572,000 rows): 3D whole-body center of
        mass (`com_x`, `com_y`, `com_z` in `mm`) computed upstream from a 29-marker Motion Analysis
        Raptor-E modified Helen-Hayes capture.
      - `force_plate.parquet` (**2,000 Hz**, 260,000 samples/trial, 5,720,000 rows): 16 raw ADC
        channels (`ch01`..`ch16`, uncalibrated `int16` counts converted to `float64` verbatim) from
        an AMTI AccuSway ACS-DUAL dual force platform.
      - `emg.parquet` (**2,000 Hz**, 260,000 samples/trial, 5,720,000 rows): 16 raw sEMG ADC
        channels (`emg_ch01`..`emg_ch16`, uncalibrated `int16` counts converted to `float64`
        verbatim).
    - **Documented exclusions & privacy hygiene:**
      - Perturbation (`trial`) and voluntary-sway (`VolunSway`) structs, along with resting
        `EMG.Baseline` and perturbation-apparatus channels (`PAPPS` — a copied static array, and
        8-ch cable `Force`), are omitted under the quiet-standing scope.
      - Source `subject.name` (participant first names) and `experimentDate` (session timestamps)
        are intentionally omitted from `subjects.parquet` for de-identification.
      - Because `subject1..11.mat` do not include force-plate calibration matrices or EMG muscle
        maps, `force_plate` and `emg` channels are explicitly documented as uncalibrated ADC counts.
    """)
    return


@app.cell
def _():
    DATASET = "lau26"
    SOURCE_FOLDER = "Lau26"
    REFERENCES = {
        "data": "https://doi.org/10.5683/SP3/KUDTGD",
        "article": "https://doi.org/10.1371/journal.pone.0338581",
    }
    METADATA_FILES = ("MANIFEST.TXT",)
    DATA_PATTERNS = {
        "mat": r"subject\d+\.mat",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    FS_KIN = 200
    FS_ANC = 2000
    N_KIN = 26000
    N_ANC = 260000

    COORDINATE_SYSTEM = {
        "convention": "Motion Analysis Raptor-E lab coordinates for 3D CoM (mm) and raw uncalibrated ADC counts for dual AMTI force plate and 16-ch sEMG",
        "axes": {
            "com_x": "CoM coordinate axis 0 in Motion Analysis lab frame (mm; larger sway SD suggests x = AP, unconfirmed in MAT metadata)",
            "com_y": "CoM coordinate axis 1 in Motion Analysis lab frame (mm; smaller sway SD suggests y = ML, unconfirmed in MAT metadata)",
            "com_z": "CoM vertical coordinate axis 2 in Motion Analysis lab frame (observed range 855-1,022 mm)",
            "ch01..ch16": "Uncalibrated 16-bit signed ADC counts from dual AMTI AccuSway ACS-DUAL force platform (stored as float64)",
            "emg_ch01..emg_ch16": "Uncalibrated 16-bit signed ADC counts from 16-channel sEMG system (stored as float64)",
        },
        "origin": "Motion Analysis lab origin for CoM; raw ADC zero for force_plate and emg",
        "notes": (
            "Each quietopen / quietclosed recording spans 130 s (26,000 samples at 200 Hz for COM; "
            "260,000 samples at 2,000 Hz for ForcePlate and EMG). Note that Lau et al. (2026) "
            "analyzed 120 s windows from these 130 s captures. Because the Borealis MAT files do "
            "not include force-plate calibration matrices or channel-to-axis/muscle tables, "
            "force_plate and emg are stored verbatim as uncalibrated ADC counts (unit '1')."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Anonymized zero-padded participant identifier (S01..S11; source subject.name omitted for de-identification)."},
        "source_subject_num": {"description": "Original integer subjectNum inside subject*.mat (1..11).", "unit": "1"},
        "sex": {"description": "Biological sex ('M' for all 11 participants per Lau et al. 2026 PLOS ONE)."},
        "age": {"description": "Participant age.", "unit": "a"},
        "height": {"description": "Participant standing height.", "unit": "cm"},
        "weight": {"description": "Participant body mass.", "unit": "kg"},
        "n_trials": {"description": "Number of integrated quiet-standing trials per subject (2: open and closed).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<open|closed>)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "vision": {"description": "Visual condition ('open' from quietopen; 'closed' from quietclosed)."},
        "n_com_samples": {"description": "Number of 200 Hz CoM samples (26,000).", "unit": "1"},
        "n_analog_samples": {"description": "Number of 2,000 Hz force-plate and EMG samples (260,000).", "unit": "1"},
        "source_file": {"description": "Source MAT filename relative to datasets/Lau26/data/."},
        "qc_recommended_include": {"description": "Default inclusion flag for CoM quiet-standing analysis (True for all 22 trials; note raw force_plate/emg channels are uncalibrated ADC counts)."},
        "qc_reasons": {"description": "List of machine-readable QC caveat tags from catalog/qc_reasons.json (empty list for all 22 trials)."},
    }
    COM_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at 200 Hz (0.000..129.995 s).", "unit": "s"},
        "com_x": {"description": "Whole-body CoM X coordinate in lab frame.", "unit": "mm", "source_name": "COM[:, 0]"},
        "com_y": {"description": "Whole-body CoM Y coordinate in lab frame.", "unit": "mm", "source_name": "COM[:, 1]"},
        "com_z": {"description": "Whole-body CoM vertical Z coordinate in lab frame.", "unit": "mm", "axis": "si", "source_name": "COM[:, 2]"},
    }
    FP_COLUMN_SPECS: dict[str, dict[str, object]] = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at 2,000 Hz (0.0000..129.9995 s).", "unit": "s"},
    }
    for _i in range(1, 17):
        FP_COLUMN_SPECS[f"ch{_i:02d}"] = {
            "description": f"Uncalibrated AMTI AccuSway ACS-DUAL ADC channel {_i} (int16 counts stored verbatim as float64).",
            "unit": "1",
            "source_name": f"ForcePlate[:, {_i - 1}]",
        }
    EMG_COLUMN_SPECS: dict[str, dict[str, object]] = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at 2,000 Hz (0.0000..129.9995 s).", "unit": "s"},
    }
    for _i in range(1, 17):
        EMG_COLUMN_SPECS[f"emg_ch{_i:02d}"] = {
            "description": f"Uncalibrated sEMG ADC channel {_i} (int16 counts stored verbatim as float64).",
            "unit": "1",
            "source_name": f"EMG[:, {_i - 1}]",
        }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Lau26/data/."},
        "role": {"description": "File role in integration ('metadata' or 'mat')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COM_COLUMN_SPECS,
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        EMG_COLUMN_SPECS,
        FP_COLUMN_SPECS,
        FS_ANC,
        FS_KIN,
        KEY,
        METADATA_FILES,
        N_ANC,
        N_KIN,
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
    ## 1. Source files
    """)
    return


@app.cell
def _(DATA_PATTERNS, METADATA_FILES, con, source_dir):
    inv = ihds.inventory(
        source_dir,
        metadata=METADATA_FILES,
        data_patterns=DATA_PATTERNS,
    )
    inventory_checks = inv.checks() + [
        ihds.Check.equal("subject MAT files matched", 11, len(inv.groups["mat"])),
    ]
    sources = ihds.source_manifest(con, inv)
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
    ## 2. Extract quiet standing from `subject1..11.mat` (`subjects`, `trials`, `com`, `force_plate`, `emg`)
    """)
    return


@app.cell
def _(FS_ANC, FS_KIN, N_ANC, N_KIN, con, source_dir):
    _t_kin = np.arange(N_KIN, dtype=np.float64) / float(FS_KIN)
    _t_anc = np.arange(N_ANC, dtype=np.float64) / float(FS_ANC)

    _subj_rows: list[dict[str, object]] = []
    _trial_rows: list[dict[str, object]] = []

    _com_trial_chunks: list[pa.Array] = []
    _com_time_chunks: list[np.ndarray] = []
    _com_cols: list[list[np.ndarray]] = [[] for _ in range(3)]

    _fp_trial_chunks: list[pa.Array] = []
    _fp_time_chunks: list[np.ndarray] = []
    _fp_cols: list[list[np.ndarray]] = [[] for _ in range(16)]

    _emg_trial_chunks: list[pa.Array] = []
    _emg_time_chunks: list[np.ndarray] = []
    _emg_cols: list[list[np.ndarray]] = [[] for _ in range(16)]

    _bad_rates: list[str] = []
    _bad_shapes: list[str] = []

    for _s_idx in range(1, 12):
        _fname = f"subject{_s_idx}.mat"
        _sub = scipy.io.loadmat(source_dir / _fname, simplify_cells=True)["subject"]
        _sid = f"S{_s_idx:02d}"
        if int(_sub["fsKIN"]) != FS_KIN or int(_sub["fsANC"]) != FS_ANC:
            _bad_rates.append(f"{_sid}: fsKIN={_sub['fsKIN']}, fsANC={_sub['fsANC']}")
        _subj_n_trials = 0
        for _mat_key, _vis in (("quietopen", "open"), ("quietclosed", "closed")):
            _tid = f"{_sid}_{_vis}"
            _rec = _sub[_mat_key]
            _com = np.asarray(_rec["COM"], dtype=np.float64)
            _fp = np.asarray(_rec["ForcePlate"], dtype=np.float64)
            _emg = np.asarray(_rec["EMG"], dtype=np.float64)
            if _com.shape != (N_KIN, 3) or _fp.shape != (N_ANC, 16) or _emg.shape != (N_ANC, 16):
                _bad_shapes.append(f"{_tid}: COM={_com.shape}, FP={_fp.shape}, EMG={_emg.shape}")
                continue
            _subj_n_trials += 1

            _com_trial_chunks.append(pa.array([_tid] * N_KIN, type=pa.string()))
            _com_time_chunks.append(_t_kin)
            for _c in range(3):
                _com_cols[_c].append(_com[:, _c].copy())

            _tid_anc = pa.array([_tid] * N_ANC, type=pa.string())
            _fp_trial_chunks.append(_tid_anc)
            _fp_time_chunks.append(_t_anc)
            for _c in range(16):
                _fp_cols[_c].append(_fp[:, _c].copy())

            _emg_trial_chunks.append(_tid_anc)
            _emg_time_chunks.append(_t_anc)
            for _c in range(16):
                _emg_cols[_c].append(_emg[:, _c].copy())

            _trial_rows.append(
                {
                    "trial": _tid,
                    "subject": _sid,
                    "vision": _vis,
                    "n_com_samples": N_KIN,
                    "n_analog_samples": N_ANC,
                    "source_file": _fname,
                    "qc_recommended_include": True,
                    "qc_reasons": [],
                }
            )
        _subj_rows.append(
            {
                "subject": _sid,
                "source_subject_num": int(_sub["subjectNum"]),
                "sex": "M",  # all 11 participants are male per Lau et al. (2026) PLOS ONE (not stored in MAT struct)
                "age": float(_sub["age"]),
                "height": float(_sub["height"]),
                "weight": float(_sub["weight"]),
                "n_trials": _subj_n_trials,
            }
        )

    _subj_arrow = pa.table(
        {
            "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
            "source_subject_num": pa.array([r["source_subject_num"] for r in _subj_rows], type=pa.int64()),
            "sex": pa.array([r["sex"] for r in _subj_rows], type=pa.string()),
            "age": pa.array([r["age"] for r in _subj_rows], type=pa.float64()),
            "height": pa.array([r["height"] for r in _subj_rows], type=pa.float64()),
            "weight": pa.array([r["weight"] for r in _subj_rows], type=pa.float64()),
            "n_trials": pa.array([r["n_trials"] for r in _subj_rows], type=pa.int64()),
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
            "vision": pa.array([r["vision"] for r in _trial_rows], type=pa.string()),
            "n_com_samples": pa.array([r["n_com_samples"] for r in _trial_rows], type=pa.int64()),
            "n_analog_samples": pa.array([r["n_analog_samples"] for r in _trial_rows], type=pa.int64()),
            "source_file": pa.array([r["source_file"] for r in _trial_rows], type=pa.string()),
            "qc_recommended_include": pa.array([r["qc_recommended_include"] for r in _trial_rows], type=pa.bool_()),
            "qc_reasons": pa.array([r["qc_reasons"] for r in _trial_rows], type=pa.list_(pa.string())),
        }
    )
    con.register("_trial_arrow", _trial_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY trial")
    con.unregister("_trial_arrow")
    trials = "trials"

    _com_arrow = pa.table(
        {
            "trial": pa.chunked_array(_com_trial_chunks),
            "time": pa.array(np.concatenate(_com_time_chunks), type=pa.float64()),
            "com_x": pa.array(np.concatenate(_com_cols[0]), type=pa.float64()),
            "com_y": pa.array(np.concatenate(_com_cols[1]), type=pa.float64()),
            "com_z": pa.array(np.concatenate(_com_cols[2]), type=pa.float64()),
        }
    )
    con.register("_com_arrow", _com_arrow)
    con.execute("CREATE OR REPLACE TABLE com AS SELECT * FROM _com_arrow ORDER BY trial, time")
    con.unregister("_com_arrow")
    com = "com"

    _fp_arrow = pa.table(
        {
            "trial": pa.chunked_array(_fp_trial_chunks),
            "time": pa.array(np.concatenate(_fp_time_chunks), type=pa.float64()),
            **{f"ch{i + 1:02d}": pa.array(np.concatenate(_fp_cols[i]), type=pa.float64()) for i in range(16)},
        }
    )
    con.register("_fp_arrow", _fp_arrow)
    con.execute("CREATE OR REPLACE TABLE force_plate AS SELECT * FROM _fp_arrow ORDER BY trial, time")
    con.unregister("_fp_arrow")
    force_plate = "force_plate"

    _emg_arrow = pa.table(
        {
            "trial": pa.chunked_array(_emg_trial_chunks),
            "time": pa.array(np.concatenate(_emg_time_chunks), type=pa.float64()),
            **{f"emg_ch{i + 1:02d}": pa.array(np.concatenate(_emg_cols[i]), type=pa.float64()) for i in range(16)},
        }
    )
    con.register("_emg_arrow", _emg_arrow)
    con.execute("CREATE OR REPLACE TABLE emg AS SELECT * FROM _emg_arrow ORDER BY trial, time")
    con.unregister("_emg_arrow")
    emg = "emg"

    parse_checks = [
        ihds.Check.equal("unexpected sampling rates", [], _bad_rates),
        ihds.Check.equal("unexpected array shapes", [], _bad_shapes),
        ihds.Check.equal("subjects parsed", 11, len(_subj_rows)),
        ihds.Check.equal("quiet-standing trials parsed (11 x 2)", 22, len(_trial_rows)),
    ]
    mo.vstack(
        [
            mo.md(
                "Loaded 22 quiet-standing trials (11 subjects): `com` (572,000 rows @ 200 Hz), "
                "`force_plate` (5,720,000 rows @ 2,000 Hz), `emg` (5,720,000 rows @ 2,000 Hz)."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT * FROM subjects ORDER BY subject").pl(),
        ]
    )
    return com, emg, force_plate, parse_checks, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(
    FS_ANC,
    FS_KIN,
    KEY,
    N_ANC,
    N_KIN,
    SUBJECT_KEY,
    TIME,
    com,
    con,
    emg,
    force_plate,
    parse_checks,
    sources,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    data_checks = (
        parse_checks
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, com)
        + ihds.check_column_names(con, force_plate)
        + ihds.check_column_names(con, emg)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, com, KEY, label="com")
        + ihds.check_keys(con, trials, force_plate, KEY, label="force_plate")
        + ihds.check_keys(con, trials, emg, KEY, label="emg")
        + ihds.check_signals(
            con,
            com,
            key=KEY,
            time=TIME,
            sampling_rate=FS_KIN,
            samples_per_key=N_KIN,
            start_time=0.0,
            tolerance=1e-9,
            label="com (200 Hz)",
        )
        + ihds.check_signals(
            con,
            force_plate,
            key=KEY,
            time=TIME,
            sampling_rate=FS_ANC,
            samples_per_key=N_ANC,
            start_time=0.0,
            tolerance=1e-9,
            label="force_plate (2000 Hz)",
        )
        + ihds.check_signals(
            con,
            emg,
            key=KEY,
            time=TIME,
            sampling_rate=FS_ANC,
            samples_per_key=N_ANC,
            start_time=0.0,
            tolerance=1e-9,
            label="emg (2000 Hz)",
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
    COM_COLUMN_SPECS,
    COORDINATE_SYSTEM,
    DATASET,
    EMG_COLUMN_SPECS,
    FP_COLUMN_SPECS,
    FS_ANC,
    FS_KIN,
    KEY,
    REFERENCES,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    com,
    con,
    data_checks,
    emg,
    force_plate,
    inventory_checks,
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
        "ihds_balance notebooks/lau26_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _com_cols = ihds.column_dictionary(con, com, COM_COLUMN_SPECS)
    _fp_cols = ihds.column_dictionary(con, force_plate, FP_COLUMN_SPECS)
    _emg_cols = ihds.column_dictionary(con, emg, EMG_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "task_subsetting",
            "description": (
                "Extracted quietopen and quietclosed structs only; excluded perturbation trials "
                "(trial), voluntary-sway trials (VolunSway), resting EMG.Baseline, and perturbation-apparatus "
                "channels (copied static PAPPS array, 8-ch cable Force)."
            ),
        },
        {
            "kind": "deidentification",
            "description": (
                "Omitted participant first names (subject.name) and session timestamps "
                "(experimentDate) from subjects.parquet; assigned anonymous IDs S01..S11."
            ),
        },
        {
            "kind": "type_widening_and_time_reconstruction",
            "description": (
                "Widened int16 ADC force_plate and emg channels verbatim to float64 per repository "
                "Parquet standard and reconstructed uniform timestamps (sample_index / 200.0 s for "
                "com; sample_index / 2000.0 s for force_plate and emg)."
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
            "com": ihds.write_parquet(
                con, com, _sd / "com.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "force_plate": ihds.write_parquet(
                con, force_plate, _sd / "force_plate.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "emg": ihds.write_parquet(
                con, emg, _sd / "emg.parquet", order_by=[KEY, TIME], metadata=_metadata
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
            producer="ihds_balance notebooks/lau26_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "11 healthy young male participants (S01..S11; de-identified).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "22 quiet-standing 130 s trials (11 subjects x eyes open/closed).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "com": {
                    "description": f"3D whole-body CoM (mm) from 29-marker Motion Analysis Raptor-E at {FS_KIN} Hz across all 22 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": FS_KIN,
                    "columns": _com_cols,
                },
                "force_plate": {
                    "description": f"Uncalibrated 16-channel AMTI AccuSway ACS-DUAL ADC counts at {FS_ANC} Hz across all 22 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": FS_ANC,
                    "columns": _fp_cols,
                },
                "emg": {
                    "description": f"Uncalibrated 16-channel sEMG ADC counts at {FS_ANC} Hz across all 22 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": FS_ANC,
                    "columns": _emg_cols,
                },
                "sources": {
                    "description": "All 11 Borealis subject*.mat files and MANIFEST.TXT with byte size and SHA-256 digest.",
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
        SELECT t.vision,
               count(*) AS trials,
               round(avg(c.sd_x), 2) AS mean_sd_com_x_mm,
               round(avg(c.sd_y), 2) AS mean_sd_com_y_mm
        FROM trials AS t
        JOIN (
            SELECT trial,
                   stddev_samp(com_x) AS sd_x,
                   stddev_samp(com_y) AS sd_y
            FROM com
            GROUP BY trial
        ) AS c USING (trial)
        GROUP BY t.vision
        ORDER BY t.vision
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
