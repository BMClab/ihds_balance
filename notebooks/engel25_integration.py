import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="engel25 integration")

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
    # ihds_balance: integration of the `engel25` dataset

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping deposited signal values, sampling rates and coordinate system unchanged. Column
    names use unit-free lowercase `snake_case`, and every modification—along with source units,
    coordinate/axis conventions, and Kinect tracking-loss flags—is recorded in `metadata.json`.

    > Engel D, Greulich RS, Parola A, Vinehout K, Student J, Waldthaler J, Timmermann L, Bremmer F
    > (2025) Sway frequencies may predict postural instability in Parkinson's disease: a novel
    > convolutional neural network approach. *Journal of NeuroEngineering and Rehabilitation*,
    > 22:72. <https://doi.org/10.1186/s12984-025-01570-7>
    >
    > Zenodo dataset v2 (CC BY 4.0): <https://doi.org/10.5281/zenodo.13277579>
    > (concept DOI: <https://doi.org/10.5281/zenodo.8112964>)

    From the repository root:

    ```sh
    uv run marimo edit notebooks/engel25_integration.py
    uv run python notebooks/engel25_integration.py
    uv run python notebooks/engel25_integration.py -- --datasets DIR --out DIR
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Multimodal quiet-standing posturography from **33 participants** (**18 individuals with
    idiopathic Parkinson's disease** ON regular dopaminergic medication, Hoehn & Yahr 1–3, age
    42–75; **15 age-matched healthy controls**, age 49–69), each completing **10 × 30 s trials**
    of barefoot quiet standing with eyes open fixating a stationary central target inside a static
    VR tunnel (**330 trials total**):

    - **Modalities (`RawTimecourses.mat`):**
      - `cop.parquet`: Wii Balance Board center of pressure (`cop_ml`, `cop_ap` in `cm`), complete
        across all **330 trials** (495,000 samples at **50 Hz**).
      - `com.parquet`: Kinect-derived 3D whole-body center of mass (`com_ml`, `com_si`, `com_ap` in
        `m`), complete across **308 trials** (462,000 samples at 50 Hz; 22 trials — 4 HC and 18 PD —
        are all-NaN in source due to Kinect tracking loss on 1–6 limb joints and are omitted from
        `com.parquet` with `trials.has_com = False`).
      - `kinect.parquet`: 25 Microsoft Kinect v2 body joints in 3D (`m`) across all **330 trials**
        (495,000 rows × 75 coordinate columns), preserving finite joint trajectories while mapping
        upstream `NaN` dropout cells to SQL `NULL` (zero `NaN`/`Inf`).
    - **Source preprocessing:** Per Engel et al. (2025), raw Wii Balance Board and Kinect v2
      streams were resampled upstream to **50 Hz** (1,500 samples per 30 s trial) using a symmetric
      Gaussian moving-average filter ($\sigma = 1/60\,\text{s}$). Unlike the derived wavelet
      spectrograms (`Spectrograms.mat`, 3.67 GB, omitted), `RawTimecourses.mat` is **not**
      mean-detrended.
    """)
    return


@app.cell
def _():
    DATASET = "engel25"
    SOURCE_FOLDER = "Engel25"
    REFERENCES = {
        "data": "https://doi.org/10.5281/zenodo.13277579",
        "data_concept": "https://doi.org/10.5281/zenodo.8112964",
        "article": "https://doi.org/10.1186/s12984-025-01570-7",
    }
    METADATA_FILES = ("Data_description.docx",)
    DATA_PATTERNS = {
        "mat": r"RawTimecourses\.mat",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 50
    N_SAMPLES_PER_TRIAL = 1500

    KINECT_JOINTS = (
        "spine_base",
        "spine_mid",
        "neck",
        "head",
        "shoulder_left",
        "elbow_left",
        "wrist_left",
        "hand_left",
        "shoulder_right",
        "elbow_right",
        "wrist_right",
        "hand_right",
        "hip_left",
        "knee_left",
        "ankle_left",
        "foot_left",
        "hip_right",
        "knee_right",
        "ankle_right",
        "foot_right",
        "spine_shoulder",
        "hand_tip_left",
        "thumb_left",
        "hand_tip_right",
        "thumb_right",
    )

    COORDINATE_SYSTEM = {
        "convention": "Wii Balance Board COP (2D, cm) and Microsoft Kinect v2 camera frame (3D, m), source axes unchanged",
        "axes": {
            "cop_ml": "medio-lateral COP displacement on Wii Balance Board, +right (source: *_raw_COPx_all_BL_stim, cm)",
            "cop_ap": "antero-posterior COP displacement on Wii Balance Board, +anterior (source: *_raw_COPy_all_BL_stim, cm)",
            "com_ml": "medio-lateral CoM in Kinect camera frame, +x toward participant right (source: *_raw_COM_all_BL_stim dim 0, m)",
            "com_si": "superior-inferior CoM in Kinect camera frame, +y upward relative to camera at 1.40 m height (dim 1, m)",
            "com_ap": "antero-posterior CoM in Kinect camera frame, +z posterior / away from camera located 2.10 m anterior to participant (dim 2, m)",
            "kinect_*_x": "medio-lateral joint coordinate in Kinect v2 camera frame, +right (m)",
            "kinect_*_y": "superior-inferior joint coordinate in Kinect v2 camera frame, +up (m)",
            "kinect_*_z": "antero-posterior joint coordinate in Kinect v2 camera frame, +posterior / away from camera (m)",
        },
        "origin": "Wii Balance Board center for COP; Kinect v2 depth sensor (2.10 m anterior, 1.40 m height, pitched ~7.5 deg downward) for CoM and joints",
        "notes": (
            "IMPORTANT AP SIGN DIFFERENCE: Wii Balance Board cop_ap increases anteriorly (+anterior), "
            "whereas Kinect v2 com_ap and *_z increase posteriorly (+posterior, away from the anterior "
            "camera; verified empirically: corr(cop_ap, -com_ap) > 0 in 308/308 valid trials, median "
            "r = +0.90). Medio-lateral cop_ml and Kinect com_ml/*_x share +right polarity (corr > 0 in "
            "303/308 trials, median r = +0.83; shoulder_right_x - shoulder_left_x > 0). The Kinect "
            "sensor is pitched ~7.5 deg downward relative to horizontal, so camera +y/+z are slightly "
            "tilted relative to lab vertical/AP. All signals were resampled upstream to 50 Hz (1,500 "
            "samples per 30 s trial) via a symmetric Gaussian moving-average filter (sigma = 1/60 s). "
            "RawTimecourses.mat retains non-detrended positions. Sample timestamps are reconstructed as "
            "sample_index / 50.0 s (0.00..29.98 s) because RawTimecourses.mat stores uniform 50 Hz "
            "arrays without an explicit time vector. Derived Spectrograms.mat (3.67 GB) is omitted as "
            "a non-raw wavelet representation."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Unique group-prefixed, 1-based zero-padded participant ID (hc_01..hc_15, pd_01..pd_18)."},
        "group": {"description": "Clinical cohort ('HC' age-matched healthy control or 'PD' idiopathic Parkinson's disease ON medication)."},
        "source_subject_index": {"description": "1-based index along dimension 0 of the corresponding HC_*/PD_* MATLAB arrays.", "unit": "1"},
        "n_trials": {"description": "Total quiet-standing trials per subject (10).", "unit": "1"},
        "n_valid_com_trials": {"description": "Number of trials with complete non-NaN Kinect-derived CoM (0..10).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_t<01..10>)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "group": {"description": "Clinical cohort ('HC' or 'PD')."},
        "trial_index": {"description": "1-based trial number along dimension 2 of the MATLAB arrays (1..10).", "unit": "1"},
        "condition": {"description": "Static visual baseline condition ('static_vr_tunnel_eyes_open'; source suffix BL_stim)."},
        "n_samples": {"description": "Number of 50 Hz samples in this trial (1,500).", "unit": "1"},
        "has_cop": {"description": "True when complete COP time series is present in cop.parquet (all 330 trials)."},
        "has_com": {"description": "True when complete CoM time series is present in com.parquet (308 trials; False for 22 Kinect-dropout trials)."},
        "has_complete_kinect": {"description": "True when all 25 Kinect joints are finite across all 1,500 frames (308 trials)."},
        "n_kinect_missing_joints": {"description": "Count of Kinect joints (0..25) having at least one missing (NULL) frame in this trial.", "unit": "1"},
        "qc_cop_valid": {"description": "True when WBB COP time series is complete and finite (True for all 330 trials)."},
        "qc_com_valid": {"description": "True when Kinect-derived CoM time series is complete and finite (308 of 330 trials; mirrors has_com)."},
        "qc_recommended_include": {"description": "Default primary-modality (COP) inclusion flag (True for all 330 trials; filter qc_com_valid for CoM analyses)."},
        "qc_reasons": {"description": "List of machine-readable QC caveat tags from catalog/qc_reasons.json (missing_com when Kinect CoM is absent; empty otherwise)."},
    }
    COP_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at 50 Hz (0.00..29.98 s).", "unit": "s"},
        "cop_ml": {
            "description": "Medio-lateral center of pressure from Wii Balance Board (+right).",
            "unit": "cm",
            "axis": "ml",
            "positive_direction": "right",
            "source_name": "*_raw_COPx_all_BL_stim",
        },
        "cop_ap": {
            "description": "Antero-posterior center of pressure from Wii Balance Board (+anterior; opposite to Kinect com_ap/*_z).",
            "unit": "cm",
            "axis": "ap",
            "positive_direction": "anterior",
            "source_name": "*_raw_COPy_all_BL_stim",
        },
    }
    COM_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial (308 trials with valid CoM)."},
        "time": {"description": "Reconstructed elapsed time at 50 Hz (0.00..29.98 s).", "unit": "s"},
        "com_ml": {
            "description": "Medio-lateral whole-body CoM in Kinect camera frame (+right).",
            "unit": "m",
            "axis": "ml",
            "positive_direction": "right",
            "source_name": "*_raw_COM_all_BL_stim[:,:,:,0]",
        },
        "com_si": {
            "description": "Superior-inferior whole-body CoM in Kinect camera frame (+up).",
            "unit": "m",
            "axis": "si",
            "positive_direction": "up",
            "source_name": "*_raw_COM_all_BL_stim[:,:,:,1]",
        },
        "com_ap": {
            "description": "Antero-posterior whole-body CoM in Kinect camera frame (+posterior, away from anterior camera; opposite to WBB cop_ap).",
            "unit": "m",
            "axis": "ap",
            "positive_direction": "posterior",
            "source_name": "*_raw_COM_all_BL_stim[:,:,:,2]",
        },
    }
    KINECT_COLUMN_SPECS: dict[str, dict[str, object]] = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time at 50 Hz (0.00..29.98 s).", "unit": "s"},
    }
    for _j_idx, _j_name in enumerate(KINECT_JOINTS):
        for _ax_idx, (_ax_chr, _ax_code, _ax_desc, _ax_dir) in enumerate(
            [
                ("x", "ml", "medio-lateral", "right"),
                ("y", "si", "superior-inferior", "up"),
                ("z", "ap", "antero-posterior", "posterior"),
            ]
        ):
            KINECT_COLUMN_SPECS[f"{_j_name}_{_ax_chr}"] = {
                "description": f"Kinect v2 joint {_j_idx} ({_j_name}) {_ax_desc} position in camera frame (+{_ax_dir}; NULL where Kinect tracking dropped out).",
                "unit": "m",
                "axis": _ax_code,
                "positive_direction": _ax_dir,
                "source_name": f"*_raw_Kinect_all_BL_stim[:,:,:,{_j_idx},{_ax_idx}]",
            }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Engel25/data/."},
        "role": {"description": "File role in integration ('metadata' or 'mat')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COM_COLUMN_SPECS,
        COORDINATE_SYSTEM,
        COP_COLUMN_SPECS,
        DATASET,
        DATA_PATTERNS,
        KEY,
        KINECT_COLUMN_SPECS,
        KINECT_JOINTS,
        METADATA_FILES,
        N_SAMPLES_PER_TRIAL,
        REFERENCES,
        SAMPLING_RATE_HZ,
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
        ihds.Check.equal("RawTimecourses.mat matched", 1, len(inv.groups["mat"])),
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
    ## 2. Unpack `RawTimecourses.mat` (`subjects`, `trials`, `cop`, `com`, `kinect`)
    """)
    return


@app.cell
def _(KINECT_JOINTS, N_SAMPLES_PER_TRIAL, SAMPLING_RATE_HZ, con, source_dir):
    _mat = scipy.io.loadmat(source_dir / "RawTimecourses.mat")
    _expected_keys = {
        "HC_raw_COPx_all_BL_stim",
        "HC_raw_COPy_all_BL_stim",
        "HC_raw_COM_all_BL_stim",
        "HC_raw_Kinect_all_BL_stim",
        "PD_raw_COPx_all_BL_stim",
        "PD_raw_COPy_all_BL_stim",
        "PD_raw_COM_all_BL_stim",
        "PD_raw_Kinect_all_BL_stim",
    }
    _actual_keys = {k for k in _mat if not k.startswith("__")}

    _time_vec = np.arange(N_SAMPLES_PER_TRIAL, dtype=np.float64) / float(SAMPLING_RATE_HZ)

    _subj_rows: list[dict[str, object]] = []
    _trial_rows: list[dict[str, object]] = []

    _cop_trial_chunks: list[pa.Array] = []
    _cop_time_chunks: list[np.ndarray] = []
    _cop_ml_chunks: list[np.ndarray] = []
    _cop_ap_chunks: list[np.ndarray] = []

    _com_trial_chunks: list[pa.Array] = []
    _com_time_chunks: list[np.ndarray] = []
    _com_ml_chunks: list[np.ndarray] = []
    _com_si_chunks: list[np.ndarray] = []
    _com_ap_chunks: list[np.ndarray] = []

    _kin_trial_chunks: list[pa.Array] = []
    _kin_time_chunks: list[np.ndarray] = []
    _kin_col_chunks: dict[str, list[np.ndarray]] = {
        f"{j}_{ax}": [] for j in KINECT_JOINTS for ax in ("x", "y", "z")
    }
    _partial_com_trials: list[str] = []

    _expected_shapes = {
        "HC_raw_COPx_all_BL_stim": (15, N_SAMPLES_PER_TRIAL, 10),
        "HC_raw_COPy_all_BL_stim": (15, N_SAMPLES_PER_TRIAL, 10),
        "HC_raw_COM_all_BL_stim": (15, N_SAMPLES_PER_TRIAL, 10, 3),
        "HC_raw_Kinect_all_BL_stim": (15, N_SAMPLES_PER_TRIAL, 10, len(KINECT_JOINTS), 3),
        "PD_raw_COPx_all_BL_stim": (18, N_SAMPLES_PER_TRIAL, 10),
        "PD_raw_COPy_all_BL_stim": (18, N_SAMPLES_PER_TRIAL, 10),
        "PD_raw_COM_all_BL_stim": (18, N_SAMPLES_PER_TRIAL, 10, 3),
        "PD_raw_Kinect_all_BL_stim": (18, N_SAMPLES_PER_TRIAL, 10, len(KINECT_JOINTS), 3),
    }
    _actual_shapes = {k: tuple(_mat[k].shape) for k in _expected_shapes if k in _mat}
    _shape_checks = [
        ihds.Check.equal("expected MATLAB arrays present", _expected_keys, _actual_keys),
        ihds.Check.equal("all 8 MATLAB array shapes match expected", _expected_shapes, _actual_shapes),
    ]
    ihds.require(_shape_checks)

    for _grp in ("HC", "PD"):
        _copx = np.asarray(_mat[f"{_grp}_raw_COPx_all_BL_stim"], dtype=np.float64)
        _copy = np.asarray(_mat[f"{_grp}_raw_COPy_all_BL_stim"], dtype=np.float64)
        _com = np.asarray(_mat[f"{_grp}_raw_COM_all_BL_stim"], dtype=np.float64)
        _kin = np.asarray(_mat[f"{_grp}_raw_Kinect_all_BL_stim"], dtype=np.float64)
        _n_subj, _n_t, _n_trials = _copx.shape

        for _s in range(_n_subj):
            _sid = f"{_grp.lower()}_{_s + 1:02d}"
            _n_valid_com = 0
            for _t in range(_n_trials):
                _tid = f"{_sid}_t{_t + 1:02d}"
                _tid_arr = pa.array([_tid] * N_SAMPLES_PER_TRIAL, type=pa.string())

                # COP (always complete)
                _cop_trial_chunks.append(_tid_arr)
                _cop_time_chunks.append(_time_vec)
                _cop_ml_chunks.append(_copx[_s, :, _t])
                _cop_ap_chunks.append(_copy[_s, :, _t])

                # CoM (either all-finite or all-NaN)
                _com_slice = _com[_s, :, _t, :]
                _com_nan_count = int(np.isnan(_com_slice).sum())
                if _com_nan_count == 0:
                    _has_com = True
                    _n_valid_com += 1
                    _com_trial_chunks.append(_tid_arr)
                    _com_time_chunks.append(_time_vec)
                    _com_ml_chunks.append(_com_slice[:, 0])
                    _com_si_chunks.append(_com_slice[:, 1])
                    _com_ap_chunks.append(_com_slice[:, 2])
                elif _com_nan_count == _com_slice.size:
                    _has_com = False
                else:
                    _has_com = False
                    _partial_com_trials.append(_tid)

                # Kinect (25 joints x 3 axes; NaNs mapped to SQL NULL via Arrow validity mask)
                _kin_slice = _kin[_s, :, _t, :, :]  # (1500, 25, 3)
                _missing_joints = int(np.isnan(_kin_slice).any(axis=(0, 2)).sum())
                _kin_trial_chunks.append(_tid_arr)
                _kin_time_chunks.append(_time_vec)
                for _j_idx, _j_name in enumerate(KINECT_JOINTS):
                    for _ax_idx, _ax_chr in enumerate(("x", "y", "z")):
                        _kin_col_chunks[f"{_j_name}_{_ax_chr}"].append(_kin_slice[:, _j_idx, _ax_idx])

                _trial_rows.append(
                    {
                        "trial": _tid,
                        "subject": _sid,
                        "group": _grp,
                        "trial_index": _t + 1,
                        "condition": "static_vr_tunnel_eyes_open",
                        "n_samples": N_SAMPLES_PER_TRIAL,
                        "has_cop": True,
                        "has_com": _has_com,
                        "has_complete_kinect": _missing_joints == 0,
                        "n_kinect_missing_joints": _missing_joints,
                        "qc_cop_valid": True,
                        "qc_com_valid": _has_com,
                        "qc_recommended_include": True,
                        "qc_reasons": [] if _has_com else ["missing_com"],
                    }
                )

            _subj_rows.append(
                {
                    "subject": _sid,
                    "group": _grp,
                    "source_subject_index": _s + 1,
                    "n_trials": _n_trials,
                    "n_valid_com_trials": _n_valid_com,
                }
            )

    _subj_arrow = pa.table(
        {
            "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
            "group": pa.array([r["group"] for r in _subj_rows], type=pa.string()),
            "source_subject_index": pa.array([r["source_subject_index"] for r in _subj_rows], type=pa.int64()),
            "n_trials": pa.array([r["n_trials"] for r in _subj_rows], type=pa.int64()),
            "n_valid_com_trials": pa.array([r["n_valid_com_trials"] for r in _subj_rows], type=pa.int64()),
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
            "group": pa.array([r["group"] for r in _trial_rows], type=pa.string()),
            "trial_index": pa.array([r["trial_index"] for r in _trial_rows], type=pa.int64()),
            "condition": pa.array([r["condition"] for r in _trial_rows], type=pa.string()),
            "n_samples": pa.array([r["n_samples"] for r in _trial_rows], type=pa.int64()),
            "has_cop": pa.array([r["has_cop"] for r in _trial_rows], type=pa.bool_()),
            "has_com": pa.array([r["has_com"] for r in _trial_rows], type=pa.bool_()),
            "has_complete_kinect": pa.array([r["has_complete_kinect"] for r in _trial_rows], type=pa.bool_()),
            "n_kinect_missing_joints": pa.array([r["n_kinect_missing_joints"] for r in _trial_rows], type=pa.int64()),
            "qc_cop_valid": pa.array([r["qc_cop_valid"] for r in _trial_rows], type=pa.bool_()),
            "qc_com_valid": pa.array([r["qc_com_valid"] for r in _trial_rows], type=pa.bool_()),
            "qc_recommended_include": pa.array([r["qc_recommended_include"] for r in _trial_rows], type=pa.bool_()),
            "qc_reasons": pa.array([r["qc_reasons"] for r in _trial_rows], type=pa.list_(pa.string())),
        }
    )
    con.register("_trial_arrow", _trial_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY trial")
    con.unregister("_trial_arrow")
    trials = "trials"

    _cop_arrow = pa.table(
        {
            "trial": pa.chunked_array(_cop_trial_chunks),
            "time": pa.array(np.concatenate(_cop_time_chunks), type=pa.float64()),
            "cop_ml": pa.array(np.concatenate(_cop_ml_chunks), type=pa.float64()),
            "cop_ap": pa.array(np.concatenate(_cop_ap_chunks), type=pa.float64()),
        }
    )
    con.register("_cop_arrow", _cop_arrow)
    con.execute("CREATE OR REPLACE TABLE cop AS SELECT * FROM _cop_arrow ORDER BY trial, time")
    con.unregister("_cop_arrow")
    cop = "cop"

    _com_arrow = pa.table(
        {
            "trial": pa.chunked_array(_com_trial_chunks),
            "time": pa.array(np.concatenate(_com_time_chunks), type=pa.float64()),
            "com_ml": pa.array(np.concatenate(_com_ml_chunks), type=pa.float64()),
            "com_si": pa.array(np.concatenate(_com_si_chunks), type=pa.float64()),
            "com_ap": pa.array(np.concatenate(_com_ap_chunks), type=pa.float64()),
        }
    )
    con.register("_com_arrow", _com_arrow)
    con.execute("CREATE OR REPLACE TABLE com AS SELECT * FROM _com_arrow ORDER BY trial, time")
    con.unregister("_com_arrow")
    com = "com"

    _kin_cols_arrow: dict[str, pa.Array | pa.ChunkedArray] = {
        "trial": pa.chunked_array(_kin_trial_chunks),
        "time": pa.array(np.concatenate(_kin_time_chunks), type=pa.float64()),
    }
    for _cname, _chunks in _kin_col_chunks.items():
        _vec = np.concatenate(_chunks)
        _kin_cols_arrow[_cname] = pa.array(_vec, mask=np.isnan(_vec), type=pa.float64())
    _kin_arrow = pa.table(_kin_cols_arrow)
    con.register("_kin_arrow", _kin_arrow)
    con.execute("CREATE OR REPLACE TABLE kinect AS SELECT * FROM _kin_arrow ORDER BY trial, time")
    con.unregister("_kin_arrow")
    kinect = "kinect"

    _n_com_valid = sum(1 for r in _trial_rows if r["has_com"])
    parse_checks = _shape_checks + [
        ihds.Check.equal("no partially-NaN CoM trials", [], _partial_com_trials),
        ihds.Check.equal("subjects parsed (15 HC + 18 PD)", 33, len(_subj_rows)),
        ihds.Check.equal("trials parsed (33 x 10)", 330, len(_trial_rows)),
        ihds.Check.equal("valid CoM trials (330 - 22 Kinect dropouts)", 308, _n_com_valid),
    ]
    mo.vstack(
        [
            mo.md(
                f"Loaded 330 trials (33 subjects) at 50 Hz: `cop` (495,000 rows), "
                f"`com` ({_n_com_valid * N_SAMPLES_PER_TRIAL:,} rows across {_n_com_valid} valid trials), "
                f"`kinect` (495,000 rows × 75 joint coordinates)."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT \"group\", count(*) AS subjects, sum(n_trials) AS trials, sum(n_valid_com_trials) AS valid_com_trials FROM subjects GROUP BY \"group\" ORDER BY \"group\"").pl(),
        ]
    )
    return com, cop, kinect, parse_checks, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(
    KEY,
    N_SAMPLES_PER_TRIAL,
    SAMPLING_RATE_HZ,
    SUBJECT_KEY,
    TIME,
    com,
    con,
    cop,
    kinect,
    parse_checks,
    sources,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    _com_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE has_com)"
    _n_ap_aligned, _n_ml_aligned, _n_corr_total, _med_r_ap, _med_r_ml = con.sql(
        f"""
        WITH c AS (
            SELECT
                p.{KEY},
                corr(p.cop_ap, -m.com_ap) AS r_ap_aligned,
                corr(p.cop_ml, m.com_ml) AS r_ml_aligned
            FROM {cop} AS p
            JOIN {com} AS m USING ({KEY}, {TIME})
            GROUP BY p.{KEY}
        )
        SELECT
            count(*) FILTER (WHERE r_ap_aligned > 0),
            count(*) FILTER (WHERE r_ml_aligned > 0),
            count(*),
            round(median(r_ap_aligned), 4),
            round(median(r_ml_aligned), 4)
        FROM c
        """
    ).fetchall()[0]
    data_checks = (
        parse_checks
        + [
            ihds.check_counts(
                "table row counts",
                {"subjects": 33, "trials": 330},
                {
                    "subjects": con.sql(f"SELECT count(*) FROM {subjects}").fetchall()[0][0],
                    "trials": con.sql(f"SELECT count(*) FROM {trials}").fetchall()[0][0],
                },
            )
        ]
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, cop)
        + ihds.check_column_names(con, com)
        + ihds.check_column_names(con, kinect)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, cop, KEY, label="cop")
        + ihds.check_keys(con, _com_trials, com, KEY, label="com")
        + ihds.check_keys(con, trials, kinect, KEY, label="kinect")
        + ihds.check_signals(
            con,
            cop,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            samples_per_key=N_SAMPLES_PER_TRIAL,
            start_time=0.0,
            tolerance=1e-9,
            label="cop (50 Hz)",
        )
        + ihds.check_signals(
            con,
            com,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            samples_per_key=N_SAMPLES_PER_TRIAL,
            start_time=0.0,
            tolerance=1e-9,
            label="com (50 Hz)",
        )
        + ihds.check_signals(
            con,
            kinect,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            samples_per_key=N_SAMPLES_PER_TRIAL,
            start_time=0.0,
            tolerance=1e-9,
            allow_nulls=True,
            label="kinect (50 Hz, NULLs on occluded joints)",
        )
        + [
            ihds.Check(
                "AP sign convention verified: corr(cop_ap, -com_ap) > 0 in >= 95% of valid trials",
                f">= 95% of {_n_corr_total}",
                f"{_n_ap_aligned}/{_n_corr_total} (median r={_med_r_ap:+.4f})",
                _n_ap_aligned / _n_corr_total >= 0.95,
            ),
            ihds.Check(
                "ML sign convention verified: corr(cop_ml, com_ml) > 0 in >= 95% of valid trials",
                f">= 95% of {_n_corr_total}",
                f"{_n_ml_aligned}/{_n_corr_total} (median r={_med_r_ml:+.4f})",
                _n_ml_aligned / _n_corr_total >= 0.95,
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
    ## 4. Write

    Nothing is written unless every check above passed. In the editor, writing waits for this
    button: {write_button}
    """)
    return


@app.cell
def _(
    COM_COLUMN_SPECS,
    COORDINATE_SYSTEM,
    COP_COLUMN_SPECS,
    DATASET,
    KEY,
    KINECT_COLUMN_SPECS,
    REFERENCES,
    SAMPLING_RATE_HZ,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    com,
    con,
    cop,
    data_checks,
    inventory_checks,
    kinect,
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
        "ihds_balance notebooks/engel25_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _cop_cols = ihds.column_dictionary(con, cop, COP_COLUMN_SPECS)
    _com_cols = ihds.column_dictionary(con, com, COM_COLUMN_SPECS)
    _kin_cols = ihds.column_dictionary(con, kinect, KINECT_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "time_reconstruction",
            "description": (
                "Reconstructed uniform 50 Hz timestamps (time = sample_index / 50.0 s, 0.00..29.98 s) "
                "from the 1,500-point time dimension of RawTimecourses.mat."
            ),
        },
        {
            "kind": "missing_data_handling",
            "description": (
                "Omitted the 22 all-NaN CoM trials (4 HC, 18 PD) from com.parquet with "
                "trials.has_com = False, and mapped NaN entries in occluded Kinect joints to SQL "
                "NULL in kinect.parquet (preserving all valid joint trajectories)."
            ),
        },
        {
            "kind": "omitted_derived_archive",
            "description": (
                "Omitted Spectrograms.mat (3.67 GB derived wavelet spectrograms) from download and "
                "integration; all trial-resolved time series reside in RawTimecourses.mat."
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
            "cop": ihds.write_parquet(
                con, cop, _sd / "cop.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "com": ihds.write_parquet(
                con, com, _sd / "com.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "kinect": ihds.write_parquet(
                con, kinect, _sd / "kinect.parquet", order_by=[KEY, TIME], metadata=_metadata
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
            producer="ihds_balance notebooks/engel25_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "33 participants (15 age-matched healthy controls HC, 18 Parkinson's disease PD ON medication).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "330 thirty-second quiet-standing eyes-open trials (10 per subject) with modality completeness flags.",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "cop": {
                    "description": f"Wii Balance Board COP (cop_ml, cop_ap in cm; Gaussian-filtered resampled to {SAMPLING_RATE_HZ} Hz, non-detrended) across all 330 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _cop_cols,
                },
                "com": {
                    "description": f"Kinect-derived 3D whole-body CoM (com_ml, com_si, com_ap in m; {SAMPLING_RATE_HZ} Hz) across 308 valid trials (22 Kinect-dropout trials omitted).",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _com_cols,
                },
                "kinect": {
                    "description": f"25 Microsoft Kinect v2 3D joint trajectories (m; {SAMPLING_RATE_HZ} Hz) across all 330 trials, with occluded joints stored as SQL NULL.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _kin_cols,
                },
                "sources": {
                    "description": "Source files RawTimecourses.mat and Data_description.docx with byte size and SHA-256 digest.",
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
        SELECT t."group",
               count(*) AS trials,
               round(avg(c.sd_ml), 3) AS mean_sd_cop_ml_cm,
               round(avg(c.sd_ap), 3) AS mean_sd_cop_ap_cm
        FROM trials AS t
        JOIN (
            SELECT trial,
                   stddev_samp(cop_ml) AS sd_ml,
                   stddev_samp(cop_ap) AS sd_ap
            FROM cop
            GROUP BY trial
        ) AS c USING (trial)
        GROUP BY t."group"
        ORDER BY t."group"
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
