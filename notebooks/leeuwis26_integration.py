import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="leeuwis26 integration")

with app.setup:
    import io
    import os
    import struct
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    import numpy as np
    import openpyxl
    import pyarrow as pa
    import scipy.io
    from readdata import Release
    from scipy.io.matlab._mio5 import MatFile5Reader
    from scipy.io.matlab._mio5_params import MatlabOpaque

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `leeuwis26` dataset

    **Integration** gathers all static-baseline balance recordings of `leeuwis26` into typed,
    validated Parquet tables while keeping raw signal values, sampling rates (1,000 Hz force/COP/
    EMG, 100 Hz optical markers), and coordinate conventions unchanged. Column names use unit-free
    lowercase `snake_case`, and every modification—along with source units, coordinate/axis
    conventions, and excluded dynamic conditions—is recorded in `metadata.json`.

    > Leeuwis M et al. (2026) Energetic cost of weight shifting and asymmetric weight-bearing
    > during standing in humans. *Journal of Applied Physiology*.
    > <https://doi.org/10.1152/japplphysiol.00294.2026>
    >
    > DataverseNL dataset v2.1 (CC BY 4.0): <https://doi.org/10.34894/IB09YA>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/leeuwis26_integration.py
    uv run python notebooks/leeuwis26_integration.py
    uv run python notebooks/leeuwis26_integration.py -- --datasets DIR --out DIR
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Synchronized force-plate, bilateral lower-limb sEMG, and 16-marker Qualisys optical motion
    capture from **20 healthy young adults** (`S04`..`S24`, excluding `S10`; age, sex, height,
    weight, ankle height, and hip width from `Participantinfo.xlsx`). Participants completed three
    randomized 3-minute standing conditions (`B` static symmetric baseline, `S` periodic lateral
    weight shifting, `A` asymmetric leg switching).

    - **Included static-baseline subset (`cond == 'B'`, 20 trials × 190 s):**
      - `grf.parquet` (**1,000 Hz**, 190,000 samples/trial, 3,800,000 rows, 0 NaNs): force (`fx`,
        `fy`, `fz` in `N`, action on plate with `fz < 0`), moment (`mx`, `my`, `mz` in `N.m`), and
        center of pressure (`cop_x` AP, `cop_y` ML, `cop_z` vertical in `mm`, in the Qualisys lab frame).
      - `emg.parquet` (**1,000 Hz**, 190,000 samples/trial, 3,800,000 rows): bilateral medial
        gastrocnemius and soleus QTM analog input (`emg_gas_r`, `emg_sol_r`, `emg_gas_l`,
        `emg_sol_l` in `V`, unknown amplifier gain & DC offset). Upstream `preprocess_data.m`
        zero-filled trailing all-NaN analog rows (`48` samples at the end of 19 trials and `8,957`
        samples from `181.043 s` in `S07_baseline`, treated as fill by upstream `main.m`); those
        trailing all-zero fill rows are decoded back to SQL `NULL` and counted in
        `trials.n_emg_zero_filled` / `trials.emg_valid_until_s`.
      - `markers.parquet` (**100 Hz**, 19,000 samples/trial, 380,000 rows): 16 labeled Qualisys
        markers (`racr`, `lacr`, `rasi`, `lasi`, `rlfc`, `rlmal`, `rcal`, `rmt2`, `llfc`, `llmal`,
        `lcal`, `lmt2`, `rlel`, `llel`, `rfa_ulna`, `lfa_ulna` in `mm`; 10 occluded marker slices
        stored cleanly as SQL `NULL`). Preserves verbatim source `time` (`linspace(0, 189.999, 19000)`,
        step `0.0100004737 s`) alongside integer `frame` (`0..18999`) and `time_aligned = frame / 100`
        matching upstream `main.m:251` (`k <-> 10k` alignment with 1,000 Hz analog samples).
    - **Documented exclusions:** Dynamic conditions `S` (shifting) and `A` (asymmetric) are
      excluded under `ihds_balance`'s quiet-standing scope; breath-by-breath metabolic calorimetry
      (`T_Met`) and unused `SVS` channel are omitted as non-sway channels. Per `main.m`, raw files
      span 190 s (`0..189.999 s`) with `t <= 180 s` analyzed in the manuscript (`qc_window_start_s = 0.0`,
      `qc_window_end_s = 180.0`); the full 190 s raw baseline capture is preserved verbatim.
    """)
    return


@app.cell
def _():
    DATASET = "leeuwis26"
    SOURCE_FOLDER = "Leeuwis26"
    REFERENCES = {
        "data": "https://doi.org/10.34894/IB09YA",
        "article": "https://doi.org/10.1152/japplphysiol.00294.2026",
    }
    METADATA_FILES = (
        "README.md",
        "Participantinfo.xlsx",
        "main.m",
        "preprocess_data.m",
        "runStatistics.m",
    )
    DATA_PATTERNS = {
        "mat": r"Measurements\.mat",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    FS_QTM = 1000
    FS_TRAJ = 100
    N_QTM = 190000
    N_TRAJ = 19000

    MARKER_MAP = (
        ("RACR", "racr"),
        ("LACR", "lacr"),
        ("RASI", "rasi"),
        ("LASI", "lasi"),
        ("RLFC", "rlfc"),
        ("RLMAL", "rlmal"),
        ("RCAL", "rcal"),
        ("RMT2", "rmt2"),
        ("LLFC", "llfc"),
        ("LLMAL", "llmal"),
        ("LCAL", "lcal"),
        ("LMT2", "lmt2"),
        ("RLEL", "rlel"),
        ("LLEL", "llel"),
        ("RFAulna", "rfa_ulna"),
        ("LFAulna", "lfa_ulna"),
    )

    COORDINATE_SYSTEM = {
        "convention": (
            "Right-handed Qualisys lab frame empirically verified from markers and force-plate moments: "
            "+x anterior (RMT2 - RCAL x = +174..+226 mm), +y left, +z up. "
            "Force channels are action on the plate (fz < 0 under gravity)."
        ),
        "handedness": "right",
        "axes": {
            "fx": "antero-posterior force applied to plate (+x anterior, N)",
            "fy": "medio-lateral force applied to plate (+y left, N)",
            "fz": "vertical force applied to plate (action on plate: negative under downward load, N)",
            "mx": "moment about AP x-axis (N.m)",
            "my": "moment about ML y-axis (N.m)",
            "mz": "moment about vertical z-axis (N.m)",
            "cop_x": "antero-posterior center of pressure in Qualisys lab frame (+x anterior; cop_x ~= 198 + 1000*(-my/fz), mm)",
            "cop_y": "medio-lateral center of pressure in Qualisys lab frame (+y left; cop_y ~= 299.5 + 1000*(mx/fz), mm)",
            "cop_z": "vertical center of pressure in Qualisys lab frame (mm)",
            "*_x": "marker antero-posterior coordinate in Qualisys lab frame (+x anterior, mm)",
            "*_y": "marker medio-lateral coordinate in Qualisys lab frame (+y left, mm)",
            "*_z": "marker vertical coordinate in Qualisys lab frame (+z up, mm)",
        },
        "origin": "Qualisys laboratory origin (plate center near x ~= 198 mm, y ~= 299.5 mm; source coordinates unchanged)",
        "notes": (
            "Raw synchronized T_qtm (1,000 Hz, 190 s) and T_trajectories (100 Hz, 190 s) tables "
            "decoded directly from MATLAB MCOS v4 Measurements.mat (Baseline 'B' condition only). "
            "Per main.m:251, marker frame k (0..18999) aligns with analog sample 10*k (time_aligned = frame/100); "
            "source markers.time was generated upstream via linspace(0, 189.999, 19000) (dt = 0.0100004737 s, "
            "drifting up to 9 ms from analog time). Trailing all-zero EMG fill rows created by upstream "
            "preprocess_data.m (48 rows in 19 trials, 8,957 rows in S07_baseline) are mapped back to SQL NULL."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant identifier from Participantinfo.xlsx and Measurements.mat (S04..S24, excluding S10)."},
        "age": {"description": "Participant age.", "unit": "a", "source_name": "Age"},
        "sex": {"description": "Participant sex ('M' or 'F').", "source_name": "Sex"},
        "height": {"description": "Participant standing height.", "unit": "m", "source_name": "Length"},
        "weight": {"description": "Participant body mass.", "unit": "kg", "source_name": "Weight"},
        "ankle_height": {"description": "Ankle height from Participantinfo.xlsx.", "unit": "cm", "source_name": "Ankle height"},
        "hip_width": {"description": "Hip width from Participantinfo.xlsx.", "unit": "cm", "source_name": "HipWidth"},
        "n_trials": {"description": "Number of integrated baseline quiet-standing trials per participant (1).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_baseline)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "condition": {"description": "Standing condition ('baseline', source cond = 'B')."},
        "source_trial_name": {"description": "Original trialName label inside Measurements.mat (e.g., T02, T09, T10)."},
        "n_qtm_samples": {"description": "Number of 1,000 Hz GRF/COP/EMG samples (190,000).", "unit": "1"},
        "n_marker_samples": {"description": "Number of 100 Hz marker samples (19,000).", "unit": "1"},
        "n_occluded_markers": {"description": "Count of markers (0..16) having at least one missing (NULL) frame in this trial (not frame count).", "unit": "1"},
        "total_occluded_marker_frames": {"description": "Total (marker, frame) pairs with missing (NULL) coordinates across all 16 markers.", "unit": "1"},
        "max_marker_missing_frac": {"description": "Maximum fraction of occluded frames on any single marker in this trial (0..1).", "unit": "1"},
        "n_emg_zero_filled": {"description": "Count of trailing all-zero EMG fill rows (from upstream preprocess_data.m) mapped to SQL NULL.", "unit": "1"},
        "emg_valid_until_s": {"description": "Timestamp of last valid (non-zero-filled) EMG sample.", "unit": "s"},
        "qc_window_start_s": {"description": "Recommended quiet-standing analysis window start (per main.m 0..180 s window).", "unit": "s"},
        "qc_window_end_s": {"description": "Recommended quiet-standing analysis window end (180.0 s, safely before trailing EMG fill).", "unit": "s"},
        "qc_recommended_include": {"description": "True when trial is suitable for standard quiet-standing analysis within [qc_window_start_s, qc_window_end_s]."},
        "qc_reasons": {"description": "Machine-readable QC notes for this trial (e.g., emg_trailing_zero_fill, marker_occlusion)."},
    }
    GRF_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Source elapsed time vector at 1,000 Hz (0.000..189.999 s).", "unit": "s"},
        "fx": {"description": "AP force channel (+x anterior, action on plate).", "unit": "N", "axis": "ap", "positive_direction": "anterior", "source_name": "Force[:, 0]"},
        "fy": {"description": "ML force channel (+y left, action on plate).", "unit": "N", "axis": "ml", "positive_direction": "left", "source_name": "Force[:, 1]"},
        "fz": {"description": "Vertical force channel (action on plate, negative under gravity).", "unit": "N", "axis": "si", "positive_direction": "up", "source_name": "Force[:, 2]"},
        "mx": {"description": "Moment about x-axis.", "unit": "N.m", "axis": "ap", "source_name": "Moment[:, 0]"},
        "my": {"description": "Moment about y-axis.", "unit": "N.m", "axis": "ml", "source_name": "Moment[:, 1]"},
        "mz": {"description": "Moment about z-axis.", "unit": "N.m", "axis": "si", "source_name": "Moment[:, 2]"},
        "cop_x": {"description": "AP center of pressure in lab frame (+x anterior).", "unit": "mm", "axis": "ap", "positive_direction": "anterior", "source_name": "COP[:, 0]"},
        "cop_y": {"description": "ML center of pressure in lab frame (+y left).", "unit": "mm", "axis": "ml", "positive_direction": "left", "source_name": "COP[:, 1]"},
        "cop_z": {"description": "Vertical center of pressure in lab frame.", "unit": "mm", "axis": "si", "source_name": "COP[:, 2]"},
    }
    EMG_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Source elapsed time vector at 1,000 Hz (0.000..189.999 s).", "unit": "s"},
        "emg_gas_r": {
            "description": "Right medial gastrocnemius QTM analog input (unknown amplifier gain, DC offset; trailing upstream zero-fill mapped to NULL).",
            "unit": "V",
            "unit_status": "amplifier_output",
            "qc_note": "Uncalibrated QTM analog voltage with per-channel DC offset (53-93 mV); trailing preprocess_data.m zero-fill converted to NULL.",
            "source_name": "EMG_GASR",
        },
        "emg_sol_r": {
            "description": "Right soleus QTM analog input (unknown amplifier gain, DC offset; trailing upstream zero-fill mapped to NULL).",
            "unit": "V",
            "unit_status": "amplifier_output",
            "qc_note": "Uncalibrated QTM analog voltage with per-channel DC offset (53-93 mV); trailing preprocess_data.m zero-fill converted to NULL.",
            "source_name": "EMG_SOLR",
        },
        "emg_gas_l": {
            "description": "Left medial gastrocnemius QTM analog input (unknown amplifier gain, DC offset; trailing upstream zero-fill mapped to NULL).",
            "unit": "V",
            "unit_status": "amplifier_output",
            "qc_note": "Uncalibrated QTM analog voltage with per-channel DC offset (53-93 mV); trailing preprocess_data.m zero-fill converted to NULL.",
            "source_name": "EMG_GASL",
        },
        "emg_sol_l": {
            "description": "Left soleus QTM analog input (unknown amplifier gain, DC offset; trailing upstream zero-fill mapped to NULL).",
            "unit": "V",
            "unit_status": "amplifier_output",
            "qc_note": "Uncalibrated QTM analog voltage with per-channel DC offset (53-93 mV); trailing preprocess_data.m zero-fill converted to NULL.",
            "source_name": "EMG_SOLL",
        },
    }
    MARKER_COLUMN_SPECS: dict[str, dict[str, object]] = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "frame": {"description": "0-based optical frame index (0..18999); aligns with 1,000 Hz analog sample 10*frame per main.m:251.", "unit": "1"},
        "time": {"description": "Verbatim source time vector from Measurements.mat (linspace(0, 189.999, 19000), dt = 0.0100004737 s).", "unit": "s"},
        "time_aligned": {"description": "Exact 100 Hz time aligned to 1,000 Hz analog clock (frame / 100.0 = 0.00..189.99 s).", "unit": "s"},
    }
    for _src_m, _dst_m in MARKER_MAP:
        for _ax_idx, (_ax_chr, _ax_code, _pos_dir) in enumerate(
            (("x", "ap", "anterior"), ("y", "ml", "left"), ("z", "si", "up"))
        ):
            MARKER_COLUMN_SPECS[f"{_dst_m}_{_ax_chr}"] = {
                "description": f"Qualisys marker {_src_m} {_ax_chr.upper()} position (NULL where occluded).",
                "unit": "mm",
                "axis": _ax_code,
                "positive_direction": _pos_dir,
                "source_name": f"{_src_m}[:, {_ax_idx}]",
            }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Leeuwis26/data/."},
        "role": {"description": "File role in integration ('metadata' or 'mat')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        EMG_COLUMN_SPECS,
        FS_QTM,
        FS_TRAJ,
        GRF_COLUMN_SPECS,
        KEY,
        MARKER_COLUMN_SPECS,
        MARKER_MAP,
        METADATA_FILES,
        N_QTM,
        N_TRAJ,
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
        ihds.Check.equal("Measurements.mat matched", 1, len(inv.groups["mat"])),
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
    ## 2. Decode MATLAB MCOS `Measurements.mat` Baseline trials (`subjects`, `trials`, `grf`, `emg`, `markers`)
    """)
    return


@app.cell
def _(FS_TRAJ, MARKER_MAP, N_QTM, N_TRAJ, con, source_dir):
    def _decode_matlab_string(arr: np.ndarray) -> list[str | None]:
        raw = arr.astype("<u8", copy=False).tobytes()
        u64 = np.frombuffer(raw, dtype="<u8")
        ndims = int(u64[1])
        dims = [int(u64[2 + i]) for i in range(ndims)]
        n = int(np.prod(dims))
        lengths = [int(u64[2 + ndims + i]) for i in range(n)]
        pos = (2 + ndims + n) * 8
        out: list[str | None] = []
        for ln in lengths:
            if ln >= 0x8000000000000000:
                out.append(None)
            else:
                out.append(raw[pos : pos + ln * 2].decode("utf-16-le"))
                pos += ln * 2
        return out

    def _parse_measurements_mcos(mat_path: Path) -> dict[str, object]:
        with mat_path.open("rb") as _fh:
            _hdr_bytes = _fh.read(128)
        if len(_hdr_bytes) < 128 or _hdr_bytes[126:128] != b"IM":
            raise ValueError(f"Expected little-endian MAT v5 ('IM') header in {mat_path.name}")
        m = scipy.io.loadmat(mat_path, mat_dtype=False, squeeze_me=False)
        fw = m["__function_workspace__"].tobytes()
        buf = io.BytesIO(b"MATLAB 5.0 MAT-file".ljust(124, b" ") + b"\x00\x01IM" + fw[8:])
        reader = MatFile5Reader(buf, mat_dtype=False, squeeze_me=False)
        reader.initialize_read()
        buf.seek(128)
        hdr, _ = reader.read_var_header()
        root = reader.read_var_array(hdr)
        cells = root["MCOS"][0, 0][0][2]
        meta = cells.flat[0].tobytes()

        _, nstr = struct.unpack_from("<II", meta, 0)
        offs = struct.unpack_from("<8I", meta, 8)
        pos = 40
        strs = [""]
        for _ in range(nstr):
            end = meta.index(b"\x00", pos)
            strs.append(meta[pos:end].decode("utf-8", errors="replace"))
            pos = end + 1

        classes: list[str | None] = [None]
        p = offs[0] + 16
        while p + 16 <= offs[1]:
            _, cls_id, _, _ = struct.unpack_from("<4I", meta, p)
            classes.append(strs[cls_id])
            p += 16

        def _parse_blocks(start_off: int, end_off: int) -> list[dict[str, object] | None]:
            blocks: list[dict[str, object] | None] = [None]
            pp = start_off + 8
            while pp + 4 <= end_off:
                n_props = struct.unpack_from("<I", meta, pp)[0]
                pp += 4
                d: dict[str, object] = {}
                for _ in range(n_props):
                    name_id, val_type, val = struct.unpack_from("<3I", meta, pp)
                    pp += 12
                    pname = strs[name_id]
                    if val_type == 0:
                        d[pname] = strs[val] if 0 < val < len(strs) else val
                    elif val_type == 1:
                        d[pname] = cells.flat[val + 2]
                    else:
                        d[pname] = val
                if pp % 8 != 0:
                    pp += 8 - (pp % 8)
                blocks.append(d)
            return blocks

        saveobj_props = _parse_blocks(offs[1], offs[2])
        obj_props = _parse_blocks(offs[3], offs[4])
        cls_defaults = _parse_blocks(offs[4], offs[5])

        objects: list[tuple[str | None, dict[str, object]] | None] = [None]
        p = offs[2] + 24
        while p + 24 <= offs[3]:
            cls_idx, _, _, save_idx, norm_idx, _ = struct.unpack_from("<6I", meta, p)
            props: dict[str, object] = {}
            if 0 < cls_idx < len(cls_defaults) and cls_defaults[cls_idx]:
                props.update(cls_defaults[cls_idx])  # type: ignore[arg-type]
            if 0 < save_idx < len(saveobj_props) and saveobj_props[save_idx]:
                props.update(saveobj_props[save_idx])  # type: ignore[arg-type]
            if 0 < norm_idx < len(obj_props) and obj_props[norm_idx]:
                props.update(obj_props[norm_idx])  # type: ignore[arg-type]
            objects.append((classes[cls_idx], props))
            p += 24

        def _resolve(val: object) -> object:
            if isinstance(val, MatlabOpaque):
                arr = val[0][2].ravel()
                ndims = int(arr[1])
                n_obj = int(np.prod(arr[2 : 2 + ndims]))
                obj_ids = [int(arr[2 + ndims + i]) for i in range(n_obj)]
                res = [_resolve_obj(oid) for oid in obj_ids]
                return res[0] if n_obj == 1 else res
            if isinstance(val, np.ndarray) and val.dtype == np.uint32 and val.size >= 6 and int(val.flat[0]) == 3707764736:
                arr = val.ravel()
                ndims = int(arr[1])
                n_obj = int(np.prod(arr[2 : 2 + ndims]))
                obj_ids = [int(arr[2 + ndims + i]) for i in range(n_obj)]
                res = [_resolve_obj(oid) for oid in obj_ids]
                return res[0] if n_obj == 1 else res
            if isinstance(val, np.ndarray) and val.dtype == object:
                return [_resolve(x) for x in val.ravel()]
            return val

        def _resolve_obj(oid: int) -> object:
            entry = objects[oid]
            if entry is None:
                raise ValueError(f"MCOS object id {oid} is missing in Measurements.mat")
            cls_name, props = entry
            if cls_name == "string":
                return _decode_matlab_string(props["any"])  # type: ignore[arg-type]
            if cls_name == "categorical":
                cats = [
                    str(c[0]) if isinstance(c, np.ndarray) and c.size else str(c)
                    for c in props["categoryNames"].ravel()  # type: ignore[union-attr]
                ]
                codes = props["codes"].ravel()  # type: ignore[union-attr]
                return [cats[int(c) - 1] if int(c) > 0 else None for c in codes]
            if cls_name == "table":
                varnames = [
                    str(v[0]) if isinstance(v, np.ndarray) and v.size else str(v)
                    for v in props["varnames"].ravel()  # type: ignore[union-attr]
                ]
                data_cells = props["data"].ravel()  # type: ignore[union-attr]
                return {vn: _resolve(dc) for vn, dc in zip(varnames, data_cells)}
            return (cls_name, props)

        out = _resolve(m["Measurements"])
        if not isinstance(out, dict):
            raise ValueError(f"Expected decoded Measurements table dict, got {type(out).__name__}")
        return out

    # Parse Participantinfo.xlsx
    _wb = openpyxl.load_workbook(source_dir / "Participantinfo.xlsx", data_only=True)
    _pinfo_rows = list(_wb.active.iter_rows(values_only=True))
    _subj_rows: list[dict[str, object]] = []
    for _r in _pinfo_rows[1:]:
        if not _r[0]:
            continue
        _subj_rows.append(
            {
                "subject": str(_r[0]).strip(),
                "age": float(_r[1]),
                "sex": str(_r[2]).strip(),
                "height": float(_r[3]),
                "weight": float(_r[4]),
                "ankle_height": float(_r[5]),
                "hip_width": float(_r[6]),
                "n_trials": 1,
            }
        )

    _meas = _parse_measurements_mcos(source_dir / "Measurements.mat")
    _subj_names = _meas["subjectName"]
    _conds = _meas["cond"]
    _trial_names = _meas["trialName"]
    _t_qtms = _meas["T_qtm"]
    _t_trajs = _meas["T_trajectories"]

    _b_indices = [i for i, c in enumerate(_conds) if c == "B"]  # type: ignore[arg-type]

    _trial_rows: list[dict[str, object]] = []
    _qtm_trial_chunks: list[pa.Array] = []
    _qtm_time_chunks: list[np.ndarray] = []
    _grf_chunks: dict[str, list[np.ndarray]] = {
        k: [] for k in ("fx", "fy", "fz", "mx", "my", "mz", "cop_x", "cop_y", "cop_z")
    }
    _emg_chunks: dict[str, list[np.ndarray]] = {
        k: [] for k in ("emg_gas_r", "emg_sol_r", "emg_gas_l", "emg_sol_l")
    }

    _mk_trial_chunks: list[pa.Array] = []
    _mk_frame_chunks: list[np.ndarray] = []
    _mk_time_chunks: list[np.ndarray] = []
    _mk_time_aligned_chunks: list[np.ndarray] = []
    _mk_chunks: dict[str, list[np.ndarray]] = {
        f"{dst}_{ax}": [] for _, dst in MARKER_MAP for ax in ("x", "y", "z")
    }
    _bad_shapes: list[str] = []
    _emg_zero_counts: dict[str, int] = {}
    _non_trailing_zero_emg: dict[str, int] = {}

    for _idx in sorted(_b_indices, key=lambda i: str(_subj_names[i])):  # type: ignore[index]
        _sid = str(_subj_names[_idx])  # type: ignore[index]
        _tid = f"{_sid}_baseline"
        _qtm = _t_qtms[_idx]  # type: ignore[index]
        _trj = _t_trajs[_idx]  # type: ignore[index]

        _qt = np.asarray(_qtm["time"], dtype=np.float64).ravel()
        _qf = np.asarray(_qtm["Force"], dtype=np.float64)
        _qm = np.asarray(_qtm["Moment"], dtype=np.float64)
        _qc = np.asarray(_qtm["COP"], dtype=np.float64)
        _mt = np.asarray(_trj["time"], dtype=np.float64).ravel()

        if len(_qt) != N_QTM or len(_mt) != N_TRAJ:
            _bad_shapes.append(f"{_tid}: qtm={len(_qt)}, traj={len(_mt)}")
            continue

        _tid_qtm = pa.array([_tid] * N_QTM, type=pa.string())
        _qtm_trial_chunks.append(_tid_qtm)
        _qtm_time_chunks.append(_qt)
        _grf_chunks["fx"].append(_qf[:, 0].copy())
        _grf_chunks["fy"].append(_qf[:, 1].copy())
        _grf_chunks["fz"].append(_qf[:, 2].copy())
        _grf_chunks["mx"].append(_qm[:, 0].copy())
        _grf_chunks["my"].append(_qm[:, 1].copy())
        _grf_chunks["mz"].append(_qm[:, 2].copy())
        _grf_chunks["cop_x"].append(_qc[:, 0].copy())
        _grf_chunks["cop_y"].append(_qc[:, 1].copy())
        _grf_chunks["cop_z"].append(_qc[:, 2].copy())

        _e_gr = np.asarray(_qtm["EMG_GASR"], dtype=np.float64).ravel().copy()
        _e_sr = np.asarray(_qtm["EMG_SOLR"], dtype=np.float64).ravel().copy()
        _e_gl = np.asarray(_qtm["EMG_GASL"], dtype=np.float64).ravel().copy()
        _e_sl = np.asarray(_qtm["EMG_SOLL"], dtype=np.float64).ravel().copy()
        _all_zero = (_e_gr == 0.0) & (_e_sr == 0.0) & (_e_gl == 0.0) & (_e_sl == 0.0)
        _nonzero_idx = np.flatnonzero(~_all_zero)
        _last_valid = int(_nonzero_idx[-1]) if _nonzero_idx.size else -1
        _trailing_mask = np.zeros(N_QTM, dtype=bool)
        if _last_valid + 1 < N_QTM:
            _trailing_mask[_last_valid + 1 :] = True
        _n_emg_fill = int(_trailing_mask.sum())
        _n_interior_zero = int((_all_zero & ~_trailing_mask).sum())
        if _n_interior_zero:
            _non_trailing_zero_emg[_tid] = _n_interior_zero
        _emg_zero_counts[_tid] = _n_emg_fill
        if _n_emg_fill > 0:
            _e_gr[_trailing_mask] = np.nan
            _e_sr[_trailing_mask] = np.nan
            _e_gl[_trailing_mask] = np.nan
            _e_sl[_trailing_mask] = np.nan
        _emg_chunks["emg_gas_r"].append(_e_gr)
        _emg_chunks["emg_sol_r"].append(_e_sr)
        _emg_chunks["emg_gas_l"].append(_e_gl)
        _emg_chunks["emg_sol_l"].append(_e_sl)

        _frames = np.arange(N_TRAJ, dtype=np.int64)
        _mk_trial_chunks.append(pa.array([_tid] * N_TRAJ, type=pa.string()))
        _mk_frame_chunks.append(_frames)
        _mk_time_chunks.append(_mt)
        _mk_time_aligned_chunks.append(_frames.astype(np.float64) / float(FS_TRAJ))
        _n_occ = 0
        _total_occ_frames = 0
        _max_occ_frac = 0.0
        for _src_m, _dst_m in MARKER_MAP:
            _marr = np.asarray(_trj[_src_m], dtype=np.float64)
            _frame_nan = np.isnan(_marr).any(axis=1)
            _occ_cnt = int(_frame_nan.sum())
            if _occ_cnt > 0:
                _n_occ += 1
                _total_occ_frames += _occ_cnt
                _max_occ_frac = max(_max_occ_frac, _occ_cnt / float(N_TRAJ))
            for _ax_idx, _ax_chr in enumerate(("x", "y", "z")):
                _mk_chunks[f"{_dst_m}_{_ax_chr}"].append(_marr[:, _ax_idx].copy())

        _qc_reasons: list[str] = []
        if _n_emg_fill > 0:
            _qc_reasons.append("emg_trailing_zero_fill")
        if _n_occ > 0:
            _qc_reasons.append("marker_occlusion")

        _trial_rows.append(
            {
                "trial": _tid,
                "subject": _sid,
                "condition": "baseline",
                "source_trial_name": str(_trial_names[_idx]),  # type: ignore[index]
                "n_qtm_samples": N_QTM,
                "n_marker_samples": N_TRAJ,
                "n_occluded_markers": _n_occ,
                "total_occluded_marker_frames": _total_occ_frames,
                "max_marker_missing_frac": _max_occ_frac,
                "n_emg_zero_filled": _n_emg_fill,
                "emg_valid_until_s": float(_qt[_last_valid]) if _last_valid >= 0 else None,
                "qc_window_start_s": 0.0,
                "qc_window_end_s": 180.0,
                "qc_recommended_include": True,
                "qc_reasons": _qc_reasons,
            }
        )

    _subj_arrow = pa.table(
        {
            "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
            "age": pa.array([r["age"] for r in _subj_rows], type=pa.float64()),
            "sex": pa.array([r["sex"] for r in _subj_rows], type=pa.string()),
            "height": pa.array([r["height"] for r in _subj_rows], type=pa.float64()),
            "weight": pa.array([r["weight"] for r in _subj_rows], type=pa.float64()),
            "ankle_height": pa.array([r["ankle_height"] for r in _subj_rows], type=pa.float64()),
            "hip_width": pa.array([r["hip_width"] for r in _subj_rows], type=pa.float64()),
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
            "condition": pa.array([r["condition"] for r in _trial_rows], type=pa.string()),
            "source_trial_name": pa.array([r["source_trial_name"] for r in _trial_rows], type=pa.string()),
            "n_qtm_samples": pa.array([r["n_qtm_samples"] for r in _trial_rows], type=pa.int64()),
            "n_marker_samples": pa.array([r["n_marker_samples"] for r in _trial_rows], type=pa.int64()),
            "n_occluded_markers": pa.array([r["n_occluded_markers"] for r in _trial_rows], type=pa.int64()),
            "total_occluded_marker_frames": pa.array(
                [r["total_occluded_marker_frames"] for r in _trial_rows], type=pa.int64()
            ),
            "max_marker_missing_frac": pa.array(
                [r["max_marker_missing_frac"] for r in _trial_rows], type=pa.float64()
            ),
            "n_emg_zero_filled": pa.array([r["n_emg_zero_filled"] for r in _trial_rows], type=pa.int64()),
            "emg_valid_until_s": pa.array([r["emg_valid_until_s"] for r in _trial_rows], type=pa.float64()),
            "qc_window_start_s": pa.array([r["qc_window_start_s"] for r in _trial_rows], type=pa.float64()),
            "qc_window_end_s": pa.array([r["qc_window_end_s"] for r in _trial_rows], type=pa.float64()),
            "qc_recommended_include": pa.array([r["qc_recommended_include"] for r in _trial_rows], type=pa.bool_()),
            "qc_reasons": pa.array([r["qc_reasons"] for r in _trial_rows], type=pa.list_(pa.string())),
        }
    )
    con.register("_trial_arrow", _trial_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY trial")
    con.unregister("_trial_arrow")
    trials = "trials"

    _qtm_trial_col = pa.chunked_array(_qtm_trial_chunks)
    _qtm_time_col = pa.array(np.concatenate(_qtm_time_chunks), type=pa.float64())

    _grf_arrow = pa.table(
        {
            "trial": _qtm_trial_col,
            "time": _qtm_time_col,
            **{k: pa.array(np.concatenate(v), type=pa.float64()) for k, v in _grf_chunks.items()},
        }
    )
    con.register("_grf_arrow", _grf_arrow)
    con.execute("CREATE OR REPLACE TABLE grf AS SELECT * FROM _grf_arrow ORDER BY trial, time")
    con.unregister("_grf_arrow")
    grf = "grf"

    _emg_cols_arrow: dict[str, pa.Array | pa.ChunkedArray] = {
        "trial": _qtm_trial_col,
        "time": _qtm_time_col,
    }
    for _ec, _chunks in _emg_chunks.items():
        _vec = np.concatenate(_chunks)
        _emg_cols_arrow[_ec] = pa.array(_vec, mask=np.isnan(_vec), type=pa.float64())
    _emg_arrow = pa.table(_emg_cols_arrow)
    con.register("_emg_arrow", _emg_arrow)
    con.execute("CREATE OR REPLACE TABLE emg AS SELECT * FROM _emg_arrow ORDER BY trial, time")
    con.unregister("_emg_arrow")
    emg = "emg"

    _mk_cols_arrow: dict[str, pa.Array | pa.ChunkedArray] = {
        "trial": pa.chunked_array(_mk_trial_chunks),
        "frame": pa.array(np.concatenate(_mk_frame_chunks), type=pa.int64()),
        "time": pa.array(np.concatenate(_mk_time_chunks), type=pa.float64()),
        "time_aligned": pa.array(np.concatenate(_mk_time_aligned_chunks), type=pa.float64()),
    }
    for _cname, _chunks in _mk_chunks.items():
        _vec = np.concatenate(_chunks)
        _mk_cols_arrow[_cname] = pa.array(_vec, mask=np.isnan(_vec), type=pa.float64())
    _mk_arrow = pa.table(_mk_cols_arrow)
    con.register("_mk_arrow", _mk_arrow)
    con.execute("CREATE OR REPLACE TABLE markers AS SELECT * FROM _mk_arrow ORDER BY trial, frame")
    con.unregister("_mk_arrow")
    markers = "markers"

    _expected_emg_fills = {r["trial"]: (8957 if r["trial"] == "S07_baseline" else 48) for r in _trial_rows}
    parse_checks = [
        ihds.Check.equal("unexpected trial lengths", [], _bad_shapes),
        ihds.Check.equal("total rows in Measurements.mat (20 x 3 conditions)", 60, len(_conds)),  # type: ignore[arg-type]
        ihds.Check.equal("subjects parsed from Participantinfo.xlsx", 20, len(_subj_rows)),
        ihds.Check.equal("Baseline ('B') static trials parsed", 20, len(_trial_rows)),
        ihds.Check.equal("no interior (non-trailing) all-zero EMG rows", {}, _non_trailing_zero_emg),
        ihds.check_counts("trailing zero-filled EMG rows per trial (LEE-1)", _expected_emg_fills, _emg_zero_counts),
    ]
    mo.vstack(
        [
            mo.md(
                "Decoded 20 static Baseline (`B`) 190 s trials: `grf` (3,800,000 rows @ 1,000 Hz), "
                "`emg` (3,800,000 rows @ 1,000 Hz), `markers` (380,000 rows × 48 coords @ 100 Hz)."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT * FROM trials LIMIT 5").pl(),
        ]
    )
    return emg, grf, markers, parse_checks, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(
    FS_QTM,
    FS_TRAJ,
    KEY,
    N_QTM,
    N_TRAJ,
    SUBJECT_KEY,
    TIME,
    con,
    emg,
    grf,
    markers,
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
        + ihds.check_column_names(con, grf)
        + ihds.check_column_names(con, emg)
        + ihds.check_column_names(con, markers)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, grf, KEY, label="grf")
        + ihds.check_keys(con, trials, emg, KEY, label="emg")
        + ihds.check_keys(con, trials, markers, KEY, label="markers")
        + ihds.check_signals(
            con,
            grf,
            key=KEY,
            time=TIME,
            sampling_rate=FS_QTM,
            samples_per_key=N_QTM,
            start_time=0.0,
            tolerance=1e-6,
            label="grf (1000 Hz)",
        )
        + ihds.check_signals(
            con,
            emg,
            key=KEY,
            time=TIME,
            sampling_rate=FS_QTM,
            samples_per_key=N_QTM,
            start_time=0.0,
            tolerance=1e-9,
            allow_nulls=True,
            label="emg (1000 Hz, NULLs on trailing zero-fill)",
        )
        + [
            ihds.Check.equal(
                "emg: 0 all-zero rows remain after decoding trailing fill to NULL",
                0,
                con.sql(
                    "SELECT count(*) FROM emg WHERE emg_gas_r = 0 AND emg_sol_r = 0 AND emg_gas_l = 0 AND emg_sol_l = 0"
                ).fetchall()[0][0],
            ),
            ihds.Check.equal(
                "markers: verbatim time follows exact linspace(0, 189.999, 19000) within 1e-9 s",
                True,
                con.sql(
                    """
                    WITH d AS (
                        SELECT time - lag(time) OVER (PARTITION BY trial ORDER BY frame) AS dt
                        FROM markers
                    )
                    SELECT max(abs(dt - (189.999 / 18999.0))) <= 1e-9 FROM d WHERE dt IS NOT NULL
                    """
                ).fetchall()[0][0],
            ),
        ]
        + ihds.check_signals(
            con,
            markers,
            key=KEY,
            time="time_aligned",
            sampling_rate=FS_TRAJ,
            samples_per_key=N_TRAJ,
            start_time=0.0,
            tolerance=1e-9,
            allow_nulls=True,
            label="markers (100 Hz aligned clock, NULLs on occluded markers)",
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
    EMG_COLUMN_SPECS,
    FS_QTM,
    FS_TRAJ,
    GRF_COLUMN_SPECS,
    KEY,
    MARKER_COLUMN_SPECS,
    REFERENCES,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
    emg,
    grf,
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
        "ihds_balance notebooks/leeuwis26_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _grf_cols = ihds.column_dictionary(con, grf, GRF_COLUMN_SPECS)
    _emg_cols = ihds.column_dictionary(con, emg, EMG_COLUMN_SPECS)
    _mk_cols = ihds.column_dictionary(con, markers, MARKER_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "condition_subsetting",
            "description": (
                "Retained static symmetric Baseline ('B', 20 trials x 190 s) only; excluded "
                "dynamic Shifting ('S') and Asymmetric ('A') conditions under quiet-standing scope."
            ),
        },
        {
            "kind": "sentinel_to_null",
            "table": "emg",
            "description": (
                "Decoded trailing all-zero EMG fill rows created by upstream preprocess_data.m "
                "(48 rows at the end of 19 trials and 8,957 rows from 181.043 s in S07_baseline, "
                "treated as fill by upstream main.m:82) back to SQL NULL; counts preserved in "
                "trials.n_emg_zero_filled and trials.emg_valid_until_s."
            ),
        },
        {
            "kind": "derived_columns",
            "table": "markers",
            "description": (
                "Added integer frame (0..18999) and time_aligned = frame/100 (0.00..189.99 s) "
                "matching upstream main.m:251 k<->10k alignment with 1,000 Hz analog samples, "
                "while keeping verbatim source linspace(0, 189.999, 19000) markers.time unchanged."
            ),
        },
        {
            "kind": "omitted_non_sway_channels",
            "description": (
                "Omitted breath-by-breath calorimetry (T_Met) and unused SVS analog channel; "
                "mapped NaN entries in 10 occluded optical marker slices to SQL NULL."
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
            "emg": ihds.write_parquet(
                con, emg, _sd / "emg.parquet", order_by=[KEY, TIME], metadata=_metadata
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
            producer="ihds_balance notebooks/leeuwis26_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "20 healthy young adults (S04..S24, excluding S10) with anthropometrics from Participantinfo.xlsx.",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "20 static symmetric Baseline ('B') 190 s trials (1 per participant) with EMG fill & occlusion QC.",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "grf": {
                    "description": f"Raw force (N), moment (N.m), and COP (mm) at {FS_QTM} Hz across all 20 Baseline trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": FS_QTM,
                    "columns": _grf_cols,
                },
                "emg": {
                    "description": f"QTM analog bilateral medial gastrocnemius and soleus sEMG (V, unknown amplifier gain) at {FS_QTM} Hz; trailing upstream zero-fill decoded to SQL NULL.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": FS_QTM,
                    "columns": _emg_cols,
                },
                "markers": {
                    "description": f"16 labeled Qualisys optical markers (mm) at {FS_TRAJ} Hz across all 20 Baseline trials (occluded frames stored as SQL NULL).",
                    "primary_key": [KEY, "frame"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": FS_TRAJ,
                    "columns": _mk_cols,
                },
                "sources": {
                    "description": "Measurements.mat, Participantinfo.xlsx, README.md, and MATLAB scripts with byte size and SHA-256 digest.",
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
        SELECT s.sex,
               count(*) AS trials,
               round(avg(g.sd_ap), 2) AS mean_sd_cop_ap_mm,
               round(avg(g.sd_ml), 2) AS mean_sd_cop_ml_mm
        FROM trials AS t
        JOIN subjects AS s USING (subject)
        JOIN (
            SELECT trial,
                   stddev_samp(cop_x) AS sd_ap,
                   stddev_samp(cop_y) AS sd_ml
            FROM grf
            WHERE time <= 180.0
            GROUP BY trial
        ) AS g USING (trial)
        GROUP BY s.sex
        ORDER BY s.sex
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
