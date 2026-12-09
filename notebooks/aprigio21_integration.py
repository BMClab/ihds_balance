import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="aprigio21 integration")

with app.setup:
    import os
    import re
    import zipfile
    from datetime import datetime
    from pathlib import Path

    import duckdb
    import marimo as mo
    import numpy as np
    import pyarrow as pa
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `aprigio21` dataset

    **Integration** gathers all quiet-standing epochs of one dataset into typed, validated Parquet
    tables while keeping raw signal values, sampling rate (1,000 Hz), and coordinate conventions
    unchanged. Column names use unit-free lowercase `snake_case`, and every modification—along with
    source units, coordinate/axis conventions, and phase selection—is recorded in `metadata.json`.

    > Aprigio PSC, de Jesus IRT, Porto C, Lemos T, de Sá Ferreira A (2020) Lower limb muscle
    > fatigability is not associated with changes in movement strategies for balance control in the
    > upright stance. *Human Movement Science*, 70:102588.
    > <https://doi.org/10.1016/j.humov.2020.102588>
    >
    > Mendeley Data v4 (CC BY 4.0): <https://doi.org/10.17632/xbgx8gbyms.4>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/aprigio21_integration.py
    uv run python notebooks/aprigio21_integration.py
    uv run python notebooks/aprigio21_integration.py -- --datasets DIR --out DIR
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Synchronized force-plate center of pressure (COP) and 4-channel bilateral lower-limb surface
    EMG from **41 healthy adults** (`S0001`..`S0043`, skipping `0005` and `0020` as in source),
    recorded continuously at **1,000 Hz** across three sequential protocol phases marked in the
    final column of each file:

    - **Phase `0` (`pre_fatigue` — included):** ~120 s upright quiet standing before fatigue
      (120,001–120,580 samples per subject; 41 trials).
    - **Phase `1` (`fatiguing_contraction` — excluded):** sustained voluntary calf-fatigue
      contraction (variable duration **114–1,104 s**); omitted under `ihds_balance`'s unperturbed
      quiet-standing scope, with its source sample count preserved on `subjects.n_fatigue_samples`
      and its anterior COP shift preserved on `subjects.heel_rise_ap_shift_mm`.
    - **Phase `2` (`post_fatigue` — included):** ~120 s upright quiet standing immediately after
      fatigue (120,001–120,732 samples per subject; 41 trials).

    All 41 subjects have verified exact 1:1 sample and phase alignment between `*_COP.txt` and
    `*_EMG.txt` (**82 quiet-standing trials**, **9,846,378** rows each in `cop.parquet` and
    `emg.parquet`). Source COP trajectories were low-pass filtered upstream (manifesting as a
    ~150–200 ms exponential filter start-up/end transient at file boundaries), while sEMG is
    sensor-raw; because source `.txt` files omit headers (European decimal comma `,`,
    tab-separated), the 4 bilateral ankle-muscle sEMG channels are conservatively named
    `emg_ch1..emg_ch4` without fabricating undocumented left/right muscle ordering. Recommended
    quiet-standing windows (`qc_window_start_s`, `qc_window_end_s`) exclude outer filter
    transients and inner phase-boundary heel-rise transitions without truncating any source rows.
    """)
    return


@app.cell
def _():
    DATASET = "aprigio21"
    SOURCE_FOLDER = "Aprigio21"
    REFERENCES = {
        "data": "https://doi.org/10.17632/xbgx8gbyms.4",
        "data_concept": "https://doi.org/10.17632/xbgx8gbyms",
        "article": "https://doi.org/10.1016/j.humov.2020.102588",
    }
    DATA_PATTERNS = {
        "archive": r"xbgx8gbyms-4\.zip",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 1000

    COP_RE = re.compile(r"^Center-of-Pressure data/(\d{4})_COP\.txt$")
    EMG_RE = re.compile(r"^Surface electromyography data/(\d{4})_EMG\.txt$")

    COORDINATE_SYSTEM = {
        "convention": "Force-plate COP coordinates (mm, low-pass filtered upstream) and 4-channel bilateral lower-limb sEMG (V, sensor-raw), source axes unchanged",
        "axes": {
            "cop_ml": "medio-lateral center of pressure displacement (source: column 0, mm)",
            "cop_ap": "antero-posterior center of pressure displacement (source: column 1, mm; shifts +51..+133 mm anteriorly during heel-rise phase 1 in 40/41 subjects, inverted -45.8 mm in S0037)",
        },
        "origin": "Force platform center (source coordinates)",
        "notes": (
            "Each source TXT file is tab-delimited with European decimal commas and no header row, "
            "sampled at 1,000 Hz across three contiguous phases (0 = pre-fatigue ~120 s quiet "
            "standing, 1 = fatiguing voluntary contraction [excluded], 2 = post-fatigue ~120 s "
            "quiet standing). Within each quiet-standing trial (phase 0 or phase 2), timestamps "
            "are reconstructed as sample_index / 1000.0 s starting at 0.0 s. Upstream COP was "
            "low-pass filtered (cutoff undocumented; PSD falls to quantization floor > 100 Hz), "
            "producing ~150-200 ms edge transients at source file starts (pre_fatigue) and ends "
            "(post_fatigue). Use [qc_window_start_s, qc_window_end_s] to avoid both outer filter "
            "transients and inner phase-boundary heel-rise transitions. The 4 EMG channels are "
            "stored in V as emg_ch1..emg_ch4 because xbgx8gbyms-4.zip does not bundle a channel-order table."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Zero-padded participant identifier (S0001..S0043; 41 subjects, 0005 and 0020 absent in source)."},
        "source_id": {"description": "Original 4-digit filename prefix (0001..0043)."},
        "n_trials": {"description": "Number of integrated quiet-standing trials (2: pre_fatigue and post_fatigue).", "unit": "1"},
        "n_total_source_samples": {"description": "Total 1,000 Hz samples across all 3 phases in source COP/EMG file.", "unit": "1"},
        "n_fatigue_samples": {"description": "Number of 1,000 Hz samples in excluded phase 1 (fatiguing contraction).", "unit": "1"},
        "heel_rise_ap_shift_mm": {
            "description": "Median COP AP shift from pre_fatigue (phase 0) to heel-rise fatigue (phase 1); negative (-45.8 mm) in S0037 indicating inverted AP sign.",
            "unit": "mm",
        },
        "qc_cop_ap_sign_inverted": {
            "description": "True when heel_rise_ap_shift_mm < 0 (S0037 only; raw COP AP sign preserved verbatim).",
        },
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<pre_fatigue|post_fatigue>)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "condition": {"description": "Fatigue condition ('pre_fatigue' for phase 0; 'post_fatigue' for phase 2)."},
        "source_phase": {"description": "Original numeric phase code in source file (0 or 2).", "unit": "1"},
        "source_start_row": {"description": "0-based inclusive start row index of this phase inside the source TXT file.", "unit": "1"},
        "source_end_row": {"description": "0-based exclusive end row index of this phase inside the source TXT file.", "unit": "1"},
        "n_samples": {"description": "Number of 1,000 Hz samples in this quiet-standing phase (120,001..120,732).", "unit": "1"},
        "duration": {"description": "Elapsed duration of this quiet-standing phase.", "unit": "s"},
        "source_cop_member": {"description": "COP member path inside xbgx8gbyms-4.zip."},
        "source_emg_member": {"description": "EMG member path inside xbgx8gbyms-4.zip."},
        "qc_edge_transient": {"description": "True when outer-file-edge 150 ms AP jump exceeds the trial's mid-trial 99.9th percentile (filter start-up/end transient)."},
        "qc_phase_boundary_transition": {"description": "True when inner 2 s phase boundary contains anterior heel-rise excursion > median(mid) + max(4*SD(mid), 25 mm)."},
        "qc_emg_ch1_invalid": {"description": "True when emg_ch1 is railed/DC-offset (|mean| > 10 * SD)."},
        "qc_emg_ch2_invalid": {"description": "True when emg_ch2 is railed/DC-offset (|mean| > 10 * SD)."},
        "qc_emg_ch3_invalid": {"description": "True when emg_ch3 is railed/DC-offset (|mean| > 10 * SD)."},
        "qc_emg_ch4_invalid": {"description": "True when emg_ch4 is railed/DC-offset (|mean| > 10 * SD)."},
        "qc_window_start_s": {"description": "Recommended quiet-standing analysis window start (0.5 s for pre_fatigue; 2.5 s for post_fatigue).", "unit": "s"},
        "qc_window_end_s": {"description": "Recommended quiet-standing analysis window end (duration - 2.0 s for pre_fatigue; duration - 0.5 s for post_fatigue).", "unit": "s"},
        "qc_recommended_include": {"description": "True when trial is recommended for standard quiet-standing COP analysis within [qc_window_start_s, qc_window_end_s] (false for AP-inverted S0037)."},
        "qc_reasons": {"description": "Machine-readable QC reason tags for this trial (filter_edge_transient, phase_boundary_transition, cop_ap_sign_inverted, emg_chN_railed)."},
    }
    COP_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time from start of quiet-standing phase at 1,000 Hz.", "unit": "s"},
        "cop_ml": {
            "description": "Medio-lateral center of pressure position (low-pass filtered upstream).",
            "unit": "mm",
            "axis": "ml",
            "source_name": "col0",
            "qc_note": "Low-pass filtered upstream (cutoff undocumented); trim outer/inner boundaries using trials.qc_window_start_s/end_s.",
        },
        "cop_ap": {
            "description": "Antero-posterior center of pressure position (low-pass filtered upstream; inverted sign in S0037).",
            "unit": "mm",
            "axis": "ap",
            "source_name": "col1",
            "qc_note": "Low-pass filtered upstream with edge transients; S0037 has inverted AP axis (flagged via subjects.qc_cop_ap_sign_inverted).",
        },
    }
    EMG_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Reconstructed elapsed time from start of quiet-standing phase at 1,000 Hz.", "unit": "s"},
        "emg_ch1": {"description": "Bilateral ankle-muscle surface EMG channel 1 (muscle order not declared in archive).", "unit": "V", "source_name": "col0"},
        "emg_ch2": {"description": "Bilateral ankle-muscle surface EMG channel 2.", "unit": "V", "source_name": "col1"},
        "emg_ch3": {"description": "Bilateral ankle-muscle surface EMG channel 3.", "unit": "V", "source_name": "col2"},
        "emg_ch4": {"description": "Bilateral ankle-muscle surface EMG channel 4.", "unit": "V", "source_name": "col3"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Aprigio21/data/."},
        "role": {"description": "File role in integration ('archive')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COORDINATE_SYSTEM,
        COP_COLUMN_SPECS,
        COP_RE,
        DATASET,
        DATA_PATTERNS,
        EMG_COLUMN_SPECS,
        EMG_RE,
        KEY,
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
def _(DATA_PATTERNS, con, source_dir):
    inv = ihds.inventory(
        source_dir,
        metadata=(),
        data_patterns=DATA_PATTERNS,
    )
    inventory_checks = inv.checks() + [
        ihds.Check.equal("source archive matched", 1, len(inv.groups["archive"])),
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
    ## 2. Extract pre-/post-fatigue quiet standing (`subjects`, `trials`, `cop`, `emg`)
    """)
    return


@app.cell
def _(COP_RE, EMG_RE, SAMPLING_RATE_HZ, con, source_dir):
    _zip_path = source_dir / "xbgx8gbyms-4.zip"
    _unexpected_members: list[str] = []
    _cop_members: dict[str, str] = {}
    _emg_members: dict[str, str] = {}

    with zipfile.ZipFile(_zip_path) as _zf:
        for _n in sorted(_zf.namelist()):
            if _n.endswith("/"):
                continue
            _mc = COP_RE.match(_n)
            _me = EMG_RE.match(_n)
            if _mc:
                _cop_members[_mc.group(1)] = _n
            elif _me:
                _emg_members[_me.group(1)] = _n
            else:
                _unexpected_members.append(_n)

    _ids = sorted(set(_cop_members) | set(_emg_members))
    _mismatched_alignment: list[str] = []
    _bad_phase_sequence: list[str] = []
    _ragged_lines: list[str] = []

    def _parse_tsv_strict(raw_bytes: bytes, expected_cols: int, member_name: str) -> np.ndarray:
        text = raw_bytes.decode("utf-8").replace(",", ".")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        expected_tabs = expected_cols - 1
        bad = [idx for idx, ln in enumerate(lines) if ln.count("\t") != expected_tabs]
        if bad:
            _ragged_lines.append(f"{member_name}: {len(bad)} ragged lines (first={bad[0]})")
        arr = np.fromstring("\n".join(lines), sep="\t", dtype=np.float64)
        if arr.size != len(lines) * expected_cols:
            _ragged_lines.append(f"{member_name}: parsed {arr.size} values != {len(lines) * expected_cols}")
        return arr.reshape(len(lines), expected_cols)

    _subj_rows: list[dict[str, object]] = []
    _trial_rows: list[dict[str, object]] = []

    _cop_trial_chunks: list[pa.Array] = []
    _cop_time_chunks: list[np.ndarray] = []
    _cop_ml_chunks: list[np.ndarray] = []
    _cop_ap_chunks: list[np.ndarray] = []

    _emg_trial_chunks: list[pa.Array] = []
    _emg_time_chunks: list[np.ndarray] = []
    _emg_ch_chunks: list[list[np.ndarray]] = [[] for _ in range(4)]
    _edge_window_fails: list[str] = []

    with zipfile.ZipFile(_zip_path) as _zf:
        for _raw_id in _ids:
            _sid = f"S{_raw_id}"
            _carr = _parse_tsv_strict(_zf.read(_cop_members[_raw_id]), 3, _cop_members[_raw_id])
            _earr = _parse_tsv_strict(_zf.read(_emg_members[_raw_id]), 5, _emg_members[_raw_id])

            if len(_carr) != len(_earr) or not np.array_equal(_carr[:, 2], _earr[:, 4]):
                _mismatched_alignment.append(_raw_id)
                continue

            _ph = np.rint(_carr[:, 2]).astype(np.int64)
            _changes = np.where(np.diff(_ph) != 0)[0] + 1
            _starts = [0] + _changes.tolist()
            _ends = _changes.tolist() + [len(_ph)]
            _segs = [(int(_ph[s]), s, e) for s, e in zip(_starts, _ends)]
            if [x[0] for x in _segs] != [0, 1, 2]:
                _bad_phase_sequence.append(f"{_raw_id}:{[x[0] for x in _segs]}")
                continue

            _n_fatigue = _segs[1][2] - _segs[1][1]
            _pre_ap = _carr[_segs[0][1] : _segs[0][2], 1]
            _fat_ap = _carr[_segs[1][1] : _segs[1][2], 1]
            _heel_shift = float(np.median(_fat_ap) - np.median(_pre_ap))
            _ap_inverted = _heel_shift < 0.0
            _subj_rows.append(
                {
                    "subject": _sid,
                    "source_id": _raw_id,
                    "n_trials": 2,
                    "n_total_source_samples": int(len(_carr)),
                    "n_fatigue_samples": int(_n_fatigue),
                    "heel_rise_ap_shift_mm": _heel_shift,
                    "qc_cop_ap_sign_inverted": _ap_inverted,
                }
            )

            for _phase_code, _s, _e in (_segs[0], _segs[2]):
                _cond = "pre_fatigue" if _phase_code == 0 else "post_fatigue"
                _tid = f"{_sid}_{_cond}"
                _n = int(_e - _s)
                _t_vec = np.arange(_n, dtype=np.float64) / float(SAMPLING_RATE_HZ)
                _tid_arr = pa.array([_tid] * _n, type=pa.string())

                _ml = _carr[_s:_e, 0].copy()
                _ap = _carr[_s:_e, 1].copy()
                _cop_trial_chunks.append(_tid_arr)
                _cop_time_chunks.append(_t_vec)
                _cop_ml_chunks.append(_ml)
                _cop_ap_chunks.append(_ap)

                _emg_trial_chunks.append(_tid_arr)
                _emg_time_chunks.append(_t_vec)
                _emg_invalid = []
                for _c in range(4):
                    _ch = _earr[_s:_e, _c].copy()
                    _emg_ch_chunks[_c].append(_ch)
                    _ch_sd = float(np.std(_ch, ddof=1))
                    _ch_mean = float(np.mean(_ch))
                    _emg_invalid.append(bool(_ch_sd == 0.0 or abs(_ch_mean) > 10.0 * _ch_sd))

                # APR-1: outer-edge 150-ms filter transient & recommended window
                _mid = _ap[5000:-5000]
                _mid_med = float(np.median(_mid))
                _mid_sd = float(np.std(_mid))
                _is_pre = _phase_code == 0
                _win_s_idx = 500 if _is_pre else 2500
                _win_e_idx = (_n - 2000) if _is_pre else (_n - 500)
                _win = _ap[_win_s_idx:_win_e_idx]
                _p999_150 = float(np.quantile(np.abs(_win[150:] - _win[:-150]), 0.999))
                _outer_jump = abs(float(_ap[150] - _ap[0])) if _is_pre else abs(float(_ap[-1] - _ap[-151]))
                _qc_edge = bool(_outer_jump > _p999_150)
                _win_start_jump = abs(float(_win[150] - _win[0]))
                _win_end_jump = abs(float(_win[-1] - _win[-151]))
                if _win_start_jump > _p999_150 or _win_end_jump > _p999_150:
                    _edge_window_fails.append(
                        f"{_tid}: start={_win_start_jump:.2f} end={_win_end_jump:.2f} p999={_p999_150:.2f}"
                    )

                # APR-2: inner 2 s phase-boundary anterior heel-rise transition
                _inner = _ap[-2000:] if _is_pre else _ap[:2000]
                _thr = max(4.0 * _mid_sd, 25.0)
                _qc_phase_boundary = bool(np.any((_inner - _mid_med) > _thr))

                _qc_reasons: list[str] = []
                if _qc_edge:
                    _qc_reasons.append("filter_edge_transient")
                if _qc_phase_boundary:
                    _qc_reasons.append("phase_boundary_transition")
                if _ap_inverted:
                    _qc_reasons.append("cop_ap_sign_inverted")
                for _ci, _inv_flag in enumerate(_emg_invalid, start=1):
                    if _inv_flag:
                        _qc_reasons.append(f"emg_ch{_ci}_railed")

                _trial_rows.append(
                    {
                        "trial": _tid,
                        "subject": _sid,
                        "condition": _cond,
                        "source_phase": _phase_code,
                        "source_start_row": int(_s),
                        "source_end_row": int(_e),
                        "n_samples": _n,
                        "duration": float(_t_vec[-1]),
                        "source_cop_member": _cop_members[_raw_id],
                        "source_emg_member": _emg_members[_raw_id],
                        "qc_edge_transient": _qc_edge,
                        "qc_phase_boundary_transition": _qc_phase_boundary,
                        "qc_emg_ch1_invalid": _emg_invalid[0],
                        "qc_emg_ch2_invalid": _emg_invalid[1],
                        "qc_emg_ch3_invalid": _emg_invalid[2],
                        "qc_emg_ch4_invalid": _emg_invalid[3],
                        "qc_window_start_s": float(_t_vec[_win_s_idx]),
                        "qc_window_end_s": float(_t_vec[_win_e_idx - 1]),
                        "qc_recommended_include": not _ap_inverted,
                        "qc_reasons": _qc_reasons,
                    }
                )

    _subj_arrow = pa.table(
        {
            "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
            "source_id": pa.array([r["source_id"] for r in _subj_rows], type=pa.string()),
            "n_trials": pa.array([r["n_trials"] for r in _subj_rows], type=pa.int64()),
            "n_total_source_samples": pa.array([r["n_total_source_samples"] for r in _subj_rows], type=pa.int64()),
            "n_fatigue_samples": pa.array([r["n_fatigue_samples"] for r in _subj_rows], type=pa.int64()),
            "heel_rise_ap_shift_mm": pa.array([r["heel_rise_ap_shift_mm"] for r in _subj_rows], type=pa.float64()),
            "qc_cop_ap_sign_inverted": pa.array([r["qc_cop_ap_sign_inverted"] for r in _subj_rows], type=pa.bool_()),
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
            "source_phase": pa.array([r["source_phase"] for r in _trial_rows], type=pa.int64()),
            "source_start_row": pa.array([r["source_start_row"] for r in _trial_rows], type=pa.int64()),
            "source_end_row": pa.array([r["source_end_row"] for r in _trial_rows], type=pa.int64()),
            "n_samples": pa.array([r["n_samples"] for r in _trial_rows], type=pa.int64()),
            "duration": pa.array([r["duration"] for r in _trial_rows], type=pa.float64()),
            "source_cop_member": pa.array([r["source_cop_member"] for r in _trial_rows], type=pa.string()),
            "source_emg_member": pa.array([r["source_emg_member"] for r in _trial_rows], type=pa.string()),
            "qc_edge_transient": pa.array([r["qc_edge_transient"] for r in _trial_rows], type=pa.bool_()),
            "qc_phase_boundary_transition": pa.array(
                [r["qc_phase_boundary_transition"] for r in _trial_rows], type=pa.bool_()
            ),
            "qc_emg_ch1_invalid": pa.array([r["qc_emg_ch1_invalid"] for r in _trial_rows], type=pa.bool_()),
            "qc_emg_ch2_invalid": pa.array([r["qc_emg_ch2_invalid"] for r in _trial_rows], type=pa.bool_()),
            "qc_emg_ch3_invalid": pa.array([r["qc_emg_ch3_invalid"] for r in _trial_rows], type=pa.bool_()),
            "qc_emg_ch4_invalid": pa.array([r["qc_emg_ch4_invalid"] for r in _trial_rows], type=pa.bool_()),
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

    _emg_arrow = pa.table(
        {
            "trial": pa.chunked_array(_emg_trial_chunks),
            "time": pa.array(np.concatenate(_emg_time_chunks), type=pa.float64()),
            "emg_ch1": pa.array(np.concatenate(_emg_ch_chunks[0]), type=pa.float64()),
            "emg_ch2": pa.array(np.concatenate(_emg_ch_chunks[1]), type=pa.float64()),
            "emg_ch3": pa.array(np.concatenate(_emg_ch_chunks[2]), type=pa.float64()),
            "emg_ch4": pa.array(np.concatenate(_emg_ch_chunks[3]), type=pa.float64()),
        }
    )
    con.register("_emg_arrow", _emg_arrow)
    con.execute("CREATE OR REPLACE TABLE emg AS SELECT * FROM _emg_arrow ORDER BY trial, time")
    con.unregister("_emg_arrow")
    emg = "emg"

    _phase_boundary_flagged = sorted(r["trial"] for r in _trial_rows if r["qc_phase_boundary_transition"])
    _inverted_subjs = sorted(r["subject"] for r in _subj_rows if r["qc_cop_ap_sign_inverted"])
    _emg_ch1_flagged = sorted(r["trial"] for r in _trial_rows if r["qc_emg_ch1_invalid"])
    parse_checks = [
        ihds.Check.equal("unexpected archive members", [], _unexpected_members),
        ihds.Check.equal("strict TSV field-count violations", [], _ragged_lines),
        ihds.Check.equal("COP and EMG participant IDs match 1:1", set(_cop_members), set(_emg_members)),
        ihds.Check.equal("COP/EMG sample and phase alignment mismatches", [], _mismatched_alignment),
        ihds.Check.equal("non-(0,1,2) phase sequences", [], _bad_phase_sequence),
        ihds.Check.equal("subjects parsed", 41, len(_subj_rows)),
        ihds.Check.equal("quiet-standing trials parsed (41 x 2)", 82, len(_trial_rows)),
        ihds.Check.equal("APR-1: all 82 windows have edge 150-ms AP change <= mid-trial p99.9", [], _edge_window_fails),
        ihds.Check.equal(
            "APR-2: phase-boundary heel-rise flagged set",
            ["S0002_post_fatigue", "S0016_post_fatigue", "S0016_pre_fatigue", "S0036_pre_fatigue", "S0043_post_fatigue"],
            _phase_boundary_flagged,
        ),
        ihds.Check.equal("APR-3: inverted COP AP axis subject", ["S0037"], _inverted_subjs),
        ihds.Check.equal(
            "APR-4: railed emg_ch1 trials (|mean| > 10*SD)",
            ["S0006_post_fatigue", "S0006_pre_fatigue", "S0007_post_fatigue", "S0007_pre_fatigue", "S0035_pre_fatigue"],
            _emg_ch1_flagged,
        ),
    ]
    mo.vstack(
        [
            mo.md(
                f"{con.sql('SELECT count(*) FROM cop').fetchall()[0][0]:,} quiet-standing samples "
                f"(1,000 Hz) extracted for `cop` and `emg` across 82 pre-/post-fatigue trials."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT condition, count(*) AS trials, min(n_samples) AS min_n, max(n_samples) AS max_n FROM trials GROUP BY condition ORDER BY condition").pl(),
        ]
    )
    return cop, emg, parse_checks, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(KEY, SAMPLING_RATE_HZ, SUBJECT_KEY, TIME, con, cop, emg, parse_checks, sources, subjects, trials):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    data_checks = (
        parse_checks
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, cop)
        + ihds.check_column_names(con, emg)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, cop, KEY, label="cop")
        + ihds.check_keys(con, trials, emg, KEY, label="emg")
        + ihds.check_signals(
            con,
            cop,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            start_time=0.0,
            tolerance=1e-9,
            label="cop (1000 Hz)",
        )
        + ihds.check_signals(
            con,
            emg,
            key=KEY,
            time=TIME,
            sampling_rate=SAMPLING_RATE_HZ,
            start_time=0.0,
            tolerance=1e-9,
            label="emg (1000 Hz)",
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
    COP_COLUMN_SPECS,
    DATASET,
    EMG_COLUMN_SPECS,
    KEY,
    REFERENCES,
    SAMPLING_RATE_HZ,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    con,
    cop,
    data_checks,
    emg,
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
        "ihds_balance notebooks/aprigio21_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _cop_cols = ihds.column_dictionary(con, cop, COP_COLUMN_SPECS)
    _emg_cols = ihds.column_dictionary(con, emg, EMG_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "phase_subsetting",
            "description": (
                "Retained stationary quiet-standing phases 0 (pre_fatigue) and 2 (post_fatigue) "
                "as separate ~120 s trials and excluded phase 1 (fatiguing voluntary contraction) "
                "under the quiet-standing scope."
            ),
        },
        {
            "kind": "time_reconstruction",
            "description": (
                "Converted European decimal commas to standard floating-point values and "
                "reconstructed 1,000 Hz timestamps (sample_index / 1000.0 s) from 0.0 s at the "
                "start of each quiet-standing phase."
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
            producer="ihds_balance notebooks/aprigio21_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "41 healthy adult participants (S0001..S0043, excluding 0005 and 0020).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "82 quiet-standing ~120 s trials (41 pre_fatigue phase 0 + 41 post_fatigue phase 2).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "cop": {
                    "description": f"Force-plate COP (cop_ml, cop_ap in mm) at {SAMPLING_RATE_HZ} Hz across all 82 pre-/post-fatigue quiet-standing trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _cop_cols,
                },
                "emg": {
                    "description": f"4-channel bilateral lower-limb sEMG (V) at {SAMPLING_RATE_HZ} Hz across all 82 pre-/post-fatigue quiet-standing trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _emg_cols,
                },
                "sources": {
                    "description": "Source Mendeley Data v4 archive xbgx8gbyms-4.zip with byte size and SHA-256 digest.",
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
        SELECT t.condition,
               count(*) AS trials,
               round(avg(c.sd_ml), 2) AS mean_sd_ml_mm,
               round(avg(c.sd_ap), 2) AS mean_sd_ap_mm
        FROM trials AS t
        JOIN (
            SELECT trial,
                   stddev_samp(cop_ml) AS sd_ml,
                   stddev_samp(cop_ap) AS sd_ap
            FROM cop
            GROUP BY trial
        ) AS c USING (trial)
        GROUP BY t.condition
        ORDER BY t.condition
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
