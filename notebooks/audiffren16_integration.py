import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="audiffren16 integration")

with app.setup:
    import hashlib
    import os
    import re
    import struct
    import zipfile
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
    # ihds_balance: integration of the `audiffren16` dataset

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping raw signal values, sampling rates and coordinate system unchanged. Column names
    use unit-free lowercase `snake_case`, and every modification—along with source units,
    coordinate/axis conventions, and upstream anomalies—is recorded in `metadata.json`.

    > Audiffren J, Bargiotas I, Vayatis N, Vidal PP, Ricard D (2016) A non linear scoring approach
    > for evaluating balance: classification of fallers and non-fallers. *PLOS ONE*,
    > 11(12):e0167456. <https://doi.org/10.1371/journal.pone.0167456>
    >
    > Figshare dataset v1 (CC BY 4.0): <https://doi.org/10.6084/m9.figshare.4244456.v1>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/audiffren16_integration.py
    uv run python notebooks/audiffren16_integration.py
    uv run python notebooks/audiffren16_integration.py -- --datasets DIR --out DIR
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Quiet-standing statokinesigrams from **84 elderly participants** (mean age 80.3 ± 6.4 years,
    recruited in Paris, France; Audiffren et al. 2016 excluded only medical impairments *unrelated*
    to balance control — not all neurological conditions; **24 Fallers**, **60 Non-Fallers** by
    folder structure), each recorded with **eyes open** (`openEyes`) and **eyes closed**
    (`closeEyes`) on a Nintendo Wii Balance Board (**168 trials total**):

    - **Resampling:** Inherently irregular Wii Balance Board samples were resampled upstream to
      **25 Hz** (`40 ms` step) using the SWARII algorithm; trial durations span 20–25 s (499–625
      samples).
    - **Participant ID disambiguation:** Source filenames reuse numeric indices `patient0..patient23`
      independently inside `Faller/` and `NonFaller/` for distinct individuals. Subject IDs are
      prefixed by folder group (`faller_00`..`faller_23`, `nonfaller_00`..`nonfaller_59`) with the
      raw identifier preserved in `source_subject`.
    - **Source anomaly (preserved & flagged):** Six files in `Faller/` (`patient21`, `patient22`,
      `patient23`, both EO and EC) carry the file header `Faller : False` despite residing in the
      `Faller/` directory. Both `folder_group` and `header_faller` are preserved verbatim alongside
      `qc_faller_label_mismatch`.
    - **Cross-dataset participant overlap (`OVL-1`, `AUD-2`):** Nine `Faller` subjects (18 EO/EC
      trials) share numerically identical COP time series with `bargiotas21` (recorded in
      `catalog/participant_overlap.json` and flagged via `trials.signal_sha256` plus private
      integration-layer linkage columns, which are dropped from public exports per
      `catalog/public_privacy_policy.json`) so pooled analyses never double-count participants.
    - **Mirror note:** Figshare deposit `10.6084/m9.figshare.5854593.v1` (Bargiotas 2018) is a
      byte-identical mirror (`md5=1742a9773e2ed63ebe6ef020d47fda35`) of `dataset_plosone.zip`.
    """)
    return


@app.cell
def _():
    DATASET = "audiffren16"
    SOURCE_FOLDER = "Audiffren16"
    REFERENCES = {
        "data": "https://doi.org/10.6084/m9.figshare.4244456.v1",
        "article": "https://doi.org/10.1371/journal.pone.0167456",
    }
    DATA_PATTERNS = {
        "archive": r"dataset_plosone\.zip",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    SAMPLING_RATE_HZ = 25

    MEMBER_RE = re.compile(
        r"^dataset_plosone/(Faller|NonFaller)/patient(\d+)(openEyes|closeEyes)\.txt$"
    )
    # Verified full-array matches (all samples identical to 1e-8) with bargiotas21
    OVERLAP_BARGIOTAS21 = {
        "faller_00": "faller_09",
        "faller_05": "faller_08",
        "faller_07": "faller_07",
        "faller_10": "faller_06",
        "faller_11": "faller_05",
        "faller_14": "faller_04",
        "faller_15": "faller_03",
        "faller_16": "faller_02",
        "faller_20": "faller_00",
    }

    SIGNAL_RENAMES = {
        "Time": "time",
        "X": "cop_ml",
        "Y": "cop_ap",
    }
    COORDINATE_SYSTEM = {
        "convention": "Wii Balance Board COP coordinates (source axes and signs, unchanged)",
        "axes": {
            "cop_ml": "medio-lateral center of pressure displacement (source: X, in cm)",
            "cop_ap": "antero-posterior center of pressure displacement (source: Y, in cm)",
        },
        "origin": "Wii Balance Board center (source coordinates)",
        "notes": (
            "Statokinesigrams were acquired on a Nintendo Wii Balance Board and resampled upstream "
            "to 25 Hz (40 ms step) using the SWARII algorithm (Audiffren et al., 2016, PLOS ONE). "
            "Timestamps are stored verbatim in milliseconds (0, 40, ..., ms) and COP coordinates in "
            "centimeters (cm)."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Unique folder-prefixed, zero-padded participant ID (faller_00..nonfaller_59)."},
        "source_subject": {"description": "Original filename subject token (patient0..patient59); reused across Faller and NonFaller folders."},
        "folder_group": {"description": "Directory group in dataset_plosone.zip ('faller' or 'nonfaller')."},
        "header_faller": {"description": "Boolean faller flag parsed verbatim from line 1 ('Faller : True/False') of source files."},
        "qc_faller_label_mismatch": {"description": "True when folder_group and header_faller disagree (3 subjects: faller_21, faller_22, faller_23)."},
        "overlap_bargiotas21": {"description": "Matching subject ID in bargiotas21 when EO and EC COP arrays are numerically identical across all samples; NULL otherwise."},
        "diagnosis_via_overlap": {"description": "Private integration-tier cross-study clinical note for the 9 overlapping participants (dropped from public exports per catalog/public_privacy_policy.json, AUD-2)."},
        "n_trials": {"description": "Number of quiet-standing trials for this subject (2: open and closed).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_<open|closed>)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "folder_group": {"description": "Directory group ('faller' or 'nonfaller')."},
        "header_faller": {"description": "Boolean faller flag parsed from file header line 1."},
        "qc_faller_label_mismatch": {"description": "True when folder_group and header_faller disagree."},
        "vision": {"description": "Visual condition ('open' or 'closed')."},
        "n_samples": {"description": "Number of 25 Hz samples in this trial (499..625).", "unit": "1"},
        "duration": {"description": "Elapsed trial duration from first to last sample.", "unit": "s"},
        "signal_sha256": {"description": "SHA-256 hex digest of packed IEEE-754 little-endian (time, cop_ml, cop_ap) float64 samples for machine-verifiable cross-dataset overlap checks (OVL-1)."},
        "qc_recommended_include": {"description": "True for all 168 valid COP trials (H-2'; faller-label mismatches are tagged in qc_reasons)."},
        "qc_reasons": {"description": "List of enumerated QC tags from catalog/qc_reasons.json (faller_label_mismatch when folder_group disagrees with header_faller)."},
        "source_member": {"description": "Member path inside dataset_plosone.zip."},
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "time": {"description": "Elapsed time since trial start verbatim in milliseconds (40 ms step, 25 Hz).", "unit": "ms"},
        "cop_ml": {"description": "Medio-lateral center of pressure displacement.", "unit": "cm", "axis": "ml"},
        "cop_ap": {"description": "Antero-posterior center of pressure displacement.", "unit": "cm", "axis": "ap"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Audiffren16/data/."},
        "role": {"description": "File role in integration ('archive')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        KEY,
        MEMBER_RE,
        OVERLAP_BARGIOTAS21,
        REFERENCES,
        SAMPLING_RATE_HZ,
        SIGNAL_COLUMN_SPECS,
        SIGNAL_RENAMES,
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
    ## 2. Parse archive (`subjects`, `trials`, `signals`)
    """)
    return


@app.cell
def _(MEMBER_RE, OVERLAP_BARGIOTAS21, con, source_dir):
    _zip_path = source_dir / "dataset_plosone.zip"
    _unexpected_members: list[str] = []
    _bad_headers: list[str] = []
    _header_conflicts_within_subject: list[str] = []

    _subj_meta: dict[str, dict[str, object]] = {}
    _trial_rows: list[dict[str, object]] = []
    _sig_trial: list[str] = []
    _sig_time: list[float] = []
    _sig_ml: list[float] = []
    _sig_ap: list[float] = []

    with zipfile.ZipFile(_zip_path) as _zf:
        for _member in sorted(_zf.namelist()):
            if _member.endswith("/"):
                continue
            _m = MEMBER_RE.match(_member)
            if _m is None:
                _unexpected_members.append(_member)
                continue
            _folder_raw, _num_str, _vis_raw = _m.group(1), _m.group(2), _m.group(3)
            _folder = "faller" if _folder_raw == "Faller" else "nonfaller"
            _sid = f"{_folder}_{int(_num_str):02d}"
            _vis = "open" if _vis_raw == "openEyes" else "closed"
            _tid = f"{_sid}_{_vis}"

            _lines = _zf.read(_member).decode("utf-8-sig").splitlines()
            if len(_lines) < 3 or _lines[1].strip() != "Time X Y":
                _bad_headers.append(f"{_member}: {_lines[:2]!r}")
                continue
            _hdr_line = _lines[0].strip()
            if _hdr_line == "Faller : True":
                _hdr_faller = True
            elif _hdr_line == "Faller : False":
                _hdr_faller = False
            else:
                _bad_headers.append(f"{_member}: {_hdr_line!r}")
                continue

            _mismatch = (_folder == "faller") != _hdr_faller
            _t0 = None
            _t_last = None
            _n = 0
            _h = hashlib.sha256()
            for _row in _lines[2:]:
                _row = _row.strip()
                if not _row:
                    continue
                _parts = _row.split()
                if len(_parts) != 3:
                    _bad_headers.append(f"{_member}: bad row {_row!r}")
                    break
                _t = float(_parts[0])
                _x = float(_parts[1])
                _y = float(_parts[2])
                if _t0 is None:
                    _t0 = _t
                _t_last = _t
                _sig_trial.append(_tid)
                _sig_time.append(_t)
                _sig_ml.append(_x)
                _sig_ap.append(_y)
                _h.update(struct.pack("<ddd", _t, _x, _y))
                _n += 1

            if _t0 is None or _t_last is None:
                raise ValueError(f"Empty signal file: {_member}")
            _trial_rows.append(
                {
                    "trial": _tid,
                    "subject": _sid,
                    "folder_group": _folder,
                    "header_faller": _hdr_faller,
                    "qc_faller_label_mismatch": _mismatch,
                    "vision": _vis,
                    "n_samples": _n,
                    "duration": (_t_last - _t0) / 1000.0,
                    "signal_sha256": _h.hexdigest(),
                    "qc_recommended_include": True,
                    "qc_reasons": ["faller_label_mismatch"] if _mismatch else [],
                    "source_member": _member,
                }
            )
            if _sid not in _subj_meta:
                _ovl = OVERLAP_BARGIOTAS21.get(_sid)
                _subj_meta[_sid] = {
                    "subject": _sid,
                    "source_subject": f"patient{_num_str}",
                    "folder_group": _folder,
                    "header_faller": _hdr_faller,
                    "qc_faller_label_mismatch": _mismatch,
                    "overlap_bargiotas21": _ovl,
                    "diagnosis_via_overlap": "Parkinsonism" if _ovl is not None else None,
                    "n_trials": 1,
                }
            else:
                if _subj_meta[_sid]["header_faller"] != _hdr_faller:
                    _header_conflicts_within_subject.append(_sid)
                _subj_meta[_sid]["n_trials"] = int(_subj_meta[_sid]["n_trials"]) + 1

    _subj_rows = [_subj_meta[k] for k in sorted(_subj_meta)]
    _subj_arrow = pa.table(
        {
            "subject": pa.array([r["subject"] for r in _subj_rows], type=pa.string()),
            "source_subject": pa.array([r["source_subject"] for r in _subj_rows], type=pa.string()),
            "folder_group": pa.array([r["folder_group"] for r in _subj_rows], type=pa.string()),
            "header_faller": pa.array([r["header_faller"] for r in _subj_rows], type=pa.bool_()),
            "qc_faller_label_mismatch": pa.array([r["qc_faller_label_mismatch"] for r in _subj_rows], type=pa.bool_()),
            "overlap_bargiotas21": pa.array([r["overlap_bargiotas21"] for r in _subj_rows], type=pa.string()),
            "diagnosis_via_overlap": pa.array([r["diagnosis_via_overlap"] for r in _subj_rows], type=pa.string()),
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
            "folder_group": pa.array([r["folder_group"] for r in _trial_rows], type=pa.string()),
            "header_faller": pa.array([r["header_faller"] for r in _trial_rows], type=pa.bool_()),
            "qc_faller_label_mismatch": pa.array([r["qc_faller_label_mismatch"] for r in _trial_rows], type=pa.bool_()),
            "vision": pa.array([r["vision"] for r in _trial_rows], type=pa.string()),
            "n_samples": pa.array([r["n_samples"] for r in _trial_rows], type=pa.int64()),
            "duration": pa.array([r["duration"] for r in _trial_rows], type=pa.float64()),
            "signal_sha256": pa.array([r["signal_sha256"] for r in _trial_rows], type=pa.string()),
            "qc_recommended_include": pa.array([r["qc_recommended_include"] for r in _trial_rows], type=pa.bool_()),
            "qc_reasons": pa.array([r["qc_reasons"] for r in _trial_rows], type=pa.list_(pa.string())),
            "source_member": pa.array([r["source_member"] for r in _trial_rows], type=pa.string()),
        }
    )
    con.register("_trial_arrow", _trial_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY trial")
    con.unregister("_trial_arrow")
    trials = "trials"

    _sig_arrow = pa.table(
        {
            "trial": pa.array(_sig_trial, type=pa.string()),
            "time": pa.array(_sig_time, type=pa.float64()),
            "cop_ml": pa.array(_sig_ml, type=pa.float64()),
            "cop_ap": pa.array(_sig_ap, type=pa.float64()),
        }
    )
    con.register("_sig_arrow", _sig_arrow)
    con.execute("CREATE OR REPLACE TABLE signals AS SELECT * FROM _sig_arrow ORDER BY trial, time")
    con.unregister("_sig_arrow")
    signals = "signals"

    _n_mismatch = sum(1 for r in _subj_rows if r["qc_faller_label_mismatch"])
    parse_checks = [
        ihds.Check.equal("unexpected archive members", [], _unexpected_members),
        ihds.Check.equal("malformed headers or rows", [], _bad_headers),
        ihds.Check.equal("within-subject header conflicts", [], _header_conflicts_within_subject),
        ihds.Check.equal("subjects parsed (24 Faller + 60 NonFaller)", 84, len(_subj_rows)),
        ihds.Check.equal("trials parsed (84 x 2 vision)", 168, len(_trial_rows)),
        ihds.Check.equal("folder-vs-header mismatch subjects documented", 3, _n_mismatch),
    ]
    mo.vstack(
        [
            mo.md(
                f"{len(_sig_trial):,} samples (25 Hz, time in ms) parsed from {len(_trial_rows)} "
                f"trials across {len(_subj_rows)} subjects."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT * FROM subjects WHERE qc_faller_label_mismatch OR overlap_bargiotas21 IS NOT NULL ORDER BY subject").pl(),
        ]
    )
    return parse_checks, signals, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(KEY, SUBJECT_KEY, TIME, con, parse_checks, signals, sources, subjects, trials):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    data_checks = (
        parse_checks
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, signals)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, signals, KEY, label="signals")
        + ihds.check_signals(
            con,
            signals,
            key=KEY,
            time=TIME,
            sampling_rate=0.025,  # 25 Hz with time stored verbatim in ms (dt = 40.0 ms)
            start_time=0.0,
            tolerance=1e-9,
            label="signals (25 Hz, time in ms)",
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
    REFERENCES,
    SAMPLING_RATE_HZ,
    SIGNAL_COLUMN_SPECS,
    SIGNAL_RENAMES,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
    inventory_checks,
    out_dir,
    signals,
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
        "ihds_balance notebooks/audiffren16_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _sig_cols = ihds.column_dictionary(
        con, signals, SIGNAL_COLUMN_SPECS, source_names={v: k for k, v in SIGNAL_RENAMES.items()}
    )
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "column_renaming",
            "description": "Normalized statokinesigram columns (Time, X, Y) to unit-free lowercase snake_case (time, cop_ml, cop_ap).",
            "tables": {"signals": SIGNAL_RENAMES},
        },
        {
            "kind": "identifier_disambiguation",
            "description": (
                "Prefixed numeric patient IDs by directory group (faller_00..faller_23, "
                "nonfaller_00..nonfaller_59) because Faller/ and NonFaller/ independently reuse "
                "patient0..patient23 for distinct individuals."
            ),
        },
        {
            "kind": "qc_annotation",
            "description": (
                "Preserved both folder_group and header_faller verbatim and flagged the 3 subjects "
                "(faller_21, faller_22, faller_23; 6 trials) where Faller/ directory membership "
                "disagrees with file header 'Faller : False'. Also recorded exact signal overlap "
                "of 9 Faller subjects (18 trials) with bargiotas21."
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
            producer="ihds_balance notebooks/audiffren16_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "84 elderly participants (24 Faller folder, 60 NonFaller folder) with header-mismatch and cross-dataset overlap flags.",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "168 quiet-standing EO/EC trials (20-25 s, 499-625 samples at 25 Hz).",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": f"Wii Balance Board COP (cop_ml, cop_ap in cm; SWARII-resampled at {SAMPLING_RATE_HZ} Hz, time verbatim in ms) across 168 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": SAMPLING_RATE_HZ,
                    "columns": _sig_cols,
                },
                "sources": {
                    "description": "Source archive dataset_plosone.zip with byte size and SHA-256 digest.",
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
        SELECT t.folder_group,
               t.vision,
               count(*) AS trials,
               round(avg(s.sd_ml), 3) AS mean_sd_ml_cm,
               round(avg(s.sd_ap), 3) AS mean_sd_ap_cm
        FROM trials AS t
        JOIN (
            SELECT trial,
                   stddev_samp(cop_ml) AS sd_ml,
                   stddev_samp(cop_ap) AS sd_ap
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
