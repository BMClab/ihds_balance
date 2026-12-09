import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="oreilly25 integration")

with app.setup:
    import os
    import re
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
    # ihds_balance: integration of the `oreilly25` dataset

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping raw signal values, sampling rates and coordinate system unchanged. To make access
    uniform across SQL, Python, R and MATLAB, column names use unit-free lowercase `snake_case`,
    and every modification—along with source units, coordinate/axis conventions and original headers—
    is recorded in `metadata.json`. **Harmonization** is a later step.

    > O'Reilly D, Shaw W, Hilt P, de Castro Aguiar R, Astill SL, Delis I (2025) Quantifying the
    > diverse contributions of hierarchical muscle interactions to motor function. *iScience*,
    > 28(1):111613. <https://doi.org/10.1016/j.isci.2024.111613>
    >
    > O'Reilly D (2025) Balance board EMG and Stabilometer data. Figshare dataset.
    > <https://doi.org/10.6084/m9.figshare.29594546.v1>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/oreilly25_integration.py              # interactive
    uv run python notebooks/oreilly25_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/oreilly25_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/oreilly25_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/OReilly25/data` in the repository (a local link to the dataset
    collection), from `$IHDS_DATASETS/OReilly25/data`, or from `--datasets`. Outputs go to
    `data/integrated/oreilly25/`, which git ignores, or to `<--out>/oreilly25/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Unstable-base standing balance recordings on a single-axis balance board / stabilometer (30 s
    per trial, 10 trials per participant) with bilateral lower-limb surface EMG:

    - **Paired EMG + stabilometer subjects (3 documented 2-letter subject cohorts; 3 × 10 = 30 trials):**
      - Stabilometer board angle (`100 Hz`, 3,000 samples/trial, degrees): 10 unprefixed `trial_1..10.txt`
        files plus 20 two-letter-prefixed `<cc>_trial_1..10.txt` files. Pairing of the unprefixed
        `trial_1..10.txt` series with the remaining EMG subject cohort is confirmed by cross-correlation
        between 5 Hz EMG envelopes and board angle (`mean max |r| = 0.51` vs `0.22` noise baseline across
        unpaired series, matching the two explicitly prefixed cohorts at `0.51` and `0.72`).
      - Surface EMG (`1,500 Hz`, 45,000 samples/trial, Noraxon MR32 ASCII, microvolts): 8 bilateral
        lower-limb muscles (`RT/LT` medial gastrocnemius, tibialis anterior, biceps femoris, rectus
        femoris) plus auxiliary `Channel 17` (volt, identically 0 in all files).
    - **Stabilometer-only subjects (`Pilot`, `Unlabeled`; 2 × 10 = 20 trials):**
      - `Pilot_trial_1..10.txt` and `Trial 1..10.txt` (100 Hz, 3,000 samples/trial, degrees),
        deposited without accompanying EMG files.
    - **Excluded auxiliary files:** `test1.txt` (3.3 s, 330-sample static bench test with angle in
      `[-0.03, +0.47]` deg) and `tutorial_Code.m` (MATLAB tutorial script).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    Because stabilometer tilt (100 Hz, 50 trials) and surface EMG (1,500 Hz, 30 trials) have
    different sampling rates and trial coverage, they are stored in separate flat tables:

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | 5 subject groups (3 paired EMG+stabilometer cohorts, `Pilot`, `Unlabeled`), `has_emg`, `n_trials`, `recording_date` |
    | `trials.parquet` | trial | `trial` | 50 balance-board trials (`<subject>_T01..T10`) with modality flags, timestamps and sample counts |
    | `signals.parquet` | sample | `(trial, time)` | 100 Hz stabilometer `sample`, `time` (`s`), and `board_angle` (`deg`) across all 50 trials (150,000 rows) |
    | `emg.parquet` | sample | `(trial, sample)` | 1,500 Hz Noraxon sEMG (`sample`, `time`, 8 muscles in `uV` + `channel_17` in `V`) across 30 trials (1,350,000 rows) |
    | `sources.parquet` | source file | `file` | Relative path, role, byte size and SHA-256 of all 80 source data files (50 stabilometer + 30 EMG) |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, `source_name`), conventions and modifications |

    **Changes relative to the source:** none to numerical signal values, units or sampling rates.
    Headerless 3-column stabilometer text files and 5-line Noraxon MR32 ASCII headers are parsed into
    typed `float64` / `int64` tables, column names are normalized to unit-free lowercase
    `snake_case`, and `test1.txt` and `tutorial_Code.m` are excluded. Note that stabilometer sample 0
    in every source trial is recorded as `0.000` before the first active angle reading at sample 1
    (`t = 0.01 s`); this source acquisition artifact is preserved verbatim.
    """)
    return


@app.cell
def _():
    DATASET = "oreilly25"
    SOURCE_FOLDER = "OReilly25"
    REFERENCES = {
        "data": "https://doi.org/10.6084/m9.figshare.29594546.v1",
        "article": "https://doi.org/10.1016/j.isci.2024.111613",
    }
    DATA_PATTERNS = {
        "emg": r"[A-Z]{2}_Trial_(?:[1-9]|10)\.txt",
        "stabilometer": r"(?:[a-z]{2}_trial_|trial_|Pilot_trial_|Trial )(?:[1-9]|10)\.txt",
    }
    IGNORED_FILES = {
        "test1.txt": "3.3 s (330-sample) static bench test recording (angle -0.03..+0.47 deg), not a participant balance trial",
        "tutorial_Code.m": "MATLAB example analysis script shipped with the Figshare deposit",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    STAB_SAMPLING_RATE_HZ = 100
    EMG_SAMPLING_RATE_HZ = 1500

    EMG_EXPECTED_HEADER = (
        '"Time,s"\t"RT MED. GASTRO,uV"\t"RT TIB.ANT.,uV"\t"RT BICEPS FEM.,uV"\t'
        '"RT RECTUS FEM.,uV"\t"LT MED. GASTRO,uV"\t"LT TIB.ANT.,uV"\t'
        '"LT BICEPS FEM.,uV"\t"LT RECTUS FEM.,uV"\t"Channel 17,volt"'
    )
    EMG_COLUMNS = [
        ("Time,s", "time", "s", "Elapsed time from Noraxon MR32 export (rounded to 0.0001 s at 1,500 Hz)."),
        ("RT MED. GASTRO,uV", "emg_r_mg", "uV", "Right medial gastrocnemius surface EMG."),
        ("RT TIB.ANT.,uV", "emg_r_ta", "uV", "Right tibialis anterior surface EMG."),
        ("RT BICEPS FEM.,uV", "emg_r_bf", "uV", "Right biceps femoris surface EMG."),
        ("RT RECTUS FEM.,uV", "emg_r_rf", "uV", "Right rectus femoris surface EMG."),
        ("LT MED. GASTRO,uV", "emg_l_mg", "uV", "Left medial gastrocnemius surface EMG."),
        ("LT TIB.ANT.,uV", "emg_l_ta", "uV", "Left tibialis anterior surface EMG."),
        ("LT BICEPS FEM.,uV", "emg_l_bf", "uV", "Left biceps femoris surface EMG."),
        ("LT RECTUS FEM.,uV", "emg_l_rf", "uV", "Left rectus femoris surface EMG."),
        ("Channel 17,volt", "channel_17", "V", "Noraxon auxiliary Channel 17 (identically 0.0 V across all 30 files)."),
    ]
    EMG_RENAMES = {src: dst for src, dst, _, _ in EMG_COLUMNS}

    STAB_SPECIAL_PREFIX_TO_SUBJECT = {
        "Pilot_trial_": "Pilot",
        "Trial ": "Unlabeled",
    }
    EMG_RE = re.compile(r"^([A-Z]{2})_Trial_(\d+)\.txt$")
    STAB_RE = re.compile(r"^([a-z]{2}_trial_|trial_|Pilot_trial_|Trial )(\d+)\.txt$")

    COORDINATE_SYSTEM = {
        "convention": "Single-axis balance board / stabilometer angular displacement (source sign convention, unchanged)",
        "axes": {
            "board_angle": "balance board tilt angle relative to horizontal (0 deg = level, approx. +/-16 deg range)",
        },
        "origin": "Horizontal level balance board (0 deg)",
        "notes": (
            "Stabilometer files are headerless 3-column tab-separated text files at 100 Hz "
            "(sample index, time in s, board angle in deg). Sample 0 is 0.000 deg in every source "
            "file before the first active reading at sample 1 (t = 0.01 s). As a task property "
            "(ORE-1), the balance board starts resting on its mechanical stop (<= -14 deg) in 42/50 "
            "trials (median 0.95 s before leaving the stop) and hits |board_angle| >= 15 deg in "
            "12.5% of all samples (2-29% per trial, including 8,551/87,016 post-initial samples across "
            "all 30 recommended trials); per-trial t_first_off_stop_s, frac_at_stop, "
            "n_stop_samples_in_window, max_contiguous_stop_free_s, and qc_window_start_s/end_s are "
            "provided in trials.parquet. Surface EMG was exported "
            "from Noraxon MR32 at 1,500 Hz in microvolts with timestamps rounded to 0.0001 s "
            "(alternating 0.6/0.7 ms steps, so emg.parquet is keyed by integer (trial, sample), "
            "ORE-3). Note: the iScience article reports 2,000 Hz EMG acquisition, whereas all 30 "
            "deposited Noraxon files are 1,500 Hz exports. Pilot and Unlabeled groups lack paired "
            "EMG and participant provenance; filter is_documented_cohort = true (or "
            "qc_recommended_include = true) to restrict to the 3 documented paired cohorts."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Participant / group identifier (3 documented paired cohorts plus 'Pilot' and 'Unlabeled'; remapped to opaque IDs in public exports)."},
        "is_documented_cohort": {
            "description": "True for the 3 paired EMG+stabilometer cohorts; False for undocumented Pilot and Unlabeled stabilometer-only groups.",
        },
        "has_emg": {"description": "Whether paired 1,500 Hz Noraxon sEMG recordings are present for this subject."},
        "n_trials": {"description": "Number of 30 s balance-board trials recorded (10 per subject).", "unit": "1"},
        "recording_date": {"description": "Session date (YYYY-MM-DD) parsed from Noraxon MR32 header when EMG is present; NULL otherwise."},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique trial identifier (<subject>_T<01..10>)."},
        "subject": {"description": "Participant / group identifier."},
        "is_documented_cohort": {
            "description": "True for paired EMG+stabilometer cohorts; False for undocumented Pilot and Unlabeled groups.",
        },
        "trial_number": {"description": "Sequential trial number within participant (1..10).", "unit": "1"},
        "has_emg": {"description": "Whether a paired 1,500 Hz sEMG file exists for this trial."},
        "emg_recorded_at": {"description": "ISO-8601 timestamp parsed from Noraxon MR32 'Date' header; NULL for stabilometer-only trials."},
        "n_samples_stabilometer": {"description": "Number of 100 Hz stabilometer samples (3,000).", "unit": "1"},
        "n_samples_emg": {"description": "Number of 1,500 Hz EMG samples (45,000 when present; NULL otherwise).", "unit": "1"},
        "stabilometer_file": {"description": "Source filename of the 100 Hz stabilometer recording."},
        "emg_file": {"description": "Source filename of the 1,500 Hz Noraxon EMG recording; NULL when absent."},
        "t_first_off_stop_s": {
            "description": "First timestamp (sample >= 1) where |board_angle| < 14.0 deg (leaving initial mechanical stop; median 0.95 s, ORE-1).",
            "unit": "s",
        },
        "frac_at_stop": {
            "description": "Fraction of samples in this trial with |board_angle| >= 15.0 deg (board resting against mechanical stop, ORE-1).",
            "unit": "1",
        },
        "n_stop_samples_in_window": {
            "description": "Count of 100 Hz samples within [qc_window_start_s, qc_window_end_s] with |board_angle| >= 15.0 deg (subsequent mechanical-stop contacts after initial lift-off).",
            "unit": "1",
        },
        "max_contiguous_stop_free_s": {
            "description": "Longest contiguous duration (s) within [qc_window_start_s, qc_window_end_s] with |board_angle| < 15.0 deg (contiguous samples / 100.0).",
            "unit": "s",
        },
        "qc_window_start_s": {
            "description": "Recommended active-balance window start (t_first_off_stop_s, excluding sample-0 zero artifact and initial stop dwell).",
            "unit": "s",
        },
        "qc_window_end_s": {
            "description": "Recommended active-balance window end (29.99 s).",
            "unit": "s",
        },
        "qc_recommended_include": {
            "description": "True for the 30 documented paired-cohort trials; False for the 20 undocumented Pilot/Unlabeled stabilometer-only trials.",
        },
        "qc_reasons": {
            "description": "List of machine-readable QC flags (['undocumented_cohort_no_emg'] for Pilot/Unlabeled; empty otherwise).",
        },
    }
    SIGNAL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "sample": {"description": "Zero-based integer sample index from source column 1 (0..2999).", "unit": "1"},
        "time": {"description": "Elapsed time from source column 2 (0.00..29.99 s at 100 Hz).", "unit": "s"},
        "board_angle": {"description": "Balance board / stabilometer angular displacement from source column 3.", "unit": "deg"},
    }
    EMG_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial."},
        "sample": {"description": "Zero-based integer sample index at 1,500 Hz (0..44999), used with trial as primary key to avoid rounded-float time PK (ORE-3).", "unit": "1"},
        **{dst: {"description": desc, "unit": unit} for _, dst, unit, desc in EMG_COLUMNS},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/OReilly25/data/."},
        "role": {"description": "File role in integration ('stabilometer' or 'emg')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        EMG_COLUMNS,
        EMG_COLUMN_SPECS,
        EMG_EXPECTED_HEADER,
        EMG_RE,
        EMG_RENAMES,
        EMG_SAMPLING_RATE_HZ,
        IGNORED_FILES,
        KEY,
        REFERENCES,
        SIGNAL_COLUMN_SPECS,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        STAB_SPECIAL_PREFIX_TO_SUBJECT,
        STAB_RE,
        STAB_SAMPLING_RATE_HZ,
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

    Every file under `datasets/OReilly25/data/` must match `stabilometer` (50 files), `emg`
    (30 files), or the explicit `IGNORED_FILES` list (`test1.txt`, `tutorial_Code.m`).
    """)
    return


@app.cell
def _(DATA_PATTERNS, IGNORED_FILES, con, source_dir):
    inv = ihds.inventory(
        source_dir,
        metadata=(),
        data_patterns=DATA_PATTERNS,
        ignored=IGNORED_FILES,
        recursive=False,
    )
    inventory_checks = inv.checks() + [
        ihds.Check.equal("stabilometer files matched", 50, len(inv.groups["stabilometer"])),
        ihds.Check.equal("emg files matched", 30, len(inv.groups["emg"])),
    ]
    sources = ihds.source_manifest(con, inv)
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


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 2. Metadata & signals (`subjects`, `trials`, `signals`, `emg`)

    All 50 stabilometer files (100 Hz) and 30 Noraxon MR32 EMG files (1,500 Hz) are parsed into
    PyArrow tables and registered in DuckDB.
    """)
    return


@app.cell
def _(
    EMG_COLUMNS,
    EMG_EXPECTED_HEADER,
    EMG_RE,
    STAB_RE,
    STAB_SPECIAL_PREFIX_TO_SUBJECT,
    con,
    inv,
    source_dir,
):
    _bad_stab: list[str] = []
    _bad_emg: list[str] = []

    # Discover the 3 documented 2-letter subject codes dynamically from EMG filenames
    emg_by_trial: dict[str, tuple[str, str, int, np.ndarray]] = {}
    emg_subjects: set[str] = set()
    for rel in sorted(inv.groups["emg"]):
        m = EMG_RE.match(rel)
        if m is None:
            _bad_emg.append(rel)
            continue
        subject = m.group(1)
        emg_subjects.add(subject)
        trial_num = int(m.group(2))
        trial_id = f"{subject}_T{trial_num:02d}"
        text_lines = (source_dir / rel).read_text(encoding="utf-8").splitlines()
        if (
            len(text_lines) != 45005
            or text_lines[0].strip() != "MR32 ASCII"
            or text_lines[2].split("\t") != ["Frequency", "1500"]
            or text_lines[4].strip() != EMG_EXPECTED_HEADER
        ):
            _bad_emg.append(rel)
            continue
        date_parts = text_lines[3].split("\t")
        recorded_iso = datetime.strptime(date_parts[1].strip(), "%d-%m-%Y %H:%M:%S").isoformat()
        arr = np.loadtxt(source_dir / rel, skiprows=5, dtype=np.float64)
        if arr.ndim != 2 or arr.shape != (45000, 10):
            _bad_emg.append(rel)
            continue
        emg_by_trial[trial_id] = (rel, recorded_iso, arr.shape[0], arr)

    # Identify explicitly prefixed 2-letter stabilometer subjects and pair unprefixed trial_*.txt with the remaining EMG subject
    _explicit_stab_subjects: set[str] = set()
    for rel in sorted(inv.groups["stabilometer"]):
        m = STAB_RE.match(rel)
        if m is not None and m.group(1).endswith("_trial_") and len(m.group(1)) == 9 and m.group(1)[:2].islower():
            _explicit_stab_subjects.add(m.group(1)[:2].upper())
    _unmatched_emg = sorted(emg_subjects - _explicit_stab_subjects)
    if len(_unmatched_emg) != 1:
        raise ValueError(
            f"Expected exactly 1 unprefixed EMG subject for trial_*.txt pairing, found {len(_unmatched_emg)}"
        )
    _unprefixed_subject = _unmatched_emg[0]

    stab_by_trial: dict[str, tuple[str, int, str, np.ndarray]] = {}
    for rel in sorted(inv.groups["stabilometer"]):
        m = STAB_RE.match(rel)
        if m is None:
            _bad_stab.append(rel)
            continue
        prefix = m.group(1)
        if prefix in STAB_SPECIAL_PREFIX_TO_SUBJECT:
            subject = STAB_SPECIAL_PREFIX_TO_SUBJECT[prefix]
        elif prefix == "trial_":
            subject = _unprefixed_subject
        elif prefix.endswith("_trial_") and len(prefix) == 9 and prefix[:2].islower():
            subject = prefix[:2].upper()
        else:
            _bad_stab.append(rel)
            continue
        trial_num = int(m.group(2))
        trial_id = f"{subject}_T{trial_num:02d}"
        arr = np.loadtxt(source_dir / rel, dtype=np.float64)
        if arr.ndim != 2 or arr.shape != (3000, 3) or not np.array_equal(arr[:, 0], np.arange(3000, dtype=np.float64)):
            _bad_stab.append(rel)
            continue
        stab_by_trial[trial_id] = (subject, trial_num, rel, arr)

    trial_ids = sorted(stab_by_trial.keys(), key=lambda t: (stab_by_trial[t][0], stab_by_trial[t][1]))

    trial_rows = {
        "trial": [],
        "subject": [],
        "trial_number": [],
        "has_emg": [],
        "emg_recorded_at": [],
        "n_samples_stabilometer": [],
        "n_samples_emg": [],
        "stabilometer_file": [],
        "emg_file": [],
        "t_first_off_stop_s": [],
        "frac_at_stop": [],
        "n_stop_samples_in_window": [],
        "max_contiguous_stop_free_s": [],
        "qc_window_start_s": [],
        "qc_window_end_s": [],
        "qc_recommended_include": [],
        "qc_reasons": [],
    }
    subj_dates: dict[str, set[str]] = {}
    subj_counts: dict[str, int] = {}
    subj_has_emg: dict[str, bool] = {}

    for tid in trial_ids:
        subj, tnum, sfile, sarr = stab_by_trial[tid]
        emg_info = emg_by_trial.get(tid)
        has_emg = emg_info is not None
        _angles = sarr[:, 2]
        _times = sarr[:, 1]
        _off_mask = (np.arange(len(_angles)) >= 1) & (np.abs(_angles) < 14.0)
        _t_off = float(_times[np.argmax(_off_mask)]) if _off_mask.any() else float(_times[-1])
        _frac_stop = float(np.mean(np.abs(_angles) >= 15.0))
        _win_mask = _times >= _t_off
        _win_stop = np.abs(_angles[_win_mask]) >= 15.0
        _n_stop_win = int(_win_stop.sum())
        _best_free = 0
        _cur_free = 0
        for _is_stop in _win_stop:
            if not _is_stop:
                _cur_free += 1
                if _cur_free > _best_free:
                    _best_free = _cur_free
            else:
                _cur_free = 0
        _max_stop_free_s = float(_best_free / 100.0)
        _is_doc = subj in emg_subjects
        trial_rows["trial"].append(tid)
        trial_rows["subject"].append(subj)
        trial_rows["trial_number"].append(tnum)
        trial_rows["has_emg"].append(has_emg)
        trial_rows["emg_recorded_at"].append(emg_info[1] if has_emg else None)
        trial_rows["n_samples_stabilometer"].append(int(sarr.shape[0]))
        trial_rows["n_samples_emg"].append(int(emg_info[2]) if has_emg else None)
        trial_rows["stabilometer_file"].append(sfile)
        trial_rows["emg_file"].append(emg_info[0] if has_emg else None)
        trial_rows["t_first_off_stop_s"].append(_t_off)
        trial_rows["frac_at_stop"].append(_frac_stop)
        trial_rows["n_stop_samples_in_window"].append(_n_stop_win)
        trial_rows["max_contiguous_stop_free_s"].append(_max_stop_free_s)
        trial_rows["qc_window_start_s"].append(_t_off)
        trial_rows["qc_window_end_s"].append(float(_times[-1]))
        trial_rows["qc_recommended_include"].append(_is_doc)
        trial_rows["qc_reasons"].append([] if _is_doc else ["undocumented_cohort_no_emg"])

        subj_counts[subj] = subj_counts.get(subj, 0) + 1
        subj_has_emg[subj] = subj_has_emg.get(subj, False) or has_emg
        if has_emg:
            subj_dates.setdefault(subj, set()).add(emg_info[1][:10])

    _trials_arrow = pa.table(
        {
            "trial": pa.array(trial_rows["trial"], type=pa.string()),
            "subject": pa.array(trial_rows["subject"], type=pa.string()),
            "is_documented_cohort": pa.array(
                [s in emg_subjects for s in trial_rows["subject"]], type=pa.bool_()
            ),
            "trial_number": pa.array(trial_rows["trial_number"], type=pa.int64()),
            "has_emg": pa.array(trial_rows["has_emg"], type=pa.bool_()),
            "emg_recorded_at": pa.array(trial_rows["emg_recorded_at"], type=pa.string()),
            "n_samples_stabilometer": pa.array(trial_rows["n_samples_stabilometer"], type=pa.int64()),
            "n_samples_emg": pa.array(trial_rows["n_samples_emg"], type=pa.int64()),
            "stabilometer_file": pa.array(trial_rows["stabilometer_file"], type=pa.string()),
            "emg_file": pa.array(trial_rows["emg_file"], type=pa.string()),
            "t_first_off_stop_s": pa.array(trial_rows["t_first_off_stop_s"], type=pa.float64()),
            "frac_at_stop": pa.array(trial_rows["frac_at_stop"], type=pa.float64()),
            "n_stop_samples_in_window": pa.array(trial_rows["n_stop_samples_in_window"], type=pa.int64()),
            "max_contiguous_stop_free_s": pa.array(trial_rows["max_contiguous_stop_free_s"], type=pa.float64()),
            "qc_window_start_s": pa.array(trial_rows["qc_window_start_s"], type=pa.float64()),
            "qc_window_end_s": pa.array(trial_rows["qc_window_end_s"], type=pa.float64()),
            "qc_recommended_include": pa.array(trial_rows["qc_recommended_include"], type=pa.bool_()),
            "qc_reasons": pa.array(trial_rows["qc_reasons"], type=pa.list_(pa.string())),
        }
    )
    con.register("_trials_arrow", _trials_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trials_arrow")
    con.unregister("_trials_arrow")
    trials = "trials"

    subject_names = sorted(subj_counts.keys())
    _subjects_arrow = pa.table(
        {
            "subject": pa.array(subject_names, type=pa.string()),
            "is_documented_cohort": pa.array(
                [s in emg_subjects for s in subject_names], type=pa.bool_()
            ),
            "has_emg": pa.array([subj_has_emg[s] for s in subject_names], type=pa.bool_()),
            "n_trials": pa.array([subj_counts[s] for s in subject_names], type=pa.int64()),
            "recording_date": pa.array(
                [sorted(subj_dates[s])[0] if s in subj_dates else None for s in subject_names],
                type=pa.string(),
            ),
        }
    )
    con.register("_subjects_arrow", _subjects_arrow)
    con.execute("CREATE OR REPLACE TABLE subjects AS SELECT * FROM _subjects_arrow")
    con.unregister("_subjects_arrow")
    subjects = "subjects"

    sig_trials, sig_samples, sig_times, sig_angles = [], [], [], []
    for tid in trial_ids:
        _, _, _, sarr = stab_by_trial[tid]
        n = sarr.shape[0]
        sig_trials.append(pa.array([tid] * n, type=pa.string()))
        sig_samples.append(pa.array(sarr[:, 0].astype(np.int64), type=pa.int64()))
        sig_times.append(pa.array(sarr[:, 1], type=pa.float64()))
        sig_angles.append(pa.array(sarr[:, 2], type=pa.float64()))
    _signals_arrow = pa.table(
        {
            "trial": pa.chunked_array(sig_trials).combine_chunks(),
            "sample": pa.chunked_array(sig_samples).combine_chunks(),
            "time": pa.chunked_array(sig_times).combine_chunks(),
            "board_angle": pa.chunked_array(sig_angles).combine_chunks(),
        }
    )
    con.register("_signals_arrow", _signals_arrow)
    con.execute("CREATE OR REPLACE TABLE signals AS SELECT * FROM _signals_arrow")
    con.unregister("_signals_arrow")
    signals = "signals"

    emg_col_names = [dst for _, dst, _, _ in EMG_COLUMNS]
    emg_trial_chunks = []
    emg_sample_chunks = []
    emg_val_chunks: list[list[pa.Array]] = [[] for _ in emg_col_names]
    # ORE-3: verify EMG-to-board-angle cross-correlation pairing for all 30 paired trials
    _paired_tids = [t for t in trial_ids if t in emg_by_trial]
    _kernel = np.ones(20, dtype=np.float64) / 20.0
    _emg_env_100hz: dict[str, np.ndarray] = {}
    _ang_100hz: dict[str, np.ndarray] = {}
    for tid in _paired_tids:
        _, _, n, earr = emg_by_trial[tid]
        emg_trial_chunks.append(pa.array([tid] * n, type=pa.string()))
        emg_sample_chunks.append(pa.array(np.arange(n, dtype=np.int64), type=pa.int64()))
        for j in range(len(emg_col_names)):
            emg_val_chunks[j].append(pa.array(earr[:, j], type=pa.float64()))
        # Per-muscle smoothed (~5 Hz) rectified envelopes downsampled 15x to 100 Hz
        _m_cols = []
        for _mc in range(1, 9):
            _v = np.abs(earr[:, _mc]).reshape(3000, 15).mean(axis=1)
            _v = np.convolve(_v, _kernel, mode="same")
            _m_cols.append((_v - _v.mean()) / (_v.std() + 1e-12))
        _emg_env_100hz[tid] = np.stack(_m_cols, axis=0)
        _ang = stab_by_trial[tid][3][:, 2]
        _ang_100hz[tid] = (_ang - _ang.mean()) / (_ang.std() + 1e-12)

    def _mean_r2_xcorr(envs: np.ndarray, ang: np.ndarray) -> float:
        return max(
            float(
                np.mean(
                    (envs[:, max(0, lag) : 3000 + min(0, lag)] @ ang[max(0, -lag) : 3000 - max(0, lag)] / 3000.0) ** 2
                )
            )
            for lag in range(-20, 21, 2)
        )

    _pairing_correct = 0
    for _t_emg in _paired_tids:
        _e = _emg_env_100hz[_t_emg]
        _best_match = max(_paired_tids, key=lambda _t_ang: _mean_r2_xcorr(_e, _ang_100hz[_t_ang]))
        if _best_match == _t_emg:
            _pairing_correct += 1

    _emg_arrow = pa.table(
        {
            "trial": pa.chunked_array(emg_trial_chunks).combine_chunks(),
            "sample": pa.chunked_array(emg_sample_chunks).combine_chunks(),
            **{
                col: pa.chunked_array(emg_val_chunks[j]).combine_chunks()
                for j, col in enumerate(emg_col_names)
            },
        }
    )
    con.register("_emg_arrow", _emg_arrow)
    con.execute("CREATE OR REPLACE TABLE emg AS SELECT * FROM _emg_arrow")
    con.unregister("_emg_arrow")
    emg = "emg"

    parse_checks = [
        ihds.Check.equal("all 50 stabilometer files match expected 3000x3 layout", [], _bad_stab),
        ihds.Check.equal("all 30 EMG files match expected Noraxon MR32 45000x10 layout", [], _bad_emg),
        ihds.Check.equal("subjects found", 5, len(subject_names)),
        ihds.Check.equal("trials found", 50, len(trial_ids)),
        ihds.Check.equal("all EMG trials present in stabilometer trials", set(), set(emg_by_trial) - set(stab_by_trial)),
        ihds.Check.equal(
            "EMG-to-stabilometer cross-correlation recovers all 30 paired trials (ORE-3)",
            30,
            _pairing_correct,
        ),
    ]
    mo.vstack(
        [
            mo.md(
                f"{con.sql(f'SELECT count(*) FROM {signals}').fetchall()[0][0]:,} stabilometer samples (100 Hz) and "
                f"{con.sql(f'SELECT count(*) FROM {emg}').fetchall()[0][0]:,} EMG samples (1,500 Hz) "
                f"read from {len(inv.data)} files."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql(f"SELECT * FROM {subjects}").pl(),
            con.sql(f"SELECT * FROM {trials} LIMIT 5").pl(),
        ]
    )
    return emg, parse_checks, signals, subjects, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks

    Every table uses valid lowercase `snake_case` names, keys match across `subjects`, `trials`,
    `signals` (all 50 trials at 100 Hz) and `emg` (30 paired trials at 1,500 Hz), with zero missing
    or non-finite values.
    """)
    return


@app.cell
def _(
    EMG_SAMPLING_RATE_HZ,
    KEY,
    STAB_SAMPLING_RATE_HZ,
    SUBJECT_KEY,
    TIME,
    con,
    emg,
    parse_checks,
    signals,
    sources,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    _emg_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE has_emg)"
    data_checks = (
        parse_checks
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, signals)
        + ihds.check_column_names(con, emg)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, trials, signals, KEY, label="signals")
        + ihds.check_keys(con, _emg_trials, emg, KEY, label="emg")
        + ihds.check_signals(
            con,
            signals,
            key=KEY,
            time=TIME,
            sampling_rate=STAB_SAMPLING_RATE_HZ,
            samples_per_key=3000,
            start_time=0.0,
            tolerance=1e-6,
            label="signals",
        )
        + ihds.check_signals(
            con,
            emg,
            key=KEY,
            time=TIME,
            sampling_rate=EMG_SAMPLING_RATE_HZ,
            samples_per_key=45000,
            start_time=0.0,
            tolerance=1e-4,
            label="emg",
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
    EMG_RENAMES,
    EMG_SAMPLING_RATE_HZ,
    KEY,
    REFERENCES,
    SIGNAL_COLUMN_SPECS,
    SOURCES_COLUMN_SPECS,
    STAB_SAMPLING_RATE_HZ,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    con,
    data_checks,
    emg,
    inv,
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
        "ihds_balance notebooks/oreilly25_integration.py",
        **REFERENCES,
    )
    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _sig_cols = ihds.column_dictionary(
        con,
        signals,
        SIGNAL_COLUMN_SPECS,
        source_names={"sample": "col_1", "time": "col_2", "board_angle": "col_3"},
    )
    _emg_cols = ihds.column_dictionary(
        con,
        emg,
        EMG_COLUMN_SPECS,
        source_names={v: k for k, v in EMG_RENAMES.items()},
    )
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "modality_table_split",
            "description": (
                "Stored 100 Hz stabilometer trials (50 trials) in signals.parquet and 1,500 Hz "
                "Noraxon MR32 surface EMG recordings (30 trials) in emg.parquet without resampling. "
                "Note: the accompanying iScience article mentions 2,000 Hz EMG, whereas all 30 "
                "deposited Noraxon files are exported at 1,500 Hz."
            ),
        },
        {
            "kind": "column_renaming",
            "description": (
                "Named headerless 3-column stabilometer files (sample, time, board_angle) and "
                "normalized Noraxon MR32 headers to unit-free lowercase snake_case."
            ),
            "tables": {
                "emg": EMG_RENAMES,
            },
        },
        {
            "kind": "metadata_from_filenames_and_headers",
            "description": (
                "Derived subjects.parquet (5 subject groups) and trials.parquet (50 trials) from "
                "filenames and Noraxon MR32 Date headers, flagging the 3 documented paired cohorts "
                "vs undocumented stabilometer-only groups (Pilot, Unlabeled) via "
                "is_documented_cohort. Paired unprefixed trial_1..10.txt with the remaining EMG cohort "
                "based on EMG-to-board-angle envelope correlation (mean max |r| = 0.51 vs 0.22 baseline)."
            ),
        },
        {
            "kind": "excluded_files",
            "description": "Excluded static bench test file (test1.txt) and MATLAB tutorial script (tutorial_Code.m).",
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
                con, trials, _sd / "trials.parquet", order_by=[SUBJECT_KEY, "trial_number"], metadata=_metadata
            ),
            "signals": ihds.write_parquet(
                con, signals, _sd / "signals.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "emg": ihds.write_parquet(
                con, emg, _sd / "emg.parquet", order_by=[KEY, "sample"], metadata=_metadata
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
            producer="ihds_balance notebooks/oreilly25_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant / group index (3 documented cohorts with paired EMG + stabilometer; Pilot and Unlabeled stabilometer-only).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Trial index for all 50 balance-board trials (30 s each) with cohort, EMG pairing, and recording timestamps.",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "signals": {
                    "description": f"Stabilometer balance-board tilt angle (deg) at {STAB_SAMPLING_RATE_HZ} Hz across all 50 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": STAB_SAMPLING_RATE_HZ,
                    "columns": _sig_cols,
                },
                "emg": {
                    "description": f"Bilateral lower-limb surface EMG (8 muscles in uV + auxiliary Channel 17 in V) at {EMG_SAMPLING_RATE_HZ} Hz across 30 documented paired-cohort trials, keyed by integer (trial, sample).",
                    "primary_key": [KEY, "sample"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": EMG_SAMPLING_RATE_HZ,
                    "columns": _emg_cols,
                },
                "sources": {
                    "description": "Inventory of all 80 raw data files (50 stabilometer + 30 Noraxon EMG) with byte size and SHA-256 digest.",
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
        SELECT t.subject,
               count(*) AS trials,
               bool_or(t.has_emg) AS has_emg,
               round(avg(s.sd_angle), 2) AS mean_sd_angle_deg,
               round(avg(s.range_angle), 2) AS mean_range_angle_deg
        FROM trials AS t
        JOIN (
            SELECT trial,
                   stddev_samp(board_angle) AS sd_angle,
                   max(board_angle) - min(board_angle) AS range_angle
            FROM signals
            GROUP BY trial
        ) AS s USING (trial)
        GROUP BY t.subject
        ORDER BY t.subject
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
