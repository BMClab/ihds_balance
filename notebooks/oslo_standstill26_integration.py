import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="oslo_standstill26 integration")

with app.setup:
    import hashlib
    import os
    import re
    import zipfile
    from collections import Counter
    from datetime import datetime, timedelta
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
    # ihds_balance: integration of the `oslo_standstill26` dataset

    **Integration** gathers all seven editions of the **University of Oslo Championships of
    Standstill** (`nm2012`, `nm2015`, `nm2017`, `nm2018`, `nm2019`, `ec2022`, `nm2024`) into typed,
    validated Parquet tables while keeping raw signal values, sampling rates, and coordinate
    conventions unchanged. Column names use unit-free lowercase `snake_case`, and every
    modification—along with edition DOIs, task class (`competition_standstill`), Qualisys
    `(0, 0, 0)` missing-marker sentinel counts, and AX3 accelerometer caveats—is recorded in
    `metadata.json`.

    > Jensenius AR et al. (2026) *Championships of Standstill (University of Oslo)* (umbrella
    > record, CC BY 4.0): <https://doi.org/10.5281/zenodo.22035479>
    >
    > Child editions (all CC BY 4.0):
    > NM2012 (`10.5281/zenodo.21986172`), NM2015 (`10.5281/zenodo.21986310`),
    > NM2017 (`10.5281/zenodo.22035389`), NM2018 (`10.5281/zenodo.21986369`),
    > NM2019 (`10.5281/zenodo.21986395`), EC2022 (`10.5281/zenodo.21986428`),
    > NM2024 (`10.5281/zenodo.21986439`).

    From the repository root:

    ```sh
    uv run marimo edit notebooks/oslo_standstill26_integration.py
    uv run python notebooks/oslo_standstill26_integration.py
    uv run python notebooks/oslo_standstill26_integration.py -- --datasets DIR --out DIR
    ```
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Seven public competition editions (**721 participant-recordings** total; note repeat
    competitors across years are anonymous/unlinked, so there is one row per participant-recording
    in `trials.parquet`):

    - **Six optical head-marker editions (`markers.parquet`, 665 trials):**
      - `nm2012` (93 trials, Qualisys 100 Hz), `nm2015` (108 trials, Qualisys 100 Hz),
        `nm2017` (71 trials, Qualisys 200 Hz), `nm2018` (110 trials, Qualisys 200 Hz),
        `nm2019` (116 trials, OptiTrack/Qualisys TSV 120 Hz), `ec2022` (167 trials, OptiTrack
        Flex 13 TSV 120 Hz).
      - Each participant wore a single reflective marker on top of the head (`head_x`, `head_y`,
        `head_z` in `mm`; Z vertical). Qualisys `(0, 0, 0)` missing-marker sentinel frames are
        preserved verbatim and counted per trial in `trials.n_zero_sentinel_frames` and
        `trials.zero_sentinel_fraction`.
    - **One head-mounted accelerometer edition (`accelerometers.parquet`, 56 trials):**
      - `nm2024` (56 trials, Axivity AX3 mounted on top of headphones, ~200 Hz nominal with
        4–6 ms timestamp jitter; `acc_x`, `acc_y`, `acc_z` in `[g]`). Five upstream AX3 timestamp
        rounding rollovers (`:60.000`) are resolved cleanly via `timedelta(seconds=60)`. Per
        `nm2024/metadata/sensor_provenance.tsv`, AX3 quantization is ~0.0078 g and records
        tilt-inclusive acceleration rather than pure optical head translation.
    - **Task-class & window-clock note (`OSL-1`, `OSL-2`):** Competitors were instructed to stand
      *as still as possible* for a prize while listening to silence interleaved with music/sound
      stimuli (`task_class = 'competition_standstill'`). Upstream `analysis_windows.tsv` bounds are
      defined on the *usable-span clock* (not always the recording clock), so they are preserved
      explicitly as `usable_span_s`, `usable_window_start_s`, `usable_window_end_s`,
      `settling_head_s`, and `settling_tail_s`. Recording-clock recommended standstill windows
      (`qc_window_start_s`, `qc_window_end_s`) use `metadata/scored_windows.tsv` for `nm2024`
      (`28.97–31.38 s` start, safely excluding the initial 15 s tap/ring-down segment), use the
      capped recording-aligned window when `usable_span_s` matches recording duration within 0.1 s,
      and are set to `NULL` (`window_clock_status = 'usable_span_offset_unknown'`) when the offset
      of a shortened usable span within the file is unknown. Upstream `included_in_analysis`,
      `matched`, `marker_quality.tsv` ratings, and `nm2012` pilot group `P` (`is_pilot`) are
      carried directly on `trials.parquet`. Note `nm2012/nmG.tsv` contains one extra unmapped
      marker (`s2`) absent from `participant_marker_key.tsv` (giving 721 participant-recordings vs
      722 rows in umbrella `marker_recordings.tsv`).
    """)
    return


@app.cell
def _():
    DATASET = "oslo_standstill26"
    SOURCE_FOLDER = "OsloStandstill26"
    # (edition_tag, year, zip_name, modality, nominal_fs, version_doi, concept_doi, expected_trials)
    EDITIONS = (
        ("nm2012", 2012, "Standstill2012.zip", "optical_head_marker", 100.0, "10.5281/zenodo.21986172", "10.5281/zenodo.21827103", 93),
        ("nm2015", 2015, "Standstill2015.zip", "optical_head_marker", 100.0, "10.5281/zenodo.21986310", "10.5281/zenodo.21827105", 108),
        ("nm2017", 2017, "Standstill2017.zip", "optical_head_marker", 200.0, "10.5281/zenodo.22035389", "10.5281/zenodo.21827107", 71),
        ("nm2018", 2018, "Standstill2018.zip", "optical_head_marker", 200.0, "10.5281/zenodo.21986369", "10.5281/zenodo.21827109", 110),
        ("nm2019", 2019, "Standstill2019.zip", "optical_head_marker", 120.0, "10.5281/zenodo.21986395", "10.5281/zenodo.21827111", 116),
        ("ec2022", 2022, "Standstill2022.zip", "optical_head_marker", 120.0, "10.5281/zenodo.21986428", "10.5281/zenodo.21827113", 167),
        ("nm2024", 2024, "Standstill2024.zip", "head_accelerometer", 200.0, "10.5281/zenodo.21986439", "10.5281/zenodo.21827115", 56),
    )
    EXPECTED_NO_OF_FRAMES_EXCEPTIONS = {
        ("ec2022", "I.tsv"): (59839, 59838),
        ("ec2022", "S.tsv"): (59924, 59922),
        ("ec2022", "U.tsv"): (59990, 59971),
        ("ec2022", "Y.tsv"): (60049, 60048),
    }
    REFERENCES = {
        "data": "https://doi.org/10.5281/zenodo.22035479",
        "data_concept": "https://doi.org/10.5281/zenodo.21827101",
        "umbrella_database": "https://doi.org/10.5281/zenodo.21964888",
        "edition_nm2012": "https://doi.org/10.5281/zenodo.21986172",
        "edition_nm2015": "https://doi.org/10.5281/zenodo.21986310",
        "edition_nm2017": "https://doi.org/10.5281/zenodo.22035389",
        "edition_nm2018": "https://doi.org/10.5281/zenodo.21986369",
        "edition_nm2019": "https://doi.org/10.5281/zenodo.21986395",
        "edition_ec2022": "https://doi.org/10.5281/zenodo.21986428",
        "edition_nm2024": "https://doi.org/10.5281/zenodo.21986439",
    }
    DATA_PATTERNS = {
        "edition_zip": r"(?:nm2012|nm2015|nm2017|nm2018|nm2019|ec2022|nm2024)/Standstill\d{4}\.zip",
        "edition_meta": r"(?:nm2012|nm2015|nm2017|nm2018|nm2019|ec2022|nm2024)/(?:README\.md|CITATION\.cff|LICENSE\.txt|SHA256SUMS\.txt)",
        "umbrella": r"umbrella/.+",
    }
    KEY = "trial"
    TIME = "time"
    TS_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$")

    COORDINATE_SYSTEM = {
        "convention": "Qualisys/OptiTrack laboratory frame (mm, Z vertical) for nm2012-ec2022; Axivity AX3 local head-mounted sensor axes ([g]) for nm2024",
        "axes": {
            "head_x": "Head marker X coordinate in laboratory frame (mm; principal horizontal sway axis in nm2017 [66/71 trials] due to 90 deg venue rotation; orthogonal axis in other 5 editions)",
            "head_y": "Head marker Y coordinate in laboratory frame (mm; principal horizontal sway axis in nm2012, nm2015, nm2018, nm2019, and ec2022)",
            "head_z": "Head marker vertical Z coordinate in laboratory frame (mm)",
            "acc_x": "Head-mounted Axivity AX3 X-axis acceleration (g = 9.81 m/s^2)",
            "acc_y": "Head-mounted Axivity AX3 Y-axis acceleration (g = 9.81 m/s^2)",
            "acc_z": "Head-mounted Axivity AX3 Z-axis acceleration (g = 9.81 m/s^2)",
        },
        "origin": "Laboratory motion-capture origin for markers; sensor body frame for AX3 accelerometers",
        "notes": (
            "Optical editions (nm2012, nm2015 at 100 Hz; nm2017, nm2018 at 200 Hz; nm2019, ec2022 at "
            "120 Hz) store a single head-mounted reflective marker per participant. Note ec2022 TSVs "
            "were gap-filled during upstream C3D-to-TSV conversion (convert_c3d_tsv.m), and nm2019 "
            "OptiTrack trajectories were converted from m to mm upstream. Qualisys (0, 0, 0) triplets "
            "encode missing-marker dropouts (preserved verbatim; mask NOT (head_x=0 AND head_y=0 AND "
            "head_z=0); counts recorded in trials.n_zero_sentinel_frames). nm2024 stores head-mounted "
            "AX3 tri-axial acceleration at ~200 Hz nominal (per-trial effective_rate_hz 191.3-207.7 Hz; "
            "4-6 ms timestamp intervals; 0.0078 g quantization; tilt-inclusive). Note all seven editions "
            "are competition_standstill tasks distinct from relaxed quiet standing; nm2012/nm2015 are "
            "updated versions of PhysioNet 10.13026/4h9d-gf10 and 10.13026/dfv0-sb95, and repeat "
            "competitors across editions (or overlap with jensenius26 HpSp in 2019-2024) are unlinked."
        ),
    }

    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique participant-recording identifier (<edition>_<group>_<participant_number>)."},
        "edition": {"description": "Championship edition tag ('nm2012'..'nm2024')."},
        "year": {"description": "Calendar year of the Championship edition (2012..2024).", "unit": "1"},
        "edition_doi": {"description": "Zenodo version DOI for this edition."},
        "edition_concept_doi": {"description": "Zenodo concept DOI from this edition's CITATION.cff."},
        "task_class": {"description": "Task class per Oslo Standstill Database ('competition_standstill')."},
        "modality": {"description": "Primary sensor modality ('optical_head_marker' or 'head_accelerometer')."},
        "group": {"description": "Session/round group identifier from participant_marker_key.tsv."},
        "participant_number": {"description": "Within-group participant number from participant_marker_key.tsv."},
        "marker_label": {"description": "Original marker/file label inside source TSV."},
        "sex": {"description": "Self-reported sex from participants.tsv (NULL where missing, unmatched, or demographic_key_mismatch in nm2012)."},
        "age": {"description": "Self-reported age from participants.tsv (NULL where missing or demographic_key_mismatch in nm2012).", "unit": "a"},
        "height": {"description": "Standing height from participants.tsv (self-reported in 2017+; optical marker height rounded to cm in 2012; NULL where missing or demographic_key_mismatch).", "unit": "cm", "source_name": "height_cm"},
        "head_height": {"description": "Optical head-marker height from participants.tsv (NULL where missing).", "unit": "mm", "source_name": "head_height_mm"},
        "sampling_rate_hz": {"description": "Nominal sampling rate (100, 120, or 200 Hz; see effective_rate_hz for actual AX3 rates).", "unit": "Hz"},
        "effective_rate_hz": {"description": "Observed effective sampling rate (n_samples - 1) / duration (exact for optical; 191.3-207.7 Hz for nm2024 AX3).", "unit": "Hz"},
        "n_samples": {"description": "Total frames/samples in this recording.", "unit": "1"},
        "duration": {"description": "Elapsed recording duration from first to last sample.", "unit": "s"},
        "usable_span_s": {"description": "Upstream usable span length from metadata/analysis_windows.tsv (usable-span clock, not always file length).", "unit": "s"},
        "usable_window_start_s": {"description": "Upstream standstill window start on the usable-span clock from analysis_windows.tsv.", "unit": "s"},
        "usable_window_end_s": {"description": "Upstream standstill window end on the usable-span clock from analysis_windows.tsv.", "unit": "s"},
        "settling_head_s": {"description": "Upstream head settling duration from analysis_windows.tsv.", "unit": "s"},
        "settling_tail_s": {"description": "Upstream tail settling duration from analysis_windows.tsv.", "unit": "s"},
        "scored_start_idx": {"description": "nm2024 competition scored window start sample index from metadata/scored_windows.tsv (NULL for optical).", "unit": "1"},
        "scored_stop_idx": {"description": "nm2024 competition scored window stop sample index from metadata/scored_windows.tsv (NULL for optical).", "unit": "1"},
        "scored_start_s": {"description": "nm2024 competition scored window start on recording clock from scored_windows.tsv (28.97-31.38 s; excludes 0-15 s taps).", "unit": "s"},
        "scored_end_s": {"description": "nm2024 competition scored window end on recording clock from scored_windows.tsv.", "unit": "s"},
        "window_clock_status": {"description": "Clock origin of qc_window_start_s/end_s ('recording_clock_aligned', 'scored_window_recording_clock', 'usable_span_offset_unknown', or 'absent')."},
        "qc_window_start_s": {"description": "Recording-clock standstill analysis window start (NULL when usable-span offset within recording is unknown or window absent).", "unit": "s"},
        "qc_window_end_s": {"description": "Recording-clock standstill analysis window end capped at duration (NULL when offset unknown or absent).", "unit": "s"},
        "matched": {"description": "Upstream demographics match flag from participant_marker_key.tsv (NULL if column absent in edition)."},
        "included_in_analysis": {"description": "Upstream inclusion flag from participant_marker_key.tsv (nm2018 & ec2022) or demographics/self_report.tsv (nm2019); NULL in other editions."},
        "is_pilot": {"description": "True for nm2012 group 'P' pilot recordings (17 trials; upstream README advises dropping group P for championship-only analyses)."},
        "marker_quality_reading": {"description": "Upstream reading from metadata/marker_quality.tsv (optical editions; NULL for nm2012 pilot and nm2024)."},
        "marker_quality_recommendation": {"description": "Upstream recommendation from metadata/marker_quality.tsv (optical editions; NULL for nm2012 pilot and nm2024)."},
        "principal_sway_axis": {"description": "Horizontal laboratory axis with larger valid-frame SD ('x' or 'y'; 'x' in 66/71 nm2017 trials due to venue rotation, 'y' in other optical editions; NULL for nm2024)."},
        "n_zero_sentinel_frames": {"description": "Count of (0, 0, 0) Qualisys missing-marker sentinel frames (0 for nm2024).", "unit": "1"},
        "zero_sentinel_fraction": {"description": "Fraction of frames equal to (0, 0, 0) missing-marker sentinel.", "unit": "1"},
        "qc_recommended_include": {"description": "True when trial passes upstream inclusion, is not pilot group P, and has a valid recording-clock standstill window."},
        "qc_reasons": {"description": "Machine-readable QC tags (excluded_upstream_analysis, nm2012_pilot_group_p, demographics_unmatched, demographic_key_mismatch, usable_span_offset_unknown, marker_quality_caveat)."},
        "source_file": {"description": "Source ZIP and internal TSV path."},
    }
    MARKER_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial (665 optical trials)."},
        "time": {"description": "Reconstructed elapsed time from start of session TSV at edition sampling_rate_hz (100, 120, or 200 Hz).", "unit": "s"},
        "head_x": {"description": "Head marker X coordinate in laboratory frame (0,0,0 triplet denotes dropout).", "unit": "mm"},
        "head_y": {"description": "Head marker Y coordinate in laboratory frame (0,0,0 triplet denotes dropout).", "unit": "mm"},
        "head_z": {"description": "Head marker vertical Z coordinate in laboratory frame (0,0,0 triplet denotes dropout).", "unit": "mm", "axis": "si"},
    }
    ACCEL_COLUMN_SPECS = {
        "trial": {"description": "Trial identifier matching trials.trial (56 nm2024 accelerometer trials)."},
        "time": {"description": "Elapsed time since recording start parsed from AX3 timestamps (~200 Hz, 4-6 ms intervals).", "unit": "s"},
        "acc_x": {"description": "Head-mounted AX3 X-axis acceleration.", "unit": "[g]", "source_name": "x"},
        "acc_y": {"description": "Head-mounted AX3 Y-axis acceleration.", "unit": "[g]", "source_name": "y"},
        "acc_z": {"description": "Head-mounted AX3 Z-axis acceleration.", "unit": "[g]", "source_name": "z"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/OsloStandstill26/data/."},
        "role": {"description": "File role in integration ('edition_zip', 'edition_meta', or 'umbrella')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        ACCEL_COLUMN_SPECS,
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        EDITIONS,
        EXPECTED_NO_OF_FRAMES_EXCEPTIONS,
        KEY,
        MARKER_COLUMN_SPECS,
        REFERENCES,
        SOURCES_COLUMN_SPECS,
        SOURCE_FOLDER,
        TIME,
        TRIAL_COLUMN_SPECS,
        TS_RE,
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
def _(DATA_PATTERNS, EDITIONS, con, source_dir):
    inv = ihds.inventory(
        source_dir,
        metadata=(),
        data_patterns=DATA_PATTERNS,
        recursive=True,
    )
    # OSL-3: verify umbrella + all 7 edition CITATION.cff concept DOIs
    _cff_mismatches: list[str] = []
    _umb_cff = (source_dir / "umbrella" / "CITATION.cff").read_text(encoding="utf-8")
    if 'doi: "10.5281/zenodo.21827101"' not in _umb_cff:
        _cff_mismatches.append("umbrella: expected concept DOI 10.5281/zenodo.21827101")
    for _tag, _, _, _, _, _, _cdoi, _ in EDITIONS:
        _ed_cff = (source_dir / _tag / "CITATION.cff").read_text(encoding="utf-8")
        if f'doi: "{_cdoi}"' not in _ed_cff:
            _cff_mismatches.append(f"{_tag}: expected concept DOI {_cdoi}")

    inventory_checks = inv.checks() + [
        ihds.Check.equal("7 edition ZIPs matched", 7, len(inv.groups["edition_zip"])),
        ihds.Check.equal("28 edition metadata files matched (7 x 4)", 28, len(inv.groups["edition_meta"])),
        ihds.Check.equal("umbrella files matched", 7, len(inv.groups["umbrella"])),
        ihds.Check.equal("OSL-3: CITATION.cff concept DOIs match expected values", [], _cff_mismatches),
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
    ## 2. Parse all 7 Championship editions (`trials`, `markers`, `accelerometers`)
    """)
    return


@app.cell
def _(EDITIONS, EXPECTED_NO_OF_FRAMES_EXCEPTIONS, TS_RE, con, source_dir):
    def _read_tsv(zf: zipfile.ZipFile, member: str) -> list[dict[str, str]]:
        return ihds.read_tsv_records(zf.read(member))

    _opt_float = ihds.opt_float
    _opt_str = ihds.opt_str
    _opt_bool = ihds.opt_bool

    def _parse_ax3_ts(s: str) -> datetime:
        m = TS_RE.match(s.strip())
        if m is None:
            raise ValueError(f"Invalid AX3 timestamp: {s!r}")
        y, mo_s, d, h, mi, sec, frac = m.groups()
        us = int((frac or "0").ljust(6, "0")[:6])
        return datetime(int(y), int(mo_s), int(d), int(h), int(mi), 0, us) + timedelta(seconds=int(sec))

    _trial_rows: list[dict[str, object]] = []
    _mk_trial_chunks: list[pa.Array] = []
    _mk_time_chunks: list[np.ndarray] = []
    _mk_x_chunks: list[np.ndarray] = []
    _mk_y_chunks: list[np.ndarray] = []
    _mk_z_chunks: list[np.ndarray] = []

    _ac_trial_chunks: list[pa.Array] = []
    _ac_time_chunks: list[np.ndarray] = []
    _ac_x_chunks: list[np.ndarray] = []
    _ac_y_chunks: list[np.ndarray] = []
    _ac_z_chunks: list[np.ndarray] = []

    _missing_markers: list[str] = []
    _zip_sha_mismatches: list[str] = []
    _parse_count_mismatches: list[str] = []
    _nof_observed: dict[tuple[str, str], tuple[int, int]] = {}
    _unhandled_window_clocks: list[str] = []
    _ax3_sec60_rollovers = 0

    for _tag, _year, _zname, _modality, _nom_fs, _ed_doi, _ed_cdoi, _ in EDITIONS:
        _zp = source_dir / _tag / _zname
        with zipfile.ZipFile(_zp) as _zf:
            _root = sorted(_zf.namelist())[0].split("/")[0]

            # Verify every file in edition SHA256SUMS.txt against its member inside the ZIP
            _sha_text = (source_dir / _tag / "SHA256SUMS.txt").read_text(encoding="utf-8")
            for _sline in _sha_text.splitlines():
                _sline = _sline.strip()
                if not _sline or _sline.startswith("#"):
                    continue
                _exp_h, _rel = _sline.split(None, 1)
                _rel_clean = _rel.strip().removeprefix("./")
                _zmember = f"{_root}/{_rel_clean}"
                if _zmember not in _zf.namelist():
                    _zip_sha_mismatches.append(f"{_tag}: missing {_rel_clean}")
                else:
                    _got_h = hashlib.sha256(_zf.read(_zmember)).hexdigest()
                    if _got_h.lower() != _exp_h.lower():
                        _zip_sha_mismatches.append(f"{_tag}: digest mismatch {_rel_clean}")

            _pmk = _read_tsv(_zf, f"{_root}/demographics/participant_marker_key.tsv")
            _pts_list = _read_tsv(_zf, f"{_root}/demographics/participants.tsv")
            _aw_list = _read_tsv(_zf, f"{_root}/metadata/analysis_windows.tsv")

            _pts_by_gp = {(r["group"].strip(), r["participant_number"].strip()): r for r in _pts_list}
            _aw_by_fs = {(r["file"].strip(), r["subject"].strip()): r for r in _aw_list}

            # D-9: nm2019 carries included_in_analysis in demographics/self_report.tsv keyed by Code == questionnaire_key
            _sr_incl_by_code: dict[str, bool | None] = {}
            if _tag == "nm2019":
                _sr_member = f"{_root}/demographics/self_report.tsv"
                if _sr_member in _zf.namelist():
                    for _sr in _read_tsv(_zf, _sr_member):
                        _ck = _opt_str(_sr.get("Code"))
                        if _ck:
                            _sr_incl_by_code[_ck.lower()] = _opt_bool(_sr.get("included_in_analysis"))

            # D-1: nm2012 marker s{n} != questionnaire subject n in groups where |head_height_mm - 10*height_cm| > 25 mm
            _nm2012_bad_groups: set[str] = set()
            if _tag == "nm2012":
                _grp_diffs: dict[str, list[float]] = {}
                for _pr in _pts_list:
                    _g0 = _pr["group"].strip()
                    _h_cm = _opt_float(_pr.get("height_cm"))
                    _hh_mm = _opt_float(_pr.get("head_height_mm"))
                    if _h_cm is not None and _hh_mm is not None:
                        _grp_diffs.setdefault(_g0, []).append(abs(_hh_mm - 10.0 * _h_cm))
                for _g0, _ds_list in _grp_diffs.items():
                    if _ds_list and max(_ds_list) > 25.0:
                        _nm2012_bad_groups.add(_g0)

            if _modality == "optical_head_marker":
                _mq_list = _read_tsv(_zf, f"{_root}/metadata/marker_quality.tsv")
                _mq_by_fm = {(r["file"].strip(), r["marker"].strip()): r for r in _mq_list}

                # Group PMK entries by mocap file so each TSV is parsed once
                _by_file: dict[str, list[dict[str, str]]] = {}
                for _r in _pmk:
                    _by_file.setdefault(_r["file"].strip(), []).append(_r)

                for _fname, _entries in sorted(_by_file.items()):
                    _member = f"{_root}/mocap_data/{_fname}"
                    _lines = _zf.read(_member).decode("utf-8-sig", errors="replace").splitlines()
                    _mnames: list[str] = []
                    _freq = _nom_fs
                    _hdr_nof: int | None = None
                    _data_start = None
                    for _i, _l in enumerate(_lines[:25]):
                        _parts = _l.split("\t")
                        if _parts[0] == "NO_OF_FRAMES":
                            _hdr_nof = int(_parts[1].strip())
                        elif _parts[0] == "FREQUENCY":
                            _freq = float(_parts[1].strip())
                        elif _parts[0] == "MARKER_NAMES":
                            _mnames = [x.strip() for x in _parts[1:] if x.strip()]
                        elif _mnames:
                            try:
                                float(_parts[0])
                                _data_start = _i
                                break
                            except ValueError:
                                _data_start = _i + 1
                                break
                    if _data_start is None:
                        raise ValueError(f"Could not locate numeric body in {_tag}/{_fname}")
                    _body_lines = [l.rstrip("\t") for l in _lines[_data_start:] if l.strip()]
                    _ncols = 3 * len(_mnames)
                    _flat = np.fromstring("\n".join(_body_lines), sep="\t", dtype=np.float64)
                    if _flat.size != len(_body_lines) * _ncols:
                        _parse_count_mismatches.append(
                            f"{_tag}/{_fname}: parsed {_flat.size} != {len(_body_lines) * _ncols}"
                        )
                    _arr = _flat.reshape(len(_body_lines), _ncols)
                    _n_frames = _arr.shape[0]
                    if _hdr_nof is not None and _hdr_nof != _n_frames:
                        _nof_observed[(_tag, _fname)] = (_hdr_nof, _n_frames)
                    _t_vec = np.arange(_n_frames, dtype=np.float64) / _freq
                    _dur = float(_t_vec[-1])

                    _m_index: dict[str, int] = {}
                    for _idx_m, _mn in enumerate(_mnames):
                        _m_index[_mn] = _idx_m
                        if ":" in _mn:
                            _m_index[_mn.split(":")[-1]] = _idx_m

                    for _r in _entries:
                        _mk = _r["marker"].strip()
                        _grp = _r["group"].strip()
                        _pnum = _r["participant_number"].strip()
                        _col_idx = _m_index.get(_mk)
                        if _col_idx is None:
                            _missing_markers.append(f"{_tag}/{_fname}:{_mk}")
                            continue
                        _pnum_pad = f"{int(_pnum):02d}" if _pnum.isdigit() else _pnum
                        _tid = f"{_tag}_{_grp}_{_pnum_pad}"
                        _x = _arr[:, 3 * _col_idx].copy()
                        _y = _arr[:, 3 * _col_idx + 1].copy()
                        _z = _arr[:, 3 * _col_idx + 2].copy()
                        _zero_mask = (_x == 0.0) & (_y == 0.0) & (_z == 0.0)
                        _n_zero = int(np.sum(_zero_mask))
                        _valid_mask = ~_zero_mask
                        if int(np.sum(_valid_mask)) >= 2:
                            _sd_x = float(np.std(_x[_valid_mask]))
                            _sd_y = float(np.std(_y[_valid_mask]))
                            _principal_axis: str | None = "y" if _sd_y >= _sd_x else "x"
                        else:
                            _principal_axis = None

                        _mk_trial_chunks.append(pa.array([_tid] * _n_frames, type=pa.string()))
                        _mk_time_chunks.append(_t_vec)
                        _mk_x_chunks.append(_x)
                        _mk_y_chunks.append(_y)
                        _mk_z_chunks.append(_z)

                        _pt = _pts_by_gp[(_grp, _pnum)]
                        _aw = _aw_by_fs.get((_fname, _mk)) or _aw_by_fs.get((_fname, _mk.split(":")[-1]))
                        _mq = _mq_by_fm.get((_fname, _mk)) or _mq_by_fm.get((_fname, _mk.split(":")[-1]))

                        _u_span = _opt_float(_aw.get("duration_s")) if _aw else None
                        _u_ws = _opt_float(_aw.get("window_start_s")) if _aw else None
                        _u_we = _opt_float(_aw.get("window_end_s")) if _aw else None
                        _set_head = _opt_float(_aw.get("settling_head_s")) if _aw else None
                        _set_tail = _opt_float(_aw.get("settling_tail_s")) if _aw else None

                        if _aw is None or _u_span is None or _u_ws is None or _u_we is None:
                            _win_status = "absent"
                            _qc_ws: float | None = None
                            _qc_we: float | None = None
                        elif abs(_u_span - (_n_frames / _freq)) <= 0.105:
                            # Usable span matches full recording length within 0.1 s TSV rounding -> recording clock aligned
                            _win_status = "recording_clock_aligned"
                            _qc_ws = max(0.0, _u_ws)
                            _qc_we = min(_u_we, _dur)
                        else:
                            # Usable span is shorter than file length; offset within recording is not recorded in TSV
                            _win_status = "usable_span_offset_unknown"
                            _qc_ws = None
                            _qc_we = None

                        _matched = _opt_bool(_r.get("matched"))
                        _incl = _opt_bool(_r.get("included_in_analysis"))
                        if _incl is None and _tag == "nm2019":
                            _qkey = _opt_str(_r.get("questionnaire_key"))
                            if _qkey:
                                _incl = _sr_incl_by_code.get(_qkey.lower())
                        _is_pilot = _tag == "nm2012" and _grp == "P"
                        _demo_mismatch = _tag == "nm2012" and _grp in _nm2012_bad_groups
                        _mq_read = _opt_str(_mq.get("reading")) if _mq else None
                        _mq_rec = _opt_str(_mq.get("recommendation")) if _mq else None

                        _sex_val = None if _demo_mismatch else _opt_str(_pt.get("sex"))
                        _age_val = None if _demo_mismatch else _opt_float(_pt.get("age"))
                        _height_val = None if _demo_mismatch else _opt_float(_pt.get("height_cm"))
                        if _demo_mismatch:
                            _matched = False

                        _qc_reasons: list[str] = []
                        if _incl is False:
                            _qc_reasons.append("excluded_upstream_analysis")
                        if _is_pilot:
                            _qc_reasons.append("nm2012_pilot_group_p")
                        if _demo_mismatch:
                            _qc_reasons.append("demographic_key_mismatch")
                        elif _matched is False:
                            _qc_reasons.append("demographics_unmatched")
                        if _win_status == "usable_span_offset_unknown":
                            _qc_reasons.append("usable_span_offset_unknown")
                        if _mq_read is not None and _mq_read != "complete":
                            _qc_reasons.append(f"marker_quality_{_mq_read.replace(' ', '_')}")

                        _rec_include = (
                            (_incl is not False)
                            and (not _is_pilot)
                            and (_win_status != "usable_span_offset_unknown")
                        )

                        _trial_rows.append(
                            {
                                "trial": _tid,
                                "edition": _tag,
                                "year": _year,
                                "edition_doi": _ed_doi,
                                "edition_concept_doi": _ed_cdoi,
                                "task_class": "competition_standstill",
                                "modality": _modality,
                                "group": _grp,
                                "participant_number": _pnum,
                                "marker_label": _mk,
                                "sex": _sex_val,
                                "age": _age_val,
                                "height": _height_val,
                                "head_height": _opt_float(_pt.get("head_height_mm")),
                                "sampling_rate_hz": _freq,
                                "effective_rate_hz": _freq,
                                "n_samples": _n_frames,
                                "duration": _dur,
                                "usable_span_s": _u_span,
                                "usable_window_start_s": _u_ws,
                                "usable_window_end_s": _u_we,
                                "settling_head_s": _set_head,
                                "settling_tail_s": _set_tail,
                                "scored_start_idx": None,
                                "scored_stop_idx": None,
                                "scored_start_s": None,
                                "scored_end_s": None,
                                "window_clock_status": _win_status,
                                "qc_window_start_s": _qc_ws,
                                "qc_window_end_s": _qc_we,
                                "matched": _matched,
                                "included_in_analysis": _incl,
                                "is_pilot": _is_pilot,
                                "marker_quality_reading": _mq_read,
                                "marker_quality_recommendation": _mq_rec,
                                "principal_sway_axis": _principal_axis,
                                "n_zero_sentinel_frames": _n_zero,
                                "zero_sentinel_fraction": _n_zero / float(_n_frames),
                                "qc_recommended_include": _rec_include,
                                "qc_reasons": _qc_reasons,
                                "source_file": f"{_tag}/{_zname}!{_member}",
                            }
                        )
            else:
                # nm2024 head-mounted AX3 accelerometers
                _sw_list = _read_tsv(_zf, f"{_root}/metadata/scored_windows.tsv")
                _sw_by_code = {r["participant_code"].strip(): r for r in _sw_list}

                for _r in _pmk:
                    _fname = _r["file"].strip()
                    _mk = _r["marker"].strip()
                    _grp = _r["group"].strip()
                    _pnum = _r["participant_number"].strip()
                    _pnum_pad = f"{int(_pnum):02d}" if _pnum.isdigit() else _pnum
                    _tid = f"{_tag}_{_grp}_{_pnum_pad}"
                    _member = f"{_root}/accelerometer_data/{_fname}"
                    _lines = _zf.read(_member).decode("utf-8-sig", errors="replace").splitlines()
                    _ts_list: list[float] = []
                    _xs: list[float] = []
                    _ys: list[float] = []
                    _zs: list[float] = []
                    _t0 = None
                    for _l in _lines[1:]:
                        if not _l.strip():
                            continue
                        _p = _l.split("\t")
                        if len(_p) != 4:
                            _parse_count_mismatches.append(f"{_tag}/{_fname}: line with {len(_p)} fields")
                            continue
                        if ":60" in _p[0]:
                            _ax3_sec60_rollovers += 1
                        _dt = _parse_ax3_ts(_p[0])
                        if _t0 is None:
                            _t0 = _dt
                        _ts_list.append((_dt - _t0).total_seconds())
                        _xs.append(float(_p[1]))
                        _ys.append(float(_p[2]))
                        _zs.append(float(_p[3]))
                    _n_s = len(_ts_list)
                    _dur = float(_ts_list[-1])
                    _eff_fs = float((_n_s - 1) / _dur)
                    _ac_trial_chunks.append(pa.array([_tid] * _n_s, type=pa.string()))
                    _ac_time_chunks.append(np.array(_ts_list, dtype=np.float64))
                    _ac_x_chunks.append(np.array(_xs, dtype=np.float64))
                    _ac_y_chunks.append(np.array(_ys, dtype=np.float64))
                    _ac_z_chunks.append(np.array(_zs, dtype=np.float64))

                    _pt = _pts_by_gp[(_grp, _pnum)]
                    _aw = _aw_by_fs.get((_fname, _mk))
                    _sw = _sw_by_code.get(_mk)
                    if _sw is None:
                        _unhandled_window_clocks.append(f"{_tid}: missing scored_windows.tsv entry")
                    _sc_si = int(_sw["scored_start_idx"]) if _sw else None
                    _sc_ei = int(_sw["scored_stop_idx"]) if _sw else None
                    _sc_s = float(_sw["scored_start_s"]) if _sw else None
                    _sc_e = float(_sw["scored_end_s"]) if _sw else None
                    _matched = _opt_bool(_r.get("matched"))

                    _qc_reasons = []
                    if _matched is False:
                        _qc_reasons.append("demographics_unmatched")

                    _trial_rows.append(
                        {
                            "trial": _tid,
                            "edition": _tag,
                            "year": _year,
                            "edition_doi": _ed_doi,
                            "edition_concept_doi": _ed_cdoi,
                            "task_class": "competition_standstill",
                            "modality": _modality,
                            "group": _grp,
                            "participant_number": _pnum,
                            "marker_label": _mk,
                            "sex": _opt_str(_pt.get("sex")),
                            "age": _opt_float(_pt.get("age")),
                            "height": _opt_float(_pt.get("height_cm")),
                            "head_height": _opt_float(_pt.get("head_height_mm")),
                            "sampling_rate_hz": _nom_fs,
                            "effective_rate_hz": _eff_fs,
                            "n_samples": _n_s,
                            "duration": _dur,
                            "usable_span_s": _opt_float(_aw.get("duration_s")) if _aw else None,
                            "usable_window_start_s": _opt_float(_aw.get("window_start_s")) if _aw else None,
                            "usable_window_end_s": _opt_float(_aw.get("window_end_s")) if _aw else None,
                            "settling_head_s": _opt_float(_aw.get("settling_head_s")) if _aw else None,
                            "settling_tail_s": _opt_float(_aw.get("settling_tail_s")) if _aw else None,
                            "scored_start_idx": _sc_si,
                            "scored_stop_idx": _sc_ei,
                            "scored_start_s": _sc_s,
                            "scored_end_s": _sc_e,
                            "window_clock_status": "scored_window_recording_clock" if _sw else "absent",
                            "qc_window_start_s": _sc_s,
                            "qc_window_end_s": min(_sc_e, _dur) if _sc_e is not None else None,
                            "matched": _matched,
                            "included_in_analysis": None,
                            "is_pilot": False,
                            "marker_quality_reading": None,
                            "marker_quality_recommendation": None,
                            "principal_sway_axis": None,
                            "n_zero_sentinel_frames": 0,
                            "zero_sentinel_fraction": 0.0,
                            "qc_recommended_include": _sw is not None,
                            "qc_reasons": _qc_reasons,
                            "source_file": f"{_tag}/{_zname}!{_member}",
                        }
                    )

    _trial_arrow = pa.table(
        {
            "trial": pa.array([r["trial"] for r in _trial_rows], type=pa.string()),
            "edition": pa.array([r["edition"] for r in _trial_rows], type=pa.string()),
            "year": pa.array([r["year"] for r in _trial_rows], type=pa.int64()),
            "edition_doi": pa.array([r["edition_doi"] for r in _trial_rows], type=pa.string()),
            "edition_concept_doi": pa.array([r["edition_concept_doi"] for r in _trial_rows], type=pa.string()),
            "task_class": pa.array([r["task_class"] for r in _trial_rows], type=pa.string()),
            "modality": pa.array([r["modality"] for r in _trial_rows], type=pa.string()),
            "group": pa.array([r["group"] for r in _trial_rows], type=pa.string()),
            "participant_number": pa.array([r["participant_number"] for r in _trial_rows], type=pa.string()),
            "marker_label": pa.array([r["marker_label"] for r in _trial_rows], type=pa.string()),
            "sex": pa.array([r["sex"] for r in _trial_rows], type=pa.string()),
            "age": pa.array([r["age"] for r in _trial_rows], type=pa.float64()),
            "height": pa.array([r["height"] for r in _trial_rows], type=pa.float64()),
            "head_height": pa.array([r["head_height"] for r in _trial_rows], type=pa.float64()),
            "sampling_rate_hz": pa.array([r["sampling_rate_hz"] for r in _trial_rows], type=pa.float64()),
            "effective_rate_hz": pa.array([r["effective_rate_hz"] for r in _trial_rows], type=pa.float64()),
            "n_samples": pa.array([r["n_samples"] for r in _trial_rows], type=pa.int64()),
            "duration": pa.array([r["duration"] for r in _trial_rows], type=pa.float64()),
            "usable_span_s": pa.array([r["usable_span_s"] for r in _trial_rows], type=pa.float64()),
            "usable_window_start_s": pa.array([r["usable_window_start_s"] for r in _trial_rows], type=pa.float64()),
            "usable_window_end_s": pa.array([r["usable_window_end_s"] for r in _trial_rows], type=pa.float64()),
            "settling_head_s": pa.array([r["settling_head_s"] for r in _trial_rows], type=pa.float64()),
            "settling_tail_s": pa.array([r["settling_tail_s"] for r in _trial_rows], type=pa.float64()),
            "scored_start_idx": pa.array([r["scored_start_idx"] for r in _trial_rows], type=pa.int64()),
            "scored_stop_idx": pa.array([r["scored_stop_idx"] for r in _trial_rows], type=pa.int64()),
            "scored_start_s": pa.array([r["scored_start_s"] for r in _trial_rows], type=pa.float64()),
            "scored_end_s": pa.array([r["scored_end_s"] for r in _trial_rows], type=pa.float64()),
            "window_clock_status": pa.array([r["window_clock_status"] for r in _trial_rows], type=pa.string()),
            "qc_window_start_s": pa.array([r["qc_window_start_s"] for r in _trial_rows], type=pa.float64()),
            "qc_window_end_s": pa.array([r["qc_window_end_s"] for r in _trial_rows], type=pa.float64()),
            "matched": pa.array([r["matched"] for r in _trial_rows], type=pa.bool_()),
            "included_in_analysis": pa.array([r["included_in_analysis"] for r in _trial_rows], type=pa.bool_()),
            "is_pilot": pa.array([r["is_pilot"] for r in _trial_rows], type=pa.bool_()),
            "marker_quality_reading": pa.array([r["marker_quality_reading"] for r in _trial_rows], type=pa.string()),
            "marker_quality_recommendation": pa.array(
                [r["marker_quality_recommendation"] for r in _trial_rows], type=pa.string()
            ),
            "principal_sway_axis": pa.array([r["principal_sway_axis"] for r in _trial_rows], type=pa.string()),
            "n_zero_sentinel_frames": pa.array([r["n_zero_sentinel_frames"] for r in _trial_rows], type=pa.int64()),
            "zero_sentinel_fraction": pa.array([r["zero_sentinel_fraction"] for r in _trial_rows], type=pa.float64()),
            "qc_recommended_include": pa.array([r["qc_recommended_include"] for r in _trial_rows], type=pa.bool_()),
            "qc_reasons": pa.array([r["qc_reasons"] for r in _trial_rows], type=pa.list_(pa.string())),
            "source_file": pa.array([r["source_file"] for r in _trial_rows], type=pa.string()),
        }
    )
    con.register("_trial_arrow", _trial_arrow)
    con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow ORDER BY trial")
    con.unregister("_trial_arrow")
    trials = "trials"

    _mk_arrow = pa.table(
        {
            "trial": pa.chunked_array(_mk_trial_chunks),
            "time": pa.array(np.concatenate(_mk_time_chunks), type=pa.float64()),
            "head_x": pa.array(np.concatenate(_mk_x_chunks), type=pa.float64()),
            "head_y": pa.array(np.concatenate(_mk_y_chunks), type=pa.float64()),
            "head_z": pa.array(np.concatenate(_mk_z_chunks), type=pa.float64()),
        }
    )
    con.register("_mk_arrow", _mk_arrow)
    con.execute("CREATE OR REPLACE TABLE markers AS SELECT * FROM _mk_arrow ORDER BY trial, time")
    con.unregister("_mk_arrow")
    markers = "markers"

    _ac_arrow = pa.table(
        {
            "trial": pa.chunked_array(_ac_trial_chunks),
            "time": pa.array(np.concatenate(_ac_time_chunks), type=pa.float64()),
            "acc_x": pa.array(np.concatenate(_ac_x_chunks), type=pa.float64()),
            "acc_y": pa.array(np.concatenate(_ac_y_chunks), type=pa.float64()),
            "acc_z": pa.array(np.concatenate(_ac_z_chunks), type=pa.float64()),
        }
    )
    con.register("_ac_arrow", _ac_arrow)
    con.execute("CREATE OR REPLACE TABLE accelerometers AS SELECT * FROM _ac_arrow ORDER BY trial, time")
    con.unregister("_ac_arrow")
    accelerometers = "accelerometers"

    _expected_edition_counts = {e[0]: e[7] for e in EDITIONS}
    _observed_edition_counts = Counter(str(r["edition"]) for r in _trial_rows)
    parse_checks = [
        ihds.Check.equal("all 7 edition ZIP members match SHA256SUMS.txt", [], _zip_sha_mismatches),
        ihds.Check.equal("strict TSV parsed element counts match line/column structure", [], _parse_count_mismatches),
        ihds.Check.equal("NO_OF_FRAMES vs body rows match documented ec2022 exceptions", EXPECTED_NO_OF_FRAMES_EXCEPTIONS, _nof_observed),
        ihds.Check.equal("missing markers in optical TSVs", [], _missing_markers),
        ihds.Check.equal("unhandled window-clock cases", [], _unhandled_window_clocks),
        ihds.check_counts("per-edition trial counts (COV-1)", _expected_edition_counts, _observed_edition_counts),
        ihds.Check.equal("total participant-recordings parsed (665 optical + 56 AX3)", 721, len(_trial_rows)),
        ihds.Check.equal("AX3 :60.000 timestamp rollovers resolved cleanly", 5, _ax3_sec60_rollovers),
    ]
    mo.vstack(
        [
            mo.md(
                f"Loaded 721 competition-standstill recordings across 7 editions: "
                f"`markers` ({con.sql('SELECT count(*) FROM markers').fetchall()[0][0]:,} rows across 665 optical trials), "
                f"`accelerometers` ({con.sql('SELECT count(*) FROM accelerometers').fetchall()[0][0]:,} rows across 56 AX3 trials)."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT edition, modality, sampling_rate_hz, count(*) AS trials, sum(n_samples) AS total_samples FROM trials GROUP BY ALL ORDER BY edition").pl(),
        ]
    )
    return accelerometers, markers, parse_checks, trials


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(KEY, TIME, accelerometers, con, markers, parse_checks, sources, trials):
    _opt_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE modality = 'optical_head_marker')"
    _acc_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE modality = 'head_accelerometer')"

    _rate_checks: list[ihds.Check] = [
        ihds.Check.equal(
            "all optical trials have sampling_rate_hz in {100, 120, 200}",
            0,
            con.sql(
                f"SELECT count(*) FROM {trials} WHERE modality = 'optical_head_marker' AND sampling_rate_hz NOT IN (100.0, 120.0, 200.0)"
            ).fetchall()[0][0],
        ),
        ihds.Check.equal(
            "OSL-1: every non-NULL qc_window lies within [0, duration]",
            0,
            con.sql(
                f"SELECT count(*) FROM {trials} WHERE qc_window_start_s IS NOT NULL AND (qc_window_start_s < 0 OR qc_window_end_s > duration + 1e-9 OR qc_window_start_s >= qc_window_end_s)"
            ).fetchall()[0][0],
        ),
        ihds.Check.equal(
            "OSL-1: all 56 nm2024 recording-clock windows start >= 15 s (post-taps)",
            56,
            con.sql(
                f"SELECT count(*) FROM {trials} WHERE edition = 'nm2024' AND qc_window_start_s >= 15.0"
            ).fetchall()[0][0],
        ),
        ihds.Check.equal(
            "OSL-1: no recording_clock_aligned window has |usable_span_s - n_samples/fs| > 0.105 s",
            0,
            con.sql(
                f"SELECT count(*) FROM {trials} WHERE window_clock_status = 'recording_clock_aligned' AND abs(usable_span_s - (n_samples / sampling_rate_hz)) > 0.105"
            ).fetchall()[0][0],
        ),
        ihds.Check.equal(
            "OSL-2: nm2018 upstream excluded count",
            16,
            con.sql(
                f"SELECT count(*) FROM {trials} WHERE edition = 'nm2018' AND included_in_analysis = FALSE"
            ).fetchall()[0][0],
        ),
        ihds.Check.equal(
            "OSL-2: ec2022 upstream excluded count",
            7,
            con.sql(
                f"SELECT count(*) FROM {trials} WHERE edition = 'ec2022' AND included_in_analysis = FALSE"
            ).fetchall()[0][0],
        ),
        ihds.Check.equal(
            "OSL-2: nm2012 pilot group P count",
            17,
            con.sql(f"SELECT count(*) FROM {trials} WHERE is_pilot = TRUE").fetchall()[0][0],
        ),
        ihds.Check.equal(
            "OSL-2: unmatched demographics count (13 upstream + 60 newly unmatched in nm2012 groups B,C,D,E,G,H)",
            73,
            con.sql(f"SELECT count(*) FROM {trials} WHERE matched = FALSE").fetchall()[0][0],
        ),
        ihds.Check.equal(
            "D-1: nm2012 demographic_key_mismatch trials nulled (62 trials across groups B,C,D,E,G,H)",
            62,
            con.sql(
                f"SELECT count(*) FROM {trials} WHERE list_contains(qc_reasons, 'demographic_key_mismatch') "
                "AND sex IS NULL AND age IS NULL AND height IS NULL AND matched = FALSE"
            ).fetchall()[0][0],
        ),
    ]
    for _rate in (100.0, 120.0, 200.0):
        _sub = f"(SELECT m.* FROM {markers} AS m JOIN {trials} AS t USING ({KEY}) WHERE t.sampling_rate_hz = {_rate})"
        _rate_checks.extend(
            ihds.check_signals(
                con,
                _sub,
                key=KEY,
                time=TIME,
                sampling_rate=_rate,
                start_time=0.0,
                tolerance=1e-9,
                label=f"markers ({int(_rate)} Hz)",
            )
        )

    # Irregular-clock checks for nm2024 AX3 accelerometers (nominal ~200 Hz, 4-6 ms intervals)
    _acc_stats = con.sql(
        f"""
        WITH d AS (
            SELECT trial,
                   time,
                   time - lag(time) OVER (PARTITION BY trial ORDER BY time) AS dt,
                   (NOT isfinite(time) OR NOT isfinite(acc_x) OR NOT isfinite(acc_y) OR NOT isfinite(acc_z))::INT AS bad_val,
                   (trial IS NULL OR time IS NULL OR acc_x IS NULL OR acc_y IS NULL OR acc_z IS NULL)::INT AS null_val
            FROM {accelerometers}
        )
        SELECT sum(null_val) AS n_null,
               sum(bad_val) AS n_nonfinite,
               min(dt) AS min_dt,
               max(dt) AS max_dt,
               count(*) FILTER (WHERE dt IS NOT NULL AND dt <= 0) AS non_inc,
               (SELECT max(abs(t0)) FROM (SELECT min(time) AS t0 FROM {accelerometers} GROUP BY trial)) AS max_abs_t0
        FROM d
        """
    ).fetchall()[0]
    _acc_checks = [
        ihds.Check.equal("accelerometers: no NULLs", 0, _acc_stats[0]),
        ihds.Check.equal("accelerometers: all floats finite", 0, _acc_stats[1]),
        ihds.Check.equal("accelerometers: strictly increasing timestamps", 0, _acc_stats[4]),
        ihds.Check("accelerometers: start time is 0.0 s", "0.0", f"{_acc_stats[5]:.6f}", _acc_stats[5] <= 1e-9),
        ihds.Check(
            "accelerometers: dt within 4-6 ms (~200 Hz AX3)",
            "[0.003, 0.007]",
            f"[{_acc_stats[2]:.6f}, {_acc_stats[3]:.6f}]",
            0.003 <= _acc_stats[2] and _acc_stats[3] <= 0.007,
        ),
    ]

    data_checks = (
        parse_checks
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, markers)
        + ihds.check_column_names(con, accelerometers)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, _opt_trials, markers, KEY, label="markers")
        + ihds.check_keys(con, _acc_trials, accelerometers, KEY, label="accelerometers")
        + _rate_checks
        + _acc_checks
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
    ACCEL_COLUMN_SPECS,
    COORDINATE_SYSTEM,
    DATASET,
    KEY,
    MARKER_COLUMN_SPECS,
    REFERENCES,
    SOURCES_COLUMN_SPECS,
    TIME,
    TRIAL_COLUMN_SPECS,
    accelerometers,
    con,
    data_checks,
    inventory_checks,
    markers,
    out_dir,
    sources,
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
        "ihds_balance notebooks/oslo_standstill26_integration.py",
        **REFERENCES,
    )
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _mk_cols = ihds.column_dictionary(con, markers, MARKER_COLUMN_SPECS)
    _ac_cols = ihds.column_dictionary(con, accelerometers, ACCEL_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "multi_edition_consolidation",
            "description": (
                "Consolidated all seven University of Oslo Championship of Standstill editions "
                "(nm2012, nm2015, nm2017, nm2018, nm2019, ec2022, nm2024) into unified trials, "
                "markers, and accelerometers tables with edition, edition_doi, and task_class "
                "('competition_standstill') provenance columns."
            ),
        },
        {
            "kind": "sentinel_and_timestamp_handling",
            "description": (
                "Preserved Qualisys (0, 0, 0) missing-marker sentinel triplets verbatim in markers "
                "and quantified dropout counts/fractions per trial. Resolved 5 Axivity AX3 "
                "':60.000' second-rollover strings in nm2024 into monotonic elapsed seconds."
            ),
        },
        {
            "kind": "omitted_auxiliary_files",
            "description": (
                "Omitted audio stimulus WAVs, C3D duplicates of ec2022 TSVs, analysis code, and "
                "study PDFs from Parquet tables (edition ZIP archives remain hashed verbatim in "
                "sources.parquet)."
            ),
        },
    ]

    with ihds.ReleaseStaging(out_dir) as _staging:
        _sd = _staging.stage_dir
        written = {
            "trials": ihds.write_parquet(
                con, trials, _sd / "trials.parquet", order_by=[KEY], metadata=_metadata
            ),
            "markers": ihds.write_parquet(
                con, markers, _sd / "markers.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "accelerometers": ihds.write_parquet(
                con, accelerometers, _sd / "accelerometers.parquet", order_by=[KEY, TIME], metadata=_metadata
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
            producer="ihds_balance notebooks/oslo_standstill26_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "trials": {
                    "description": "721 competition-standstill participant recordings across 7 editions (2012-2024) with demographics, analysis windows, and missing-marker QC counts.",
                    "primary_key": [KEY],
                    "columns": _trial_cols,
                },
                "markers": {
                    "description": "3D optical head-marker trajectories (mm; 100/120/200 Hz by edition) across 665 trials from nm2012-ec2022.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _mk_cols,
                },
                "accelerometers": {
                    "description": "Head-mounted Axivity AX3 tri-axial acceleration ([g]; ~200 Hz irregular 4-6 ms intervals) across 56 nm2024 trials.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _ac_cols,
                },
                "sources": {
                    "description": "All 7 Championship edition Zenodo archives, manifests, READMEs, and umbrella metadata with byte size and SHA-256 digest.",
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
        -- Quiet-standing head sway SD (mm) applying qc_recommended_include AND declared
        -- qc_window_start_s..qc_window_end_s per recording (full signals remain preserved in markers.parquet).
        WITH edition_totals AS (
            SELECT edition,
                   count(*) AS total_trials,
                   sum(CASE WHEN qc_recommended_include THEN 1 ELSE 0 END) AS qc_included_trials
            FROM trials
            GROUP BY edition
        ),
        qc_sway AS (
            SELECT mk.trial,
                   tr.edition,
                   count(*) AS qc_samples,
                   stddev_samp(mk.head_x) AS sd_x,
                   stddev_samp(mk.head_y) AS sd_y
            FROM markers AS mk
            JOIN trials AS tr USING (trial)
            WHERE tr.qc_recommended_include
              AND NOT (mk.head_x = 0 AND mk.head_y = 0 AND mk.head_z = 0)
              AND (tr.qc_window_start_s IS NULL OR mk.time >= tr.qc_window_start_s)
              AND (tr.qc_window_end_s IS NULL OR mk.time <= tr.qc_window_end_s)
            GROUP BY mk.trial, tr.edition
        )
        SELECT et.edition,
               et.total_trials,
               count(q.trial) AS qc_trials_with_markers,
               sum(q.qc_samples) AS qc_samples,
               round(avg(q.sd_x), 2) AS mean_sd_x_mm,
               round(avg(q.sd_y), 2) AS mean_sd_y_mm
        FROM edition_totals AS et
        LEFT JOIN qc_sway AS q USING (edition)
        GROUP BY et.edition, et.total_trials
        ORDER BY et.edition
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
