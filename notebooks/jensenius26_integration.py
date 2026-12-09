import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="jensenius26 integration")

with app.setup:
    import csv
    import hashlib
    import io
    import os
    import re
    import zipfile
    from datetime import datetime, timedelta
    from pathlib import Path

    import duckdb
    import marimo as mo
    import numpy as np
    import pyarrow as pa
    import pyarrow.csv as pcsv
    from readdata import Release

    from ihds_balance import integration as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # ihds_balance: integration of the `jensenius26` dataset (Oslo Standstill Database — `HpSp`)

    **Integration** gathers all balance files of one dataset into typed, validated Parquet tables
    while keeping raw signal values, sampling rates and coordinate system unchanged. To make access
    uniform across SQL, Python, R and MATLAB, column names use unit-free lowercase `snake_case`,
    and every modification—along with source units, coordinate/axis conventions and original headers—
    is recorded in `metadata.json`. **Harmonization** is a later step.

    > Zelechowska A, Gonzalez-Sanchez VE, Jensenius AR (2026)
    > *Headphones–Speakers: A Multimodal Dataset of Human Standstill and Micromotion to Music
    > (HpSp, v2.1.4).* Zenodo. Version DOI: <https://doi.org/10.5281/zenodo.22040643> · Concept DOI:
    > <https://doi.org/10.5281/zenodo.21804176>
    >
    > Accompanying article: Zelechowska A, Gonzalez-Sanchez VE, Laeng B, Vuoskoski JK, Jensenius AR
    > (2020) *Who Moves to Music? Empathic Concern Predicts Spontaneous Movement Responses to Rhythm
    > and Music.* Frontiers in Psychology, 11:698. <https://doi.org/10.3389/fpsyg.2020.00698>
    >
    > Umbrella database: Jensenius AR, Serdar B, Guo J (2026) *The Oslo Standstill Database:
    > motion capture and multimodal recordings of human standstill and micromotion, 2011–2025.*
    > Zenodo. <https://doi.org/10.5281/zenodo.21964888>

    From the repository root:

    ```sh
    uv run marimo edit notebooks/jensenius26_integration.py              # interactive
    uv run python notebooks/jensenius26_integration.py                   # as a script; fails if a check fails
    uv run python notebooks/jensenius26_integration.py -- --datasets DIR --out DIR
    uv run marimo export html notebooks/jensenius26_integration.py -o run.html -- --write  # run record
    ```

    The source is read from `datasets/Jensenius26/data/HpSp` in the repository (a local link to
    the dataset collection), from `$IHDS_DATASETS/Jensenius26/data/HpSp`, or from `--datasets`.
    Outputs go to `data/integrated/jensenius26/`, which git ignores, or to `<--out>/jensenius26/`.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Dataset description

    Multimodal standstill and micromotion recordings from **42 healthy adults** (`S01`–`S42`) in
    the fourMs Lab (University of Oslo) standing barefoot on a Nintendo Wii Balance Board while
    listening to a 497.54 s programme (alternating 30 s silence and ~48 s music/metronome
    excerpts, 13 segments total) twice—once over **headphones** and once over **loudspeakers**
    (**86 sessions total**, including extra takes for `S05` and `S40`):

    - **Optical motion capture (`mocap_data/`, 86 files, 200 Hz):** 12-camera Qualisys TSV with
      22 markers (20 body + `BOARD` + `FLOOR`) in `mm` (~100,000 frames / 500 s per session).
      **Important source caveat:** Qualisys exports occluded/missing markers as exact `(0, 0, 0)`
      triplets (affecting 22 sessions on head/body markers, up to 100% of frames on individual
      markers). Raw values are preserved unchanged here; `marker_inventory.parquet` tabulates
      exact per-session, per-marker `(0, 0, 0)` sentinel counts, and analyses must mask
      `NOT (x = 0 AND y = 0 AND z = 0)` before computing sway statistics.
    - **Balance board (`balance_data/`, 86 files; 79 clock-verified non-empty paired to sessions,
      3 empty for `S05`, 4 unpaired unusable fragments `S13_2`, `S30_1`, `S30_2`, `S32_1`):**
      Nintendo Wii Balance Board over Bluetooth (~54 Hz irregular sampling): `timestamp_ms`,
      4 corner load cells, `total_load`, `virtual_x`, `virtual_y`. Files are paired to Qualisys
      sessions by wall-clock difference (`balance_clock_skew_s = (save_time - duration) - mocap_start`
      within `[0, 120] s`), preventing rank-order mispairing (notably the second `S32` balance file
      `S32_2_*.txt` belongs to `S32_speakers_01` at `+65.5 s`, 9 min before `S32_headphones_01` started). All 86
      files—including the 4 unpaired fragments and 3 empty `S05` files—are inventoried in
      `balance_files.parquet`. **Important source caveats:** `virtual_x` and `virtual_y` are centered
      at `0.5` and NOT divided by `total_load`; recover COP via
      `cop_x_mm = 433.0 * (virtual_x - 0.5) / total_load` and
      `cop_y_mm = 228.0 * (virtual_y - 0.5) / total_load` (note Leach et al. cite 238 mm AP spacing,
      implying ~4% `cop_y` scale uncertainty), masking `total_load == 0` (`total_load > 0.3` and
      protocol-window trimming recommended). **Clock alignment note (D-2):** `trials.balance_clock_skew_s`
      (`+5..+84 s`, constant within each day and jumping between weeks) reflects inter-computer
      wall-clock skew used strictly for file pairing—cross-correlation against the sacrum marker shows
      relative balance time `(timestamp_ms - start_ms)/1000` is already aligned to mocap time within
      ~0.2 s (do NOT add `balance_clock_skew_s` to `timestamp_ms`).
    - **Body-worn accelerometers (`accelerometer_data/`, 85 files; missing `S15 headphones`):**
      Delsys Trigno 3-axis accelerometers (`CH1`–`CH9`, in `g`), resampled/filtered/calibrated
      upstream. Per-sensor measured rates vary widely (14/85 sessions < 120 Hz, `S13_speakers_01`
      ~14 Hz) and 25.4% of rows are all-NULL (dead sensors blanked upstream); full per-sensor
      provenance (509 rows) is preserved in `accelerometer_provenance.parquet`.
    - **Respiration (`breathing_data/`, 91 files; 90 non-empty):** SweetZpot FLOW elastic chest
      belt (~10 Hz, arbitrary units), mapped to sessions via `breathing_data/condition_map.tsv`.
    - **Protocol segments (`metadata/segments.tsv` + `metadata/stimulus_order.tsv`):** 1,040
      silence/music onset–offset intervals across 80 unique sessions (disambiguating `S05` and
      `S40` retakes via `patch_timestamp`, and flagging the upstream `S32` label conflict via
      `segments.association_conflict`).
    - **Omitted non-sway folders:** `room_sound/` (1 Hz derived acoustic envelope), `sound_data/`,
      `study_documents/`, and `code/` remain in `HpSp.zip` (verified by `SHA256SUMS.txt`).
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## What this notebook writes

    | File | One row per | Key | Content |
    |---|---|---|---|
    | `subjects.parquet` | subject | `subject` | 42 participants (`S01`–`S42`) with `sex`, `age`, `head_height`, normalized `hp_sp_first` + raw `hp_sp_first_source`, upstream paper inclusion flags, and `n_trials` |
    | `trials.parquet` | session | `trial` | 86 sessions with `playback`, `take`, Qualisys timestamp, frame count, `analysis_windows.tsv` bounds, clock-verified balance pairing/offset, and QC flags |
    | `balance_files.parquet` | balance file | `balance_file` | Complete 86-file inventory of `HpSp/balance_data/*.txt` with clock offsets, pairing status (including 4 unpaired fragments and 3 empty `S05` files), and upstream quality metrics |
    | `accelerometer_provenance.parquet` | `(trial, sensor)` | `(trial, sensor)` | All 509 sensor-session rows from `metadata/accelerometer_provenance.tsv` (measured/deposited rate, `counts_per_g`, `dead_fraction`) |
    | `segments.parquet` | segment | `(trial, segment_index)` | 1,040 silence/music protocol intervals across 80 sessions with `source_group`, `source_session`, `patch_timestamp`, and `association_conflict` |
    | `marker_inventory.parquet` | `(trial, marker)` | `(trial, marker)` | 1,892 per-session marker QC rows recording exact `(0, 0, 0)` missing-marker sentinel counts and fractions |
    | `balance.parquet` | sample | `(trial, sample)` | Clock-verified Wii Balance Board 4-corner loads, `total_load`, `virtual_x`, `virtual_y`, and `timestamp_ms` (79 paired non-empty sessions) |
    | `markers.parquet` | frame | `(trial, frame)` | 200 Hz Qualisys 3D trajectories for all 22 markers in `mm` (~8.6M rows) |
    | `accelerometers.parquet` | sample | `(trial, time)` | Delsys Trigno 3-axis accelerometer channels (`ch1`–`ch9`, in `g`) across 85 sessions |
    | `breathing.parquet` | sample | `(trial, breathing_file, sample)` | SweetZpot FLOW chest-belt amplitude (~10 Hz) across 90 non-empty recordings |
    | `sources.parquet` | source file | `file` | Relative path, role, byte size and SHA-256 of the 3 integrated deposit files (`HpSp.zip`, `README.md`, `CITATION.cff`; `LICENSE.txt` and `SHA256SUMS.txt` are documented as ignored) |
    | `metadata.json` | — | — | `readdata` manifest with column dictionaries (UCUM units, axes), coordinate conventions, license/attribution, and modifications |

    **Changes relative to the source:** none to numerical signal values, units, or sampling rates.
    Data files are read directly from `HpSp.zip` (all 535 `SHA256SUMS.txt` members verified),
    column headers are normalized to unit-free lowercase `snake_case`, subject IDs are zero-padded
    (`S1` → `S01`), `hp_sp_first` typos are normalized while preserving `hp_sp_first_source`,
    balance-board files are paired by recording clock rather than rank order, `segments.tsv` blocks
    are mapped via `stimulus_order.tsv` `patch_timestamp` (flagging the `S32` upstream label
    conflict), explicit zero-based `frame` / `sample` and `time` (`frame / 200.0`) columns are
    added, and non-sway folders (`room_sound`, `sound_data`, `study_documents`, `code`) are left in
    the source archive.
    """)
    return


@app.cell
def _():
    DATASET = "jensenius26"
    SOURCE_FOLDER = "Jensenius26"
    REFERENCES = {
        "data": "https://doi.org/10.5281/zenodo.22040643",
        "data_concept": "https://doi.org/10.5281/zenodo.21804176",
        "article": "https://doi.org/10.3389/fpsyg.2020.00698",
        "umbrella_database": "https://doi.org/10.5281/zenodo.21964888",
    }
    METADATA_FILES = ("README.md", "CITATION.cff")
    DATA_PATTERNS = {
        "archive": r"HpSp\.zip",
    }
    IGNORED_FILES = {
        "LICENSE.txt": "CC-BY 4.0 license text",
        "SHA256SUMS.txt": "Zenodo checksum manifest for unpacked files inside HpSp.zip",
    }
    KEY = "trial"
    SUBJECT_KEY = "subject"
    TIME = "time"
    MOCAP_SAMPLING_RATE_HZ = 200

    MARKER_NAMES = (
        "HF", "HL", "HR", "BU", "BL", "CH",
        "SHL", "SHR", "ELL", "ELR", "HIPL", "HIPR",
        "HANDL", "HANDR", "KNL", "KNR", "HEELL", "HEELR",
        "TOEL", "TOER", "BOARD", "FLOOR",
    )
    MARKER_DESCRIPTIONS = {
        "HF": "Head front",
        "HL": "Head left",
        "HR": "Head right",
        "BU": "Back upper (approx. neck)",
        "BL": "Back lower (approx. sacrum; study CoM proxy)",
        "CH": "Chest / sternum",
        "SHL": "Left shoulder",
        "SHR": "Right shoulder",
        "ELL": "Left elbow",
        "ELR": "Right elbow",
        "HIPL": "Left hip",
        "HIPR": "Right hip",
        "HANDL": "Left hand",
        "HANDR": "Right hand",
        "KNL": "Left knee",
        "KNR": "Right knee",
        "HEELL": "Left heel",
        "HEELR": "Right heel",
        "TOEL": "Left toe",
        "TOER": "Right toe",
        "BOARD": "Reference marker on balance board",
        "FLOOR": "Reference marker on laboratory floor",
    }
    MARKER_COLUMNS = [
        f"{m.lower()}_{ax}" for m in MARKER_NAMES for ax in ("x", "y", "z")
    ]
    ACC_CHANNELS = ("ch1", "ch2", "ch3", "ch4", "ch5", "ch7", "ch8", "ch9")
    ACC_COLUMNS = [f"{ch}_acc_{ax}" for ch in ACC_CHANNELS for ax in ("x", "y", "z")]

    MOCAP_FN_RE = re.compile(r"^S(\d+)\s+(headphones|speakers)(2)?\s*0*(\d+)\.tsv$")
    BAL_FN_RE = re.compile(r"^S(\d+)_(\d+)_(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})\.txt$")

    COORDINATE_SYSTEM = {
        "convention": "Qualisys Track Manager 3D laboratory global frame (source axes unchanged); Wii Balance Board local axes",
        "axes": {
            "x": "Qualisys horizontal axis (approx. posterior +x / anterior -x in S1, facing orientation not formally documented across sessions)",
            "y": "Qualisys horizontal axis (approx. right +y / left -y in S1, facing orientation not formally documented across sessions)",
            "z": "Qualisys vertical axis (+z upward, mm)",
        },
        "origin": "Qualisys calibrated floor plane (markers in mm); Wii Balance Board virtual_x/virtual_y centered at 0.5 (balanced)",
        "notes": (
            "Optical motion capture (200 Hz, 22 markers) is in mm with manual QTM gap-filling and no "
            "filtering; occluded/missing markers are exported as exact (0.0, 0.0, 0.0) triplets (see "
            "marker_inventory.parquet and mask NOT (x = 0 AND y = 0 AND z = 0) before analysis). "
            "Wii Balance Board load cells are in fixed but uncalibrated normalized units; virtual_x (ML) "
            "and virtual_y (AP) are load differences offset by 0.5 and NOT divided by total_load. Per "
            "HpSp/README.md §7.4 (433 x 228 mm sensor spacing; note Leach et al. cite 238 mm AP "
            "spacing, giving ~4% cop_y scale uncertainty), recover centre of pressure as "
            "cop_x_mm = 433.0 * (virtual_x - 0.5) / total_load and "
            "cop_y_mm = 228.0 * (virtual_y - 0.5) / total_load, masking total_load = 0 "
            "(total_load > 0.3 and protocol-window trimming recommended to exclude step-on/step-off). "
            "Relative balance time (timestamp_ms - start_ms)/1000 is already aligned to mocap time to ~0.2 s "
            "(verified by COP-sacrum cross-correlation); trials.balance_clock_skew_s (+5..+84 s) reflects "
            "inter-computer wall-clock skew used only for file pairing and must NOT be added to balance timestamps. "
            "Delsys Trigno accelerometers are resampled/filtered/calibrated "
            "upstream in body-worn local axes (g); see accelerometer_provenance.parquet for per-sensor "
            "measured rates (14/85 sessions < 120 Hz, S13_speakers_01 ~14 Hz) and dead_fraction "
            "(25.4% all-NULL rows blanked upstream)."
        ),
    }

    SUBJECT_COLUMN_SPECS = {
        "subject": {"description": "Zero-padded participant identifier (S01..S42)."},
        "source_subject": {"description": "Original participant label (S1..S42)."},
        "sex": {"description": "Participant sex from metadata/participants.tsv ('M' or 'F')."},
        "age": {"description": "Participant age.", "unit": "a"},
        "head_height": {"description": "Derived median vertical height of head markers (HF, HL, HR) above floor (renamed from head_height_mm under H-5').", "unit": "mm"},
        "hp_sp_first": {"description": "Normalized first playback condition ('headphones' or 'speakers'; typos 'heaphones'/'heapdphones' fixed, see hp_sp_first_source)."},
        "hp_sp_first_source": {"description": "Verbatim source string from demographics questionnaire Hp_Sp_first.", "source_name": "Hp_Sp_first"},
        "filter_35_headphones_or_speakers": {
            "description": "Upstream inclusion flag from demographics/Headphones_speakers_questionnaires_motion.tsv (True = included in Frontiers 2020 paper; False = excluded, e.g., nonstationary movement or missing data).",
            "source_name": "filter_35_headphones_or_speakers",
        },
        "filter_34_who_moves_to_music": {
            "description": "Upstream inclusion flag from demographics/Headphones_speakers_questionnaires_motion.tsv (True = included in Music & Science 2020 paper; False = excluded).",
            "source_name": "filter_34_who_moves_to_music",
        },
        "n_trials": {"description": "Number of standstill sessions recorded (2 for most subjects; 3 for S05 and S40).", "unit": "1"},
    }
    TRIAL_COLUMN_SPECS = {
        "trial": {"description": "Unique session identifier (<subject>_<playback>_<take>, e.g., S01_headphones_01)."},
        "subject": {"description": "Zero-padded participant identifier (S01..S42)."},
        "playback": {"description": "Audio playback condition ('headphones' or 'speakers')."},
        "take": {"description": "Take number within subject and playback condition (1, 2, or 3).", "unit": "1"},
        "filter_35_headphones_or_speakers": {
            "description": "Participant-level upstream inclusion flag for Frontiers 2020 paper (carried from subjects).",
        },
        "filter_34_who_moves_to_music": {
            "description": "Participant-level upstream inclusion flag for Music & Science 2020 paper (carried from subjects).",
        },
        "mocap_recorded_at": {"description": "ISO-8601 recording start timestamp from Qualisys TIME_STAMP header."},
        "n_frames_mocap": {"description": "Number of 200 Hz Qualisys motion-capture frames.", "unit": "1"},
        "duration_mocap": {"description": "Motion-capture recording duration (n_frames_mocap - 1) / 200.0.", "unit": "s"},
        "usable_span_s": {"description": "Upstream usable span length from metadata/analysis_windows.tsv (measured on the usable-span clock, not necessarily equal to duration_mocap).", "unit": "s"},
        "usable_span_start_s": {"description": "Upstream standstill window start relative to the start of the usable span (metadata/analysis_windows.tsv window_start_s, JEN-01).", "unit": "s", "source_name": "window_start_s"},
        "usable_span_end_s": {"description": "Upstream standstill window end relative to the start of the usable span (metadata/analysis_windows.tsv window_end_s, JEN-01).", "unit": "s", "source_name": "window_end_s"},
        "window_clock_status": {"description": "Alignment status of upstream analysis_windows.tsv onto the mocap file clock ('recording_aligned' when |usable_span_s - duration_mocap| <= 0.01 s; 'usable_span_offset_unknown' otherwise, JEN-01)."},
        "qc_window_start_s": {"description": "Recommended standstill window start on the mocap file clock (populated only when window_clock_status='recording_aligned'; NULL when usable-span offset within file is unknown, JEN-01).", "unit": "s"},
        "qc_window_end_s": {"description": "Recommended standstill window end on the mocap file clock capped at duration_mocap (populated only when window_clock_status='recording_aligned'; NULL otherwise, JEN-01).", "unit": "s"},
        "settling_head_s": {"description": "Upstream head settling trim from metadata/analysis_windows.tsv.", "unit": "s"},
        "settling_tail_s": {"description": "Upstream tail settling trim from metadata/analysis_windows.tsv.", "unit": "s"},
        "has_segments": {"description": "Whether protocol stimulus segments exist for this session (80 of 86 sessions)."},
        "balance_pairing": {"description": "Clock-based Wii Balance Board pairing status ('clock_verified', 'empty_file_save_time', or 'unpaired')."},
        "balance_file": {"description": "Clock-paired Wii Balance Board filename inside HpSp.zip (NULL when unpaired: S13_speakers_01, S30_*, S32_headphones_01)."},
        "balance_clock_skew_s": {"description": "Inter-computer wall-clock skew (save_time - duration) - mocap_recorded_at (0..120 s when clock_verified; NULL if unpaired/empty). Used strictly for file pairing; do NOT add to balance timestamp_ms (relative balance time is already aligned to mocap time to ~0.2 s).", "unit": "s"},
        "n_samples_balance": {"description": "Number of paired Wii Balance Board rows (0 for empty S05 or unpaired sessions).", "unit": "1"},
        "balance_usable": {"description": "Usability flag from metadata/balance_quality.tsv for the clock-paired balance file (False when unpaired).", "unit": "1"},
        "balance_modal_rate_hz": {"description": "Modal Bluetooth output rate of paired balance board from balance_quality.tsv.", "unit": "Hz"},
        "balance_max_gap_s": {"description": "Largest inter-sample dropout gap in paired balance board recording.", "unit": "s"},
        "balance_note": {"description": "Quality note from metadata/balance_quality.tsv (NULL when clean or unpaired)."},
        "has_accelerometer": {"description": "Whether a paired Delsys Trigno accelerometer file exists (False only for S15_headphones_01)."},
        "n_breathing_files": {"description": "Number of non-empty SweetZpot FLOW chest-belt recordings paired to this session.", "unit": "1"},
        "qc_recommended_include": {"description": "True when participant passes upstream filter_35_headphones_or_speakers (mocap standstill cohort)."},
        "qc_reasons": {"description": "Machine-readable QC tags (excluded_filter_35, excluded_filter_34, balance_unpaired, balance_unusable, segment_label_conflict, missing_accelerometer)."},
        "source_mocap_file": {"description": "Original filename in HpSp/mocap_data/."},
        "source_group": {"description": "Original session group key matching HpSp/metadata/segments.tsv."},
    }
    BALANCE_FILES_COLUMN_SPECS = {
        "balance_file": {"description": "Source Wii Balance Board filename inside HpSp/balance_data/ (all 86 files)."},
        "subject": {"description": "Zero-padded participant identifier (S01..S42)."},
        "paired_trial": {"description": "Clock-paired session matching trials.trial (NULL for the 4 unpaired unusable fragments S13_2, S30_1, S30_2, S32_1)."},
        "pairing_status": {"description": "Clock pairing outcome ('clock_verified', 'empty_file_save_time', 'unpaired_aborted_duplicate', 'unpaired_out_of_window')."},
        "balance_save_at": {"description": "ISO-8601 end-of-recording save timestamp parsed from YYYY-DD-MM filename."},
        "balance_duration_s": {"description": "Balance file span (last - first timestamp_ms) / 1000.0 (0.0 for empty files).", "unit": "s"},
        "balance_clock_skew_s": {"description": "Inter-computer wall-clock skew vs paired mocap start used strictly for file pairing (NULL when unpaired or empty).", "unit": "s"},
        "n_samples": {"description": "Row count in this balance file (0 for empty S05 files).", "unit": "1"},
        "balance_usable": {"description": "Usability flag from metadata/balance_quality.tsv."},
        "modal_rate_hz": {"description": "Modal sampling rate from metadata/balance_quality.tsv.", "unit": "Hz"},
        "max_gap_s": {"description": "Maximum inter-sample gap from metadata/balance_quality.tsv.", "unit": "s"},
        "note": {"description": "Upstream quality note from metadata/balance_quality.tsv."},
    }
    ACC_PROVENANCE_COLUMN_SPECS = {
        "trial": {"description": "Session identifier matching trials.trial."},
        "source_file": {"description": "Accelerometer TSV filename inside HpSp/accelerometer_data/.", "source_name": "file"},
        "source_session": {"description": "Upstream session label.", "source_name": "session"},
        "sensor": {"description": "Delsys Trigno sensor channel ('CH1'..'CH9')."},
        "measured_rate_hz": {"description": "Measured sensor sampling rate prior to deposit.", "unit": "Hz"},
        "deposited_rate_hz": {"description": "Deposited export sampling rate.", "unit": "Hz"},
        "counts_per_g": {"description": "Upstream ADC calibration factor.", "unit": "1"},
        "n_samples": {"description": "Row count in accelerometer TSV.", "unit": "1"},
        "duration_s": {"description": "Recording duration in accelerometer TSV.", "unit": "s"},
        "dead_fraction": {"description": "Fraction of blanked/dead samples for this sensor in this session (0..1).", "unit": "1"},
        "qom_mm_s": {"description": "Upstream quantity-of-motion metric.", "unit": "mm/s"},
    }
    SEGMENT_COLUMN_SPECS = {
        "trial": {"description": "Clock-verified session identifier matching trials.trial (S32's 10:42:29 block mapped to S32_speakers_01 with association_conflict=true)."},
        "subject": {"description": "Participant identifier matching subjects.subject."},
        "playback": {"description": "Verbatim playback label from segments.tsv ('headphones' or 'speakers'; conflicts with trials.playback for S32)."},
        "segment_index": {"description": "1-based segment sequence index within session (1..13).", "unit": "1"},
        "onset_s": {"description": "Segment onset relative to mocap session start (not directly aligned with balance timestamp_ms due to +5..+84 s offset).", "unit": "s"},
        "offset_s": {"description": "Segment offset relative to mocap session start.", "unit": "s"},
        "duration_s": {"description": "Segment duration (30.0 s for silence; ~47.5–48.7 s for music/metronome).", "unit": "s"},
        "within_mocap_duration": {"description": "True when offset_s <= trials.duration_mocap (False for final segment of truncated S36_headphones_01, which ends at 493.215 s vs 497.543 s)."},
        "condition": {"description": "Segment type ('silence' or 'music')."},
        "stimulus_id": {"description": "Numeric stimulus track ID (1..6; NULL during silence).", "unit": "1"},
        "stimulus_label": {"description": "Stimulus track name ('Andre', 'Metronome', 'Neelix1', 'Neelix2', 'Pysh', 'Rhythm'; NULL during silence)."},
        "source_group": {"description": "Verbatim group column from segments.tsv / stimulus_order.tsv."},
        "source_session": {"description": "Verbatim session index from stimulus_order.tsv."},
        "patch_timestamp": {"description": "Verbatim Max/MSP patch_timestamp from stimulus_order.tsv (YYYY-DD-MMTHH-MM-SS)."},
        "association_conflict": {"description": "True when upstream stimulus_order.tsv playback label conflicts with clock-verified mocap session (S32 10:42:29 labeled 'headphones' occurred during S32_speakers_01)."},
    }
    MARKER_INVENTORY_COLUMN_SPECS = {
        "trial": {"description": "Session identifier matching trials.trial."},
        "marker": {"description": "Qualisys marker code (HF..FLOOR)."},
        "n_frames": {"description": "Total 200 Hz frames in this session.", "unit": "1"},
        "n_zero_triplets": {"description": "Frames where (x, y, z) == (0.0, 0.0, 0.0) (Qualisys missing-marker dropout sentinel).", "unit": "1"},
        "zero_fraction": {"description": "Fraction of frames equal to (0.0, 0.0, 0.0) sentinel (n_zero_triplets / n_frames).", "unit": "1"},
        "n_null_frames": {"description": "Frames with any NULL axis coordinate.", "unit": "1"},
    }
    BALANCE_COLUMN_SPECS = {
        "trial": {"description": "Session identifier matching trials.trial."},
        "sample": {"description": "Zero-based sequential sample index within the Wii Balance Board file.", "unit": "1"},
        "timestamp_ms": {"description": "Cumulative irregular Bluetooth sample timestamp (may contain rare duplicate/backward steps).", "unit": "ms"},
        "load_cell_bottom_left": {"description": "Bottom-left Wii Balance Board corner load cell (uncalibrated fixed scale).", "unit": "1"},
        "load_cell_bottom_right": {"description": "Bottom-right Wii Balance Board corner load cell (uncalibrated fixed scale).", "unit": "1"},
        "load_cell_top_left": {"description": "Top-left Wii Balance Board corner load cell (uncalibrated fixed scale).", "unit": "1"},
        "load_cell_top_right": {"description": "Top-right Wii Balance Board corner load cell (uncalibrated fixed scale).", "unit": "1"},
        "total_load": {"description": "Sum of the four corner load cells (uncalibrated fixed scale; 361,723 of 2,617,942 released paired rows have total_load = 0, out of 362,522 across all 86 raw files).", "unit": "1"},
        "virtual_x": {"description": "OSCulator virtual_x = 0.5 + 0.5 * ((BR + TR) - (BL + TL)); NOT a COP until centered and divided by total_load: cop_x_mm = 433.0 * (virtual_x - 0.5) / total_load (mask total_load = 0).", "unit": "1", "axis": "x"},
        "virtual_y": {"description": "OSCulator virtual_y = 0.5 + 0.5 * ((TL + TR) - (BL + BR)); NOT a COP until centered and divided by total_load: cop_y_mm = 228.0 * (virtual_y - 0.5) / total_load (mask total_load = 0).", "unit": "1", "axis": "y"},
    }
    MARKER_COLUMN_SPECS = {
        "trial": {"description": "Session identifier matching trials.trial."},
        "frame": {"description": "Zero-based 200 Hz Qualisys frame index.", "unit": "1"},
        "time": {"description": "Elapsed time (frame / 200.0).", "unit": "s"},
        **{
            f"{m.lower()}_{ax}": {
                "description": f"{MARKER_DESCRIPTIONS[m]} marker {ax.upper()} coordinate.",
                "unit": "mm",
                "axis": ax,
                "source_name": f"{m} {ax.upper()}",
            }
            for m in MARKER_NAMES
            for ax in ("x", "y", "z")
        },
    }
    ACC_COLUMN_SPECS = {
        "trial": {"description": "Session identifier matching trials.trial."},
        "time": {"description": "Elapsed time from Delsys Trigno export (per-session uniform rate; varies widely, see accelerometer_provenance.parquet).", "unit": "s"},
        **{
            f"{ch}_acc_{ax}": {
                "description": f"Delsys Trigno sensor {ch.upper()} local {ax}-axis acceleration (resampled/filtered/calibrated upstream; NULL when channel absent or dead-sensor blanked).",
                "unit": "[g]",
                "axis": ax,
                "source_name": f"{ch.upper()}_acc_{ax}",
            }
            for ch in ACC_CHANNELS
            for ax in ("x", "y", "z")
        },
    }
    BREATHING_COLUMN_SPECS = {
        "trial": {"description": "Session identifier matching trials.trial."},
        "device": {"description": "SweetZpot FLOW belt Bluetooth MAC address (NULL for the 4 directly named S10/S24 files)."},
        "breathing_file": {"description": "Source breathing TSV filename."},
        "sample": {"description": "Zero-based sequential sample index (~10 Hz unverified nominal rate).", "unit": "1"},
        "value": {"description": "Chest-belt expansion amplitude in arbitrary device units.", "unit": "1"},
    }
    SOURCES_COLUMN_SPECS = {
        "file": {"description": "Source file path relative to datasets/Jensenius26/data/HpSp/."},
        "role": {"description": "File role in integration ('metadata' or 'archive')."},
        "bytes": {"description": "Source file size in bytes.", "unit": "By"},
        "sha256": {"description": "SHA-256 hex digest of the source file."},
    }
    return (
        ACC_CHANNELS,
        ACC_COLUMNS,
        ACC_COLUMN_SPECS,
        ACC_PROVENANCE_COLUMN_SPECS,
        BALANCE_COLUMN_SPECS,
        BALANCE_FILES_COLUMN_SPECS,
        BAL_FN_RE,
        BREATHING_COLUMN_SPECS,
        COORDINATE_SYSTEM,
        DATASET,
        DATA_PATTERNS,
        IGNORED_FILES,
        KEY,
        MARKER_COLUMNS,
        MARKER_COLUMN_SPECS,
        MARKER_DESCRIPTIONS,
        MARKER_INVENTORY_COLUMN_SPECS,
        MARKER_NAMES,
        METADATA_FILES,
        MOCAP_FN_RE,
        MOCAP_SAMPLING_RATE_HZ,
        REFERENCES,
        SEGMENT_COLUMN_SPECS,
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
    source_dir = Path(_datasets).expanduser() / SOURCE_FOLDER / "data" / "HpSp"
    out_dir = Path(_args.get("out") or _repo / "data" / "integrated").expanduser() / DATASET
    write_without_button = "write" in _args
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"{DATASET} (HpSp) not found at {source_dir}. Link the dataset collection at <repo>/datasets, "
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
        ihds.Check.equal("HpSp.zip matched", 1, len(inv.groups["archive"])),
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
    ## 2. Parse `HpSp.zip` (metadata, segments, balance, markers, accelerometers, breathing)
    """)
    return


@app.cell
def _(
    ACC_COLUMNS,
    BAL_FN_RE,
    MARKER_COLUMNS,
    MARKER_NAMES,
    MOCAP_FN_RE,
    MOCAP_SAMPLING_RATE_HZ,
    con,
    source_dir,
):
    zip_path = source_dir / "HpSp.zip"
    _bad_mocap: list[str] = []
    _bad_bal: list[str] = []
    _zip_sha_mismatches: list[str] = []
    _seg_integrity_errors: list[str] = []
    _unmatched_acc_members: list[str] = []
    _nof_mismatches: list[str] = []

    with zipfile.ZipFile(zip_path) as _zf:
        # 0. Verify every unpacked file in SHA256SUMS.txt against HpSp.zip members (JEN-6)
        _znames = set(_zf.namelist())
        for _sline in (source_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            _sline = _sline.strip()
            if not _sline or _sline.startswith("#"):
                continue
            _exp_h, _rel = _sline.split(None, 1)
            _zmember = f"HpSp/{_rel.strip().removeprefix('./')}"
            if _zmember not in _znames:
                _zip_sha_mismatches.append(f"missing: {_zmember}")
            else:
                _got_h = hashlib.sha256(_zf.read(_zmember)).hexdigest()
                if _got_h.lower() != _exp_h.lower():
                    _zip_sha_mismatches.append(f"mismatch: {_zmember}")

        # 1. Participants metadata
        _part_lines = [
            l for l in _zf.read("HpSp/metadata/participants.tsv").decode("utf-8").splitlines()
            if l.strip() and not l.startswith("#")
        ]
        _part_info: dict[str, tuple[str, str | None, float | None, float | None]] = {}
        for _line in _part_lines[1:]:
            _cols = _line.split("\t")
            _pnum = int(_cols[1])
            _subj = f"S{_pnum:02d}"
            _sex = _cols[2].strip() or None
            _age = float(_cols[3]) if _cols[3].strip() else None
            _hh = float(_cols[5]) if len(_cols) > 5 and _cols[5].strip() else None
            _part_info[_subj] = (f"S{_pnum}", _sex, _age, _hh)

        # 1b. Upstream participant inclusion flags & session order (JEN-3: normalize typos, keep raw)
        _HP_FIRST_NORM = {
            "headphones": "headphones",
            "heaphones": "headphones",
            "heapdphones": "headphones",
            "speakers": "speakers",
        }
        _q_lines = [
            l for l in _zf.read("HpSp/demographics/Headphones_speakers_questionnaires_motion.tsv").decode("utf-8").splitlines()
            if l.strip() and not l.startswith("#")
        ]
        _q_hdr = _q_lines[0].split("\t")
        _q_idx = {name: i for i, name in enumerate(_q_hdr)}
        _q_info: dict[str, tuple[str, str, bool, bool]] = {}
        for _line in _q_lines[1:]:
            _c = _line.split("\t")
            _subj = f"S{int(_c[_q_idx['Participant']]):02d}"
            _first_raw = _c[_q_idx["Hp_Sp_first"]].strip()
            _first_norm = _HP_FIRST_NORM.get(_first_raw.lower(), _first_raw.lower())
            _f35 = _c[_q_idx["filter_35_headphones_or_speakers"]].strip() == "1"
            _f34 = _c[_q_idx["filter_34_who_moves_to_music"]].strip() == "1"
            _q_info[_subj] = (_first_norm, _first_raw, _f35, _f34)

        # 1c. Analysis windows (JEN-5)
        _aw_lines = [
            l for l in _zf.read("HpSp/metadata/analysis_windows.tsv").decode("utf-8").splitlines()
            if l.strip() and not l.startswith("#")
        ]
        _aw_by_file = {r["file"].strip(): r for r in csv.DictReader(_aw_lines, delimiter="\t")}

        # 2. Balance quality metadata
        _bq_lines = [
            l for l in _zf.read("HpSp/metadata/balance_quality.tsv").decode("utf-8").splitlines()
            if l.strip() and not l.startswith("#")
        ]
        _bq_map: dict[str, dict[str, object]] = {}
        for _line in _bq_lines[1:]:
            _c = _line.split("\t")
            _c += [""] * (11 - len(_c))
            _bq_map[_c[0]] = {
                "n_samples": int(_c[1]),
                "modal_rate_hz": float(_c[3]) if _c[3] else None,
                "max_gap_s": float(_c[8]) if _c[8] else None,
                "usable": _c[9] == "1",
                "note": _c[10].strip() or None,
            }

        # 3. Parse all 86 mocap headers & build session metadata
        _mocap_entries = sorted(
            n for n in _zf.namelist() if n.startswith("HpSp/mocap_data/") and n.endswith(".tsv")
        )
        _mocap_meta: list[dict[str, object]] = []
        _mocap_by_subj: dict[str, list[dict[str, object]]] = {}
        _mocap_by_trial: dict[str, dict[str, object]] = {}
        _mocap_fn_to_trial: dict[str, str] = {}
        _group_to_trial: dict[str, str] = {}
        for _entry in _mocap_entries:
            _fn = _entry.split("/")[-1]
            _m = MOCAP_FN_RE.match(_fn)
            if _m is None:
                _bad_mocap.append(_fn)
                continue
            _pnum = int(_m.group(1))
            _subj = f"S{_pnum:02d}"
            _playback = _m.group(2)
            _take = 2 if _m.group(3) == "2" else int(_m.group(4))
            _trial_id = f"{_subj}_{_playback}_{_take:02d}"
            with _zf.open(_entry) as _fh:
                _hdr_lines = [_fh.readline().decode("utf-8", errors="replace").rstrip("\r\n") for _ in range(11)]
            _hdr: dict[str, list[str]] = {}
            for _hl in _hdr_lines[:10]:
                _parts = _hl.split("\t")
                _hdr[_parts[0]] = _parts[1:]
            _freq = int(_hdr["FREQUENCY"][0])
            _nframes = int(_hdr["NO_OF_FRAMES"][0])
            _mnames = tuple(_hdr["MARKER_NAMES"])
            if _freq != MOCAP_SAMPLING_RATE_HZ or _mnames != MARKER_NAMES or not _hdr_lines[10].startswith("HF X\t"):
                _bad_mocap.append(_fn)
                continue
            _ts_raw = _hdr["TIME_STAMP"][0].strip()
            _ts_dt = datetime.strptime(_ts_raw.split(".")[0], "%Y-%m-%d, %H:%M:%S")
            _grp = _fn.removesuffix(".tsv")
            _rec = {
                "entry": _entry,
                "file": _fn,
                "group": _grp,
                "trial": _trial_id,
                "subject": _subj,
                "playback": _playback,
                "take": _take,
                "ts_dt": _ts_dt,
                "ts_iso": _ts_dt.isoformat(),
                "n_frames": _nframes,
                "balance_file": None,
                "balance_pairing": "unpaired",
                "balance_clock_skew_s": None,
            }
            _mocap_meta.append(_rec)
            _mocap_by_subj.setdefault(_subj, []).append(_rec)
            _mocap_by_trial[_trial_id] = _rec
            _mocap_fn_to_trial[_fn] = _trial_id
            _group_to_trial[_grp] = _trial_id

        _subj_trial_counts = {s: len(recs) for s, recs in _mocap_by_subj.items()}

        # 3b. Clock-based pairing of all 86 Wii Balance Board files (JEN-1; never by rank order)
        _bal_entries = sorted(
            n for n in _zf.namelist() if n.startswith("HpSp/balance_data/") and n.endswith(".txt")
        )
        _bal_parsed: list[dict[str, object]] = []
        for _entry in _bal_entries:
            _fn = _entry.split("/")[-1]
            _m = BAL_FN_RE.match(_fn)
            if _m is None:
                _bad_bal.append(_fn)
                continue
            _pnum = int(_m.group(1))
            _subj = f"S{_pnum:02d}"
            _seq = int(_m.group(2))
            _stamp_str = _m.group(3)
            _dpart, _tpart = _stamp_str.split("T")
            _y, _day, _mon = _dpart.split("-")
            _save_dt = datetime.strptime(f"{_y}-{_mon}-{_day} {_tpart}", "%Y-%m-%d %H-%M-%S")
            _raw = _zf.read(_entry)
            if not _raw.strip():
                _arr = None
                _nrows = 0
                _dur_s = 0.0
            else:
                _arr = np.loadtxt(io.BytesIO(_raw), dtype=np.float64)
                if _arr.ndim == 1:
                    _arr = _arr.reshape(1, -1)
                _nrows = int(_arr.shape[0])
                _dur_s = float((_arr[-1, 0] - _arr[0, 0]) / 1000.0)
            _start_dt = _save_dt - timedelta(seconds=_dur_s)
            _bal_parsed.append(
                {
                    "file": _fn,
                    "entry": _entry,
                    "subject": _subj,
                    "source_subject": f"S{_pnum}",
                    "seq": _seq,
                    "stamp": _stamp_str,
                    "save_dt": _save_dt,
                    "save_iso": _save_dt.isoformat(),
                    "start_dt": _start_dt,
                    "duration_s": _dur_s,
                    "n_samples": _nrows,
                    "arr": _arr,
                    "usable": bool(_bq_map[_fn]["usable"]),
                }
            )

        _bal_candidates_by_trial: dict[str, list[tuple[float, dict[str, object]]]] = {}
        _bal_file_records: dict[str, dict[str, object]] = {}
        _bal_ts_to_trial: dict[tuple[str, str], str] = {}
        _bal_entry_by_trial: dict[str, dict[str, object]] = {}

        for _b in _bal_parsed:
            _subj = str(_b["subject"])
            _mrecs = _mocap_by_subj.get(_subj, [])
            if int(_b["n_samples"]) == 0:
                # Empty 0-byte files (S05_1..3): pair by end-of-session save timestamp (~520 s after mocap start)
                _ecands = [
                    (((_b["save_dt"] - _mr["ts_dt"]).total_seconds()), str(_mr["trial"]))  # type: ignore[operator]
                    for _mr in _mrecs
                    if 400.0 <= (_b["save_dt"] - _mr["ts_dt"]).total_seconds() <= 600.0  # type: ignore[operator]
                ]
                if len(_ecands) == 1:
                    _, _tid = _ecands[0]
                    _mr = _mocap_by_trial[_tid]
                    _mr["balance_file"] = _b["file"]
                    _mr["balance_pairing"] = "empty_file_save_time"
                    _mr["balance_clock_skew_s"] = None
                    _bal_ts_to_trial[(str(_b["source_subject"]), str(_b["stamp"]))] = _tid
                    _bal_file_records[str(_b["file"])] = {
                        **_b,
                        "paired_trial": _tid,
                        "pairing_status": "empty_file_save_time",
                        "balance_clock_skew_s": None,
                    }
                else:
                    _bal_file_records[str(_b["file"])] = {
                        **_b,
                        "paired_trial": None,
                        "pairing_status": "unpaired_out_of_window",
                        "balance_clock_skew_s": None,
                    }
            else:
                _cands = [
                    ((_b["start_dt"] - _mr["ts_dt"]).total_seconds(), str(_mr["trial"]))  # type: ignore[operator]
                    for _mr in _mrecs
                    if 0.0 <= (_b["start_dt"] - _mr["ts_dt"]).total_seconds() <= 120.0  # type: ignore[operator]
                ]
                if len(_cands) == 1:
                    _off, _tid = _cands[0]
                    _bal_candidates_by_trial.setdefault(_tid, []).append((_off, _b))
                else:
                    _bal_file_records[str(_b["file"])] = {
                        **_b,
                        "paired_trial": None,
                        "pairing_status": "unpaired_out_of_window",
                        "balance_clock_skew_s": None,
                    }

        for _tid, _cand_list in sorted(_bal_candidates_by_trial.items()):
            # When two files fall in the same session window (e.g., S32_1 aborted 381 rows + S32_2 full 31,769 rows
            # both in S32_speakers_01), select the usable / longest recording and inventory the aborted fragment cleanly.
            _cand_list.sort(key=lambda item: (bool(item[1]["usable"]), int(item[1]["n_samples"])), reverse=True)
            _best_off, _best_b = _cand_list[0]
            _mr = _mocap_by_trial[_tid]
            _mr["balance_file"] = _best_b["file"]
            _mr["balance_pairing"] = "clock_verified"
            _mr["balance_clock_skew_s"] = float(_best_off)
            _bal_ts_to_trial[(str(_best_b["source_subject"]), str(_best_b["stamp"]))] = _tid
            _bal_entry_by_trial[_tid] = _best_b
            _bal_file_records[str(_best_b["file"])] = {
                **_best_b,
                "paired_trial": _tid,
                "pairing_status": "clock_verified",
                "balance_clock_skew_s": float(_best_off),
            }
            for _dup_off, _dup_b in _cand_list[1:]:
                _bal_file_records[str(_dup_b["file"])] = {
                    **_dup_b,
                    "paired_trial": None,
                    "pairing_status": "unpaired_aborted_duplicate",
                    "balance_clock_skew_s": float(_dup_off),
                }

        _bf_sorted = sorted(_bal_file_records.values(), key=lambda r: str(r["file"]))
        _bf_arrow = pa.table(
            {
                "balance_file": pa.array([str(r["file"]) for r in _bf_sorted], type=pa.string()),
                "subject": pa.array([str(r["subject"]) for r in _bf_sorted], type=pa.string()),
                "paired_trial": pa.array([r["paired_trial"] for r in _bf_sorted], type=pa.string()),
                "pairing_status": pa.array([str(r["pairing_status"]) for r in _bf_sorted], type=pa.string()),
                "balance_save_at": pa.array([str(r["save_iso"]) for r in _bf_sorted], type=pa.string()),
                "balance_duration_s": pa.array([float(r["duration_s"]) for r in _bf_sorted], type=pa.float64()),
                "balance_clock_skew_s": pa.array([r["balance_clock_skew_s"] for r in _bf_sorted], type=pa.float64()),
                "n_samples": pa.array([int(r["n_samples"]) for r in _bf_sorted], type=pa.int64()),
                "balance_usable": pa.array([bool(r["usable"]) for r in _bf_sorted], type=pa.bool_()),
                "modal_rate_hz": pa.array([_bq_map[str(r["file"])]["modal_rate_hz"] for r in _bf_sorted], type=pa.float64()),
                "max_gap_s": pa.array([_bq_map[str(r["file"])]["max_gap_s"] for r in _bf_sorted], type=pa.float64()),
                "note": pa.array([_bq_map[str(r["file"])]["note"] for r in _bf_sorted], type=pa.string()),
            }
        )
        con.register("_bf_arrow", _bf_arrow)
        con.execute("CREATE OR REPLACE TABLE balance_files AS SELECT * FROM _bf_arrow ORDER BY balance_file")
        con.unregister("_bf_arrow")
        balance_files = "balance_files"

        # 4. Breathing mapping & table
        _cmap_lines = _zf.read("HpSp/breathing_data/condition_map.tsv").decode("utf-8").splitlines()[1:]
        _br_count_by_trial: dict[str, int] = {}
        _br_trials, _br_devs, _br_files, _br_samples, _br_vals = [], [], [], [], []
        for _line in _cmap_lines:
            _parts = _line.split("\t")
            _parts += [""] * (7 - len(_parts))
            _s_raw, _cond, _bfn, _dev, _matched = _parts[0], _parts[1], _parts[2], _parts[3], _parts[4]
            if _matched == "(named directly)":
                _matched = f"{_s_raw} {_cond}0001.tsv"
            _tid = _mocap_fn_to_trial[_matched]
            _entry = f"HpSp/breathing_data/{_s_raw}/{_bfn}"
            _raw_lines = [l.strip() for l in _zf.read(_entry).decode("utf-8", errors="replace").splitlines() if l.strip()]
            if not _raw_lines:
                continue
            _arr = np.array([float(x) for x in _raw_lines], dtype=np.float64)
            _n = len(_arr)
            _br_count_by_trial[_tid] = _br_count_by_trial.get(_tid, 0) + 1
            _br_trials.append(pa.array([_tid] * _n, type=pa.string()))
            _br_devs.append(pa.array([_dev or None] * _n, type=pa.string()))
            _br_files.append(pa.array([_bfn] * _n, type=pa.string()))
            _br_samples.append(pa.array(np.arange(_n, dtype=np.int64), type=pa.int64()))
            _br_vals.append(pa.array(_arr, type=pa.float64()))

        _breathing_arrow = pa.table(
            {
                "trial": pa.chunked_array(_br_trials).combine_chunks(),
                "device": pa.chunked_array(_br_devs).combine_chunks(),
                "breathing_file": pa.chunked_array(_br_files).combine_chunks(),
                "sample": pa.chunked_array(_br_samples).combine_chunks(),
                "value": pa.chunked_array(_br_vals).combine_chunks(),
            }
        )
        con.register("_br_arrow", _breathing_arrow)
        con.execute("CREATE OR REPLACE TABLE breathing AS SELECT * FROM _br_arrow")
        con.unregister("_br_arrow")
        breathing = "breathing"

        # 5. Segments table (clock-verified via patch_timestamp; S32 upstream label conflict flagged via association_conflict)
        _order_lines = [
            l for l in _zf.read("HpSp/metadata/stimulus_order.tsv").decode("utf-8").splitlines()
            if l.strip() and not l.startswith("#")
        ]
        _seg_lines = [
            l for l in _zf.read("HpSp/metadata/segments.tsv").decode("utf-8").splitlines()
            if l.strip() and not l.startswith("#")
        ]
        _order_rows = [l.split("\t") for l in _order_lines[1:]]
        _seg_rows = [l.split("\t") for l in _seg_lines[1:]]
        if len(_seg_rows) != 13 * len(_order_rows):
            _seg_integrity_errors.append(
                f"Expected 13 segments per stimulus_order row, got {len(_seg_rows)} vs {len(_order_rows)}"
            )
        _mocap_dur_by_trial = {
            str(r["trial"]): (int(r["n_frames"]) - 1) / float(MOCAP_SAMPLING_RATE_HZ)
            for r in _mocap_meta
        }
        _seg_cols: dict[str, list[object]] = {
            "trial": [], "subject": [], "playback": [], "segment_index": [],
            "onset_s": [], "offset_s": [], "duration_s": [], "within_mocap_duration": [],
            "condition": [], "stimulus_id": [], "stimulus_label": [],
            "source_group": [], "source_session": [], "patch_timestamp": [], "association_conflict": [],
        }
        _trials_with_segments: set[str] = set()
        _trials_with_seg_conflict: set[str] = set()
        for _oi, _orow in enumerate(_order_rows):
            _key_ts = (_orow[1], _orow[4])
            if _key_ts not in _bal_ts_to_trial:
                _seg_integrity_errors.append(f"Unmapped stimulus_order patch_timestamp: {_key_ts}")
                continue
            _tid = _bal_ts_to_trial[_key_ts]
            _mr_seg = _mocap_by_trial[_tid]
            _conflict = str(_mr_seg["playback"]) != _orow[2].strip()
            if _conflict:
                _trials_with_seg_conflict.add(_tid)
            _trials_with_segments.add(_tid)
            _block = _seg_rows[_oi * 13 : (_oi + 1) * 13]
            _block_music = [b[8] for b in _block if b[7] == "music"]
            if _block_music != _orow[5:11]:
                _seg_integrity_errors.append(f"Stimulus order mismatch for {_tid}: {_block_music} != {_orow[5:11]}")
            _dur_mocap = _mocap_dur_by_trial[_tid]
            for _raw_c in _block:
                _c = _raw_c + [""] * (10 - len(_raw_c))
                if not (_c[0] == _orow[0] and _c[1] == _orow[1] and _c[2] == _orow[2]):
                    _seg_integrity_errors.append(f"Segment header mismatch in {_tid}: {_c[:3]} vs {_orow[:3]}")
                _offset = float(_c[5])
                _seg_cols["trial"].append(_tid)
                _seg_cols["subject"].append(f"S{int(_c[1][1:]):02d}")
                _seg_cols["playback"].append(_c[2])
                _seg_cols["segment_index"].append(int(_c[3]))
                _seg_cols["onset_s"].append(float(_c[4]))
                _seg_cols["offset_s"].append(_offset)
                _seg_cols["duration_s"].append(float(_c[6]))
                _seg_cols["within_mocap_duration"].append(_offset <= _dur_mocap)
                _seg_cols["condition"].append(_c[7])
                _seg_cols["stimulus_id"].append(int(_c[8]) if _c[8].strip() else None)
                _seg_cols["stimulus_label"].append(_c[9].strip() or None)
                _seg_cols["source_group"].append(_orow[0])
                _seg_cols["source_session"].append(_orow[3])
                _seg_cols["patch_timestamp"].append(_orow[4])
                _seg_cols["association_conflict"].append(_conflict)
        _seg_arrow = pa.table(
            {
                "trial": pa.array(_seg_cols["trial"], type=pa.string()),
                "subject": pa.array(_seg_cols["subject"], type=pa.string()),
                "playback": pa.array(_seg_cols["playback"], type=pa.string()),
                "segment_index": pa.array(_seg_cols["segment_index"], type=pa.int64()),
                "onset_s": pa.array(_seg_cols["onset_s"], type=pa.float64()),
                "offset_s": pa.array(_seg_cols["offset_s"], type=pa.float64()),
                "duration_s": pa.array(_seg_cols["duration_s"], type=pa.float64()),
                "within_mocap_duration": pa.array(_seg_cols["within_mocap_duration"], type=pa.bool_()),
                "condition": pa.array(_seg_cols["condition"], type=pa.string()),
                "stimulus_id": pa.array(_seg_cols["stimulus_id"], type=pa.int64()),
                "stimulus_label": pa.array(_seg_cols["stimulus_label"], type=pa.string()),
                "source_group": pa.array(_seg_cols["source_group"], type=pa.string()),
                "source_session": pa.array(_seg_cols["source_session"], type=pa.string()),
                "patch_timestamp": pa.array(_seg_cols["patch_timestamp"], type=pa.string()),
                "association_conflict": pa.array(_seg_cols["association_conflict"], type=pa.bool_()),
            }
        )
        con.register("_seg_arrow", _seg_arrow)
        con.execute("CREATE OR REPLACE TABLE segments AS SELECT * FROM _seg_arrow")
        con.unregister("_seg_arrow")
        segments = "segments"

        # 6. Balance table (79 clock-verified non-empty Wii Balance Board sessions)
        _bal_col_names = (
            "timestamp_ms", "load_cell_bottom_left", "load_cell_bottom_right",
            "load_cell_top_left", "load_cell_top_right", "total_load", "virtual_x", "virtual_y",
        )
        _bal_tables: list[pa.Table] = []
        _bal_nrows_by_trial: dict[str, int] = {str(r["trial"]): 0 for r in _mocap_meta}
        for _tid, _b in sorted(_bal_entry_by_trial.items()):
            _arr = _b["arr"]
            if _arr is None:
                continue
            _n = int(_arr.shape[0])  # type: ignore[union-attr]
            _bal_nrows_by_trial[_tid] = _n
            _bal_tables.append(
                pa.table(
                    {
                        "trial": pa.array([_tid] * _n, type=pa.string()),
                        "sample": pa.array(np.arange(_n, dtype=np.int64), type=pa.int64()),
                        **{col: pa.array(_arr[:, j], type=pa.float64()) for j, col in enumerate(_bal_col_names)},  # type: ignore[index]
                    }
                )
            )
        _bal_all = pa.concat_tables(_bal_tables)
        con.register("_bal_all", _bal_all)
        con.execute("CREATE OR REPLACE TABLE balance AS SELECT * FROM _bal_all")
        con.unregister("_bal_all")
        balance = "balance"

        # 7. Accelerometer table (85 Delsys Trigno TSVs) + accelerometer_provenance (509 rows, JEN-5)
        _acc_entries = {
            n.split("/")[-1].removesuffix("_acc.tsv"): n
            for n in _zf.namelist()
            if n.startswith("HpSp/accelerometer_data/") and n.endswith(".tsv")
        }
        _known_groups = {str(r["group"]) for r in _mocap_meta}
        _unmatched_acc_members = sorted(g for g in _acc_entries if g not in _known_groups)
        _acc_tables: list[pa.Table] = []
        _has_acc_by_trial: dict[str, bool] = {}
        for _mr in sorted(_mocap_meta, key=lambda r: r["trial"]):
            _tid = str(_mr["trial"])
            _grp = str(_mr["group"])
            if _grp not in _acc_entries:
                _has_acc_by_trial[_tid] = False
                continue
            _has_acc_by_trial[_tid] = True
            _raw = _zf.read(_acc_entries[_grp])
            _tbl = pcsv.read_csv(
                io.BytesIO(_raw),
                parse_options=pcsv.ParseOptions(delimiter="\t"),
                convert_options=pcsv.ConvertOptions(
                    null_values=["", "NaN", "nan", "NULL"],
                    column_types={
                        name: pa.float64()
                        for name in ["Time"] + [f"{c.upper()}_acc_{ax}" for c in ("ch1","ch2","ch3","ch4","ch5","ch7","ch8","ch9") for ax in ("x","y","z")]
                    },
                ),
            )
            _n = _tbl.num_rows
            _lower_map = {c.lower(): _tbl[c] for c in _tbl.column_names}
            _null_arr = pa.nulls(_n, type=pa.float64())
            _acc_tables.append(
                pa.table(
                    {
                        "trial": pa.array([_tid] * _n, type=pa.string()),
                        "time": _lower_map["time"],
                        **{col: _lower_map.get(col, _null_arr) for col in ACC_COLUMNS},
                    }
                )
            )
        _acc_all = pa.concat_tables(_acc_tables)
        con.register("_acc_all", _acc_all)
        con.execute("CREATE OR REPLACE TABLE accelerometers AS SELECT * FROM _acc_all")
        con.unregister("_acc_all")
        accelerometers = "accelerometers"

        _ap_rows = ihds.read_tsv_records(_zf.read("HpSp/metadata/accelerometer_provenance.tsv"), encoding="utf-8", errors="strict")
        _ap_float = ihds.opt_float

        _ap_arrow = pa.table(
            {
                "trial": pa.array([_group_to_trial[r["session"].strip()] for r in _ap_rows], type=pa.string()),
                "source_file": pa.array([r["file"].strip() for r in _ap_rows], type=pa.string()),
                "source_session": pa.array([r["session"].strip() for r in _ap_rows], type=pa.string()),
                "sensor": pa.array([r["sensor"].strip() for r in _ap_rows], type=pa.string()),
                "measured_rate_hz": pa.array([_ap_float(r.get("measured_rate_hz")) for r in _ap_rows], type=pa.float64()),
                "deposited_rate_hz": pa.array([_ap_float(r.get("deposited_rate_hz")) for r in _ap_rows], type=pa.float64()),
                "counts_per_g": pa.array([_ap_float(r.get("counts_per_g")) for r in _ap_rows], type=pa.float64()),
                "n_samples": pa.array([int(r["n_samples"]) for r in _ap_rows], type=pa.int64()),
                "duration_s": pa.array([_ap_float(r.get("duration_s")) for r in _ap_rows], type=pa.float64()),
                "dead_fraction": pa.array([_ap_float(r.get("dead_fraction")) for r in _ap_rows], type=pa.float64()),
                "qom_mm_s": pa.array([_ap_float(r.get("qom_mm_s")) for r in _ap_rows], type=pa.float64()),
            }
        )
        con.register("_ap_arrow", _ap_arrow)
        con.execute("CREATE OR REPLACE TABLE accelerometer_provenance AS SELECT * FROM _ap_arrow ORDER BY trial, sensor")
        con.unregister("_ap_arrow")
        accelerometer_provenance = "accelerometer_provenance"

        # 8. Markers table (86 Qualisys 200 Hz TSVs -> DuckDB table directly in batches)
        con.execute(
            "CREATE OR REPLACE TABLE markers ("
            "trial VARCHAR, frame BIGINT, time DOUBLE, "
            + ", ".join(f"{c} DOUBLE" for c in MARKER_COLUMNS)
            + ")"
        )
        _mocap_actual_frames: dict[str, int] = {}
        _mi_trials: list[str] = []
        _mi_markers: list[str] = []
        _mi_nframes: list[int] = []
        _mi_zeros: list[int] = []
        _mi_zfrac: list[float] = []
        _mi_nulls: list[int] = []
        _read_opts = pcsv.ReadOptions(column_names=MARKER_COLUMNS)
        _parse_opts = pcsv.ParseOptions(delimiter="\t")
        _conv_opts = pcsv.ConvertOptions(
            null_values=["", "NaN", "nan", "NULL"],
            column_types={c: pa.float64() for c in MARKER_COLUMNS},
        )
        for _mr in sorted(_mocap_meta, key=lambda r: r["trial"]):
            _tid = str(_mr["trial"])
            _raw = _zf.read(str(_mr["entry"]))
            _pos = 0
            for _ in range(11):
                _pos = _raw.index(b"\n", _pos) + 1
            _mtbl = pcsv.read_csv(
                io.BytesIO(_raw[_pos:]),
                read_options=_read_opts,
                parse_options=_parse_opts,
                convert_options=_conv_opts,
            )
            _n = _mtbl.num_rows
            _mocap_actual_frames[_tid] = _n
            if _n != int(_mr["n_frames"]):
                _nof_mismatches.append(f"{_tid}: header={_mr['n_frames']} actual={_n}")
            for _mname in MARKER_NAMES:
                _ml = _mname.lower()
                _x = _mtbl[f"{_ml}_x"].to_numpy(zero_copy_only=False)
                _y = _mtbl[f"{_ml}_y"].to_numpy(zero_copy_only=False)
                _z = _mtbl[f"{_ml}_z"].to_numpy(zero_copy_only=False)
                _null_mask = np.isnan(_x) | np.isnan(_y) | np.isnan(_z)
                _zero_mask = (~_null_mask) & (_x == 0.0) & (_y == 0.0) & (_z == 0.0)
                _nz = int(_zero_mask.sum())
                _nn = int(_null_mask.sum())
                _mi_trials.append(_tid)
                _mi_markers.append(_mname)
                _mi_nframes.append(_n)
                _mi_zeros.append(_nz)
                _mi_zfrac.append(_nz / float(_n) if _n else 0.0)
                _mi_nulls.append(_nn)
            _frames_arr = np.arange(_n, dtype=np.int64)
            _full = pa.table(
                {
                    "trial": pa.array([_tid] * _n, type=pa.string()),
                    "frame": pa.array(_frames_arr, type=pa.int64()),
                    "time": pa.array(_frames_arr / float(MOCAP_SAMPLING_RATE_HZ), type=pa.float64()),
                    **{c: _mtbl[c] for c in MARKER_COLUMNS},
                }
            )
            con.register("_m_chunk", _full)
            con.execute("INSERT INTO markers SELECT * FROM _m_chunk")
            con.unregister("_m_chunk")
        markers = "markers"

        _mi_arrow = pa.table(
            {
                "trial": pa.array(_mi_trials, type=pa.string()),
                "marker": pa.array(_mi_markers, type=pa.string()),
                "n_frames": pa.array(_mi_nframes, type=pa.int64()),
                "n_zero_triplets": pa.array(_mi_zeros, type=pa.int64()),
                "zero_fraction": pa.array(_mi_zfrac, type=pa.float64()),
                "n_null_frames": pa.array(_mi_nulls, type=pa.int64()),
            }
        )
        con.register("_mi_arrow", _mi_arrow)
        con.execute("CREATE OR REPLACE TABLE marker_inventory AS SELECT * FROM _mi_arrow ORDER BY trial, marker")
        con.unregister("_mi_arrow")
        marker_inventory = "marker_inventory"

        # 9. Subjects & trials tables
        _subj_names = sorted(_part_info.keys())
        _subj_arrow = pa.table(
            {
                "subject": pa.array(_subj_names, type=pa.string()),
                "source_subject": pa.array([_part_info[s][0] for s in _subj_names], type=pa.string()),
                "sex": pa.array([_part_info[s][1] for s in _subj_names], type=pa.string()),
                "age": pa.array([_part_info[s][2] for s in _subj_names], type=pa.float64()),
                "head_height": pa.array([_part_info[s][3] for s in _subj_names], type=pa.float64()),
                "hp_sp_first": pa.array([_q_info[s][0] for s in _subj_names], type=pa.string()),
                "hp_sp_first_source": pa.array([_q_info[s][1] for s in _subj_names], type=pa.string()),
                "filter_35_headphones_or_speakers": pa.array([_q_info[s][2] for s in _subj_names], type=pa.bool_()),
                "filter_34_who_moves_to_music": pa.array([_q_info[s][3] for s in _subj_names], type=pa.bool_()),
                "n_trials": pa.array([_subj_trial_counts[s] for s in _subj_names], type=pa.int64()),
            }
        )
        con.register("_subj_arrow", _subj_arrow)
        con.execute("CREATE OR REPLACE TABLE subjects AS SELECT * FROM _subj_arrow ORDER BY subject")
        con.unregister("_subj_arrow")
        subjects = "subjects"

        _sorted_m = sorted(_mocap_meta, key=lambda r: (r["subject"], r["playback"], r["take"]))
        _trial_qc_reasons: list[list[str]] = []
        _trial_usable_span: list[float | None] = []
        _trial_us_start: list[float | None] = []
        _trial_us_end: list[float | None] = []
        _trial_wcs: list[str] = []
        _trial_ws: list[float | None] = []
        _trial_we: list[float | None] = []
        _trial_sh: list[float | None] = []
        _trial_st: list[float | None] = []
        _trial_bal_usable: list[bool] = []
        _trial_bal_rate: list[float | None] = []
        _trial_bal_gap: list[float | None] = []
        _trial_bal_note: list[str | None] = []
        for _r in _sorted_m:
            _tid = str(_r["trial"])
            _subj = str(_r["subject"])
            _dur = (_mocap_actual_frames[_tid] - 1) / float(MOCAP_SAMPLING_RATE_HZ)
            _aw = _aw_by_file.get(str(_r["file"]))
            _us = float(_aw["duration_s"]) if _aw else None
            _uss = float(_aw["window_start_s"]) if _aw else None
            _use = float(_aw["window_end_s"]) if _aw else None
            _trial_usable_span.append(_us)
            _trial_us_start.append(_uss)
            _trial_us_end.append(_use)
            if _aw is None:
                _trial_wcs.append("missing")
                _trial_ws.append(None)
                _trial_we.append(None)
            elif abs(_us - _dur) <= 0.01:  # type: ignore[operator]
                _trial_wcs.append("recording_aligned")
                _trial_ws.append(_uss)
                _trial_we.append(min(_use, _dur))  # type: ignore[arg-type]
            else:
                _trial_wcs.append("usable_span_offset_unknown")
                _trial_ws.append(None)
                _trial_we.append(None)
            _trial_sh.append(float(_aw["settling_head_s"]) if _aw else None)
            _trial_st.append(float(_aw["settling_tail_s"]) if _aw else None)
            _bf = _r["balance_file"]
            _bu = bool(_bq_map[str(_bf)]["usable"]) if _bf is not None else False
            _trial_bal_usable.append(_bu)
            _trial_bal_rate.append(_bq_map[str(_bf)]["modal_rate_hz"] if _bf is not None else None)  # type: ignore[arg-type]
            _trial_bal_gap.append(_bq_map[str(_bf)]["max_gap_s"] if _bf is not None else None)  # type: ignore[arg-type]
            _trial_bal_note.append(_bq_map[str(_bf)]["note"] if _bf is not None else None)  # type: ignore[arg-type]
            _rs: list[str] = []
            if not _q_info[_subj][2]:
                _rs.append("excluded_filter_35")
            if not _q_info[_subj][3]:
                _rs.append("excluded_filter_34")
            if _r["balance_pairing"] == "unpaired":
                _rs.append("balance_unpaired")
            elif not _bu:
                _rs.append("balance_unusable")
            if _tid in _trials_with_seg_conflict:
                _rs.append("segment_label_conflict")
            if not _has_acc_by_trial[_tid]:
                _rs.append("missing_accelerometer")
            _trial_qc_reasons.append(_rs)

        _trial_arrow = pa.table(
            {
                "trial": pa.array([str(r["trial"]) for r in _sorted_m], type=pa.string()),
                "subject": pa.array([str(r["subject"]) for r in _sorted_m], type=pa.string()),
                "playback": pa.array([str(r["playback"]) for r in _sorted_m], type=pa.string()),
                "take": pa.array([int(r["take"]) for r in _sorted_m], type=pa.int64()),
                "filter_35_headphones_or_speakers": pa.array([_q_info[str(r["subject"])][2] for r in _sorted_m], type=pa.bool_()),
                "filter_34_who_moves_to_music": pa.array([_q_info[str(r["subject"])][3] for r in _sorted_m], type=pa.bool_()),
                "mocap_recorded_at": pa.array([str(r["ts_iso"]) for r in _sorted_m], type=pa.string()),
                "n_frames_mocap": pa.array([_mocap_actual_frames[str(r["trial"])] for r in _sorted_m], type=pa.int64()),
                "duration_mocap": pa.array(
                    [(_mocap_actual_frames[str(r["trial"])] - 1) / float(MOCAP_SAMPLING_RATE_HZ) for r in _sorted_m],
                    type=pa.float64(),
                ),
                "usable_span_s": pa.array(_trial_usable_span, type=pa.float64()),
                "usable_span_start_s": pa.array(_trial_us_start, type=pa.float64()),
                "usable_span_end_s": pa.array(_trial_us_end, type=pa.float64()),
                "window_clock_status": pa.array(_trial_wcs, type=pa.string()),
                "qc_window_start_s": pa.array(_trial_ws, type=pa.float64()),
                "qc_window_end_s": pa.array(_trial_we, type=pa.float64()),
                "settling_head_s": pa.array(_trial_sh, type=pa.float64()),
                "settling_tail_s": pa.array(_trial_st, type=pa.float64()),
                "has_segments": pa.array([str(r["trial"]) in _trials_with_segments for r in _sorted_m], type=pa.bool_()),
                "balance_pairing": pa.array([str(r["balance_pairing"]) for r in _sorted_m], type=pa.string()),
                "balance_file": pa.array([r["balance_file"] for r in _sorted_m], type=pa.string()),
                "balance_clock_skew_s": pa.array([r["balance_clock_skew_s"] for r in _sorted_m], type=pa.float64()),
                "n_samples_balance": pa.array([_bal_nrows_by_trial[str(r["trial"])] for r in _sorted_m], type=pa.int64()),
                "balance_usable": pa.array(_trial_bal_usable, type=pa.bool_()),
                "balance_modal_rate_hz": pa.array(_trial_bal_rate, type=pa.float64()),
                "balance_max_gap_s": pa.array(_trial_bal_gap, type=pa.float64()),
                "balance_note": pa.array(_trial_bal_note, type=pa.string()),
                "has_accelerometer": pa.array([_has_acc_by_trial[str(r["trial"])] for r in _sorted_m], type=pa.bool_()),
                "n_breathing_files": pa.array([_br_count_by_trial.get(str(r["trial"]), 0) for r in _sorted_m], type=pa.int64()),
                "qc_recommended_include": pa.array([_q_info[str(r["subject"])][2] for r in _sorted_m], type=pa.bool_()),
                "qc_reasons": pa.array(_trial_qc_reasons, type=pa.list_(pa.string())),
                "source_mocap_file": pa.array([str(r["file"]) for r in _sorted_m], type=pa.string()),
                "source_group": pa.array([str(r["group"]) for r in _sorted_m], type=pa.string()),
            }
        )
        con.register("_trial_arrow", _trial_arrow)
        con.execute("CREATE OR REPLACE TABLE trials AS SELECT * FROM _trial_arrow")
        con.unregister("_trial_arrow")
        trials = "trials"

    _hp_first_vals = [r[0] for r in con.sql("SELECT DISTINCT hp_sp_first FROM subjects ORDER BY 1").fetchall()]
    _s32_hp_bf = con.sql("SELECT balance_file FROM trials WHERE trial = 'S32_headphones_01'").fetchall()[0][0]
    _s32_sp_bf = con.sql("SELECT balance_file FROM trials WHERE trial = 'S32_speakers_01'").fetchall()[0][0]
    _out_of_win_bal = con.sql(
        "SELECT count(*) FROM trials WHERE balance_clock_skew_s IS NOT NULL AND (balance_clock_skew_s < 0 OR balance_clock_skew_s > 120)"
    ).fetchall()[0][0]
    _unpaired_bal_trials = [
        r[0] for r in con.sql("SELECT trial FROM trials WHERE balance_file IS NULL ORDER BY 1").fetchall()
    ]
    _seg_conflicts = con.sql("SELECT count(*) FROM segments WHERE association_conflict").fetchall()[0][0]

    parse_checks = [
        ihds.Check.equal("JEN-6: all HpSp.zip members match SHA256SUMS.txt", [], _zip_sha_mismatches),
        ihds.Check.equal("all 86 mocap files match expected 200 Hz 22-marker format", [], _bad_mocap),
        ihds.Check.equal("COV-1: NO_OF_FRAMES matches actual parsed mocap rows", [], _nof_mismatches),
        ihds.Check.equal("COV-1: all accelerometer ZIP members map to a session", [], _unmatched_acc_members),
        ihds.Check.equal("all 86 balance filenames parsed cleanly", [], _bad_bal),
        ihds.Check.equal("segments / stimulus_order structural integrity", [], _seg_integrity_errors),
        ihds.Check.equal("JEN-3: normalized hp_sp_first distinct values", ["headphones", "speakers"], _hp_first_vals),
        ihds.Check.equal("JEN-1: every clock-paired balance offset in [0, 120] s", 0, _out_of_win_bal),
        ihds.Check.equal("JEN-1: S32_headphones_01 balance_file is NULL", None, _s32_hp_bf),
        ihds.Check(
            "JEN-1: S32_speakers_01 paired to S32_2",
            "S32_2_*.txt",
            str(_s32_sp_bf),
            isinstance(_s32_sp_bf, str) and _s32_sp_bf.startswith("S32_2_") and _s32_sp_bf.endswith(".txt"),
        ),
        ihds.Check.equal(
            "JEN-1: exact 4 unpaired balance trials",
            ["S13_speakers_01", "S30_headphones_01", "S30_speakers_01", "S32_headphones_01"],
            _unpaired_bal_trials,
        ),
        ihds.Check.equal("JEN-1: S32 segment association_conflict rows", 13, _seg_conflicts),
        ihds.Check.equal("subjects found", 42, len(_subj_names)),
        ihds.Check.equal("sessions found", 86, len(_sorted_m)),
        ihds.Check.equal("balance_files inventory rows", 86, con.sql("SELECT count(*) FROM balance_files").fetchall()[0][0]),
        ihds.Check.equal("JEN-5: accelerometer_provenance rows", 509, con.sql("SELECT count(*) FROM accelerometer_provenance").fetchall()[0][0]),
        ihds.Check.equal("protocol segments loaded", 1040, con.sql("SELECT count(*) FROM segments").fetchall()[0][0]),
        ihds.Check.equal("unique sessions in segments", 80, con.sql("SELECT count(DISTINCT trial) FROM segments").fetchall()[0][0]),
        ihds.Check.equal("marker_inventory rows (86 x 22)", 1892, con.sql("SELECT count(*) FROM marker_inventory").fetchall()[0][0]),
    ]
    mo.vstack(
        [
            mo.md(
                f"Loaded **{len(_subj_names)}** subjects, **{len(_sorted_m)}** sessions, "
                f"**{con.sql('SELECT count(*) FROM markers').fetchall()[0][0]:,}** mocap frames (200 Hz), "
                f"**{con.sql('SELECT count(*) FROM balance').fetchall()[0][0]:,}** clock-verified balance-board samples (79 sessions), "
                f"**{con.sql('SELECT count(*) FROM accelerometers').fetchall()[0][0]:,}** accelerometer samples, and "
                f"**{con.sql('SELECT count(*) FROM breathing').fetchall()[0][0]:,}** breathing samples."
            ),
            mo.ui.table(ihds.checks_table(parse_checks), selection=None),
            con.sql("SELECT * FROM trials LIMIT 5").pl(),
        ]
    )
    return (
        accelerometer_provenance,
        accelerometers,
        balance,
        balance_files,
        breathing,
        marker_inventory,
        markers,
        parse_checks,
        segments,
        subjects,
        trials,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 3. Checks
    """)
    return


@app.cell
def _(
    KEY,
    MOCAP_SAMPLING_RATE_HZ,
    SUBJECT_KEY,
    TIME,
    accelerometer_provenance,
    accelerometers,
    balance,
    balance_files,
    breathing,
    con,
    marker_inventory,
    markers,
    parse_checks,
    segments,
    sources,
    subjects,
    trials,
):
    _trial_subjects = f"(SELECT DISTINCT {ihds.sql_identifier(SUBJECT_KEY)} FROM {trials})"
    _nonempty_bal_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE n_samples_balance > 0)"
    _acc_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE has_accelerometer)"
    _br_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE n_breathing_files > 0)"
    _seg_trials = f"(SELECT {ihds.sql_identifier(KEY)} FROM {trials} WHERE has_segments)"
    _seg_dup_keys = con.sql(
        f"SELECT count(*) FROM (SELECT 1 FROM {segments} GROUP BY trial, segment_index HAVING count(*) > 1)"
    ).fetchall()[0][0]
    _bal_nonfinite = con.sql(
        f"""
        SELECT count(*) FROM {balance}
        WHERE trial IS NULL OR sample IS NULL OR timestamp_ms IS NULL
           OR load_cell_bottom_left IS NULL OR load_cell_bottom_right IS NULL
           OR load_cell_top_left IS NULL OR load_cell_top_right IS NULL
           OR total_load IS NULL OR virtual_x IS NULL OR virtual_y IS NULL
           OR NOT isfinite(timestamp_ms) OR NOT isfinite(total_load)
           OR NOT isfinite(virtual_x) OR NOT isfinite(virtual_y)
        """
    ).fetchall()[0][0]
    _br_nonfinite = con.sql(
        f"SELECT count(*) FROM {breathing} WHERE trial IS NULL OR sample IS NULL OR value IS NULL OR NOT isfinite(value)"
    ).fetchall()[0][0]

    data_checks = (
        parse_checks
        + [
            ihds.Check.equal("segments (trial, segment_index) is unique", 0, _seg_dup_keys),
            ihds.Check.equal("balance null or non-finite values", 0, _bal_nonfinite),
            ihds.Check.equal("breathing null or non-finite values", 0, _br_nonfinite),
        ]
        + ihds.check_column_names(con, subjects)
        + ihds.check_column_names(con, trials)
        + ihds.check_column_names(con, balance_files)
        + ihds.check_column_names(con, accelerometer_provenance)
        + ihds.check_column_names(con, segments)
        + ihds.check_column_names(con, marker_inventory)
        + ihds.check_column_names(con, balance)
        + ihds.check_column_names(con, markers)
        + ihds.check_column_names(con, accelerometers)
        + ihds.check_column_names(con, breathing)
        + ihds.check_column_names(con, sources)
        + ihds.check_keys(con, subjects, _trial_subjects, SUBJECT_KEY, label="subjects")
        + ihds.check_keys(con, _seg_trials, segments, KEY, label="segments")
        + ihds.check_keys(con, trials, marker_inventory, KEY, label="marker_inventory")
        + ihds.check_keys(con, trials, markers, KEY, label="markers")
        + ihds.check_keys(con, _nonempty_bal_trials, balance, KEY, label="balance")
        + ihds.check_keys(con, _acc_trials, accelerometers, KEY, label="accelerometers")
        + ihds.check_keys(con, _acc_trials, accelerometer_provenance, KEY, label="accelerometer_provenance")
        + ihds.check_keys(con, _br_trials, breathing, KEY, label="breathing")
        + ihds.check_signals(
            con,
            markers,
            key=KEY,
            time=TIME,
            sampling_rate=MOCAP_SAMPLING_RATE_HZ,
            start_time=0.0,
            tolerance=1e-9,
            allow_nulls=True,
            label="markers (200 Hz)",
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
    ACC_COLUMN_SPECS,
    ACC_PROVENANCE_COLUMN_SPECS,
    BALANCE_COLUMN_SPECS,
    BALANCE_FILES_COLUMN_SPECS,
    BREATHING_COLUMN_SPECS,
    COORDINATE_SYSTEM,
    DATASET,
    KEY,
    MARKER_COLUMN_SPECS,
    MARKER_INVENTORY_COLUMN_SPECS,
    MOCAP_SAMPLING_RATE_HZ,
    REFERENCES,
    SEGMENT_COLUMN_SPECS,
    SOURCES_COLUMN_SPECS,
    SUBJECT_COLUMN_SPECS,
    SUBJECT_KEY,
    TIME,
    TRIAL_COLUMN_SPECS,
    accelerometer_provenance,
    accelerometers,
    balance,
    balance_files,
    breathing,
    con,
    data_checks,
    inv,
    inventory_checks,
    marker_inventory,
    markers,
    out_dir,
    segments,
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
        "ihds_balance notebooks/jensenius26_integration.py",
        **REFERENCES,
    )

    _subj_cols = ihds.column_dictionary(con, subjects, SUBJECT_COLUMN_SPECS)
    _trial_cols = ihds.column_dictionary(con, trials, TRIAL_COLUMN_SPECS)
    _bf_cols = ihds.column_dictionary(con, balance_files, BALANCE_FILES_COLUMN_SPECS)
    _ap_cols = ihds.column_dictionary(con, accelerometer_provenance, ACC_PROVENANCE_COLUMN_SPECS)
    _seg_cols = ihds.column_dictionary(con, segments, SEGMENT_COLUMN_SPECS)
    _mi_cols = ihds.column_dictionary(con, marker_inventory, MARKER_INVENTORY_COLUMN_SPECS)
    _bal_cols = ihds.column_dictionary(con, balance, BALANCE_COLUMN_SPECS)
    _m_cols = ihds.column_dictionary(con, markers, MARKER_COLUMN_SPECS)
    _acc_cols = ihds.column_dictionary(con, accelerometers, ACC_COLUMN_SPECS)
    _br_cols = ihds.column_dictionary(con, breathing, BREATHING_COLUMN_SPECS)
    _src_cols = ihds.column_dictionary(con, sources, SOURCES_COLUMN_SPECS)

    modifications = [
        {
            "kind": "modality_table_split",
            "description": (
                "Extracted all four physiological/biomechanical time-series modalities from HpSp.zip "
                "into separate Parquet tables without resampling: markers.parquet (200 Hz Qualisys), "
                "balance.parquet (~54 Hz irregular Wii Balance Board, 79 clock-verified sessions), "
                "accelerometers.parquet (Delsys Trigno), and breathing.parquet (~10 Hz SweetZpot FLOW), "
                "plus balance_files.parquet (all 86 WBB files), accelerometer_provenance.parquet (509 "
                "sensor-session provenance rows), and marker_inventory.parquet (1,892 sentinel QC rows)."
            ),
        },
        {
            "kind": "clock_verified_session_pairing_and_s32_conflict",
            "description": (
                "Paired Wii Balance Board files to Qualisys sessions by recording clock "
                "(balance_clock_skew_s = (save_time - duration) - mocap_recorded_at in [0, 120] s; "
                "inter-computer wall-clock skew used strictly for file pairing—relative balance time is already aligned to mocap time to ~0.2 s) "
                "rather than rank order. For S32, the second WBB recording aligns at +65.5 s with "
                "S32_speakers_01 rather than S32_headphones_01 (~9 min later) and is therefore paired to "
                "S32_speakers_01; S32_headphones_01, S13_speakers_01, S30_headphones_01, and S30_speakers_01 "
                "are left unpaired (balance_file = NULL) while the 4 unpaired unusable fragments (S13_2, "
                "S30_1, S30_2, S32_1) are inventoried in balance_files.parquet. S32's 13 segments "
                "(upstream stimulus_order.tsv label 'S32 headphones0001') are mapped to clock-verified "
                "S32_speakers_01 with segments.association_conflict = true and verbatim source_group/playback preserved."
            ),
        },
        {
            "kind": "typo_normalization",
            "table": "subjects",
            "description": (
                "Normalized upstream typos 'heaphones' and 'heapdphones' in subjects.hp_sp_first to "
                "'headphones' while preserving verbatim strings in subjects.hp_sp_first_source."
            ),
        },
        {
            "kind": "column_renaming",
            "description": "Normalized all Qualisys, Wii Balance Board, and Delsys Trigno headers to unit-free lowercase snake_case.",
        },
        {
            "kind": "source_sentinels_and_omitted_folders",
            "description": (
                "Qualisys (0.0, 0.0, 0.0) missing-marker triplets and Wii Balance Board total_load = 0 "
                "off-board samples are preserved unchanged and documented. Omitted non-sway folders "
                "room_sound/ (1 Hz derived acoustic series), sound_data/, study_documents/, and code/ "
                "remain inside HpSp.zip (all 535 SHA256SUMS.txt members verified)."
            ),
        },
        {
            "kind": "excluded_files",
            "description": "Excluded Zenodo license and unpacked checksum manifest from data tables.",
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
                con, trials, _sd / "trials.parquet", order_by=[SUBJECT_KEY, "playback", "take"], metadata=_metadata
            ),
            "balance_files": ihds.write_parquet(
                con, balance_files, _sd / "balance_files.parquet", order_by=["balance_file"], metadata=_metadata
            ),
            "accelerometer_provenance": ihds.write_parquet(
                con, accelerometer_provenance, _sd / "accelerometer_provenance.parquet", order_by=[KEY, "sensor"], metadata=_metadata
            ),
            "segments": ihds.write_parquet(
                con, segments, _sd / "segments.parquet", order_by=[KEY, "segment_index"], metadata=_metadata
            ),
            "marker_inventory": ihds.write_parquet(
                con, marker_inventory, _sd / "marker_inventory.parquet", order_by=[KEY, "marker"], metadata=_metadata
            ),
            "balance": ihds.write_parquet(
                con, balance, _sd / "balance.parquet", order_by=[KEY, "sample"], metadata=_metadata
            ),
            "markers": ihds.write_parquet(
                con, markers, _sd / "markers.parquet", order_by=[KEY, "frame"], metadata=_metadata
            ),
            "accelerometers": ihds.write_parquet(
                con, accelerometers, _sd / "accelerometers.parquet", order_by=[KEY, TIME], metadata=_metadata
            ),
            "breathing": ihds.write_parquet(
                con, breathing, _sd / "breathing.parquet", order_by=[KEY, "breathing_file", "sample"], metadata=_metadata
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
            producer="ihds_balance notebooks/jensenius26_integration.py",
            coordinate_system=COORDINATE_SYSTEM,
            modifications=modifications,
            resource_meta={
                "subjects": {
                    "description": "Participant demographics, head-marker stature, normalized hp_sp_first, and upstream paper inclusion flags (42 participants, S01..S42).",
                    "primary_key": [SUBJECT_KEY],
                    "columns": _subj_cols,
                },
                "trials": {
                    "description": "Session index (86 standstill sessions across headphones and speakers) with analysis windows, clock-verified balance pairing, and QC flags.",
                    "primary_key": [KEY],
                    "foreign_keys": [{"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]}],
                    "columns": _trial_cols,
                },
                "balance_files": {
                    "description": "Complete 86-file inventory of HpSp/balance_data/*.txt with clock-pairing status, start offsets, and upstream quality metrics.",
                    "primary_key": ["balance_file"],
                    "foreign_keys": [
                        {"columns": [SUBJECT_KEY], "ref_table": "subjects", "ref_columns": [SUBJECT_KEY]},
                        {"columns": ["paired_trial"], "ref_table": "trials", "ref_columns": [KEY], "allow_nulls": True},
                    ],
                    "columns": _bf_cols,
                },
                "accelerometer_provenance": {
                    "description": "Per-session, per-sensor Delsys Trigno provenance from metadata/accelerometer_provenance.tsv (509 rows across 85 sessions).",
                    "primary_key": [KEY, "sensor"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _ap_cols,
                },
                "segments": {
                    "description": "Protocol silence and music/metronome stimulus windows (1,040 rows across 80 sessions; S32 upstream label conflict flagged via association_conflict).",
                    "primary_key": [KEY, "segment_index"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _seg_cols,
                },
                "marker_inventory": {
                    "description": "Per-session, per-marker Qualisys (0, 0, 0) missing-marker sentinel counts and fractions (86 x 22 = 1,892 rows).",
                    "primary_key": [KEY, "marker"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _mi_cols,
                },
                "balance": {
                    "description": "Clock-verified Wii Balance Board corner load cells, total load, and OSCulator virtual_x/virtual_y (~54 Hz irregular, 79 paired non-empty sessions).",
                    "primary_key": [KEY, "sample"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _bal_cols,
                },
                "markers": {
                    "description": f"Qualisys 3D optical motion capture (22 markers in mm; (0,0,0) = missing-marker sentinel) at {MOCAP_SAMPLING_RATE_HZ} Hz across all 86 sessions.",
                    "primary_key": [KEY, "frame"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "sampling_rate_hz": MOCAP_SAMPLING_RATE_HZ,
                    "columns": _m_cols,
                },
                "accelerometers": {
                    "description": "Delsys Trigno body-worn 3-axis accelerometer channels (g; resampled/filtered/calibrated upstream) across 85 sessions.",
                    "primary_key": [KEY, TIME],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _acc_cols,
                },
                "breathing": {
                    "description": "SweetZpot FLOW elastic chest-belt respiration signal (~10 Hz, arbitrary units) across 90 non-empty files.",
                    "primary_key": [KEY, "breathing_file", "sample"],
                    "foreign_keys": [{"columns": [KEY], "ref_table": "trials", "ref_columns": [KEY]}],
                    "columns": _br_cols,
                },
                "sources": {
                    "description": "Inventory of the 3 integrated HpSp Zenodo deposit files (HpSp.zip, README.md, CITATION.cff) with byte size and SHA-256 digest.",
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
        -- Mean sacrum (BL) horizontal sway SD (mm) by playback condition,
        -- applying qc_recommended_include, declared qc_window_start_s..qc_window_end_s,
        -- excluding Qualisys (0, 0, 0) missing-marker sentinels, and restricted to filter_35 cohort.
        WITH cohort AS (
            SELECT playback,
                   count(*) AS total_cohort_sessions,
                   sum(CASE WHEN qc_recommended_include THEN 1 ELSE 0 END) AS qc_included_sessions
            FROM trials
            WHERE filter_35_headphones_or_speakers
            GROUP BY playback
        ),
        qc_bl AS (
            SELECT mk.trial,
                   tr.playback,
                   count(*) AS qc_samples,
                   stddev_samp(mk.bl_x) AS sd_x,
                   stddev_samp(mk.bl_y) AS sd_y
            FROM markers AS mk
            JOIN trials AS tr USING (trial)
            WHERE tr.filter_35_headphones_or_speakers
              AND tr.qc_recommended_include
              AND NOT (mk.bl_x = 0 AND mk.bl_y = 0 AND mk.bl_z = 0)
              AND (tr.qc_window_start_s IS NULL OR mk.time >= tr.qc_window_start_s)
              AND (tr.qc_window_end_s IS NULL OR mk.time <= tr.qc_window_end_s)
            GROUP BY mk.trial, tr.playback
        )
        SELECT c.playback,
               c.total_cohort_sessions,
               count(q.trial) AS qc_sessions_analyzed,
               sum(q.qc_samples) AS qc_samples,
               round(avg(q.sd_x), 2) AS mean_bl_sd_x_mm,
               round(avg(q.sd_y), 2) AS mean_bl_sd_y_mm
        FROM cohort AS c
        LEFT JOIN qc_bl AS q USING (playback)
        GROUP BY c.playback, c.total_cohort_sessions
        ORDER BY c.playback
        """,
        engine=query_con,
    )
    return


@app.cell
def _(query_con):
    _df_cop = mo.sql(
        """
        -- Median Wii Balance Board COP SD (mm) using HpSp README §7.4 formula,
        -- masking off-board samples (total_load <= 0.3), applying qc_recommended_include,
        -- and filtering relative balance time (already aligned to mocap time to ~0.2 s; D-2)
        -- inside [qc_window_start_s, qc_window_end_s].
        WITH t0 AS (
            SELECT trial, min(timestamp_ms) AS start_ms FROM balance GROUP BY trial
        ),
        loaded_bal AS (
            SELECT bal.trial,
                   tr.playback,
                   tr.qc_window_start_s,
                   tr.qc_window_end_s,
                   ((bal.timestamp_ms - t0.start_ms) / 1000.0) AS bal_t_s,
                   433.0 * (bal.virtual_x - 0.5) / bal.total_load AS cop_x_mm,
                   228.0 * (bal.virtual_y - 0.5) / bal.total_load AS cop_y_mm
            FROM balance AS bal
            JOIN t0 USING (trial)
            JOIN trials AS tr USING (trial)
            WHERE tr.balance_usable
              AND tr.filter_35_headphones_or_speakers
              AND tr.qc_recommended_include
              AND bal.total_load > 0.3
        ),
        denom AS (
            SELECT playback,
                   count(DISTINCT trial) AS usable_sessions_total,
                   count(DISTINCT CASE WHEN qc_window_start_s IS NULL OR qc_window_end_s IS NULL THEN trial END) AS missing_alignment_sessions,
                   count(*) AS loaded_samples_total,
                   sum(CASE WHEN qc_window_start_s IS NULL OR qc_window_end_s IS NULL THEN 1 ELSE 0 END) AS missing_alignment_samples,
                   sum(CASE WHEN qc_window_start_s IS NOT NULL AND qc_window_end_s IS NOT NULL AND bal_t_s BETWEEN qc_window_start_s AND qc_window_end_s THEN 1 ELSE 0 END) AS in_window_samples
            FROM loaded_bal
            GROUP BY playback
        ),
        per_trial AS (
            SELECT trial,
                   playback,
                   stddev_samp(cop_x_mm) AS sd_cop_x_mm,
                   stddev_samp(cop_y_mm) AS sd_cop_y_mm
            FROM loaded_bal
            WHERE qc_window_start_s IS NOT NULL
              AND qc_window_end_s IS NOT NULL
              AND bal_t_s BETWEEN qc_window_start_s AND qc_window_end_s
            GROUP BY trial, playback
        )
        SELECT d.playback,
               d.usable_sessions_total,
               count(p.trial) AS aligned_sessions_analyzed,
               d.missing_alignment_sessions,
               d.loaded_samples_total,
               d.in_window_samples,
               d.missing_alignment_samples,
               round(median(p.sd_cop_x_mm), 2) AS median_cop_x_sd_mm,
               round(median(p.sd_cop_y_mm), 2) AS median_cop_y_sd_mm
        FROM denom AS d
        LEFT JOIN per_trial AS p USING (playback)
        GROUP BY d.playback, d.usable_sessions_total, d.missing_alignment_sessions,
                 d.loaded_samples_total, d.in_window_samples, d.missing_alignment_samples
        ORDER BY d.playback
        """,
        engine=query_con,
    )
    return


@app.cell(hide_code=True)
def _(data_checks, inventory_checks, release_checks, written):
    _all = inventory_checks + data_checks + [c for w in written.values() for c in w.checks] + release_checks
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
