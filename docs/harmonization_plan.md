# Harmonization Plan & Pre-Zenodo Readiness Audit (`ihds_balance`)

*Status: **v5 — Implemented in Harmonized Release v1.1.0 (`10.5281/zenodo.25021565`, schema `1.2`, 2026-12-09) and Toolkit v0.2.0** · Design specification for the 17-dataset harmonized build (`X=ML (+right), Y=AP (+anterior), Z=V (+up)` RHS; $f_s \ge 20\text{ Hz}$ uniform clock; $T \ge 20\text{ s}$). For the exact shipped `v1.1.0` column schema, see `metadata.json` in the published harmonized release:*
- *Shipped in `v1.1.0` (`10.5281/zenodo.25021565`, 5,313 records: 5,265 trials + 48 epochs; 5,295 `pool_include`; 747 subject rows / 745 with retained records / 736 deduplicated unique participants):* physical-time common-support multimodal alignment (eliminating sub-sample offset on `mangalam25` and omitting unaligned cross-modal pairs when overlap fails `min_duration_s`), generic FFT COP–CoM clock-lag guard (`cop_com_lag_s` published on `records.parquet`; 6 upstream shifted-CoM `mangalam25` trials excluded from CoM; unsynchronized `engel25` retains Kinect CoM features while using Caron 1997 for COP-aligned COGv), manifest+map upstream cutoff resolution (avoiding double-filtering `engel25` 7.94 Hz and `mangalam25` 6 Hz CoM), `NULL` raw COP means (`raw_cop_centered_upstream=True`) for upstream-centered `boari21`, explicit `"unknown"` clinical group for unannotated cohorts (`cherian26`), `"vr_moving"` vision label for `streepey21` translating VR (`111` records), `lions16` 10 early-stopped search trials excluded (`134` retained), `wang20` `quiet_baseline_Q1` / `quiet_post_perturbation_Q2` conditions, per-modality axis/polarity confidence fields on `records.parquet`, and `has_retained_records` + `subject_pool_include` on `subjects.parquet`.
- *Historical `v1.0.0` (`10.5281/zenodo.24983199`, 2026-12-08, schema `1.1`, 5,323 records):* superseded by `v1.1.0`; the `v0.2.0` toolkit remains backward-compatible with `v1.0.0` archives if explicitly loaded.
- *Planned / not yet materialized:* standalone `native_nyquist_hz` / `effective_bandwidth_hz` columns and a separate native-rate feature table alongside the 100 Hz feature table.*

---

## 1. Core Architecture & Harmonized Scope (**17 / 26** Datasets)

### 1.1 Reproducible, parameterized toolkit principle
All signal-processing, axis-rotation, force-polarity, COP-derivation, COGv-estimation, resampling, and feature-calculation algorithms live as pure, documented, parameterized functions inside `src/ihds_balance/`. External researchers can re-run the exact same pipeline on the published integrated Zenodo datasets with custom parameters (filter family, cutoff, target sampling rate, window length, COGv assumptions) to produce their own harmonized variant reproducibly.

### 1.2 Separation of immutable source facts vs. interpretive harmonization mappings
To prevent unnecessary Zenodo `v2` churn across the 26 integrated records:
- **Integrated `metadata.json` manifests (published on Zenodo)** store **immutable source facts only**: native reference `frames{}`, per-column `frame`, `source_axis`, `source_positive_direction`, `force_polarity` (`on_participant` vs. `on_plate`), resource-level `time_base` (`uniform` | `nominal` | `irregular`), `upstream_filter`, `processing_level_by_modality`, `eligible_scope`, and raw sensor-geometry/derivation parameters.
- **`catalog/harmonization_map.json` (versioned with the toolkit)** stores **interpretive harmonization mappings**: per-modality rotations into the canonical harmonized RHS frame, per-participant overrides (e.g., `aprigio21` `S0037` inverted AP, `engel25` ~7.5° Kinect camera pitch), axis-verification confidence (`verified` | `inferred` | `unverified`), and derived-COP policies. Upgrading an axis from `inferred`/`unverified` to `verified` updates `catalog/harmonization_map.json` without mutating or re-versioning the 26 Zenodo integrated files.

### 1.3 Harmonization eligibility criteria & dataset partition
To guarantee signal-processing validity (10 Hz LPF + 100 Hz resampling + Caron COGv) and clinical balance comparability, harmonized datasets must satisfy **all** of:
1. **Calibrated physical COP, whole-body 3D CoM, or calibrated GRF** modality;
2. **Uniform hardware clock** (`time_base = "uniform"`, excluding irregular arrival-timestamp clocks);
3. **Minimum sampling rate $f_s \ge 20\text{ Hz}$** (ensuring Nyquist $\ge 10\text{ Hz}$);
4. **Minimum standing duration $T \ge 20\text{ s}$** (relaxed from 30 s specifically to retain the clinical older-faller and Parkinsonian WBB cohorts `audiffren16` and `bargiotas21`; every record also carries `duration_s` so users can filter `duration_s >= 30.0` cleanly).

This yields **17 uniform-clock harmonized datasets** and **9 integrated-only datasets** (all 26 still receive Phase H1 polish and independent Option-2 Zenodo integrated records):

| Modality in Harmonized Release | Count | Included Harmonized Datasets (17 total) |
|---|---:|---|
| **COP (`cop_ml`, `cop_ap`, `mm`)** | **15** | **13 native** (`santos16`, `santos17`, `boari21`, `streepey21`, `aprigio21`, `laboissiere16`, `lions16`, `mangalam25`, `leeuwis26`, `engel25`, `funato16` [1D AP], `audiffren16` [20–25 s], `bargiotas21` [20–25 s]) **+ 2 force/moment-derived** (`wang20` [11 valid trials, `corr(AP, sacr) = 0.911–0.974`], `hagio19` [82 recommended trials, nominal Kistler 9281B `a=120, b=200, az0=-63 mm`]) |
| **Whole-Body 3D CoM (`com_ml`, `com_ap`, `com_v`, `mm`)** | **5** | `santos17` (568/588 valid with CoG), `engel25` (308/330; ~7.5° Kinect pitch; ~−0.31 s unsynchronized lag vs COP published in `cop_com_lag_s`), `mangalam25` (378/384 valid CoM; 6 upstream clock-shifted trials excluded via `qc_com_valid=False`), `cherian26` (48 mCTSIB epochs; primary Qualisys tracker), `lau26` (22 trials; horizontal axes `inferred`) |
| **COGv (`cogv_ml`, `cogv_ap`, `mm`)** | **17** | Horizontal `(com_ml, com_ap)` where kinematic CoM is measured (`cogv_method = 'kinematic_com_projection'`), and **Caron (1997)** (`BMClab/BMC/functions/cogve.py`) estimated from COP (`cogv_method = 'caron_1997'`), gated by biomechanical inverted-pendulum applicability (`cogv_method = 'not_applicable_nonrigid_surface'` for moving platform `lions16` `MOBILE`, rotational floor `funato16`, wobble board `mangalam25`, or unknown surfaces) |
| **Calibrated GRF (`grf_ml`, `grf_ap`, `grf_v`, `N`)** | **7** | **5 full 3D** (`santos16`, `santos17` [R+L sum], `leeuwis26`, `wang20` [note `W20-3`: `-12` to `-18 N` ML shear offset — demeaned/flagged], `hagio19` [exact 8-ch sum]) **+ 2 vertical-only** (`boari21` `grf_v`, `streepey21` `grf_v`). *(Excluded: `mangalam25` uncalibrated non-uniform GRF gain & `moment == force`; `lions16` `weight` in kg pending calibration.)* |

**9 Integrated-Only Datasets (published as independent Option-2 Zenodo integrated records, excluded from harmonization):**
- **Below minimum $f_s$ / $T$ standards or outside bipedal quiet-standing scope:** `fukuchi26` (10 Hz, 9.9 s — below both 20 Hz and 20 s minimums), `copeland26` (single-leg stance time-to-failure survival protocol outside bipedal quiet-standing scope; median 2.7 s, with only 6 right-censored attempts from 3 participants reaching the 20.0–20.8 s sustained-protocol cap), `maudsleybarton23` (3-joint trunk/hip centroid CoM proxy rather than whole-body CoM, nominal 30 Hz / 20 s).
- **Irregular hardware clocks:** `wang26` (~19.2 Hz bursty arrival timestamps, 3,325 zero-dt pairs), `jensenius26` (irregular WBB timestamps with 361,723 zero-load rows, 122,963 zero-dt pairs, 83 backward steps, max 65 s gap).
- **Non-COP/CoM/GRF modalities:** `priplata03` (right-shoulder marker), `kerkman18` (uncalibrated 8-ch Kistler voltages), `oreilly25` (1D balance-board tilt angle), `oslo_standstill26` (head marker & head accelerometer).
- **Excluded auxiliary modalities across all 26:** Joint angles (only 4 datasets with incompatible 3D/2D conventions), sEMG, pressure grids, eye-tracking, respiration, accelerometers, platform inclination, and raw marker trajectories remain in the per-dataset integrated Zenodo releases.

---

## 2. Coordinate Systems & Force Polarity (Both Right-Handed!)

### 2.1 Adopted Dual Right-Handed Convention (`X = ML, Y = AP, Z = V`, RHS)
Both the **technical `(X, Y, Z)`** frame and the **anatomical `(ML, AP, V)`** column ordering are **identically right-handed** ($\hat{x} \times \hat{y} = \hat{z} \iff \text{right} \times \text{anterior} = \text{up}$, with **zero sign inversion** between technical `Z` and anatomical `V`!):

- **`x` ↔ `ml` (mediolateral):** **`+right`** (participant's right)
- **`y` ↔ `ap` (anteroposterior):** **`+anterior`** (forward)
- **`z` ↔ `v` (vertical):** **`+up`** (upward)

**User-facing harmonized columns:**
- `cop_ml`, `cop_ap` (`mm`, demeaned per record during pre-processing — preserving `raw_cop_mean_ml_mm`, `raw_cop_mean_ap_mm` in `records.parquet` when `raw_cop_centered_upstream = False`)
- `cogv_ml`, `cogv_ap` (`mm`, demeaned)
- `com_ml`, `com_ap`, `com_v` (`mm`, demeaned per record during pre-processing)
- `grf_ml`, `grf_ap`, `grf_v` (`N`, **reaction force acting on the participant**, so vertical support reaction `grf_v > 0` ≈ body weight; horizontal `grf_ml`/`grf_ap` demeaned to remove static shear offsets such as `wang20` `W20-3`, preserving raw means in `records.parquet`)

### 2.2 Three Independent Transformations in `src/ihds_balance/signal_processing.py`
1. **Proper 3D rotation (`rotate_axes`):** General $3\times 3$ proper rotation $R \in SO(3)$ ($\det R = +1$) supporting arbitrary rotation matrices (e.g., `engel25` ~7.5° Kinect pitch), signed axis permutations, and named right-handed presets:
   - `ml_ap_v_rhs` *(default harmonized frame)*: `X = +right (ML), Y = +anterior (AP), Z = +up (V)` (matching `mangalam25`, `cherian26`, `fukuchi26`)
   - `ap_ml_down_rhs`: `X = +anterior (AP), Y = +right (ML), Z = +down (-V)` (AMTI / `santos16`)
   - `ap_left_up_rhs`: `X = +anterior (AP), Y = +left (-ML), Z = +up (V)` (ISO 8855 / `leeuwis26` / `copeland26` lab)
   - `isb_y_up_rhs`: `X = +anterior (AP), Y = +up (V), Z = +right (ML)` (Wu & Cavanagh 1995 / ISB / `santos17`)
   - `kinect_camera_rhs`: `X = +right (ML), Y = +up (V), Z = +posterior (-AP)` (Kinect v2 / `engel25` Kinect)
2. **Origin translation:** Applied to positions (COP, CoM) when transforming plate-local coordinates to lab coordinates, **never** to force vectors.
3. **Action-to-reaction force polarity (`force_polarity`):** Independent sign flip (`× -1` when source records `on_plate` action force, e.g., `santos16`, `leeuwis26`, and `copeland26` [mislabeled manifest fixed in H1!]; `× +1` when source records `on_participant` reaction force, e.g., `santos17`, `boari21`, `streepey21`, `wang20`). Every GRF adapter asserts `median(grf_v) > 0` (~body weight) and, where kinematics exist, positive correlation between horizontal reaction force and $m\,a_{\text{CoM}}$.

---

## 3. Signal Pre-Processing, Filtering, Resampling & COGv

All algorithms live in `src/ihds_balance/signal_processing.py` and are parameterized via `HarmonizationConfig`:

### 3.1 Demeaning
- Demean every COP, CoM, COGv, and horizontal GRF (`grf_ml`, `grf_ap`) channel per record prior to filtering/resampling (storing raw means in `records.parquet` where physically meaningful, and setting raw means to `NULL` for upstream mean-removed `boari21`). Vertical `grf_v` retains its physical body-weight mean (`> 0 N`; demeaned only inside `resample_poly` padding and restored).

### 3.2 Zero-phase 10 Hz low-pass filtering (`cutoff_hz = 10.0`, configurable)
- **Filter families:** Both **4th-order zero-phase Butterworth** (default) and **2nd-order zero-phase critically damped** (selectable via `filter_type="critically_damped"`, per Robertson & Dowling 2003 / `BMC/functions/critic_damp.py`) are shipped in the toolkit.
- **Unified prewarped `-3 dB` digital cutoff:** Apply the multi-pass cutoff correction factor $C$ in prewarped digital frequency:
  $$f_{\text{design}} = \frac{f_s}{\pi}\arctan\!\left(C \tan\frac{\pi f_c}{f_s}\right).$$
  Note: critically damped filtering is **not** zero-overshoot near Nyquist (~6.0–6.8% step overshoot at 25–30 Hz); documented accurately in docstrings.
- **Skip & Nyquist safety rules:**
  1. **Skip filtering when already low-pass filtered at $\le 10\text{ Hz}$ upstream** (`refilter_policy = "skip_if_upstream_le_target"` default — skips `santos16`, `santos17`, `boari21`, `laboissiere16` [10 Hz], `engel25` [7.94 Hz Gaussian], and `mangalam25` CoM [6 Hz], preventing the `-2.77%` double-filtering speed drop on `santos16`!).
  2. **Apply LPF only if $f_s \ge 2.2 \cdot f_{\text{design}}$** (prevents numerical degeneracy near Nyquist on 25–30 Hz critically damped; falls back cleanly or flags).
  3. Record sampling and filter provenance (`native_fs_hz`, `cop_lpf_status`, `com_lpf_status`, `grf_lpf_status` in `records.parquet`).

### 3.3 Polyphase resampling to `100 Hz` (`target_fs = 100.0`, configurable)
- Follow BMClab's GEDS pipeline ([`mc20.pdf`](https://github.com/BMClab/datasets/blob/master/GEDS/mc20.pdf)): **skip resampling when `native_fs == 100 Hz`** (`santos16`, `santos17`, `boari21`, `laboissiere16`, `wang20`, `mangalam25` CoM); otherwise resample via `scipy.signal.resample_poly` using exact rational `Fraction(target_fs).limit_denominator() / Fraction(native_fs).limit_denominator()` and `padtype="line"` / `"mean"`.
- Record `is_upsampled` (`True` for `audiffren16`/`bargiotas21` 25 Hz, `cherian26` 30 Hz, `lions16`/`engel25` 50 Hz) and preserve exact physical-time common-support multimodal alignment in `v0.2.0+` (`mangalam25` COP `t0=0.001 s` vs. CoM `t0=0.01 s`, with post-crop demeaning). Standardized 100 Hz features reproduce `santos16` `BDSinfoCOP.txt` `COPvelo` using `path_length / (N / fs)` to `< 1e-12`; a separate native-rate feature table for non-100 Hz datasets remains a planned future addition.

### 3.4 Caron (1997) COGv estimation (`BMClab/BMC/functions/cogve.py`)
- Pure public-API implementation (replacing private `scipy.signal._arraytools.odd_ext` with public odd-extension padding of `min(int(round(fs)), N - 1)` samples, $h_{\text{cog}} = 0.521 H$, $g = 9.8\ \text{m/s}^2$ default, AP $c = 0.0533$, ML $c = 0.0572$ per Brenière 1996).
- Record `cogv_height_used_m`, `cogv_height_source` (`measured` | `assumed_default_1.70m` | `not_applicable`, never overwriting missing measured `height_m`), and `cogv_method` (`kinematic_com_projection` | `caron_1997` | `not_applicable_nonrigid_surface` | `not_applicable`).

### 3.5 Rounding, Record Grain, Privacy & Overlap Deduplication
- **Rounding:** Decimal-arithmetic unit conversion + rounding before `float64` Parquet v1 + ZSTD storage (`0.001 mm` for `cop_*`/`cogv_*`, `0.01 mm` for `com_*`, `0.001 N` for `grf_*`). Features are computed before published rounding.
- **Record grain & namespacing:** `<dataset>__<record_id>` (prevents the 168 literal trial-ID collisions between `audiffren16` and `bargiotas21`), supporting trial grain (16 datasets) and epoch grain (`cherian26`, 48 epochs). Clip to `[qc_window_start_s, qc_window_end_s]` when present (`aprigio21`) and filter records with valid duration $\ge 20\text{ s}$ (flagging `duration_s >= 30.0`).
- **Privacy & Deduplication (`PRIV-02` + `participant_overlap.json`):** Build public harmonized outputs **exclusively from Option-A minimized public integrated exports** (sanitizing Parquet columns, `metadata.json` prose/modifications, READMEs, and policy rationales). Expose `overlap_group_id`, `duplicate_of`, and `pool_include` covering both cross-dataset overlaps (`audiffren16` ↔ `bargiotas21`, 9 subjects / 18 trials) and within-dataset duplicates (`santos16` `BDS00973/74`, `hagio19` `S01_QSt_T02/03`), plus unassessed BMClab/Oslo cohort-overlap caveats.

---

## 4. Phase H1 — Pre-Zenodo Integrated-Layer Polish (`H-1′`–`H-9`, All 26 Releases)

All 9 items below execute across **all 26 integrated releases** *before* freezing Zenodo `v1`:

| ID | Pre-Zenodo Requirement | Scope |
|---|---|---|
| **H-1′** | Populate immutable **source-fact** coordinate & force semantics in `metadata.json`: `frames{}` block, per-column `frame`, `source_axis`, `source_positive_direction`, `force_polarity` (`on_participant` / `on_plate`), and consistent vertical axis naming (`v`). **Fix `copeland26` mislabeled `force_polarity`** (`on_plate`, not `applied_to_subject`). | All 26 releases |
| **H-2′** | Define explicit **modality-level QC** (`qc_<modality>_valid`) alongside uniform trial-level `qc_recommended_include` + **enumerated `qc_reasons` registry** (`catalog/qc_reasons.json`). | All 26 releases (13 adding `qc_*` + standardization) |
| **H-3′** | Standardize top-level `coordinate_system` (`convention`, `frames`, `axes`, `origin`, `notes`) across **all** multi-frame datasets (`copeland26`, `engel25`, `jensenius26`, `wang20`, `fukuchi26`, etc.). | Multi-frame releases + `wang20`, `fukuchi26` |
| **H-4** | Add explicit UCUM `unit: "1"` (integer sensor index) on `fukuchi26` `pressure.{x,y}` & `standing_maps.{x,y}` (with physical `8.469 mm` pitch documented in metadata). | `fukuchi26` |
| **H-5′** | Rename physical/anthropometric unit-suffixed columns (`jensenius26.head_height_mm`, `oslo_standstill26.{height_cm, head_height_mm}`, `mangalam25.{pointer_x_px, pointer_y_px}`) to unit-free `snake_case`, AND explicitly amend the naming convention in `docs/technical_choices.md` to permit unit suffixes on QC/window/rate diagnostic metadata columns (`*_s`, `*_ms`, `*_hz`, `heel_rise_ap_shift_mm`, `z_sum_mean_v`). | 3 notebooks + `docs/technical_choices.md` |
| **H-6′** | Record full derivation & calibration metadata in `metadata.json`: `hagio19` Kistler 9281B nominal geometry + polarity status, `wang20` COP formula + **`W20-3` ML shear offset (`-12` to `-18 N`)**, `copeland26` plate corners/centers + 0.24° alignment precision caveat, `jensenius26` WBB scale uncertainty, and fix the `mangalam25` catalog typo (`p10_WBNT_02` → `p22_NBNT_01`). | `hagio19`, `wang20`, `copeland26`, `jensenius26`, `catalog/datasets.json` |
| **H-7** | Add resource-level **`time_base`** (`uniform` | `nominal` | `irregular`) and machine-readable **`upstream_filter`** (`{applied, type, order, cutoff_hz, zero_phase}`), plus manifest `schema_version` and pinned `processing_level_by_modality` / `eligible_scope`. | All 26 releases |
| **H-8** | Create **`catalog/harmonization_map.json`** (interpretive mappings outside the 26 Zenodo records) and extend `validate_release()` with semantic validation profiles (**integration**, **public-export**, **harmonization**). | Toolkit + catalog |
| **H-9** | Full-corpus verification across **all 26 releases** (comparing projected old/new schemas and keyed values, not just multiset fingerprints), distinguishing private-integration vs. public-export provenance, and reconciling `docs/technical_choices.md` open-question status. | All 26 releases + docs |

---

## 5. Execution Sequence (Zero Zenodo v2 Surprises)

| Phase | Required Outcome |
|---|---|
| **Phase H1** | Execute integrated-layer polish (`H-1′`–`H-9`) across all 26 releases, extend `validate_release()`, create `catalog/qc_reasons.json` & `catalog/harmonization_map.json`, rebuild affected integrated releases cleanly, and verify raw-value preservation across all 26 releases. |
| **Phase Z1a (Local Only)** | Implement the Option-A public exporter (`catalog/public_privacy_policy.json`) with **full-artifact privacy scanning** (Parquet columns + `metadata.json` prose/modifications + generated READMEs + public policy text) and generate local public-export candidates for all 26 datasets. |
| **Phase H2 (Full 17-Dataset Dry Run)** | Implement `signal_processing.py`, `features.py`, and `harmonization.py` and **run all 17 dataset adapters locally against the Option-A public-export candidates** (verifying every coordinate transform, force polarity, filter skip/prewarp, 100 Hz resampling, Caron COGv, `santos16` `COPvelo` parity, and COP↔CoM cross-checks). Fix any remaining integrated-layer gap *before* minting DOIs. |
| **Phase Z1b (Sandbox → Production Zenodo v1)** | Run published `sandbox.zenodo.org` verification (`Release.http(...)`, DuckDB/Polars range reads), then publish the 26 integrated Zenodo records + Catalog/Index `v1`. |
| **Phase H3 (Harmonized Zenodo Release)** | Reproduce harmonization cleanly from the pinned published integrated Zenodo version DOIs, audit cross-dataset distributions & overlap deduplication, and publish `IHDS Balance — Harmonized`. |
