# `ihds_balance` Toolkit Roadmap & API Specification

*Status: **Implemented & Verified (2026-12-09)** · Builds on the published 28-record Zenodo release (`v1.0.0` / `v1.1.0`, [ihds-balance community](https://zenodo.org/communities/ihds-balance); Harmonized `v1.1.0` `10.5281/zenodo.25021565`).*

## 1. Design Goals & Principles

The `ihds_balance` Python toolkit serves two audiences:
1. **Data consumers & researchers** querying the published Zenodo releases (especially the 17-dataset Harmonized release `10.5281/zenodo.25021565` and the 26 integrated public datasets) without needing raw source folders or manual Zenodo API plumbing.
2. **Dataset maintainers** building, validating, privacy-exporting, harmonizing, and publishing releases (`integration.py`, `public_export.py`, `harmonization.py`, `zenodo_publish.py`, `cli.py`).

### Core API Principles
- **Flat analytical function namespace (no artificial sub-module hierarchy):** Every analytical function is directly importable from `ihds_balance.features` and re-exported from top-level `ihds_balance`.
- **Parameter-driven variants, not duplicated functions:** Where the literature defines variations of the same metric, expose a single canonical function with explicit algorithmic parameters (e.g., `fractal_dimension(..., method="prieto_pd" | "quijoux_ce" | "prieto_cc")`, `velocity_signal(..., method="savgol" | "central" | "forward", lpf_hz=None | 2.5)`, `stabilogram_diffusion(..., method="quijoux_log" | "yamamoto_linear" | "yamamoto_log")`).
- **Paper & contributor presets:** Provide explicit, documented presets via `compute_features(..., preset=...)` (`"core"`, `"prieto96"`, `"quijoux21"`, `"yamamoto15"`, `"nonlinear"`, `"all"`) plus a machine-readable `FEATURE_METADATA` catalog tagging units, `duration_sensitive`, `fs_sensitive`, `min_duration_s`, `log_recommended`, and primary citation.
- **Zero `pandas` in core toolkit:** Core uses NumPy, SciPy, Polars, DuckDB, PyArrow, and `readdata` (`float64` precision throughout). Plotting (`matplotlib`) is an optional `[plot]` extra.
- **100% backward compatibility:** Existing `compute_1d_sway_features`, `compute_planar_sway_features`, `compute_grf_features`, and `signal_processing.py` functions keep their exact signatures and numerical outputs.

---

## 2. Module Map (User-Facing Toolkit Layer)

| Module | Responsibility |
|---|---|
| `src/ihds_balance/__init__.py` | Clean top-level re-exports (`load_harmonized`, `load_dataset`, `list_datasets`, `to_frame`, `filter_records`, `attach_integrated_covariates`, `aggregate_by_subject`, `subject_group_split`, `leave_one_dataset_out`, `cite`, `export_bibtex`, `slice_signals`, `compute_windowed_features`, `compute_features`, all flat analytical functions, `FEATURE_METADATA`) |
| `src/ihds_balance/data.py` | Release-pinned Zenodo loader & local cache (`load_harmonized`, `load_dataset`, `list_datasets`, `to_frame`); verifies local directories against pinned `catalog/zenodo_releases.json["prod"]` digests, keys caches by immutable version record ID under `$XDG_CACHE_HOME/ihds_balance/zenodo/<record_id>/`, handles Zenodo's `< 256 KiB` Polars suffix-range quirk transparently via `readdata.open_resource()`, and maps exact `RHS_PRESETS` frames |
| `src/ihds_balance/query.py` | Cohort selection & filtering (`filter_records`, `add_age_group`, `add_health_status`, `attach_integrated_covariates`) with explicit missingness policies and coverage reports, pooling & overlap-purged LODO CV (`aggregate_by_subject`, `subject_group_split`, `leave_one_dataset_out`), and provenance-aware "Cite Both" BibTeX export (`cite`, `export_bibtex`) |
| `src/ihds_balance/confidence.py` | CINeMA/GRADE-inspired IPD dataset & cohort confidence assessment (`dataset_confidence_table`, `assess_cohort_confidence`, `CohortConfidenceReport`, `ContrastConsistencyReport`) inspired by Nikolakopoulou et al. (2020) and Julienne et al. (2024) |
| `src/ihds_balance/windowing.py` | Clock-validated, integer-sample duration cropping (`slice_signals`) with modality-aware re-demeaning (preserving `grf_v`, `com_v`, and optionally physical-zero horizontal GRF) and matched-duration / non-overlapping window feature aggregation (`compute_windowed_features`, with axial circular averaging for ellipse angles) |
| `src/ihds_balance/features.py` | Flat analytical functions with parameter-selected literature variants, paper/contributor presets (`compute_features`), paired within-subject sensory ratios (`romberg_quotient`, `surface_ratio`), anthropometric normalization (`anthropometric_normalize`), safe log-transform helper (`log_transform_features`), and `FEATURE_METADATA` |
| `src/ihds_balance/plotting.py` | Optional `matplotlib` visualizers (`plot_stabilogram`, `plot_sway_timeseries_psd`, `plot_sway_density`, `plot_sda`, `plot_cohort_forest`, `plot_normative_by_age`) |

---

## 3. Data Access, Caching & Frame Transforms (`data.py`)

### 3.1 Immutable Release Binding & Caching
```python
load_harmonized(
    source: str | Path = "auto",   # "auto" (checks local data/harmonized or ./ihds_harmonized vs pinned v1.1.0, else cache/Zenodo), "zenodo", or local dir
    *,
    cache_dir: Path | None = None, # defaults to $XDG_CACHE_HOME/ihds_balance/zenodo/25021565 (or ~/.cache/...)
    download: bool = False,        # True caches files atomically (.part + rename) verifying Zenodo MD5 + metadata.json SHA-256
    tables: Sequence[str] | None = None,
) -> HarmonizedDataset
```
- **Production-only by default:** Resolves exact pinned version record IDs (`25021565` for Harmonized v1.1.0; exact 26 per-dataset IDs in `catalog/zenodo_releases.json["prod"]`), never sandbox or unpinned concept DOIs.
- **Local identity check:** When `source="auto"` (or a local path) opens a local `data/harmonized/`, `./ihds_harmonized/`, or dataset folder, verifies both `metadata.json` and every present release file against the pinned SHA-256 digests (`content_verified=True`, using stat-keyed caching for files $\ge 16\text{ MiB}$) and emits a clear warning whenever the local build differs from published `v1.1.0`.
- **Small vs. large Zenodo files:** Small metadata tables (`< 256 KiB`: `subjects.parquet`, `records.parquet`, `santos16`/`santos17`/`boari21` `trials.parquet`) are always read via `readdata.open_resource()` + `pl.read_parquet()` (never hitting Zenodo's `bytes=-262144` uint64 Content-Range bug). Large signal tables (`cop_signals.parquet`, `grf_signals.parquet`, `com_signals.parquet`) support lazy remote reads or full local caching (recommended for broad scans to avoid Zenodo HTTP 429).
- **Consistent return contract:** `HarmonizedDataset` exposes eager Polars tables (`.subjects`, `.records`, `.features`), lazy/eager signal accessors (`.signals("cop" | "grf" | "com", lazy=True)`), `.metadata`, `.info`, and `.connect()` (DuckDB connection registering all tables).

### 3.2 Exact `SO(3)` Coordinate Frame Wrapper (`to_frame`)
- Uses the **exact** proper right-handed rotation presets in `signal_processing.RHS_PRESETS`:
  - `"ml_ap_v_rhs"` *(canonical: `X = ML right+`, `Y = AP anterior+`, `Z = V up+`)*
  - `"ap_ml_down_rhs"` *(`X = AP anterior+`, `Y = ML right+`, `Z = -V down+`)*
  - `"ap_left_up_rhs"` *(`X = AP anterior+`, `Y = ML left+`, `Z = V up+`)*
  - `"isb_y_up_rhs"` *(`X = AP anterior+`, `Y = V up+`, `Z = ML right+`)*
  - `"kinect_camera_rhs"` *(`X = ML right+`, `Y = V up+`, `Z = -AP`)*
- Outputs explicit Cartesian columns (`{modality}_x`, `{modality}_y`, `{modality}_z`) with frame metadata instead of mislabeling rotated axes as unchanged anatomical columns; propagates `NULL` cleanly on AP-only records (`funato16`) whenever a target axis depends on `ml`.

---

## 4. Cohort Filtering, Covariates, Pooling, LODO CV & Citations (`query.py`)

### 4.1 Explicit Join Contracts & Coverage Reporting
`filter_records(data_or_records, *, subjects=None, ...)` accepts a `HarmonizedDataset` or a Polars DataFrame (requiring `subjects` or pre-joined demographic columns whenever `age_range`, `age_group`, `sex`, `health_status`, or `conditions` are requested — raising a clear `ValueError` rather than silently failing).

- **Missingness policy (`missing: Literal["exclude", "include", "raise"] = "exclude"`):**
  - Because `351/747` harmonized subjects have `NULL` age (including all of `audiffren16` and `bargiotas21`) and `375/747` have `NULL` sex, `select_cohort(...)` returns a `CohortSelection(df, coverage)` object reporting `n_input`, `n_matched`, `n_missing_demographics`, and per-dataset counts (`filter_records(...)` returns `.df` directly).
- **Honest health-status taxonomy (`add_health_status`):**
  - Five explicit categories derived from `clinical_group`:
    - `"healthy"`: `clinical_group == "healthy"` (`272` subjects; default `healthy_includes_community=False` because `santos16` `community_adult` includes participants with reported illness or falls; opt-in `healthy_includes_community=True` available).
    - `"community"`: `clinical_group in {"community_adult", "elderly_nonfaller"}` (`249` subjects).
    - `"clinical"`: `clinical_group in {"parkinsons", "parkinsonian_syndrome", "elderly_faller", "community_adult_with_disability"}` (`217` subjects).
    - `"unknown"`: `clinical_group == "unknown"` (`6` subjects in `cherian26`, where formal health screening was undocumented).
    - `"conflict"`: `clinical_group == "elderly_faller_label_conflict"` (`3` subjects in `audiffren16`; excluded from binary `"healthy"`/`"clinical"` filters by default).
  - Specific medical condition filter (`conditions=`): accepts exact `clinical_group` values or documented aliases (`"pd"` → `{"parkinsons", "parkinsonian_syndrome"}`, `"faller"` → `{"elderly_faller"}`, `"nonfaller"` → `{"elderly_nonfaller"}`, `"disability"` → `{"community_adult_with_disability"}`).
- **Overlap deduplication (`deduplicate_overlaps="pool_include"`):**
  - Accurately removes the 18 confirmed `audiffren16 ↔ bargiotas21` duplicate trials (`pool_include == True`; note QC-rejected trials were already excluded during harmonization). When filtering specifically to `audiffren16` alone (without `bargiotas21`), callers can pass `deduplicate_overlaps="within_selection"` (or `"none"`) so those 9 `audiffren16` subjects are retained when `bargiotas21` is not selected!
- **Modality filter (`modalities=`, `modalities_mode="all" | "any"`):** Filters on `has_cop`, `has_cop_2d`, `has_com`, `has_grf`, `has_grf_3d`.

### 4.2 Distinct Typed Integrated Covariates (`attach_integrated_covariates`)
Never conflates incompatible physical-activity scales or falls/medication constructs. Joins public integrated releases via exact verified keys:
- `santos16`: `records.source_trial_id = trials.trial` (and `subjects.source_subject_id = CAST(trials.subject AS VARCHAR)`) → `ipaq_category` (`ipaq_s`: `"Low"|"Moderate"|"High"`), `falls_12m`, `n_medication`, `illness`, `disability`.
- `santos17`: `records.source_trial_id = trials.trial` → `physical_activity_days_week` (`physical_activity`: integer `0–7`), `falls_12m`, `n_medication`, `illness`, `disability`.
- `boari21`: `records.source_trial_id = trials.trial` and `subjects.source_subject_id = subjects.id` → `medication_state` (`trials.medication`: `"on"|"off"`), `on_hoehn_yahr`, `off_hoehn_yahr`, `on_updrs_ii`, `off_updrs_ii`, `on_updrs_iii`, `off_updrs_iii`.

Always reports measured, missing, and not-collected counts separately (preserving `0` activity days and `0` falls as valid measured values!).

### 4.3 Subject Aggregation, Overlap-Purged LODO CV & Provenance Citations
- `aggregate_by_subject(df, by=("dataset", "vision", "surface", "condition_raw"), agg="median" | "mean")`: groups by `coalesce(overlap_group_id, subject_id)` while preserving protocol strata by default (so `boari21` ON/OFF medication or `aprigio21` pre/post fatigue are not silently collapsed unless the user overrides `by=`).
- `subject_group_split(df, n_splits=5, seed=0)`: groups strictly by `coalesce(overlap_group_id, subject_id)`.
- `leave_one_dataset_out(df, target_col=None)`: holds out each dataset as test fold, **purges any training row sharing an `overlap_group_id` with the test fold** (eliminating confirmed `audiffren16 ↔ bargiotas21` leakage while documenting unassessed same-lab pairs from `catalog/participant_overlap.json`), and reports whether the test fold is single-class (e.g., `bargiotas21`, `boari21`).
- `cite(df_or_datasets, *, include_harmonized=True, include_methods=(), covariate_datasets=())` and `export_bibtex(...)`: generates exact "Cite Both" citations and validated BibTeX from `references.bib`, `catalog/datasets.json`, and pinned production version DOIs in `catalog/zenodo_releases.json` (preserving exact publication years such as `boari21` → 2022, author accents, and separating methodological references like Quijoux 2021 & Yamamoto 2015).

---

## 5. Clock-Validated Duration Windowing (`windowing.py`)

```python
slice_signals(
    signals: pl.DataFrame,
    window_s: float,
    *,
    fs: float = 100.0,
    start_s: float = 0.0,
    anchor: Literal["start", "center", "end"] = "start",
    re_demean: bool = True,
    demean_cols: Sequence[str] | None = None,  # default: cop_ml, cop_ap, cogv_ml, cogv_ap, com_ml, com_ap (NEVER grf_v or com_v!)
    demean_grf_horiz: bool = False,            # False by default so horizontal GRF physical zero-crossings aren't shifted
    validate_clock: bool = True,
    id_col: str = "record_id",
) -> pl.DataFrame
```
- Sorts by `(record_id, sample)` and validates contiguous integer sample indices + uniform spacing when `validate_clock=True`.
- Decides record keep/drop strictly by **integer sample counts** (`n_win = round(window_s * fs)`, `n_start = round(start_s * fs)`) to avoid floating-point duration boundary mismatches (`59.99 s`).
- Preserves `orig_sample` / `orig_time` alongside window-relative `time` (`0.0 .. (n_win - 1)/fs`).
- `compute_windowed_features(records, cop_signals, *, window_s=30.0, start_s=0.0, mode="first" | "center" | "end" | "non_overlapping_mean" | "non_overlapping_median", preset="core", ...)` returns `window_s`, `n_windows`, `discarded_s`, and applies **axial circular averaging** (`0.5 * atan2(mean(sin 2θ), mean(cos 2θ))`) for ellipse orientation angles, explicitly documenting that averaged per-window metrics (e.g., `LFS`, `FD`, `zero_cross_vel`, `SDA`) represent per-window expectations rather than full-trial pooled metrics.

---

## 6. Flat Analytical Functions, Variant Parameters & Paper Presets (`features.py`)

All inputs use `ihds_balance` canonical units (`mm`, `N`, `s`, `Hz`). Helper `convert_feature_units(features, to_length_unit="cm")` converts length/velocity ($\div 10$), area/power/MSD ($\div 100$), and `LFS` ($\times 10$) cleanly while leaving dimensionless and frequency metrics unchanged.

### 6.1 Exact Mathematical Conventions & Parameter Variants
| Function | Key Variant Parameters | Exact Convention & Edge-Case Guards |
|---|---|---|
| `rms_distance`, `std_distance`, `mean_distance`, `max_excursion`, `sway_range`, `sway_range_2d`, `range_ratio`, `planar_deviation`, `coef_sway_direction`, `mean_crossings` | `ddof=1` (SD); `sway_range_2d` via convex hull (`scipy.spatial.ConvexHull` + pairwise hull vertices) | `NaN` on zero-denominator ratios; planar metrics return `None` when `ml is None` |
| `confidence_ellipse(ml, ap, *, level=0.95, method="chi2" \| "f_dist", angle_mode="signed_ml" \| "abs_ml" \| "principal_ap")` | `"chi2"`: sample covariance (`ddof=1`), $\kappa = \sqrt{-2\ln(1-\alpha)}$ (matches `core` & Yamamoto #3–6, #73); `"f_dist"`: population covariance (`ddof=0`), $A = 2\pi\frac{N-1}{N-2} F_{\alpha; 2, N-2}\sqrt{\det C_N}$ (Quijoux §3.2.9) | Returns semi-axes `major`, `minor`, `area`, `angle_deg` (`NaN` if isotropic), `flattening = 1 - minor/major` |
| `path_length`, `mean_velocity`, `sway_area_rate`, `length_over_area` | `duration_mode="n_over_fs" \| "n_minus_1_over_fs"`, `ellipse_method="chi2" \| "f_dist"` | `LFS = path_length_2d / ellipse_area_95` (`NaN` if area $\le 0$) |
| `velocity_signal(x, fs, *, method="savgol" \| "central" \| "forward", sg_window=5, sg_order=3, lpf_hz=None)` | `"savgol"` (Savitzky–Golay `window=5, order=3, deriv=1`; Quijoux §3.3.1), `"central"` (`np.gradient`), `"forward"` (`np.diff * fs`); optional `lpf_hz=2.5` (Yamamoto #15–16) | Applied to COP to produce `mm/s`; filtering follows differentiation when `lpf_hz` is given |
| `std_velocity`, `phase_plane_parameter`, `velocity_zero_crossings`, `velocity_peaks`, `velocity_crossing_gamma_fit` | `vel_method="savgol" \| "central"`, `vel_lpf_hz=None \| 2.5`; `peak_sign="magnitude" \| "signed"` (Quijoux Table 7 reports positive magnitudes); Gamma fit fixes `floc=0` (`scale` $\beta$ in seconds!) | Handles zero plateaus cleanly; returns `NaN` if `< 2` crossings |
| `fractal_dimension(ml, ap, *, method="prieto_pd" \| "quijoux_ce" \| "prieto_cc")` | $\log N / \log(N d / L)$ with `"prieto_pd"` ($d = \text{sway\_range\_2d}$; Prieto 1996 / Yamamoto #29), `"quijoux_ce"` ($d = 2\sqrt{ab}$; Quijoux §3.3.7), `"prieto_cc"` ($d = 2(\text{MD} + z_{0.95}\text{SD}_{RD})$) | Never artificially clipped to `[1, 2]`; returns `NaN` if $L \le 0$ or $Nd/L \le 1$ |
| `mean_frequency(ml, ap, fs, *, method="prieto96" \| "quijoux_table4")` | `"prieto96"`: $\text{MV}_{2D}/(2\pi\,\text{MD}_{2D})$ and $\text{MV}_{1D}/(4\sqrt{2}\,\text{MD}_{1D})$ (Prieto 1996, Yamamoto #31–33, Quijoux §3.3.12); `"quijoux_table4"`: $\text{MV}/(4\sqrt{2}\,\text{MD})$ for both (explicitly documenting Quijoux's §3.3.12 vs Table 4 11.1% discrepancy) | Returns `NaN` if `MD <= 0` |
| `sway_density_curve(ml, ap, fs, *, radius_mm=3.0, lpf_hz=2.5, filter_mode="sos_zero_phase" \| "butter4_filtfilt", radii_mm=None)` | Counts *consecutive* forward+backward samples within `radius_mm`, filters the *density curve* (not COP!) at `2.5 Hz`, finds local peaks (`scipy.signal.find_peaks`); optional multi-radius sweep `radii_mm=(2,3,4,5)` returning `mean_mt`, `mean_md`, `slope_mp`, `log_slope_mp` (Yamamoto #23–28) | Returns `NaN` when `< 2` peaks detected |
| `spectral_summary(x, fs, *, method="core" \| "quijoux21" \| "yamamoto15", welch_window_s=10.0, band=None, psd_scaling="integrated" \| "density_sum", nfft=None)` | `"core"`: Welch 10 s `detrend="constant"`, `f > 0`, integrated $P_k\Delta f$, interpolated quantiles; `"quijoux21"`: Welch 10 s 50% overlap `detrend="linear"`, band `[0.15, 5.0] Hz`, discrete first-bin quantiles, `f_mode`, `f_centroid` ($\sqrt{M_2/M_0}$), `freq_dispersion`, `energy_le_0_5`, `energy_0_5_2`, `energy_gt_2`, `freq_quotient = E(2–5)/E(0.15–2)` (defaults to physical `"integrated"` $\text{mm}^2$; `"density_sum"` option for Quijoux Table 7 sensitivity checks); `"yamamoto15"`: `[0.15, 5.0] Hz` discrete quantiles, planar PSD $= P_{ML} + P_{AP}$ | Strictly separates physical power ($\text{mm}^2$) from density-ordinate sums |
| `psd_dual_slope(x, fs, *, band=(0.04, 8.0), crossover_bounds=(0.3, 2.0))` | Periodogram / long-window log–log PSD over `0.04–8.0 Hz` with $1/f$-weighted piecewise linear regression and crossover constrained to `[0.3, 2.0] Hz` (Yamamoto supplement §2) | Returns `NaN` when $T < 25\text{ s}$ (cannot resolve `0.04 Hz`) |
| `stabilogram_diffusion(x, fs, *, method="quijoux_log" \| "yamamoto_linear" \| "yamamoto_log", max_lag_s=None)` (+ `stabilogram_diffusion_2d(..., planar_convention="yamamoto_2d" \| "collins_4d")`) | Zero-padded FFT linear autocorrelation ($O(N\log N)$, demeaned, exact $N - k$ normalization; planar $\text{MSD} = \text{MSD}_{ML} + \text{MSD}_{AP}$): `"quijoux_log"` optimizes short/long regime boundaries in `(0.3, 2.5) s` up to $T/3$ using log-log power-law MSD intercept $D = e^b$ (at $\Delta t = 1\text{ s}$), $H = a/2$, `slope_s`/`slope_l` $= a$, $t_c = e^{(b_l-b_s)/(a_s-a_l)}, \text{MSD}_c = D_s t_c^{2H_s}$; `"yamamoto_linear"` fits `[0, 1] s` and `[2, 10] s` using Yamamoto et al. (2015) supplement pp. 14–15 $\text{MSD} = 2 D \Delta t$ ($D = \text{slope}/2$ for both 1D and 2D planar under `"yamamoto_2d"`, or $\text{slope}/4$ in 2D under explicit `"collins_4d"`; requires $T \ge 30\text{ s}$); `"yamamoto_log"` fits `0.125–25 s` with $1/\Delta t$ weighting and crossover in `[0.5, 3.0] s` returning both Yamamoto log-log slopes (`slope_s`, `slope_l`) and Hurst exponents (`Hs`, `Hl`) (requires $T \ge 50\text{ s}$) | Explicit `min_duration_s` gating returns `NaN` rather than silently truncating |
| `detrended_fluctuation_analysis(x, *, min_box=16, max_box=None, order=1)` | Cumulative sum of demeaned `x`, non-overlapping forward+backward windows across log-spaced box sizes up to `N/4`, OLS scaling exponent $\alpha$ | Returns `NaN` if `< 4` valid box scales |
| `sample_entropy(x, *, m=2, r=0.2)` / `multiscale_entropy(x, *, m=2, r=0.2, max_scale=10)` | Chebyshev distance excluding self-matches (`<= r * std(x, ddof=1)`), `cKDTree`-accelerated for speed on long signals; Costa MSE fixes tolerance `r * sd_scale1` across non-overlapping coarse-grained scales | Returns `NaN` when 0 template matches; `complexity_index` only summed when all requested scales are finite |
| `romberg_quotient`, `surface_ratio`, `anthropometric_normalize`, `log_transform_features` | Sensory ratios aggregate subject-condition means/medians holding the other factor & protocol strata fixed; `anthropometric_normalize` uses `cop_mm / (1000 * height_m)` and `100 * grf_n / (mass_kg * 9.8)` (with optional `grf_v_mean / 9.8` mass fallback); `log_transform_features` skips signed/zero/angular/slope columns | Fully documented units & guards |

### 6.2 Paper & Contributor Presets (`compute_features`)
- `"core"` — exact `v1.0.0` `compute_planar_sway_features` output (100% backward-compatible).
- `"prieto96"` — Prieto et al. (1996) classical time, frequency, and hybrid (`MFREQ`, `FD_PD`, `FD_CC`, `FD_CE`, `sway_area_rate`).
- `"quijoux21"` — Quijoux et al. (2021) variable battery (Savitzky–Golay velocity, `f_dist` ellipse, `quijoux_ce` FD, `0.15–5 Hz` Welch linear-detrend spectral metrics, sway density, `quijoux_log` SDA).
- `"yamamoto15"` — Yamamoto et al. (2015) 73-index battery (including optional `raw_cop_mean_ml`/`ap` for #1–2, `2.5 Hz` velocity crossings #15–16, unfiltered Gamma fit #19–22, multi-radius SDC #23–28, `0.04–8 Hz` dual-slope PSD #9–14, `0.15–5 Hz` spectral #34–42, linear + log SDA #43–66, `flattening` #73, and optional `log_transform=True` matching Table 1 with `_log10` suffixes; default `log_transform=False`).
- `"nonlinear"` — `quijoux_log` SDA, DFA, SampEn, MSE, Fractal Dimension, Sway Density Curve.
- `"all"` — Explicitly namespaced union preserving distinct paper variants without silent overwrites!

---

## 7. Scientific Verification Benchmark & Example Notebooks

1. **Quijoux Table 7 Comparison Benchmark (`benchmarks/verify_quijoux21_santos16.py`):**
   - Selects exact Quijoux §2.4.4 / Table 1 cohort (`santos16`, `age >= 60 y`, 76 subjects × 3 `open`/`rigid` trials = 228 trials, averaging each subject's 3 repetitions before computing cross-subject Mean ± SD in `cm`).
   - Reports a transparent side-by-side comparison table (including true 2-decimal rounding-aware relative difference) comparing our `quijoux21` preset against the numeric rows in Quijoux Table 7 (with 55/68 rows within 0.25 published SD under `chiari_independent` SDA), explicitly documenting known paper/preprocessing discrepancies (e.g., density-sum vs. integrated PSD power, §3.3.12 vs. Table 4 2D mean frequency, and FD/zero-crossing sensitivity) rather than distorting algorithms to force table-matching.
2. **Example Marimo Notebooks (`examples/`):**
   - `examples/00_polars_for_pandas_users.py` — side-by-side pandas ↔ Polars guide for filtering, joining, grouping, lazy signal reads, and NumPy/pandas conversion.
   - `examples/01_quickstart_and_filtering.py` — loading `harmonized`, filtering by age/sex/health status/integrated physical activity covariates with coverage reports, and exporting filtered "Cite Both" BibTeX.
   - `examples/02_duration_windowing_and_cohorts.py` — duration-sensitivity analysis, slicing `30–360 s` trials to exact `30 s` windows, and young vs. older vs. PD cohort comparisons.
   - `examples/03_quijoux_yamamoto_and_nonlinear.py` — `quijoux21`, `yamamoto15`, and `nonlinear` (SDA + DFA + SampEn + MSE) analysis & publication-ready plots.
   - `examples/04_pooling_and_lodo_benchmark.py` — subject-level aggregation, overlap-purged LODO CV, single-class fold diagnostics, and normative age-decade percentiles.
   - `examples/05_interactive_balance_explorer.py` — interactive multi-dataset & subject/metadata explorer with single-trial COP stabilogram/time-series plots, cohort descriptive statistics, numbered `[n]` feature citations, data export, and a detailed bottom-of-page feature glossary & reference list.

---

## 8. Phased Implementation Plan

- **Phase T1:** `data.py`, `query.py`, `windowing.py` (with `core` dispatcher), top-level `__init__.py` exports + unit tests (`test_data.py`, `test_query.py`, `test_windowing.py`).
- **Phase T1b (Confidence Assessment):** `confidence.py` — CINeMA/GRADE-inspired IPD dataset confidence table (`dataset_confidence_table`) and random-effects pooled-cohort confidence report (`assess_cohort_confidence`: primary REML + modified HKSJ 95% CI [with DerSimonian–Laird sensitivity option], $I^2$, $\tau^2$, 95% prediction interval, $N_{\text{eff}}$, dominance, LODO sensitivity, indirectness, and within- vs. cross-dataset contrast coherence) + `test_confidence.py`.
- **Phase T2:** Expanded flat analytical functions, variant parameters, paper/contributor presets, `FEATURE_METADATA` in `features.py` + unit tests + `benchmarks/verify_quijoux21_santos16.py`.
- **Phase T3:** Optional `plotting.py` (`[plot]` extra in `pyproject.toml`) + 6 runnable marimo notebooks in `examples/` (exported to GitHub Pages with static outputs + interactive WASM/molab/marimo.app links).
- **Phase T4:** Full `pytest` + `marimo check` + independent Claude Code & Codex post-implementation review.
