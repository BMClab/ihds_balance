# Privacy & De-identification Policy (`PRIV-01` & `PRIV-02`)

*Scope: All 26 permissively licensed datasets integrated in `ihds_balance` and the public Zenodo and GitHub releases.*

## 1. Repository publication boundary (`PRIV-01`)

For public release on GitHub, the public repository must be published from a clean, single-commit reviewed snapshot containing zero executed legacy `.ipynb` outputs, zero non-permissive (`NC`/`ND`) dataset-derived artifacts, zero raw source datasets, zero literal short upstream subject codes from small-n cohorts (`oreilly25`), and zero unapproved clinical previews. Historical pre-release development commits and working drafts are retained only in the maintainers' private archive and must never be exposed by toggling visibility on the development history directly. Before publishing the snapshot, verify the clean tree (including `tests/`, fixtures, generated sdist/wheel, and all reachable Git refs) and confirm anonymous installation from the public repository URL.

## 2. Two-tier data release model (`PRIV-02`, Option A)

All 26 integrated datasets originate from publicly downloadable, permissively licensed (`CC0-1.0`, `CC-BY-4.0`, or `ODC-BY-1.0`) repositories. Nevertheless, bulk aggregation and cross-dataset linkage increase re-identification risk relative to isolated upstream deposits. `ihds_balance` therefore distinguishes two tiers:

1. **Local faithful integration (maintainer working copy):** Preserves upstream metadata verbatim (after stripping direct identifiers such as participant names in `lau26`) so every upstream field, timestamp, and QC diagnostic can be audited reproducibly against the original deposits.
2. **Public releases (all 26 public integrated Zenodo packages, the Harmonized dataset, and the Catalog/Index):** Apply the machine-readable minimization rules in [catalog/public_privacy_policy.json](../catalog/public_privacy_policy.json) before public export—stripping free-text clinical narratives/comments, exact wall-clock visit dates/timestamps, hardware MAC addresses, and over-precise fractional age values, while preserving `>89` HIPAA Safe Harbor age top-coding and relative/elapsed clocks.

## 3. Direct identifiers stripped during integration

- **`lau26`**: Upstream `.mat` structs contained `subject.name` and `experimentDate`. Both are dropped during integration and verified absent from all integrated Parquet schemas ([notebooks/lau26_integration.py](../notebooks/lau26_integration.py), [tests/test_releases.py](../tests/test_releases.py)).

## 4. Field-by-field public minimization summary across all 26 datasets

| Dataset | Quasi-identifier / sensitive field categories in upstream deposits | Public integrated & harmonized policy (`public_privacy_policy.json`) |
|---|---|---|
| `boari21` | Free-text clinical, surgical, comorbidity, family, orthosis, symptom, and rehabilitation history in a small single-site clinical cohort (`n = 32`). | **Drop** `surgery`, `other_disease`, `family_history_pd`, `ortho_prosthesis`, `initial_symptoms`, and `rehabilitation_or_physical_activity`; retain standardized coded clinical covariates (diagnosis, ON/OFF medication state, `medication_improvement`, Hoehn & Yahr, UPDRS-III, integer age). |
| `santos16` | Fractional age, ms-precision local evaluation timestamps, rare nationality and skin-color categories, and free-text medical/medication/orthosis/disability notes. | **Coarsen** `age` to `floor(age)` (integer years); **drop** `date`, `nationality`, `skin_color`, and free-text clinical narratives (`illness_2`, `medication`, `ortho_prosthesis_2`, `disability_2`); retain binary indicators (`illness`, `disability`, `n_medication`), sex, anthropometrics, and standardized balance test scores. |
| `santos17` | Fractional age, exact local evaluation timestamps, rare nationality and skin-color categories, and free-text medication/illness/orthosis/disability strings. | **Coarsen** `age` to `floor(age)` (integer years); **drop** `date`, `nationality`, `skin_color`, and free-text medication/illness/orthosis/disability strings; retain binary indicators, sex, height, and mass. |
| `fukuchi26` | 0.1-year fractional age and free-text medication, surgery, injury, illness, and orthosis names (`n = 95`). | **Coarsen** `age` to `floor(age)` (integer years); **drop** `medication_name`, `surgery_name`, `msk_injury_names`, `illness_2`, and `ortho_prosthesis_2`; retain coarse binary indicator flags (`illness`, `medication`, `surgery`, `foot_orthosis`) and anthropometrics. |
| `kerkman18` | Sub-week fractional age (`0.01` y) and free-text `comments`. | **Coarsen** `age` to `floor(age)` (integer years) and **drop** `comments`. |
| `oreilly25` | Very small sample (`n = 3`) with short 2-letter upstream subject codes propagated across filenames/tables and exact recording dates/timestamps. | **Replace** subject/trial codes with opaque IDs (`oreilly25_s01`..`oreilly25_s03`) consistently across `subjects`, `trials`, `signals`, `emg`, and redacted `sources.file`; **drop** `recording_date`, `emg_recorded_at`, `stabilometer_file`, and `emg_file`. |
| `maudsleybarton23` | `subjects.age_raw` top-coded `>89` (HIPAA Safe Harbor). | **Preserve** `>89` top-coding verbatim (`age_raw`, `age_censored_over_89`); never impute exact age above 89. |
| `jensenius26` | Wall-clock session timestamps (`mocap_recorded_at`, `balance_save_at`, `patch_timestamp`), date-bearing filenames, and Bluetooth hardware MAC addresses (`breathing.device`). | **Drop** wall-clock timestamps; **replace** date/MAC-bearing filenames and hardware MAC IDs (`balance_file`, `breathing_file`, `device`) with opaque IDs; retain relative `balance_clock_skew_s` and pairing QC status. |
| `oslo_standstill26` | Edition `year` and relative elapsed signal `time` only; no wall-clock timestamps or MAC strings. | **Keep** edition `year` and anonymous group/participant codes. |
| `wang20` | Relative D-Flow host-clock seconds (`grf.timestamp`, `markers.timestamp`) with no calendar date. | **Keep** as relative/elapsed clock. |
| `lau26` | Direct identifiers already stripped during integration; coded IDs (`S01`..`S11`) + integer-year demographics remain. | **Keep** coded IDs and integer-year demographics. |
| `audiffren16`, `bargiotas21` | 9 confirmed overlapping participants (`18` trials) present in both publicly downloadable upstream deposits with identical raw COP waveforms (`signal_sha256` match). | **Drop** derived cross-dataset clinical-imputation/linkage columns (`diagnosis_via_overlap`, `overlap_bargiotas21`, `overlap_audiffren16`) from standalone public integrated exports and redact clinical disease labels from public catalog/overlap/index metadata so single-study packages and Index metadata never disclose cross-study clinical labels. Structural deduplication IDs (`catalog/participant_overlap.json`, harmonized `overlap_group_id` + `pool_include`) remain documented strictly for leakage-free CV and pooled-analysis deduplication without repeating clinical labels across datasets. |
| `priplata03`, `funato16`, `laboissiere16`, `lions16`, `hagio19`, `aprigio21`, `streepey21`, `engel25`, `mangalam25`, `cherian26`, `copeland26`, `leeuwis26`, `wang26` (13 datasets) | Coded anonymous participant IDs with standard coarse demographics (integer age or age group, sex, height, mass, clinical cohort label, balance scales); no names, birth dates, visit timestamps, or clinical free-text narratives. | **Keep** coded IDs (dataset-prefixed in harmonized tables) and coarse demographics. |

## 5. Automated enforcement

- [catalog/public_privacy_policy.json](../catalog/public_privacy_policy.json) encodes every rule above in machine-readable form.
- [src/ihds_balance/public_export.py](../src/ihds_balance/public_export.py) enforces all drops, age coarsening, opaque ID remapping, and full-artifact scanning across every exported Parquet table, `metadata.json`, and generated `README.md`.
- [tests/test_public_export.py](../tests/test_public_export.py), [tests/test_releases.py](../tests/test_releases.py), and [tests/test_zenodo_publish.py](../tests/test_zenodo_publish.py) verify policy coverage, scan for unreviewed sensitive column patterns, and gate every public Zenodo export.
