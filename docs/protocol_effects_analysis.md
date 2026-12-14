# Verbal Postural Instruction and Foot-Placement Control Across IHDS Balance

This report compiles structured quiet-standing protocol metadata for all **26 included datasets** in IHDS Balance ([catalog/protocol_metadata.json](../catalog/protocol_metadata.json), schema `v1.1`) and evaluates **exploratory between-study associations** between these protocol factors and harmonized center-of-pressure (COP) sway features using equal-duration windowing, REML + modified HKSJ meta-regression (with Benjamini–Hochberg FDR adjustment and pre-specified sensitivity analyses), L2-regularized Logistic Regression, and shallow CART Decision Trees under Leave-One-Dataset-Out (LODO), Leave-One-Lab-Out (LOLO), and repeated naive 5-fold subject cross-validation.

> **Interpretive scope:** All statistical models below are **single-moderator observational between-study analyses** across a modest number of studies ($k = 6\text{–}13$). Because instruction, stance width, laboratory, hardware, age mix, and population co-vary across studies, these results quantify between-study associations and cross-dataset predictability rather than causal within-laboratory effects.

---

## 1. Protocol Metadata Table Across All 26 Included Datasets

All entries below are compiled directly from the primary articles and official dataset documentation (full citations, `condition_notes`, and controlled vocabulary definitions are stored in [catalog/protocol_metadata.json](../catalog/protocol_metadata.json) and exposed via `ihds_balance.list_datasets()`). Numerical fields enforce strict anatomical definitions: `foot_heel_distance_cm` records only explicit inter-heel spacing in cm (leaving qualitative `"feet close together"`, medial-malleoli spacing, and height-normalized rules as `—`), and `foot_angle_deg` records only explicit between-feet included angles (leaving qualitative `"about parallel"` and single-foot midline toe-out as `—`).

| Dataset | Stage | Scope | Instruction Class (Evidence) | Verbal Instruction / Posture Summary | Arms | Visual Target | Foot Placement / Stance Width | Heel Dist. / Angle | Footwear |
|---|---|---|---|---|---|---|---|---|---|
| `priplata03` | Integrated | All trials | `quiet_unspecified` (`inferred_absent`) | Stand quietly with eyes closed on vibrating gel insoles (subsensory noise vs. control) | At sides | Eyes closed | `standardized_template` / `narrow` | 8 cm (heels) / 40° (between feet) | On insoles |
| `audiffren16` | Harmonized | All trials | `quiet_unspecified` (`inferred_absent`) | Stand upright for 25 s EO, then 25 s EC (no explicit stillness/relaxed cue reported) | At sides | Not reported (EO/EC) | `self_selected` / `self_selected` (comfortable, ≤ shoulder width) | — | No shoes |
| `funato16` | Harmonized | All trials | `quiet_unspecified` (`inferred_absent`) | Hold posture for 360 s EC wearing ear protection (fixed & rotational floors) | Crossed on chest | Eyes closed | `shoulder_width_approx` / `shoulder_width` | — | Unreported |
| `laboissiere16` | Harmonized | All trials | `still_as_possible` (`paraphrased`) | Stand as still as possible, 30 s EO/EC after 10 s stabilization *(COP AP/ML axes unverified)* | At sides | Vertical line at 1.5 m (EO) | `feet_together` / `narrow` (qualitative close together) | — | Barefoot |
| `lions16` | Harmonized | Baseline | `still_as_possible` (`paraphrased`) | Stand as still as possible while free-viewing or searching images (stable/mobile platform) | At sides | PC screen at 60 cm (21° image) | `standardized_template` / `medium_standardized` | 11 cm (heels) / 30° (between feet) | Unreported |
| `santos16` | Harmonized | All trials | `still_as_possible` (`paraphrased`) | Stand barefoot and as still as possible, 60 s (EO/EC × rigid/foam); no talking | At sides | 5 cm black circle at 3 m, eye level | `standardized_template` / `narrow` | 10 cm (heels) / 20° (between feet) | Barefoot |
| `santos17` | Harmonized | All trials | `still_as_possible` (`paraphrased`) | Same BMClab protocol as `santos16` (dual force plates / foam, 60 s EO/EC) | At sides | 5 cm black circle at 4.35 m, eye level | `standardized_template` / `narrow` | 10 cm (heels) / 20° (between feet) | Barefoot |
| `kerkman18` | Integrated | Baseline | `still_as_possible` (`paraphrased`) | Stand still keeping COP within BOS, knees flexed 10° (no-pointing & laser-pointing) | Task-dependent | 25 cm² square at 2.25 m, acromion height | `standardized_template` / `medium_standardized` (hip width) | — | Barefoot |
| `hagio19` | Harmonized | Baseline | `explicit_relaxed` (`paraphrased`) | `QSt`: explicitly asked to relax and maintain upright stance (30 s EO; `MASt` adds counting) | At sides | Target at 1.5 m, eye level | `standardized_template` / `medium_standardized` | 15 cm (heels) / 0° (parallel) | Barefoot |
| `wang20` | Harmonized | All trials | `quiet_unspecified` (`inferred_absent`) | Integrated `Q1`/`Q2` (5 min): stand looking at eye-height target *(no-step cue was for excluded `P1`/`P2`)* | Crossed on chest | Horizontal target at eye height | `shoulder_width_approx` / `shoulder_width` (Subj03–08) | — | Barefoot |
| `aprigio21` | Harmonized | Baseline | `quiet_unspecified` (`inferred_absent`) | Stare at 5 cm circle during 120 s pre/post-fatigue quiet standing (no stillness/relaxed cue stated) | Unreported | 5 cm circle at 3 m, eye level | `standardized_template` / `narrow` (5 cm medial malleoli) | — / 15° (between feet) | Barefoot |
| `bargiotas21` | Harmonized | All trials | `quiet_unspecified` (`inferred_absent`) | Maintain upright position for 25 s EO, then 25 s EC (no stillness/relaxed cue reported) | At sides | Not reported (EO/EC) | `unreported` / `unreported` (same WBB group as `audiffren16`) | — | No shoes |
| `boari21` | Harmonized | All trials | `still_as_possible` (`paraphrased`) | Follows `santos16` protocol (30 s, PD ON/OFF medication, EO/EC × rigid/foam) | At sides | 5 cm black circle at 3 m, eye level | `standardized_template` / `narrow` | 10 cm (heels) / 20° (between feet) | Barefoot |
| `streepey21` | Harmonized | Baseline | `quiet_unspecified` (`inferred_absent`) | Stand barefoot in Oculus Rift VR with head forward, hands by sides (60 s; static/moving VR, audio) | At sides | VR street scene ahead (or EC) | `shoulder_width_approx` / `shoulder_width` (neutral) | — | Barefoot |
| `maudsleybarton23` | Integrated | Baseline | `quiet_unspecified` (`quoted`) | Quiet EO/EC: *"Stand feet close together, eyes open/closed, and arms by your side"* *(+83 semi-tandem, 77 tandem)* | At sides | Not reported (EO/EC) | `feet_together` / `narrow` (baseline quiet trials) | — | Unreported |
| `engel25` | Harmonized | All trials | `explicit_relaxed` (`paraphrased`) | Explicitly instructed to stand quietly and relaxed, arms loose at sides, 30 s EO in static VR tunnel | At sides | Target at far end of VR tunnel | `shoulder_width_approx` / `shoulder_width` (about parallel) | — | No shoes |
| `mangalam25` | Harmonized | Baseline | `no_postural_instruction` (`paraphrased`) | Rigid no-TMT baseline: explicitly NO postural instructions *(wobble board adds edge cue; TMT holds laser)* | Task-dependent | Projector screen (TMT displayed) | `self_selected` / `self_selected` (unconstrained) | — | Barefoot |
| `oreilly25` | Integrated | All trials | `task_constrained` (`paraphrased`) | Maintain frontal-plane balance board parallel to floor as best as possible (30 s) | Unreported | Dot on wall at eye level (< 5 m) | `unreported` / `unreported` (stability platform) | — | Unreported |
| `cherian26` | Harmonized | All trials | `unreported` (`unreported`) | mCTSIB standing (EO/EC × firm/foam); exact instructions not documented in README | Unreported | Not reported (EO/EC) | `unreported` / `unreported` | — | Unreported |
| `copeland26` | Integrated | All trials | `task_constrained` (`paraphrased`) | One-Legged Stand Test in yoga tree pose (`Mountain-to-Tree` & `Tree-Long`); reattempt on touchdown | Overhead | Not reported (start/end cues) | `single_leg` / `single_leg` | — | Unreported |
| `fukuchi26` | Integrated | All trials | `unreported` (`unreported`) | 10 s quiet standing on Zebris pressure platform; exact instructions not documented in README | Unreported | Not reported | `unreported` / `unreported` | — | Barefoot |
| `jensenius26` | Integrated | All trials | `explicit_relaxed` (`quoted`) | Verbatim: *"stand ... in a relaxed, comfortable position ... remain in this neutral position"* (no still cue) | At sides | White cross at 3.4 m | `self_selected` / `self_selected` (relaxed, comfortable) | — | Unreported |
| `lau26` | Harmonized | All trials | `quiet_unspecified` (`inferred_absent`) | Stood quietly 120 s EO/EC randomized (no explicit stillness/relaxed cue reported) | Crossed on chest | Not reported (EO/EC) | `standardized_template` / `medium_standardized` (11% height) | — *(14° toe-out/foot)* | Unreported |
| `leeuwis26` | Harmonized | Baseline | `task_constrained` (`paraphrased`) | Baseline (3 min): stand quietly with weight centered; auditory warning if COP drifts > ±1/8 stance width | Unreported | Not reported | `standardized_template` / `medium_standardized` (hip width) | — | Unreported |
| `oslo_standstill26` | Integrated | Edition-dep. | `still_as_possible` (`paraphrased`) | Public prize competition: stand as still as possible for 6–8 min (silence & music) | Free | Faced same direction | `edition_dependent` / `edition_dependent` (free 5 yrs; std 2 yrs) | — | Unreported |
| `wang26` | Integrated | Baseline | `unreported` (`unreported`) | Static balance EO/EC within 5-task sequence starting seated; exact instructions not reported | Unreported | Not reported (EO/EC) | `self_selected` / `self_selected` (flat, naturally on mat) | — | Unreported |

---

## 2. Exploratory Statistical & Machine-Learning Investigation

To test whether verbal instruction and foot placement are associated with systematic shifts in harmonized COP sway, [benchmarks/analyze_protocol_effects.py](../benchmarks/analyze_protocol_effects.py) constructs two strictly equal-duration, eyes-open, rigid-surface quiet-standing cohorts via `ihds_balance.compute_windowed_features(..., mode="first", preset="core")` (confirmed `audiffren16 ↔ bargiotas21` duplicates are removed via `pool_include=True`; dual-task, fatigue, visual search, moving VR, music, laser TMT, and post-perturbation trials are excluded):

1. **Primary cohort (`healthy_community_30s`):** exact **`30 s`** opening windows across healthy/community cohorts (**11 datasets**, **438 unique subjects**; individual ages reported for 329/438 subjects — `aprigio21`, `engel25`, and `hagio19` omit per-subject age, and `lions16` spans ages 17.3–34.1 yr).
2. **Broad cohort (`all_adults_20s`):** exact **`20 s`** opening windows across all eligible cohorts including Parkinson's disease and older fallers (**14 datasets**, **708 unique subjects**, adding `audiffren16`, `bargiotas21`, `boari21`, and `engel25` PD subjects; individual ages reported for 384/708 subjects).

### 2.1 Dataset-Level Geometric Means (`healthy_community_30s`, exact `30 s` EO rigid)

| Dataset | Lab Family | Axes Verified | Instruction (`Evidence`) | Stance Width | $n$ | `cop_rms_ap` (mm) | `cop_rms_ml` (mm) | `ML/AP` Ratio | `area_95` (mm²) | `vel_2d` (mm/s) | `f_mean_ap` (Hz) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `laboissiere16` | `laboissiere16` | **No** | `still_as_possible` | `narrow` (`feet_together`) | 67 | 3.32 | **3.86** | **1.162** | 230.0 | 12.51 | 0.364 |
| `santos17` | `bmclab_ufabc` | Yes | `still_as_possible` | `narrow` (10 cm / 20°) | 42 | 4.04 | 2.58 | 0.675 | 183.9 | 10.20 | 0.364 |
| `santos16` | `bmclab_ufabc` | Yes | `still_as_possible` | `narrow` (10 cm / 20°) | 147 | 3.81 | 2.41 | 0.617 | 165.8 | 9.68 | 0.391 |
| `aprigio21` | `aprigio21` | Yes | `quiet_unspecified` | `narrow` (5 cm mall. / 15°) | 40 | 4.04 | 1.85 | 0.457 | 124.0 | 5.25 | 0.248 |
| `lions16` | `lions16` | Yes | `still_as_possible` | `medium_standardized` (11 cm) | 12 | 2.79 | 1.31 | 0.479 | 56.9 | 4.98 | 0.321 |
| `leeuwis26` | `leeuwis26` | Yes | `task_constrained` | `medium_standardized` (hip) | 20 | 3.51 | 1.71 | 0.487 | 109.7 | 7.55 | 0.319 |
| `hagio19` | `hagio19` | Yes | `explicit_relaxed` | `medium_standardized` (15 cm) | 14 | 4.13 | 1.58 | 0.385 | 105.2 | 7.96 | 0.306 |
| `streepey21` | `streepey21` | Yes | `quiet_unspecified` | `shoulder_width` | 28 | 4.26 | 2.18 | 0.512 | 164.8 | 11.47 | 0.369 |
| `engel25` | `engel25` | Yes | `explicit_relaxed` | `shoulder_width` | 15 | 3.79 | 1.80 | 0.480 | 93.9 | 9.61 | 0.317 |
| `wang20` | `wang20` | Yes | `quiet_unspecified` | `shoulder_width` | 5 | 3.37 | 1.19 | 0.355 | 70.9 | 17.72 | 0.317 |
| `mangalam25` | `mangalam25` | Yes | `no_postural_instruction` | `self_selected` | 48 | **6.43** | **3.81** | 0.595 | **457.0** | 12.06 | 0.295 |

### 2.2 Dataset-Level REML + Modified HKSJ Meta-Regression (with BH-FDR & Sensitivities)

Each model fits a single binary dataset-level moderator on log-transformed dataset geometric means (`log_vi = s² / n`), with exact scale-invariant REML $\tau^2 \ge 0$ (explicit $\tau^2 = 0$ boundary check), modified HKSJ $t$-tests ($\text{df} = k - 2$), Higgins-style residual $I^2 = \tau^2 / (\tau^2 + s^2)$, and Benjamini–Hochberg FDR $q$-values across the 7 tested outcomes per contrast.

| Cohort & Contrast | $k$ ($+$ vs $-$) | $n$ | Feature | GMR (95% CI) | $p_{\text{HKSJ}}$ | $q_{\text{BH}}$ | $I^2_{\text{res}}$ |
|---|---:|---:|---|---:|---:|---:|---:|
| **30 s Primary:** Stance `narrow` vs. `wider` | 10 (4 vs 6) | 390 | `cop_rms_ml` | **1.612** [1.111, 2.339] | **0.0182** | 0.0638 | 92.4% |
| | | | `cop_ellipse_area_95` | **1.825** [1.159, 2.873] | **0.0157** | 0.0638 | 85.7% |
| | | | `cop_ml_ap_ratio` | **1.531** [1.015, 2.308] | **0.0437** | 0.1021 | 94.2% |
| | | | `cop_rms_ap` | 1.032 [0.865, 1.232] | 0.6912 | 0.8467 | 69.4% |
| **30 s S1 (Verified axes; excl. `laboissiere16`)** | 9 (3 vs 6) | 323 | `cop_rms_ml` | **1.409** [1.039, 1.911] | **0.0324** | 0.1421 | 81.2% |
| | | | `cop_ellipse_area_95` | **1.658** [1.020, 2.695] | **0.0435** | 0.1421 | 80.9% |
| | | | `cop_ml_ap_ratio` | 1.282 [0.985, 1.668] | 0.0609 | 0.1421 | 77.9% |
| **30 s S2 (Uncued rigid; excl. `leeuwis26`)** | 9 (4 vs 5) | 370 | `cop_rms_ml` | **1.635** [1.068, 2.503] | **0.0292** | 0.1023 | 93.7% |
| | | | `cop_ellipse_area_95` | **1.892** [1.125, 3.182] | **0.0230** | 0.1023 | 87.9% |
| | | | `cop_ml_ap_ratio` | 1.557 [0.978, 2.477] | 0.0589 | 0.1375 | 95.2% |
| **30 s S3 (Threshold: `lions16` 11 cm → narrow)** | 10 (5 vs 5) | 390 | `cop_rms_ml` | 1.383 [0.869, 2.200] | 0.1465 | 0.3419 | 95.2% |
| | | | `cop_ml_ap_ratio` | 1.461 [0.949, 2.247] | 0.0771 | 0.3130 | 94.9% |
| **20 s Broad:** Stance `narrow` vs. `wider` | 11 (5 vs 6) | 463 | `cop_rms_ml` | 1.313 [0.813, 2.121] | 0.2306 | 0.4445 | 95.9% |
| | | | `cop_ml_ap_ratio` | 1.271 [0.815, 1.982] | 0.2540 | 0.4445 | 95.2% |
| **30 s Instruction:** `still` vs. `explicit_relaxed + quiet_unspec.` | 9 (4 vs 5) | 370 | `cop_rms_ap` | 0.906 [0.756, 1.086] | 0.2389 | 0.4181 | 67.4% |
| | | | `cop_ml_ap_ratio` | **1.619** [1.060, 2.473] | **0.0311** | 0.2180 | 94.0% |
| | | | `cop_f_mean_ap` | 1.183 [0.961, 1.455] | 0.0972 | 0.3389 | 86.2% |
| **30 s S4 (Explicit cues only):** `still` vs. `explicit_relaxed` | 6 (4 vs 2) | 297 | `cop_rms_ap` | 0.904 [0.642, 1.273] | 0.4590 | 0.5393 | 83.2% |
| | | | `cop_f_mean_ap` | 1.183 [0.986, 1.419] | 0.0622 | 0.2178 | 52.5% |
| **20 s Broad:** `still` vs. `explicit_relaxed + quiet_unspec.` | 12 (5 vs 7) | 640 | `cop_rms_ap` | **0.753** [0.597, 0.949] | **0.0212** | 0.1483 | 90.7% |
| **20 s Broad:** Foot control `std/together` vs. `approx/free` | 13 (8 vs 5) | 585 | `cop_rms_ap` | **0.716** [0.577, 0.888] | **0.0057** | **0.0400** | 86.5% |
| | | | `cop_mean_vel_2d` | **0.629** [0.441, 0.897] | **0.0151** | 0.0527 | 97.2% |

*(Note: `bargiotas21` is coded `foot_placement_class = unreported` and is excluded from all stance-width and foot-control contrasts; its $n = 123$ subjects enter only the 20 s instruction contrast.)*

### 2.3 Logistic Regression & CART Decision Trees (LODO vs. LOLO vs. Repeated 5-Fold CV)

To compare within-sample discrimination with cross-dataset and cross-laboratory generalization, all classifiers are trained on log-transformed COP features with dataset- and class-balanced weights and evaluated under:
1. **LODO CV** (holding out one dataset ID at a time, with exact two-sided Mann–Whitney U $p$-values on held-out dataset mean probabilities),
2. **LOLO CV** (holding out known same-laboratory families together: `santos16` + `santos17` + `boari21` as `bmclab_ufabc`, and `audiffren16` + `bargiotas21` as `paris_cognac_g`), and
3. **Repeated (5×) naive 5-fold subject CV** (where subjects from the same dataset appear in both train and test folds).

| Cohort & Task | $k_{\text{ds}}$ / $k_{\text{labs}}$ | $n$ | Model | LODO Ds AUC ($p_{\text{exact}}$) | LOLO Lab AUC ($p_{\text{exact}}$) | LODO Subj AUC | Naive 5-Fold (5×) Subj AUC |
|---|---:|---:|---|---:|---:|---:|---:|
| **30 s** Stance (`narrow` vs `wider`) | 10 / 9 | 390 | Logistic L2 | 0.792 (0.1714) | 0.667 (0.5476) | 0.633 | 0.759 |
| | | | CART depth 2 | 0.708 (0.3524) | 0.500 (1.0000) | 0.512 | 0.681 |
| **30 s S1** Stance (verified axes; no `laboissiere16`) | 9 / 8 | 323 | Logistic L2 | 0.722 (0.3810) | 0.333 (0.6429) | 0.581 | 0.734 |
| | | | CART depth 2 | 0.389 (0.7143) | 0.167 (0.2857) | 0.459 | 0.612 |
| **20 s** Stance (`narrow` vs `wider`) | 11 / 9 | 463 | Logistic L2 | 0.433 (0.7922) | 0.278 (0.3810) | 0.476 | 0.680 |
| **30 s** Instruction (`still` vs `non-still`) | 9 / 8 | 370 | Logistic L2 | 0.650 (0.5556) | 0.600 (0.7857) | 0.560 | 0.766 |
| | | | CART depth 2 | 0.650 (0.5556) | 0.267 (0.3929) | 0.454 | 0.722 |
| **20 s** Foot control (`std/together` vs `approx/free`) | 13 / 11 | 585 | Logistic L2 | **0.850** (0.0451) | **0.900** (0.0303) | 0.642 | 0.752 |

---

## 3. Main Scientific Takeaways & Limitations

1. **Stance-width associations in healthy/community 30 s trials are exploratory and sensitive to axis verification, cutpoints, and population mix.** Narrow-stance cohorts (`feet_together` / ≤ 10 cm heels / 5 cm malleoli) show nominally larger `cop_rms_ml` (`GMR = 1.612`, $p_{\text{HKSJ}} = 0.0182$, $q_{\text{BH}} = 0.0638$), `cop_ellipse_area_95` (`GMR = 1.825`, $p_{\text{HKSJ}} = 0.0157$, $q_{\text{BH}} = 0.0638$), and `cop_ml_ap_ratio` (`GMR = 1.531`, $p_{\text{HKSJ}} = 0.0437$, $q_{\text{BH}} = 0.1021$), while the AP interval (`GMR = 1.032 [0.865, 1.232]`, $p = 0.6912$) is wide and does not establish statistical equivalence. Crucially:
   - None of the 7 outcomes survive Benjamini–Hochberg FDR $q < 0.05$.
   - Excluding `laboissiere16` (whose COP AP/ML axis assignment is unverified in `harmonization_map.json`) leaves `cop_rms_ml` nominally associated (`GMR = 1.409`, $p = 0.0324$) and attenuates `cop_ml_ap_ratio` to `GMR = 1.282` ($p = 0.0609$).
   - Moving `lions16` (11 cm heels) across the 10 cm boundary attenuates `cop_rms_ml` to `GMR = 1.383` ($p = 0.1465$).
   - In the broader 20 s cohort (`k = 11`), the stance-width association does not replicate (`cop_rms_ml GMR = 1.313`, $p = 0.2306$; LODO AUC = `0.433`), in part because `boari21` (Parkinson's disease on the 10 cm BMClab template) exhibits low ML RMS (`1.13 mm`).
2. **Classifier discrimination falls toward chance as the held-out unit grows.** On `healthy_community_30s` stance width, the participant-level AUC of Logistic L2 is `0.759` under repeated naive 5-fold subject CV, `0.633` under LODO, and `0.568` under LOLO (with `santos16` and `santos17` held out together as one laboratory family). These three values use the same evaluation unit and are directly comparable; the dataset-level and laboratory-level AUCs in the table above (`0.792`, `0.667`) are computed over held-out group means and are not. The features therefore separate stance categories within the pooled sample but generalize poorly to unseen laboratories. That is what would be expected if the classifier relied on dataset-specific characteristics, although this comparison alone does not establish it. The exact Mann–Whitney $p$-values in the table treat cross-validated group scores as independent, which they are not (training sets overlap), so they are descriptive only.
3. **Verbal instruction (`still_as_possible` vs. `explicit_relaxed` / `quiet_unspecified`) is largely confounded with stance and lab across studies.** The nominal `cop_ml_ap_ratio` difference (`GMR = 1.619`, $p = 0.0311$, $q_{\text{BH}} = 0.218$) reflects that 3 of 4 `still_as_possible` datasets also use narrow stance, and restricting to explicitly stated relaxed cues (`hagio19`, `engel25`, $k = 6$) leaves wide intervals (`cop_f_mean_ap GMR = 1.183 [0.986, 1.419]`, $p = 0.0622$). Descriptively, `mangalam25` — the sole study that explicitly withheld postural instructions (and also used unconstrained self-selected stance over 5-min trials) — shows `cop_ellipse_area_95 = 457.0 mm²`, which is **2.0–8.0×** the individual geometric means of instructed healthy/community studies (`56.9–230.0 mm²`), a striking single-study observation that cannot be disentangled from self-selected foot placement or lab protocol without within-study manipulation.
4. **Substantial residual heterogeneity remains across laboratories ($I^2_{\text{res}} = 52\%\text{–}99\%$).** Even after matching trial duration (`30 s` opening window), vision (`open`), surface (`rigid`), and task baseline, the study means still vary more than their sampling variances would predict after adjustment for the protocol moderator. Multi-dataset pooling should therefore always report random-effects intervals and sensitivity analyses (see `ihds_balance.assess_cohort_confidence()`).

Reproduce all numbers with:

```sh
uv run python benchmarks/analyze_protocol_effects.py
```

Machine-readable summary (including provenance digests and all S1–S5 sensitivity tables): [benchmarks/results/protocol_effects_summary.json](../benchmarks/results/protocol_effects_summary.json). Interactive walkthrough with plots: [examples/06_protocol_instruction_and_foot_placement.py](../examples/06_protocol_instruction_and_foot_placement.py).
