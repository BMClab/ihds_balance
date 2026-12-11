# Quiet-Standing Protocol Metadata & Effect on Harmonized Postural Sway

*Generated: 2026-12-11 · Reproducible script: [benchmarks/analyze_protocol_effects.py](../benchmarks/analyze_protocol_effects.py) · Structured catalog: [catalog/protocol_metadata.json](../catalog/protocol_metadata.json)*

---

## 1. Protocol Compilation Across All 26 Datasets

Two experimental factors known to influence quiet-standing posturography—(1) the **verbal postural instruction** given to participants and (2) **foot placement / stance-width control**—were extracted verbatim from the primary peer-reviewed articles, dataset documentation (`InformationData.pdf`), and official repository `README.md` files for all 26 included IHDS Balance datasets (`17` Harmonized, `9` Integrated only; `NR` = not explicitly reported in the primary source).

| # | Dataset | Stage | Instruction class | Verbal instruction, arms, and visual target | Foot-placement class | Stance width & footwear details |
|---:|---|---|---|---|---|---|
| 1 | `priplata03` | Integrated | `relaxed_quiet` | Quiet standing, eyes closed, arms at sides; subsensory vibrating insoles. | `unreported` | **NR** (shod, wearing gel vibrating insoles). |
| 2 | `audiffren16` | **Harmonized** | `relaxed_quiet` | Upright stance, arms at sides (25 s EO, 25 s EC); no stillness-maximization cue or visual target reported. | `self_selected` | Shoes removed; most comfortable position **not exceeding shoulder width** (Wii Balance Board). |
| 3 | `funato16` | **Harmonized** | `relaxed_quiet` | Hold posture for 360 s, eyes closed, **arms crossed on chest**, ear protection (fixed or rotational floor). | `shoulder_width_approx` | Legs open to **shoulder width** (footwear **NR**). |
| 4 | `laboissiere16` | **Harmonized** | `still_as_possible` | Stand **as still as possible**, arms relaxed at sides; EO fixating vertical line at **1.5 m** (also EC). | `feet_together` | **Barefoot**, **feet close together** (`0 cm`), aligned along AP axis. |
| 5 | `lions16` | **Harmonized** | `still_as_possible` | Stand **as still as possible**, arms along body; PC screen at **60 cm** at eye height (free-viewing or visual search; static or mobile platform). | `standardized_template` | Marked footprints: **11 cm** between heels, **30°** angle (footwear **NR**). |
| 6 | `santos16` | **Harmonized** | `still_as_possible` | Stand barefoot **as still as possible**, arms at sides; **5 cm** black circular target at eye height **3 m** ahead (EO/EC × rigid/foam). | `standardized_template` | **Barefoot**, marked lines: **10 cm** heels apart, **20°** angle. |
| 7 | `santos17` | **Harmonized** | `still_as_possible` | Same protocol as `santos16`: barefoot, standing **as still as possible**, arms at sides; **5 cm** black target **4.35 m** ahead (EO/EC × rigid/foam). | `standardized_template` | **Barefoot**, marked lines: **10 cm** heels apart, **20°** angle. |
| 8 | `kerkman18` | Integrated | `still_as_possible` | Instructed to **stand still** keeping COP inside base of support, knees flexed **10°**; no-pointing has arms at sides looking at **25 cm²** target **2.25 m** ahead (also laser pointing). | `standardized_template` | **Barefoot**, feet aligned with **hip joints** (rigid block or 1-DOF AP/ML balance board). |
| 9 | `hagio19` | **Harmonized** | `relaxed_quiet` | QSt: asked to **relax and maintain an upright stance**, EO, arms at sides, target at eye level **1.5 m** ahead (MASt adds mental arithmetic). | `standardized_template` | **Barefoot**, feet **parallel** at **15 cm** inter-heel distance. |
| 10 | `wang20` | **Harmonized** | `task_constrained` | **Arms crossed on chest**, horizontal eye-level target, keep balance without stepping and feel free to bend trunk (5 min quiet baseline `Q1` & `Q2`). | `shoulder_width_approx` | **Barefoot**, stance width similar to **shoulder width** (participants 3–8). |
| 11 | `aprigio21` | **Harmonized** | `relaxed_quiet` | Stare at **5 cm** circle **3 m** ahead at eye level (120 s pre-/post-fatigue; no explicit stillness-maximization or arm instruction reported). | `standardized_template` | **Barefoot**, **15°** angle and **5 cm** between medial malleoli. |
| 12 | `bargiotas21` | **Harmonized** | `relaxed_quiet` | Maintain upright position, arms at sides, EO (25 s) and EC (25 s); no stillness-maximization cue or target reported. | `unreported` | Shoes removed; foot width/angle **NR** in paper *(same clinical WBB protocol group as `audiffren16`)*. |
| 13 | `boari21` | **Harmonized** | `still_as_possible` | Follows `santos16`: stand barefoot **as still as possible**, arms at sides; **5 cm** black target at eye height **3 m** ahead (EO/EC × rigid/foam, ON/OFF medication). | `standardized_template` | **Barefoot**, marked lines: **10 cm** heels apart, **20°** angle. |
| 14 | `streepey21` | **Harmonized** | `relaxed_quiet` | Stand barefoot wearing Oculus Rift VR headset, head looking forward, hands by sides (static VR, moving VR, or EC × 4 audio conditions; no stillness-maximization cue reported). | `shoulder_width_approx` | **Barefoot**, feet **shoulder-width apart** in neutral position. |
| 15 | `maudsleybarton23` | Integrated | `relaxed_quiet` | Quiet standing: *"Stand feet close together, eyes open/closed, and arms by your side"* (20 s, firm/foam; also semi-tandem, tandem, single-leg; target **NR**). | `feet_together` | **Feet close together** in quiet standing (footwear **NR**). |
| 16 | `engel25` | **Harmonized** | `relaxed_quiet` | Stand quietly and **relaxed** with arms hanging loosely at sides (30 s, EO), fixating target at far end of static 3D VR tunnel. | `shoulder_width_approx` | No shoes; **about shoulder-width apart**, approximately **parallel**. |
| 17 | `mangalam25` | **Harmonized** | `no_postural_instruction` | **Explicitly no specific postural instructions** (to avoid influencing attention/strategies); on wobble board only keep edges off force plate (5 min, with/without laser TMT). | `self_selected` | **Barefoot**, unconstrained self-selected foot placement. |
| 18 | `oreilly25` | Integrated | `task_constrained` | Maintain frontal balance board parallel to floor as best as possible (30 s), focusing at eye-level dot on wall (< 5 m; arms **NR**). | `unreported` | **NR** (standing on Lafayette Model 16130 stability platform). |
| 19 | `cherian26` | **Harmonized** | `unreported` | mCTSIB standing balance (EO/EC × firm/foam); exact verbal instruction, arms, and target **NR** in dataset README. | `unreported` | **NR** in dataset README. |
| 20 | `copeland26` | Integrated | `task_constrained` | One-Legged Stand Test in yoga tree pose, **arms held overhead** throughout capture; reattempt if foot touches down. | `single_leg` | **Single-leg stance** starting with one foot per force plate (footwear **NR**). |
| 21 | `fukuchi26` | Integrated | `unreported` | 10 s barefoot quiet standing on Zebris pressure platform; verbal instruction, arms, and target **NR** in public repository README. | `unreported` | **Barefoot**; foot-position control **NR** in public README. |
| 22 | `jensenius26` | Integrated | `relaxed_quiet` | Verbatim script: *"stand ... in a relaxed, comfortable position with your arms at the sides ... Try to remain in this neutral position."* White cross at **3.4 m**; **explicitly no instruction to stand still**. | `self_selected` | Relaxed, comfortable self-selected placement on Wii Balance Board (footwear **NR** in text). |
| 23 | `lau26` | **Harmonized** | `relaxed_quiet` | Stood quietly for 120 s (EO/EC) with **arms crossed over chest** (stillness cue and target **NR**). | `standardized_template` | Standardized per McIlroy & Maki (1997): heels at **11% of height**, **14°** outward angle (footwear **NR**). |
| 24 | `leeuwis26` | **Harmonized** | `task_constrained` | Baseline (3 min): stood quietly with **even weight distribution**, enforced by an auditory warning if COP drifted beyond ±1/8 stance width (arms/target **NR**). | `standardized_template` | Ankle-joint centers aligned to **hip width** (**0.532 × inter-trochanteric distance**) on midline (footwear **NR**). |
| 25 | `oslo_standstill26` | Integrated | `still_as_possible` | Competition with monetary prize: stand **as still as possible** (6–8 min, silence + music); free body posture, all facing same direction. | `edition_dependent` | Free posture on floor spots (2012, 2015, 2019, 2022, 2024); **standardized foot position** in **2017 & 2018** (footwear **NR**). |
| 26 | `wang26` | Integrated | `unreported` | Static standing EO/EC in 5-task sequence starting seated; stillness, arm, and gaze instructions **NR**. | `self_selected` | Feet placed flat and **naturally** on plantar pressure mat (footwear **NR**). |

---

## 2. Empirical Evaluation on the Harmonized Dataset

To test whether verbal instruction and foot placement measurably alter postural sway—while controlling for recording duration, surface, vision, secondary tasks, and repeated trials—we restricted the harmonized 2D-COP datasets to **baseline quiet standing on a rigid surface with eyes open** (excluding fatigue, cognitive dual tasks, visual search, moving VR, music, and laser TMT), equalized all signals via `ihds.compute_windowed_features()`, deduplicated confirmed overlaps (`pool_include=True`), and aggregated to one median row per unique participant:

- **Primary clean cohort (`healthy_community_30s`):** `11` datasets, `438` healthy/community adults (`clinical_group ∈ {healthy, community_adult}`), exact **`30 s`** window.
- **Broad sensitivity cohort (`all_adults_20s`):** `14` datasets, `708` adults (adding elderly fallers/nonfallers and Parkinson's/Parkinsonian cohorts), exact **`20 s`** window.

### 2.1 Dataset-level geometric means (`healthy_community_30s`, exact `30 s` EO rigid baseline)

| Dataset | Instruction | Foot placement | Stance width | $n$ | `RMS_AP` (mm) | `RMS_ML` (mm) | `ML/AP` ratio | `Area95` (mm²) | `Vel2D` (mm/s) | `f_mean_AP` (Hz) | `f_mean_ML` (Hz) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `laboissiere16` | `still_as_possible` | `feet_together` | `narrow` | 67 | 3.32 | **3.86** | **1.162** | 230.0 | 12.51 | 0.364 | 0.337 |
| `santos16` | `still_as_possible` | `standardized_template` | `narrow` | 147 | 3.81 | 2.41 | 0.617 | 165.8 | 9.68 | 0.391 | 0.399 |
| `santos17` | `still_as_possible` | `standardized_template` | `narrow` | 42 | 4.04 | 2.58 | 0.675 | 183.9 | 10.20 | 0.364 | 0.379 |
| `aprigio21` | `relaxed_quiet` | `standardized_template` | `narrow` | 40 | 4.05 | 1.85 | 0.457 | 124.0 | 5.25 | 0.248 | 0.244 |
| `lions16` | `still_as_possible` | `standardized_template` | `medium_std` | 12 | 2.79 | 1.32 | 0.479 | 56.9 | 4.98 | 0.321 | 0.351 |
| `hagio19` | `relaxed_quiet` | `standardized_template` | `medium_std` | 14 | 4.13 | 1.58 | 0.385 | 105.2 | 7.96 | 0.306 | 0.520 |
| `leeuwis26` | `task_constrained` | `standardized_template` | `medium_std` | 20 | 3.51 | 1.71 | 0.487 | 109.7 | 7.55 | 0.319 | 0.394 |
| `engel25` | `relaxed_quiet` | `shoulder_width_approx` | `shoulder` | 15 | 3.79 | 1.80 | 0.480 | 93.9 | 9.61 | 0.317 | 0.419 |
| `streepey21` | `relaxed_quiet` | `shoulder_width_approx` | `shoulder` | 28 | 4.27 | 2.18 | 0.512 | 164.8 | 11.47 | 0.369 | 0.453 |
| `wang20` | `task_constrained` | `shoulder_width_approx` | `shoulder` | 5 | 3.37 | 1.19 | 0.355 | 70.9 | 17.72 | 0.317 | 1.557 |
| `mangalam25` | `no_postural_instruction` | `self_selected` | `self_selected` | 48 | **6.43** | **3.81** | 0.595 | **457.0** | 12.06 | 0.295 | 0.356 |

### 2.2 Dataset-level REML + HKSJ Meta-Regression

| Cohort | Contrast | Feature | $k$ (pos vs. neg) | Geometric Mean Ratio [95% CI] | $p_{\text{HKSJ}}$ | Residual $I^2$ |
|---|---|---|---:|---:|---:|---:|
| `healthy_community_30s` | **Stance width:** `narrow` (≤10 cm / together) vs. `wider` (medium / shoulder) | `cop_rms_ml` | 10 (4 vs. 6) | **1.612 [1.111, 2.339]** | **0.0182** | 92.6% |
| `healthy_community_30s` | **Stance width:** `narrow` vs. `wider` | `cop_ml_ap_ratio` | 10 (4 vs. 6) | **1.531 [1.015, 2.308]** | **0.0437** | 95.6% |
| `healthy_community_30s` | **Stance width:** `narrow` vs. `wider` | `cop_ellipse_area_95` | 10 (4 vs. 6) | **1.825 [1.159, 2.873]** | **0.0157** | 80.5% |
| `healthy_community_30s` | **Stance width:** `narrow` vs. `wider` | `cop_rms_ap` | 10 (4 vs. 6) | 1.032 [0.865, 1.232] | 0.6912 | 67.0% |
| `healthy_community_30s` | **Instruction:** `still_as_possible` vs. `relaxed_quiet` | `cop_rms_ap` | 8 (4 vs. 4) | 0.888 [0.731, 1.078] | 0.1843 | 69.1% |
| `healthy_community_30s` | **Instruction:** `still_as_possible` vs. `relaxed_quiet` | `cop_f_mean_ap` | 8 (4 vs. 4) | 1.187 [0.943, 1.495] | 0.1189 | 87.8% |
| `all_adults_20s` | **Instruction:** `still_as_possible` vs. `relaxed_quiet` | `cop_rms_ap` | 11 (5 vs. 6) | 0.739 [0.579, 0.944] | 0.0208* | 89.7% |
| `all_adults_20s` | **Foot control:** `standardized/together` vs. `approx/free` | `cop_rms_ap` | 13 (8 vs. 5) | 0.716 [0.577, 0.888] | 0.0057* | 80.2% |

*\*Confounded in `all_adults_20s` by cohort age/pathology (`audiffren16` and `bargiotas21` are ~79–80 y clinical/elderly cohorts in the `relaxed_quiet` / `self_selected` group).*

### 2.3 Logistic Regression & CART Decision Trees: LODO CV vs. Naive 5-Fold Subject CV

Models used standardized log-features (`cop_rms_ap`, `cop_rms_ml`, `cop_ml_ap_ratio`, `cop_ellipse_area_95`, `cop_mean_vel_2d`, `cop_f_mean_ap`, `cop_f_mean_ml`) with equal dataset + class balancing.

| Cohort | Task | Model | LODO Subject AUC (bAcc) | LODO Dataset AUC (bAcc) | Naive 5-Fold Subject AUC (bAcc) | Key Predictors |
|---|---|---|---:|---:|---:|---|
| `healthy_community_30s` | **Stance width:** `narrow` vs. `wider` ($k=10$, $n=390$) | Logistic L2 | **0.630** (0.577) | **0.792** (0.708) | 0.749 (0.694) | `+Area95`, `-f_mean_ML`, `+f_mean_AP`, `+ML/AP` |
| `healthy_community_30s` | **Stance width:** `narrow` vs. `wider` | CART (depth 2) | 0.512 (0.591) | **0.708** (0.625) | 0.671 (0.628) | 100% ML features (`RMS_ML` 56%, `f_mean_ML` 31%, `ML/AP` 14%) |
| `healthy_community_30s` | **Instruction:** `still_as_possible` vs. `relaxed_quiet` ($k=8$, $n=365$) | Logistic L2 | 0.519 (0.519) | 0.562 (0.625) | **0.765** (0.674) | Naive CV inflated by lab/stance confounding |
| `healthy_community_30s` | **Instruction:** `still_as_possible` vs. `relaxed_quiet` | CART (depth 2) | 0.485 (0.451) | 0.562 (0.500) | **0.734** (0.689) | Split on `ML/AP` (95% importance = stance proxy) |
| `all_adults_20s` | **Instruction:** `still_as_possible` vs. `relaxed_quiet` ($k=11$, $n=635$) | CART (depth 2) | 0.659 (0.686) | 0.833 (0.800) | 0.716 (0.680) | `RMS_AP ≤ 4.75 mm` (74%), `ML/AP` (26%) — age-confounded |
| `all_adults_20s` | **Foot control:** `std/together` vs. `approx/free` ($k=13$, $n=585$) | Logistic L2 | 0.637 (0.616) | 0.850 (0.675) | 0.753 (0.706) | `-Vel2D`, `+f_mean_AP`, `-RMS_AP` |

---

## 3. Key Scientific Takeaways

1. **Stance width produces a clear, biomechanically specific shift in mediolateral sway:** In healthy/community adults matched to exact `30 s` EO rigid trials ($k=10$, $n=390$), narrow stances (`feet_together` or `≤ 10 cm` heel spacing) exhibit **+61% higher `cop_rms_ml`** ($p_{\text{HKSJ}}=0.018$), **+53% higher `ML/AP` ratio** ($p_{\text{HKSJ}}=0.044$), and **+83% larger `cop_ellipse_area_95`** ($p_{\text{HKSJ}}=0.016$), while **`cop_rms_ap` is completely unchanged** (`GMR = 1.032`, $p_{\text{HKSJ}}=0.691$). A class-balanced L2 logistic regression ranks unseen laboratories by stance width with **LODO dataset AUC = `0.792`**, and a depth-2 CART tree splits exclusively on ML sway metrics (`cop_rms_ml`, `cop_f_mean_ml`, `cop_ml_ap_ratio`; **LODO dataset AUC = `0.708`**).
2. **Omitting postural instructions dramatically amplifies sway (`mangalam25`), whereas `still_as_possible` vs. `relaxed_quiet` is subtler and easily confounded:** Healthy young adults in `mangalam25` (explicitly given *no* postural instructions and free foot placement) show a `30 s` geometric-mean ellipse area of **`457 mm²`** (`RMS_AP = 6.43 mm`), roughly **3–4× larger** than instructed healthy cohorts (`57–184 mm²`). Between `still_as_possible` and `relaxed_quiet` in healthy/community adults ($k=8$), directionality matches stiffening (`RMS_AP` `GMR = 0.888`, `f_mean_AP` `GMR = 1.187`), but does not reach dataset-level significance ($p > 0.11$) and fails to generalize across unseen labs under LODO CV (`AUC = 0.49–0.56`).
3. **Why LODO CV is mandatory for protocol-effect classification:** For `still_as_possible` vs. `relaxed_quiet` in healthy adults, naive 5-fold subject CV achieved `AUC = 0.765` (logistic) and `0.734` (CART)—nearly **+0.25 AUC higher** than honest LODO CV (`0.519` and `0.485`)—because subject-level folds leaked laboratory and stance-width identity (`ML/AP` ratio took 94.6% of tree importance).
4. **Large residual heterogeneity persists ($I^2_{\text{res}} = 67\%\text{–}98\%$):** Even after controlling for vision, surface, window length, clinical status, and stance width, large inter-study variance remains—underscoring the need for random-effects pooling (`assess_cohort_confidence`) and LODO validation (`leave_one_dataset_out`) in multi-dataset posturography.
