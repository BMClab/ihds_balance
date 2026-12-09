"""CINeMA/GRADE-inspired IPD dataset and pooled-cohort confidence assessment.

Inspired by Nikolakopoulou et al. (2020; CINeMA, PLOS Medicine 17:e1003082) and
Julienne, Verbecque & Besnard (2024; Frontiers in Human Neuroscience 18:1498107),
adapted transparently for Individual Participant Data (IPD) biomechanical posturography
(not a formal clinical intervention network meta-analysis).

Key statistical & methodological guarantees:
- Enforces single-stratum pooling by default (``strata=("vision", "surface")``) so
  heterogeneous experimental conditions are never silently averaged together.
- Enforces cross-dataset participant independence (rejecting unresolved overlap groups
  by default or explicitly deduplicating via ``pool_include``).
- Primary random-effects estimator: **REML** for between-dataset variance ``tau^2`` with
  **modified Hartung-Knapp-Sidik-Jonkman (HKSJ)** confidence intervals (``q* = max(1, q)``;
  IntHout et al., 2014; Röver et al., 2015), with DerSimonian-Laird (``"dl"``) retained
  as an explicit sensitivity option.
- Scale-invariant within-dataset variance handling (no absolute variance floor).
- CINeMA-inspired domain ratings using ``tau / sigma_within`` for heterogeneity,
  analysis-scale precision for imprecision, contributing-cohort subject-weighted
  indirectness from original ``clinical_group`` labels, and explicit ``"not_assessed"``
  whenever data or metadata are unavailable.
- Direct (paired within-dataset) vs. anchored indirect (Bucher common-comparator) coherence
  comparison using jointly estimated variance ``SE_dir^2 + SE_ind^2``. Unanchored single-level
  cohort differences (with no shared comparator) are reported descriptively and rated
  ``"not_assessed"`` rather than assigned an inferential coherence grade.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from scipy import optimize, stats

from ihds_balance import _resources
from ihds_balance import data as ihds_data
from ihds_balance import features as feat
from ihds_balance import query

ConcernLevel = Literal["no_concerns", "some_concerns", "major_concerns", "not_assessed"]


@dataclass(frozen=True)
class ContrastConsistencyReport:
    """Direct (paired within-dataset) vs. anchored indirect (common-comparator) contrast coherence report.

    Unanchored between-study differences from single-level datasets (no common comparator) are
    confounded by baseline/case-mix differences and are therefore reported descriptively
    (``unanchored_between_study_diff``) with ``indirect_available=False`` and ``concern="not_assessed"``.
    """

    contrast_col: str
    level_a: str
    level_b: str
    n_datasets_direct: int
    n_datasets_indirect_a: int
    n_datasets_indirect_b: int
    direct_diff: float
    direct_se: float
    direct_ci95: tuple[float, float]
    direct_i2_pct: float
    indirect_available: bool
    indirect_diff: float
    indirect_se: float
    discrepancy: float
    z_stat: float
    p_value: float
    case_mix_crude_diff: float
    concern: ConcernLevel
    indirect_anchored: bool = False
    anchor_level: str | None = None
    unanchored_between_study_diff: float = float("nan")
    note: str = ""


@dataclass(frozen=True)
class CohortConfidenceReport:
    """CINeMA/GRADE-inspired IPD statistical confidence report for a pooled cohort feature."""

    feature_col: str
    log_scale: bool
    estimate_kind: Literal["mean", "geometric_mean"]
    tau2_method: Literal["reml", "dl"]
    n_datasets: int
    n_unique_persons: int
    n_subjects: int
    n_records: int
    pooled_estimate: float
    ci95: tuple[float, float]
    pi95: tuple[float, float]
    pi95_reliable: bool
    se_analysis_scale: float
    hksj_q_star: float
    tau2_analysis_scale: float
    tau_over_within_sd: float
    within_sd_analysis_scale: float
    q_stat: float
    q_pvalue: float
    i2_pct: float
    n_eff_datasets: float
    max_dataset_weight_pct: float
    lodo_range: tuple[float, float]
    lodo_max_shift_pct: float
    indirectness_metrics: dict[str, Any]
    domain_concerns: dict[str, ConcernLevel]
    dataset_table: pl.DataFrame
    contrast_consistency: ContrastConsistencyReport | None = None
    excluded_datasets: tuple[str, ...] = ()


def _summarize_axis_polarity(cfg: Mapping[str, Any] | None, *, modality: str = "auto") -> tuple[str, str, bool]:
    """Return ``(axis_confidence, polarity_confidence, is_ap_only)`` for COP, falling back to CoM/GRF for non-COP studies."""
    if not isinstance(cfg, Mapping):
        return "not_harmonized", "not_harmonized", False
    if modality == "auto":
        mod_cfg = None
        for cand in ("cop", "com", "grf"):
            if isinstance(cfg.get(cand), Mapping):
                mod_cfg = cfg[cand]
                break
    else:
        mod_cfg = cfg.get(modality) if isinstance(cfg.get(modality), Mapping) else None
    if not isinstance(mod_cfg, Mapping):
        return "missing", "missing", False
    ap = mod_cfg.get("ap") if isinstance(mod_cfg.get("ap"), Mapping) else {}
    ml = mod_cfg.get("ml") if isinstance(mod_cfg.get("ml"), Mapping) else None
    ap_ax = str(ap.get("axis_confidence") or "unverified")
    ap_pol = str(ap.get("polarity_confidence") or "unverified")
    if ml is None:
        return f"ap_only:{ap_ax}", f"ap_only:{ap_pol}", True
    ml_ax = str(ml.get("axis_confidence") or "unverified")
    ml_pol = str(ml.get("polarity_confidence") or "unverified")
    rank = {"verified": 3, "inferred": 2, "assumed_positive": 2, "unverified": 1}
    ax = ap_ax if rank.get(ap_ax, 0) <= rank.get(ml_ax, 0) else ml_ax
    pol = ap_pol if rank.get(ap_pol, 0) <= rank.get(ml_pol, 0) else ml_pol
    return ax, pol, False


def _opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def dataset_confidence_table(
    data: ihds_data.HarmonizedDataset | None = None,
    *,
    harmonized_only: bool = True,
    repo_root: Path | None = None,
) -> pl.DataFrame:
    """Return an objective metrological, metadata, and provenance confidence table per dataset."""
    root = _resources.optional_repo_root(repo_root)
    cat = _resources.read_registry_json("datasets.json", repo_root=repo_root)
    hmap = _resources.read_registry_json("harmonization_map.json", repo_root=repo_root)
    ov_doc = _resources.read_registry_json("participant_overlap.json", repo_root=repo_root)

    harm_cfg = hmap.get("harmonized_datasets") or {}
    confirmed_ds: set[str] = set()
    for pair in ov_doc.get("confirmed_overlaps") or []:
        confirmed_ds.update(str(x) for x in (pair.get("datasets") or []))
    unassessed_ds: set[str] = set()
    for pair in ov_doc.get("unassessed_pairs") or []:
        unassessed_ds.update(str(x) for x in (pair.get("datasets") or []))

    rec_df: pl.DataFrame | None = None
    sub_df: pl.DataFrame | None = None
    if data is not None:
        rec_df = data.records
        sub_df = data.subjects
    elif root is not None and (root / "data" / "harmonized" / "metadata.json").is_file():
        h = ihds_data.load_harmonized(source=root / "data" / "harmonized", repo_root=root)
        rec_df = h.records
        sub_df = h.subjects
    else:
        try:
            h = ihds_data.load_harmonized(source="local", repo_root=root)
            rec_df = h.records
            sub_df = h.subjects
        except FileNotFoundError:
            pass

    rows: list[dict[str, Any]] = []
    for entry in cat["datasets"]:
        if entry.get("status") != "included":
            continue
        ds_id = str(entry["id"])
        in_harm = ds_id in harm_cfg
        if harmonized_only and not in_harm:
            continue

        ax_conf, pol_conf, is_ap_only = _summarize_axis_polarity(harm_cfg.get(ds_id))
        ax_base = ax_conf.split(":", 1)[-1]
        pol_base = pol_conf.split(":", 1)[-1]
        has_confirmed_ov = ds_id in confirmed_ds
        has_unassessed_ov = ds_id in unassessed_ds

        n_subj: int | None = None
        n_rec: int | None = None
        fs_min: float | None = None
        fs_max: float | None = None
        upsampled_pct: float | None = None
        prefilt_pct: float | None = None
        dur_min: float | None = None
        dur_max: float | None = None
        cop_2d_pct: float | None = None
        grf_3d_pct: float | None = None
        com_pct: float | None = None
        age_pct: float | None = None
        sex_pct: float | None = None
        height_pct: float | None = None
        mass_pct: float | None = None
        healthy_pct: float | None = None
        community_pct: float | None = None
        clinical_pct: float | None = None
        unknown_health_pct: float | None = None

        has_data = in_harm and rec_df is not None and sub_df is not None
        if has_data:
            assert rec_df is not None and sub_df is not None
            r_ds = rec_df.filter(pl.col("dataset") == ds_id)
            s_ds = query.add_health_status(sub_df.filter(pl.col("dataset") == ds_id), healthy_includes_community=False)
            n_rec = r_ds.height
            n_subj = s_ds.height
            if n_rec > 0:
                fs_min = _opt_float(r_ds["native_fs_hz"].min())
                fs_max = _opt_float(r_ds["native_fs_hz"].max())
                up_m = _opt_float(r_ds["is_upsampled"].mean())
                upsampled_pct = 100.0 * up_m if up_m is not None else None
                # Actual vocabulary: skipped_upstream_lpf_10hz, skipped_upstream_lpf_7.94hz, etc.
                pf_m = _opt_float(r_ds["cop_lpf_status"].cast(pl.Utf8).str.starts_with("skipped_upstream_lpf").mean())
                prefilt_pct = 100.0 * pf_m if pf_m is not None else None
                dur_min = _opt_float(r_ds["duration_s"].min())
                dur_max = _opt_float(r_ds["duration_s"].max())
                c2_m = _opt_float(r_ds["has_cop_2d"].mean())
                cop_2d_pct = 100.0 * c2_m if c2_m is not None else None
                g3_m = _opt_float(r_ds["has_grf_3d"].mean())
                grf_3d_pct = 100.0 * g3_m if g3_m is not None else None
                cm_m = _opt_float(r_ds["has_com"].mean())
                com_pct = 100.0 * cm_m if cm_m is not None else None
            if n_subj > 0:
                ag_m = _opt_float((s_ds["age_years"].is_not_null() & s_ds["age_years"].is_finite()).mean())
                age_pct = 100.0 * ag_m if ag_m is not None else None
                sx_m = _opt_float(s_ds["sex"].is_not_null().mean())
                sex_pct = 100.0 * sx_m if sx_m is not None else None
                ht_m = _opt_float((s_ds["height_m"].is_not_null() & s_ds["height_m"].is_finite()).mean())
                height_pct = 100.0 * ht_m if ht_m is not None else None
                ms_m = _opt_float((s_ds["mass_kg"].is_not_null() & s_ds["mass_kg"].is_finite()).mean())
                mass_pct = 100.0 * ms_m if ms_m is not None else None
                hl_m = _opt_float((s_ds["health_status"] == "healthy").mean())
                healthy_pct = 100.0 * hl_m if hl_m is not None else None
                co_m = _opt_float((s_ds["health_status"] == "community").mean())
                community_pct = 100.0 * co_m if co_m is not None else None
                cl_m = _opt_float((s_ds["health_status"] == "clinical").mean())
                clinical_pct = 100.0 * cl_m if cl_m is not None else None
                un_m = _opt_float((s_ds["health_status"] == "unknown").mean())
                unknown_health_pct = 100.0 * un_m if un_m is not None else None

        if not in_harm:
            sig_concern: str = "not_harmonized"
            coord_concern: str = "not_harmonized"
            meta_concern: str = "not_harmonized"
        else:
            # Coordinate domain is evaluable directly from harmonization_map.json
            if "unverified" in (ax_base, pol_base):
                coord_concern = "major_concerns"
            elif ax_base == "verified" and pol_base == "verified" and not is_ap_only:
                coord_concern = "no_concerns"
            else:
                coord_concern = "some_concerns"

            if not has_data or not n_rec:
                sig_concern = "not_assessed"
            elif (fs_min is not None and fs_min < 50.0) or (cop_2d_pct is not None and cop_2d_pct < 100.0):
                sig_concern = "major_concerns"
            elif (fs_min is not None and fs_min < 100.0) or (prefilt_pct is not None and prefilt_pct > 0.0):
                sig_concern = "some_concerns"
            else:
                sig_concern = "no_concerns"

            if not has_data or not n_subj:
                meta_concern = "not_assessed"
            elif (age_pct is not None and age_pct == 0.0) or (sex_pct is not None and sex_pct == 0.0):
                meta_concern = "major_concerns"
            elif (
                (age_pct is not None and age_pct < 95.0)
                or (sex_pct is not None and sex_pct < 95.0)
                or (height_pct is not None and height_pct < 95.0)
            ):
                meta_concern = "some_concerns"
            else:
                meta_concern = "no_concerns"

        if has_confirmed_ov:
            indep_concern: ConcernLevel = "major_concerns"
        elif has_unassessed_ov:
            indep_concern = "some_concerns"
        else:
            indep_concern = "no_concerns"

        rows.append(
            {
                "dataset": ds_id,
                "in_harmonized": in_harm,
                "n_subjects": n_subj,
                "n_records": n_rec,
                "axis_confidence": ax_conf,
                "polarity_confidence": pol_conf,
                "native_fs_hz_min": fs_min,
                "native_fs_hz_max": fs_max,
                "upsampled_pct": upsampled_pct,
                "pre_filtered_pct": prefilt_pct,
                "duration_min_s": dur_min,
                "duration_max_s": dur_max,
                "has_cop_2d_pct": cop_2d_pct,
                "has_grf_3d_pct": grf_3d_pct,
                "has_com_pct": com_pct,
                "age_completeness_pct": age_pct,
                "sex_completeness_pct": sex_pct,
                "height_completeness_pct": height_pct,
                "mass_completeness_pct": mass_pct,
                "screened_healthy_pct": healthy_pct,
                "community_unscreened_pct": community_pct,
                "clinical_pct": clinical_pct,
                "unknown_health_pct": unknown_health_pct,
                "has_article_doi": bool(entry.get("doi_article")),
                "has_data_doi": bool(entry.get("doi_data")),
                "has_confirmed_overlap": has_confirmed_ov,
                "has_unassessed_lab_overlap": has_unassessed_ov,
                "signal_domain_concern": sig_concern,
                "coordinate_domain_concern": coord_concern,
                "metadata_domain_concern": meta_concern,
                "independence_domain_concern": indep_concern,
            }
        )
    if not rows:
        return pl.DataFrame({"dataset": pl.Series([], dtype=pl.Utf8)})
    return pl.DataFrame(rows).sort("dataset")


def _estimate_tau2_reml(means: np.ndarray, variances: np.ndarray) -> float:
    """Exact strictly scale-invariant Restricted Maximum Likelihood (REML) estimator for ``tau^2 >= 0``."""
    k = len(means)
    if k < 2:
        return float("nan")
    # Normalize to dimensionless O(1) scale so optimizer bounds & tolerances are 100% invariant to unit rescaling
    scale_ref = float(np.var(means, ddof=1)) + float(np.mean(variances))
    if scale_ref <= 0.0:
        return 0.0
    m0 = float(np.mean(means))
    y_norm = (means - m0) / math.sqrt(scale_ref)
    v_norm = variances / scale_ref

    def neg_reml_ll(tau2_n: float) -> float:
        w = 1.0 / (v_norm + tau2_n)
        sw = float(np.sum(w))
        mu = float(np.sum(w * y_norm) / sw)
        resid = y_norm - mu
        return 0.5 * (float(np.sum(np.log(v_norm + tau2_n))) + math.log(sw) + float(np.sum(w * resid * resid)))

    res = optimize.minimize_scalar(neg_reml_ll, bounds=(0.0, 100.0), method="bounded", options={"xatol": 1e-12})
    tau2_n = float(res.x)
    if neg_reml_ll(0.0) <= neg_reml_ll(tau2_n):
        return 0.0
    return max(0.0, tau2_n) * scale_ref


def _random_effects_pool(
    means: np.ndarray,
    variances: np.ndarray,
    ns: np.ndarray,
    *,
    tau2_method: Literal["reml", "dl"] = "reml",
) -> dict[str, Any]:
    """Random-effects meta-analysis with REML (or DL) ``tau^2`` and modified HKSJ confidence interval."""
    k = len(means)
    if k == 0:
        raise ValueError("No valid datasets to pool.")
    if np.any(variances <= 0.0) or not np.all(np.isfinite(variances)):
        raise ValueError("All contributing datasets must have strictly positive finite sampling variance.")

    if k == 1:
        m = float(means[0])
        se = math.sqrt(float(variances[0]))
        df_1 = max(int(ns[0]) - 1, 1)
        t_crit = float(stats.t.ppf(0.975, df_1))
        return {
            "estimate": m,
            "se": se,
            "q_star": 1.0,
            "ci95": (m - t_crit * se, m + t_crit * se),
            "pi95": (float("nan"), float("nan")),
            "tau2": float("nan"),
            "q": 0.0,
            "q_p": float("nan"),
            "i2": float("nan"),
            "weights": np.array([1.0], dtype=np.float64),
        }

    w_fe = 1.0 / variances
    sum_w = float(np.sum(w_fe))
    mu_fe = float(np.sum(w_fe * means) / sum_w)
    q = float(np.sum(w_fe * ((means - mu_fe) ** 2)))
    df = k - 1
    q_p = float(stats.chi2.sf(q, df))
    c_denom = sum_w - float(np.sum(w_fe * w_fe)) / sum_w
    tau2_dl = max(0.0, (q - df) / c_denom) if c_denom > 0.0 else 0.0

    if tau2_method == "reml":
        tau2 = _estimate_tau2_reml(means, variances)
    elif tau2_method == "dl":
        tau2 = tau2_dl
    else:
        raise ValueError(f"Unknown tau2_method {tau2_method!r}; expected 'reml' or 'dl'")

    # Standard I^2 = tau^2 / (tau^2 + s^2_typical) (Higgins & Thompson 2002; strictly scale-invariant!)
    s2_typ = df / c_denom if c_denom > 0.0 else float(np.mean(variances))
    i2 = (100.0 * tau2 / (tau2 + s2_typ)) if (tau2 + s2_typ) > 0.0 else 0.0

    w_re = 1.0 / (variances + tau2)
    sum_wre = float(np.sum(w_re))
    mu_re = float(np.sum(w_re * means) / sum_wre)
    var_mu_dl = 1.0 / sum_wre

    # Modified Hartung-Knapp-Sidik-Jonkman (IntHout et al., 2014; Röver et al., 2015): q* = max(1, q_hk)
    q_hk = float(np.sum(w_re * ((means - mu_re) ** 2)) / float(df))
    q_star = max(1.0, q_hk)
    se_hksj = math.sqrt(q_star * var_mu_dl)
    t_ci = float(stats.t.ppf(0.975, df))
    ci95 = (mu_re - t_ci * se_hksj, mu_re + t_ci * se_hksj)

    if k >= 3:
        t_pi = float(stats.t.ppf(0.975, k - 2))
        pi_half = t_pi * math.sqrt(tau2 + se_hksj * se_hksj)
        pi95 = (mu_re - pi_half, mu_re + pi_half)
    else:
        pi95 = (float("nan"), float("nan"))

    return {
        "estimate": mu_re,
        "se": se_hksj,
        "q_star": q_star,
        "ci95": ci95,
        "pi95": pi95,
        "tau2": tau2,
        "q": q,
        "q_p": q_p,
        "i2": i2,
        "weights": w_re / sum_wre,
    }


def assess_cohort_confidence(
    df: pl.DataFrame,
    feature_col: str,
    *,
    agg: Literal["median", "mean"] = "median",
    log_scale: bool = False,
    tau2_method: Literal["reml", "dl"] = "reml",
    min_subjects_per_dataset: int = 5,
    strata: Sequence[str] = ("vision", "surface"),
    allow_mixed_strata: bool = False,
    deduplicate: Literal["raise", "pool_include"] = "raise",
    contrast_col: str | None = None,
    contrast_levels: tuple[str, str] | None = None,
) -> CohortConfidenceReport:
    """Assess CINeMA/GRADE-inspired IPD statistical confidence for a pooled cohort estimate.

    Parameters
    ----------
    strata:
        Protocol columns that must each have at most one distinct level before pooling
        (default ``("vision", "surface")``). Raises ``ValueError`` if mixed conditions are
        detected unless ``allow_mixed_strata=True`` or the column is ``contrast_col``.
    deduplicate:
        ``"raise"`` (default) rejects DataFrames where the same canonical person appears in
        multiple datasets (violating meta-analytic independence). Pass ``"pool_include"`` to
        filter ``pool_include == True`` automatically.
    tau2_method:
        ``"reml"`` (default, recommended for small ``k``) or ``"dl"`` (DerSimonian-Laird).
        Confidence intervals always use modified HKSJ (``q* = max(1, q)``).
    min_subjects_per_dataset:
        Minimum unique participants required for a dataset to contribute (must be ``>= 2``,
        default ``5``).
    contrast_col:
        Optional protocol column for direct-vs-indirect coherence diagnostics (e.g. ``"vision"``).
        Note (B-8): when ``contrast_col`` is set, the headline ``pooled_estimate`` aggregates across
        all included contrast levels and reflects condition mix; interpret ``contrast_consistency``
        for contrast effects, or call ``assess_cohort_confidence`` on a single stratum for a
        stratum-specific pooled mean.
    """
    if min_subjects_per_dataset < 2:
        raise ValueError(f"min_subjects_per_dataset must be >= 2 (variance requires >= 2 subjects), got {min_subjects_per_dataset}")
    if agg not in ("median", "mean"):
        raise ValueError(f"Unknown agg {agg!r}; expected 'median' or 'mean' (A-10).")
    if tau2_method not in ("reml", "dl"):
        raise ValueError(f"Unknown tau2_method {tau2_method!r}; expected 'reml' or 'dl' (A-10).")
    if feature_col not in df.columns:
        raise ValueError(f"Column {feature_col!r} not found in DataFrame.")
    if "dataset" not in df.columns:
        raise ValueError("assess_cohort_confidence requires column 'dataset'.")
    f_meta = feat.get_feature_metadata(feature_col)
    if (f_meta is not None and "deg" in str(f_meta.get("unit", "")).lower()) or feature_col.endswith("_angle_deg"):
        raise ValueError(
            f"Feature {feature_col!r} is a circular/axial angle (degrees). "
            "assess_cohort_confidence() assumes linear scalar outcomes and does not pool angular quantities."
        )

    work = df.filter(pl.col(feature_col).is_not_null() & pl.col(feature_col).is_finite())
    if log_scale:
        work = work.filter(pl.col(feature_col) > 0.0)
    if work.height == 0:
        raise ValueError(f"No valid finite observations for {feature_col!r}.")

    # 1. Enforce overlap resolution & participant independence
    query._require_overlap_resolution(work, "assess_cohort_confidence")
    if deduplicate == "pool_include":
        if "pool_include" not in work.columns:
            raise ValueError("deduplicate='pool_include' requires 'pool_include' column.")
        work = work.filter(pl.col("pool_include") == True)  # noqa: E712
    elif deduplicate != "raise":
        raise ValueError(f"Unknown deduplicate policy {deduplicate!r}; expected 'raise' or 'pool_include'")

    work = work.with_columns(query.canonical_person_key_expr(work.columns, alias="_person_key"))
    n_null_person = int(work.select(pl.col("_person_key").is_null().sum()).item())
    if n_null_person > 0:
        raise ValueError(
            f"Found {n_null_person} row(s) with missing/null canonical person_key/subject_id; "
            "exclude or identify anonymous rows before subject-level pooling."
        )
    shared = (
        work.group_by("_person_key")
        .agg(pl.col("dataset").n_unique().alias("_n_ds"))
        .filter(pl.col("_n_ds") > 1)
    )
    if shared.height > 0:
        raise ValueError(
            f"Found {shared.height} participant(s) present in multiple datasets, violating meta-analytic independence. "
            "Filter with select_cohort(..., deduplicate_overlaps='pool_include') or pass deduplicate='pool_include'."
        )

    # 2. Enforce protocol stratum homogeneity (prevents silent EO+EC or rigid+foam mixing)
    if not allow_mixed_strata:
        for s_col in strata:
            if s_col == contrast_col or s_col not in work.columns:
                continue
            lvls = sorted({str(v) for v in work.select(s_col).drop_nulls().unique().to_series().to_list()})
            n_null_stratum = int(work.select(pl.col(s_col).is_null().sum()).item())
            if n_null_stratum > 0 and lvls:
                raise ValueError(
                    f"Input DataFrame mixes missing/null {s_col!r} values ({n_null_stratum} row(s)) with "
                    f"non-null levels ({lvls}). Filter to one protocol stratum or pass allow_mixed_strata=True."
                )
            if len(lvls) > 1:
                raise ValueError(
                    f"Input DataFrame mixes multiple {s_col!r} levels ({lvls}). Filter to one protocol stratum "
                    f"(e.g. select_cohort(..., {s_col}={lvls[0]!r})) before pooling, or pass allow_mixed_strata=True."
                )

    # 3. Subject-level aggregation within each dataset (sorted for deterministic reductions, A-10)
    val_expr = pl.col(feature_col).median() if agg == "median" else pl.col(feature_col).mean()
    subj_df = work.group_by(["dataset", "_person_key"]).agg([val_expr.alias("_val")]).sort(["dataset", "_person_key"])
    subj_df = subj_df.with_columns(pl.col("_val").log().alias("_y") if log_scale else pl.col("_val").alias("_y"))

    ds_rows: list[dict[str, Any]] = []
    excluded_datasets: list[str] = []
    within_vars_weighted: list[tuple[int, float]] = []
    for (ds_name,), part in sorted(subj_df.partition_by("dataset", as_dict=True).items()):
        vals = part["_y"].to_numpy().astype(np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) < min_subjects_per_dataset:
            excluded_datasets.append(str(ds_name))
            continue
        sd = float(np.std(vals, ddof=1))
        if sd <= 0.0:
            excluded_datasets.append(str(ds_name))
            continue
        m = float(np.mean(vals))
        var_m = (sd * sd) / float(len(vals))
        within_vars_weighted.append((len(vals) - 1, sd * sd))
        ds_rows.append(
            {
                "dataset": str(ds_name),
                "n_subjects": int(len(vals)),
                "mean_analysis_scale": m,
                "sd_analysis_scale": sd,
                "se_analysis_scale": math.sqrt(var_m),
                "var_mean": var_m,
            }
        )

    if not ds_rows:
        raise ValueError(
            f"No datasets have >= {min_subjects_per_dataset} valid subjects with positive variance for {feature_col!r}."
        )

    contrib_ds = {r["dataset"] for r in ds_rows}
    work_contrib = work.filter(pl.col("dataset").is_in(sorted(contrib_ds)))

    means = np.array([r["mean_analysis_scale"] for r in ds_rows], dtype=np.float64)
    variances = np.array([r["var_mean"] for r in ds_rows], dtype=np.float64)
    ns = np.array([r["n_subjects"] for r in ds_rows], dtype=np.int64)
    pooled = _random_effects_pool(means, variances, ns, tau2_method=tau2_method)
    weights = pooled["weights"]

    total_df_within = sum(df_i for df_i, _ in within_vars_weighted)
    pooled_within_sd = math.sqrt(sum(df_i * v_i for df_i, v_i in within_vars_weighted) / float(total_df_within))

    for r, w in zip(ds_rows, weights, strict=True):
        r["weight_pct"] = 100.0 * float(w)
        r["estimate_natural"] = math.exp(r["mean_analysis_scale"]) if log_scale else r["mean_analysis_scale"]

    k = len(ds_rows)
    n_eff = float(1.0 / np.sum(weights * weights))
    max_w_pct = 100.0 * float(np.max(weights))

    # LODO sensitivity
    if k >= 2:
        lodo_ests = [
            _random_effects_pool(np.delete(means, i), np.delete(variances, i), np.delete(ns, i), tau2_method=tau2_method)["estimate"]
            for i in range(k)
        ]
        lodo_min_raw, lodo_max_raw = float(min(lodo_ests)), float(max(lodo_ests))
    else:
        lodo_min_raw = lodo_max_raw = float("nan")

    def _to_nat(x: float) -> float:
        return math.exp(x) if (log_scale and math.isfinite(x)) else x

    est_nat = _to_nat(float(pooled["estimate"]))
    ci_nat = (_to_nat(pooled["ci95"][0]), _to_nat(pooled["ci95"][1]))
    pi_nat = (_to_nat(pooled["pi95"][0]), _to_nat(pooled["pi95"][1]))
    lodo_nat = (_to_nat(lodo_min_raw), _to_nat(lodo_max_raw))
    if k >= 2 and math.isfinite(est_nat) and abs(est_nat) > 1e-12:
        lodo_shift_pct = 100.0 * max(abs(lodo_nat[0] - est_nat), abs(lodo_nat[1] - est_nat)) / abs(est_nat)
    else:
        lodo_shift_pct = float("nan")

    # 4. Subject-weighted indirectness diagnostics strictly on CONTRIBUTING datasets
    subj_meta_aggs: list[pl.Expr] = []
    if "is_upsampled" in work_contrib.columns:
        subj_meta_aggs.append(pl.col("is_upsampled").any().alias("_up"))
    if "age_years" in work_contrib.columns:
        subj_meta_aggs.append((pl.col("age_years").is_null() | (~pl.col("age_years").is_finite())).all().alias("_miss_age"))
    if "sex" in work_contrib.columns:
        subj_meta_aggs.append(pl.col("sex").is_null().all().alias("_miss_sex"))
    if "clinical_group" in work_contrib.columns:
        subj_meta_aggs.append(
            pl.col("clinical_group").is_in(["community_adult", "elderly_nonfaller"]).any().alias("_comm")
        )
    subj_meta = work_contrib.group_by(["dataset", "_person_key"]).agg(subj_meta_aggs) if subj_meta_aggs else None

    pct_upsampled: float | None = (
        100.0 * float(subj_meta["_up"].mean()) if (subj_meta is not None and "_up" in subj_meta.columns) else None  # type: ignore[arg-type]
    )
    pct_miss_age: float | None = (
        100.0 * float(subj_meta["_miss_age"].mean()) if (subj_meta is not None and "_miss_age" in subj_meta.columns) else None  # type: ignore[arg-type]
    )
    pct_miss_sex: float | None = (
        100.0 * float(subj_meta["_miss_sex"].mean()) if (subj_meta is not None and "_miss_sex" in subj_meta.columns) else None  # type: ignore[arg-type]
    )
    pct_comm: float | None = (
        100.0 * float(subj_meta["_comm"].mean()) if (subj_meta is not None and "_comm" in subj_meta.columns) else None  # type: ignore[arg-type]
    )

    # Per-dataset median duration ratio (robust to single-trial duration outliers)
    dur_col = "actual_window_s" if "actual_window_s" in work_contrib.columns else ("window_s" if "window_s" in work_contrib.columns else ("duration_s" if "duration_s" in work_contrib.columns else None))
    dur_span: tuple[float, float] | None = None
    dur_ratio: float | None = None
    if dur_col is not None and work_contrib[dur_col].is_not_null().any():
        ds_meds = (
            work_contrib.group_by("dataset")
            .agg(pl.col(dur_col).median().alias("_med_d"))
            .select("_med_d")
            .drop_nulls()
            .to_series()
            .to_list()
        )
        if ds_meds:
            d_lo, d_hi = float(min(ds_meds)), float(max(ds_meds))
            dur_span = (d_lo, d_hi)
            dur_ratio = (d_hi / d_lo) if d_lo > 0.0 else float("inf")

    meta_entry = feat.get_feature_metadata(feature_col)
    is_dur_sensitive = bool(meta_entry.get("duration_sensitive", False)) if meta_entry is not None else None

    indirectness_metrics: dict[str, Any] = {
        "pct_upsampled_subjects": pct_upsampled,
        "pct_missing_age_subjects": pct_miss_age,
        "pct_missing_sex_subjects": pct_miss_sex,
        "pct_unscreened_community_subjects": pct_comm,
        "dataset_median_duration_span_s": dur_span,
        "dataset_median_duration_ratio": dur_ratio,
        "feature_duration_sensitive": is_dur_sensitive,
    }

    # 5. CINeMA coherence check: direct (paired within-dataset A vs B) vs. anchored indirect
    # (Bucher common-comparator C: paired A vs C minus paired B vs C in disjoint studies).
    # Unanchored single-level datasets (only A vs only B) have no shared baseline/comparator and are
    # reported descriptively with concern="not_assessed" (TK-03).
    contrast_rep: ContrastConsistencyReport | None = None
    if contrast_col is not None and contrast_levels is not None and contrast_col in work.columns:
        lvl_a, lvl_b = contrast_levels
        present_c_levels = {str(v) for v in work.select(contrast_col).drop_nulls().unique().to_series().to_list()}
        missing_lvls = [lv for lv in (lvl_a, lvl_b) if str(lv) not in present_c_levels]
        if missing_lvls:
            raise ValueError(
                f"contrast_levels {missing_lvls} not found in column {contrast_col!r} "
                f"(available levels: {sorted(present_c_levels)}) (A-10)."
            )
        sub_all = (
            work.filter(pl.col(contrast_col).is_not_null())
            .group_by(["dataset", "_person_key", contrast_col])
            .agg([val_expr.alias("_val")])
            .sort(["dataset", "_person_key", contrast_col])
            .with_columns(pl.col("_val").log().alias("_y") if log_scale else pl.col("_val").alias("_y"))
        )
        sub_c = sub_all.filter(pl.col(contrast_col).is_in([lvl_a, lvl_b]))

        a_all = sub_c.filter(pl.col(contrast_col) == lvl_a)["_y"].to_numpy()
        b_all = sub_c.filter(pl.col(contrast_col) == lvl_b)["_y"].to_numpy()
        crude_diff = float(np.mean(a_all) - np.mean(b_all)) if (len(a_all) > 0 and len(b_all) > 0) else float("nan")

        def _paired_dataset_contrasts(
            frame: pl.DataFrame, x_lvl: str, y_lvl: str, exclude_ds: set[str]
        ) -> tuple[list[float], list[float], list[int], set[str]]:
            px = frame.filter(pl.col(contrast_col) == x_lvl).select(["dataset", "_person_key", pl.col("_y").alias("_yx")])
            py = frame.filter(pl.col(contrast_col) == y_lvl).select(["dataset", "_person_key", pl.col("_y").alias("_yy")])
            p_xy = px.join(py, on=["dataset", "_person_key"], how="inner").with_columns(
                (pl.col("_yx") - pl.col("_yy")).alias("_diff")
            )
            ms, vs, ns_c = [], [], []
            used: set[str] = set()
            for (dsn,), ppart in sorted(p_xy.partition_by("dataset", as_dict=True).items()):
                ds_s = str(dsn)
                if ds_s in exclude_ds:
                    continue
                dv = ppart["_diff"].to_numpy().astype(np.float64)
                dv = dv[np.isfinite(dv)]
                if len(dv) >= min_subjects_per_dataset and float(np.std(dv, ddof=1)) > 0.0:
                    ms.append(float(np.mean(dv)))
                    vs.append(float(np.var(dv, ddof=1)) / float(len(dv)))
                    ns_c.append(int(len(dv)))
                    used.add(ds_s)
            return ms, vs, ns_c, used

        # Direct evidence: datasets containing subjects paired on BOTH lvl_a and lvl_b
        d_means, d_vars, d_ns, direct_ds_set = _paired_dataset_contrasts(sub_c, lvl_a, lvl_b, set())

        # Search for an anchored common comparator level C (distinct from lvl_a, lvl_b) across disjoint studies
        other_levels = sorted(
            {
                str(v)
                for v in sub_all.select(contrast_col).unique().to_series().to_list()
                if v is not None and str(v) not in {lvl_a, lvl_b}
            }
        )
        best_anchor: tuple[str, list[float], list[float], list[int], list[float], list[float], list[int]] | None = None
        for anc in other_levels:
            ac_m, ac_v, ac_n, ac_ds = _paired_dataset_contrasts(sub_all, lvl_a, anc, direct_ds_set)
            bc_m, bc_v, bc_n, _bc_ds = _paired_dataset_contrasts(sub_all, lvl_b, anc, direct_ds_set | ac_ds)
            if ac_m and bc_m:
                if best_anchor is None or (len(ac_m) + len(bc_m)) > (len(best_anchor[1]) + len(best_anchor[4])):
                    best_anchor = (anc, ac_m, ac_v, ac_n, bc_m, bc_v, bc_n)

        # Descriptive unanchored single-level counts & baseline-confounded difference (NEVER graded inferentially)
        un_a_m, un_a_v, un_a_n = [], [], []
        un_b_m, un_b_v, un_b_n = [], [], []
        for (dsn,), part_ds in sorted(sub_c.partition_by("dataset", as_dict=True).items()):
            ds_s = str(dsn)
            if ds_s in direct_ds_set:
                continue
            lvls_ds = set(part_ds[contrast_col].unique().to_list())
            if lvls_ds == {lvl_a}:
                v_a = part_ds["_y"].to_numpy().astype(np.float64)
                v_a = v_a[np.isfinite(v_a)]
                if len(v_a) >= min_subjects_per_dataset and float(np.std(v_a, ddof=1)) > 0.0:
                    un_a_m.append(float(np.mean(v_a)))
                    un_a_v.append(float(np.var(v_a, ddof=1)) / float(len(v_a)))
                    un_a_n.append(int(len(v_a)))
            elif lvls_ds == {lvl_b}:
                v_b = part_ds["_y"].to_numpy().astype(np.float64)
                v_b = v_b[np.isfinite(v_b)]
                if len(v_b) >= min_subjects_per_dataset and float(np.std(v_b, ddof=1)) > 0.0:
                    un_b_m.append(float(np.mean(v_b)))
                    un_b_v.append(float(np.var(v_b, ddof=1)) / float(len(v_b)))
                    un_b_n.append(int(len(v_b)))

        unanchored_diff = float("nan")
        if un_a_m and un_b_m:
            ua_pool = _random_effects_pool(np.asarray(un_a_m), np.asarray(un_a_v), np.asarray(un_a_n), tau2_method=tau2_method)
            ub_pool = _random_effects_pool(np.asarray(un_b_m), np.asarray(un_b_v), np.asarray(un_b_n), tau2_method=tau2_method)
            unanchored_diff = float(ua_pool["estimate"]) - float(ub_pool["estimate"])

        if d_means:
            dpool = _random_effects_pool(
                np.asarray(d_means), np.asarray(d_vars), np.asarray(d_ns), tau2_method=tau2_method
            )
            dir_diff = float(dpool["estimate"])
            dir_se = float(dpool["se"])
            dir_ci = (float(dpool["ci95"][0]), float(dpool["ci95"][1]))
            dir_i2 = float(dpool["i2"])

            if best_anchor is not None:
                anc, ac_m, ac_v, ac_n, bc_m, bc_v, bc_n = best_anchor
                pac = _random_effects_pool(np.asarray(ac_m), np.asarray(ac_v), np.asarray(ac_n), tau2_method=tau2_method)
                pbc = _random_effects_pool(np.asarray(bc_m), np.asarray(bc_v), np.asarray(bc_n), tau2_method=tau2_method)
                ind_avail = True
                ind_anchored = True
                anchor_lvl: str | None = anc
                n_ind_a, n_ind_b = len(ac_m), len(bc_m)
                ind_diff = float(pac["estimate"]) - float(pbc["estimate"])
                ind_se = math.hypot(float(pac["se"]), float(pbc["se"]))
                disc = abs(dir_diff - ind_diff)
                se_comb = math.hypot(dir_se, ind_se)
                z_stat = (disc / se_comb) if se_comb > 0.0 else float("nan")
                p_val = float(2.0 * stats.norm.sf(abs(z_stat))) if math.isfinite(z_stat) else float("nan")
                if math.isfinite(p_val) and p_val < 0.01:
                    c_concern: ConcernLevel = "major_concerns"
                elif math.isfinite(p_val) and p_val < 0.10:
                    c_concern = "some_concerns"
                else:
                    c_concern = "no_concerns"
                note = f"Anchored Bucher indirect comparison via shared comparator {anc!r}."
            else:
                ind_avail = False
                ind_anchored = False
                anchor_lvl = None
                n_ind_a, n_ind_b = len(un_a_m), len(un_b_m)
                ind_diff = float("nan")
                ind_se = float("nan")
                disc = float("nan")
                z_stat = float("nan")
                p_val = float("nan")
                c_concern = "not_assessed"
                if un_a_m and un_b_m:
                    note = (
                        "Unanchored single-level datasets lack a shared comparator and are confounded by "
                        "between-study baseline/case-mix differences; reported descriptively in "
                        "unanchored_between_study_diff and rated 'not_assessed'."
                    )
                else:
                    note = "No anchored indirect comparator evidence available; coherence not assessed."

            contrast_rep = ContrastConsistencyReport(
                contrast_col=contrast_col,
                level_a=lvl_a,
                level_b=lvl_b,
                n_datasets_direct=len(d_means),
                n_datasets_indirect_a=n_ind_a,
                n_datasets_indirect_b=n_ind_b,
                direct_diff=dir_diff,
                direct_se=dir_se,
                direct_ci95=dir_ci,
                direct_i2_pct=dir_i2,
                indirect_available=ind_avail,
                indirect_diff=ind_diff,
                indirect_se=ind_se,
                discrepancy=disc,
                z_stat=z_stat,
                p_value=p_val,
                case_mix_crude_diff=crude_diff,
                concern=c_concern,
                indirect_anchored=ind_anchored,
                anchor_level=anchor_lvl,
                unanchored_between_study_diff=unanchored_diff,
                note=note,
            )

    # 6. CINeMA-inspired domain ratings (never silently treating missing metadata as "no_concerns"!)
    tau2_val = float(pooled["tau2"])
    tau_over_sd = (math.sqrt(tau2_val) / pooled_within_sd) if (math.isfinite(tau2_val) and pooled_within_sd > 0.0) else float("nan")

    if k < 2:
        het_concern: ConcernLevel = "not_assessed"
    elif math.isfinite(tau_over_sd) and tau_over_sd >= 0.50:
        het_concern = "major_concerns"
    elif math.isfinite(tau_over_sd) and tau_over_sd >= 0.25:
        het_concern = "some_concerns"
    else:
        het_concern = "no_concerns"

    # Analysis-scale imprecision (works cleanly for both log-scale and signed/near-zero features!)
    se_an = float(pooled["se"])
    if log_scale:
        t_mult = float(stats.t.ppf(0.975, max(k - 1, 1))) if k >= 2 else float(stats.t.ppf(0.975, max(int(ns[0]) - 1, 1)))
        rel_half = math.expm1(t_mult * se_an)
        if k >= 3 and rel_half <= 0.15:
            imp_concern: ConcernLevel = "no_concerns"
        elif k >= 2 and rel_half <= 0.30:
            imp_concern = "some_concerns"
        else:
            imp_concern = "major_concerns"
    else:
        ci_half_an = 0.5 * (pooled["ci95"][1] - pooled["ci95"][0])
        std_half = (ci_half_an / pooled_within_sd) if pooled_within_sd > 0.0 else float("inf")
        if k >= 3 and std_half <= 0.25:
            imp_concern = "no_concerns"
        elif k >= 2 and std_half <= 0.50:
            imp_concern = "some_concerns"
        else:
            imp_concern = "major_concerns"

    if k < 2 or max_w_pct > 75.0:
        dom_concern: ConcernLevel = "major_concerns"
    elif k < 3 or max_w_pct > 50.0:
        dom_concern = "some_concerns"
    else:
        dom_concern = "no_concerns"

    if pct_upsampled is None and pct_miss_age is None and pct_miss_sex is None and pct_comm is None and dur_ratio is None:
        ind_concern: ConcernLevel = "not_assessed"
    elif (
        (pct_upsampled is not None and pct_upsampled > 25.0)
        or (is_dur_sensitive is True and dur_ratio is not None and dur_ratio > 1.5)
    ):
        ind_concern = "major_concerns"
    elif (
        (pct_upsampled is not None and pct_upsampled > 0.0)
        or (pct_comm is not None and pct_comm > 0.0)
        or (pct_miss_age is not None and pct_miss_age > 25.0)
        or (pct_miss_sex is not None and pct_miss_sex > 25.0)
    ):
        ind_concern = "some_concerns"
    else:
        ind_concern = "no_concerns"

    domain_concerns: dict[str, ConcernLevel] = {
        "heterogeneity": het_concern,
        "imprecision": imp_concern,
        "dataset_dominance": dom_concern,
        "indirectness": ind_concern,
    }
    if contrast_rep is not None:
        domain_concerns["coherence"] = contrast_rep.concern

    n_unique_persons = int(work_contrib.select(pl.col("_person_key").n_unique()).item())
    return CohortConfidenceReport(
        feature_col=feature_col,
        log_scale=log_scale,
        estimate_kind="geometric_mean" if log_scale else "mean",
        tau2_method=tau2_method,
        n_datasets=k,
        n_unique_persons=n_unique_persons,
        n_subjects=int(sum(r["n_subjects"] for r in ds_rows)),
        n_records=work_contrib.height,
        pooled_estimate=est_nat,
        ci95=ci_nat,
        pi95=pi_nat,
        pi95_reliable=(k >= 5),
        se_analysis_scale=se_an,
        hksj_q_star=float(pooled["q_star"]),
        tau2_analysis_scale=tau2_val,
        tau_over_within_sd=tau_over_sd,
        within_sd_analysis_scale=pooled_within_sd,
        q_stat=float(pooled["q"]),
        q_pvalue=float(pooled["q_p"]),
        i2_pct=float(pooled["i2"]),
        n_eff_datasets=n_eff,
        max_dataset_weight_pct=max_w_pct,
        lodo_range=lodo_nat,
        lodo_max_shift_pct=lodo_shift_pct,
        indirectness_metrics=indirectness_metrics,
        domain_concerns=domain_concerns,
        dataset_table=pl.DataFrame(ds_rows).sort("weight_pct", descending=True),
        contrast_consistency=contrast_rep,
        excluded_datasets=tuple(sorted(excluded_datasets)),
    )
