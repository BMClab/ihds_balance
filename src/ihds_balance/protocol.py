"""Between-study associations of standing protocol (instruction, foot placement) with harmonized COP sway.

Joins the 26-dataset protocol registry (``protocol_metadata.json``) to equal-duration,
subject-level COP features of the harmonized eyes-open rigid-surface baseline and fits one
single-moderator REML random-effects meta-regression per feature (modified
Hartung-Knapp-Sidik-Jonkman t-tests, Benjamini-Hochberg adjustment across features).

The models are exploratory and observational: every moderator is a dataset-level label that is
confounded with laboratory, instrument, and population, so the estimates are between-study
associations, not within-laboratory effects.

Typical use::

    import ihds_balance as ihds
    from ihds_balance import protocol

    h = ihds.load_harmonized()
    res = protocol.analyze_protocol_effects(h)
    res["healthy_community_30s"]["meta_regression"]["stance_narrow_vs_wider"]["features"]["cop_rms_ml"]
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from scipy import optimize, stats

from ihds_balance import _resources
from ihds_balance.query import EO_RIGID_BASELINE_CONDITIONS
from ihds_balance.windowing import compute_windowed_features

if TYPE_CHECKING:  # pragma: no cover
    from ihds_balance.data import HarmonizedDataset

__all__ = [
    "EO_RIGID_BASELINE_CONDITIONS",
    "LAB_FAMILY_MAP",
    "FEATURE_COLS",
    "FEATURE_UNITS",
    "COHORTS",
    "META_CONTRASTS",
    "bh_adjust",
    "reml_meta_regression",
    "protocol_table",
    "cop_axis_confidence_table",
    "build_subject_cohort",
    "summarize_by_dataset",
    "run_meta_contrast",
    "run_meta_contrasts",
    "PRIMARY_CONTRASTS",
    "leave_one_lab_out",
    "analyze_protocol_effects",
]

# Known same-laboratory dataset families for Leave-One-Lab-Out (LOLO) sensitivity
LAB_FAMILY_MAP: dict[str, str] = {
    "santos16": "bmclab_ufabc",
    "santos17": "bmclab_ufabc",
    "boari21": "bmclab_ufabc",
    "audiffren16": "paris_cognac_g",
    "bargiotas21": "paris_cognac_g",
}

FEATURE_COLS: tuple[str, ...] = (
    "cop_rms_ap",
    "cop_rms_ml",
    "cop_ml_ap_ratio",
    "cop_ellipse_area_95",
    "cop_mean_vel_2d",
    "cop_f_mean_ap",
    "cop_f_mean_ml",
)

FEATURE_UNITS: dict[str, str] = {
    "cop_rms_ap": "mm",
    "cop_rms_ml": "mm",
    "cop_ml_ap_ratio": "ratio",
    "cop_ellipse_area_95": "mm^2",
    "cop_mean_vel_2d": "mm/s",
    "cop_f_mean_ap": "Hz",
    "cop_f_mean_ml": "Hz",
}

#: Analysis cohorts: label -> (equal-duration window in seconds, restrict to healthy/community adults).
COHORTS: dict[str, tuple[float, bool]] = {
    "healthy_community_30s": (30.0, True),
    "all_adults_20s": (20.0, False),
}

_WIDER_STANCE: frozenset[str] = frozenset({"medium_standardized", "shoulder_width"})

#: Pre-specified single-moderator contrasts (primary contrasts and sensitivity analyses).
META_CONTRASTS: tuple[dict[str, Any], ...] = (
    {
        "name": "stance_narrow_vs_wider",
        "col": "stance_width_category",
        "pos_vals": frozenset({"narrow"}),
        "neg_vals": _WIDER_STANCE,
    },
    {
        "name": "stance_narrow_vs_wider_verified_axis",
        "col": "stance_width_category",
        "pos_vals": frozenset({"narrow"}),
        "neg_vals": _WIDER_STANCE,
        "exclude_datasets": frozenset({"laboissiere16"}),
    },
    {
        "name": "stance_narrow_vs_wider_uncued",
        "col": "stance_width_category",
        "pos_vals": frozenset({"narrow"}),
        "neg_vals": _WIDER_STANCE,
        "exclude_datasets": frozenset({"leeuwis26"}),
    },
    {
        "name": "stance_narrow_vs_wider_lions_narrow",
        "col": "stance_width_category",
        "pos_vals": frozenset({"narrow"}),
        "neg_vals": _WIDER_STANCE,
        "override_pos_datasets": frozenset({"lions16"}),
    },
    {
        "name": "instruction_still_vs_non_still",
        "col": "instruction_class",
        "pos_vals": frozenset({"still_as_possible"}),
        "neg_vals": frozenset({"explicit_relaxed", "quiet_unspecified"}),
    },
    {
        "name": "instruction_still_vs_explicit_relaxed",
        "col": "instruction_class",
        "pos_vals": frozenset({"still_as_possible"}),
        "neg_vals": frozenset({"explicit_relaxed"}),
    },
    {
        "name": "foot_control_standardized_vs_unstandardized",
        "col": "foot_placement_class",
        "pos_vals": frozenset({"standardized_template", "feet_together"}),
        "neg_vals": frozenset({"shoulder_width_approx", "self_selected"}),
    },
)


#: Primary contrasts, each refitted with one laboratory family left out at a time.
PRIMARY_CONTRASTS: tuple[str, ...] = (
    "stance_narrow_vs_wider",
    "instruction_still_vs_non_still",
    "foot_control_standardized_vs_unstandardized",
)


def _finite_round(val: float | None, ndigits: int) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), ndigits)


def bh_adjust(p_values: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR adjustment across a family of p-values."""
    valid_idx = [i for i, p in enumerate(p_values) if p is not None and math.isfinite(p)]
    m = len(valid_idx)
    out: list[float | None] = [None] * len(p_values)
    if m == 0:
        return out
    ordered = sorted(valid_idx, key=lambda i: float(p_values[i]))  # type: ignore[arg-type]
    running_min = 1.0
    for rank_rev, idx in enumerate(reversed(ordered)):
        rank = m - rank_rev
        q = min(running_min, float(p_values[idx]) * m / rank)  # type: ignore[arg-type]
        running_min = q
        out[idx] = min(1.0, q)
    return out


def reml_meta_regression(y: np.ndarray, vi: np.ndarray, x: np.ndarray) -> dict[str, float]:
    """Scale-invariant REML random-effects meta-regression with explicit tau^2=0 boundary check and modified HKSJ."""
    y = np.asarray(y, dtype=float)
    vi = np.asarray(vi, dtype=float)
    x = np.asarray(x, dtype=float)
    k = len(y)
    X = np.column_stack([np.ones(k), x])
    p = X.shape[1]
    if k <= p or np.std(x) < 1e-12 or np.linalg.matrix_rank(X) < p:
        return {
            "beta": float("nan"),
            "se": float("nan"),
            "gmr": float("nan"),
            "gmr_lo": float("nan"),
            "gmr_hi": float("nan"),
            "t_stat": float("nan"),
            "p_hksj": float("nan"),
            "tau2_res": float("nan"),
            "i2_res_pct": float("nan"),
            "i2_q_res_pct": float("nan"),
            "r2_pct": float("nan"),
        }

    # Normalize to O(1) dimensionless scale (matching ihds_balance.confidence._estimate_tau2_reml)
    scale_ref = float(np.var(y, ddof=1)) + float(np.mean(vi))
    if scale_ref <= 0.0:
        scale_ref = 1.0
    y0 = float(np.mean(y))
    yn = (y - y0) / math.sqrt(scale_ref)
    vn = vi / scale_ref

    def _fit_reml_tau2(design: np.ndarray) -> tuple[float, bool]:
        def neg_reml_ll(tau2_n: float) -> float:
            w = 1.0 / (vn + tau2_n)
            XtWX = design.T @ (w[:, None] * design)
            sign, logdet = np.linalg.slogdet(XtWX)
            if sign <= 0:
                return 1e12
            beta = np.linalg.solve(XtWX, design.T @ (w * yn))
            resid = yn - design @ beta
            return 0.5 * (
                float(np.sum(np.log(vn + tau2_n))) + float(logdet) + float(np.sum(w * resid * resid))
            )

        res = optimize.minimize_scalar(
            neg_reml_ll,
            bounds=(0.0, 100.0),
            method="bounded",
            options={"xatol": 1e-12},
        )
        tau2_n = float(res.x)
        if neg_reml_ll(0.0) <= neg_reml_ll(tau2_n):
            return 0.0, bool(res.success)
        return max(0.0, tau2_n) * scale_ref, bool(res.success)

    tau2_res, ok_res = _fit_reml_tau2(X)
    tau2_null, _ = _fit_reml_tau2(np.ones((k, 1)))
    if not ok_res:
        return {
            "beta": float("nan"),
            "se": float("nan"),
            "gmr": float("nan"),
            "gmr_lo": float("nan"),
            "gmr_hi": float("nan"),
            "t_stat": float("nan"),
            "p_hksj": float("nan"),
            "tau2_res": float("nan"),
            "i2_res_pct": float("nan"),
            "i2_q_res_pct": float("nan"),
            "r2_pct": float("nan"),
        }

    w = 1.0 / (vi + tau2_res)
    XtWX = X.T @ (w[:, None] * X)
    cov_base = np.linalg.inv(XtWX)
    beta_hat = cov_base @ (X.T @ (w * y))
    resid = y - X @ beta_hat
    q_res = float(np.sum(w * resid * resid))
    df = k - p
    # Modified Knapp-Hartung / Sidik-Jonkman (Röver et al., 2015)
    q_star = max(1.0, q_res / df)
    se_hksj = math.sqrt(q_star * float(cov_base[1, 1]))
    beta1 = float(beta_hat[1])
    t_stat = beta1 / se_hksj if se_hksj > 0 else float("nan")
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df)) if math.isfinite(t_stat) else float("nan")
    t_crit = float(stats.t.ppf(0.975, df))

    # Higgins-style tau^2 / (tau^2 + s^2) residual I^2 (matching confidence.py) + Q-based residual I^2
    w_fe = 1.0 / vi
    P_fe = np.diag(w_fe) - (w_fe[:, None] * X) @ np.linalg.inv(X.T @ (w_fe[:, None] * X)) @ (X.T * w_fe[None, :])
    tr_p = float(np.trace(P_fe))
    s2_typ = df / tr_p if tr_p > 0 else float(np.mean(vi))
    i2_res = 100.0 * tau2_res / (tau2_res + s2_typ) if (tau2_res + s2_typ) > 0 else 0.0
    i2_q_res = max(0.0, 100.0 * (q_res - df) / q_res) if q_res > 0 else 0.0
    r2_pct = max(0.0, 100.0 * (tau2_null - tau2_res) / tau2_null) if tau2_null > 1e-12 else 0.0

    return {
        "beta": beta1,
        "se": se_hksj,
        "gmr": math.exp(beta1),
        "gmr_lo": math.exp(beta1 - t_crit * se_hksj),
        "gmr_hi": math.exp(beta1 + t_crit * se_hksj),
        "t_stat": t_stat,
        "p_hksj": p_val,
        "tau2_res": tau2_res,
        "i2_res_pct": i2_res,
        "i2_q_res_pct": i2_q_res,
        "r2_pct": r2_pct,
    }


def protocol_table(*, repo_root: Any = None) -> pl.DataFrame:
    """Validated protocol registry (one row per included dataset) as a Polars frame."""
    doc = _resources.read_registry_json("protocol_metadata.json", repo_root=repo_root)
    _resources.validate_protocol_metadata(doc)
    return pl.DataFrame(doc["datasets"])


def cop_axis_confidence_table(*, repo_root: Any = None) -> pl.DataFrame:
    """Per harmonized dataset: whether both COP axes (ML and AP) are marked ``verified`` in the harmonization map."""
    hmap_doc = _resources.read_registry_json("harmonization_map.json", repo_root=repo_root)
    rows = []
    for ds_id, cfg in (hmap_doc.get("harmonized_datasets") or {}).items():
        cop_cfg = cfg.get("cop") or {}
        ml_c = (cop_cfg.get("ml") or {}).get("axis_confidence")
        ap_c = (cop_cfg.get("ap") or {}).get("axis_confidence")
        rows.append({"dataset": ds_id, "cop_axis_verified": (ml_c == "verified" and ap_c == "verified")})
    return pl.DataFrame(rows, schema={"dataset": pl.String, "cop_axis_verified": pl.Boolean})


def build_subject_cohort(
    h: HarmonizedDataset,
    protocol_df: pl.DataFrame | None = None,
    axis_conf_df: pl.DataFrame | None = None,
    *,
    window_s: float,
    healthy_community_only: bool,
) -> pl.DataFrame:
    """Build equal-duration EO rigid baseline subject-level dataframe with protocol & axis confidence metadata.

    One row per participant: the median over that participant's eligible trials of each feature in
    :data:`FEATURE_COLS`, computed on the first ``window_s`` seconds of each trial. Records flagged as
    confirmed cross-study duplicates (``pool_include=False``) are excluded.
    """
    if protocol_df is None:
        protocol_df = protocol_table()
    if axis_conf_df is None:
        axis_conf_df = cop_axis_confidence_table()
    cond_rows = [{"dataset": ds, "condition_raw": c} for ds, cs in EO_RIGID_BASELINE_CONDITIONS.items() for c in cs]
    cond_df = pl.DataFrame(cond_rows)

    eligible_health = ["healthy", "community_adult"] if healthy_community_only else None
    rec = (
        h.records.join(cond_df, on=["dataset", "condition_raw"], how="inner")
        .join(h.subjects.select(["subject_id", "clinical_group", "age_years", "sex"]), on="subject_id", how="left")
        .filter(
            (pl.col("vision") == "open")
            & (pl.col("surface") == "rigid")
            & pl.col("pool_include")
            & pl.col("has_cop_2d")
            & (pl.col("duration_s") >= window_s - 0.05)
        )
    )
    if eligible_health is not None:
        rec = rec.filter(pl.col("clinical_group").is_in(eligible_health))

    # Filter COP signals to selected record IDs BEFORE materialization (memory/WASM safe)
    rec_ids = rec["record_id"].to_list()
    cop_lf = h.signals("cop", record_ids=rec_ids)
    win_df = compute_windowed_features(
        rec,
        cop_lf,
        window_s=window_s,
        mode="first",
        preset="core",
        on_error="skip",
    )

    trial_df = (
        win_df.join(
            rec.select(["record_id", "dataset", "subject_id", "clinical_group", "age_years", "sex", "condition_raw"]),
            on="record_id",
            how="inner",
        )
        .with_columns((pl.col("cop_rms_ml") / pl.col("cop_rms_ap")).alias("cop_ml_ap_ratio"))
        .drop_nulls(list(FEATURE_COLS))
    )

    subj_df = (
        trial_df.group_by(["dataset", "subject_id", "clinical_group", "age_years", "sex"])
        .agg([pl.col(c).median().alias(c) for c in FEATURE_COLS] + [pl.len().alias("n_trials")])
        .join(protocol_df, on="dataset", how="left")
        .join(axis_conf_df, on="dataset", how="left")
        .with_columns(
            pl.col("dataset")
            .replace_strict(LAB_FAMILY_MAP, default=pl.col("dataset"))
            .alias("lab_family")
        )
        .sort(["dataset", "subject_id"])
    )
    return subj_df


def summarize_by_dataset(subj_df: pl.DataFrame) -> pl.DataFrame:
    """Dataset-level geometric means and log-scale sampling variances (s^2 / n) for each feature."""
    agg_exprs: list[pl.Expr] = [
        pl.len().alias("n_subj"),
        pl.col("age_years").median().alias("med_age"),
        pl.col("age_years").is_not_null().sum().alias("n_age_known"),
    ]
    for c in FEATURE_COLS:
        agg_exprs.extend(
            [
                pl.col(c).log().mean().exp().alias(f"{c}_gm"),
                pl.col(c).log().mean().alias(f"{c}_log_mean"),
                (pl.col(c).log().var(ddof=1) / pl.len()).alias(f"{c}_log_vi"),
            ]
        )
    return (
        subj_df.group_by(
            [
                "dataset",
                "lab_family",
                "cop_axis_verified",
                "instruction_class",
                "instruction_evidence",
                "foot_placement_class",
                "stance_width_category",
                "arms_position",
                "footwear",
            ]
        )
        .agg(agg_exprs)
        .sort("dataset")
    )


def run_meta_contrast(
    ds_tbl: pl.DataFrame,
    *,
    name: str,
    col: str,
    pos_vals: set[str],
    neg_vals: set[str],
    exclude_datasets: set[str] | None = None,
    override_pos_datasets: set[str] | None = None,
    round_output: bool = True,
) -> dict[str, Any]:
    """Run REML + HKSJ meta-regression across all 7 COP features with BH-FDR adjustment.

    The moderator is 1 for datasets whose ``col`` is in ``pos_vals`` (or listed in
    ``override_pos_datasets``), 0 for those in ``neg_vals``; other datasets are left out. With
    ``round_output=False`` estimates are returned at full precision (non-finite values as ``None``).
    """

    def _r(val: float | None, ndigits: int) -> float | None:
        return _finite_round(val, ndigits if round_output else 15)

    sub = ds_tbl
    if exclude_datasets:
        sub = sub.filter(~pl.col("dataset").is_in(sorted(exclude_datasets)))

    x_expr = pl.when(pl.col(col).is_in(sorted(pos_vals))).then(1.0).when(pl.col(col).is_in(sorted(neg_vals))).then(0.0)
    if override_pos_datasets:
        x_expr = pl.when(pl.col("dataset").is_in(sorted(override_pos_datasets))).then(1.0).otherwise(x_expr.otherwise(None))
    else:
        x_expr = x_expr.otherwise(None)

    sub = sub.with_columns(x_expr.alias("x")).filter(pl.col("x").is_not_null())
    x = sub["x"].to_numpy().astype(float)
    pos_ds = sub.filter(pl.col("x") == 1.0)["dataset"].to_list()
    neg_ds = sub.filter(pl.col("x") == 0.0)["dataset"].to_list()
    out: dict[str, Any] = {
        "contrast": name,
        "k_total": int(sub.height),
        "k_pos": len(pos_ds),
        "k_neg": len(neg_ds),
        "n_subjects": int(sub["n_subj"].sum()),
        "pos_datasets": pos_ds,
        "neg_datasets": neg_ds,
        "features": {},
    }
    raw_pvals: list[float | None] = []
    raw_fits: list[tuple[str, dict[str, float]]] = []
    for c in FEATURE_COLS:
        y = sub[f"{c}_log_mean"].to_numpy().astype(float)
        vi = sub[f"{c}_log_vi"].to_numpy().astype(float)
        fit = reml_meta_regression(y, vi, x)
        raw_fits.append((c, fit))
        raw_pvals.append(fit["p_hksj"] if math.isfinite(fit["p_hksj"]) else None)

    q_bh = bh_adjust(raw_pvals)
    for (c, fit), qv in zip(raw_fits, q_bh, strict=True):
        out["features"][c] = {
            "gmr": _r(fit["gmr"], 3),
            "gmr_lo": _r(fit["gmr_lo"], 3),
            "gmr_hi": _r(fit["gmr_hi"], 3),
            "pct_change": _r((fit["gmr"] - 1.0) * 100.0 if math.isfinite(fit["gmr"]) else None, 1),
            "p_hksj": _r(fit["p_hksj"], 4),
            "q_bh": _r(qv, 4),
            "i2_res_pct": _r(fit["i2_res_pct"], 1),
            "i2_q_res_pct": _r(fit["i2_q_res_pct"], 1),
            "r2_pct": _r(fit["r2_pct"], 1),
        }
    return out


def run_meta_contrasts(ds_tbl: pl.DataFrame, *, round_output: bool = True) -> dict[str, dict[str, Any]]:
    """Run every contrast in :data:`META_CONTRASTS` on a dataset-level table, keyed by contrast name."""
    out: dict[str, dict[str, Any]] = {}
    for spec in META_CONTRASTS:
        out[spec["name"]] = run_meta_contrast(
            ds_tbl,
            name=spec["name"],
            col=spec["col"],
            pos_vals=set(spec["pos_vals"]),
            neg_vals=set(spec["neg_vals"]),
            exclude_datasets=set(spec.get("exclude_datasets") or ()) or None,
            override_pos_datasets=set(spec.get("override_pos_datasets") or ()) or None,
            round_output=round_output,
        )
    return out


def _contrast_kwargs(name: str) -> dict[str, Any]:
    for spec in META_CONTRASTS:
        if spec["name"] == name:
            return {
                "name": name,
                "col": spec["col"],
                "pos_vals": set(spec["pos_vals"]),
                "neg_vals": set(spec["neg_vals"]),
                "exclude_datasets": set(spec.get("exclude_datasets") or ()),
                "override_pos_datasets": set(spec.get("override_pos_datasets") or ()) or None,
            }
    raise KeyError(f"Unknown contrast {name!r}; available: {[s['name'] for s in META_CONTRASTS]}")


def leave_one_lab_out(
    ds_tbl: pl.DataFrame, contrast: str, *, round_output: bool = True
) -> dict[str, dict[str, Any]]:
    """Refit one pre-specified contrast with each laboratory family left out in turn.

    Datasets from the same laboratory (:data:`LAB_FAMILY_MAP`) are removed together, so the refits
    show how far an association depends on any single laboratory. Returns
    ``{lab_family: run_meta_contrast result + "excluded_datasets"}`` for every laboratory that
    contributes to the contrast. A refit that leaves one arm empty returns non-estimable (``None``)
    values.
    """
    kw = _contrast_kwargs(contrast)
    full = run_meta_contrast(ds_tbl, **kw, round_output=round_output)
    used = set(full["pos_datasets"]) | set(full["neg_datasets"])
    labs = ds_tbl.filter(pl.col("dataset").is_in(sorted(used))).select(["dataset", "lab_family"])
    out: dict[str, dict[str, Any]] = {}
    for lab in sorted(labs["lab_family"].unique().to_list()):
        dropped = sorted(labs.filter(pl.col("lab_family") == lab)["dataset"].to_list())
        kw_lab = {**kw, "exclude_datasets": kw["exclude_datasets"] | set(dropped)}
        res = run_meta_contrast(ds_tbl, **kw_lab, round_output=round_output)
        res["excluded_datasets"] = dropped
        out[lab] = res
    return out


def analyze_protocol_effects(
    h: HarmonizedDataset,
    *,
    cohorts: dict[str, tuple[float, bool]] | None = None,
    protocol_df: pl.DataFrame | None = None,
    axis_conf_df: pl.DataFrame | None = None,
    round_output: bool = True,
) -> dict[str, dict[str, Any]]:
    """Build each cohort in ``cohorts`` (default :data:`COHORTS`) and run all pre-specified meta-regressions.

    Returns ``{cohort_label: {"window_s", "n_subjects", "n_age_known", "n_datasets", "subjects",
    "datasets", "meta_regression", "leave_one_lab_out"}}`` where ``subjects`` and ``datasets`` are Polars
    frames, ``meta_regression`` maps contrast name to the :func:`run_meta_contrast` result, and
    ``leave_one_lab_out`` maps each of :data:`PRIMARY_CONTRASTS` to its :func:`leave_one_lab_out` refits.
    """
    if protocol_df is None:
        protocol_df = protocol_table()
    if axis_conf_df is None:
        axis_conf_df = cop_axis_confidence_table()
    out: dict[str, dict[str, Any]] = {}
    for label, (window_s, hc_only) in (cohorts or COHORTS).items():
        subj_df = build_subject_cohort(
            h, protocol_df, axis_conf_df, window_s=window_s, healthy_community_only=hc_only
        )
        ds_tbl = summarize_by_dataset(subj_df)
        out[label] = {
            "window_s": float(window_s),
            "n_subjects": int(subj_df.height),
            "n_age_known": int(subj_df["age_years"].is_not_null().sum()),
            "n_datasets": int(ds_tbl.height),
            "subjects": subj_df,
            "datasets": ds_tbl,
            "meta_regression": run_meta_contrasts(ds_tbl, round_output=round_output),
            "leave_one_lab_out": {
                name: leave_one_lab_out(ds_tbl, name, round_output=round_output) for name in PRIMARY_CONTRASTS
            },
        }
    return out
