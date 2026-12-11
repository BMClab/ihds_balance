#!/usr/bin/env python3
"""Investigate whether verbal postural instruction and foot placement affect harmonized COP sway.

Uses equal-duration windowing (30 s for healthy/community adults; 20 s for all adults including
clinical cohorts), subject-level median aggregation with confirmed overlap deduplication, and
three complementary analyses:

1. REML random-effects meta-regression with modified HKSJ t-tests at the dataset level
   (treating dataset as the independent clustering unit).
2. Class-balanced L2-regularized Logistic Regression evaluated under both Leave-One-Dataset-Out
   (LODO) cross-validation and naive 5-fold subject-level CV (quantifying lab-identity leakage).
3. Interpretable shallow CART Decision Trees (max_depth=2 and max_depth=3) evaluated under LODO
   and naive 5-fold CV, printing human-readable physical-unit split rules.

Requires only core ihds_balance dependencies (numpy, scipy, polars); zero extra packages needed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import optimize, stats

import ihds_balance as ihds

REPO = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO / "catalog" / "protocol_metadata.json"

# Strict baseline quiet-standing conditions (eyes open, rigid surface, no secondary tasks)
EO_RIGID_BASELINE_CONDITIONS: dict[str, set[str]] = {
    "aprigio21": {"pre_fatigue"},
    "audiffren16": {"open_rigid"},
    "bargiotas21": {"open_rigid"},
    "boari21": {"med_on_rigid_open"},
    "engel25": {"static_vr_tunnel_eyes_open"},
    "hagio19": {"QSt"},
    "laboissiere16": {"open_rigid"},
    "leeuwis26": {"baseline"},
    "lions16": {"free_stable"},
    "mangalam25": {"rigid_none"},
    "santos16": {"open_rigid"},
    "santos17": {"open_rigid"},
    "streepey21": {"WON"},
    "wang20": {"quiet_baseline_Q1"},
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


# ---------------------------------------------------------------------------
# Pure NumPy/SciPy ML & Meta-Regression Primitives
# ---------------------------------------------------------------------------


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pos = y == 1
    neg = y == 0
    n1, n0 = int(np.sum(pos)), int(np.sum(neg))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    u = float(np.sum(ranks[pos])) - n1 * (n1 + 1) / 2.0
    return u / (n1 * n0)


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    tpr = float(np.mean(p[y == 1] == 1)) if np.any(y == 1) else float("nan")
    tnr = float(np.mean(p[y == 0] == 0)) if np.any(y == 0) else float("nan")
    if math.isnan(tpr) or math.isnan(tnr):
        return float("nan")
    return 0.5 * (tpr + tnr)


def _sample_weights(y: np.ndarray, datasets: np.ndarray | None = None, balance_datasets: bool = True) -> np.ndarray:
    """Compute class-balanced (and optionally equal-dataset-weighted) sample weights."""
    y = np.asarray(y, dtype=int)
    w = np.ones(len(y), dtype=np.float64)
    if balance_datasets and datasets is not None:
        for ds in np.unique(datasets):
            m = datasets == ds
            w[m] = 1.0 / float(np.sum(m))
    # Normalize total weight per class to 0.5
    for cls in (0, 1):
        m = y == cls
        tot = float(np.sum(w[m]))
        if tot > 0:
            w[m] *= 0.5 / tot
    return w * len(y)


class LogisticL2:
    """Standardized class-balanced L2-regularized logistic regression via L-BFGS-B."""

    def __init__(self, l2_reg: float = 1.0) -> None:
        self.l2_reg = float(l2_reg)
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> LogisticL2:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        w = np.ones(len(y), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        w = w / float(np.sum(w))
        self.mu_ = np.mean(X, axis=0)
        sd = np.std(X, axis=0, ddof=0)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        Z = (X - self.mu_) / self.sd_
        d = Z.shape[1]
        lam = self.l2_reg / max(1.0, float(len(y)))

        def loss_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            b = params[0]
            beta = params[1:]
            eta = np.clip(b + Z @ beta, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-eta))
            # Weighted log-loss + L2 penalty on slopes only
            ll = -np.sum(w * (y * np.log(np.clip(p, 1e-15, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-15, 1.0))))
            reg = 0.5 * lam * float(np.dot(beta, beta))
            diff = w * (p - y)
            gb = float(np.sum(diff))
            gbeta = Z.T @ diff + lam * beta
            return float(ll + reg), np.concatenate([[gb], gbeta])

        res = optimize.minimize(loss_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
        self.intercept_ = float(res.x[0])
        self.coef_ = res.x[1:].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mu_ is not None and self.sd_ is not None and self.coef_ is not None
        Z = (np.asarray(X, dtype=np.float64) - self.mu_) / self.sd_
        eta = np.clip(self.intercept_ + Z @ self.coef_, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-eta))


@dataclass
class TreeNode:
    prob1: float
    n_samples: int
    n_pos: int
    feature_idx: int | None = None
    threshold: float | None = None
    left: TreeNode | None = None
    right: TreeNode | None = None


class DecisionTreeCART:
    """Exact weighted Gini CART classifier (shallow, interpretable)."""

    def __init__(self, max_depth: int = 2, min_samples_leaf: int = 10) -> None:
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.root_: TreeNode | None = None
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> DecisionTreeCART:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        w = np.ones(len(y), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        imp = np.zeros(X.shape[1], dtype=np.float64)

        def gini(w_tot: float, w_pos: float) -> float:
            if w_tot <= 0.0:
                return 0.0
            p = w_pos / w_tot
            return 2.0 * p * (1.0 - p)

        def build(idx: np.ndarray, depth: int) -> TreeNode:
            wy = w[idx]
            yy = y[idx]
            w_tot = float(np.sum(wy))
            w_pos = float(np.sum(wy[yy == 1]))
            p1 = w_pos / w_tot if w_tot > 0 else 0.5
            node = TreeNode(prob1=p1, n_samples=len(idx), n_pos=int(np.sum(yy == 1)))
            if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf or p1 <= 1e-9 or p1 >= 1.0 - 1e-9:
                return node

            parent_g = gini(w_tot, w_pos)
            best_gain = 1e-12
            best_feat: int | None = None
            best_thr: float | None = None
            best_mask: np.ndarray | None = None

            for j in range(X.shape[1]):
                vals = X[idx, j]
                order = np.argsort(vals)
                sv = vals[order]
                sw = wy[order]
                sy = yy[order]
                cw = np.cumsum(sw)
                cp = np.cumsum(sw * sy)
                # Valid split positions where value changes and both sides have >= min_samples_leaf
                for k in range(self.min_samples_leaf - 1, len(idx) - self.min_samples_leaf):
                    if sv[k] == sv[k + 1]:
                        continue
                    wl = float(cw[k])
                    wr = w_tot - wl
                    pl = float(cp[k])
                    pr = w_pos - pl
                    gain = w_tot * parent_g - (wl * gini(wl, pl) + wr * gini(wr, pr))
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = j
                        best_thr = 0.5 * (float(sv[k]) + float(sv[k + 1]))
                        best_mask = vals <= best_thr

            if best_feat is None or best_thr is None or best_mask is None:
                return node
            imp[best_feat] += best_gain
            node.feature_idx = best_feat
            node.threshold = best_thr
            node.left = build(idx[best_mask], depth + 1)
            node.right = build(idx[~best_mask], depth + 1)
            return node

        self.root_ = build(np.arange(len(y)), 0)
        tot_imp = float(np.sum(imp))
        self.feature_importances_ = imp / tot_imp if tot_imp > 0 else imp
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.root_ is not None
        X = np.asarray(X, dtype=np.float64)
        out = np.empty(len(X), dtype=np.float64)
        for i in range(len(X)):
            node = self.root_
            while node.feature_idx is not None and node.threshold is not None and node.left is not None and node.right is not None:
                node = node.left if X[i, node.feature_idx] <= node.threshold else node.right
            out[i] = node.prob1
        return out

    def format_rules(self, feature_names: list[str], exp_thresholds: bool = True) -> list[str]:
        assert self.root_ is not None
        lines: list[str] = []

        def walk(node: TreeNode, indent: str) -> None:
            if node.feature_idx is None or node.threshold is None or node.left is None or node.right is None:
                lines.append(f"{indent}-> P(class=1)={node.prob1:.2f} (n={node.n_samples}, pos={node.n_pos})")
                return
            fname = feature_names[node.feature_idx]
            unit = FEATURE_UNITS.get(fname, "")
            thr_disp = f"{math.exp(node.threshold):.3g} {unit}".strip() if exp_thresholds else f"{node.threshold:.3g}"
            lines.append(f"{indent}if {fname} <= {thr_disp}:")
            walk(node.left, indent + "  ")
            lines.append(f"{indent}else ({fname} > {thr_disp}):")
            walk(node.right, indent + "  ")

        walk(self.root_, "")
        return lines


def reml_meta_regression(y: np.ndarray, vi: np.ndarray, x: np.ndarray) -> dict[str, float]:
    """Random-effects REML meta-regression y_i = b0 + b1 * x_i + u_i + e_i with modified HKSJ inference."""
    y = np.asarray(y, dtype=np.float64)
    vi = np.asarray(vi, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    k = len(y)
    X = np.column_stack([np.ones(k), x])
    p = X.shape[1]
    if k <= p or np.std(x) < 1e-12:
        return {"k": float(k), "beta1": float("nan"), "ratio": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_hksj": float("nan"), "tau2": float("nan"), "i2_res": float("nan")}

    def neg_reml(tau2: float) -> float:
        w = 1.0 / (vi + tau2)
        XtW = X.T * w
        XtWX = XtW @ X
        sign, logdet_xtwx = np.linalg.slogdet(XtWX)
        if sign <= 0:
            return 1e12
        beta = np.linalg.solve(XtWX, XtW @ y)
        r = y - X @ beta
        return 0.5 * (float(np.sum(np.log(vi + tau2))) + float(logdet_xtwx) + float(np.sum(w * r * r)))

    upper = max(10.0, 20.0 * float(np.var(y, ddof=1)))
    res = optimize.minimize_scalar(neg_reml, bounds=(0.0, upper), method="bounded")
    tau2 = float(max(0.0, res.x))

    w = 1.0 / (vi + tau2)
    XtW = X.T * w
    XtWX = XtW @ X
    cov = np.linalg.inv(XtWX)
    beta = cov @ (XtW @ y)
    r = y - X @ beta
    df = k - p
    q_res = float(np.sum(w * r * r))
    q_hksj = max(1.0, q_res / float(df))
    se1 = math.sqrt(q_hksj * float(cov[1, 1]))
    t_val = float(beta[1]) / se1 if se1 > 0 else float("nan")
    p_val = float(2.0 * stats.t.sf(abs(t_val), df)) if math.isfinite(t_val) else float("nan")
    t_crit = float(stats.t.ppf(0.975, df))
    b1 = float(beta[1])
    # Residual I^2
    w_fe = 1.0 / vi
    XtW_fe = X.T * w_fe
    beta_fe = np.linalg.solve(XtW_fe @ X, XtW_fe @ y)
    q_fe = float(np.sum(w_fe * (y - X @ beta_fe) ** 2))
    i2_res = max(0.0, 100.0 * (q_fe - df) / q_fe) if q_fe > 0 else 0.0
    return {
        "k": float(k),
        "beta1": b1,
        "ratio": math.exp(b1),
        "ci_low": math.exp(b1 - t_crit * se1),
        "ci_high": math.exp(b1 + t_crit * se1),
        "p_hksj": p_val,
        "tau2": tau2,
        "i2_res": i2_res,
    }


# ---------------------------------------------------------------------------
# Cohort Construction (Equal-Duration Windowing)
# ---------------------------------------------------------------------------


def build_equal_window_subject_cohort(
    h: ihds.HarmonizedDataset,
    protocol_df: pl.DataFrame,
    *,
    window_s: float,
    healthy_community_only: bool,
) -> pl.DataFrame:
    """Build equal-duration subject-level median COP features joined with protocol metadata."""
    rec = h.records.select(["record_id", "dataset", "subject_id", "vision", "surface", "clinical_group", "condition_raw", "duration_s", "has_cop_2d", "pool_include"])
    subj = h.subjects.select(["subject_id", "age_years", "sex"])
    base = rec.join(subj, on="subject_id", how="left").filter(
        pl.col("pool_include")
        & (pl.col("vision") == "open")
        & (pl.col("surface") == "rigid")
        & pl.col("has_cop_2d")
        & (pl.col("duration_s") >= window_s - 0.05)
    )
    # Keep strictly baseline quiet-standing conditions
    cond_expr = pl.lit(False)
    for ds_id, allowed in EO_RIGID_BASELINE_CONDITIONS.items():
        cond_expr = cond_expr | ((pl.col("dataset") == ds_id) & pl.col("condition_raw").is_in(sorted(allowed)))
    base = base.filter(cond_expr)
    if healthy_community_only:
        base = base.filter(pl.col("clinical_group").is_in(["healthy", "community_adult"]))

    win = ihds.compute_windowed_features(
        base,
        h.cop_signals,
        window_s=window_s,
        mode="first",
        start_s=0.0,
        re_demean=True,
        preset="core",
        validate_clock=True,
    )
    win = win.with_columns((pl.col("cop_rms_ml") / pl.col("cop_rms_ap")).alias("cop_ml_ap_ratio"))

    # Aggregate to 1 row per unique subject (median across trial repetitions)
    agg_exprs = [pl.col(c).median().alias(c) for c in FEATURE_COLS]
    agg_exprs.extend(
        [
            pl.col("age_years").first().alias("age_years"),
            pl.col("sex").first().alias("sex"),
            pl.col("clinical_group").first().alias("clinical_group"),
            pl.len().alias("n_trials"),
        ]
    )
    subj_df = win.group_by(["dataset", "subject_id"]).agg(agg_exprs).sort(["dataset", "subject_id"])
    return subj_df.join(protocol_df, on="dataset", how="left")


# ---------------------------------------------------------------------------
# LODO vs. Naive CV Evaluation Helper
# ---------------------------------------------------------------------------


def evaluate_classification_task(
    df: pl.DataFrame,
    *,
    task_name: str,
    y_col: str,
    feature_cols: tuple[str, ...] = FEATURE_COLS,
    balance_datasets: bool = True,
) -> dict[str, Any]:
    """Run LODO CV and naive 5-fold subject CV for Logistic Regression and shallow CART trees."""
    sub = df.filter(pl.col(y_col).is_not_null())
    for c in feature_cols:
        sub = sub.filter(pl.col(c).is_not_null() & pl.col(c).is_finite() & (pl.col(c) > 0.0))

    X_log = np.column_stack([np.log(sub[c].to_numpy().astype(np.float64)) for c in feature_cols])
    y = sub[y_col].to_numpy().astype(int)
    ds = sub["dataset"].to_numpy()
    uniq_ds = sorted(np.unique(ds).tolist())
    ds_class = {d: int(y[ds == d][0]) for d in uniq_ds}

    n_ds_pos = sum(1 for v in ds_class.values() if v == 1)
    n_ds_neg = sum(1 for v in ds_class.values() if v == 0)

    models_spec = [
        ("logistic_l2", lambda: LogisticL2(l2_reg=5.0)),
        ("cart_depth2", lambda: DecisionTreeCART(max_depth=2, min_samples_leaf=8)),
        ("cart_depth3", lambda: DecisionTreeCART(max_depth=3, min_samples_leaf=8)),
    ]

    results: dict[str, Any] = {
        "task": task_name,
        "n_subjects": int(len(y)),
        "n_pos_subjects": int(np.sum(y == 1)),
        "n_neg_subjects": int(np.sum(y == 0)),
        "n_datasets": len(uniq_ds),
        "n_pos_datasets": n_ds_pos,
        "n_neg_datasets": n_ds_neg,
        "datasets_pos": [d for d, v in ds_class.items() if v == 1],
        "datasets_neg": [d for d, v in ds_class.items() if v == 0],
        "models": {},
    }

    # Pre-assign deterministic stratified 5-fold subject splits (naive CV baseline)
    rng = np.random.default_rng(42)
    fold_ids = np.zeros(len(y), dtype=int)
    for cls in (0, 1):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        for k_i, idx_val in enumerate(cls_idx):
            fold_ids[idx_val] = k_i % 5

    for mname, factory in models_spec:
        # 1. LODO CV
        oof_lodo = np.full(len(y), np.nan, dtype=np.float64)
        for hold_ds in uniq_ds:
            tr = ds != hold_ds
            te = ds == hold_ds
            if len(np.unique(y[tr])) < 2:
                continue
            w_tr = _sample_weights(y[tr], ds[tr], balance_datasets=balance_datasets)
            clf = factory().fit(X_log[tr], y[tr], sample_weight=w_tr)
            oof_lodo[te] = clf.predict_proba(X_log[te])

        valid_lodo = np.isfinite(oof_lodo)
        subj_auc_lodo = roc_auc_score(y[valid_lodo], oof_lodo[valid_lodo])
        subj_bacc_lodo = balanced_accuracy(y[valid_lodo], (oof_lodo[valid_lodo] >= 0.5).astype(int))

        # Dataset-level LODO AUC (mean predicted probability per held-out dataset)
        ds_y = np.array([ds_class[d] for d in uniq_ds], dtype=int)
        ds_p = np.array([float(np.mean(oof_lodo[ds == d])) for d in uniq_ds], dtype=np.float64)
        ds_auc_lodo = roc_auc_score(ds_y, ds_p)
        ds_bacc_lodo = balanced_accuracy(ds_y, (ds_p >= 0.5).astype(int))
        per_ds_probs = {d: round(float(p), 3) for d, p in zip(uniq_ds, ds_p, strict=True)}

        # 2. Naive 5-fold subject-level CV (leaks dataset/lab identity!)
        oof_naive = np.full(len(y), np.nan, dtype=np.float64)
        for f_id in range(5):
            tr = fold_ids != f_id
            te = fold_ids == f_id
            w_tr = _sample_weights(y[tr], ds[tr], balance_datasets=balance_datasets)
            clf = factory().fit(X_log[tr], y[tr], sample_weight=w_tr)
            oof_naive[te] = clf.predict_proba(X_log[te])
        subj_auc_naive = roc_auc_score(y, oof_naive)
        subj_bacc_naive = balanced_accuracy(y, (oof_naive >= 0.5).astype(int))

        # 3. Full fit for interpretable coefficients / split rules
        w_all = _sample_weights(y, ds, balance_datasets=balance_datasets)
        full_clf = factory().fit(X_log, y, sample_weight=w_all)
        extra: dict[str, Any] = {}
        if isinstance(full_clf, LogisticL2) and full_clf.coef_ is not None:
            extra["std_coefs"] = {c: round(float(b), 3) for c, b in zip(feature_cols, full_clf.coef_, strict=True)}
        elif isinstance(full_clf, DecisionTreeCART) and full_clf.feature_importances_ is not None:
            extra["importances"] = {c: round(float(v), 3) for c, v in zip(feature_cols, full_clf.feature_importances_, strict=True)}
            extra["rules"] = full_clf.format_rules(list(feature_cols), exp_thresholds=True)

        results["models"][mname] = {
            "lodo_subject_auc": round(subj_auc_lodo, 3),
            "lodo_subject_bacc": round(subj_bacc_lodo, 3),
            "lodo_dataset_auc": round(ds_auc_lodo, 3),
            "lodo_dataset_bacc": round(ds_bacc_lodo, 3),
            "naive5fold_subject_auc": round(subj_auc_naive, 3),
            "naive5fold_subject_bacc": round(subj_bacc_naive, 3),
            "heldout_dataset_mean_prob1": per_ds_probs,
            **extra,
        }
    return results


def dataset_summary_and_meta_regression(
    df: pl.DataFrame,
    *,
    group_col: str,
    pos_vals: set[str],
    neg_vals: set[str],
    label: str,
) -> dict[str, Any]:
    """Compute per-dataset log-scale means/variances and REML+HKSJ meta-regression across datasets."""
    sub = df.filter(pl.col(group_col).is_in(sorted(pos_vals | neg_vals)))
    out: dict[str, Any] = {"contrast": label, "features": {}}
    for col in FEATURE_COLS:
        ds_means: list[float] = []
        ds_vars: list[float] = []
        ds_x: list[float] = []
        ds_names: list[str] = []
        for (ds_name,), part in sorted(sub.partition_by("dataset", as_dict=True).items()):
            vals = part[col].to_numpy().astype(np.float64)
            vals = vals[np.isfinite(vals) & (vals > 0.0)]
            if len(vals) < 3:
                continue
            lv = np.log(vals)
            sd = float(np.std(lv, ddof=1))
            if sd <= 0.0:
                continue
            grp_val = str(part[group_col][0])
            ds_names.append(str(ds_name))
            ds_means.append(float(np.mean(lv)))
            ds_vars.append((sd * sd) / float(len(lv)))
            ds_x.append(1.0 if grp_val in pos_vals else 0.0)
        mr = reml_meta_regression(np.array(ds_means), np.array(ds_vars), np.array(ds_x))
        out["features"][col] = {
            "k_datasets": int(mr["k"]),
            "k_pos": int(sum(1 for v in ds_x if v == 1.0)),
            "k_neg": int(sum(1 for v in ds_x if v == 0.0)),
            "geom_mean_ratio_pos_over_neg": round(mr["ratio"], 3),
            "ci95_low": round(mr["ci_low"], 3),
            "ci95_high": round(mr["ci_high"], 3),
            "p_hksj": round(mr["p_hksj"], 4),
            "i2_residual_pct": round(mr["i2_res"], 1),
        }
    return out


def main() -> int:
    pm_raw = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    protocol_df = pl.DataFrame(pm_raw["datasets"])
    h = ihds.load_harmonized()

    report: dict[str, Any] = {"cohorts": {}}

    for cohort_name, win_s, hc_only in (
        ("healthy_community_30s", 30.0, True),
        ("all_adults_20s", 20.0, False),
    ):
        sdf = build_equal_window_subject_cohort(h, protocol_df, window_s=win_s, healthy_community_only=hc_only)

        # Dataset-level descriptive table
        ds_table = (
            sdf.group_by(["dataset", "instruction_class", "foot_placement_class", "stance_width_category"])
            .agg(
                [
                    pl.len().alias("n_subj"),
                    pl.col("age_years").median().alias("med_age"),
                    *[pl.col(c).log().mean().exp().round(3).alias(f"{c}_gm") for c in FEATURE_COLS],
                ]
            )
            .sort("dataset")
        )

        # Binary labels for targeted contrasts
        sdf_labeled = sdf.with_columns(
            [
                pl.when(pl.col("instruction_class") == "still_as_possible")
                .then(1)
                .when(pl.col("instruction_class") == "relaxed_quiet")
                .then(0)
                .otherwise(None)
                .alias("y_inst_still_vs_relaxed"),
                pl.when(pl.col("stance_width_category") == "narrow")
                .then(1)
                .when(pl.col("stance_width_category").is_in(["medium_standardized", "shoulder_width"]))
                .then(0)
                .otherwise(None)
                .alias("y_feet_narrow_vs_wider"),
                pl.when(pl.col("foot_placement_class").is_in(["standardized_template", "feet_together"]))
                .then(1)
                .when(pl.col("foot_placement_class").is_in(["shoulder_width_approx", "self_selected"]))
                .then(0)
                .otherwise(None)
                .alias("y_feet_controlled_vs_approx_free"),
            ]
        )

        meta_regs = [
            dataset_summary_and_meta_regression(
                sdf,
                group_col="instruction_class",
                pos_vals={"still_as_possible"},
                neg_vals={"relaxed_quiet"},
                label="Instruction: still_as_possible vs. relaxed_quiet",
            ),
            dataset_summary_and_meta_regression(
                sdf,
                group_col="stance_width_category",
                pos_vals={"narrow"},
                neg_vals={"medium_standardized", "shoulder_width"},
                label="Stance width: narrow (<=10 cm / together) vs. wider (medium / shoulder)",
            ),
            dataset_summary_and_meta_regression(
                sdf,
                group_col="foot_placement_class",
                pos_vals={"standardized_template", "feet_together"},
                neg_vals={"shoulder_width_approx", "self_selected"},
                label="Foot control: standardized/together vs. shoulder-approx/self-selected",
            ),
        ]

        cls_tasks = [
            evaluate_classification_task(sdf_labeled, task_name="Instruction: still_as_possible (1) vs. relaxed_quiet (0)", y_col="y_inst_still_vs_relaxed"),
            evaluate_classification_task(sdf_labeled, task_name="Stance width: narrow (1) vs. wider (0)", y_col="y_feet_narrow_vs_wider"),
            evaluate_classification_task(sdf_labeled, task_name="Foot control: standardized/together (1) vs. approx/free (0)", y_col="y_feet_controlled_vs_approx_free"),
        ]

        report["cohorts"][cohort_name] = {
            "window_s": win_s,
            "healthy_community_only": hc_only,
            "n_subjects": sdf.height,
            "n_datasets": sdf["dataset"].n_unique(),
            "dataset_table": ds_table.to_dicts(),
            "meta_regressions": meta_regs,
            "classification_tasks": cls_tasks,
        }

        print(f"\n{'=' * 96}")
        print(f"COHORT: {cohort_name} | window={win_s:.0f}s | n_subjects={sdf.height} | n_datasets={sdf['dataset'].n_unique()}")
        print(f"{'=' * 96}")
        pl.Config.set_tbl_rows(30)
        pl.Config.set_tbl_cols(20)
        pl.Config.set_tbl_width_chars(240)
        print(ds_table)

        print("\n--- REML + HKSJ Dataset-Level Meta-Regressions (Geometric Mean Ratios) ---")
        for mr in meta_regs:
            print(f"\n* {mr['contrast']}")
            for fcol, vals in mr["features"].items():
                print(
                    f"  {fcol:20s} | k={vals['k_datasets']:2d} ({vals['k_pos']} vs {vals['k_neg']}) | "
                    f"GMR={vals['geom_mean_ratio_pos_over_neg']:.3f} "
                    f"[{vals['ci95_low']:.3f}, {vals['ci95_high']:.3f}] | "
                    f"p_HKSJ={vals['p_hksj']:.4f} | I2_res={vals['i2_residual_pct']:.1f}%"
                )

        print("\n--- Logistic Regression & CART Decision Tree (LODO CV vs. Naive 5-Fold Subject CV) ---")
        for ct in cls_tasks:
            print(f"\n* {ct['task']} | n={ct['n_subjects']} ({ct['n_pos_subjects']}+ / {ct['n_neg_subjects']}-) | k={ct['n_datasets']} ({ct['n_pos_datasets']}+ vs {ct['n_neg_datasets']}-)")
            print(f"  pos datasets: {ct['datasets_pos']}")
            print(f"  neg datasets: {ct['datasets_neg']}")
            for mname, mres in ct["models"].items():
                print(
                    f"  [{mname:11s}] LODO subj AUC={mres['lodo_subject_auc']:.3f} (bAcc={mres['lodo_subject_bacc']:.3f}) | "
                    f"LODO ds AUC={mres['lodo_dataset_auc']:.3f} (bAcc={mres['lodo_dataset_bacc']:.3f}) | "
                    f"Naive5F subj AUC={mres['naive5fold_subject_auc']:.3f} (bAcc={mres['naive5fold_subject_bacc']:.3f})"
                )
                if "std_coefs" in mres:
                    print(f"      std_coefs: {mres['std_coefs']}")
                if "rules" in mres and mname == "cart_depth2":
                    print(f"      importances: {mres['importances']}")
                    for rl in mres["rules"]:
                        print(f"      {rl}")

    out_path = REPO / "benchmarks" / "results" / "protocol_effects_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved JSON summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
