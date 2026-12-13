#!/usr/bin/env python3
"""Exploratory analysis of verbal postural instruction and foot placement in harmonized COP sway.

Uses equal-duration windowing (30 s for healthy/community cohorts; 20 s for all eligible
cohorts including clinical groups), subject-level median aggregation with confirmed overlap
deduplication (pool_include=True), and three complementary analyses:

1. REML random-effects meta-regression with modified HKSJ t-tests and Benjamini-Hochberg
   FDR adjustment across outcomes, plus pre-specified sensitivities:
   - S1: verified COP AP/ML axes only (excluding laboissiere16, whose axes are unverified)
   - S2: uncued rigid standing only (excluding leeuwis26, which used auditory COP feedback)
   - S3: stance-width threshold sensitivity (moving lions16 [11 cm heels] into narrow)
   - S4: explicitly stated relaxed instruction only (still_as_possible vs. explicit_relaxed)
2. Class- and dataset-balanced L2-regularized Logistic Regression evaluated under:
   - Leave-One-Dataset-Out (LODO) CV with exact Mann-Whitney U dataset-AUC p-values
   - Leave-One-Lab-Out (LOLO) CV grouping known same-laboratory dataset families
   - Repeated (5x) naive 5-fold subject-level CV (quantifying dataset/lab leakage)
3. Interpretable shallow CART Decision Trees (max_depth=2 and max_depth=3) evaluated under
   the same LODO, LOLO, and repeated naive 5-fold CV protocols.

Important methodological caveats:
- Each meta-regression is a single-moderator observational between-study model; it estimates
  between-study associations rather than causal within-laboratory effects.
- Individual ages are unreported for several studies (aprigio21, engel25, hagio19) and
  lions16 includes participants aged 17.3-34.1 yr; no individual age filter is applied.
- Equal-duration windows use the opening segment (mode="first") of each trial.

Requires only core ihds_balance dependencies (numpy, scipy, polars); zero extra packages needed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import optimize, stats

import ihds_balance as ihds
from ihds_balance import _resources

from ihds_balance.protocol import (
    FEATURE_COLS,
    FEATURE_UNITS,
    _finite_round,
    build_subject_cohort,
    cop_axis_confidence_table,
    run_meta_contrasts,
    summarize_by_dataset,
)

REPO = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPO / "catalog" / "protocol_metadata.json"
HMAP_PATH = REPO / "catalog" / "harmonization_map.json"


# ---------------------------------------------------------------------------
# Helpers & Pure NumPy/SciPy ML + Meta-Regression Primitives
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC (ties averaged)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    pos = y == 1
    neg = y == 0
    n1, n0 = int(np.sum(pos)), int(np.sum(neg))
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    u = float(np.sum(ranks[pos])) - n1 * (n1 + 1) / 2.0
    return u / (n1 * n0)


def exact_auc_pvalue(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Two-sided exact (or tie-corrected asymptotic) Mann-Whitney U p-value for AUC != 0.5."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    valid = np.isfinite(s)
    y = y[valid]
    s = s[valid]
    x1 = s[y == 1]
    x0 = s[y == 0]
    if len(x1) == 0 or len(x0) == 0:
        return float("nan")
    has_ties = len(np.unique(s)) < len(s)
    method = "asymptotic" if has_ties else "exact"
    return float(stats.mannwhitneyu(x1, x0, alternative="two-sided", method=method).pvalue)


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    tpr = float(np.mean(p[y == 1] == 1)) if np.any(y == 1) else float("nan")
    tnr = float(np.mean(p[y == 0] == 0)) if np.any(y == 0) else float("nan")
    if math.isnan(tpr) or math.isnan(tnr):
        return float("nan")
    return 0.5 * (tpr + tnr)


def make_dataset_balanced_weights(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Weight each subject so every group (dataset or lab) and both classes contribute equally."""
    w = np.zeros(len(y), dtype=float)
    for cls in (0, 1):
        cls_mask = y == cls
        cls_groups = np.unique(groups[cls_mask])
        if len(cls_groups) == 0:
            continue
        for g in cls_groups:
            m = cls_mask & (groups == g)
            w[m] = 1.0 / (2.0 * len(cls_groups) * float(np.sum(m)))
    total = float(np.sum(w))
    return w * (len(y) / total) if total > 0 else np.ones(len(y), dtype=float)


class LogisticL2:
    """Weighted L2-regularized binary logistic regression (weighted standardization + L-BFGS-B)."""

    def __init__(self, l2_reg: float = 5.0) -> None:
        self.l2_reg = l2_reg
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.converged_: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> LogisticL2:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        w = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        w = w / float(np.sum(w))

        # Weighted standardization consistent with weighted logistic loss
        mean = np.sum(w[:, None] * X, axis=0)
        var = np.sum(w[:, None] * (X - mean) ** 2, axis=0)
        std = np.sqrt(np.maximum(var, 0.0))
        std[std < 1e-12] = 1.0
        self.mean_ = mean
        self.std_ = std
        Xs = (X - self.mean_) / self.std_

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            b = params[0]
            beta = params[1:]
            z = np.clip(b + Xs @ beta, -35.0, 35.0)
            p = 1.0 / (1.0 + np.exp(-z))
            loss = float(np.sum(w * (np.logaddexp(0.0, z) - y * z))) + 0.5 * self.l2_reg * float(np.sum(beta**2)) / n
            diff = w * (p - y)
            grad = np.empty_like(params)
            grad[0] = float(np.sum(diff))
            grad[1:] = Xs.T @ diff + (self.l2_reg / n) * beta
            return loss, grad

        res = optimize.minimize(
            loss_and_grad,
            np.zeros(d + 1, dtype=float),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-12, "maxiter": 500},
        )
        self.converged_ = bool(res.success)
        self.intercept_ = float(res.x[0])
        self.coef_ = res.x[1:].copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None and self.coef_ is not None
        Xs = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        z = np.clip(self.intercept_ + Xs @ self.coef_, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-z))


@dataclass
class _TreeNode:
    prob: float
    n_samples: int
    n_pos: int
    feature: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    gain: float = 0.0


class DecisionTreeCART:
    """Weighted binary CART classifier using Gini impurity (first candidate retained on exact ties)."""

    def __init__(self, max_depth: int = 2, min_samples_leaf: int = 10) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.root_: _TreeNode | None = None
        self.feature_importances_: np.ndarray | None = None

    @staticmethod
    def _gini(w_pos: float, w_tot: float) -> float:
        if w_tot <= 0.0:
            return 0.0
        p = w_pos / w_tot
        return 2.0 * p * (1.0 - p)

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> DecisionTreeCART:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        n, d = X.shape
        w = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        importances = np.zeros(d, dtype=float)

        def build(idx: np.ndarray, depth: int) -> _TreeNode:
            wy = w[idx]
            yy = y[idx]
            w_tot = float(np.sum(wy))
            w_pos = float(np.sum(wy[yy == 1]))
            prob = w_pos / w_tot if w_tot > 0 else 0.5
            node = _TreeNode(prob=prob, n_samples=len(idx), n_pos=int(np.sum(yy == 1)))
            if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf or w_pos == 0.0 or w_pos == w_tot:
                return node

            parent_imp = self._gini(w_pos, w_tot)
            best_gain = 1e-12
            best_feat: int | None = None
            best_thr: float | None = None
            best_left_idx: np.ndarray | None = None
            best_right_idx: np.ndarray | None = None

            for f in range(d):
                vals = X[idx, f]
                order = np.argsort(vals, kind="mergesort")
                sv = vals[order]
                sw = wy[order]
                sy = yy[order]
                cum_w = np.cumsum(sw)
                cum_pos = np.cumsum(sw * sy)
                for k in range(self.min_samples_leaf - 1, len(idx) - self.min_samples_leaf):
                    if sv[k] == sv[k + 1]:
                        continue
                    wl = float(cum_w[k])
                    wr = w_tot - wl
                    p_left = float(cum_pos[k])
                    p_right = w_pos - p_left
                    gain = w_tot * parent_imp - (wl * self._gini(p_left, wl) + wr * self._gini(p_right, wr))
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = f
                        best_thr = 0.5 * float(sv[k] + sv[k + 1])
                        best_left_idx = idx[order[: k + 1]]
                        best_right_idx = idx[order[k + 1 :]]

            if best_feat is None or best_thr is None or best_left_idx is None or best_right_idx is None:
                return node
            importances[best_feat] += best_gain
            node.feature = best_feat
            node.threshold = best_thr
            node.gain = best_gain
            node.left = build(best_left_idx, depth + 1)
            node.right = build(best_right_idx, depth + 1)
            return node

        self.root_ = build(np.arange(n), 0)
        tot_imp = float(np.sum(importances))
        self.feature_importances_ = importances / tot_imp if tot_imp > 0 else importances
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.root_ is not None
        X = np.asarray(X, dtype=float)
        out = np.empty(len(X), dtype=float)
        for i in range(len(X)):
            node = self.root_
            while node.feature is not None and node.threshold is not None:
                assert node.left is not None and node.right is not None
                node = node.left if X[i, node.feature] <= node.threshold else node.right
            out[i] = node.prob
        return out

    def format_rules(self, feature_names: list[str], *, exp_thresholds: bool = True) -> str:
        assert self.root_ is not None
        lines: list[str] = []

        def walk(node: _TreeNode, indent: int) -> None:
            pad = "  " * indent
            if node.feature is None or node.threshold is None:
                lines.append(
                    f"{pad}-> weighted_P(class=1)={node.prob:.2f} (raw n={node.n_samples}, raw_pos={node.n_pos})"
                )
                return
            fname = feature_names[node.feature]
            unit = FEATURE_UNITS.get(fname, "")
            thr_val = math.exp(node.threshold) if exp_thresholds else node.threshold
            lines.append(f"{pad}if {fname} <= {thr_val:.3g} {unit}:")
            assert node.left is not None and node.right is not None
            walk(node.left, indent + 1)
            lines.append(f"{pad}else ({fname} > {thr_val:.3g} {unit}):")
            walk(node.right, indent + 1)

        walk(self.root_, 0)
        return "\n".join(lines)



# ---------------------------------------------------------------------------
# Classifier evaluation (meta-regression and cohort construction live in ihds_balance.protocol)
# ---------------------------------------------------------------------------


def _eval_group_cv(
    factory: Any,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    ds_ids: np.ndarray,
) -> dict[str, Any]:
    """Leave-One-Group-Out CV (group = dataset for LODO, or lab_family for LOLO)."""
    uniq_g = sorted(set(groups.tolist()))
    oof_probs = np.full(len(y), np.nan, dtype=float)
    skipped_groups: list[str] = []
    for g_val in uniq_g:
        test_m = groups == g_val
        train_m = ~test_m
        if len(np.unique(y[train_m])) < 2:
            skipped_groups.append(str(g_val))
            continue
        w_tr = make_dataset_balanced_weights(y[train_m], groups[train_m])
        clf = factory().fit(X[train_m], y[train_m], w_tr)
        oof_probs[test_m] = clf.predict_proba(X[test_m])

    valid = np.isfinite(oof_probs)
    if skipped_groups or not np.all(valid):
        return {
            "complete": False,
            "skipped_groups": skipped_groups,
            "subj_auc": None,
            "subj_bacc": None,
            "group_auc": None,
            "group_auc_p_exact": None,
            "group_bacc": None,
            "per_group_mean_prob": {},
        }

    subj_auc = roc_auc_score(y, oof_probs)
    subj_bacc = balanced_accuracy(y, (oof_probs >= 0.5).astype(int))
    g_y = np.array([int(y[groups == g][0]) for g in uniq_g])
    g_p = np.array([float(np.mean(oof_probs[groups == g])) for g in uniq_g])
    g_auc = roc_auc_score(g_y, g_p)
    g_auc_p = exact_auc_pvalue(g_y, g_p)
    g_bacc = balanced_accuracy(g_y, (g_p >= 0.5).astype(int))
    return {
        "complete": True,
        "skipped_groups": [],
        "subj_auc": _finite_round(subj_auc, 3),
        "subj_bacc": _finite_round(subj_bacc, 3),
        "group_auc": _finite_round(g_auc, 3),
        "group_auc_p_exact": _finite_round(g_auc_p, 4),
        "group_bacc": _finite_round(g_bacc, 3),
        "per_group_mean_prob": {g: _finite_round(float(p), 3) for g, p in zip(uniq_g, g_p, strict=True)},
    }


def evaluate_classifiers(
    subj_df: pl.DataFrame,
    *,
    task_name: str,
    y_expr: pl.Expr,
    feature_cols: tuple[str, ...] = FEATURE_COLS,
    n_naive_repeats: int = 5,
) -> dict[str, Any]:
    """Run Logistic Regression and CART (depth 2 & 3) under LODO, LOLO (lab-grouped), and repeated naive 5-fold CV."""
    sub = subj_df.with_columns(y_expr.alias("y")).filter(pl.col("y").is_not_null())
    X = np.log(sub.select(list(feature_cols)).to_numpy().astype(float))
    y = sub["y"].to_numpy().astype(int)
    ds = sub["dataset"].to_numpy()
    labs = sub["lab_family"].to_numpy()
    uniq_ds = sorted(set(ds.tolist()))
    uniq_labs = sorted(set(labs.tolist()))
    pos_ds = sorted({d for d, yi in zip(ds, y, strict=True) if yi == 1})
    neg_ds = sorted({d for d, yi in zip(ds, y, strict=True) if yi == 0})
    pos_labs = sorted({lb for lb, yi in zip(labs, y, strict=True) if yi == 1})
    neg_labs = sorted({lb for lb, yi in zip(labs, y, strict=True) if yi == 0})

    models: dict[str, Any] = {
        "logistic_l2": lambda: LogisticL2(l2_reg=5.0),
        "cart_depth2": lambda: DecisionTreeCART(max_depth=2, min_samples_leaf=10),
        "cart_depth3": lambda: DecisionTreeCART(max_depth=3, min_samples_leaf=8),
    }

    results: dict[str, Any] = {
        "task": task_name,
        "n_subjects": int(len(y)),
        "n_pos_subjects": int(np.sum(y == 1)),
        "n_neg_subjects": int(np.sum(y == 0)),
        "n_datasets": len(uniq_ds),
        "pos_datasets": pos_ds,
        "neg_datasets": neg_ds,
        "n_labs": len(uniq_labs),
        "pos_labs": pos_labs,
        "neg_labs": neg_labs,
        "models": {},
    }

    for mname, factory in models.items():
        lodo = _eval_group_cv(factory, X, y, ds, ds)
        lolo = _eval_group_cv(factory, X, y, labs, ds)

        # Repeated (5x) stratified 5-fold subject-level CV (demonstrates lab-identity leakage)
        naive_aucs: list[float] = []
        naive_baccs: list[float] = []
        for rep in range(n_naive_repeats):
            rng = np.random.default_rng(42 + rep)
            folds = np.zeros(len(y), dtype=int)
            for cls in (0, 1):
                cls_idx = np.where(y == cls)[0]
                rng.shuffle(cls_idx)
                for rank, i in enumerate(cls_idx):
                    folds[i] = rank % 5
            naive_probs = np.full(len(y), np.nan, dtype=float)
            for f in range(5):
                tr = folds != f
                te = folds == f
                if len(np.unique(y[tr])) < 2:
                    continue
                w_tr = make_dataset_balanced_weights(y[tr], ds[tr])
                clf = factory().fit(X[tr], y[tr], w_tr)
                naive_probs[te] = clf.predict_proba(X[te])
            if np.all(np.isfinite(naive_probs)):
                naive_aucs.append(roc_auc_score(y, naive_probs))
                naive_baccs.append(balanced_accuracy(y, (naive_probs >= 0.5).astype(int)))

        # Full-data weighted fit for interpretable coefficients & rules
        w_full = make_dataset_balanced_weights(y, ds)
        full_clf = factory().fit(X, y, w_full)
        extra: dict[str, Any] = {}
        if isinstance(full_clf, LogisticL2) and full_clf.coef_ is not None:
            extra["converged"] = full_clf.converged_
            extra["std_coefs_weighted_full_fit"] = {
                c: _finite_round(float(b), 3) for c, b in zip(feature_cols, full_clf.coef_, strict=True)
            }
        elif isinstance(full_clf, DecisionTreeCART) and full_clf.feature_importances_ is not None:
            extra["importances_weighted_full_fit"] = {
                c: _finite_round(float(v), 3) for c, v in zip(feature_cols, full_clf.feature_importances_, strict=True)
            }
            extra["rules_weighted_full_fit"] = full_clf.format_rules(list(feature_cols), exp_thresholds=True)

        results["models"][mname] = {
            "lodo_subj_auc": lodo["subj_auc"],
            "lodo_subj_bacc": lodo["subj_bacc"],
            "lodo_ds_auc": lodo["group_auc"],
            "lodo_ds_auc_p_exact": lodo["group_auc_p_exact"],
            "lodo_ds_bacc": lodo["group_bacc"],
            "lodo_per_ds_mean_prob": lodo["per_group_mean_prob"],
            "lolo_lab_auc": lolo["group_auc"],
            "lolo_lab_auc_p_exact": lolo["group_auc_p_exact"],
            "lolo_subj_auc": lolo["subj_auc"],
            "lolo_complete": lolo["complete"],
            "naive_5fold_subj_auc": _finite_round(float(np.mean(naive_aucs)) if naive_aucs else None, 3),
            "naive_5fold_subj_bacc": _finite_round(float(np.mean(naive_baccs)) if naive_baccs else None, 3),
            **extra,
        }
    return results


def main() -> None:
    h = ihds.load_harmonized()
    pmeta_doc = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    _resources.validate_protocol_metadata(pmeta_doc)
    protocol_df = pl.DataFrame(pmeta_doc["datasets"])

    axis_conf_df = cop_axis_confidence_table(repo_root=REPO)

    all_summary: dict[str, Any] = {
        "provenance": {
            "harmonized_version": h.info.version,
            "harmonized_record_id": h.info.record_id,
            "harmonized_version_doi": h.info.version_doi,
            "protocol_metadata_schema_version": pmeta_doc["schema_version"],
            "protocol_metadata_sha256": _sha256_file(PROTOCOL_PATH),
            "harmonization_map_sha256": _sha256_file(HMAP_PATH),
            "window_mode": "first",
            "note": (
                "Exploratory between-study observational analysis. No individual age filter is applied "
                "(aprigio21, engel25, hagio19 lack individual ages; lions16 spans 17.3-34.1 yr)."
            ),
        },
        "cohorts": {},
    }

    for cohort_label, win_s, hc_only in (
        ("healthy_community_30s", 30.0, True),
        ("all_adults_20s", 20.0, False),
    ):
        subj_df = build_subject_cohort(
            h,
            protocol_df,
            axis_conf_df,
            window_s=win_s,
            healthy_community_only=hc_only,
        )
        ds_tbl = summarize_by_dataset(subj_df)

        print(f"\n{'=' * 100}")
        print(
            f"COHORT: {cohort_label} | window={win_s:.0f}s | n_subjects={subj_df.height} | "
            f"n_datasets={ds_tbl.height} | age_known={int(subj_df['age_years'].is_not_null().sum())}"
        )
        print("=" * 100)
        disp_cols = [
            "dataset",
            "cop_axis_verified",
            "instruction_class",
            "stance_width_category",
            "n_subj",
            "med_age",
            "cop_rms_ap_gm",
            "cop_rms_ml_gm",
            "cop_ml_ap_ratio_gm",
            "cop_ellipse_area_95_gm",
            "cop_mean_vel_2d_gm",
        ]
        print(ds_tbl.select(disp_cols).with_columns(pl.selectors.float().round(3)))

        # Meta-regression contrasts + sensitivities (pre-specified in ihds_balance.protocol.META_CONTRASTS)
        meta_contrasts = list(run_meta_contrasts(ds_tbl).values())

        print("\n--- REML + HKSJ Meta-Regression (with BH-FDR q-values) ---")
        for mc in meta_contrasts:
            print(f"\n* {mc['contrast']} | k={mc['k_total']} ({mc['k_pos']} vs {mc['k_neg']}) | n={mc['n_subjects']}")
            for c, f in mc["features"].items():
                print(
                    f"  {c:20s} | GMR={f['gmr']} [{f['gmr_lo']}, {f['gmr_hi']}] "
                    f"| p_HKSJ={f['p_hksj']} | q_BH={f['q_bh']} | I2={f['i2_res_pct']}%"
                )

        # Classifiers (LODO, LOLO, and repeated naive 5-fold CV)
        y_inst_all = (
            pl.when(pl.col("instruction_class") == "still_as_possible")
            .then(1)
            .when(pl.col("instruction_class").is_in(["explicit_relaxed", "quiet_unspecified"]))
            .then(0)
            .otherwise(None)
        )
        y_stance = (
            pl.when(pl.col("stance_width_category") == "narrow")
            .then(1)
            .when(pl.col("stance_width_category").is_in(["medium_standardized", "shoulder_width"]))
            .then(0)
            .otherwise(None)
        )
        y_foot_ctrl = (
            pl.when(pl.col("foot_placement_class").is_in(["standardized_template", "feet_together"]))
            .then(1)
            .when(pl.col("foot_placement_class").is_in(["shoulder_width_approx", "self_selected"]))
            .then(0)
            .otherwise(None)
        )

        clf_tasks = [
            evaluate_classifiers(subj_df, task_name="stance_narrow_vs_wider", y_expr=y_stance),
            evaluate_classifiers(
                subj_df.filter(pl.col("cop_axis_verified")),
                task_name="stance_narrow_vs_wider_verified_axis",
                y_expr=y_stance,
            ),
            evaluate_classifiers(subj_df, task_name="instruction_still_vs_non_still", y_expr=y_inst_all),
            evaluate_classifiers(subj_df, task_name="foot_control_standardized_vs_unstandardized", y_expr=y_foot_ctrl),
        ]

        print("\n--- Logistic Regression & CART (LODO vs. LOLO vs. Repeated 5-Fold Subject CV) ---")
        for ct in clf_tasks:
            print(
                f"\n* {ct['task']} | n={ct['n_subjects']} ({ct['n_pos_subjects']}+ / {ct['n_neg_subjects']}-) "
                f"| k_ds={ct['n_datasets']} | k_labs={ct['n_labs']}"
            )
            for mname, mres in ct["models"].items():
                print(
                    f"  [{mname:11s}] LODO ds AUC={mres['lodo_ds_auc']} (p={mres['lodo_ds_auc_p_exact']}) "
                    f"| LOLO lab AUC={mres['lolo_lab_auc']} (p={mres['lolo_lab_auc_p_exact']}) "
                    f"| LODO subj AUC={mres['lodo_subj_auc']} | Naive5F(5x) AUC={mres['naive_5fold_subj_auc']}"
                )

        all_summary["cohorts"][cohort_label] = {
            "window_s": win_s,
            "n_subjects": int(subj_df.height),
            "n_age_known": int(subj_df["age_years"].is_not_null().sum()),
            "n_datasets": int(ds_tbl.height),
            "dataset_table": ds_tbl.select(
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
                    "n_subj",
                    "med_age",
                    "n_age_known",
                    *[f"{c}_gm" for c in FEATURE_COLS],
                ]
            ).to_dicts(),
            "meta_regression": meta_contrasts,
            "classifiers": clf_tasks,
        }

    out_path = REPO / "benchmarks" / "results" / "protocol_effects_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSaved strict JSON summary to {out_path}")


if __name__ == "__main__":
    main()
