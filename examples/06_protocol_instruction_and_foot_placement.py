# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "matplotlib>=3.9",
#     "ihds_balance @ https://raw.githubusercontent.com/BMClab/ihds_balance/main/notebook-assets/ihds_balance-0.2.0-py3-none-any.whl",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="06 — Postural Instruction & Foot Placement Effects")

with app.setup:
    import math
    from dataclasses import dataclass

    import marimo as mo
    import numpy as np
    import polars as pl
    from scipy import optimize, stats

    import ihds_balance as ihds


@app.cell(hide_code=True)
def _():
    import matplotlib.pyplot as plt

    return (plt,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 06 — Quiet-Standing Verbal Instruction & Foot Placement Across IHDS Balance

    Two experimental factors can systematically shift postural sway metrics across laboratories:
    1. **Verbal postural instruction** (*"stand as still as possible"* vs. *"stand quietly / relaxed"* vs. *no postural instruction*).
    2. **Foot placement / stance-width control** (*feet together*, *narrow standardized templates* ≤ 10 cm, *medium standardized templates*, *shoulder width*, or *self-selected*).

    This notebook:
    - Presents the structured **26-dataset protocol metadata table** ([catalog/protocol_metadata.json](../catalog/protocol_metadata.json)).
    - Builds strictly comparable **equal-duration (`30 s` healthy/community; `20 s` all-adults) eyes-open, rigid-surface baseline** cohorts via `ihds.compute_windowed_features()` (excluding fatigue, cognitive dual tasks, visual search, moving VR, music, and laser TMT).
    - Quantifies protocol effects via **dataset-level REML + modified HKSJ meta-regression** (treating dataset as the independent clustering unit).
    - Compares **L2-regularized Logistic Regression** and **interpretable shallow CART Decision Trees** under **Leave-One-Dataset-Out (LODO) CV** vs. **naive 5-fold subject CV**, showing both genuine stance-width generalization in mediolateral sway and how naive subject CV inflates apparent instruction separability via laboratory confounding.
    """)
    return


@app.cell
def _():
    # Protocol metadata is bundled in ihds_balance._registry and exposed directly by ihds.list_datasets()
    protocol_df = ihds.list_datasets().with_columns(
        pl.when(pl.col("in_harmonized")).then(pl.lit("harmonized")).otherwise(pl.lit("integrated_only")).alias("stage")
    )

    # Display full 26-dataset protocol table
    protocol_display = protocol_df.select(
        [
            "dataset",
            "stage",
            "instruction_class",
            "foot_placement_class",
            "stance_width_category",
            "arms_position",
            "footwear",
            "foot_heel_distance_cm",
            "foot_angle_deg",
            "visual_target",
            "instruction_summary",
            "foot_placement_summary",
        ]
    )

    # Breakdown of protocol classes across the 17 harmonized datasets
    harm_proto = protocol_df.filter(pl.col("in_harmonized"))
    inst_counts = harm_proto.group_by("instruction_class").len().rename({"len": "n_harmonized_datasets"}).sort("n_harmonized_datasets", descending=True)
    feet_counts = harm_proto.group_by(["foot_placement_class", "stance_width_category"]).len().rename({"len": "n_harmonized_datasets"}).sort("n_harmonized_datasets", descending=True)

    mo.vstack(
        [
            mo.md("## 1. Structured Protocol Metadata (All 26 Included Datasets)"),
            protocol_display,
            mo.md("### Distribution Across the 17 Harmonized Datasets"),
            mo.hstack([inst_counts, feet_counts], justify="start", gap=2),
        ]
    )
    return feet_counts, inst_counts, protocol_df, protocol_display


@app.cell
def _(protocol_df):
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
    EO_RIGID_BASELINE_CONDITIONS: dict[str, tuple[str, ...]] = {
        "aprigio21": ("pre_fatigue",),
        "audiffren16": ("open_rigid",),
        "bargiotas21": ("open_rigid",),
        "boari21": ("med_on_rigid_open",),
        "engel25": ("static_vr_tunnel_eyes_open",),
        "hagio19": ("QSt",),
        "laboissiere16": ("open_rigid",),
        "leeuwis26": ("baseline",),
        "lions16": ("free_stable",),
        "mangalam25": ("rigid_none",),
        "santos16": ("open_rigid",),
        "santos17": ("open_rigid",),
        "streepey21": ("WON",),
        "wang20": ("quiet_baseline_Q1",),
    }

    h = ihds.load_harmonized()

    def build_equal_window_cohort(*, window_s: float, healthy_community_only: bool) -> pl.DataFrame:
        rec = h.records.select(
            [
                "record_id",
                "dataset",
                "subject_id",
                "vision",
                "surface",
                "clinical_group",
                "condition_raw",
                "duration_s",
                "has_cop_2d",
                "pool_include",
            ]
        )
        subj = h.subjects.select(["subject_id", "age_years", "sex"])
        base = rec.join(subj, on="subject_id", how="left").filter(
            pl.col("pool_include")
            & (pl.col("vision") == "open")
            & (pl.col("surface") == "rigid")
            & pl.col("has_cop_2d")
            & (pl.col("duration_s") >= window_s - 0.05)
        )
        cond_mask = pl.lit(False)
        for ds_id, conds in EO_RIGID_BASELINE_CONDITIONS.items():
            cond_mask = cond_mask | ((pl.col("dataset") == ds_id) & pl.col("condition_raw").is_in(list(conds)))
        base = base.filter(cond_mask)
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
        ).with_columns((pl.col("cop_rms_ml") / pl.col("cop_rms_ap")).alias("cop_ml_ap_ratio"))

        agg_exprs = [pl.col(c).median().alias(c) for c in FEATURE_COLS]
        agg_exprs.extend(
            [
                pl.col("age_years").first().alias("age_years"),
                pl.col("sex").first().alias("sex"),
                pl.col("clinical_group").first().alias("clinical_group"),
                pl.len().alias("n_trials"),
            ]
        )
        return win.group_by(["dataset", "subject_id"]).agg(agg_exprs).sort(["dataset", "subject_id"]).join(protocol_df, on="dataset", how="left")

    df_hc30 = build_equal_window_cohort(window_s=30.0, healthy_community_only=True)
    df_all20 = build_equal_window_cohort(window_s=20.0, healthy_community_only=False)

    def summarize_datasets(sdf: pl.DataFrame) -> pl.DataFrame:
        return (
            sdf.group_by(["dataset", "instruction_class", "foot_placement_class", "stance_width_category"])
            .agg(
                [
                    pl.len().alias("n_subj"),
                    pl.col("age_years").median().alias("med_age"),
                    *[pl.col(c).log().mean().exp().round(3).alias(c) for c in FEATURE_COLS],
                ]
            )
            .sort(["stance_width_category", "cop_ml_ap_ratio"], descending=[False, True])
        )

    ds_tbl_hc30 = summarize_datasets(df_hc30)
    ds_tbl_all20 = summarize_datasets(df_all20)

    mo.vstack(
        [
            mo.md(
                f"## 2. Equal-Duration Baseline Quiet-Standing Cohorts (EO, Rigid Surface)\n\n"
                f"- **Primary clean cohort (`healthy_community_30s`):** `{df_hc30['dataset'].n_unique()}` datasets, "
                f"`{df_hc30.height}` healthy/community adults, exact `30 s` window.\n"
                f"- **Broad sensitivity cohort (`all_adults_20s`):** `{df_all20['dataset'].n_unique()}` datasets, "
                f"`{df_all20.height}` adults (including elderly fallers/nonfallers and PD cohorts), exact `20 s` window."
            ),
            mo.md("### Dataset Geometric Means — Healthy & Community Adults (`30 s` window)"),
            ds_tbl_hc30,
        ]
    )
    return FEATURE_COLS, FEATURE_UNITS, df_all20, df_hc30, ds_tbl_all20, ds_tbl_hc30, h


@app.cell
def _(df_hc30, plt):
    # Figure 1: Stance-width biomechanical signature (ML vs AP RMS and ML/AP ratio across 11 datasets)
    _order_rank = {"narrow": 0, "medium_standardized": 1, "shoulder_width": 2, "self_selected": 3}
    _palette = {
        "narrow": "#D95F02",
        "medium_standardized": "#1B9E77",
        "shoulder_width": "#7570B3",
        "self_selected": "#E7298A",
    }

    _rows = []
    for (_ds,), _part in df_hc30.partition_by("dataset", as_dict=True).items():
        _sw = str(_part["stance_width_category"][0])
        _inst = str(_part["instruction_class"][0])
        _n = _part.height
        _rec = {"dataset": str(_ds), "stance_width": _sw, "instruction": _inst, "n": _n, "rank": _order_rank.get(_sw, 9)}
        for _col in ("cop_rms_ml", "cop_rms_ap", "cop_ml_ap_ratio"):
            _lv = np.log(_part[_col].to_numpy().astype(np.float64))
            _m = float(np.mean(_lv))
            _se = float(np.std(_lv, ddof=1) / math.sqrt(max(1, _n)))
            _t = float(stats.t.ppf(0.975, max(1, _n - 1)))
            _rec[f"{_col}_gm"] = math.exp(_m)
            _rec[f"{_col}_lo"] = math.exp(_m - _t * _se)
            _rec[f"{_col}_hi"] = math.exp(_m + _t * _se)
        _rows.append(_rec)

    _rows.sort(key=lambda r: (r["rank"], -r["cop_ml_ap_ratio_gm"]))
    _y = np.arange(len(_rows))
    _labels = [f"{r['dataset']} (n={r['n']})" for r in _rows]

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)

    # Panel A: RMS ML vs RMS AP
    for _i, _r in enumerate(_rows):
        _c = _palette[_r["stance_width"]]
        ax1.errorbar(
            _r["cop_rms_ml_gm"],
            _i - 0.14,
            xerr=[[_r["cop_rms_ml_gm"] - _r["cop_rms_ml_lo"]], [_r["cop_rms_ml_hi"] - _r["cop_rms_ml_gm"]]],
            fmt="o",
            color=_c,
            capsize=3,
            markersize=6.5,
            label="COP RMS ML" if _i == 0 else None,
        )
        ax1.errorbar(
            _r["cop_rms_ap_gm"],
            _i + 0.14,
            xerr=[[_r["cop_rms_ap_gm"] - _r["cop_rms_ap_lo"]], [_r["cop_rms_ap_hi"] - _r["cop_rms_ap_gm"]]],
            fmt="s",
            color="#444444",
            mfc="white",
            capsize=3,
            markersize=6.0,
            label="COP RMS AP" if _i == 0 else None,
        )
    ax1.set_yticks(_y)
    ax1.set_yticklabels(_labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Geometric mean COP RMS (mm, 95% CI)")
    ax1.set_title("A. Mediolateral (filled) vs. Anteroposterior (open) Sway")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Panel B: ML / AP Ratio colored by stance width
    _seen_leg: set[str] = set()
    for _i, _r in enumerate(_rows):
        _sw = _r["stance_width"]
        _c = _palette[_sw]
        _leg = _sw.replace("_", " ") if _sw not in _seen_leg else None
        _seen_leg.add(_sw)
        ax2.errorbar(
            _r["cop_ml_ap_ratio_gm"],
            _i,
            xerr=[[_r["cop_ml_ap_ratio_gm"] - _r["cop_ml_ap_ratio_lo"]], [_r["cop_ml_ap_ratio_hi"] - _r["cop_ml_ap_ratio_gm"]]],
            fmt="o",
            color=_c,
            capsize=3,
            markersize=7,
            label=_leg,
        )
        if _r["instruction"] == "no_postural_instruction":
            ax2.annotate("no postural instruction", (_r["cop_ml_ap_ratio_hi"] + 0.04, _i), va="center", fontsize=8, color=_c, style="italic")
    ax2.axvline(1.0, color="#888888", linestyle="--", linewidth=1.0, alpha=0.8)
    ax2.set_xlabel("Geometric mean ML / AP RMS ratio (95% CI)")
    ax2.set_title("B. ML / AP Sway Ratio by Stance-Width Category")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.legend(title="Stance width", loc="lower right", frameon=True, fontsize=8.5, title_fontsize=8.5)

    fig1.suptitle("Healthy & Community Adults — Exact 30 s Eyes-Open Rigid Baseline (k = 11, n = 438)", fontsize=11.5, fontweight="bold")
    fig1.tight_layout()
    fig1
    return (fig1,)


@app.cell
def _(FEATURE_COLS, df_all20, df_hc30, plt):
    def reml_meta_regression(y: np.ndarray, vi: np.ndarray, x: np.ndarray) -> dict[str, float]:
        k = len(y)
        X = np.column_stack([np.ones(k), x])
        p = 2

        def neg_reml(tau2: float) -> float:
            w = 1.0 / (vi + tau2)
            XtW = X.T * w
            XtWX = XtW @ X
            sign, logdet = np.linalg.slogdet(XtWX)
            if sign <= 0:
                return 1e12
            beta = np.linalg.solve(XtWX, XtW @ y)
            r = y - X @ beta
            return 0.5 * (float(np.sum(np.log(vi + tau2))) + float(logdet) + float(np.sum(w * r * r)))

        upper = max(10.0, 20.0 * float(np.var(y, ddof=1)))
        tau2 = float(max(0.0, optimize.minimize_scalar(neg_reml, bounds=(0.0, upper), method="bounded").x))
        w = 1.0 / (vi + tau2)
        XtW = X.T * w
        cov = np.linalg.inv(XtW @ X)
        beta = cov @ (XtW @ y)
        r = y - X @ beta
        df_dof = k - p
        q_hksj = max(1.0, float(np.sum(w * r * r)) / float(df_dof))
        se1 = math.sqrt(q_hksj * float(cov[1, 1]))
        b1 = float(beta[1])
        t_val = b1 / se1 if se1 > 0 else float("nan")
        p_val = float(2.0 * stats.t.sf(abs(t_val), df_dof)) if math.isfinite(t_val) else float("nan")
        t_crit = float(stats.t.ppf(0.975, df_dof))
        w_fe = 1.0 / vi
        XtW_fe = X.T * w_fe
        b_fe = np.linalg.solve(XtW_fe @ X, XtW_fe @ y)
        q_fe = float(np.sum(w_fe * (y - X @ b_fe) ** 2))
        i2_res = max(0.0, 100.0 * (q_fe - df_dof) / q_fe) if q_fe > 0 else 0.0
        return {
            "k": k,
            "gmr": math.exp(b1),
            "ci_lo": math.exp(b1 - t_crit * se1),
            "ci_hi": math.exp(b1 + t_crit * se1),
            "p_hksj": p_val,
            "i2_res": i2_res,
        }

    def run_meta_contrast(sdf: pl.DataFrame, *, cohort_label: str, contrast_label: str, group_col: str, pos_vals: set[str], neg_vals: set[str]) -> list[dict]:
        sub = sdf.filter(pl.col(group_col).is_in(sorted(pos_vals | neg_vals)))
        out = []
        for col in FEATURE_COLS:
            ys, vs, xs = [], [], []
            for (_ds,), part in sorted(sub.partition_by("dataset", as_dict=True).items()):
                vals = part[col].to_numpy().astype(np.float64)
                vals = vals[np.isfinite(vals) & (vals > 0.0)]
                if len(vals) < 3:
                    continue
                lv = np.log(vals)
                sd = float(np.std(lv, ddof=1))
                if sd <= 0.0:
                    continue
                ys.append(float(np.mean(lv)))
                vs.append((sd * sd) / float(len(lv)))
                xs.append(1.0 if str(part[group_col][0]) in pos_vals else 0.0)
            mr = reml_meta_regression(np.array(ys), np.array(vs), np.array(xs))
            out.append(
                {
                    "cohort": cohort_label,
                    "contrast": contrast_label,
                    "feature": col,
                    "k_datasets": int(mr["k"]),
                    "gmr": round(mr["gmr"], 3),
                    "ci95_low": round(mr["ci_lo"], 3),
                    "ci95_high": round(mr["ci_hi"], 3),
                    "p_hksj": round(mr["p_hksj"], 4),
                    "i2_residual_pct": round(mr["i2_res"], 1),
                }
            )
        return out

    meta_rows = (
        run_meta_contrast(
            df_hc30,
            cohort_label="healthy_community_30s",
            contrast_label="Stance: narrow vs. wider",
            group_col="stance_width_category",
            pos_vals={"narrow"},
            neg_vals={"medium_standardized", "shoulder_width"},
        )
        + run_meta_contrast(
            df_hc30,
            cohort_label="healthy_community_30s",
            contrast_label="Instruction: still vs. relaxed",
            group_col="instruction_class",
            pos_vals={"still_as_possible"},
            neg_vals={"relaxed_quiet"},
        )
        + run_meta_contrast(
            df_all20,
            cohort_label="all_adults_20s",
            contrast_label="Instruction: still vs. relaxed",
            group_col="instruction_class",
            pos_vals={"still_as_possible"},
            neg_vals={"relaxed_quiet"},
        )
    )
    meta_df = pl.DataFrame(meta_rows)

    # Figure 2: Forest plot of REML + HKSJ Geometric Mean Ratios (healthy_community_30s)
    fig2, (ax_sw, ax_in) = plt.subplots(1, 2, figsize=(12.2, 4.4), sharey=True)
    for _ax, _cname, _title in (
        (ax_sw, "Stance: narrow vs. wider", "A. Stance Width: Narrow (≤10 cm) / Wider (k = 10)"),
        (ax_in, "Instruction: still vs. relaxed", "B. Instruction: Still / Relaxed (k = 8)"),
    ):
        _sub_m = meta_df.filter((pl.col("cohort") == "healthy_community_30s") & (pl.col("contrast") == _cname))
        _ypos = np.arange(_sub_m.height)
        for _i, _r in enumerate(_sub_m.iter_rows(named=True)):
            _sig = _r["p_hksj"] < 0.05
            _col_c = "#C62828" if _sig else "#37474F"
            _ax.errorbar(
                _r["gmr"],
                _i,
                xerr=[[_r["gmr"] - _r["ci95_low"]], [_r["ci95_high"] - _r["gmr"]]],
                fmt="o",
                color=_col_c,
                capsize=3.5,
                markersize=7 if _sig else 6,
                linewidth=1.8 if _sig else 1.2,
            )
            _ax.text(_r["ci95_high"] * 1.04, _i, f"p={_r['p_hksj']:.3f}", va="center", fontsize=8.5, color=_col_c, fontweight="bold" if _sig else "normal")
        _ax.axvline(1.0, color="#666666", linestyle="--", linewidth=1.0)
        _ax.set_xscale("log")
        _ax.set_xlim(0.28, 4.3)
        _ax.set_yticks(_ypos)
        _ax.set_yticklabels(_sub_m["feature"].to_list(), fontsize=9)
        _ax.invert_yaxis()
        _ax.set_xlabel("Geometric Mean Ratio (95% HKSJ CI, log scale)")
        _ax.set_title(_title, fontsize=10)
        _ax.grid(axis="x", linestyle=":", alpha=0.5)

    fig2.suptitle("Dataset-Level REML + HKSJ Meta-Regression — Healthy & Community Adults (30 s)", fontsize=11.5, fontweight="bold")
    fig2.tight_layout()

    mo.vstack(
        [
            mo.md("## 3. Dataset-Level REML + HKSJ Meta-Regression"),
            meta_df,
            fig2,
        ]
    )
    return fig2, meta_df, reml_meta_regression


@app.cell
def _(FEATURE_COLS, FEATURE_UNITS, df_all20, df_hc30, plt):
    def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
        y = np.asarray(y_true, dtype=int)
        s = np.asarray(y_score, dtype=float)
        pos = y == 1
        n1, n0 = int(np.sum(pos)), int(np.sum(~pos))
        if n1 == 0 or n0 == 0:
            return float("nan")
        ranks = stats.rankdata(s)
        return (float(np.sum(ranks[pos])) - n1 * (n1 + 1) / 2.0) / (n1 * n0)

    def balanced_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y = np.asarray(y_true, dtype=int)
        p = np.asarray(y_pred, dtype=int)
        return 0.5 * (float(np.mean(p[y == 1] == 1)) + float(np.mean(p[y == 0] == 0)))

    def make_weights(y: np.ndarray, ds: np.ndarray) -> np.ndarray:
        w = np.ones(len(y), dtype=np.float64)
        for d in np.unique(ds):
            m = ds == d
            w[m] = 1.0 / float(np.sum(m))
        for cls in (0, 1):
            m = y == cls
            tot = float(np.sum(w[m]))
            if tot > 0:
                w[m] *= 0.5 / tot
        return w * len(y)

    class LogisticL2:
        def __init__(self, l2_reg: float = 5.0) -> None:
            self.l2_reg = l2_reg

        def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> "LogisticL2":
            w = w / float(np.sum(w))
            self.mu_ = np.mean(X, axis=0)
            sd = np.std(X, axis=0, ddof=0)
            self.sd_ = np.where(sd > 1e-12, sd, 1.0)
            Z = (X - self.mu_) / self.sd_
            lam = self.l2_reg / max(1.0, float(len(y)))

            def lg(params: np.ndarray) -> tuple[float, np.ndarray]:
                b, beta = params[0], params[1:]
                eta = np.clip(b + Z @ beta, -30.0, 30.0)
                p = 1.0 / (1.0 + np.exp(-eta))
                ll = -np.sum(w * (y * np.log(np.clip(p, 1e-15, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-15, 1.0))))
                diff = w * (p - y)
                return float(ll + 0.5 * lam * np.dot(beta, beta)), np.concatenate([[float(np.sum(diff))], Z.T @ diff + lam * beta])

            res = optimize.minimize(lg, np.zeros(Z.shape[1] + 1), jac=True, method="L-BFGS-B")
            self.b_, self.beta_ = float(res.x[0]), res.x[1:].copy()
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            Z = (X - self.mu_) / self.sd_
            return 1.0 / (1.0 + np.exp(-np.clip(self.b_ + Z @ self.beta_, -30.0, 30.0)))

    @dataclass
    class _Node:
        p1: float
        n: int
        pos: int
        j: int | None = None
        thr: float | None = None
        left: "_Node | None" = None
        right: "_Node | None" = None

    class ShallowCART:
        def __init__(self, max_depth: int = 2, min_leaf: int = 8) -> None:
            self.max_depth = max_depth
            self.min_leaf = min_leaf

        def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> "ShallowCART":
            imp = np.zeros(X.shape[1], dtype=np.float64)

            def gini(wt: float, wp: float) -> float:
                p = wp / wt if wt > 0 else 0.5
                return 2.0 * p * (1.0 - p)

            def build(idx: np.ndarray, depth: int) -> _Node:
                wy, yy = w[idx], y[idx]
                wt, wp = float(np.sum(wy)), float(np.sum(wy[yy == 1]))
                p1 = wp / wt if wt > 0 else 0.5
                node = _Node(p1=p1, n=len(idx), pos=int(np.sum(yy == 1)))
                if depth >= self.max_depth or len(idx) < 2 * self.min_leaf or p1 <= 1e-9 or p1 >= 1.0 - 1e-9:
                    return node
                pg = gini(wt, wp)
                best = (1e-12, None, None, None)
                for j in range(X.shape[1]):
                    vals = X[idx, j]
                    ord_i = np.argsort(vals)
                    sv, sw, sy = vals[ord_i], wy[ord_i], yy[ord_i]
                    cw, cp = np.cumsum(sw), np.cumsum(sw * sy)
                    for k in range(self.min_leaf - 1, len(idx) - self.min_leaf):
                        if sv[k] == sv[k + 1]:
                            continue
                        wl, pl = float(cw[k]), float(cp[k])
                        gain = wt * pg - (wl * gini(wl, pl) + (wt - wl) * gini(wt - wl, wp - pl))
                        if gain > best[0]:
                            thr = 0.5 * (float(sv[k]) + float(sv[k + 1]))
                            best = (gain, j, thr, vals <= thr)
                if best[1] is None:
                    return node
                imp[best[1]] += best[0]
                node.j, node.thr = best[1], best[2]
                node.left = build(idx[best[3]], depth + 1)
                node.right = build(idx[~best[3]], depth + 1)
                return node

            self.root_ = build(np.arange(len(y)), 0)
            s_imp = float(np.sum(imp))
            self.importances_ = imp / s_imp if s_imp > 0 else imp
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            out = np.empty(len(X), dtype=np.float64)
            for i in range(len(X)):
                nd = self.root_
                while nd.j is not None and nd.thr is not None and nd.left is not None and nd.right is not None:
                    nd = nd.left if X[i, nd.j] <= nd.thr else nd.right
                out[i] = nd.p1
            return out

        def format_rules(self, names: tuple[str, ...]) -> str:
            lines: list[str] = []

            def walk(nd: _Node, ind: str) -> None:
                if nd.j is None or nd.thr is None or nd.left is None or nd.right is None:
                    lines.append(f"{ind}-> P(class=1)={nd.p1:.2f} (n={nd.n}, pos={nd.pos})")
                    return
                fn = names[nd.j]
                unit = FEATURE_UNITS[fn]
                lines.append(f"{ind}if {fn} <= {math.exp(nd.thr):.3g} {unit}:")
                walk(nd.left, ind + "  ")
                lines.append(f"{ind}else ({fn} > {math.exp(nd.thr):.3g} {unit}):")
                walk(nd.right, ind + "  ")

            walk(self.root_, "")
            return "\n".join(lines)

    def eval_task(sdf: pl.DataFrame, *, cohort: str, task: str, y_expr: pl.Expr) -> tuple[list[dict], str]:
        sub = sdf.with_columns(y_expr.alias("_y")).filter(pl.col("_y").is_not_null())
        for c in FEATURE_COLS:
            sub = sub.filter(pl.col(c).is_not_null() & pl.col(c).is_finite() & (pl.col(c) > 0.0))
        X = np.column_stack([np.log(sub[c].to_numpy().astype(np.float64)) for c in FEATURE_COLS])
        y = sub["_y"].to_numpy().astype(int)
        ds = sub["dataset"].to_numpy()
        uniq = sorted(np.unique(ds).tolist())
        ds_cls = {d: int(y[ds == d][0]) for d in uniq}

        rng = np.random.default_rng(42)
        fids = np.zeros(len(y), dtype=int)
        for cls in (0, 1):
            ci = np.where(y == cls)[0]
            rng.shuffle(ci)
            for k_i, iv in enumerate(ci):
                fids[iv] = k_i % 5

        rows_out = []
        tree_rules = ""
        for mname, factory in (("Logistic L2", lambda: LogisticL2(5.0)), ("CART (depth 2)", lambda: ShallowCART(2, 8))):
            oof_lodo = np.full(len(y), np.nan)
            for hd in uniq:
                tr, te = ds != hd, ds == hd
                if len(np.unique(y[tr])) < 2:
                    continue
                clf = factory().fit(X[tr], y[tr], make_weights(y[tr], ds[tr]))
                oof_lodo[te] = clf.predict_proba(X[te])
            oof_naive = np.full(len(y), np.nan)
            for f_id in range(5):
                tr, te = fids != f_id, fids == f_id
                clf = factory().fit(X[tr], y[tr], make_weights(y[tr], ds[tr]))
                oof_naive[te] = clf.predict_proba(X[te])
            ds_y = np.array([ds_cls[d] for d in uniq], dtype=int)
            ds_p = np.array([float(np.mean(oof_lodo[ds == d])) for d in uniq], dtype=float)
            rows_out.append(
                {
                    "cohort": cohort,
                    "task": task,
                    "model": mname,
                    "k_datasets": len(uniq),
                    "n_subjects": len(y),
                    "lodo_dataset_auc": round(roc_auc_score(ds_y, ds_p), 3),
                    "lodo_subject_auc": round(roc_auc_score(y, oof_lodo), 3),
                    "lodo_subject_bacc": round(balanced_acc(y, (oof_lodo >= 0.5).astype(int)), 3),
                    "naive5fold_subject_auc": round(roc_auc_score(y, oof_naive), 3),
                }
            )
            if mname == "CART (depth 2)":
                full_t = factory().fit(X, y, make_weights(y, ds))
                tree_rules = full_t.format_rules(FEATURE_COLS)
        return rows_out, tree_rules

    _y_inst = pl.when(pl.col("instruction_class") == "still_as_possible").then(1).when(pl.col("instruction_class") == "relaxed_quiet").then(0).otherwise(None)
    _y_sw = pl.when(pl.col("stance_width_category") == "narrow").then(1).when(pl.col("stance_width_category").is_in(["medium_standardized", "shoulder_width"])).then(0).otherwise(None)

    _r1, rules_sw_hc30 = eval_task(df_hc30, cohort="healthy_community_30s", task="Stance width (narrow vs. wider)", y_expr=_y_sw)
    _r2, rules_in_hc30 = eval_task(df_hc30, cohort="healthy_community_30s", task="Instruction (still vs. relaxed)", y_expr=_y_inst)
    _r3, rules_in_all20 = eval_task(df_all20, cohort="all_adults_20s", task="Instruction (still vs. relaxed)", y_expr=_y_inst)
    cv_df = pl.DataFrame(_r1 + _r2 + _r3)

    # Figure 3: LODO CV vs Naive 5-Fold Subject CV (healthy_community_30s)
    _sub_cv = cv_df.filter(pl.col("cohort") == "healthy_community_30s")
    fig3, axes3 = plt.subplots(1, 2, figsize=(11.5, 4.0), sharey=True)
    for _ax, _tname in zip(axes3, ("Stance width (narrow vs. wider)", "Instruction (still vs. relaxed)")):
        _t = _sub_cv.filter(pl.col("task") == _tname)
        _x = np.arange(_t.height)
        _w = 0.25
        _ax.bar(_x - _w, _t["lodo_dataset_auc"].to_numpy(), width=_w, label="LODO Dataset AUC", color="#1B9E77")
        _ax.bar(_x, _t["lodo_subject_auc"].to_numpy(), width=_w, label="LODO Subject AUC", color="#386CB0")
        _ax.bar(_x + _w, _t["naive5fold_subject_auc"].to_numpy(), width=_w, label="Naive 5-Fold Subject AUC", color="#E6AB02")
        _ax.axhline(0.5, color="#666666", linestyle="--", linewidth=1.0)
        _ax.set_xticks(_x)
        _ax.set_xticklabels(_t["model"].to_list(), fontsize=9.5)
        _ax.set_ylim(0.0, 1.0)
        _ax.set_ylabel("ROC-AUC")
        _ax.set_title(_tname, fontsize=10.5)
        _ax.grid(axis="y", linestyle=":", alpha=0.5)
        for _xi, _row in enumerate(_t.iter_rows(named=True)):
            _ax.text(_xi - _w, _row["lodo_dataset_auc"] + 0.02, f"{_row['lodo_dataset_auc']:.2f}", ha="center", fontsize=8)
            _ax.text(_xi, _row["lodo_subject_auc"] + 0.02, f"{_row['lodo_subject_auc']:.2f}", ha="center", fontsize=8)
            _ax.text(_xi + _w, _row["naive5fold_subject_auc"] + 0.02, f"{_row['naive5fold_subject_auc']:.2f}", ha="center", fontsize=8)
    axes3[0].legend(loc="lower right", frameon=True, fontsize=8.5)
    fig3.suptitle("LODO Cross-Validation vs. Naive 5-Fold Subject CV — Healthy & Community Adults (30 s)", fontsize=11.5, fontweight="bold")
    fig3.tight_layout()

    mo.vstack(
        [
            mo.md("## 4. Logistic Regression & CART Decision Trees: LODO CV vs. Naive 5-Fold CV"),
            cv_df,
            fig3,
            mo.md(
                f"### Interpretable Depth-2 CART Split Rules (`healthy_community_30s`)\n\n"
                f"**Stance width (`narrow = 1` vs. `wider = 0`):**\n```text\n{rules_sw_hc30}\n```\n\n"
                f"**Instruction (`still_as_possible = 1` vs. `relaxed_quiet = 0` — note ML/AP stance proxy):**\n```text\n{rules_in_hc30}\n```"
            ),
        ]
    )
    return cv_df, fig3, rules_in_all20, rules_in_hc30, rules_sw_hc30


@app.cell(hide_code=True)
def _(df_all20):
    mo.md(
        "## 5. Attribution ('Cite Both')\n\n"
        + ihds.cite(df_all20)
    )
    return


if __name__ == "__main__":
    app.run()
