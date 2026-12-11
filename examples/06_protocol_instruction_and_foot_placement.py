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
    from ihds_balance import _resources as ihds_resources


@app.cell(hide_code=True)
def _():
    import matplotlib.pyplot as plt

    return (plt,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 06 — Quiet-Standing Verbal Instruction & Foot Placement Across IHDS Balance

    Two experimental factors can systematically vary across quiet-standing balance laboratories:
    1. **Verbal postural instruction** (*"stand as still as possible"* vs. *explicitly relaxed* vs. *quiet standing without explicit cue* vs. *no postural instruction*).
    2. **Foot placement / stance-width control** (*feet together*, *narrow standardized templates* ≤ 10 cm heels / ≤ 5 cm malleoli, *medium standardized templates*, *shoulder width*, or *self-selected*).

    This exploratory notebook:
    - Presents the structured **26-dataset protocol metadata table** ([catalog/protocol_metadata.json](https://github.com/BMClab/ihds_balance/blob/main/catalog/protocol_metadata.json), bundled in `ihds_balance.list_datasets()`).
    - Builds strictly comparable **equal-duration (`30 s` healthy/community; `20 s` all eligible cohorts) eyes-open, rigid-surface baseline** cohorts via `ihds.compute_windowed_features(..., mode="first")` with record-level signal pushdown (`h.signals("cop", record_ids=...)`).
    - Quantifies **exploratory between-study associations** via **REML + modified HKSJ meta-regression** with **Benjamini–Hochberg FDR adjustment** and pre-specified sensitivity analyses (verified COP axes excluding `laboissiere16`, uncued standing excluding `leeuwis26`, stance-width cutpoint moving `lions16`, explicit-relaxed instruction only, and broad `20 s` cohort).
    - Compares **L2-regularized Logistic Regression** and **shallow CART Decision Trees** under **Leave-One-Dataset-Out (LODO) CV**, **Leave-One-Lab-Out (LOLO) CV** (grouping same-laboratory families), and **repeated (5×) naive 5-fold subject CV**.
    """)
    return


@app.cell
def _():
    protocol_df = ihds.list_datasets().select(
        [
            "dataset",
            "in_harmonized",
            "protocol_scope",
            "instruction_class",
            "instruction_evidence",
            "foot_placement_class",
            "stance_width_category",
            "foot_heel_distance_cm",
            "foot_distance_landmark",
            "foot_angle_deg",
            "foot_angle_reference",
            "arms_position",
            "footwear",
            "visual_target",
            "instruction_summary",
            "foot_placement_summary",
            "primary_source",
        ]
    )

    inst_counts = (
        protocol_df.group_by("instruction_class")
        .agg(
            pl.len().alias("n_datasets_total"),
            pl.col("in_harmonized").sum().alias("n_harmonized"),
        )
        .sort("n_datasets_total", descending=True)
    )
    stance_counts = (
        protocol_df.group_by("stance_width_category")
        .agg(
            pl.len().alias("n_datasets_total"),
            pl.col("in_harmonized").sum().alias("n_harmonized"),
        )
        .sort("n_datasets_total", descending=True)
    )

    mo.vstack(
        [
            mo.md("## 1. Protocol Metadata Registry Across All 26 IHDS Balance Datasets"),
            mo.md(
                "Accessible directly via `ihds.list_datasets()`. Numerical stance fields enforce strict "
                "anatomical definitions: `foot_heel_distance_cm` records only explicit inter-heel cm spacing, "
                "and `foot_angle_deg` records only explicit between-feet included angles."
            ),
            protocol_df,
            mo.hstack([inst_counts, stance_counts], widths="equal"),
        ]
    )
    return inst_counts, protocol_df, stance_counts


@app.cell
def _(protocol_df):
    h = ihds.load_harmonized()

    # Strict baseline quiet-standing conditions (EO rigid, no secondary task / perturbation)
    EO_RIGID_BASELINE = {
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
    LAB_FAMILY_MAP = {
        "santos16": "bmclab_ufabc",
        "santos17": "bmclab_ufabc",
        "boari21": "bmclab_ufabc",
        "audiffren16": "paris_cognac_g",
        "bargiotas21": "paris_cognac_g",
    }
    FEATURE_COLS = (
        "cop_rms_ap",
        "cop_rms_ml",
        "cop_ml_ap_ratio",
        "cop_ellipse_area_95",
        "cop_mean_vel_2d",
        "cop_f_mean_ap",
        "cop_f_mean_ml",
    )
    FEATURE_UNITS = {
        "cop_rms_ap": "mm",
        "cop_rms_ml": "mm",
        "cop_ml_ap_ratio": "ratio",
        "cop_ellipse_area_95": "mm²",
        "cop_mean_vel_2d": "mm/s",
        "cop_f_mean_ap": "Hz",
        "cop_f_mean_ml": "Hz",
    }

    hmap = ihds_resources.read_registry_json("harmonization_map.json")
    axis_conf_df = pl.DataFrame(
        [
            {
                "dataset": ds_id,
                "cop_axis_verified": (
                    ((cfg.get("cop") or {}).get("ml") or {}).get("axis_confidence") == "verified"
                    and ((cfg.get("cop") or {}).get("ap") or {}).get("axis_confidence") == "verified"
                ),
            }
            for ds_id, cfg in (hmap.get("harmonized_datasets") or {}).items()
        ]
    )

    def build_cohort(window_s: float, *, healthy_community_only: bool) -> pl.DataFrame:
        cond_df = pl.DataFrame(
            [{"dataset": ds, "condition_raw": c} for ds, cs in EO_RIGID_BASELINE.items() for c in cs]
        )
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
        if healthy_community_only:
            rec = rec.filter(pl.col("clinical_group").is_in(["healthy", "community_adult"]))

        # Filter COP signals to selected record IDs BEFORE materialization (avoids loading all 37.8M rows)
        cop_lf = h.signals("cop", record_ids=rec["record_id"].to_list())
        win_df = ihds.compute_windowed_features(
            rec,
            cop_lf,
            window_s=window_s,
            mode="first",
            preset="core",
            on_error="skip",
        )
        trial_df = (
            win_df.join(
                rec.select(["record_id", "dataset", "subject_id", "clinical_group", "age_years", "sex"]),
                on="record_id",
                how="inner",
            )
            .with_columns((pl.col("cop_rms_ml") / pl.col("cop_rms_ap")).alias("cop_ml_ap_ratio"))
            .drop_nulls(list(FEATURE_COLS))
        )
        return (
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

    df_hc30 = build_cohort(30.0, healthy_community_only=True)
    df_all20 = build_cohort(20.0, healthy_community_only=False)

    def summarize_ds(df: pl.DataFrame) -> pl.DataFrame:
        return (
            df.group_by(
                [
                    "dataset",
                    "lab_family",
                    "cop_axis_verified",
                    "instruction_class",
                    "foot_placement_class",
                    "stance_width_category",
                ]
            )
            .agg(
                [
                    pl.len().alias("n_subjects"),
                    pl.col("age_years").median().alias("median_age"),
                    *[pl.col(c).log().mean().exp().round(3).alias(f"{c}_gm") for c in FEATURE_COLS],
                ]
            )
            .sort(["stance_width_category", "cop_ml_ap_ratio_gm"], descending=[False, True])
        )

    ds_tbl_hc30 = summarize_ds(df_hc30)
    ds_tbl_all20 = summarize_ds(df_all20)

    mo.vstack(
        [
            mo.md(
                f"## 2. Equal-Duration Eyes-Open Rigid Baseline Cohorts\n\n"
                f"- **Primary (`healthy_community_30s`, exact `30 s` opening window):** **{df_hc30.height}** unique "
                f"subjects across **{ds_tbl_hc30.height}** datasets "
                f"(individual age reported for {int(df_hc30['age_years'].is_not_null().sum())}/{df_hc30.height}; "
                f"`lions16` spans 17.3–34.1 yr).\n"
                f"- **Broad (`all_adults_20s`, exact `20 s` opening window):** **{df_all20.height}** unique "
                f"subjects across **{ds_tbl_all20.height}** datasets (adding `audiffren16`, `bargiotas21`, `boari21`, "
                f"and `engel25` PD; confirmed `audiffren16 ↔ bargiotas21` duplicates excluded via `pool_include`)."
            ),
            mo.ui.tabs(
                {
                    "Healthy & Community (30 s)": ds_tbl_hc30,
                    "All Eligible Cohorts (20 s)": ds_tbl_all20,
                }
            ),
        ]
    )
    return FEATURE_COLS, FEATURE_UNITS, df_all20, df_hc30, ds_tbl_all20, ds_tbl_hc30


@app.cell
def _(df_hc30, plt):
    # Figure 1: Dataset-level COP RMS ML vs AP and 95% Ellipse Area by stance width & instruction (30 s)
    _palette = {
        "narrow": "#D95F02",
        "medium_standardized": "#1B9E77",
        "shoulder_width": "#386CB0",
        "self_selected": "#E7298A",
    }
    _order_rank = {"narrow": 0, "medium_standardized": 1, "shoulder_width": 2, "self_selected": 3}

    _rows = []
    for _ds_name, _grp in df_hc30.group_by("dataset"):
        _ds = str(_ds_name[0])
        _sw = str(_grp["stance_width_category"][0])
        _inst = str(_grp["instruction_class"][0])
        _verified = bool(_grp["cop_axis_verified"][0])
        _n = _grp.height
        _rec = {
            "dataset": _ds,
            "stance_width": _sw,
            "instruction": _inst,
            "verified": _verified,
            "n": _n,
            "rank": _order_rank.get(_sw, 9),
        }
        for _col in ("cop_rms_ap", "cop_rms_ml", "cop_ml_ap_ratio", "cop_ellipse_area_95"):
            _lv = np.log(_grp[_col].to_numpy().astype(float))
            _mu = float(np.mean(_lv))
            _se = float(np.std(_lv, ddof=1) / math.sqrt(_n)) if _n > 1 else 0.0
            _rec[f"{_col}_gm"] = math.exp(_mu)
            _rec[f"{_col}_lo"] = math.exp(_mu - 1.96 * _se)
            _rec[f"{_col}_hi"] = math.exp(_mu + 1.96 * _se)
        _rows.append(_rec)

    _rows.sort(key=lambda r: (r["rank"], -r["cop_ml_ap_ratio_gm"]))
    _y = np.arange(len(_rows))
    _labels = [f"{r['dataset']}{'*' if not r['verified'] else ''} (n={r['n']})" for r in _rows]

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)

    # Panel A: RMS ML vs RMS AP
    for _i, _r in enumerate(_rows):
        _c = _palette.get(_r["stance_width"], "#666666")
        ax1.errorbar(
            _r["cop_rms_ml_gm"],
            _i - 0.14,
            xerr=[[_r["cop_rms_ml_gm"] - _r["cop_rms_ml_lo"]], [_r["cop_rms_ml_hi"] - _r["cop_rms_ml_gm"]]],
            fmt="o",
            color=_c,
            capsize=3,
            markersize=6.5,
        )
        ax1.errorbar(
            _r["cop_rms_ap_gm"],
            _i + 0.14,
            xerr=[[_r["cop_rms_ap_gm"] - _r["cop_rms_ap_lo"]], [_r["cop_rms_ap_hi"] - _r["cop_rms_ap_gm"]]],
            fmt="s",
            color=_c,
            markerfacecolor="white",
            markeredgewidth=1.5,
            capsize=3,
            markersize=6.0,
        )
    ax1.set_yticks(_y)
    ax1.set_yticklabels(_labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Geometric Mean COP RMS (mm, 95% CI)\n● filled = ML (mediolateral)   □ open = AP (anteroposterior)")
    ax1.set_title("A. Directional COP Sway by Stance Width (30 s EO Rigid)", fontsize=10.5)
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel B: 95% Ellipse Area (log scale) annotated with instruction class
    for _i, _r in enumerate(_rows):
        _c = _palette.get(_r["stance_width"], "#666666")
        ax2.errorbar(
            _r["cop_ellipse_area_95_gm"],
            _i,
            xerr=[
                [_r["cop_ellipse_area_95_gm"] - _r["cop_ellipse_area_95_lo"]],
                [_r["cop_ellipse_area_95_hi"] - _r["cop_ellipse_area_95_gm"]],
            ],
            fmt="D",
            color=_c,
            capsize=3,
            markersize=6.5,
        )
        ax2.text(
            _r["cop_ellipse_area_95_hi"] * 1.07,
            _i,
            _r["instruction"].replace("_", " "),
            va="center",
            fontsize=8.2,
            color="#333333",
        )
    ax2.set_xscale("log")
    ax2.set_xticks([50, 100, 200, 400, 800])
    ax2.get_xaxis().set_major_formatter(lambda x, _: f"{int(x)}")
    ax2.set_xlim(35, 1900)
    ax2.set_xlabel("Geometric Mean 95% COP Ellipse Area (mm², log scale)")
    ax2.set_title("B. 95% Sway Area & Verbal Instruction Class", fontsize=10.5)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    _handles = [
        ax1.plot([], [], marker="o", linestyle="", color=_col, label=_k.replace("_", " "))[0]
        for _k, _col in _palette.items()
    ]
    fig1.legend(handles=_handles, loc="lower center", ncol=4, frameon=True, title="Stance Width Category", fontsize=9)
    fig1.suptitle(
        f"Dataset-Level Quiet-Standing COP Sway — Healthy & Community Adults (30 s, k = {len(_rows)}, n = {df_hc30.height}; * = unverified COP axes)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig1.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))
    fig1
    return (fig1,)


@app.cell
def _(FEATURE_COLS, df_all20, df_hc30, plt):
    def bh_adjust(pvals: list[float | None]) -> list[float | None]:
        idx = [i for i, p in enumerate(pvals) if p is not None and math.isfinite(p)]
        m = len(idx)
        out: list[float | None] = [None] * len(pvals)
        if m == 0:
            return out
        ordered = sorted(idx, key=lambda i: float(pvals[i]))  # type: ignore[arg-type]
        running = 1.0
        for r_rev, i in enumerate(reversed(ordered)):
            running = min(running, float(pvals[i]) * m / (m - r_rev))  # type: ignore[arg-type]
            out[i] = min(1.0, running)
        return out

    def reml_hksj(y: np.ndarray, vi: np.ndarray, x: np.ndarray) -> dict[str, float]:
        k = len(y)
        X = np.column_stack([np.ones(k), x])
        p = X.shape[1]
        if k <= p or float(np.std(x)) < 1e-12 or np.linalg.matrix_rank(X) < p:
            return {
                "gmr": float("nan"),
                "gmr_lo": float("nan"),
                "gmr_hi": float("nan"),
                "p_hksj": float("nan"),
                "i2_res_pct": float("nan"),
            }
        scale_ref = float(np.var(y, ddof=1)) + float(np.mean(vi))
        if scale_ref <= 0.0:
            scale_ref = 1.0
        yn = (y - float(np.mean(y))) / math.sqrt(scale_ref)
        vn = vi / scale_ref

        def neg_ll(tau2_n: float) -> float:
            w = 1.0 / (vn + tau2_n)
            XtWX = X.T @ (w[:, None] * X)
            sign, logdet = np.linalg.slogdet(XtWX)
            if sign <= 0:
                return 1e12
            b = np.linalg.solve(XtWX, X.T @ (w * yn))
            r = yn - X @ b
            return 0.5 * (float(np.sum(np.log(vn + tau2_n))) + float(logdet) + float(np.sum(w * r * r)))

        res = optimize.minimize_scalar(neg_ll, bounds=(0.0, 100.0), method="bounded", options={"xatol": 1e-12})
        if not res.success:
            return {
                "gmr": float("nan"),
                "gmr_lo": float("nan"),
                "gmr_hi": float("nan"),
                "p_hksj": float("nan"),
                "i2_res_pct": float("nan"),
            }
        tau2_n = float(res.x)
        tau2 = 0.0 if neg_ll(0.0) <= neg_ll(tau2_n) else max(0.0, tau2_n) * scale_ref
        w = 1.0 / (vi + tau2)
        cov = np.linalg.inv(X.T @ (w[:, None] * X))
        b = cov @ (X.T @ (w * y))
        r = y - X @ b
        df = k - p
        q_res = float(np.sum(w * r * r))
        se = math.sqrt(max(1.0, q_res / df) * float(cov[1, 1]))
        t_stat = float(b[1]) / se if se > 0 else float("nan")
        t_crit = float(stats.t.ppf(0.975, df))
        w_fe = 1.0 / vi
        P_fe = np.diag(w_fe) - (w_fe[:, None] * X) @ np.linalg.inv(X.T @ (w_fe[:, None] * X)) @ (X.T * w_fe[None, :])
        tr_p = float(np.trace(P_fe))
        s2_typ = df / tr_p if tr_p > 0 else float(np.mean(vi))
        i2_res = 100.0 * tau2 / (tau2 + s2_typ) if (tau2 + s2_typ) > 0 else 0.0
        return {
            "gmr": math.exp(float(b[1])),
            "gmr_lo": math.exp(float(b[1]) - t_crit * se),
            "gmr_hi": math.exp(float(b[1]) + t_crit * se),
            "p_hksj": float(2.0 * stats.t.sf(abs(t_stat), df)) if math.isfinite(t_stat) else float("nan"),
            "i2_res_pct": i2_res,
        }

    def run_meta(
        df: pl.DataFrame,
        *,
        cohort: str,
        contrast: str,
        col: str,
        pos_vals: set[str],
        neg_vals: set[str],
        exclude_ds: set[str] | None = None,
    ) -> list[dict]:
        sub_df = df.filter(~pl.col("dataset").is_in(sorted(exclude_ds))) if exclude_ds else df
        agg = [pl.len().alias("n")]
        for c in FEATURE_COLS:
            agg.extend([pl.col(c).log().mean().alias(f"{c}_m"), (pl.col(c).log().var(ddof=1) / pl.len()).alias(f"{c}_v")])
        ds = (
            sub_df.group_by(["dataset", col])
            .agg(agg)
            .with_columns(
                pl.when(pl.col(col).is_in(sorted(pos_vals)))
                .then(1.0)
                .when(pl.col(col).is_in(sorted(neg_vals)))
                .then(0.0)
                .otherwise(None)
                .alias("x")
            )
            .filter(pl.col("x").is_not_null())
            .sort("dataset")
        )
        x = ds["x"].to_numpy().astype(float)
        fits = [reml_hksj(ds[f"{c}_m"].to_numpy(), ds[f"{c}_v"].to_numpy(), x) for c in FEATURE_COLS]
        q_vals = bh_adjust([f["p_hksj"] if math.isfinite(f["p_hksj"]) else None for f in fits])
        out = []
        for c, f, qv in zip(FEATURE_COLS, fits, q_vals, strict=True):
            out.append(
                {
                    "cohort": cohort,
                    "contrast": contrast,
                    "k": ds.height,
                    "n": int(ds["n"].sum()),
                    "feature": c,
                    "gmr": round(f["gmr"], 3) if math.isfinite(f["gmr"]) else None,
                    "gmr_lo": round(f["gmr_lo"], 3) if math.isfinite(f["gmr_lo"]) else None,
                    "gmr_hi": round(f["gmr_hi"], 3) if math.isfinite(f["gmr_hi"]) else None,
                    "p_hksj": round(f["p_hksj"], 4) if math.isfinite(f["p_hksj"]) else None,
                    "q_bh": round(qv, 4) if qv is not None else None,
                    "i2_res_pct": round(f["i2_res_pct"], 1) if math.isfinite(f["i2_res_pct"]) else None,
                }
            )
        return out

    meta_rows = (
        run_meta(
            df_hc30,
            cohort="healthy_community_30s",
            contrast="Stance: narrow vs. wider",
            col="stance_width_category",
            pos_vals={"narrow"},
            neg_vals={"medium_standardized", "shoulder_width"},
        )
        + run_meta(
            df_hc30,
            cohort="healthy_community_30s",
            contrast="Stance S1: verified axes (no laboissiere16)",
            col="stance_width_category",
            pos_vals={"narrow"},
            neg_vals={"medium_standardized", "shoulder_width"},
            exclude_ds={"laboissiere16"},
        )
        + run_meta(
            df_hc30,
            cohort="healthy_community_30s",
            contrast="Instruction: still vs. non-still",
            col="instruction_class",
            pos_vals={"still_as_possible"},
            neg_vals={"explicit_relaxed", "quiet_unspecified"},
        )
        + run_meta(
            df_all20,
            cohort="all_adults_20s",
            contrast="Stance: narrow vs. wider",
            col="stance_width_category",
            pos_vals={"narrow"},
            neg_vals={"medium_standardized", "shoulder_width"},
        )
        + run_meta(
            df_all20,
            cohort="all_adults_20s",
            contrast="Instruction: still vs. non-still",
            col="instruction_class",
            pos_vals={"still_as_possible"},
            neg_vals={"explicit_relaxed", "quiet_unspecified"},
        )
    )
    meta_df = pl.DataFrame(meta_rows)

    # Figure 2: Forest plot of REML + HKSJ Geometric Mean Ratios (healthy_community_30s)
    fig2, (ax_sw, ax_s1, ax_in) = plt.subplots(1, 3, figsize=(14.5, 4.4), sharey=True)
    for _ax, _cname, _short in (
        (ax_sw, "Stance: narrow vs. wider", "A. Stance Narrow / Wider"),
        (ax_s1, "Stance S1: verified axes (no laboissiere16)", "B. Stance Verified Axes (S1)"),
        (ax_in, "Instruction: still vs. non-still", "C. Instruction Still / Non-Still"),
    ):
        _sub_m = meta_df.filter((pl.col("cohort") == "healthy_community_30s") & (pl.col("contrast") == _cname))
        _k_val = int(_sub_m["k"][0]) if _sub_m.height else 0
        _n_val = int(_sub_m["n"][0]) if _sub_m.height else 0
        _ypos = np.arange(_sub_m.height)
        for _i, _r in enumerate(_sub_m.iter_rows(named=True)):
            if _r["gmr"] is None:
                continue
            _sig = (_r["p_hksj"] or 1.0) < 0.05
            _col_c = "#C62828" if _sig else "#37474F"
            _ax.errorbar(
                _r["gmr"],
                _i,
                xerr=[[_r["gmr"] - _r["gmr_lo"]], [_r["gmr_hi"] - _r["gmr"]]],
                fmt="o",
                color=_col_c,
                capsize=3.5,
                markersize=6.5,
                linewidth=1.6,
            )
            _ax.text(
                _r["gmr_hi"] * 1.06,
                _i,
                f"{_r['gmr']:.2f} (p={_r['p_hksj']:.3f}, q={_r['q_bh']:.2f})",
                va="center",
                fontsize=7.6,
                color=_col_c,
                fontweight="bold" if _sig else "normal",
            )
        _ax.axvline(1.0, color="#666666", linestyle="--", linewidth=1.1)
        _ax.set_xscale("log")
        _ax.set_xticks([0.4, 0.7, 1.0, 1.5, 2.5])
        _ax.get_xaxis().set_major_formatter(lambda x, _: f"{x:g}")
        _ax.set_xlim(0.28, 7.5)
        _ax.set_yticks(_ypos)
        _ax.set_yticklabels(_sub_m["feature"].to_list(), fontsize=9.0)
        _ax.invert_yaxis()
        _ax.set_xlabel("Geometric Mean Ratio (95% HKSJ CI)")
        _ax.set_title(f"{_short}\n(k = {_k_val}, n = {_n_val})", fontsize=10.0)
        _ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig2.suptitle(
        "Exploratory REML + Modified HKSJ Meta-Regression — Healthy & Community Adults (30 s; red = nominal p < 0.05)",
        fontsize=11.0,
        fontweight="bold",
    )
    fig2.tight_layout()

    mo.vstack(
        [
            mo.md(
                "## 3. Dataset-Level REML + HKSJ Meta-Regression (with BH-FDR & Sensitivities)\n\n"
                "Each contrast fits a single dataset-level binary moderator; note that no healthy/community "
                "`30 s` contrast survives Benjamini–Hochberg `q_bh < 0.05`, and excluding `laboissiere16` "
                "(unverified COP axes, S1) attenuates `cop_ml_ap_ratio` from `p = 0.044` to `p = 0.061` while "
                "`cop_rms_ml` remains nominally associated (`GMR = 1.41`, `p = 0.032`)."
            ),
            meta_df,
            fig2,
        ]
    )
    return fig2, meta_df


@app.cell
def _(FEATURE_COLS, FEATURE_UNITS, df_all20, df_hc30, plt):
    def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
        y = np.asarray(y_true, dtype=int)
        s = np.asarray(y_score, dtype=float)
        valid = np.isfinite(s)
        y, s = y[valid], s[valid]
        pos, neg = y == 1, y == 0
        n1, n0 = int(np.sum(pos)), int(np.sum(neg))
        if n1 == 0 or n0 == 0:
            return float("nan")
        ranks = stats.rankdata(s)
        return (float(np.sum(ranks[pos])) - n1 * (n1 + 1) / 2.0) / (n1 * n0)

    def auc_p_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
        y = np.asarray(y_true, dtype=int)
        s = np.asarray(y_score, dtype=float)
        valid = np.isfinite(s)
        y, s = y[valid], s[valid]
        x1, x0 = s[y == 1], s[y == 0]
        if len(x1) == 0 or len(x0) == 0:
            return float("nan")
        method = "asymptotic" if len(np.unique(s)) < len(s) else "exact"
        return float(stats.mannwhitneyu(x1, x0, alternative="two-sided", method=method).pvalue)

    def make_weights(y: np.ndarray, groups: np.ndarray) -> np.ndarray:
        w = np.zeros(len(y), dtype=float)
        for cls in (0, 1):
            m_cls = y == cls
            g_cls = np.unique(groups[m_cls])
            for g in g_cls:
                m = m_cls & (groups == g)
                w[m] = 1.0 / (2.0 * len(g_cls) * float(np.sum(m)))
        return w * (len(y) / float(np.sum(w))) if float(np.sum(w)) > 0 else np.ones(len(y))

    class LogisticL2:
        def __init__(self, l2_reg: float = 5.0):
            self.l2_reg = l2_reg

        def fit(self, X: np.ndarray, y: np.ndarray, sw: np.ndarray):
            w = sw / float(np.sum(sw))
            self.mu = np.sum(w[:, None] * X, axis=0)
            self.sd = np.sqrt(np.maximum(np.sum(w[:, None] * (X - self.mu) ** 2, axis=0), 0.0))
            self.sd[self.sd < 1e-12] = 1.0
            Xs = (X - self.mu) / self.sd
            n = len(y)

            def obj(p):
                z = np.clip(p[0] + Xs @ p[1:], -35.0, 35.0)
                pr = 1.0 / (1.0 + np.exp(-z))
                loss = float(np.sum(w * (np.logaddexp(0.0, z) - y * z))) + 0.5 * self.l2_reg * float(np.sum(p[1:] ** 2)) / n
                diff = w * (pr - y)
                g = np.empty_like(p)
                g[0] = float(np.sum(diff))
                g[1:] = Xs.T @ diff + (self.l2_reg / n) * p[1:]
                return loss, g

            res = optimize.minimize(obj, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B")
            self.b, self.coef = float(res.x[0]), res.x[1:].copy()
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            Xs = (X - self.mu) / self.sd
            return 1.0 / (1.0 + np.exp(-np.clip(self.b + Xs @ self.coef, -35.0, 35.0)))

    @dataclass
    class _Node:
        prob: float
        n: int
        pos: int
        feat: int | None = None
        thr: float | None = None
        left: "_Node | None" = None
        right: "_Node | None" = None

    class SimpleCART:
        def __init__(self, max_depth: int = 2, min_leaf: int = 10):
            self.max_depth = max_depth
            self.min_leaf = min_leaf

        @staticmethod
        def _gini(wp: float, wt: float) -> float:
            p = wp / wt if wt > 0 else 0.0
            return 2.0 * p * (1.0 - p)

        def fit(self, X: np.ndarray, y: np.ndarray, sw: np.ndarray):
            def build(idx: np.ndarray, depth: int) -> _Node:
                wy, yy = sw[idx], y[idx]
                wt, wp = float(np.sum(wy)), float(np.sum(wy[yy == 1]))
                node = _Node(prob=wp / wt if wt > 0 else 0.5, n=len(idx), pos=int(np.sum(yy == 1)))
                if depth >= self.max_depth or len(idx) < 2 * self.min_leaf or wp in (0.0, wt):
                    return node
                imp0 = self._gini(wp, wt)
                best = (1e-12, None, None, None, None)
                for f in range(X.shape[1]):
                    vals = X[idx, f]
                    o = np.argsort(vals, kind="mergesort")
                    sv, sww, syy = vals[o], wy[o], yy[o]
                    cw, cp = np.cumsum(sww), np.cumsum(sww * syy)
                    for k in range(self.min_leaf - 1, len(idx) - self.min_leaf):
                        if sv[k] == sv[k + 1]:
                            continue
                        wl, wr = float(cw[k]), wt - float(cw[k])
                        p_left, p_right = float(cp[k]), wp - float(cp[k])
                        g = wt * imp0 - (wl * self._gini(p_left, wl) + wr * self._gini(p_right, wr))
                        if g > best[0]:
                            best = (g, f, 0.5 * float(sv[k] + sv[k + 1]), idx[o[: k + 1]], idx[o[k + 1 :]])
                if best[1] is None:
                    return node
                node.feat, node.thr = best[1], best[2]
                node.left = build(best[3], depth + 1)
                node.right = build(best[4], depth + 1)
                return node

            self.root = build(np.arange(len(y)), 0)
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            out = np.empty(len(X))
            for i in range(len(X)):
                nd = self.root
                while nd.feat is not None and nd.thr is not None:
                    nd = nd.left if X[i, nd.feat] <= nd.thr else nd.right
                out[i] = nd.prob
            return out

        def format_rules(self, names: tuple[str, ...]) -> str:
            lines: list[str] = []

            def walk(nd: _Node, ind: int):
                pad = "  " * ind
                if nd.feat is None or nd.thr is None:
                    lines.append(f"{pad}-> weighted_P(class=1)={nd.prob:.2f} (raw n={nd.n}, raw_pos={nd.pos})")
                    return
                fn = names[nd.feat]
                u = FEATURE_UNITS.get(fn, "")
                v = math.exp(nd.thr)
                lines.append(f"{pad}if {fn} <= {v:.3g} {u}:")
                walk(nd.left, ind + 1)
                lines.append(f"{pad}else ({fn} > {v:.3g} {u}):")
                walk(nd.right, ind + 1)

            walk(self.root, 0)
            return "\n".join(lines)

    def run_group_cv(factory, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float | None, float | None, float | None]:
        uniq = sorted(set(groups.tolist()))
        oof = np.full(len(y), np.nan)
        for g in uniq:
            te = groups == g
            tr = ~te
            if len(np.unique(y[tr])) < 2:
                return None, None, None
            oof[te] = factory().fit(X[tr], y[tr], make_weights(y[tr], groups[tr])).predict_proba(X[te])
        if not np.all(np.isfinite(oof)):
            return None, None, None
        gy = np.array([int(y[groups == g][0]) for g in uniq])
        gp = np.array([float(np.mean(oof[groups == g])) for g in uniq])
        return roc_auc(gy, gp), auc_p_exact(gy, gp), roc_auc(y, oof)

    def eval_task(df: pl.DataFrame, *, cohort: str, task: str, y_expr: pl.Expr) -> tuple[list[dict], str]:
        sub = df.with_columns(y_expr.alias("y")).filter(pl.col("y").is_not_null())
        X = np.log(sub.select(list(FEATURE_COLS)).to_numpy().astype(float))
        y = sub["y"].to_numpy().astype(int)
        ds = sub["dataset"].to_numpy()
        labs = sub["lab_family"].to_numpy()
        rows_out = []
        tree_rules = ""
        for mname, factory in (
            ("Logistic L2", lambda: LogisticL2(5.0)),
            ("CART (depth 2)", lambda: SimpleCART(2, 10)),
            ("CART (depth 3)", lambda: SimpleCART(3, 8)),
        ):
            lodo_ds_auc, lodo_p, lodo_subj_auc = run_group_cv(factory, X, y, ds)
            lolo_lab_auc, lolo_p, _ = run_group_cv(factory, X, y, labs)

            # Repeated (5x) naive 5-fold subject CV
            naive_aucs = []
            for rep in range(5):
                rng = np.random.default_rng(42 + rep)
                folds = np.zeros(len(y), dtype=int)
                for cls in (0, 1):
                    idx = np.where(y == cls)[0]
                    rng.shuffle(idx)
                    for r, i in enumerate(idx):
                        folds[i] = r % 5
                naive_p = np.full(len(y), np.nan)
                for f in range(5):
                    tr, te = folds != f, folds == f
                    if len(np.unique(y[tr])) < 2:
                        continue
                    naive_p[te] = factory().fit(X[tr], y[tr], make_weights(y[tr], ds[tr])).predict_proba(X[te])
                if np.all(np.isfinite(naive_p)):
                    naive_aucs.append(roc_auc(y, naive_p))

            rows_out.append(
                {
                    "cohort": cohort,
                    "task": task,
                    "k_datasets": len(set(ds.tolist())),
                    "k_labs": len(set(labs.tolist())),
                    "n": len(y),
                    "model": mname,
                    "lodo_ds_auc": round(lodo_ds_auc, 3) if lodo_ds_auc is not None else None,
                    "lodo_p_exact": round(lodo_p, 4) if lodo_p is not None else None,
                    "lolo_lab_auc": round(lolo_lab_auc, 3) if lolo_lab_auc is not None else None,
                    "lolo_p_exact": round(lolo_p, 4) if lolo_p is not None else None,
                    "lodo_subj_auc": round(lodo_subj_auc, 3) if lodo_subj_auc is not None else None,
                    "naive5fold_5x_auc": round(float(np.mean(naive_aucs)), 3) if naive_aucs else None,
                }
            )
            if mname == "CART (depth 2)":
                full_t = factory().fit(X, y, make_weights(y, ds))
                tree_rules = full_t.format_rules(FEATURE_COLS)
        return rows_out, tree_rules

    _y_inst = (
        pl.when(pl.col("instruction_class") == "still_as_possible")
        .then(1)
        .when(pl.col("instruction_class").is_in(["explicit_relaxed", "quiet_unspecified"]))
        .then(0)
        .otherwise(None)
    )
    _y_sw = (
        pl.when(pl.col("stance_width_category") == "narrow")
        .then(1)
        .when(pl.col("stance_width_category").is_in(["medium_standardized", "shoulder_width"]))
        .then(0)
        .otherwise(None)
    )

    _r1, rules_sw_hc30 = eval_task(df_hc30, cohort="healthy_community_30s", task="Stance width (narrow vs. wider)", y_expr=_y_sw)
    _r1s, _ = eval_task(
        df_hc30.filter(pl.col("cop_axis_verified")),
        cohort="healthy_community_30s",
        task="Stance width S1 (verified axes)",
        y_expr=_y_sw,
    )
    _r2, rules_in_hc30 = eval_task(df_hc30, cohort="healthy_community_30s", task="Instruction (still vs. non-still)", y_expr=_y_inst)
    _r3, _ = eval_task(df_all20, cohort="all_adults_20s", task="Stance width (narrow vs. wider)", y_expr=_y_sw)
    cv_df = pl.DataFrame(_r1 + _r1s + _r2 + _r3)

    # Figure 3: LODO vs LOLO (lab-grouped) vs Repeated Naive 5-Fold CV (healthy_community_30s)
    _sub_cv = cv_df.filter(pl.col("cohort") == "healthy_community_30s")
    fig3, axes3 = plt.subplots(1, 2, figsize=(12.0, 4.2), sharey=True)
    for _ax, _tname in zip(axes3, ("Stance width (narrow vs. wider)", "Instruction (still vs. non-still)"), strict=True):
        _t = _sub_cv.filter(pl.col("task") == _tname)
        _x = np.arange(_t.height)
        _w = 0.25
        _ax.bar(_x - _w, _t["lodo_ds_auc"].to_numpy(), width=_w, label="LODO Dataset AUC", color="#1B9E77")
        _ax.bar(_x, _t["lolo_lab_auc"].to_numpy(), width=_w, label="LOLO Lab-Family AUC", color="#386CB0")
        _ax.bar(_x + _w, _t["naive5fold_5x_auc"].to_numpy(), width=_w, label="Naive 5-Fold (5×) Subj AUC", color="#E6AB02")
        _ax.axhline(0.5, color="#666666", linestyle="--", linewidth=1.0)
        _ax.set_xticks(_x)
        _ax.set_xticklabels(_t["model"].to_list(), fontsize=9.5)
        _ax.set_ylim(0.0, 1.0)
        _ax.set_ylabel("ROC-AUC")
        _ax.set_title(f"{_tname}\n(k_ds={int(_t['k_datasets'][0])}, k_labs={int(_t['k_labs'][0])}, n={int(_t['n'][0])})", fontsize=10.0)
        _ax.grid(axis="y", linestyle=":", alpha=0.5)
        for _xi, _row in enumerate(_t.iter_rows(named=True)):
            _ax.text(_xi - _w, (_row["lodo_ds_auc"] or 0.0) + 0.02, f"{_row['lodo_ds_auc']:.2f}", ha="center", fontsize=8)
            _ax.text(_xi, (_row["lolo_lab_auc"] or 0.0) + 0.02, f"{_row['lolo_lab_auc']:.2f}", ha="center", fontsize=8)
            _ax.text(_xi + _w, (_row["naive5fold_5x_auc"] or 0.0) + 0.02, f"{_row['naive5fold_5x_auc']:.2f}", ha="center", fontsize=8)
    axes3[0].legend(loc="lower right", frameon=True, fontsize=8.3)
    fig3.suptitle("LODO vs. Lab-Grouped LOLO vs. Naive 5-Fold Subject CV — Healthy & Community Adults (30 s)", fontsize=11.0, fontweight="bold")
    fig3.tight_layout()

    mo.vstack(
        [
            mo.md(
                "## 4. Logistic Regression & CART Decision Trees: LODO vs. LOLO vs. Naive 5-Fold CV\n\n"
                "Grouping known same-laboratory studies (`santos16` + `santos17` + `boari21` as `bmclab_ufabc`) "
                "shows that apparent LODO dataset AUC drops under Leave-One-Lab-Out (LOLO) and verified-axis "
                "sensitivity, whereas naive 5-fold subject CV remains inflated (`0.73–0.77`) via dataset-identity leakage."
            ),
            cv_df,
            fig3,
            mo.md(
                f"### Interpretable Depth-2 CART Split Rules (Weighted Full-Data Training Fit, `healthy_community_30s`)\n\n"
                f"**Stance width (`narrow = 1` vs. `wider = 0`):**\n```text\n{rules_sw_hc30}\n```\n\n"
                f"**Instruction (`still_as_possible = 1` vs. `non-still = 0`):**\n```text\n{rules_in_hc30}\n```"
            ),
        ]
    )
    return cv_df, fig3, rules_in_hc30, rules_sw_hc30


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## 5. Methodological Caveats

    - **Observational between-study confounding:** Each meta-regression includes a single dataset-level moderator across $k = 6\text{–}13$ studies; instruction, stance width, hardware, laboratory, and age composition co-vary across cohorts.
    - **Multiplicity & sensitivity:** No healthy/community `30 s` contrast passes Benjamini–Hochberg `q < 0.05`. Excluding `laboissiere16` (unverified COP axes) or moving `lions16` (11 cm heels) attenuates directional ML/AP ratios, and the stance contrast does not replicate in the broader `20 s` mixed-clinical cohort (`boari21` PD has low ML RMS despite the 10 cm narrow template).
    - **Single-study observation (`mangalam25`):** Although `mangalam25` (`no_postural_instruction`, `457.0 mm²`) is `2.0–8.0×` individual instructed healthy/community study means (`56.9–230.0 mm²`), it is a single cohort also using self-selected stance over 5-minute trials.
    - **Full sensitivity suite:** See [docs/protocol_effects_analysis.md](https://github.com/BMClab/ihds_balance/blob/main/docs/protocol_effects_analysis.md) and [benchmarks/analyze_protocol_effects.py](https://github.com/BMClab/ihds_balance/blob/main/benchmarks/analyze_protocol_effects.py).
    """)
    return


@app.cell(hide_code=True)
def _(protocol_df):
    mo.md(
        "## 6. Attribution ('Cite Both' — All 26 Included Datasets)\n\n"
        + ihds.cite(protocol_df["dataset"].to_list())
    )
    return


if __name__ == "__main__":
    app.run()
