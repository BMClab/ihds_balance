"""Optional ``matplotlib`` visualization helpers for ``ihds_balance`` postural sway analysis.

``matplotlib`` is an optional dependency (``uv sync --extra plot`` or ``pip install ihds_balance[plot]``)
and is imported lazily inside each function so core analysis imports stay lightweight.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import ArrayLike
from scipy import signal, stats

from ihds_balance import confidence, features, query


def _require_matplotlib() -> tuple[Any, Any]:
    try:
        import matplotlib.patches as mpatches
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for ihds_balance.plotting. Install it via "
            "`uv sync --extra plot` or `pip install 'ihds_balance[plot]'`."
        ) from exc
    return plt, mpatches


def plot_stabilogram(
    ml: ArrayLike,
    ap: ArrayLike,
    *,
    ellipse: bool = True,
    ellipse_level: float = 0.95,
    ellipse_method: Literal["chi2", "f_dist", "f_dist_pred"] = "chi2",
    ax: Any | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Plot 2D COP statokinesigram (ML vs. AP, mm) with optional 95% confidence ellipse."""
    plt, mpatches = _require_matplotlib()
    ml_arr = np.asarray(ml, dtype=np.float64)
    ap_arr = np.asarray(ap, dtype=np.float64)
    ml_c = ml_arr - float(np.mean(ml_arr))
    ap_c = ap_arr - float(np.mean(ap_arr))

    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
    else:
        fig = ax.figure

    ax.plot(ml_c, ap_c, color="#2b5c8f", lw=0.7, alpha=0.8, label="COP trajectory")
    ax.axhline(0.0, color="#888888", lw=0.6, ls=":")
    ax.axvline(0.0, color="#888888", lw=0.6, ls=":")

    if ellipse and len(ml_c) >= 3:
        ell = features.confidence_ellipse(ml_c, ap_c, level=ellipse_level, method=ellipse_method, angle_mode="signed_ml")
        ang = ell["angle_deg"] if math.isfinite(ell["angle_deg"]) else 0.0
        patch = mpatches.Ellipse(
            (0.0, 0.0),
            width=2.0 * ell["major"],
            height=2.0 * ell["minor"],
            angle=ang,
            facecolor="none",
            edgecolor="#d95f02",
            lw=1.8,
            label=f"{int(round(ellipse_level * 100))}% ellipse ({ell['area']:.1f} mm²)",
        )
        ax.add_patch(patch)

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("COP ML (mm, +right)")
    ax.set_ylabel("COP AP (mm, +anterior)")
    ax.set_title(title or "COP Stabilogram")
    ax.legend(loc="best", frameon=True, fontsize=8.5)
    ax.grid(True, alpha=0.25)
    return fig, ax


def plot_sway_timeseries_psd(
    ml: ArrayLike | None,
    ap: ArrayLike,
    fs: float,
    *,
    welch_window_s: float = 10.0,
    band: tuple[float, float] = (0.04, 8.0),
    axes: Any | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Plot 2-panel COP time series (left) and log-log Welch PSD (right)."""
    plt, _ = _require_matplotlib()
    ap_arr = np.asarray(ap, dtype=np.float64)
    ap_c = ap_arr - float(np.mean(ap_arr))
    t = np.arange(len(ap_c), dtype=np.float64) / float(fs)
    nperseg = min(len(ap_c), max(8, int(round(welch_window_s * fs))))

    if axes is None:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    else:
        fig = axes[0].figure

    ax_ts, ax_psd = axes[0], axes[1]
    ax_ts.plot(t, ap_c, color="#1b9e77", lw=0.9, label="AP")
    f_ap, p_ap = signal.welch(ap_c, fs=fs, nperseg=nperseg, detrend="constant")
    m_ap = (f_ap >= band[0]) & (f_ap <= band[1]) & (p_ap > 0.0)
    ax_psd.loglog(f_ap[m_ap], p_ap[m_ap], color="#1b9e77", lw=1.3, label="AP")

    if ml is not None:
        ml_arr = np.asarray(ml, dtype=np.float64)
        if ml_arr.shape != ap_arr.shape:
            raise ValueError(f"ml shape {ml_arr.shape} must match ap shape {ap_arr.shape}")
        ml_c = ml_arr - float(np.mean(ml_arr))
        ax_ts.plot(t, ml_c, color="#7570b3", lw=0.9, alpha=0.85, label="ML")
        f_ml, p_ml = signal.welch(ml_c, fs=fs, nperseg=nperseg, detrend="constant")
        m_ml = (f_ml >= band[0]) & (f_ml <= band[1]) & (p_ml > 0.0)
        ax_psd.loglog(f_ml[m_ml], p_ml[m_ml], color="#7570b3", lw=1.3, alpha=0.85, label="ML")

    ax_ts.set_xlabel("Time (s)")
    ax_ts.set_ylabel("COP displacement (mm)")
    ax_ts.set_title("Time Series")
    ax_ts.legend(loc="best", fontsize=8.5)
    ax_ts.grid(True, alpha=0.25)

    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("PSD (mm²/Hz)")
    ax_psd.set_title("Welch Power Spectral Density")
    ax_psd.legend(loc="best", fontsize=8.5)
    ax_psd.grid(True, which="both", alpha=0.25)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, axes


def plot_sway_density(
    ml: ArrayLike,
    ap: ArrayLike,
    fs: float,
    *,
    radius_mm: float = 3.0,
    lpf_hz: float = 2.5,
    filter_mode: Literal["sos_zero_phase", "butter4_filtfilt"] = "sos_zero_phase",
    include_center: bool = True,
    ax: Any | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Plot Baratto et al. (2002) Sway Density Curve with detected stabilization peaks."""
    plt, _ = _require_matplotlib()
    res = features.sway_density_curve(
        ml,
        ap,
        fs,
        radius_mm=radius_mm,
        lpf_hz=lpf_hz,
        filter_mode=filter_mode,
        include_center=include_center,
        return_curve=True,
    )
    curve = res["curve"]
    peaks = res["peaks"]
    t = np.arange(len(curve), dtype=np.float64) / float(fs)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, 3.6))
    else:
        fig = ax.figure

    ax.plot(t, curve, color="#2b5c8f", lw=1.1, label=f"SDC (R={radius_mm:g} mm)")
    if len(peaks) > 0:
        ax.plot(t[peaks], curve[peaks], "o", color="#d95f02", ms=4.5, label=f"Peaks (n={len(peaks)})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Residence time (s)")
    ax.set_title(
        title
        or f"Sway Density Curve — MT={res['mt']:.2f} s, MP={res['mp']:.2f} s, MD={res['md']:.1f} mm"
    )
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, alpha=0.25)
    return fig, ax


def plot_sda(
    ml: ArrayLike | None,
    ap: ArrayLike,
    fs: float,
    *,
    method: Literal["quijoux_log", "yamamoto_linear", "yamamoto_log"] = "quijoux_log",
    fit_mode: Literal["continuous", "chiari_independent"] = "continuous",
    planar_convention: Literal["yamamoto_2d", "collins_4d"] = "yamamoto_2d",
    ax: Any | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Plot Stabilogram Diffusion Analysis curve with method-exact short/long regime overlays."""
    plt, _ = _require_matplotlib()
    if ml is not None:
        res = features.stabilogram_diffusion_2d(
            ml, ap, fs, method=method, fit_mode=fit_mode, planar_convention=planar_convention, return_curve=True
        )
        label_base = "2D Planar MSD"
    else:
        res = features.stabilogram_diffusion(ap, fs, method=method, fit_mode=fit_mode, return_curve=True)
        label_base = "AP MSD"

    lags = res["lags_s"]
    msd = res["msd"]
    pos = msd > 0.0

    if ax is None:
        fig, ax = plt.subplots(figsize=(6.2, 4.4))
    else:
        fig = ax.figure

    is_linear = method == "yamamoto_linear"
    if is_linear:
        ax.plot(lags[pos], msd[pos], color="#2b5c8f", lw=1.6, label=label_base)
    else:
        ax.loglog(lags[pos], msd[pos], color="#2b5c8f", lw=1.6, label=label_base)

    tc = res["tc"]
    msd_c = res["msd_c"]
    if math.isfinite(tc) and math.isfinite(msd_c) and tc > 0.0 and msd_c > 0.0:
        ax.axvline(tc, color="#888888", ls="--", lw=1.0)
        ax.plot([tc], [msd_c], "o", color="#d95f02", ms=6.5, label=f"Critical point ($t_c$={tc:.2f} s)")
        if is_linear and math.isfinite(res["Ds"]) and math.isfinite(res["Dl"]):
            # Exact linear regression lines anchored at their intersection (tc, msd_c) over actual fitted ranges
            slope_factor = 4.0 if (ml is not None and planar_convention == "collins_4d") else 2.0
            t_s = lags[(lags > 0.0) & (lags <= 1.0)]
            t_l = lags[(lags >= 2.0) & (lags <= 10.0)]
            if len(t_s) >= 2:
                ax.plot(t_s, msd_c + slope_factor * res["Ds"] * (t_s - tc), "--", color="#1b9e77", lw=1.2, label=f"Short ($D_s$={res['Ds']:.1f})")
            if len(t_l) >= 2:
                ax.plot(t_l, msd_c + slope_factor * res["Dl"] * (t_l - tc), "--", color="#e7298a", lw=1.2, label=f"Long ($D_l$={res['Dl']:.1f})")
        elif (not is_linear) and math.isfinite(res["Hs"]) and math.isfinite(res["Hl"]):
            lo_bound = 0.125 if method == "yamamoto_log" else 0.0
            hi_bound = 25.0 if method == "yamamoto_log" else float(lags[-1])
            t_s = lags[(lags >= lo_bound) & (lags > 0.0) & (lags <= tc)]
            t_l = lags[(lags >= tc) & (lags <= hi_bound)]
            if len(t_s) >= 2:
                ax.loglog(t_s, msd_c * (t_s / tc) ** (2.0 * res["Hs"]), "--", color="#1b9e77", lw=1.2, label=f"Short ($H_s$={res['Hs']:.2f})")
            if len(t_l) >= 2:
                ax.loglog(t_l, msd_c * (t_l / tc) ** (2.0 * res["Hl"]), "--", color="#e7298a", lw=1.2, label=f"Long ($H_l$={res['Hl']:.2f})")

    ax.set_xlabel("Time lag $\\Delta t$ (s)")
    ax.set_ylabel("Mean square displacement (mm²)")
    ax.set_title(title or f"Stabilogram Diffusion Analysis ({method})")
    ax.legend(loc="best", fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)
    return fig, ax


def _apply_plain_log_ticks(axis: Any) -> None:
    """Format narrow-to-moderate log axes with plain decimal ticks instead of scientific notation."""
    from matplotlib import ticker

    lo, hi = axis.get_view_interval()
    if lo > 0.0 and hi > lo:
        decades = math.log10(hi / lo)
        if decades <= 1.5:
            subs = (1.0, 2.0, 3.0, 5.0)
        elif decades <= 2.5:
            subs = (1.0, 2.0, 5.0)
        else:
            subs = (1.0,)
        axis.set_major_locator(ticker.LogLocator(base=10.0, subs=subs, numticks=12))
        axis.set_minor_locator(ticker.LogLocator(base=10.0, subs=tuple(range(2, 10)), numticks=12))

    def _fmt(val: float, _pos: int) -> str:
        if not math.isfinite(val) or val <= 0.0:
            return ""
        if 0.01 <= val < 10000.0:
            if abs(val - round(val)) <= 1e-9 * max(1.0, abs(val)):
                return f"{int(round(val))}"
            return f"{val:.4g}"
        return f"{val:.1e}"

    axis.set_major_formatter(ticker.FuncFormatter(_fmt))
    axis.set_minor_formatter(ticker.NullFormatter())


def plot_cohort_forest(
    report: confidence.CohortConfidenceReport,
    *,
    ax: Any | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """Forest plot of a ``CohortConfidenceReport`` with exact method label, 95% CI, and dataset-mean PI."""
    plt, _ = _require_matplotlib()
    tbl = report.dataset_table
    k = tbl.height

    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, max(3.5, 0.45 * k + 2.0)))
    else:
        fig = ax.figure

    y_pos = np.arange(k, dtype=np.float64)[::-1]
    labels: list[str] = []
    for idx, row in enumerate(tbl.iter_rows(named=True)):
        y = y_pos[idx]
        m = float(row["mean_analysis_scale"])
        se = float(row["se_analysis_scale"])
        t_crit = float(stats.t.ppf(0.975, max(int(row["n_subjects"]) - 1, 1)))
        lo, hi = m - t_crit * se, m + t_crit * se
        if report.log_scale:
            est, lo, hi = math.exp(m), math.exp(lo), math.exp(hi)
        else:
            est = m
        ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", color="#2b5c8f", ecolor="#2b5c8f", capsize=3, lw=1.2)
        labels.append(f"{row['dataset']} (N={row['n_subjects']}, {row['weight_pct']:.1f}%)")

    y_pool = -1.2
    ax.axhline(-0.5, color="#aaaaaa", ls=":", lw=0.8)
    est_p = report.pooled_estimate
    ci_lo, ci_hi = report.ci95
    method_lbl = "Single-dataset Student-t" if report.n_datasets == 1 else f"{report.tau2_method.upper()}+HKSJ"
    ax.errorbar(
        est_p,
        y_pool,
        xerr=[[est_p - ci_lo], [ci_hi - est_p]],
        fmt="D",
        color="#d95f02",
        ecolor="#d95f02",
        ms=6.5,
        lw=2.2,
        capsize=4,
        label=f"{method_lbl} 95% CI ({report.estimate_kind})",
    )
    if math.isfinite(report.pi95[0]) and math.isfinite(report.pi95[1]):
        pi_lo, pi_hi = report.pi95
        pi_lbl = "95% PI (new dataset mean)" if report.pi95_reliable else "95% PI (new dataset mean; k<5 caution)"
        ax.plot([pi_lo, pi_hi], [y_pool, y_pool], color="#d95f02", lw=1.0, ls="--", label=pi_lbl)

    if report.log_scale:
        ax.set_xscale("log")
        _apply_plain_log_ticks(ax.xaxis)
    ax.set_yticks(list(y_pos) + [y_pool])
    ax.set_yticklabels(labels + [f"Pooled ({report.estimate_kind})"])
    ax.set_xlabel(f"{report.feature_col} ({report.estimate_kind}, log scale)" if report.log_scale else report.feature_col)
    i2_str = f"{report.i2_pct:.1f}%" if math.isfinite(report.i2_pct) else "n/a"
    tau_str = f"{report.tau_over_within_sd:.2f}" if math.isfinite(report.tau_over_within_sd) else "n/a"
    ax.set_title(title or f"{report.feature_col} — k={report.n_datasets}, N={report.n_unique_persons}, I²={i2_str}, τ/σ={tau_str}")
    ax.legend(loc="best", fontsize=8.0)
    ax.grid(True, axis="x", which="both", alpha=0.25)
    fig.tight_layout()
    return fig, ax


def plot_normative_by_age(
    df: pl.DataFrame,
    feature_col: str,
    *,
    age_col: str = "age_years",
    decade_edges: tuple[int, ...] = (10, 20, 30, 40, 50, 60, 70, 80, 90),
    log_scale: bool = True,
    strata: Sequence[str] = ("vision", "surface"),
    allow_mixed_strata: bool = False,
    deduplicate: Literal["raise", "pool_include"] = "raise",
    min_datasets_per_decade: int = 2,
    min_subjects_per_dataset: int = 5,
    max_dominance_pct: float = 75.0,
    ax: Any | None = None,
    title: str | None = None,
) -> tuple[Any, Any, pl.DataFrame]:
    """Plot exploratory age-decade distributions with discrete pooled CIs and approximate individual reference intervals.

    Safeguards:
    - Validates protocol stratum homogeneity (default ``strata=("vision", "surface")``) and
      cross-dataset participant independence upfront (never silently swallowing those errors).
    - Aggregates to one median row per unique participant per decade and uses those exact
      observations for both scatter points and per-decade pooling.
    - Renders **discrete** per-decade intervals (never interpolating across suppressed decades).
    - Computes an approximate model-based 95% individual reference interval
      ``mu +/- t_{k-2} * sqrt(tau^2 + sigma_within^2 + SE^2)`` ONLY when ``k >= 5`` (matching
      ``pi95_reliable`` and guaranteeing the individual interval is strictly wider than the
      pooled-mean CI).
    """
    plt, _ = _require_matplotlib()
    for req in (feature_col, age_col, "dataset"):
        if req not in df.columns:
            raise ValueError(f"plot_normative_by_age requires column {req!r}.")
    if min_datasets_per_decade < 2:
        raise ValueError(f"min_datasets_per_decade must be >= 2 for cross-dataset pooling, got {min_datasets_per_decade}")

    work = df.filter(
        pl.col(feature_col).is_not_null()
        & pl.col(feature_col).is_finite()
        & pl.col(age_col).is_not_null()
        & pl.col(age_col).is_finite()
    )
    if log_scale:
        work = work.filter(pl.col(feature_col) > 0.0)
    if work.height == 0:
        raise ValueError(f"No valid finite observations with age for {feature_col!r}.")

    # Upfront participant independence & protocol-stratum validation (never swallowed!)
    query._require_overlap_resolution(work, "plot_normative_by_age")
    if deduplicate == "pool_include":
        if "pool_include" not in work.columns:
            raise ValueError("deduplicate='pool_include' requires 'pool_include' column.")
        work = work.filter(pl.col("pool_include") == True)  # noqa: E712
    elif deduplicate != "raise":
        raise ValueError(f"Unknown deduplicate policy {deduplicate!r}")

    work = work.with_columns(query.canonical_person_key_expr(work.columns, alias="_person_key"))
    n_null_pk = int(work.filter(pl.col("_person_key").is_null()).height)
    if n_null_pk > 0:
        raise ValueError(
            f"Found {n_null_pk} row(s) with NULL canonical participant key in plot_normative_by_age; "
            "drop or populate missing subject identifiers before plotting."
        )
    shared = work.group_by("_person_key").agg(pl.col("dataset").n_unique().alias("_n_ds")).filter(pl.col("_n_ds") > 1)
    if shared.height > 0:
        raise ValueError(
            f"Found {shared.height} participant(s) present in multiple datasets in plot_normative_by_age. "
            "Deduplicate first via select_cohort(..., deduplicate_overlaps='pool_include') or pass deduplicate='pool_include'."
        )
    if not allow_mixed_strata:
        for s_col in strata:
            if s_col not in work.columns:
                continue
            has_null = int(work.filter(pl.col(s_col).is_null()).height) > 0
            lvls = sorted({str(v) for v in work.select(s_col).drop_nulls().unique().to_series().to_list()})
            if len(lvls) > 1 or (has_null and len(lvls) >= 1):
                shown = lvls + (["<NULL>"] if has_null else [])
                raise ValueError(
                    f"Input DataFrame mixes multiple {s_col!r} levels ({shown}). Filter to one protocol stratum "
                    f"before plotting, or pass allow_mixed_strata=True."
                )

    # Consistent subject-level table used for BOTH scatter and decade binning (subject median age & feature)
    subj = work.group_by(["dataset", "_person_key"]).agg(
        [
            pl.col(feature_col).median().alias(feature_col),
            pl.col(age_col).median().alias(age_col),
        ]
    )

    if ax is None:
        fig, ax = plt.subplots(figsize=(9.2, 4.9))
    else:
        fig = ax.figure

    ds_names = sorted(subj["dataset"].unique().to_list())
    cmap = plt.get_cmap("tab20")
    for i, dsn in enumerate(ds_names):
        sub_d = subj.filter(pl.col("dataset") == dsn)
        ax.scatter(
            sub_d[age_col].to_numpy(),
            sub_d[feature_col].to_numpy(),
            s=14,
            alpha=0.45,
            color=cmap(i % 20),
            label=f"{dsn} (n={sub_d.height})",
        )

    decade_rows: list[dict[str, Any]] = []
    plotted_ci_label = False
    plotted_ri_label = False

    for lo, hi in zip(decade_edges[:-1], decade_edges[1:], strict=True):
        dec_subj = subj.filter((pl.col(age_col) >= float(lo)) & (pl.col(age_col) < float(hi)))
        center = 0.5 * (lo + hi)
        status = "suppressed"
        reason = "insufficient_subjects"
        est_v = ci_l = ci_h = ref_l = ref_h = float("nan")
        k_ds = 0
        n_sub = dec_subj.height
        max_w = float("nan")

        if dec_subj.height >= min_subjects_per_dataset:
            try:
                # Preserve validated canonical person key through downstream assess_cohort_confidence (API-01)
                rep = confidence.assess_cohort_confidence(
                    dec_subj.rename({"_person_key": "person_key"}),
                    feature_col,
                    log_scale=log_scale,
                    min_subjects_per_dataset=min_subjects_per_dataset,
                    allow_mixed_strata=True,  # already validated globally above
                )
                k_ds = rep.n_datasets
                n_sub = rep.n_unique_persons
                max_w = rep.max_dataset_weight_pct
                if k_ds < min_datasets_per_decade:
                    reason = "k<min"
                elif max_w > max_dominance_pct:
                    reason = "dominance>max"
                else:
                    status = "supported"
                    reason = "ok"
                    est_v = rep.pooled_estimate
                    ci_l, ci_h = rep.ci95
                    # Discrete pooled-mean CI marker (never interpolated across gaps!)
                    ax.errorbar(
                        [center],
                        [est_v],
                        yerr=[[est_v - ci_l], [ci_h - est_v]],
                        fmt="s",
                        color="#111111",
                        lw=2.0,
                        ms=6.0,
                        capsize=4,
                        zorder=5,
                        label=None if plotted_ci_label else "Pooled REML+HKSJ mean (95% CI)",
                    )
                    plotted_ci_label = True

                    # Approximate model-based 95% individual reference interval ONLY when k >= 5 (X-2: matches pi95_reliable;
                    # t_{0.975, k-2} explodes at k=3 where df=1 produces 6-decade intervals).
                    if k_ds >= 5 and math.isfinite(rep.tau2_analysis_scale):
                        mu_an = math.log(est_v) if log_scale else est_v
                        tot_sd = math.sqrt(
                            max(rep.tau2_analysis_scale, 0.0)
                            + rep.within_sd_analysis_scale**2
                            + rep.se_analysis_scale**2
                        )
                        t_ref = float(stats.t.ppf(0.975, k_ds - 2))
                        ref_l = math.exp(mu_an - t_ref * tot_sd) if log_scale else (mu_an - t_ref * tot_sd)
                        ref_h = math.exp(mu_an + t_ref * tot_sd) if log_scale else (mu_an + t_ref * tot_sd)
                        ax.vlines(
                            center,
                            ref_l,
                            ref_h,
                            colors="#d95f02",
                            lw=6.0,
                            alpha=0.28,
                            zorder=4,
                            label=None if plotted_ri_label else "Approx. 95% individual RI (k ≥ 5)",
                        )
                        plotted_ri_label = True
            except ValueError as exc:
                if "No datasets have >=" in str(exc) or "No valid finite observations" in str(exc):
                    reason = "insufficient_subjects"
                else:
                    raise

        decade_rows.append(
            {
                "decade": f"{lo}-{hi - 1}",
                "k_datasets": k_ds,
                "n_subjects": n_sub,
                "max_weight_pct": round(max_w, 1) if math.isfinite(max_w) else None,
                "status": status,
                "status_reason": reason,
                "pooled_estimate": round(est_v, 4) if math.isfinite(est_v) else None,
                "ci95_lo": round(ci_l, 4) if math.isfinite(ci_l) else None,
                "ci95_hi": round(ci_h, 4) if math.isfinite(ci_h) else None,
                "approx_indiv_ref95_lo": round(ref_l, 4) if math.isfinite(ref_l) else None,
                "approx_indiv_ref95_hi": round(ref_h, 4) if math.isfinite(ref_h) else None,
            }
        )

    if log_scale:
        ax.set_yscale("log")
        _apply_plain_log_ticks(ax.yaxis)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel(feature_col)
    ax.set_title(
        title
        or f"{feature_col} by Age Decade (discrete supported decades: k ≥ {min_datasets_per_decade}, max weight ≤ {max_dominance_pct:g}%)"
    )
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=7.5, ncol=2)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig, ax, pl.DataFrame(decade_rows)
