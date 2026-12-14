# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "matplotlib>=3.9",
#     "ihds_balance @ https://raw.githubusercontent.com/BMClab/ihds_balance/main/notebook-assets/sha256/2b9f55da9623e3b51951b5956a805f95f8825fb74f1d1d4b45a66e1a834570c2/ihds_balance-0.3.0-py3-none-any.whl#sha256=2b9f55da9623e3b51951b5956a805f95f8825fb74f1d1d4b45a66e1a834570c2",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="03 — Quijoux, Yamamoto, Nonlinear & Plots")

with app.setup:
    import marimo as mo
    import numpy as np
    import polars as pl

    import ihds_balance as ihds
    from ihds_balance import plotting


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 03 — Literature Presets (`quijoux21`, `yamamoto15`, `nonlinear`) & Visual Diagnostics

    Demonstrates the flat analytical functions, paper presets, `FEATURE_METADATA` catalog,
    unit conversion (`mm` → `cm`), and optional `ihds_balance.plotting` visualizers on a
    60 s standing balance trial from `santos16`.
    """)
    return


@app.cell
def _():
    h = ihds.load_harmonized()
    rec = (
        ihds.filter_records(h, datasets="santos16", age_range=(60.0, None), vision="open", surface="rigid")
        .sort("record_id")
        .head(1)
    )
    rid = str(rec["record_id"][0])
    cop_df = h.signals("cop", lazy=False, record_ids=[rid]).sort("sample")

    ml = cop_df["cop_ml"].to_numpy().astype(np.float64)
    ap = cop_df["cop_ap"].to_numpy().astype(np.float64)
    fs = float(rec["harmonized_fs_hz"][0])
    mo.md(
        f"Selected trial `{rid}` (`age={rec['age_years'][0]} y`, `duration={rec['duration_s'][0]} s`, "
        f"`fs={fs:g} Hz`)."
    )
    return ap, cop_df, fs, h, ml, rec, rid


@app.cell
def _(ap, fs, ml, rec):
    q_mm = ihds.compute_features(ml, ap, fs, preset="quijoux21")
    q_cm = ihds.convert_feature_units(q_mm, to_length_unit="cm")
    y_mm = ihds.compute_features(
        ml,
        ap,
        fs,
        preset="yamamoto15",
        raw_cop_mean_ml=rec["raw_cop_mean_ml_mm"][0],
        raw_cop_mean_ap=rec["raw_cop_mean_ap_mm"][0],
    )
    nl_mm = ihds.compute_features(ml, ap, fs, preset="nonlinear")

    summary = pl.DataFrame(
        [
            {
                "preset": "quijoux21 (cm)",
                "n_features": len(q_cm),
                "highlight": f"Area={q_cm['cop_ellipse_area_95']:.2f} cm², Vel={q_cm['cop_mean_vel_2d']:.2f} cm/s, Hs_AP={q_cm['cop_sda_hs_ap']:.2f}",
            },
            {
                "preset": "yamamoto15 (mm)",
                "n_features": len(y_mm),
                "highlight": f"Flattening={y_mm['cop_ellipse_flattening']:.2f}, SlopeL_AP={y_mm['cop_psd_slope_low_ap']:.2f}, fc_AP={y_mm['cop_psd_critical_freq_ap']:.2f} Hz",
            },
            {
                "preset": "nonlinear (mm)",
                "n_features": len(nl_mm),
                "highlight": f"DFA_AP={nl_mm['cop_dfa_alpha_ap']:.2f}, SampEn_AP={nl_mm['cop_sampen_ap']:.2f}, MSE_CI_AP={nl_mm['cop_mse_ci_ap']:.2f}",
            },
        ]
    )
    summary
    return nl_mm, q_cm, q_mm, summary, y_mm


@app.cell
def _(ap, fs, ml, rid):
    fig_stab, _ = plotting.plot_stabilogram(ml, ap, ellipse=True, ellipse_method="f_dist", title=f"Stabilogram — {rid}")
    fig_ts, _ = plotting.plot_sway_timeseries_psd(ml, ap, fs, title=f"Time Series & PSD — {rid}")
    fig_sdc, _ = plotting.plot_sway_density(ml, ap, fs, radius_mm=3.0)
    fig_sda, _ = plotting.plot_sda(ml, ap, fs, method="quijoux_log")
    mo.vstack([fig_stab, fig_ts, fig_sdc, fig_sda])
    return fig_sda, fig_sdc, fig_stab, fig_ts


if __name__ == "__main__":
    app.run()
