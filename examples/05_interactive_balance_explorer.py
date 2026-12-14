# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "matplotlib>=3.9",
#     "ihds_balance @ https://raw.githubusercontent.com/BMClab/ihds_balance/main/notebook-assets/sha256/db7980f9eab68dd2575adbd21529bd63fb3b738327a0be3bec26706087f14342/ihds_balance-0.3.1-py3-none-any.whl#sha256=db7980f9eab68dd2575adbd21529bd63fb3b738327a0be3bec26706087f14342",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="05 — Interactive Balance Dataset & Feature Explorer")

with app.setup:
    import math
    from typing import Any

    import marimo as mo
    import numpy as np
    import polars as pl

    import ihds_balance as ihds
    from ihds_balance import features, plotting, windowing


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 05 — Interactive Balance Dataset & Feature Explorer

    Filter the harmonized standing-balance collection by **dataset**, **participant characteristics**
    (clinical group, sex, age), and **protocol conditions** (vision, surface, minimum duration), then
    optionally drill down to an individual participant or trial:

    - **Single trial selected:** displays the **COP stabilogram** (with 95% $\chi^2_2$ prediction/scatter ellipse) and
      **COP time series & PSD**, followed by the full feature table for that trial (with optional
      on-the-fly computation of literature presets `prieto96`, `quijoux21`, `yamamoto15`, or `nonlinear`).
    - **Multiple trials selected:** hides individual COP plots and summarizes every feature across the
      selected cohort with descriptive statistics (`N`, `Mean`, `SD`, `Median`, `IQR`, `Min`, `Max`).
    - **Export & copy:** download the full feature table as **CSV**, **TSV** (for Excel/Google Sheets),
      or **JSON** (plus per-trial filtered CSV in cohort mode), or copy all rows in one click as TSV, CSV, or Markdown.
    - **Citations & glossary:** every feature in the table carries a numbered citation (`[1]`, `[2]`, …)
      linked to its detailed biomechanical description and full reference at the bottom of the page.
    """)
    return


@app.cell
def _():
    h = ihds.load_harmonized()

    # Load base tables ONCE per handle and pre-build the enriched frame so filter changes
    # trigger zero redundant release-table reads (Audit #21).
    _subjects_df = h.subjects
    _records_df = h.records
    _features_df = h.features
    _extra_rec_cols = [
        _c
        for _c in (
            "record_id",
            "has_cop",
            "has_cop_2d",
            "has_com",
            "has_grf",
            "native_fs_hz",
            "harmonized_fs_hz",
            "raw_cop_mean_ml_mm",
            "raw_cop_mean_ap_mm",
            "overlap_group_id",
        )
        if _c in _records_df.columns and (_c == "record_id" or _c not in _features_df.columns)
    ]
    base_df = _features_df.join(_records_df.select(_extra_rec_cols), on="record_id", how="left")
    # Preserve archived clinical_group while attaching corrected derived health_status (Audit #3:
    # cherian26 health screening was undocumented in v1.0.0, so derived health_status is "unknown").
    base_df = ihds.add_health_status(base_df, healthy_includes_community=False)
    subjects_df = _subjects_df
    records_df = _records_df

    # Authoritative methodological references keyed by FEATURE_METADATA['reference'] (plus Caron 1997 for COGv)
    REFERENCE_CATALOG: dict[str, str] = {
        "Prieto et al. (1996)": (
            "Prieto, T. E., Myklebust, J. B., Hoffmann, R. G., Lovett, E. G., & Myklebust, B. M. (1996). "
            "Measures of postural steadiness: differences between healthy young and elderly adults. "
            "*IEEE Transactions on Biomedical Engineering*, 43(9), 956–966. "
            "https://doi.org/10.1109/10.532130 "
            "*(Toolkit note: default Welch PSD integrates all positive frequencies for v1.0.0 reproducibility; "
            "pass `prieto_band_strict=True` in Python to restrict to the original 0.15–5.0 Hz band.)*"
        ),
        "Duarte (2014)": (
            "Duarte, M. (2015 [online 2014]). Comments on 'Ellipse area calculations and their applicability in "
            "posturography' (Schubert and Kirchner, vol. 39, pages 518–522, 2014). *Gait & Posture*, 41(1), 44–45. "
            "https://doi.org/10.1016/j.gaitpost.2014.08.008; see also Schubert, P., & Kirchner, M. (2014), "
            "*Gait & Posture*, 39(1), 518–522, https://doi.org/10.1016/j.gaitpost.2013.09.001 "
            "*(Harmonized features and stabilogram plots use the 95% χ²₂ prediction/scatter ellipse; "
            "the `quijoux21` preset uses the finite-sample F-scaled 95% prediction ellipse.)*"
        ),
        "Caron et al. (1997)": (
            "Caron, O., Faure, B., & Brenière, Y. (1997). Estimating the centre of gravity of the body on the "
            "basis of the centre of pressure in standing posture. *Journal of Biomechanics*, 30(11–12), 1169–1171. "
            "https://doi.org/10.1016/S0021-9290(97)00094-8"
        ),
        "Quijoux et al. (2021)": (
            "Quijoux, F., Nicolaï, A., Chairi, I., Bargiotas, I., Ricard, D., Yelnik, A., Oudre, L., "
            "Bertin-Hugault, F., Vidal, P.-P., Vayatis, N., Buffat, S., & Audiffren, J. (2021). "
            "A review of center of pressure (COP) variables to quantify standing balance in elderly people: "
            "Algorithms and open-access code. *Physiological Reports*, 9(22), e15067. "
            "https://doi.org/10.14814/phy2.15067"
        ),
        "Yamamoto et al. (2015)": (
            "Yamamoto, T., Smith, C. E., Suzuki, Y., Kiyono, K., Tanahashi, T., Sakoda, S., Morasso, P., & "
            "Nomura, T. (2015). Universal and individual characteristics of postural sway during quiet standing "
            "in healthy young adults. *Physiological Reports*, 3(3), e12329. "
            "https://doi.org/10.14814/phy2.12329"
        ),
        "Quijoux et al. (2021) [from AP axis]; Yamamoto et al. (2015) [from ML axis]": (
            "Quijoux, F., et al. (2021). *Physiological Reports*, 9(22), e15067 "
            "(https://doi.org/10.14814/phy2.15067) [from AP axis]; Yamamoto, T., et al. (2015). "
            "*Physiological Reports*, 3(3), e12329 (https://doi.org/10.14814/phy2.12329) [from ML axis]."
        ),
        "Baratto et al. (2002)": (
            "Baratto, L., Morasso, P. G., Re, C., & Spada, G. (2002). A new look at posturographic analysis "
            "in the clinical context: sway-density versus other parameterization techniques. "
            "*Motor Control*, 6(3), 246–270. https://doi.org/10.1123/mcj.6.3.246"
        ),
        "Duarte & Sternad (2008)": (
            "Duarte, M., & Sternad, D. (2008). Complexity of human postural control in young and older adults "
            "during prolonged standing. *Experimental Brain Research*, 191(3), 265–276. "
            "https://doi.org/10.1007/s00221-008-1521-7"
        ),
        "Richman & Moorman (2000)": (
            "Richman, J. S., & Moorman, J. R. (2000). Physiological time-series analysis using approximate "
            "entropy and sample entropy. *American Journal of Physiology — Heart and Circulatory Physiology*, "
            "278(6), H2039–H2049. https://doi.org/10.1152/ajpheart.2000.278.6.H2039"
        ),
        "Costa et al. (2002)": (
            "Costa, M., Goldberger, A. L., & Peng, C.-K. (2002). Multiscale entropy analysis of complex "
            "physiologic time series. *Physical Review Letters*, 89(6), 068102. "
            "https://doi.org/10.1103/PhysRevLett.89.068102"
        ),
        "Riley et al. (1995)": (
            "Riley, P. O., Benda, B. J., Gill-Body, K. M., & Krebs, D. E. (1995). Phase plane analysis of "
            "stability in quiet standing. *Journal of Rehabilitation Research and Development*, 32(3), 227–235."
        ),
        "Duarte & Freitas (2010)": (
            "Duarte, M., & Freitas, S. M. S. F. (2010). Revision of posturography based on force plate for "
            "balance evaluation. *Revista Brasileira de Fisioterapia*, 14(3), 183–192. "
            "https://doi.org/10.1590/S1413-35552010000300003"
        ),
    }

    _MODALITY_LABELS = {
        "cop": ("COP", "center of pressure (COP)"),
        "cogv": ("COGv", "vertical projection of the center of gravity (COGv)"),
        "com": ("CoM", "whole-body center of mass (CoM)"),
        "grf": ("GRF", "ground reaction force (GRF)"),
    }
    _AXIS_LABELS = {
        "ap": ("AP", "anteroposterior (AP)"),
        "ml": ("ML", "mediolateral (ML)"),
        "rd": ("RD", "2D resultant distance (RD)"),
        "2d": ("2D", "2D planar (ML–AP)"),
        "v": ("Vertical", "vertical (V)"),
    }

    # Exact metric templates: stem -> (short label, detailed description)
    _METRIC_TEMPLATES: dict[str, tuple[str, str]] = {
        "sd": (
            "Standard deviation",
            "Sample standard deviation (ddof=1) of the demeaned {mod_long} trajectory along the {ax_long} axis, measuring sway dispersion around the mean position.",
        ),
        "rms": (
            "RMS distance",
            "Root-mean-square excursion of the demeaned {mod_long} trajectory ({ax_long}), quantifying overall sway amplitude.",
        ),
        "mean_dist": (
            "Mean distance",
            "Mean absolute deviation from the mean {mod_long} position ({ax_long}).",
        ),
        "max_excursion": (
            "Maximum excursion",
            "Peak instantaneous displacement from the mean {mod_long} position ({ax_long}).",
        ),
        "range": (
            "Sway range",
            "Peak-to-peak excursion (max − min for 1D, or maximum pairwise Euclidean span via convex hull for 2D) of {mod_long} ({ax_long}).",
        ),
        "range_ratio": (
            "Range ratio (ML / AP)",
            "Ratio of mediolateral to anteroposterior {mod_long} range, characterizing directional anisotropy of sway.",
        ),
        "planar_deviation": (
            "Planar deviation",
            "Combined planar scatter √(Var_ML + Var_AP) of the 2D {mod_long} trajectory.",
        ),
        "coef_sway_direction": (
            "Coefficient of sway direction",
            "Pearson correlation between ML and AP {mod_long} coordinates (in [-1, 1]), quantifying diagonal sway coupling.",
        ),
        "mean_crossings": (
            "Mean crossings",
            "Number of times the demeaned {mod_long} trajectory crosses zero along the {ax_long} axis.",
        ),
        "path_length": (
            "Path length",
            "Total cumulative trajectory length traversed by {mod_long} ({ax_long}) over the recording duration.",
        ),
        "mean_vel": (
            "Mean velocity",
            "Total {mod_long} path length divided by effective duration ({ax_long}), reflecting postural control activity.",
        ),
        "vel_sd": (
            "Velocity SD",
            "Sample standard deviation of instantaneous {mod_long} velocity ({ax_long}).",
        ),
        "phase_plane": (
            "Phase-plane parameter",
            "Combined position–velocity dispersion √(SD_pos² + SD_vel²) in the {ax_long} phase plane.",
        ),
        "vel_zero_crossings": (
            "Velocity zero-crossings",
            "Count of sign changes in instantaneous {mod_long} velocity ({ax_long}), corresponding to sway reversals.",
        ),
        "vel_zero_crossings_2_5hz": (
            "Velocity zero-crossings (2.5 Hz LPF)",
            "Count of zero-crossings of 2.5 Hz zero-phase low-pass filtered {mod_long} velocity ({ax_long}).",
        ),
        "vel_pos_peak_mean": (
            "Mean positive velocity peak",
            "Mean magnitude of positive-velocity peaks between successive velocity zero-crossings ({ax_long}).",
        ),
        "vel_pos_peak_sd": (
            "SD of positive velocity peaks",
            "Standard deviation of positive-velocity peak magnitudes ({ax_long}).",
        ),
        "vel_neg_peak_mean": (
            "Mean negative velocity peak",
            "Mean magnitude of negative-velocity peaks between successive velocity zero-crossings ({ax_long}).",
        ),
        "vel_neg_peak_sd": (
            "SD of negative velocity peaks",
            "Standard deviation of negative-velocity peak magnitudes ({ax_long}).",
        ),
        "vel_all_peak_mean": (
            "Mean velocity peak magnitude",
            "Mean magnitude across all positive and negative velocity peaks ({ax_long}).",
        ),
        "vel_gamma_log_alpha": (
            "Velocity-crossing Gamma log10(shape)",
            "Base-10 logarithm of the Gamma shape parameter α fitted to inter-zero-crossing intervals of {mod_long} velocity ({ax_long}).",
        ),
        "vel_gamma_beta": (
            "Velocity-crossing Gamma scale",
            "Gamma scale parameter β (s) fitted to inter-zero-crossing intervals of {mod_long} velocity ({ax_long}).",
        ),
        "ellipse_area_95": (
            "95% prediction (scatter) ellipse area",
            "Area of the 95% 2D ML–AP {mod_long} prediction/scatter ellipse (π · major · minor; χ²₂ scatter scaling in harmonized/Yamamoto outputs and finite-sample F-scaling in the Quijoux preset — not a confidence ellipse for the mean).",
        ),
        "ellipse_major_95": (
            "95% prediction ellipse major semi-axis",
            "Length of the principal (major) semi-axis of the 95% {mod_long} prediction/scatter ellipse (χ²₂ scaling in harmonized outputs; finite-sample F-scaling in Quijoux).",
        ),
        "ellipse_minor_95": (
            "95% prediction ellipse minor semi-axis",
            "Length of the secondary (minor) semi-axis of the 95% {mod_long} prediction/scatter ellipse (χ²₂ scaling in harmonized outputs; finite-sample F-scaling in Quijoux).",
        ),
        "ellipse_angle_deg": (
            "95% prediction ellipse orientation angle (signed axial)",
            "Orientation of the major ellipse axis relative to +ML in (-90°, 90°] (axial 180°-periodic quantity; multi-trial summary uses axial circular mean).",
        ),
        "ellipse_angle_abs_deg": (
            "95% prediction ellipse orientation angle (absolute)",
            "Unsigned acute orientation angle in [0°, 90°] of the principal ellipse axis (preset-specific reference axis: measured from AP in `quijoux21` and from ML in `yamamoto15`; the two conventions are complementary: θ_AP + θ_ML = 90°).",
        ),
        "ellipse_flattening": (
            "95% prediction ellipse flattening",
            "Ellipticity (1 − minor / major) in [0, 1], where 0 is circular and values near 1 indicate strongly unidirectional sway.",
        ),
        "sway_area_rate": (
            "Sway area rate",
            "Area swept per second by the {mod_long} vector around its mean position (sum of consecutive triangle areas divided by duration).",
        ),
        "length_over_area": (
            "Length-over-area (LFS)",
            "Ratio of 2D {mod_long} path length to 95% confidence ellipse area, measuring trajectory tortuosity per unit sway area.",
        ),
        "mfreq": (
            "Mean frequency (MFREQ)",
            "Rotational mean frequency of an equivalent circular/sinusoidal trajectory having the same mean velocity and mean distance ({ax_long}).",
        ),
        "fractal_dim_pd": (
            "Fractal dimension (FD-PD)",
            "Katz-style planar fractal dimension using maximum pairwise distance (2D sway range) as diameter.",
        ),
        "fractal_dim_ce": (
            "Fractal dimension (FD-CE)",
            "Planar fractal dimension using the 95% confidence ellipse equivalent diameter 2√(a·b).",
        ),
        "fractal_dim_cc": (
            "Fractal dimension (FD-CC)",
            "Planar fractal dimension using the 95% confidence circle diameter.",
        ),
        "f_mean": (
            "Mean power frequency",
            "First spectral moment (power-weighted average frequency) of the Welch PSD of {mod_long} ({ax_long}).",
        ),
        "f_median": (
            "Median power frequency",
            "Frequency below which 50% of the total Welch PSD power of {mod_long} ({ax_long}) lies.",
        ),
        "f_mode": (
            "Peak (modal) frequency",
            "Frequency of maximum power spectral density in the analyzed Welch PSD band ({ax_long}).",
        ),
        "f_centroid": (
            "Centroidal frequency",
            "Root-mean-square spectral frequency √(M₂ / M₀) of the {mod_long} Welch PSD ({ax_long}).",
        ),
        "freq_dispersion": (
            "Frequency dispersion",
            "Dimensionless spectral bandwidth √(1 − M₁² / (M₀·M₂)) in [0, 1] describing spectral spread ({ax_long}).",
        ),
        "f50": (
            "50% power frequency (PF50)",
            "Frequency capturing 50% of cumulative spectral power in the analyzed frequency band ({ax_long}).",
        ),
        "f80": (
            "80% power frequency (PF80)",
            "Frequency capturing 80% of cumulative spectral power in the analyzed frequency band ({ax_long}).",
        ),
        "f95": (
            "95% power frequency (PF95)",
            "Frequency below which 95% of the total Welch PSD power of {mod_long} ({ax_long}) is concentrated.",
        ),
        "total_power": (
            "Total spectral power (integrated)",
            "Integrated power spectral density ∫P(f)df (mm²) of {mod_long} ({ax_long}) over the analyzed Welch PSD frequency band.",
        ),
        "total_power_density_sum": (
            "Total spectral density sum (Quijoux compatibility)",
            "Sum of Welch PSD ordinates ΣP(f) (mm²/Hz, dependent on FFT grid spacing Δf) of {mod_long} ({ax_long}); not directly poolable with integrated power (mm²).",
        ),
        "energy_le_0_5": (
            "Spectral energy (≤ 0.5 Hz, integrated)",
            "Integrated low-frequency spectral power (mm²) in [0.15, 0.5] Hz ({ax_long}).",
        ),
        "energy_le_0_5_density_sum": (
            "Spectral density sum (≤ 0.5 Hz)",
            "Sum of Welch PSD ordinates (mm²/Hz) in [0.15, 0.5] Hz ({ax_long}).",
        ),
        "energy_0_5_2": (
            "Spectral energy (0.5–2 Hz, integrated)",
            "Integrated mid-frequency spectral power (mm²) in (0.5, 2.0] Hz ({ax_long}).",
        ),
        "energy_0_5_2_density_sum": (
            "Spectral density sum (0.5–2 Hz)",
            "Sum of Welch PSD ordinates (mm²/Hz) in (0.5, 2.0] Hz ({ax_long}).",
        ),
        "energy_gt_2": (
            "Spectral energy (> 2 Hz, integrated)",
            "Integrated high-frequency spectral power (mm²) in (2.0, 5.0] Hz ({ax_long}).",
        ),
        "energy_gt_2_density_sum": (
            "Spectral density sum (> 2 Hz)",
            "Sum of Welch PSD ordinates (mm²/Hz) in (2.0, 5.0] Hz ({ax_long}).",
        ),
        "psd_df_hz": (
            "PSD frequency bin width (Δf)",
            "Welch PSD frequency resolution Δf = fs / nfft (Hz) for {ax_long} density-sum provenance.",
        ),
        "psd_nfft": (
            "PSD FFT length (nfft)",
            "Number of FFT points used to compute the Welch PSD for {ax_long} density-sum provenance.",
        ),
        "freq_quotient": (
            "Frequency quotient",
            "Ratio of high-frequency (> 2 Hz) to low/mid-frequency (0.15–2 Hz) spectral energy ({ax_long}).",
        ),
        "psd_slope_low": (
            "Dual-slope PSD (low-frequency slope)",
            "Log–log power-law slope of the {mod_long} PSD below the critical crossover frequency ({ax_long}).",
        ),
        "psd_slope_high": (
            "Dual-slope PSD (high-frequency slope)",
            "Log–log power-law slope of the {mod_long} PSD above the critical crossover frequency ({ax_long}).",
        ),
        "psd_critical_freq": (
            "Dual-slope PSD critical frequency",
            "Crossover frequency (Hz) separating low- and high-frequency power-law PSD regimes ({ax_long}).",
        ),
        "sdc_mt": ("Sway density mean time (MT)", "Mean time interval (s) between consecutive peaks of the 2.5 Hz-filtered sway density curve."),
        "sdc_mp": ("Sway density mean peak (MP)", "Mean peak duration (s) spent inside the spatial radius around transient equilibrium points."),
        "sdc_md": ("Sway density mean distance (MD)", "Mean Euclidean jump distance (mm) between consecutive sway-density peaks."),
        "sdc_mt3": ("Sway density MT (R = 3 mm)", "Mean inter-peak time interval (s) on the sway density curve at radius R = 3 mm."),
        "sdc_mp3": ("Sway density MP (R = 3 mm)", "Mean peak amplitude (s) on the sway density curve at radius R = 3 mm."),
        "sdc_md3": ("Sway density MD (R = 3 mm)", "Mean inter-peak Euclidean distance (mm) on the sway density curve at radius R = 3 mm."),
        "sdc_mean_mt": ("Multi-radius mean MT (R = 2–5 mm)", "Average sway-density MT across radii R ∈ {{2, 3, 4, 5}} mm."),
        "sdc_mean_md": ("Multi-radius mean MD (R = 2–5 mm)", "Average sway-density MD across radii R ∈ {{2, 3, 4, 5}} mm."),
        "sdc_log_slope_mp": ("Multi-radius log10(slope MP)", "Base-10 logarithm of the linear slope of MP versus radius R ∈ {{2, 3, 4, 5}} mm."),
        "dfa_alpha": ("DFA scaling exponent (α)", "Detrended Fluctuation Analysis scaling exponent α quantifying long-range temporal correlations ({ax_long})."),
        "dfa_r2": ("DFA fit R²", "Coefficient of determination of the log–log DFA fluctuation regression ({ax_long})."),
        "sampen": ("Sample entropy (SampEn)", "Regularity/complexity index (−ln(A/B) with m=2, r=0.2·SD); lower values indicate more predictable sway ({ax_long})."),
        "mse_ci": ("Multiscale entropy complexity index", "Sum of Sample Entropy values across coarse-graining scales 1..10 with fixed scale-1 tolerance ({ax_long})."),
        "raw_cop_mean": ("Raw mean COP position", "Original pre-demeaning {ax_long} COP mean position (NULL when upstream preprocessing removed absolute origin)."),
        "v_mean": ("Mean vertical GRF", "Trial-mean vertical ground reaction force acting on the participant (≈ body weight in N)."),
        "v_sd": ("Vertical GRF SD", "Sample standard deviation of vertical ground reaction force fluctuations."),
        "ml_sd": ("Mediolateral GRF SD", "Sample standard deviation of horizontal mediolateral shear ground reaction force."),
        "ap_sd": ("Anteroposterior GRF SD", "Sample standard deviation of horizontal anteroposterior shear ground reaction force."),
    }

    def describe_feature(col: str) -> dict[str, Any]:
        """Return structured human-readable label, modality, unit, citation key, and description for a feature column."""
        meta = ihds.get_feature_metadata(col) or {}
        raw_col = col.split("__", 1)[1] if "__" in col else col
        parts = raw_col.split("_")
        mod_key = parts[0] if parts[0] in _MODALITY_LABELS else "cop"
        mod_short, mod_long = _MODALITY_LABELS[mod_key]
        rest = raw_col[len(mod_key) + 1 :] if raw_col.startswith(mod_key + "_") else raw_col

        # Extract optional trailing axis token
        ax_key: str | None = None
        stem = rest
        for cand_ax in ("ap", "ml", "rd", "2d", "v"):
            if rest.endswith(f"_{cand_ax}") and rest not in _METRIC_TEMPLATES:
                ax_key = cand_ax
                stem = rest[: -(len(cand_ax) + 1)]
                break

        ax_short, ax_long = _AXIS_LABELS[ax_key] if ax_key is not None else ("", "planar")

        # Handle SDA sub-families cleanly
        if stem.startswith(("sda_lin_", "sda_log_", "sda_")):
            if stem.startswith("sda_lin_"):
                sda_kind = "Linear SDA"
                sub = stem[len("sda_lin_") :]
            elif stem.startswith("sda_log_"):
                sda_kind = "Log–log SDA"
                sub = stem[len("sda_log_") :]
            else:
                sda_kind = "SDA (log–log)"
                sub = stem[len("sda_") :]
            sda_map = {
                "ds": ("short-term diffusion / intercept Ds", f"{sda_kind} short-term parameter Ds ({ax_long}): linear slope/2 (mm²/s) for yamamoto_linear, or MSD intercept at Δt = 1 s (mm²) for log–log fits."),
                "dl": ("long-term diffusion / intercept Dl", f"{sda_kind} long-term parameter Dl ({ax_long}): linear slope/2 (mm²/s) for yamamoto_linear, or MSD intercept at Δt = 1 s (mm²) for log–log fits."),
                "hs": ("short-term Hurst exponent Hs", f"{sda_kind} short-term scaling Hurst exponent Hs = slope_s / 2 ({ax_long}); Hs > 0.5 indicates persistence."),
                "hl": ("long-term Hurst exponent Hl", f"{sda_kind} long-term scaling Hurst exponent Hl = slope_l / 2 ({ax_long}); Hl < 0.5 indicates anti-persistence."),
                "slope_s": ("short-term log–log slope", f"{sda_kind} short-term log–log MSD slope (= 2·Hs; Yamamoto #55/#59/#63) ({ax_long})."),
                "slope_l": ("long-term log–log slope", f"{sda_kind} long-term log–log MSD slope (= 2·Hl; Yamamoto #56/#60/#64) ({ax_long})."),
                "tc": ("critical time interval tc", f"{sda_kind} crossover lag tc (s) separating short-term open-loop and long-term closed-loop regimes ({ax_long})."),
                "msd_c": ("critical MSD", f"{sda_kind} mean-square displacement at the critical crossover lag tc ({ax_long})."),
            }
            sub_lbl, desc = sda_map.get(sub, (sub, f"{sda_kind} metric '{sub}' ({ax_long})."))
            name = f"{mod_short} {sda_kind} {sub_lbl}" + (f" ({ax_short})" if ax_short else "")
        elif stem in _METRIC_TEMPLATES:
            lbl, tmpl = _METRIC_TEMPLATES[stem]
            desc = tmpl.format(mod_long=mod_long, ax_long=ax_long)
            if mod_key == "grf":
                name = lbl
            else:
                name = f"{mod_short} {lbl}" + (f" ({ax_short})" if ax_short else "")
        else:
            name = f"{mod_short} {rest.replace('_', ' ')}"
            desc = f"Postural sway feature `{col}` computed on {mod_long}."

        ref_key = str(meta.get("reference") or "Prieto et al. (1996)")
        if mod_key == "cogv":
            desc = (
                f"{desc} COGv is obtained by projecting kinematic CoM horizontally when measured, or estimated "
                "from COP via Caron et al. (1997) inverted-pendulum filtering on rigid-surface trials."
            )
            ref_key = "Caron et al. (1997)" if ref_key == "Prieto et al. (1996)" else ref_key
        elif mod_key == "grf":
            ref_key = "Duarte & Freitas (2010)"

        return {
            "column": col,
            "name": name,
            "modality": mod_short,
            "unit": str(meta.get("unit") or ""),
            "reference_key": ref_key,
            "description": desc,
            "duration_sensitive": bool(meta.get("duration_sensitive", False)),
            "fs_sensitive": bool(meta.get("fs_sensitive", False)),
            "min_duration_s": meta.get("min_duration_s"),
            "is_signed_angle": features.is_signed_axial_angle(col),
        }

    def axial_mean_deg(vals: np.ndarray) -> float | None:
        arr = vals[np.isfinite(vals)]
        if arr.size == 0:
            return None
        rad2 = np.deg2rad(arr * 2.0)
        s = float(np.mean(np.sin(rad2)))
        c = float(np.mean(np.cos(rad2)))
        if math.hypot(s, c) < 1e-9:
            return None
        ang = 0.5 * math.degrees(math.atan2(s, c))
        if ang <= -90.0:
            ang += 180.0
        elif ang > 90.0:
            ang -= 180.0
        return ang

    return REFERENCE_CATALOG, axial_mean_deg, base_df, describe_feature, h, records_df, subjects_df


@app.cell
def _(records_df, subjects_df):
    # Dynamically derive available filter options from the pre-loaded tables (zero redundant reads)
    all_datasets = sorted(records_df["dataset"].drop_nulls().unique().to_list())
    all_clinical = sorted(subjects_df["clinical_group"].drop_nulls().unique().to_list())
    all_sexes = sorted(subjects_df["sex"].drop_nulls().unique().to_list())
    all_visions = sorted(records_df["vision"].drop_nulls().unique().to_list())
    all_surfaces = sorted(records_df["surface"].drop_nulls().unique().to_list())

    ages_nonnull = subjects_df["age_years"].drop_nulls()
    age_min_val = int(math.floor(float(ages_nonnull.min()))) if ages_nonnull.len() > 0 else 18
    age_max_val = int(math.ceil(float(ages_nonnull.max()))) if ages_nonnull.len() > 0 else 90
    if age_max_val <= age_min_val:
        age_max_val = age_min_val + 1

    dur_nonnull = records_df["duration_s"].drop_nulls()
    dur_max_val = max(30.0, float(math.floor(float(dur_nonnull.max())))) if dur_nonnull.len() > 0 else 60.0

    dataset_picker = mo.ui.multiselect(
        options=all_datasets,
        value=all_datasets,
        label="Datasets",
        full_width=True,
    )
    clinical_picker = mo.ui.multiselect(
        options=all_clinical,
        value=all_clinical,
        label="Clinical / cohort group",
        full_width=True,
    )
    sex_picker = mo.ui.multiselect(
        options=all_sexes,
        value=all_sexes,
        label="Sex",
    )
    age_slider = mo.ui.range_slider(
        start=age_min_val,
        stop=age_max_val,
        step=1,
        value=[age_min_val, age_max_val],
        label="Age range (years)",
        show_value=True,
    )
    include_missing_demo = mo.ui.checkbox(
        value=True,
        label="Include subjects with missing age/sex",
    )
    vision_picker = mo.ui.multiselect(
        options=all_visions,
        value=all_visions,
        label="Vision",
    )
    surface_picker = mo.ui.multiselect(
        options=all_surfaces,
        value=all_surfaces,
        label="Surface",
    )
    min_duration_slider = mo.ui.slider(
        start=0.0,
        stop=min(dur_max_val, 180.0),
        step=5.0,
        value=0.0,
        label="Minimum duration (s)",
        show_value=True,
    )
    dedup_checkbox = mo.ui.checkbox(
        value=True,
        label="Deduplicate confirmed cross-study overlaps (pool_include)",
    )
    modality_picker = mo.ui.multiselect(
        options=["COP", "COGv", "CoM", "GRF"],
        value=["COP", "COGv", "CoM", "GRF"],
        label="Feature modalities to display",
    )

    mo.vstack(
        [
            mo.md("## 1. Dataset & Subject / Metadata Filters"),
            mo.hstack([dataset_picker, clinical_picker], widths="equal", gap=1.5),
            mo.hstack(
                [sex_picker, age_slider, include_missing_demo],
                align="center",
                gap=1.5,
            ),
            mo.hstack(
                [vision_picker, surface_picker, min_duration_slider],
                align="center",
                gap=1.5,
            ),
            mo.hstack([modality_picker, dedup_checkbox], align="center", gap=1.5),
        ]
    )
    return (
        age_max_val,
        age_min_val,
        age_slider,
        all_clinical,
        all_datasets,
        all_sexes,
        all_surfaces,
        all_visions,
        clinical_picker,
        dataset_picker,
        dedup_checkbox,
        include_missing_demo,
        min_duration_slider,
        modality_picker,
        sex_picker,
        surface_picker,
        vision_picker,
    )


@app.cell
def _(
    age_max_val,
    age_min_val,
    age_slider,
    base_df,
    clinical_picker,
    dataset_picker,
    dedup_checkbox,
    include_missing_demo,
    min_duration_slider,
    sex_picker,
    surface_picker,
    vision_picker,
):
    cond = pl.lit(True)
    if dataset_picker.value:
        cond = cond & pl.col("dataset").is_in(dataset_picker.value)
    else:
        cond = pl.lit(False)

    if clinical_picker.value:
        cond = cond & pl.col("clinical_group").is_in(clinical_picker.value)
    else:
        cond = pl.lit(False)

    if vision_picker.value:
        cond = cond & pl.col("vision").is_in(vision_picker.value)
    else:
        cond = pl.lit(False)

    if surface_picker.value:
        cond = cond & pl.col("surface").is_in(surface_picker.value)
    else:
        cond = pl.lit(False)

    if dedup_checkbox.value and "pool_include" in base_df.columns:
        cond = cond & (pl.col("pool_include") == True)  # noqa: E712

    cond = cond & (pl.col("duration_s") >= float(min_duration_slider.value))

    # Age & sex filters respecting the "include missing demographics" toggle
    age_lo, age_hi = float(age_slider.value[0]), float(age_slider.value[1])
    age_narrowed = (age_lo > float(age_min_val)) or (age_hi < float(age_max_val))
    if age_narrowed or not include_missing_demo.value:
        age_in_range = (pl.col("age_years") >= age_lo) & (pl.col("age_years") <= age_hi)
        if include_missing_demo.value:
            cond = cond & (age_in_range | pl.col("age_years").is_null())
        else:
            cond = cond & age_in_range.fill_null(False)

    if sex_picker.value:
        sex_ok = pl.col("sex").is_in(sex_picker.value)
        if include_missing_demo.value:
            cond = cond & (sex_ok | pl.col("sex").is_null())
        else:
            cond = cond & sex_ok.fill_null(False)
    else:
        cond = pl.lit(False)

    filtered_df = base_df.filter(cond).sort(["dataset", "subject_id", "record_id"])

    # Reactive drill-down pickers for narrowing to an individual subject or single trial
    subj_ids = sorted(filtered_df["subject_id"].drop_nulls().unique().to_list()) if filtered_df.height > 0 else []
    subj_options: dict[str, str | None] = {f"All matching subjects ({len(subj_ids)})": None}
    for sid in subj_ids:
        subj_options[sid] = sid

    subject_picker = mo.ui.dropdown(
        options=subj_options,
        value=f"All matching subjects ({len(subj_ids)})",
        label="Subject drill-down (optional)",
        searchable=True,
    )
    return filtered_df, subject_picker


@app.cell
def _(filtered_df, subject_picker):
    subj_df = (
        filtered_df.filter(pl.col("subject_id") == subject_picker.value)
        if subject_picker.value is not None
        else filtered_df
    )
    trial_options: dict[str, str | None] = {f"All matching trials ({subj_df.height})": None}
    for _row in subj_df.select(["record_id", "vision", "surface", "condition_raw", "duration_s"]).iter_rows(named=True):
        _rid = str(_row["record_id"])
        _lbl = f"{_rid}  ({_row['vision']} / {_row['surface']} / {_row['condition_raw']}, {float(_row['duration_s']):.1f} s)"
        trial_options[_lbl] = _rid

    trial_picker = mo.ui.dropdown(
        options=trial_options,
        value=f"All matching trials ({subj_df.height})",
        label="Single-trial drill-down (select 1 trial to show COP plots)",
        searchable=True,
        full_width=True,
    )
    preset_picker = mo.ui.dropdown(
        options={
            "Precomputed harmonized features (all modalities)": "harmonized",
            "Prieto et al. (1996) COP preset": "prieto96",
            "Quijoux et al. (2021) COP preset": "quijoux21",
            "Yamamoto et al. (2015) COP preset": "yamamoto15",
            "Nonlinear COP preset (SDA, DFA, SampEn, MSE)": "nonlinear",
        },
        value="Precomputed harmonized features (all modalities)",
        label="Feature set (single-trial mode)",
    )
    mo.hstack([subject_picker, trial_picker, preset_picker], align="end", gap=1.2)
    return preset_picker, subj_df, trial_picker


@app.cell
def _(subj_df, trial_picker):
    selected_df = (
        subj_df.filter(pl.col("record_id") == trial_picker.value)
        if trial_picker.value is not None
        else subj_df
    )
    n_trials = selected_df.height
    n_datasets = int(selected_df["dataset"].n_unique()) if n_trials > 0 else 0
    n_subjects = int(selected_df["subject_id"].n_unique()) if n_trials > 0 else 0
    is_single_trial = n_trials == 1

    stats_bar = mo.hstack(
        [
            mo.stat(value=f"{n_datasets}", label="Datasets"),
            mo.stat(value=f"{n_subjects}", label="Subjects"),
            mo.stat(value=f"{n_trials}", label="Selected Trials"),
            mo.stat(
                value="Single-trial mode" if is_single_trial else ("Empty selection" if n_trials == 0 else "Cohort summary mode"),
                label="Display Mode",
            ),
        ],
        widths="equal",
        gap=1.0,
    )
    stats_bar
    return is_single_trial, n_datasets, n_subjects, n_trials, selected_df


@app.cell
def _(h, is_single_trial, n_subjects, n_trials, selected_df):
    # Section 2: ONLY display COP stabilogram & time-series plots when a single trial is selected!
    if not is_single_trial:
        if n_trials == 0:
            _plot_view = mo.callout(
                mo.md("No trials match the current filters. Broaden one or more filter criteria above."),
                kind="warn",
            )
        elif n_subjects == 1:
            _plot_view = mo.callout(
                mo.md(
                    f"**1 subject** (`{selected_df['subject_id'][0]}`) selected with **{n_trials} trials**. "
                    "Choose a single trial in **Single-trial drill-down** above to display its COP stabilogram "
                    "and time-series plots."
                ),
                kind="info",
            )
        else:
            _plot_view = mo.callout(
                mo.md(
                    f"**{n_trials} trials** across **{n_subjects} subjects** selected — COP stabilogram and "
                    "time-series plots are shown only when a single trial is selected. Use the subject/trial "
                    "drill-down above to inspect an individual trial."
                ),
                kind="neutral",
            )
        single_cop_data: dict[str, Any] | None = None
    else:
        _rec = selected_df.row(0, named=True)
        _rid = str(_rec["record_id"])
        _has_cop = bool(_rec.get("has_cop", True))
        _fs = float(_rec.get("harmonized_fs_hz") or 100.0)
        _age_str = f"{float(_rec['age_years']):.1f} y" if _rec.get("age_years") is not None else "N/A"
        _sex_str = str(_rec.get("sex") or "N/A")
        _h_str = f"{float(_rec['height_m']):.2f} m" if _rec.get("height_m") is not None else "N/A"
        _m_str = f"{float(_rec['mass_kg']):.1f} kg" if _rec.get("mass_kg") is not None else "N/A"

        _clin_raw = str(_rec.get("clinical_group") or "unknown")
        _h_stat = str(_rec.get("health_status") or _clin_raw)
        _group_disp = (
            f"`{_clin_raw}` *(archived v1.0.0 label; derived `health_status = {_h_stat}` — health screening undocumented)*"
            if _clin_raw == "healthy" and _h_stat == "unknown"
            else f"`{_clin_raw}` (derived: `{_h_stat}`)"
        )

        _banner = mo.md(
            f"## 2. Single-Trial COP Visualizations — `{_rid}`\n"
            f"**Dataset:** `{_rec['dataset']}` · **Subject:** `{_rec['subject_id']}` · "
            f"**Group:** {_group_disp} · **Age / Sex:** {_age_str} / {_sex_str} · "
            f"**Height / Mass:** {_h_str} / {_m_str} · "
            f"**Condition:** `{_rec['vision']}` / `{_rec['surface']}` (`{_rec['condition_raw']}`) · "
            f"**Duration:** `{float(_rec['duration_s']):.2f} s` @ `{_fs:g} Hz`"
        )

        if not _has_cop:
            single_cop_data = None
            _plot_view = mo.vstack(
                [
                    _banner,
                    mo.callout(
                        mo.md(
                            f"Trial `{_rid}` belongs to a kinematic CoM-only dataset (`has_cop = False`); "
                            "COP stabilogram and time-series plots are not available."
                        ),
                        kind="info",
                    ),
                ]
            )
        else:
            _cop_df = h.signals("cop", lazy=False, record_ids=[_rid]).sort("sample")
            _ap = _cop_df["cop_ap"].to_numpy().astype(np.float64)
            _ml_series = _cop_df["cop_ml"] if "cop_ml" in _cop_df.columns else None
            _ml: np.ndarray | None = None
            if _ml_series is not None and _ml_series.null_count() == 0:
                _cand_ml = _ml_series.to_numpy().astype(np.float64)
                if np.all(np.isfinite(_cand_ml)):
                    _ml = _cand_ml

            single_cop_data = {
                "record_id": _rid,
                "ml": _ml,
                "ap": _ap,
                "fs": _fs,
                "raw_cop_mean_ml": _rec.get("raw_cop_mean_ml_mm"),
                "raw_cop_mean_ap": _rec.get("raw_cop_mean_ap_mm"),
                "dataset": str(_rec["dataset"]),
            }

            _fig_ts, _ = plotting.plot_sway_timeseries_psd(
                _ml,
                _ap,
                _fs,
                title=f"COP Time Series & Welch PSD — {_rid}",
            )
            if _ml is not None:
                _fig_stab, _ = plotting.plot_stabilogram(
                    _ml,
                    _ap,
                    ellipse=True,
                    ellipse_method="chi2",
                    title=f"COP Stabilogram (95% χ²₂ Prediction Ellipse) — {_rid}",
                )
                _plot_view = mo.vstack([_banner, mo.hstack([_fig_stab, _fig_ts], widths=[1, 1.5], gap=1.0)])
            else:
                _plot_view = mo.vstack(
                    [
                        _banner,
                        mo.callout(
                            mo.md("1D anteroposterior-only COP recording (`cop_ml` unavailable); showing AP time series & PSD."),
                            kind="info",
                        ),
                        _fig_ts,
                    ]
                )
    _plot_view
    return (single_cop_data,)


@app.cell
def _(
    axial_mean_deg,
    describe_feature,
    is_single_trial,
    modality_picker,
    n_trials,
    preset_picker,
    selected_df,
    single_cop_data,
):
    # Section 3: Feature Table with numbered citations [n]
    ref_to_num: dict[str, int] = {}
    displayed_feature_infos: list[dict[str, Any]] = []

    def _assign_ref_num(ref_key: str) -> int:
        if ref_key not in ref_to_num:
            ref_to_num[ref_key] = len(ref_to_num) + 1
        return ref_to_num[ref_key]

    def _df_to_markdown(df: pl.DataFrame) -> str:
        _cols = df.columns
        _lines = [
            "| " + " | ".join(_cols) + " |",
            "| " + " | ".join(["---"] * len(_cols)) + " |",
        ]
        for _r in df.iter_rows():
            _cells = ["" if _v is None else str(_v).replace("|", "\\|") for _v in _r]
            _lines.append("| " + " | ".join(_cells) + " |")
        return "\n".join(_lines)

    def _build_table_section(
        title_md: str,
        df: pl.DataFrame,
        file_stem: str,
        *,
        raw_trials_df: pl.DataFrame | None = None,
    ) -> Any:
        _csv_txt = df.write_csv()
        _tsv_txt = df.write_csv(separator="\t")
        _json_txt = df.write_json()
        _md_txt = _df_to_markdown(df)

        _dl_buttons: list[Any] = [
            mo.download(
                _csv_txt.encode("utf-8"),
                filename=f"{file_stem}.csv",
                mimetype="text/csv",
                label="Export CSV",
            ),
            mo.download(
                _tsv_txt.encode("utf-8"),
                filename=f"{file_stem}.tsv",
                mimetype="text/tab-separated-values",
                label="Export TSV (Excel/Sheets)",
            ),
            mo.download(
                _json_txt.encode("utf-8"),
                filename=f"{file_stem}.json",
                mimetype="application/json",
                label="Export JSON",
            ),
        ]
        if raw_trials_df is not None and raw_trials_df.height > 1:
            _dl_buttons.append(
                mo.download(
                    lambda _d=raw_trials_df: _d.write_csv().encode("utf-8"),
                    filename=f"{file_stem}_per_trial.csv",
                    mimetype="text/csv",
                    label=f"Export per-trial CSV ({raw_trials_df.height} rows)",
                )
            )

        _copy_accordion = mo.accordion(
            {
                f"Copy all {df.height} rows (TSV for Excel/Sheets, CSV, or Markdown — click Copy icon on code block)": mo.ui.tabs(
                    {
                        "TSV (Excel / Google Sheets)": mo.md(f"```tsv\n{_tsv_txt}```"),
                        "CSV": mo.md(f"```csv\n{_csv_txt}```"),
                        "Markdown": mo.md(f"```markdown\n{_md_txt}\n```"),
                    }
                )
            }
        )
        return mo.vstack(
            [
                mo.md(title_md),
                mo.hstack(_dl_buttons, justify="start", gap=0.75, wrap=True),
                mo.ui.table(df, selection=None, page_size=25, show_download=True, show_search=True),
                _copy_accordion,
            ]
        )

    _allowed_mods = set(modality_picker.value) if modality_picker.value is not None else set()
    _preset_choice = str(preset_picker.value)

    if n_trials == 0:
        feature_table_df = pl.DataFrame()
        _table_view = mo.md("## 3. Features\n*No selected data to summarize.*")
    elif is_single_trial and _preset_choice != "harmonized" and single_cop_data is None:
        # Audit #22: Do not silently fall through to harmonized COP columns when a COP preset is selected on a CoM-only trial!
        _rid_na = str(selected_df["record_id"][0])
        feature_table_df = pl.DataFrame()
        _table_view = mo.vstack(
            [
                mo.md(f"## 3. Feature Values — Single Trial (`{_rid_na}`, preset: `{_preset_choice}`)"),
                mo.callout(
                    mo.md(
                        f"The on-demand **`{_preset_choice}`** preset computes Center-of-Pressure (COP) features, "
                        f"which are unavailable for CoM-only recording `{_rid_na}` (`has_cop = False`). "
                        "Switch **Feature set (single-trial mode)** to **Precomputed harmonized features** "
                        "to inspect its kinematic `CoM` and `COGv` features."
                    ),
                    kind="warn",
                ),
            ]
        )
    elif is_single_trial and _preset_choice != "harmonized" and single_cop_data is not None:
        # Compute chosen literature preset directly on the single trial's COP signal
        _extra_kw: dict[str, Any] = {}
        if _preset_choice == "yamamoto15":
            # Respect upstream-centered datasets (e.g. boari21) via public windowing helper (X-11)
            _centered_ds = windowing.upstream_centered_datasets()
            if single_cop_data["dataset"] not in _centered_ds:
                _extra_kw["raw_cop_mean_ml"] = single_cop_data["raw_cop_mean_ml"]
                _extra_kw["raw_cop_mean_ap"] = single_cop_data["raw_cop_mean_ap"]
        _fdict = ihds.compute_features(
            single_cop_data["ml"],
            single_cop_data["ap"],
            single_cop_data["fs"],
            preset=_preset_choice,  # type: ignore[arg-type]
            **_extra_kw,
        )
        _rows_single: list[dict[str, Any]] = []
        for _col, _raw_val in _fdict.items():
            _info = describe_feature(_col)
            _cnum = _assign_ref_num(_info["reference_key"])
            _info["citation_num"] = _cnum
            displayed_feature_infos.append(_info)
            _fval = float(_raw_val) if (_raw_val is not None and math.isfinite(float(_raw_val))) else None
            _rows_single.append(
                {
                    "Feature": f"{_info['name']} [{_cnum}]",
                    "Column": _col,
                    "Modality": _info["modality"],
                    "Unit": _info["unit"],
                    "Value": round(_fval, 4) if _fval is not None else None,
                }
            )
        feature_table_df = pl.DataFrame(_rows_single)
        _table_view = _build_table_section(
            f"## 3. Feature Values — Single Trial (`{single_cop_data['record_id']}`, preset: `{_preset_choice}`)\n"
            f"Showing **{feature_table_df.height}** features with numbered references `[n]` (see glossary below).",
            feature_table_df,
            f"ihds_features_{single_cop_data['record_id']}_{_preset_choice}",
        )
    else:
        # Precomputed harmonized features across selected modalities
        if not _allowed_mods:
            # Audit #22: Honor an empty modality selection instead of silently restoring all four modalities
            feature_table_df = pl.DataFrame()
            _table_view = mo.vstack(
                [
                    mo.md("## 3. Features"),
                    mo.callout(
                        mo.md(
                            "No feature modalities are selected in **Feature modalities to display**. "
                            "Select one or more of `COP`, `COGv`, `CoM`, or `GRF` above to display features."
                        ),
                        kind="info",
                    ),
                ]
            )
        else:
            _fcols = [
                _c
                for _c in selected_df.columns
                if ihds.get_feature_metadata(_c) is not None and describe_feature(_c)["modality"] in _allowed_mods
            ]
            if is_single_trial:
                _row0 = selected_df.row(0, named=True)
                _rows_one: list[dict[str, Any]] = []
                for _col in _fcols:
                    _info = describe_feature(_col)
                    _cnum = _assign_ref_num(_info["reference_key"])
                    _info["citation_num"] = _cnum
                    displayed_feature_infos.append(_info)
                    _raw_v = _row0.get(_col)
                    _fval = float(_raw_v) if (_raw_v is not None and math.isfinite(float(_raw_v))) else None
                    _rows_one.append(
                        {
                            "Feature": f"{_info['name']} [{_cnum}]",
                            "Column": _col,
                            "Modality": _info["modality"],
                            "Unit": _info["unit"],
                            "Value": round(_fval, 4) if _fval is not None else None,
                        }
                    )
                feature_table_df = pl.DataFrame(_rows_one)
                _table_view = _build_table_section(
                    f"## 3. Feature Values — Single Trial (`{_row0['record_id']}`)\n"
                    f"Showing **{feature_table_df.height}** harmonized features with numbered references `[n]` (see glossary below).",
                    feature_table_df,
                    f"ihds_features_{_row0['record_id']}",
                )
            else:
                _rows_multi: list[dict[str, Any]] = []
                for _col in _fcols:
                    _info = describe_feature(_col)
                    _cnum = _assign_ref_num(_info["reference_key"])
                    _info["citation_num"] = _cnum
                    displayed_feature_infos.append(_info)

                    _s_clean = selected_df[_col].drop_nulls()
                    _arr = _s_clean.to_numpy().astype(np.float64) if _s_clean.len() > 0 else np.array([], dtype=np.float64)
                    _arr = _arr[np.isfinite(_arr)]
                    _n_obs = int(_arr.size)
                    if _n_obs == 0:
                        _mean_v = _sd_v = _med_v = _iqr_v = _min_v = _max_v = None
                    elif _info["is_signed_angle"]:
                        # Axial 180-deg circular mean for signed orientation angles
                        _mean_v = axial_mean_deg(_arr)
                        _sd_v = None
                        _med_v = None
                        _iqr_v = None
                        _min_v = float(np.min(_arr))
                        _max_v = float(np.max(_arr))
                    else:
                        _mean_v = float(np.mean(_arr))
                        _sd_v = float(np.std(_arr, ddof=1)) if _n_obs >= 2 else None
                        _q25, _med_v, _q75 = (float(_x) for _x in np.percentile(_arr, [25.0, 50.0, 75.0]))
                        _iqr_v = _q75 - _q25
                        _min_v = float(np.min(_arr))
                        _max_v = float(np.max(_arr))

                    _rows_multi.append(
                        {
                            "Feature": f"{_info['name']} [{_cnum}]",
                            "Column": _col,
                            "Modality": _info["modality"],
                            "Unit": _info["unit"],
                            "N": _n_obs,
                            "Mean": round(_mean_v, 4) if _mean_v is not None else None,
                            "SD": round(_sd_v, 4) if _sd_v is not None else None,
                            "Median": round(_med_v, 4) if _med_v is not None else None,
                            "IQR": round(_iqr_v, 4) if _iqr_v is not None else None,
                            "Min": round(_min_v, 4) if _min_v is not None else None,
                            "Max": round(_max_v, 4) if _max_v is not None else None,
                        }
                    )
                feature_table_df = pl.DataFrame(_rows_multi)
                _raw_meta_cols = [
                    _c
                    for _c in ("record_id", "dataset", "subject_id", "clinical_group", "health_status", "age_years", "sex", "vision", "surface", "condition_raw", "duration_s")
                    if _c in selected_df.columns
                ]
                _raw_export_df = selected_df.select(_raw_meta_cols + _fcols)
                _cherian_note = (
                    "\n\n> **Note on archived `cherian26` clinical label:** In frozen harmonized `v1.0.0`, "
                    "`cherian26` (`48` epochs, `6` subjects) carries archived `clinical_group = 'healthy'` "
                    "even though formal health screening was undocumented; derived `health_status` classifies "
                    "those epochs as `'unknown'`."
                    if selected_df.filter(
                        (pl.col("dataset") == "cherian26") & (pl.col("clinical_group") == "healthy")
                    ).height
                    > 0
                    else ""
                )
                _table_view = _build_table_section(
                    f"## 3. Feature Descriptive Statistics ({n_trials} Selected Trials)\n"
                    f"Showing **{feature_table_df.height}** features across selected modalities with numbered references `[n]`. "
                    "*Signed axial ellipse orientation angles (`*_ellipse_angle_deg`) report axial circular mean; SD/Median/IQR are left blank.*"
                    f"{_cherian_note}",
                    feature_table_df,
                    f"ihds_features_cohort_{n_trials}_trials",
                    raw_trials_df=_raw_export_df,
                )
    _table_view
    return displayed_feature_infos, feature_table_df, ref_to_num


@app.cell(hide_code=True)
def _(REFERENCE_CATALOG, displayed_feature_infos, n_trials, ref_to_num, selected_df):
    # Section 4: Bottom-of-page Detailed Feature Glossary, Numbered References & Cohort Attribution
    if not displayed_feature_infos:
        _footer_view = mo.md("")
    else:
        _glossary_lines = [
            "---",
            "## 4. Detailed Feature Descriptions & References",
            "",
            "### Feature Glossary",
            "",
        ]
        for _info in displayed_feature_infos:
            _flags: list[str] = []
            if _info["unit"]:
                _flags.append(f"unit: `{_info['unit']}`")
            if _info["duration_sensitive"]:
                _flags.append("duration-sensitive")
            if _info["fs_sensitive"]:
                _flags.append("sampling-rate-sensitive")
            if _info["min_duration_s"] is not None:
                _flags.append(f"min duration ≥ {_info['min_duration_s']:g} s")
            _meta_tag = f" *({', '.join(_flags)})*" if _flags else ""
            _glossary_lines.append(
                f"- **{_info['name']} [{_info['citation_num']}]** (`{_info['column']}`){_meta_tag}: {_info['description']}"
            )

        _ref_lines = ["", "### Methodological References", ""]
        for _ref_key, _num in sorted(ref_to_num.items(), key=lambda kv: kv[1]):
            _full_ref = REFERENCE_CATALOG.get(_ref_key, _ref_key)
            _ref_lines.append(f"[{_num}] {_full_ref}")
            _ref_lines.append("")

        _blocks = [mo.md("\n".join(_glossary_lines + _ref_lines))]
        if n_trials > 0:
            _cohort_cite = ihds.cite(selected_df)
            _blocks.append(
                mo.accordion(
                    {
                        "How to cite the selected dataset(s) ('Cite Both')": mo.md(_cohort_cite),
                    }
                )
            )
        _footer_view = mo.vstack(_blocks)
    _footer_view
    return


if __name__ == "__main__":
    app.run()
