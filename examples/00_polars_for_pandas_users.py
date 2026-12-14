# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
#     "ihds_balance @ https://raw.githubusercontent.com/BMClab/ihds_balance/main/notebook-assets/sha256/db7980f9eab68dd2575adbd21529bd63fb3b738327a0be3bec26706087f14342/ihds_balance-0.3.1-py3-none-any.whl#sha256=db7980f9eab68dd2575adbd21529bd63fb3b738327a0be3bec26706087f14342",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="00 — Accessing IHDS Balance with Polars (for pandas Users)")

with app.setup:
    import marimo as mo
    import numpy as np
    import polars as pl

    import ihds_balance as ihds


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # 00 — Accessing `ihds_balance` with Polars (Pandas-Style Guide)

    If you are used to **pandas** DataFrames and prefer DataFrame methods over SQL / DuckDB,
    everything in `ihds_balance` is exposed directly as **Polars** DataFrames (`pl.DataFrame`)
    and LazyFrames (`pl.LazyFrame`)—no SQL required.

    ### Quick pandas ↔ Polars Translation

    | Task | pandas | Polars (`ihds_balance`) |
    |---|---|---|
    | Load Parquet file | `pd.read_parquet("features.parquet")` | `pl.read_parquet("features.parquet")` or `h.features` |
    | Lazy scan (large signals) | *(loads full file in RAM)* | `pl.scan_parquet("cop_signals.parquet")` or `h.cop_signals` |
    | Peek / summary | `df.head()`, `df.shape`, `df.describe()` | `df.head()`, `df.shape`, `df.describe()` |
    | Select columns | `df[["dataset", "vision", "cop_mean_vel_2d"]]` | `df.select(["dataset", "vision", "cop_mean_vel_2d"])` |
    | Filter rows | `df[(df["age_years"] >= 60) & (df["vision"] == "open")]` | `df.filter((pl.col("age_years") >= 60) & (pl.col("vision") == "open"))` |
    | Merge tables | `pd.merge(feat, rec[["record_id", "has_grf_3d"]], on="record_id", how="left")` | `feat.join(rec.select(["record_id", "has_grf_3d"]), on="record_id", how="left")` |
    | New column | `df["vel_cm_s"] = df["cop_mean_vel_2d"] / 10` | `df.with_columns((pl.col("cop_mean_vel_2d") / 10).alias("vel_cm_s"))` |
    | Groupby summary | `df.groupby(["dataset", "vision"])["cop_mean_vel_2d"].median()` | `df.group_by(["dataset", "vision"]).agg(pl.col("cop_mean_vel_2d").median())` |
    | Pivot table | `df.pivot_table(index="dataset", columns="vision", values=...)` | `df.pivot(on="vision", index="dataset", values=..., aggregate_function="median")` |
    | NumPy array | `df["cop_ap"].to_numpy()` | `df["cop_ap"].to_numpy()` |
    | Convert to pandas | *(already pandas)* | `df.to_pandas()` *(optional, requires `pandas` + `pyarrow`)* |
    """)
    return


@app.cell
def _():
    # 1. Load tables as ordinary Polars DataFrames (from local checkout, local cache, or Zenodo)
    h = ihds.load_harmonized()
    subjects = h.subjects  # pl.DataFrame (747 rows)
    records = h.records    # pl.DataFrame (5,313 rows)
    features = h.features  # pl.DataFrame (5,313 rows x 101 cols; already includes age_years, sex, duration_s, pool_include)

    # Tip: if you downloaded the files with scripts/download_harmonized.py into ./ihds_harmonized/,
    # you can also read them directly with pure Polars (no ihds_balance helper required):
    #   subjects = pl.read_parquet("ihds_harmonized/subjects.parquet")
    #   features = pl.read_parquet("ihds_harmonized/features.parquet")
    #   cop_lazy = pl.scan_parquet("ihds_harmonized/cop_signals.parquet")

    mo.md(
        f"- `subjects.shape`: `{subjects.shape}`\n"
        f"- `records.shape`: `{records.shape}`\n"
        f"- `features.shape`: `{features.shape}`"
    )
    return features, h, records, subjects


@app.cell
def _(subjects):
    # 2. Inspecting DataFrames: .head(), .columns, .null_count(), .group_by().agg()
    age_sex_counts = (
        subjects.select(["dataset", "age_years", "sex", "clinical_group"])
        .group_by("dataset")
        .agg(
            [
                pl.len().alias("n_subjects"),
                pl.col("age_years").mean().round(1).alias("mean_age"),
                pl.col("age_years").null_count().alias("missing_age"),
                pl.col("sex").null_count().alias("missing_sex"),
            ]
        )
        .sort("n_subjects", descending=True)
    )
    age_sex_counts.head(10)
    return (age_sex_counts,)


@app.cell
def _(features, records, subjects):
    # 3. Joining only non-overlapping columns (pandas: pd.merge) + filtering rows + derived columns
    #    Note: features.parquet already carries age_years, sex, height_m, mass_kg, duration_s, and pool_include.
    #    Here we join modality availability flags from records and source_subject_id from subjects cleanly.
    df = (
        features.join(
            records.select(["record_id", "native_fs_hz", "has_cop_2d", "has_grf_3d"]),
            on="record_id",
            how="left",
        )
        .join(
            subjects.select(["subject_id", "source_subject_id"]),
            on="subject_id",
            how="left",
        )
        .filter(
            (pl.col("pool_include") == True)  # noqa: E712
            & (pl.col("vision") == "open")
            & (pl.col("surface") == "rigid")
            & (pl.col("age_years") >= 60.0)
        )
        .with_columns(
            [
                # Derived columns (pandas: df["vel_cm_s"] = df["cop_mean_vel_2d"] / 10.0)
                (pl.col("cop_mean_vel_2d") / 10.0).alias("cop_mean_vel_cm_s"),
                (pl.col("cop_ellipse_area_95") / 100.0).alias("cop_ellipse_area_cm2"),
            ]
        )
        .select(
            [
                "record_id",
                "dataset",
                "subject_id",
                "source_subject_id",
                "age_years",
                "sex",
                "clinical_group",
                "duration_s",
                "native_fs_hz",
                "has_grf_3d",
                "cop_mean_vel_cm_s",
                "cop_ellipse_area_cm2",
            ]
        )
        .sort(["dataset", "record_id"])
    )
    df.head(10)
    return (df,)


@app.cell
def _(features):
    # 4. Groupby aggregations & pivoting (pandas: df.groupby(...).agg(...) and df.pivot_table(...))
    by_vision = (
        features.filter(
            (pl.col("pool_include") == True)  # noqa: E712
            & (pl.col("surface") == "rigid")
            & pl.col("vision").is_in(["open", "closed"])
            & pl.col("cop_mean_vel_2d").is_not_null()
        )
        .group_by(["dataset", "vision"])
        .agg(pl.col("cop_mean_vel_2d").median().round(2).alias("median_vel_mm_s"))
        .pivot(on="vision", index="dataset", values="median_vel_mm_s")
        .sort("dataset")
    )
    by_vision
    return (by_vision,)


@app.cell
def _(df, h):
    # 5. Pulling time-series signals lazily for ONLY the trials you need (predicate pushdown!)
    #    Pass record_ids directly to h.signals(...) so both desktop Polars and browser/Pyodide
    #    DuckDB push the filter down to Parquet row groups instead of scanning all 37.8M rows.
    selected_ids = df.select("record_id").head(3).to_series().to_list()

    cop_subset = (
        h.signals("cop", lazy=True, record_ids=selected_ids)  # row-group predicate pushdown
        .select(["record_id", "sample", "time", "cop_ml", "cop_ap"])
        .sort(["record_id", "sample"])
        .collect()                                            # now a normal eager pl.DataFrame!
    )

    # 6. Extracting a single trial into NumPy arrays (identical to pandas .to_numpy())
    first_id = selected_ids[0]
    one_trial = cop_subset.filter(pl.col("record_id") == first_id)
    time_s = one_trial["time"].to_numpy()
    cop_ml = one_trial["cop_ml"].to_numpy()
    cop_ap = one_trial["cop_ap"].to_numpy()
    dur_s = len(time_s) / 100.0  # canonical harmonized duration (N / fs at 100 Hz)

    # Optional: if you have pandas installed and need a pandas DataFrame for a downstream library:
    #   pdf = one_trial.to_pandas()
    #   features_pdf = df.to_pandas()

    mo.md(
        f"Loaded **{cop_subset.height:,}** signal samples for {len(selected_ids)} trials.\n\n"
        f"Trial `{first_id}` NumPy shapes: `time_s={time_s.shape}`, `cop_ml={cop_ml.shape}`, `cop_ap={cop_ap.shape}` "
        f"(canonical duration `N/fs = {dur_s:.2f} s`, `SD_AP={float(np.std(cop_ap, ddof=1)):.2f} mm`)."
    )
    return cop_ap, cop_ml, cop_subset, dur_s, first_id, one_trial, selected_ids, time_s


if __name__ == "__main__":
    app.run()
