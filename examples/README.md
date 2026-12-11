# IHDS Balance Example Notebooks

Interactive [marimo](https://marimo.io) notebooks demonstrating data access, cohort filtering, duration windowing, literature feature presets, multi-dataset IPD pooling, and an interactive standing-balance explorer.

Each published page includes the executed cell outputs alongside the source code (except app-style `05_interactive_balance_explorer.py`, which hides code by default) and interactive options in marimo's top banner:

- **Edit in browser** opens an editable WebAssembly (Pyodide) notebook directly on GitHub Pages.
- **marimo.app** launches the notebook in the hosted [marimo.app](https://marimo.app) WebAssembly editor.
- **Run or Edit** (or **molab** on app pages) opens local `uv` / `pip` / `conda` launch commands, download/copy actions, and [molab](https://molab.marimo.io) cloud execution against the full Zenodo release.

To run locally from the repository root (`notebooks 03–06` require `uv sync --extra plot`):

```sh
# Open interactively in the marimo editor
uv run marimo edit examples/05_interactive_balance_explorer.py

# Launch as a clean app (UI only)
uv run marimo run examples/05_interactive_balance_explorer.py

# Execute as a plain Python script
uv run python examples/01_quickstart_and_filtering.py
```

Local runs automatically use `data/harmonized/` or `./ihds_harmonized/` when present, and otherwise read the pinned Harmonized Standing Balance release directly from Zenodo (`10.5281/zenodo.25021565`).

| Notebook | What it shows |
|---|---|
| [00_polars_for_pandas_users.py](00_polars_for_pandas_users.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/00_polars_for_pandas_users.html)) | Side-by-side pandas ↔ Polars guide for filtering, joining, grouping, lazy signal reads, and NumPy/pandas conversion |
| [01_quickstart_and_filtering.py](01_quickstart_and_filtering.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/01_quickstart_and_filtering.html)) | Discovering all 26 Zenodo datasets, cohort filtering by age/sex/health/condition, integrated covariates, SO(3) frame rotation, and "Cite Both" BibTeX |
| [02_duration_windowing_and_cohorts.py](02_duration_windowing_and_cohorts.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/02_duration_windowing_and_cohorts.html)) | Equal-duration windowing (`20 s` / `30 s` / `60 s`), matched-duration cohort comparisons, and paired within-subject Romberg & surface ratios |
| [03_quijoux_yamamoto_and_nonlinear.py](03_quijoux_yamamoto_and_nonlinear.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/03_quijoux_yamamoto_and_nonlinear.html)) | Literature presets (`prieto96`, `quijoux21`, `yamamoto15`, `nonlinear`), `FEATURE_METADATA`, unit conversion, and diagnostic plots |
| [04_pooling_and_lodo_benchmark.py](04_pooling_and_lodo_benchmark.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/04_pooling_and_lodo_benchmark.html)) | Overlap-purged LODO CV, REML + HKSJ CINeMA-inspired confidence assessment, matched-duration heterogeneity, forest plots, and exploratory age-decade bands *(for interactive re-execution of the 482-trial signal windowing cell, **molab** or local Python is recommended over browser WASM)* |
| [05_interactive_balance_explorer.py](05_interactive_balance_explorer.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/05_interactive_balance_explorer.html)) | Interactive multi-dataset & subject/metadata explorer with single-trial COP stabilogram/time-series plots, cohort descriptive statistics, numbered `[n]` feature citations, and a detailed bottom-of-page glossary & reference list |
| [06_protocol_instruction_and_foot_placement.py](06_protocol_instruction_and_foot_placement.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/06_protocol_instruction_and_foot_placement.html)) | Structured 26-dataset quiet-standing protocol metadata table (verbal instruction & foot placement), equal-duration (`30 s` / `20 s`) meta-regression with BH-FDR and verified-axis sensitivities, and LODO vs. LOLO vs. naive 5-fold CV logistic regression & CART analysis *(for interactive re-execution of multi-dataset signal windowing, **molab** or local Python is recommended over browser WASM)* |
