# IHDS Balance

**Integration and harmonization of open datasets on human balance during quiet standing.**

[![Zenodo Community](https://img.shields.io/badge/Zenodo-ihds--balance-blue?logo=zenodo)](https://zenodo.org/communities/ihds-balance)
[![Harmonized Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25021565.svg)](https://doi.org/10.5281/zenodo.25021565)
[![Catalog Index DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25175215.svg)](https://doi.org/10.5281/zenodo.25175215)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25180361.svg)](https://doi.org/10.5281/zenodo.25180361)
[![CI](https://github.com/BMClab/ihds_balance/actions/workflows/ci.yml/badge.svg)](https://github.com/BMClab/ihds_balance/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white)](pyproject.toml)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![Harmonized Data: CC-BY-4.0](https://img.shields.io/badge/Harmonized%20Data-CC--BY--4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

---

**IHDS Balance** is an open-access, reproducible collection of human quiet-standing postural balance datasets paired with a Python analysis toolkit (`ihds_balance`). It brings together **26 permissively licensed open datasets** across healthy lifespan and clinical populations in standardized Parquet format, and provides a **17-dataset harmonized release** (`747` subject rows / `745` with retained records / `736` known unique canonical participants after confirmed overlap deduplication, `5,313` standing records: `5,265` trials + `48` epochs) on a single canonical coordinate frame, sampling rate, and feature table—ready to query from Python (Polars / DuckDB), R, or MATLAB.

- [Overview & Published Releases](#overview)
- [Quickstart (Python, Direct Download, DuckDB, R & MATLAB)](#quickstart)
- [Python Analysis Toolkit & Tutorials](#analysis-toolkit--tutorials)
- [How to Cite](#how-to-cite)
- [Included Datasets (26 Integrated, 17 Harmonized)](#included-datasets)
- [Inclusion Criteria, Data Standards & QC](#inclusion-criteria-data-standards--quality-control)
- [Repository Layout, Rebuilding & Contributing](#repository-layout--reproducibility)
- [Authors, Licensing & Acknowledgments](#authors-licensing--acknowledgments)

---

## Overview

**IHDS Balance** is organized into four complementary parts spanning Zenodo (archival data releases) and GitHub (installable toolkit, documentation, and reproducibility artifacts):

1. **Integrated Data (Zenodo — 26 datasets · `15.65 GB` · `145` Parquet tables · `586.8M` rows):** one flat Zenodo record per dataset containing typed, integrity-checked, dataset-prefixed Parquet tables (`<dataset>__trials.parquet`, `<dataset>__<modality>.parquet`, `<dataset>__sources.parquet`, and `<dataset>__subjects.parquet` where participant metadata is separate from trials) plus a [`readdata`](https://github.com/demotu/readdata)-compatible `metadata.json` manifest. Measured signal values are preserved unchanged; native sampling rates, units, coordinate conventions, standardized quality-control flags (`QC-1`), and auxiliary modalities (sEMG, kinematics, eye-tracking, plantar pressure grids, respiration) are retained under each dataset's original permissive license, with documented Option-A privacy minimization of sensitive metadata ([catalog/public_privacy_policy.json](catalog/public_privacy_policy.json)).
2. **Harmonized Data (Zenodo — 17 uniform-sampling datasets · `747` subject rows [`745` with records, `736` known unique participants after confirmed overlap deduplication] · `5,313` records [`5,265` trials + `48` epochs; `5,295` `pool_include`] · `0.67 GB`):** a single `CC-BY-4.0` compilation on Zenodo ([10.5281/zenodo.25021565](https://doi.org/10.5281/zenodo.25021565), while constituent datasets retain their original permissive licenses) mapping all quiet-standing datasets meeting T ≥ 20 s and f_s ≥ 20 Hz onto one canonical right-handed frame (`X = ML right+`, `Y = AP anterior+`, `Z = V up+`, force `on_participant`), standardized `100 Hz` time series (`cop_signals.parquet`, `grf_signals.parquet`, `com_signals.parquet`; 4th-order zero-phase `10 Hz` Butterworth low-pass filter applied where not already upstream-filtered at ≤ 10 Hz — `1,521` newly filtered, `3,392` retained upstream `10 Hz`, `330` retained upstream `7.94 Hz`, `70` non-COP — with horizontal signals demeaned and vertical `grf_v` retaining its body-weight support-force mean), and a flat `101`-column per-trial feature table (`features.parquet` and `features.csv`). Parts 1 and 2 are tied together inside the `ihds-balance` Zenodo Community by a lightweight **Catalog & Release Index** ([10.5281/zenodo.25175215](https://doi.org/10.5281/zenodo.25175215)) listing all 27 child DOIs, SHA-256 digests, overlap metadata, and bibliography.
3. **Analysis & Curation Toolkit (`ihds_balance` Python package · `MIT`):** a standalone installable wheel ([src/ihds_balance/](src/ihds_balance/)) bundling registry snapshots for offline/remote use and providing both user-facing analysis tools (release-pinned loading, cohort filtering, duration windowing, 40+ flat postural sway features & literature presets, CINeMA/GRADE-inspired IPD confidence assessment, optional plotting, and automatic "Cite Both" BibTeX generation) and the parameterized curation/harmonization pipeline.
4. **Documentation & Supplementary Reproducibility Files (GitHub & Zenodo repository archive · `MIT`):** the 26 per-dataset integration notebooks ([notebooks/](notebooks/)), 7 interactive tutorial notebooks ([examples/](examples/)), machine-readable catalogs and registries ([catalog/](catalog/), [references.bib](references.bib)), automated test suites and cross-language/literature verification benchmarks ([tests/](tests/), [benchmarks/](benchmarks/)), and methodological documentation ([docs/harmonization_plan.md](docs/harmonization_plan.md), [docs/technical_choices.md](docs/technical_choices.md), [docs/privacy_review.md](docs/privacy_review.md), [docs/zenodo_publishing_plan.md](docs/zenodo_publishing_plan.md), [docs/protocol_effects_analysis.md](docs/protocol_effects_analysis.md)).

### Published Zenodo Releases

All data releases (`v1.0.0` / `v1.1.0`) are publicly archived under the **[`ihds-balance` Zenodo Community](https://zenodo.org/communities/ihds-balance)** (`28` data records total), with exact upstream licenses and DataCite `IsDerivedFrom` / `HasPart` / `IsPartOf` provenance recorded in [catalog/zenodo_releases.json](catalog/zenodo_releases.json):

| Release | Scope & Contents | License | Version DOI | Concept DOI |
|---|---|---|---|---|
| **Harmonized Standing Balance Dataset** (`v1.1.0`) | 17 datasets, 747 subject rows (`745` with retained records, `736` known unique canonical participants), 5,313 records (`5,295` `pool_include`), `features.parquet` + `features.csv` (101 columns) + `100 Hz` COP/GRF/CoM signals (`0.67 GB`) | `CC-BY-4.0` (compilation; original licenses retained) | [10.5281/zenodo.25021565](https://doi.org/10.5281/zenodo.25021565) | [10.5281/zenodo.24983198](https://doi.org/10.5281/zenodo.24983198) |
| **Catalog & Release Index** (`v1.2.0`) | `catalog.json` (all 27 child DOIs & SHA-256s), `datasets.json`, `protocol_metadata.json`, `references.bib`, `participant_overlap.json`, `public_privacy_policy.json` | `CC-BY-4.0` | [10.5281/zenodo.25175215](https://doi.org/10.5281/zenodo.25175215) | [10.5281/zenodo.24983930](https://doi.org/10.5281/zenodo.24983930) |
| **26 Integrated Public Datasets** (`v1.0.0` / `v1.1.0`) | One flat Zenodo record per dataset (`15.65 GB`, `197` files), preserving native sampling rates and auxiliary modalities | Original (`17 CC-BY-4.0`, `7 CC0-1.0`, `2 ODC-BY-1.0`) | See [Included datasets](#included-datasets) | See [zenodo_releases.json](catalog/zenodo_releases.json) |
| **Software & Pipeline Repository** (`v0.3.1`) | `ihds_balance` Python package, 26 integration notebooks, harmonization pipeline, benchmarks, tests, tutorial notebooks, and the manuscript analysis notebook | `MIT` | [10.5281/zenodo.25180361](https://doi.org/10.5281/zenodo.25180361) | [10.5281/zenodo.25022883](https://doi.org/10.5281/zenodo.25022883) |

---

## Quickstart

For most users, the **[Harmonized Standing Balance Dataset](https://doi.org/10.5281/zenodo.25021565)** (`~671 MB` full record, or `~7 MB` for `features.csv` alone) is the only download needed. No local raw datasets or rebuilds are required.

### Install the Python toolkit

Requires Python `>= 3.12`. Install directly from GitHub:

```sh
pip install "git+https://github.com/BMClab/ihds_balance.git"

# With optional matplotlib plotting helpers:
pip install "ihds_balance[plot] @ git+https://github.com/BMClab/ihds_balance.git"
```

Or inside a cloned repository using [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/BMClab/ihds_balance.git
cd ihds_balance
uv sync                 # installs toolkit + dev/pytest + marimo notebooks
uv sync --extra plot    # also installs matplotlib for ihds_balance.plotting
```

### Option 1 — Python with `ihds_balance` & Polars (pandas-style DataFrames)

Load the harmonized tables directly as Polars DataFrames (`load_harmonized()` automatically uses a local checkout, local `./ihds_harmonized/` folder, or local cache if present, and otherwise streams remotely from Zenodo `25021565`; pass `download=True` to download and checksum-verify files into the local cache). Because `features.parquet` already includes subject demographics (`age_years`, `sex`, `height_m`, `mass_kg`, `clinical_group`, `duration_s`, `pool_include`), filtering needs no join; join `records` only when you need modality/sampling metadata. See [examples/00_polars_for_pandas_users.py](examples/00_polars_for_pandas_users.py) for a complete pandas ↔ Polars walkthrough:

```python
import polars as pl
import ihds_balance as ihds

h = ihds.load_harmonized()  # local/cache if present, else streams from Zenodo (pass download=True to cache & verify)

# Standard DataFrame operations (filtering, optional join, groupby) — no SQL needed
older_eo = (
    h.features
    .join(h.records.select(["record_id", "has_cop_2d", "has_grf_3d"]), on="record_id", how="left")
    .filter(
        pl.col("pool_include")
        & (pl.col("age_years") >= 60)
        & (pl.col("vision") == "open")
        & (pl.col("surface") == "rigid")
    )
)
summary = older_eo.group_by("dataset").agg(pl.col("cop_mean_vel_2d").median().alias("med_vel_mm_s"))

# Pull time-series lazily for only the trials you want (predicate pushdown into Parquet row groups)
rids = older_eo["record_id"].head(3).to_list()
cop = h.cop_signals.filter(pl.col("record_id").is_in(rids)).collect()
cop_ap_np = cop.filter(pl.col("record_id") == rids[0])["cop_ap"].to_numpy()
# Optional: pdf = older_eo.to_pandas()  # if pandas is installed
```

*(If you downloaded the files locally with Option 2 into `./ihds_harmonized/`, you can also read them directly with `pl.read_parquet("ihds_harmonized/features.parquet")` and `pl.scan_parquet("ihds_harmonized/cop_signals.parquet")` without installing `ihds_balance`.)*

### Option 2 — Direct download (browser, script, or `curl`)

- **Browser:** open [zenodo.org/records/25021565](https://zenodo.org/records/25021565) and download only the files you need (`features.csv`, ~7 MB, for the flat feature table; full record ~671 MB).
- **One-command verified downloader** (Python standard library only; verifies sizes and MD5 checksums, skips intact files):

```sh
python3 scripts/download_harmonized.py                    # all files -> ./ihds_harmonized/
python3 scripts/download_harmonized.py --only features.csv,features.parquet
python3 scripts/download_harmonized.py --dry-run          # list files without downloading
```

- **Direct `curl`:**

```sh
curl -L -o features.csv "https://zenodo.org/api/records/25021565/files/features.csv/content"
curl -L -o features.parquet "https://zenodo.org/api/records/25021565/files/features.parquet/content"
```

### Option 3 — Remote SQL queries with `readdata` + DuckDB (HTTP range reads)

Query any published integrated or harmonized Zenodo record remotely without downloading the full archive first (`Release.verify()` applies to local downloads via `Release.local("ihds_harmonized")`, not remote records):

```python
import polars as pl
from readdata import Release

rel = Release.zenodo("25021565")  # pinned Harmonized Standing Balance release (v1.1.0)

# DuckDB handles HTTP range reads across all table sizes
with rel.connect() as con:
    print(con.sql("""
        SELECT dataset, vision, surface, count(*) AS n
        FROM records
        WHERE pool_include
        GROUP BY ALL ORDER BY n DESC LIMIT 10
    """).fetchall())

# Polars lazy HTTP range read on signal tables (>= 256 KiB)
cop_preview = rel.lazyframe("cop_signals").limit(10).collect()

# For small metadata tables (< 256 KiB), use rel.connect() or open_resource()
with rel.open_resource("subjects") as fh:
    subjects = pl.read_parquet(fh)
```

### Option 4 — R (`arrow` / `dplyr`) and MATLAB (`parquetread`)

All Parquet files use Parquet v1 pages, `zstd` compression, and IEEE `float64` (tested in Dec 2026 on pre-rename `santos16` Parquet fixtures in R 4.5.3 `arrow`/`nanoparquet`/`duckdb` and MATLAB R2026b Update 2 `parquetread`). After downloading into `./ihds_harmonized/` with Option 2:

```r
# R (install.packages(c("arrow", "dplyr")))
library(arrow)
library(dplyr)

features <- read_parquet("ihds_harmonized/features.parquet")
older_eo <- features |>
  filter(pool_include, age_years >= 60, vision == "open", surface == "rigid")

# Lazy filtered read of one trial from cop_signals.parquet (predicate pushdown, low RAM)
rid <- older_eo$record_id[1]
cop <- open_dataset("ihds_harmonized/cop_signals.parquet") |>
  filter(record_id == rid) |>
  collect()
```

```matlab
% MATLAB (native Parquet v1 + zstd support; verified on R2026b Update 2)
features = parquetread("ihds_harmonized/features.parquet");
older_eo = features( ...
    features.pool_include & features.age_years >= 60 & ...
    features.vision == "open" & features.surface == "rigid", :);

% Filtered read of one trial from cop_signals.parquet using RowFilter
rid = older_eo.record_id(1);
rf = rowfilter("record_id");
cop = parquetread("ihds_harmonized/cop_signals.parquet", ...
    RowFilter = (rf.record_id == rid));
```

---

## Analysis Toolkit & Tutorials

Beyond data loading, `ihds_balance` provides a tested, zero-`pandas` analysis toolkit designed for reproducible multi-dataset balance studies:

| Module | Key Functions | Capabilities |
|---|---|---|
| **Data & Frames** ([data.py](src/ihds_balance/data.py)) | `load_harmonized`, `load_dataset`, `list_datasets`, `to_frame` | Release-pinned Zenodo/local/cache loading; exact SO(3) rotation from canonical `ML-AP-V` RHS to ISB, AMTI/Bertec/Kistler, or Kinect conventions |
| **Cohort Query & Splitting** ([query.py](src/ihds_balance/query.py)) | `select_cohort`, `filter_records`, `attach_integrated_covariates`, `aggregate_by_subject`, `subject_group_split`, `leave_one_dataset_out`, `cite`, `export_bibtex` | Age/sex/health/condition/duration filtering, single-task baseline selection (`baseline_only=True`), safe integrated covariate joins, overlap-aware subject splitting & LODO CV (`audiffren16` ↔ `bargiotas21` overlap guard), automatic "Cite Both" attribution |
| **Duration Windowing** ([windowing.py](src/ihds_balance/windowing.py)) | `slice_signals`, `compute_windowed_features` | Clock-validated equal-duration window extraction (`start`/`center`/`end` anchors, exact sample count) to remove recording-length bias in sway area, range, and path length |
| **Sway Features & Presets** ([features.py](src/ihds_balance/features.py)) | `compute_features`, `FEATURE_METADATA`, `romberg_quotient`, `surface_ratio`, `anthropometric_normalize`, `convert_feature_units`, plus 40+ flat single-feature functions | Literature presets (`core`, `prieto96` [Welch adaptation with optional `prieto_band_strict=True` for Prieto's 0.15–5 Hz band], `quijoux21` benchmarked against Quijoux Table 7 on `santos16`, `yamamoto15`, `nonlinear` SDA/DFA/SampEn/MSE, `all`), variant parameters, paired ratios, and complete metadata dictionary |
| **IPD Confidence Assessment** ([confidence.py](src/ihds_balance/confidence.py)) | `dataset_confidence_table`, `assess_cohort_confidence` | CINeMA/GRADE-inspired multi-dataset pooling diagnostics: REML + modified HKSJ 95% CI, 95% dataset-mean prediction interval, I², τ/σ_within, dominance, LODO sensitivity, indirectness, and direct-vs-indirect coherence |
| **Protocol Effects** ([protocol.py](src/ihds_balance/protocol.py)) | `protocol_table`, `build_subject_cohort`, `summarize_by_dataset`, `run_meta_contrast`, `leave_one_lab_out`, `analyze_protocol_effects` | Joins the 26-dataset protocol registry (instruction, foot placement, stance width) to equal-duration subject-level COP features and fits pre-specified single-moderator REML + modified HKSJ meta-regressions with Benjamini–Hochberg adjustment (exploratory between-study associations) |
| **Optional Plotting** ([plotting.py](src/ihds_balance/plotting.py)) | `plot_stabilogram`, `plot_sway_timeseries_psd`, `plot_sway_density`, `plot_sda`, `plot_cohort_forest`, `plot_normative_by_age` | Optional `matplotlib` visualizers (`[plot]` extra; never imported by core modules) |

### Interactive Tutorial Notebooks

Seven runnable [marimo](https://marimo.io) notebooks in [examples/](examples/) (also published as pre-executed HTML pages with **Edit in browser**, **molab**, and **marimo.app** links on [GitHub Pages](https://bmclab.github.io/ihds_balance/examples/)) walk through every workflow (run interactively with `uv run marimo edit examples/<file>` or as an app with `uv run marimo run examples/<file>`; `uv run python examples/<file>` runs a non-interactive smoke test without displaying marimo cell outputs; notebooks `03`–`06` require `uv sync --extra plot`):

1. [00_polars_for_pandas_users.py](examples/00_polars_for_pandas_users.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/00_polars_for_pandas_users.html)) — Side-by-side pandas ↔ Polars guide for filtering, joining, grouping, lazy signal reads, and NumPy/pandas conversion
2. [01_quickstart_and_filtering.py](examples/01_quickstart_and_filtering.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/01_quickstart_and_filtering.html)) — Loading the harmonized dataset, cohort filtering by age/sex/health/condition, integrated covariates, and automatic citations
3. [02_duration_windowing_and_cohorts.py](examples/02_duration_windowing_and_cohorts.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/02_duration_windowing_and_cohorts.html)) — Equal-duration slicing (`20 s` / `30 s`) and recomputing duration-sensitive features cleanly
4. [03_quijoux_yamamoto_and_nonlinear.py](examples/03_quijoux_yamamoto_and_nonlinear.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/03_quijoux_yamamoto_and_nonlinear.html)) *(requires `[plot]`)* — Literature feature presets (`prieto96`, `quijoux21`, `yamamoto15`, `nonlinear`) and diagnostic plots
5. [04_pooling_and_lodo_benchmark.py](examples/04_pooling_and_lodo_benchmark.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/04_pooling_and_lodo_benchmark.html)) *(requires `[plot]`)* — Multi-dataset pooling, CINeMA/GRADE confidence diagnostics, forest plots, and overlap-safe LODO cross-validation
6. [05_interactive_balance_explorer.py](examples/05_interactive_balance_explorer.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/05_interactive_balance_explorer.html)) *(requires `[plot]`)* — Interactive multi-dataset & subject/metadata explorer with single-trial COP stabilogram/time-series plots, cohort descriptive statistics, numbered `[n]` feature citations, and a bottom-of-page feature glossary & reference list
7. [06_protocol_instruction_and_foot_placement.py](examples/06_protocol_instruction_and_foot_placement.py) ([HTML](https://bmclab.github.io/ihds_balance/notebooks/06_protocol_instruction_and_foot_placement.html)) *(requires `[plot]`)* — Structured 26-dataset quiet-standing protocol metadata table (verbal instruction & foot placement), equal-duration (`30 s` / `20 s`) meta-regression, and LODO vs. naive CV logistic regression & CART analysis with figures

---

## How to Cite

IHDS Balance follows a **"Cite Both"** attribution policy: if you use the dataset or toolkit in published research, please cite **(1) IHDS Balance** (the manuscript, software repository, and/or specific Zenodo data release you used) **and (2) every original constituent study/dataset** included in your analysis. Machine-readable software metadata is also provided in [CITATION.cff](CITATION.cff) (compatible with GitHub's *"Cite this repository"* button).

### 1. Manuscript (submitted for publication)

> Duarte, M., & Watanabe, R. (submitted for publicationn). *IHDS Balance: an integrated and harmonized open resource for human quiet-standing balance.*

```bibtex
@unpublished{DuarteWatanabe_ihds_balance_ms,
  author = {Duarte, Marcos and Watanabe, Renato},
  title  = {IHDS Balance: an integrated and harmonized open resource for human quiet-standing balance},
  note   = {submitted for publication},
  year   = {2026},
  url    = {https://github.com/BMClab/ihds_balance}
}
```

### 2. Software Repository (Zenodo archive)

> Duarte, M., & Watanabe, R. (2026). *IHDS Balance: Integrated and Harmonized Standing Balance Dataset and Analysis Toolkit* (Version 0.3.1) [Computer software]. Zenodo. <https://doi.org/10.5281/zenodo.25180361> (Concept DOI: <https://doi.org/10.5281/zenodo.25022883>) · <https://github.com/BMClab/ihds_balance>

*(BibLaTeX `@software` / `@dataset` entries are shown below; for classic BibTeX, replace the entry type with `@misc`.)*

```bibtex
@software{ihds_balance_code,
  author    = {Duarte, Marcos and Watanabe, Renato},
  title     = {{IHDS Balance}: Integrated and Harmonized Standing Balance Dataset and Analysis Toolkit},
  version   = {0.3.1},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25180361},
  url       = {https://doi.org/10.5281/zenodo.25180361}
}
```

### 3. Published Data Releases (Zenodo `v1.1.0`)

Please cite the pinned **Version DOI** of the data release you analyzed (or the Concept DOI to refer to all versions):

- **Harmonized Standing Balance Dataset (`v1.1.0`):**
  > Duarte, M., & Watanabe, R. (2026). *IHDS Balance — Harmonized Standing Balance Dataset* (Version 1.1.0) [Data set]. Zenodo. <https://doi.org/10.5281/zenodo.25021565> (Concept DOI: <https://doi.org/10.5281/zenodo.24983198>)

- **Dataset Catalog and Release Index (`v1.2.0`):**
  > Duarte, M., & Watanabe, R. (2026). *IHDS Balance — Dataset Catalog and Release Index* (Version 1.2.0) [Data set]. Zenodo. <https://doi.org/10.5281/zenodo.25175215> (Concept DOI: <https://doi.org/10.5281/zenodo.24983930>)

```bibtex
@dataset{ihds_balance_harmonized,
  author    = {Duarte, Marcos and Watanabe, Renato},
  title     = {{IHDS Balance} --- Harmonized Standing Balance Dataset},
  version   = {1.1.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25021565},
  url       = {https://doi.org/10.5281/zenodo.25021565}
}

@dataset{ihds_balance_index,
  author    = {Duarte, Marcos and Watanabe, Renato},
  title     = {{IHDS Balance} --- Dataset Catalog and Release Index},
  version   = {1.2.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25175215},
  url       = {https://doi.org/10.5281/zenodo.25175215}
}
```

### 4. Original Constituent Datasets (Automatic Attribution)

Every analysis using subsets of IHDS Balance should also cite the original articles and data deposits of the datasets included. You can generate the exact attribution list and BibTeX entries automatically for any cohort or dataset list:

```python
import ihds_balance as ihds

h = ihds.load_harmonized()
cohort = ihds.select_cohort(h, age_range=(60, None), vision="open", surface="rigid")

print(ihds.cite(cohort))                           # formatted citations (IHDS Balance + constituent studies)
bibtex_str = ihds.export_bibtex(cohort)            # ready-to-paste BibTeX (with optional method presets)
```

All constituent dataset and accompanying article citations are also available directly in [references.bib](references.bib) (`47 entries`, CrossRef/DataCite-verified).

---

## Included Datasets

Status legend: **Integrated** = standardized into typed Parquet tables and published to Zenodo (`v1.0.0` / `v1.1.0`); **Harmonized** = included in the 17-dataset [Harmonized Standing Balance Dataset](https://doi.org/10.5281/zenodo.25021565); **Integrated only** = preserved in its published integrated Zenodo record (outside the uniform-sampling T ≥ 20 s, f_s ≥ 20 Hz quiet-standing harmonization criteria or auxiliary-modality paradigm).

| # | Dataset | Integrated Release (Notebook · Zenodo DOI) | Harmonization | Original Source / Reference |
|---:|---|---|---|---|
| 1 | `priplata03` | Integrated ([notebook](notebooks/priplata03_integration.py) · [10.5281/zenodo.24955357](https://doi.org/10.5281/zenodo.24955357)) | Integrated only | Priplata A.A., Niemi J.B., Harry J.D., Lipsitz L.A., Collins J.J. (2003) *Vibrating insoles and balance control in elderly people.* Lancet, 362(9390):1123–1124. <https://doi.org/10.1016/S0140-6736(03)14470-4> · Data: <https://doi.org/10.13026/C21S3G> |
| 2 | `audiffren16` | Integrated ([notebook](notebooks/audiffren16_integration.py) · [10.5281/zenodo.24955374](https://doi.org/10.5281/zenodo.24955374)) | **Harmonized** | Audiffren J., Bargiotas I., Vayatis N., Vidal P.-P., Ricard D. (2016) *A Non Linear Scoring Approach for Evaluating Balance: Classification of Elderly as Fallers and Non-Fallers.* PLOS ONE, 11(12):e0167456. <https://doi.org/10.1371/journal.pone.0167456> · Data (Figshare, CC-BY 4.0): <https://doi.org/10.6084/m9.figshare.4244456.v1> |
| 3 | `funato16` | Integrated ([notebook](notebooks/funato16_integration.py) · [10.5281/zenodo.24955384](https://doi.org/10.5281/zenodo.24955384)) | **Harmonized** | Funato T., Aoi S., Tomita N., Tsuchiya K. (2016) *Smooth enlargement of human standing sway by instability due to weak reaction floor and noise.* R. Soc. Open Sci., 3:150570. <https://doi.org/10.1098/rsos.150570> · Data (2015): <https://doi.org/10.5061/dryad.40j0j> |
| 4 | `laboissiere16` | Integrated ([notebook](notebooks/laboissiere16_integration.py) · [10.5281/zenodo.24955393](https://doi.org/10.5281/zenodo.24955393)) | **Harmonized** | Laboissière R., Letievant J.-C., Ionescu E., Barraud P.-A., Mazzuca M., Cian C. (2015) *Relationship between spectral characteristics of spontaneous postural sway and motion sickness susceptibility.* PLOS ONE, 10(12):e0144466. <https://doi.org/10.1371/journal.pone.0144466> · Data (2016, Dryad, CC0 1.0): <https://doi.org/10.5061/dryad.c1jr3> |
| 5 | `lions16` | Integrated ([notebook](notebooks/lions16_integration.py) · [10.5281/zenodo.25021479](https://doi.org/10.5281/zenodo.25021479)) | **Harmonized** | Lions C., Bucci M.P., Bonnet C. (2016) *Postural Control Can Be Well Maintained by Healthy, Young Adults in Difficult Visual Task, Even in Sway-Referenced Dynamic Conditions.* PLOS ONE, 11(10):e0164400. <https://doi.org/10.1371/journal.pone.0164400> |
| 6 | `santos16` | Integrated ([notebook](notebooks/santos16_integration.py) · [10.5281/zenodo.24955414](https://doi.org/10.5281/zenodo.24955414)) | **Harmonized** | Santos D.A., Duarte M. (2016) *A public data set of human balance evaluations.* PeerJ, 4:e2648. <https://doi.org/10.7717/peerj.2648> · Data: <https://doi.org/10.6084/m9.figshare.3394432.v2> |
| 7 | `santos17` | Integrated ([notebook](notebooks/santos17_integration.py) · [10.5281/zenodo.24955499](https://doi.org/10.5281/zenodo.24955499)) | **Harmonized** | Dos Santos D.A., Fukuchi C.A., Fukuchi R.K., Duarte M. (2017) *A data set with kinematic and ground reaction forces of human balance.* PeerJ, 5:e3626. <https://doi.org/10.7717/peerj.3626> · Data: <https://doi.org/10.6084/m9.figshare.4525082.v1> |
| 8 | `kerkman18` | Integrated ([notebook](notebooks/kerkman18_integration.py) · [10.5281/zenodo.24955751](https://doi.org/10.5281/zenodo.24955751)) | Integrated only | Kerkman J., Daffertshofer A., Boonstra T. (2018) *Muscle activity, ground reaction forces and pointing performance during postural control tasks in healthy adults.* Zenodo. <https://doi.org/10.5281/zenodo.1185196> |
| 9 | `hagio19` | Integrated ([notebook](notebooks/hagio19_integration.py) · [10.5281/zenodo.24955771](https://doi.org/10.5281/zenodo.24955771)) | **Harmonized** | Hagio K., Obata H., Nakazawa K. (2018) *Effects of breathing movement on the reduction of postural sway during postural-cognitive dual tasking.* PLOS ONE, 13(5):e0197385. <https://doi.org/10.1371/journal.pone.0197385> · Data (2019, Dryad, CC0 1.0): <https://doi.org/10.5061/dryad.15b00t8> |
| 10 | `wang20` | Integrated — quiet standing `Q1`/`Q2` ([notebook](notebooks/wang20_integration.py) · [10.5281/zenodo.25021484](https://doi.org/10.5281/zenodo.25021484)) | **Harmonized** | Wang H., van den Bogert A. (2020) *Standing Balance Experiment with Long Duration Random Pulses Perturbation (1.0, quiet-standing subset).* Zenodo. <https://doi.org/10.5281/zenodo.3819630> · Article: *J. Neurosci. Methods*, 334:108580. <https://doi.org/10.1016/j.jneumeth.2020.108580> |
| 11 | `aprigio21` | Integrated — pre-/post-fatigue quiet standing ([notebook](notebooks/aprigio21_integration.py) · [10.5281/zenodo.24955796](https://doi.org/10.5281/zenodo.24955796)) | **Harmonized** | Aprigio P.S.C., de Jesus I.R.T., Porto C., Lemos T., de Sá Ferreira A. (2020) *Lower limb muscle fatigability is not associated with changes in movement strategies for balance control in the upright stance.* Hum. Mov. Sci., 70:102588. <https://doi.org/10.1016/j.humov.2020.102588> · Data (2021, Mendeley v4, CC-BY 4.0): <https://doi.org/10.17632/xbgx8gbyms.4> |
| 12 | `bargiotas21` | Integrated ([notebook](notebooks/bargiotas21_integration.py) · [10.5281/zenodo.24955824](https://doi.org/10.5281/zenodo.24955824)) | **Harmonized** | Bargiotas I., Kalogeratos A., Limnios M., Vidal P.-P., Ricard D., Vayatis N. (2021) *Revealing posturographic profile of patients with Parkinsonian syndromes through a novel hypothesis testing framework based on machine learning.* PLOS ONE, 16(2):e0246790. <https://doi.org/10.1371/journal.pone.0246790> · Data (Figshare, CC-BY 4.0): <https://doi.org/10.6084/m9.figshare.13852097.v1> |
| 13 | `boari21` | Integrated ([notebook](notebooks/boari21_integration.py) · [10.5281/zenodo.25021494](https://doi.org/10.5281/zenodo.25021494)) | **Harmonized** | Coelho D.B. (2022, v6; orig. 2021) *A dataset with ground reaction forces of human balance in Parkinson's disease.* figshare. <https://doi.org/10.6084/m9.figshare.13530587.v6> · Article: de Oliveira et al. (2022) *Front. Neurosci.* <https://doi.org/10.3389/fnins.2022.865882> |
| 14 | `streepey21` | Integrated ([notebook](notebooks/streepey21_integration.py) · [10.5281/zenodo.24955845](https://doi.org/10.5281/zenodo.24955845)) | **Harmonized** | Dent S., Burger K., Stevens S., Smith B.D., Streepey J.W. (2021) *The effect of music on body sway when standing in a moving virtual environment.* PLOS ONE, 16(9):e0258000. <https://doi.org/10.1371/journal.pone.0258000> · Data (Streepey J.W. & Dent S., PhysioNet, ODC-BY 1.0): <https://doi.org/10.13026/x32c-cz47> |
| 15 | `maudsleybarton23` | Integrated — KINECAL v1.0.3 static subset ([notebook](notebooks/maudsleybarton23_integration.py) · [10.5281/zenodo.24955874](https://doi.org/10.5281/zenodo.24955874)) | Integrated only | Maudsley-Barton S., Yap M.H. (2023) *KINECAL (version 1.0.3).* PhysioNet (CC0 1.0): <https://doi.org/10.13026/vvkp-ct80> |
| 16 | `engel25` | Integrated ([notebook](notebooks/engel25_integration.py) · [10.5281/zenodo.24955891](https://doi.org/10.5281/zenodo.24955891)) | **Harmonized** | Engel D., Greulich R.S., Parola A., Vinehout K., Student J., Waldthaler J., Timmermann L., Bremmer F. (2025) *Sway frequencies may predict postural instability in Parkinson's disease: a novel convolutional neural network approach.* J. NeuroEng. Rehabil., 22:72. <https://doi.org/10.1186/s12984-025-01570-7> · Data (Zenodo v2, CC-BY 4.0): <https://doi.org/10.5281/zenodo.13277579> |
| 17 | `mangalam25` | Integrated ([notebook](notebooks/mangalam25_integration.py) · [10.5281/zenodo.25021507](https://doi.org/10.5281/zenodo.25021507)) | **Harmonized** | Mangalam M., Barfi M., Deligiannis T., Schlattmann B. (2025) *A multimodal biomechanical and eye-tracking dataset of suprapostural coordination in healthy young adults.* Scientific Data. <https://doi.org/10.1038/s41597-025-05642-0> · Data (Figshare v1, CC-BY 4.0): <https://doi.org/10.6084/m9.figshare.28166939.v1> |
| 18 | `oreilly25` | Integrated ([notebook](notebooks/oreilly25_integration.py) · [10.5281/zenodo.24956527](https://doi.org/10.5281/zenodo.24956527)) | Integrated only | O'Reilly D., Shaw W., Hilt P., de Castro Aguiar R., Astill S.L., Delis I. (2025) *Quantifying the diverse contributions of hierarchical muscle interactions to motor function.* iScience, 28(1):111613. <https://doi.org/10.1016/j.isci.2024.111613> · Data (O'Reilly D., Figshare v1, CC-BY 4.0): <https://doi.org/10.6084/m9.figshare.29594546.v1> |
| 19 | `cherian26` | Integrated — mCTSIB standing subset ([notebook](notebooks/cherian26_integration.py) · [10.5281/zenodo.24956572](https://doi.org/10.5281/zenodo.24956572)) | **Harmonized** | Cherian A. et al. (2026) *FreeMoCap Validation Dataset: Multi-Camera Markerless Motion Capture of Treadmill Gait and Standing Balance (mCTSIB standing subset).* Zenodo (CC-BY 4.0): <https://doi.org/10.5281/zenodo.23041223> |
| 20 | `copeland26` | Integrated ([notebook](notebooks/copeland26_integration.py) · [10.5281/zenodo.25021514](https://doi.org/10.5281/zenodo.25021514)) | Integrated only | Copeland D.I., Zhang X., Linton E., Lugaro H., Mori B., Anthony B. (2026) *One-Legged Stand Test: Synchronized Motion Capture, Force Plate, and Radar Dataset for Fall-Risk.* Scientific Data. <https://doi.org/10.1038/s41597-026-06831-1> · Data (PhysioNet, CC-BY 4.0): <https://doi.org/10.13026/46hn-6b25> |
| 21 | `fukuchi26` | Integrated ([notebook](notebooks/fukuchi26_integration.py) · [10.5281/zenodo.24956732](https://doi.org/10.5281/zenodo.24956732)) | Integrated only | Fukuchi R.K., Fukuchi C.A., Duarte M. (2026) *PPDS: plantar pressure data set (Version 1.1.1, quiet-standing balance subset).* Zenodo. <https://doi.org/10.5281/zenodo.24544934> · Code: <https://github.com/BMClab/ppds> |
| 22 | `jensenius26` | Integrated — `HpSp` multimodal collection ([notebook](notebooks/jensenius26_integration.py) · [10.5281/zenodo.25021518](https://doi.org/10.5281/zenodo.25021518)) | Integrated only | Zelechowska A., Gonzalez-Sanchez V.E., Laeng B., Jensenius A.R. (2020) *Headphones or speakers? An exploratory study of their effects on spontaneous body movement to rhythmic music.* Front. Psychol., 11:698. <https://doi.org/10.3389/fpsyg.2020.00698> · Data (Zelechowska A., Gonzalez-Sanchez V.E., Jensenius A.R., Zenodo v2.1.4, CC-BY 4.0): Version <https://doi.org/10.5281/zenodo.22040643> (Concept: <https://doi.org/10.5281/zenodo.21804176>) · Umbrella database: <https://doi.org/10.5281/zenodo.21964888> |
| 23 | `lau26` | Integrated — quiet EO/EC subset ([notebook](notebooks/lau26_integration.py) · [10.5281/zenodo.24956869](https://doi.org/10.5281/zenodo.24956869)) | **Harmonized** | Lau K., Fok K.L., Lee J., Masani K. (2026) *Comparison of methods for determining parameters related to ankle joint quasi-stiffness during quiet standing.* PLOS ONE, 21(4):e0338581. <https://doi.org/10.1371/journal.pone.0338581> · Data (Borealis, CC0 1.0): <https://doi.org/10.5683/SP3/KUDTGD> |
| 24 | `leeuwis26` | Integrated — static Baseline `B` subset ([notebook](notebooks/leeuwis26_integration.py) · [10.5281/zenodo.24956896](https://doi.org/10.5281/zenodo.24956896)) | **Harmonized** | Leeuwis M., Rienks R., Frens M.A., Pel J.J.M., Forbes P.A. (2026) *Energetic cost of weight shifting and asymmetric weight-bearing during standing in humans.* J. Appl. Physiol., 141(3):994–1005. <https://doi.org/10.1152/japplphysiol.00294.2026> · Data (DataverseNL v2.1, CC-BY 4.0): <https://doi.org/10.34894/IB09YA> |
| 25 | `oslo_standstill26` | Integrated — 7 Championship editions ([notebook](notebooks/oslo_standstill26_integration.py) · [10.5281/zenodo.25021523](https://doi.org/10.5281/zenodo.25021523)) | Integrated only | Jensenius A.R. et al. (2026) *Championships of Standstill (University of Oslo): 7 editions (2012–2024).* Zenodo (CC-BY 4.0): Umbrella Version <https://doi.org/10.5281/zenodo.22035479> (Concept: <https://doi.org/10.5281/zenodo.21827101>; NM2012–NM2024) |
| 26 | `wang26` | Integrated — static EO/EC plantar pressure ([notebook](notebooks/wang26_integration.py) · [10.5281/zenodo.24956973](https://doi.org/10.5281/zenodo.24956973)) | Integrated only | Wang S., Guo J., Zhang Y., Liu H., Su H., Zhang Y. (2026) *Balance ability test dataset for stroke patients based on flexible array pressure sensors.* Data in Brief, 66:112751. <https://doi.org/10.1016/j.dib.2026.112751> · Data (2025, Mendeley v1, CC-BY 4.0): <https://doi.org/10.17632/kcym3ptsyw.1> |

---

## Inclusion Criteria, Data Standards & Quality Control

### Inclusion and exclusion criteria

| Criterion | Included | Excluded |
|---|---|---|
| **Postural task** | Upright, stationary (quiet, still), **unperturbed** standing—including bipedal, tandem, and single-leg stance; sensory manipulations (vision, auditory/music, VR, vibrating insoles, suprapostural visual/pointing tasks); and **unstable bases of support** (foam pads, balance/wobble boards, passive rotational floors, sway-referenced free-float platforms). | Studies or trials applying **momentary perturbations** (mechanical translations/tilts, pulls, step disturbances, sudden visual perturbations; e.g., `loram22` excluded; `wang20` restricted to quiet `Q1`/`Q2`; `cherian26` restricted to mCTSIB standing), as well as dynamic/non-stationary tasks (gait, sit-to-stand, squats). |
| **Data granularity** | **Deposited, participant- and trial-resolved time-series** (force-plate GRF/moments/COP, plantar pressure, balance-board angle, optical/markerless kinematics, IMU) from which postural sway features can be computed directly; upstream processing levels are declared per dataset/modality in [catalog/datasets.json](catalog/datasets.json). | Summary-only feature tables; pre-filtered or flattened ML train/test matrices lacking participant/trial identifiers or trial boundaries (e.g., `yazd26`). |
| **Data license & access** | Publicly downloadable open deposits under **permissive data licenses** (`CC0-1.0`, `CC-BY-4.0`, or `ODC-BY-1.0`), verified at the **repository level** and gated automatically by [tests/test_catalog.py](tests/test_catalog.py). | Non-commercial (`NC`, e.g., `sbrollini23`), no-derivatives (`ND`), software-only licenses without clear data rights, or credentialed/closed-access deposits. |
| **Population & overlap** | Healthy participants across the lifespan and clinical populations across diverse laboratories; confirmed and unassessed cross-study participant overlaps are tracked in [catalog/participant_overlap.json](catalog/participant_overlap.json) and privacy policies are documented in [docs/privacy_review.md](docs/privacy_review.md). | Non-human data or synthetic/simulated-only datasets. |
| **Modalities & storage practicality** | Balance-related tabular modalities (force-plate GRF/COP, kinematics, plantar pressure, balance-board angle, paired sEMG, eye-tracking, respiration) preserved in separate Parquet tables during **integration** (auxiliary modalities are excluded from **harmonization**), subject to documented storage exceptions in [catalog/datasets.json](catalog/datasets.json). | Heavy non-tabular raw media (raw video in `mangalam25`, 2D radar imagery in `copeland26`), redundant proprietary containers, and approved high-volume auxiliary exceptions. |

### Core technical choices & `QC-1` contract

- **File format:** Parquet (`float64`, v1 pages, `zstd` compression), with separate flat tables by role and signal modality plus `readdata` manifests. See [docs/technical_choices.md](docs/technical_choices.md) for the full storage/engine benchmark evidence.
- **Naming & units:** Lowercase `snake_case` dataset and column identifiers without embedded units (e.g., `time`, `fx`, `cop_x`), following [BMClab PPDS](https://github.com/BMClab/ppds/blob/v0.1.1/data/README.md), Motion-BIDS, CF Conventions, UCUM, and ISB recommendations. Units, coordinate conventions, original source column names, and processing provenance live in `metadata.json`.
- **Canonical harmonized frame:** `X = ML (right +)`, `Y = AP (anterior +)`, `Z = V (up +)` (right-handed, force `on_participant`; COP/CoM/COGv in `mm`, GRF in `N`), with `to_frame()` / `rotate_axes()` for converting to ISB, AMTI/Bertec/Kistler, or Kinect conventions.
- **Standardized QC convention (`QC-1`):** Measured signal values are never altered to hide upstream defects. Integrated releases expose machine-readable `qc_recommended_include` (`BOOLEAN`, primary-modality capture selector), `qc_reasons` (`VARCHAR[]`, controlled vocabulary in [catalog/qc_reasons.json](catalog/qc_reasons.json)), optional `qc_window_start_s`/`qc_window_end_s` (`DOUBLE`, unit `s`), and per-column `qc_valid`/`qc_note` flags in `metadata.json`. In the harmonized release, modality QC exclusions are applied upstream during harmonization, and `pool_include` (`BOOLEAN`) serves as the overlap-deduplication flag (excluding confirmed duplicate records across overlapping cohorts).

---

## Repository Layout & Reproducibility

| Path | Content |
|---|---|
| [src/ihds_balance/](src/ihds_balance/) | Analysis toolkit (`data.py`, `query.py`, `confidence.py`, `windowing.py`, `features.py`, `protocol.py`, `plotting.py`) and curation pipeline (`integration.py`, `public_export.py`, `signal_processing.py`, `harmonization.py`, `zenodo_publish.py`, `cli.py`) |
| [examples/](examples/) | 7 runnable [marimo](https://marimo.io) tutorial notebooks (`00_polars_for_pandas_users.py` – `06_protocol_instruction_and_foot_placement.py`) |
| [notebooks/](notebooks/) | 26 [marimo](https://marimo.io) integration notebooks (`*_integration.py`), one per included dataset |
| [catalog/](catalog/) | Machine-readable registries: [datasets.json](catalog/datasets.json), [protocol_metadata.json](catalog/protocol_metadata.json), [source_semantics.json](catalog/source_semantics.json), [qc_reasons.json](catalog/qc_reasons.json), [harmonization_map.json](catalog/harmonization_map.json), [participant_overlap.json](catalog/participant_overlap.json), [public_privacy_policy.json](catalog/public_privacy_policy.json), [zenodo_config.json](catalog/zenodo_config.json), [zenodo_releases.json](catalog/zenodo_releases.json) |
| [scripts/download_harmonized.py](scripts/download_harmonized.py) & [scripts/build_pages.py](scripts/build_pages.py) | Standard-library Zenodo downloader with MD5 verification and GitHub Pages HTML/WASM notebook exporter |
| [notebook-assets/](notebook-assets/) | Pure-Python wheel used by browser WASM (**Edit in browser** / **marimo.app**) and **molab** example sessions |
| [tests/](tests/) | Unit, packaging, catalog-policy, privacy, and release-verification test suites |
| [paper/](paper/) | Manuscript analysis notebook ([paper_notebook.py](paper/paper_notebook.py)) that regenerates every quantity, table, and figure reported in the IHDS Balance paper from the pinned harmonized release |
| [benchmarks/](benchmarks/) | Storage, layout, cross-language interop (`R`, `MATLAB`), Quijoux Table 7 verification, and quiet-standing protocol-effects analysis ([analyze_protocol_effects.py](benchmarks/analyze_protocol_effects.py)) |
| [docs/](docs/) | Design and methodology documentation: [harmonization_plan.md](docs/harmonization_plan.md), [technical_choices.md](docs/technical_choices.md), [privacy_review.md](docs/privacy_review.md), [zenodo_publishing_plan.md](docs/zenodo_publishing_plan.md), [toolkit_roadmap.md](docs/toolkit_roadmap.md), [protocol_effects_analysis.md](docs/protocol_effects_analysis.md) |
| [references.bib](references.bib) | Complete BibTeX bibliography of all 26 included datasets and accompanying articles (`47 entries`, CrossRef/DataCite-verified) |
| [CITATION.cff](CITATION.cff) & [CONTRIBUTING.md](CONTRIBUTING.md) | Machine-readable citation metadata and contributor guide for adding datasets or toolkit features |

<details>
<summary><strong>Maintainer & contributor commands (rebuilding, verification, and benchmarks)</strong></summary>

From the repository root (requires [uv](https://docs.astral.sh/uv/) and Python `>= 3.12`):

```sh
uv sync
uv run pytest

# Run or edit a dataset integration notebook (requires local source datasets via ./datasets or $IHDS_DATASETS)
uv run marimo edit notebooks/santos16_integration.py
uv run python notebooks/santos16_integration.py

# Verify local integrated and harmonized releases
uv run python -m ihds_balance.cli --verify-only --profile integration --verify-sources --require-clean-git
uv run python -m ihds_balance.cli --verify-only --profile harmonization --dir data/harmonized --require-clean-git

# Audit all published Zenodo production records
uv run python -m ihds_balance.cli audit-zenodo --env prod --all --require-ispartof --require-community
```

Optional storage/reader benchmarks require the `bench` dependency group (`pandas`, `h5py`, `vortex-data`):

```sh
uv sync --group bench
uv run --group bench python benchmarks/build_layouts.py
uv run --group bench python benchmarks/run_workloads.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on adding a new dataset, implementing features, syncing bundled registry snapshots, and running the full test suite.

</details>

---

## Authors, Licensing & Acknowledgments

- **Curators & Authors:**  
  - **Marcos Duarte** ([ORCID 0000-0002-0344-7460](https://orcid.org/0000-0002-0344-7460)) — Biomedical Engineering, Biomechanics and Motor Control Lab ([BMClab](https://github.com/BMClab)), Federal University of ABC (UFABC), Brazil
  - **Renato Watanabe** ([ORCID 0000-0003-2872-6543](https://orcid.org/0000-0003-2872-6543)) — Biomedical Engineering, Biomechanics and Motor Control Lab ([BMClab](https://github.com/BMClab)), Federal University of ABC (UFABC), Brazil

- **Licenses:**  
  - Software, notebooks, and documentation in this repository: **[MIT License](LICENSE)**
  - Harmonized Standing Balance Dataset and Catalog/Index on Zenodo: **`CC-BY-4.0`** (compilation license; each constituent dataset retains its original permissive license and attribution requirements)
  - Integrated datasets on Zenodo: retain each source dataset's original permissive license (`CC-BY-4.0`, `CC0-1.0`, or `ODC-BY-1.0`)

- **Acknowledgments:** We gratefully acknowledge the researchers, laboratories, and participants behind all 26 original studies who shared their standing-balance datasets openly under permissive licenses. Related BMClab tools and studies: [`readdata`](https://github.com/demotu/readdata) and [`BMClab/dataset-publication-study`](https://github.com/BMClab/dataset-publication-study).
