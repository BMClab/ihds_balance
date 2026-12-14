# IHDS Balance Manuscript Analysis

[paper_notebook.py](paper_notebook.py) is the [marimo](https://marimo.io) notebook that computes every quantity, table, and figure reported in the IHDS Balance manuscript and its supplementary information. It uses the `ihds_balance` package for all analyses, so the numbers in the paper come from the same code that users run.

## Run

From the repository root:

```sh
# Execute as a script (writes all outputs)
uv run --group paper python paper/paper_notebook.py

# Or open interactively
uv run --group paper marimo edit --no-sandbox paper/paper_notebook.py
```

A full run takes a few minutes. Figures, tables, and variables are staged together and installed after the final checks succeed. The notebook stops with an error if any checksum, cross-check, or claim it asserts does not hold.

## Inputs

| Input | Source |
|---|---|
| Harmonized Standing Balance Dataset (~671 MB) | `IHDS_BALANCE_DATA`, `data/harmonized/`, or the checksum-verified cache; downloaded once from the pinned Zenodo release if absent |
| Catalogs and registries | [catalog/](../catalog/) |
| Archived storage, query-engine, and protocol-classifier benchmarks | [benchmarks/results/](../benchmarks/results/) |
| Quijoux et al. (2021) comparison | Computed live through [benchmarks/verify_quijoux21_santos16.py](../benchmarks/verify_quijoux21_santos16.py) |
| Published `santos16` `COPvelo` values | [reference/santos16_published_copvelo.csv](reference/santos16_published_copvelo.csv) (CC-BY-4.0, SHA-256-verified; see the `.meta.json` beside it) |

## Outputs

Written to `paper/output/` (git-ignored), or to the directory named by `IHDS_PAPER_OUT`:

- `_variables.yml`: every reported number, formatted as it appears in print, with provenance hashes of the notebook, toolkit, and data.
- `generated/tables/*.qmd`: the tables, as Markdown pipe tables.
- `generated/figures/*.{pdf,svg,png}`: the figures.

The tables are written for inclusion in a [Quarto](https://quarto.org) document, so their captions contain Quarto cross-reference labels, citation keys from [references.bib](../references.bib), and `{{< var ... >}}` placeholders that resolve against `_variables.yml`.

## Environment variables

| Variable | Effect |
|---|---|
| `IHDS_BALANCE_DATA` | Directory holding a local copy of the harmonized release |
| `IHDS_PAPER_OUT` | Output directory (default `paper/output/`) |
| `IHDS_REPO_ROOT` | Location of the `ihds_balance` checkout, if the notebook is run from elsewhere |
| `IHDS_PUBLIC_EXPORTS` | Directory containing local, per-dataset public exports |
| `IHDS_ALLOW_UNVERIFIED=1` | Permit exploratory inputs that differ from the pinned releases. The variables file lists those inputs under `provenance.unverified_inputs` and marks the run unverified. |
