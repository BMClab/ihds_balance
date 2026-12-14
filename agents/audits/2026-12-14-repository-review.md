# IHDS Balance repository review

**14 December 2026.** Reviewed BMClab/ihds_balance at `116de2a` with the 12 existing, unstaged attribution edits. The pinned manuscript run completed. The most important corrections are the overall verification label for exploratory runs and the secondary Q-based heterogeneity statistic. The notebook-wheel mismatch in finding 5 is specific to the unstaged edits.

## Local remediation

**236 tests passed, with 9 warnings and no skips**, in the locked Python 3.14 environment with all local releases required. Ruff, marimo checks, the lockfile check and the sdist-to-wheel build passed.

- **Manuscript provenance and publication (1, 8).** The paired run with 8,504 trials reported verified inputs. The exploratory run with 8,505 trials reported `UNVERIFIED LOCAL COPY` and listed `priplata03/metadata.json`. Strict mode rejected the same edit. A version mismatch stopped before staging. The publication regression exercises rollback, retry, and preservation of unrelated files.
- **Statistical results and interpretation (2, 3, 6, 7).** The six-study residual Q example now returns 99%. Explained heterogeneity stayed at 71.6332% after rescaling by 1e-7. The axis sensitivity follows the registry flag. Regeneration changed only the 98 secondary Q-based percentages in the archived benchmark. All membership lists, primary estimates, intervals, p-values and adjusted p-values matched. The report now describes heterogeneity among study means.
- **Notebook distribution and release metadata (4, 5, 10).** The current wheel matches the working-tree source and advertises Index v1.2.0. Each new notebook header uses a SHA-256-addressed asset with a matching integrity fragment. Local HTTP verification resolved all 6 tagged v0.2.0 headers, all 7 tagged v0.3.0 headers and all 7 current headers. Isolated installs succeeded for each group. The restored v0.2.0 compatibility wheel differs from the tagged wheel only in reviewer wording and its internal file checksum list. GitHub will serve the updated assets once these files are published.
- **Raw-data lookup (9).** Both Santos16 comparisons use the configured source root. Both failed as required when pointed at an empty directory in mandatory-release mode. The local symlink now points to the renamed lowercase directory.

## Findings and acceptance checks

### 1. High — An exploratory integrated input can produce manuscript outputs labelled checksum-verified

The notebook checks the harmonized release at line 156. With `IHDS_ALLOW_UNVERIFIED=1`, it skips checksum verification of integrated inputs at lines 325 and 344, reads their row counts at lines 479–505, and derives the overall `provenance.verification_status` solely from the harmonized input at line 3719. The documented override promises to mark exploratory outputs. [Notebook](../../paper/paper_notebook.py) · [Manuscript instructions](../../paper/README.md)

A paired run confirmed the impact. I copied one integrated manifest into an isolated directory and changed its Priplata trial count from 420 to 421. Both runs completed and wrote the same overall status, `checksum-verified`. The altered run printed 421 in the manuscript table and increased `corpus.integrated_total_trials` from 8,504 to 8,505.

**Acceptance.** With a pinned harmonized release and one modified integrated manifest, the default run must reject the modified input. An explicitly permitted exploratory run must identify that input and record the overall run as unverified in the exported variables.

### 2. High — The secondary Q-based residual heterogeneity statistic can report near zero for highly heterogeneous studies

In `reml_meta_regression`, line 253 calculates the residual sum using random-effects weights, then line 269 reuses that quantity for `i2_q_res_pct`. The residual heterogeneity statistic uses sampling-variance weights under the null. In a six-study example with `x=[0,0,0,1,1,1]`, `y=[-1,0,1,0,1,2]` and all sampling variances equal to 0.01, the within-arm means are 0 and 1. The weighted residual sum is 400 with 4 residual degrees of freedom, giving 99%. The package returns 0.00000096%. Its primary tau-based `i2_res_pct` returns 99% on the same input. The manuscript's primary heterogeneity column uses the latter statistic. [Implementation](../../src/ihds_balance/protocol.py) · [Definition of residual Q](https://mikenguyen13.github.io/meta_analysis/sec-heterogeneity.html)

**Acceptance.** Independently calculate residual Q using the sampling-variance-weighted moderator fit, preserve the HKSJ calculation, and reproduce 99% in this example. Regenerate affected secondary outputs and compare the primary estimates with their current values.

### 3. Medium — The protocol report interprets a between-study statistic as individual-level variance

The fourth scientific takeaway states that laboratory, device and age differences “dominate individual-level variance.” The model has one log-mean and one sampling variance per dataset per feature. Its residual I² describes heterogeneity among those study estimates. It neither partitions individual variation nor separates contributions from laboratory, hardware and age. This interpretation issue applies even with the primary I² formula correctly implemented. [Protocol analysis, scientific takeaway 4](../../docs/protocol_effects_analysis.md) · [Analysis inputs](../../src/ihds_balance/protocol.py) · [Cochrane Handbook, chapter 10](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-10)

**Acceptance.** Describe the observed residual variation among study means after adjusting for the moderator. Attribute particular causes or percentages of person-level variance only if an analysis estimating those components is supplied.

### 4. Medium — Archived tutorial dependencies can disappear when the toolkit version changes

The tagged v0.2.0 quickstart downloads its wheel from `main`. That exact URL returned HTTP 404 during review. The corresponding tagged wheel returned HTTP 200 and 267,301 bytes. All seven v0.3.0 tutorial headers still reference `main`. Users who run old notebooks in script-metadata environments can therefore lose the declared dependency even though the release archive still exists. [Tagged quickstart](https://github.com/BMClab/ihds_balance/blob/v0.2.0/examples/01_quickstart_and_filtering.py) · [Current quickstart](../../examples/01_quickstart_and_filtering.py)

**Acceptance.** Provide a working dependency path for archived notebooks and use immutable wheel URLs in new tagged tutorials. Test resolution of the dependency URL embedded in each supported release from outside the checkout.

### 5. Medium — The pending cleanup breaks the notebook-wheel parity test

The checked-in v0.3.0 wheel still has four superseded reviewer credits in its `ihds_balance/zenodo_publish.py` member. The source edits removed them. A case-insensitive search of tracked text misses the compressed member. The package's existing byte-comparison test identifies that member, and a scratch-built wheel contains the updated module. The committed wheel matched the module at `HEAD` before the pending source edits. [Wheel parity test](../../tests/test_packaging.py) · [Wheel build instructions](../../notebook-assets/README.md)

**Acceptance.** Deliver the source cleanup with a matching notebook wheel. The parity test must pass and the unpacked, distributed module must contain the cleaned text.

### 6. Medium — The verified-axis sensitivity uses a dataset name in place of the axis flag

The contrast definition at line 108 of `protocol.py` excludes only `laboissiere16`. The module accepts user-supplied axis confidence data and carries `cop_axis_verified` into its summary. With the repository's existing synthetic protocol fixture, dataset `a` has this flag set to false and appears in the verified-axis result's positive arm alongside `b` and `c`. Both archived default cohorts happen to exclude all unverified axes under the existing name rule. The classifier already filters by the flag. [Contrast definition](../../src/ihds_balance/protocol.py) · [Synthetic fixture](../../tests/test_protocol.py) · [Classifier](../../benchmarks/analyze_protocol_effects.py)

**Acceptance.** Filter the sensitivity by the actual flag, including on a caller-supplied summary. The synthetic contrast should exclude `a`, and the two current default cohorts should retain their published memberships.

### 7. Medium — Scaling the response can change explained heterogeneity from 71.63% to zero

Line 270 of `protocol.py` sets `r2_pct` to zero when the null-model variance is at most an absolute `1e-12`. With `x=[0,0,0,1,1,1]`, `y=[-1,0,1,2,3,4]` and `vi=0.01` for all studies, the reported R² is 71.6332%. Scaling y by 1e-7 and vi by 1e-14 yields 0%. The moderator p-value remains 0.02131164 in both runs. R² is a dimensionless variance ratio. [REML implementation](../../src/ihds_balance/protocol.py)

**Acceptance.** Handle the null-variance boundary on the normalized scale. Verify equal R² under the above rescaling and document the convention for a truly zero null variance.

### 8. Medium — A failing manuscript run leaves a partial output set

A run with the checkout's stale installed package metadata (0.2.0) correctly failed the citation/version assertion at line 3706. By that point it had written five tables and 15 figure files into an empty output directory, without a variables file. Reusing an existing output directory could pair new figures and tables with the previous run's variables. [Manuscript generator](../../paper/paper_notebook.py)

**Acceptance.** Check the software version before writing outputs, stage the entire output set, and replace the previous set only after all assertions and exports succeed. A deliberately failing rerun must preserve the last successful output set.

### 9. Medium — The full-release test gate can silently miss the Santos16 reference comparison

The feature test uses the literal checkout-relative `datasets/Santos16/data/BDSinfoCOP.txt` and skips when unavailable. The harmonization test silently bypasses its 1,929-record comparison under the same condition. Both ignore the supported `IHDS_DATASETS` root even with `IHDS_REQUIRE_ALL_RELEASES=1`. The checkout's raw-data symlink had stale capitalization. Using the actual source file, an independent comparison across all 1,929 records found a maximum relative error of 1.31e-15. [Feature test](../../tests/test_features.py) · [Harmonization test](../../tests/test_harmonization.py)

**Acceptance.** Resolve the configured source root consistently. With only `IHDS_DATASETS` pointing at the raw data, execute both reference checks. In mandatory-release mode, report a failure if the reference is missing.

### 10. Low — The wheel points to the previous Dataset Index

The v0.3.0 wheel's `Project-URL: DatasetIndex` points to record 25021970 (Index v1.1.0). The README, citation file and production registry identify record 25175215 (Index v1.2.0), which includes the protocol registry used in this software release. The old version-specific DOI also appears in the publishing plan's opening status. [Package metadata](../../pyproject.toml) · [Release citation](../../CITATION.cff) · [Publishing plan](../../docs/zenodo_publishing_plan.md)

**Acceptance.** Make the wheel's advertised DOI agree with the intended index version or identify it explicitly as the stable concept DOI. Inspect the built wheel's METADATA as part of a release check.

## Verification evidence

| Area | Result |
|---|---|
| Repository and GitHub | The working tree has 12 unstaged source/documentation/test edits relative to `116de2a`. The remote default branch and two release tags matched the local refs. The published history contains 16 commits with one author and committer, and GitHub's contributors API returned only `demotu`. One commit subject mentions a past review. |
| Working-tree tests | A fresh Python 3.14 environment from `uv.lock`, with plotting and the paper group installed, ran all 233 collected tests. **231 passed, 1 failed, 1 skipped**. The only failure was the notebook-wheel parity check. The skipped Santos16 ten-trial feature test passed when invoked with a scratch source link. The archived protocol regression on the local harmonized dataset passed. |
| Raw inputs | The checkout's ignored `datasets` symlink points to the old capitalized directory. With the lowercase `ihds_balance/datasets` passed explicitly, the integration validator passed for **26/26** datasets, including source verification and the recorded clean-Git gate. The 26 source inventories contain **8,671 entries**. Fukuchi uses the pinned PPDS cache recorded in its manifest. |
| Integration rebuild | Ran all 26 integration notebooks from source in scratch, using the opt-in PPDS cache for Fukuchi. All **145/145 Parquet tables** matched the materialized files byte-for-byte with the checkout's editable source and its locally installed 0.2.0 version metadata, the version recorded in the originals. An additional Fukuchi rebuild using 0.3.0 produced identical schemas and values across all six tables with updated toolkit metadata. |
| Harmonization rebuild | With the locked v0.3.0 installation and the public exports as inputs, rebuilt all 17 admitted datasets. All six Parquet tables matched the pinned schemas and every ordered column value, including 37,827,620 COP rows. The feature CSV was byte-identical. The Parquet byte digests differed; the rebuilt files carry the updated toolkit version. |
| Public data | All **197** dataset files and **9** harmonized files matched the production registry's SHA-256 values. The strict harmonized validator passed all 80 checks. A fresh production Index bundle matched all **7** registered file digests. The pre-existing, ignored local Index staging directory held three outdated files and lacked the protocol registry. |
| Publication | The read-only production audit checked **28** records, including file inventories, checksums, community membership, relationships and applicable range reads. The initial run passed 27. The remaining record, Lau26, returned HTTP 500 on the metadata read, including on the first retry. A subsequent retry in the locked environment passed all 17 checks. A separate download of its metadata matched the registered SHA-256. |
| Manuscript | With the locked v0.3.0 installation, the documented analysis completed on pinned data and wrote `_variables.yml`, five tables and five figures in each of three formats. The paired exploratory run demonstrated finding 1. A preliminary run in the old local v0.2.0 installation demonstrated finding 8's partial-output behavior. |
| Packaging and quality | The lockfile check, CI-scoped Ruff check and marimo checks for the examples, integration notebooks and paper passed. The source distribution and wheel built. A clean Python 3.12 wheel installation, queried outside the checkout, returned 26 catalog datasets, 17 harmonized datasets and 26 protocol rows. |
| Hosted CI and Pages | CI and Pages both succeeded for published commit `116de2a`. The deployed homepage and a browser-editable tutorial returned HTTP 200. These hosted runs predate the unstaged edits. [CI run](https://github.com/BMClab/ihds_balance/actions/runs/49211067535) · [Pages run](https://github.com/BMClab/ihds_balance/actions/runs/49211067539) |

The numerical checks covered the available source collection, release registries and materialized artifacts. The audit did not independently re-extract protocol labels from all original publications, rerun the historical storage timing matrix, or inspect every notebook interactively in a browser.

## Reproducing the main checks

Run from the repository root with `IHDS_DATASETS` set to the actual raw collection, `IHDS_PAPER_OUT` set to a new output directory, and the published Parquet files under `data/`. Use a separate `UV_PROJECT_ENVIRONMENT` to keep the checkout's existing environment intact.

```sh
uv sync --locked --python 3.14 --group paper --extra plot
IHDS_REQUIRE_ALL_RELEASES=1 MPLBACKEND=Agg uv run --no-sync pytest -n 3 -q -rs
uv run --no-sync python -m ihds_balance.cli --verify-only --profile integration \
    --verify-sources --require-clean-git --datasets "$IHDS_DATASETS"
uv run --no-sync python -m ihds_balance.cli --verify-only --profile harmonization \
    --dir data/harmonized --require-clean-git
uv run --no-sync python paper/paper_notebook.py
uv run --no-sync python -m ihds_balance.cli audit-zenodo --env prod --all \
    --require-ispartof --require-community
```

For finding 1, copy a consumed integrated manifest to a separate public-export tree, change the Priplata trial count by one there, and set `IHDS_PUBLIC_EXPORTS` to that tree. Use `IHDS_ALLOW_UNVERIFIED=1` and a separate `IHDS_PAPER_OUT`. Compare the Priplata table row and `provenance.verification_status` against the default run.
