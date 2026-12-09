# Contributing to `ihds_balance`

We welcome contributions of **new open quiet-standing balance datasets**, **analytical functions or paper presets**, **bug fixes**, and **example notebooks**.

## 1. Proposing or Integrating a New Dataset

### Eligibility Criteria
Before opening an issue or pull request for a new dataset, verify that it meets all inclusion criteria documented in [README.md](README.md#inclusion-and-exclusion-criteria):

1. **Postural task:** Upright, stationary, **unperturbed** quiet standing (bipedal, tandem, single-leg, sensory manipulations, or unstable support surfaces such as foam/wobble boards). Exclude datasets with momentary mechanical/visual perturbations or dynamic tasks (gait, sit-to-stand, squats), unless a clean quiet-standing subset can be isolated.
2. **Granularity:** Participant- and trial-resolved **time-series** data (COP, GRF, kinematics/CoM, plantar pressure, IMU, or balance-board angle). Summary-only feature tables are out of scope.
3. **Permissive data license:** Publicly downloadable open deposit under **`CC0-1.0`**, **`CC-BY-4.0`**, or **`ODC-BY-1.0`** verified at the **data repository level** (non-commercial `NC`, no-derivatives `ND`, or restricted-access datasets cannot be integrated).
4. **Ethical & privacy standards:** Publicly released under ethical approval with no direct identifiers (names, birthdates, emails, phone numbers, raw dates of birth). Any quasi-identifiers or free-text fields must follow [catalog/public_privacy_policy.json](catalog/public_privacy_policy.json).

### Step-by-Step Dataset Integration Workflow
1. **Register metadata:** Add the dataset entry (ID in lowercase `authorYY` format, verified repository SPDX license, data & article DOIs, allowed processing levels) to [catalog/datasets.json](catalog/datasets.json), coordinate/axis metadata to [catalog/source_semantics.json](catalog/source_semantics.json), and verified BibTeX entries to [references.bib](references.bib).
2. **Add an integration notebook:** Create `notebooks/<dataset_id>_integration.py` as a [marimo](https://marimo.io) notebook following existing templates (e.g., [notebooks/santos16_integration.py](notebooks/santos16_integration.py)) using helpers from [src/ihds_balance/integration.py](src/ihds_balance/integration.py).
   - Normalize all column names to unit-free lowercase `snake_case`.
   - Preserve raw source units and coordinate axes during integration (documenting both in `metadata.json`).
   - Output `float64` Parquet v1 + `zstd` tables (`subjects`, `trials`, signal tables, `sources`).
3. **Check cross-dataset participant overlap:** If the dataset comes from a laboratory already represented in `ihds_balance`, check for shared participants and document confirmed or unassessed overlap pairs in [catalog/participant_overlap.json](catalog/participant_overlap.json).
4. **Optional harmonization mapping:** If the dataset has uniform sampling (`fs >= 20 Hz`) and quiet-standing trials of duration `T >= 20 s` with verifiable anatomical axes, add its declarative mapping to [catalog/harmonization_map.json](catalog/harmonization_map.json).
5. **Sync packaged registry snapshots & update release-count tests:** Whenever you modify `catalog/datasets.json`, `catalog/zenodo_releases.json`, `catalog/harmonization_map.json`, `catalog/participant_overlap.json`, or `references.bib`, copy them into `src/ihds_balance/_registry/` (enforced automatically by `tests/test_packaging.py`) and update expected dataset counts in `tests/test_data.py`, `tests/test_packaging.py`, and `tests/test_confidence.py` once the new dataset is published to Zenodo:
   ```sh
   cp catalog/datasets.json catalog/zenodo_releases.json catalog/harmonization_map.json catalog/participant_overlap.json references.bib src/ihds_balance/_registry/
   ```

## 2. Contributing Toolkit Code, Features, or Examples

### Conventions
- **Flat analytical namespace:** New posturography metrics belong in [src/ihds_balance/features.py](src/ihds_balance/features.py) and should be re-exported from [src/ihds_balance/\_\_init\_\_.py](src/ihds_balance/__init__.py) with complete entries in `FEATURE_METADATA`.
- **Variants via parameters:** Prefer explicit method parameters on an existing canonical function over creating parallel duplicate functions.
- **Dependencies:** Core modules use NumPy, SciPy, Polars, DuckDB, PyArrow, and `readdata` (`float64` precision throughout). Do not introduce `pandas` as a core dependency; keep `matplotlib` strictly lazy-imported inside [src/ihds_balance/plotting.py](src/ihds_balance/plotting.py).
- **Tests:** Add deterministic synthetic analytical tests (exact known signals + edge cases) alongside real-data regression tests where applicable.

## 3. Running Local Checks Before Opening a Pull Request

```sh
# 1. Lint check (matches CI scope)
uv run ruff check src tests scripts notebooks examples benchmarks

# 2. Fast local test suite (without multi-GB full-corpus tests)
uv sync --locked
uv run pytest -m "not slow" -q

# 3. Full pre-release gate (requires local raw datasets/ and materialized data/ releases)
IHDS_REQUIRE_ALL_RELEASES=1 uv run pytest -n auto -q

# 4. Optional [plot] extra + plotting tests
uv sync --extra plot --locked
MPLBACKEND=Agg uv run pytest -q tests/test_plotting.py

# 5. Validate all marimo notebooks
uv run marimo check examples/*.py notebooks/*_integration.py

# 6. Verify wheel build
uv build --wheel
```
