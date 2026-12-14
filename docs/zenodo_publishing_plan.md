# Zenodo Publishing Architecture Decision (`ihds_balance`)

*Status: **Adopted & Published in Production (`v1.0.0` 2026-12-08; `v1.1.0` update 2026-12-09; Index `v1.2.0` 2026-12-14)** · All 28 production records (`26` integrated datasets + `1` harmonized dataset [`10.5281/zenodo.25021565`] + `1` Catalog/Index [`10.5281/zenodo.25175215`]) are live under the [`ihds-balance` Zenodo Community](https://zenodo.org/communities/ihds-balance) ([catalog/zenodo_releases.json](../catalog/zenodo_releases.json)).*

## 1. Decision Summary

**Adopted architecture: Option 2 — one Zenodo record per integrated dataset (26+ records), one lightweight versioned Catalog/Index record, and one Harmonized record, all organized under a single `ihds-balance` Zenodo Community and managed exclusively by a single catalog-driven publisher CLI over the InvenioRDM REST API.**

> **Core design principle:** The **scientific publication unit** is the dataset (independent versioning, licensing, citation, and `readdata` access); the **maintenance unit** is the project (one source of truth in `catalog/datasets.json`, zero manual Zenodo web-UI editing).

## 2. Current Scale & Platform Constraints

Verified on the 26 materialized releases at clean baseline `32cf47e`:

- **Total footprint:** `15.65 GB` (decimal) across `171` files (`145` Parquet v1 + ZSTD tables + `26` `metadata.json` manifests; average `6.6` files/dataset; largest is `mangalam25` at `5.56 GB` / `12` files).
- **Upstream license breakdown:** **17** `CC-BY-4.0` (`117` files), **7** `CC0-1.0` (`44` files), **2** `ODC-BY-1.0` (`10` files), plus composite component deposits (`oslo_standstill26`: 7 child Zenodo editions; `lions16`: PLOS ONE S1/S2 files).
- **Growth projection:** At `40` datasets ≈ `263` files; at `100` datasets ≈ `658` files and `60+ GB`.
- **Zenodo platform limits:** Default quota is **50 GB and 100 files per record**. Zenodo’s newer storage-quota mechanism adds up to 150 GB of storage, **not** an increase to the 100-file limit.
- **`readdata 0.3.2` contract:** `Release.zenodo(record_id)` maps directly to `cls.http(ZENODO_FILES.format(record=record_str), suffix="/content", flat=True)` (hardcoded to production `zenodo.org`) and expects **one root `metadata.json`** per Zenodo record. For `sandbox.zenodo.org` tests, use `Release.http("https://sandbox.zenodo.org/api/records/<record_id>/files", suffix="/content", flat=True)` directly.

## 3. Options Comparison

| Criterion | 1a. Single record (flat + quota) | 1b. Single record (ZIP per dataset) | 2. One record per dataset + Index + Community *(Adopted)* | 3. Hybrid (5 large separate + 3 license-grouped) |
|---|---|---|---|---|
| **Zenodo 100-file / 50 GB limits (today & at 100 datasets)** | Already fails (`171 > 100` files); recurring manual support tickets | Fits files today, exceeds 50 GB later | **Fits permanently** (3–12 files & ≤ 5.6 GB per record) | Fits today (76/37/10 files in small buckets), splits again as corpus grows |
| **Direct HTTP range reads & `readdata.Release.zenodo()`** | Works, but breaks 1-manifest-per-record contract without namespacing | **Broken** (Parquet inside ZIP cannot be range-read; ~0.76 MB/s full download) | **Native, zero changes to `readdata`** | Requires custom collection manifest or `readdata` extension |
| **License & attribution fidelity** | Multi-license record lacks unambiguous file-to-license mapping | Same | **Exact 1:1 SPDX license, `IsDerivedFrom` links, and attribution per dataset** | Blurs attribution & versioning across grouped datasets |
| **Independent versioning** | Fixing 1 dataset bumps the whole collection’s version/DOI | Same + forces re-uploading whole dataset archive | **Only the changed dataset gets a new version** | Fixing 1 small dataset versions every dataset in its bucket |
| **Citation UX** | One DOI conflating 26 upstream author groups | Same | Per-dataset Concept + Version DOI **plus** frozen Index Version DOI for whole-collection citations | Awkward `"Group B v4, file X"` citations; moving datasets breaks DOI history |
| **Maintenance effort** | Low only until limits/re-versioning collide | Low initially, high friction on updates | **Low once automated** (1 command per new/changed dataset; no manual UI work) | Same scripting complexity as Option 2 plus arbitrary grouping rules |

## 4. Publication Topology

```text
IHDS Balance — Zenodo Community (shared BMClab curator ownership)
├── IHDS Balance — Catalog / Index        (~1 MB; new version per collection release)
│   ├── catalog.json                      (immutable map: dataset_id -> concept/version DOI, record ID, license, file digests)
│   ├── datasets.json                     (public subset of catalog/datasets.json)
│   ├── references.bib
│   ├── participant_overlap.json
│   ├── public_privacy_policy.json
│   └── README.md                         (collection citation & usage guide)
│
├── IHDS Balance — <dataset_id>           (26+ independent records; e.g., santos16, mangalam25, oslo_standstill26)
│   ├── metadata.json                     (readdata manifest with SHA-256s of PUBLIC exported files)
│   ├── <dataset_id>__trials.parquet      (dataset-prefixed filenames prevent local download-folder collisions)
│   ├── <dataset_id>__<modality>.parquet
│   ├── <dataset_id>__sources.parquet
│   └── README.md                         (auto-generated scope, QC caveats, & "cite both" instructions)
│
└── IHDS Balance — Harmonized             (flat feature table Parquet+CSV + harmonized signals; IsDerivedFrom pinned integrated version DOIs)
```

- **DataCite relationships:**
  - Each integrated dataset record declares `IsPartOf → Catalog concept DOI` and `IsDerivedFrom → upstream deposit DOI(s)` (including all 7 child edition DOIs + umbrella DOI for `oslo_standstill26`, and S1 + S2 DOIs for `lions16`, auto-generated from `catalog/datasets.json`).
  - Each Catalog/Index snapshot version declares `HasPart → exact child integrated version DOIs`.
- **Creator attribution ethics:** List the BMClab integration maintainers as `creators` of the derived Zenodo record, and credit upstream dataset authors through `IsDerivedFrom` relations, structured `source.attribution`, and a generated "cite both the original study/dataset and this integrated release" block (avoiding false implication of upstream authorship or endorsement).

## 5. Critical Safeguards & Pitfalls to Enforce

1. **Option-A Public Exporter (`PRIV-02`) before any upload (including sandbox/drafts):**
   - Local `data/integrated/` builds are the *private* faithful tier and MUST NOT be uploaded directly.
   - Implement a dedicated public exporter that applies every rule in [catalog/public_privacy_policy.json](../catalog/public_privacy_policy.json) — including remapping participant identifiers embedded in `trial` keys, linked tables, and `sources.parquet` filenames/paths (e.g., `oreilly25`), stripping/coarsening quasi-identifiers, regenerating `metadata.json` checksums/column dictionaries on the public files, keeping private-production vs public-export provenance cleanly separated, and re-running strict `validate_release(..., allowed_extra_files=("README.md",))` + privacy verification prior to upload.
2. **Clean-history publication boundary (`PRIV-01`) for GitHub–Zenodo software archival:**
   - Connect Zenodo’s GitHub archiver only to the clean-history public repository snapshot (zero legacy `.ipynb` outputs or archived drafts).
3. **Avoid spurious 26-dataset version churn:**
   - Do **not** embed the Zenodo record’s own DOI inside Parquet footers (changing footers would invalidate server-side unchanged-file reuse on new versions).
   - Compute per-dataset publish dirty checks from the dataset’s own public Parquet content hashes + per-dataset metadata (NOT whole-repo `catalog_sha256` or `created_utc`), so adding dataset #27 never triggers 26 unnecessary new versions.
4. **Use the modern InvenioRDM REST API:**
   - Build a thin adapter around InvenioRDM’s draft/record endpoints (file init → binary upload → commit; explicit file import from previous version on new versions) rather than Zenodo’s legacy deposit endpoint (which has a 100 MB file limit and narrower license support).
   - Persist draft IDs and operation state in `catalog/zenodo_releases.json` so uploads are idempotent and resumable; respect Zenodo’s rate limits (`100 req/min` authenticated, `60 req/min` guest, `30 req/min` search) with exponential backoff and an identifiable `User-Agent`.
   - Create a new version from the recorded latest published `record_id` in `catalog/zenodo_releases.json`, keeping an immutable `last_published` snapshot on the slot while a draft is in flight so public consumers continue resolving the last published release; pre-reserve DOIs when cross-linking; hard-fail if any `sandbox.zenodo.org` URL or `10.5072` test DOI leaks into production manifests.
5. **Published Sandbox verification (not drafts):**
   - Public HTTP range reads cannot be tested on unpublished Zenodo drafts. Run a pilot on **`sandbox.zenodo.org`** (published records) covering one small dataset, one multi-GB dataset, and one privacy-minimized export; verify anonymous reads via `readdata.Release.http("https://sandbox.zenodo.org/api/records/<id>/files", suffix="/content", flat=True)` (since `readdata 0.3.2`'s `Release.zenodo()` hardcodes production `zenodo.org`), DuckDB, and Polars (documenting local-download caching for broad scans that would trigger Zenodo HTTP 429).
   - Confirm in sandbox whether new versions automatically remain in the Zenodo Community under curator/trusted-reviewer settings.

## 6. Minimal Automation Surface

Extend [src/ihds_balance/cli.py](../src/ihds_balance/cli.py) (plus one machine-written state file `catalog/zenodo_releases.json`) with six subcommands:

1. `export-public --only <ids>` — apply `public_privacy_policy.json` to private builds, write `<id>__*.parquet` + fresh `metadata.json` + generated `README.md`, and run strict integrity + privacy validation.
2. `sync-zenodo --env sandbox|prod --only <ids>` — idempotently create/resume drafts via InvenioRDM API, import unchanged files from the latest version, upload changed files, and verify Zenodo checksums (metadata-only edits update without minting a new version).
3. `publish-zenodo --env sandbox|prod --only <ids>` — require explicit confirmation, publish verified drafts, attach to the `ihds-balance` Community, and record concept/version DOIs and record IDs into `catalog/zenodo_releases.json`.
4. `publish-index` & `audit-zenodo` — publish a new lightweight Catalog/Index snapshot pinning exact child version DOIs, and run read-only live verification (metadata sync + anonymous `readdata`/DuckDB range reads) on a schedule.
5. `backfill-ispartof --env sandbox|prod --all --yes-publish` — surgically add `IsPartOf → Index concept DOI` (and optionally `--sync-creators`) on already-published child records without minting new versions or altering files/DOIs.
6. `attach-community --env sandbox|prod --all|--only <ids>` — idempotently attach already-published records to the configured `ihds-balance` Zenodo Community and verify live membership.

## 7. Sandbox Pilot Verification (2026-12-07)

Verified end-to-end on **`sandbox.zenodo.org`** across all three SPDX licenses, Option-A privacy minimization, multi-hundred-MB streaming upload, and Index pinning ([catalog/zenodo_releases.json](../catalog/zenodo_releases.json)):

- **Published records:** `audiffren16` (`656442`, `CC-BY-4.0`), `laboissiere16` (`656444`, `CC0-1.0`), `priplata03` (`656446`, `ODC-BY-1.0` → verified Zenodo vocabulary ID `odc-by-1.0`), `oreilly25` (`656448`, Option-A opaque IDs), `harmonized` (`656450`, 645 MB including 446 MB `cop_signals.parquet` streamed cleanly), and `index` (`656452`, pinning all child version DOIs via `HasPart`).
- **Live anonymous HTTP range-read finding (critical for Polars users):** Both `sandbox.zenodo.org` and production `zenodo.org` currently exhibit an upstream server-side uint64 underflow in `Content-Range` when a client sends a suffix range (`Range: bytes=-262144`) larger than the file size (e.g., `Content-Range: bytes 18446744073709290743-1270/1271` on a 1,271-byte Parquet file).
  - **DuckDB** (`read_parquet(url)` / `rel.connect()`) sends `HEAD` followed by explicit byte offsets and works cleanly on **all** file sizes (tiny metadata tables and large signal tables alike).
  - **Polars / `readdata.Release.lazyframe()`** works cleanly via HTTP range reads on all Parquet files **≥ 256 KiB** (verified 2-row slice on 446 MB `cop_signals.parquet` and 1.5 MB `signals.parquet` in ~2 s), while tiny tables **< 256 KiB** (`subjects`, `trials`, `sources`) should be read with DuckDB (`rel.connect()`) or `pl.read_parquet(rel.open_resource(name))`.
- **Community note:** `ihds-balance` was subsequently created on production `zenodo.org`, and all 28 production records (including the `v1.1.0` updates) are attached and verified (`community_review_status = "included"`).

