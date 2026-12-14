"""Option-2 Zenodo/InvenioRDM catalog-driven publisher and live read-only auditor.

Implements the architecture adopted in ``docs/zenodo_publishing_plan.md``:
- One flat Zenodo record per integrated dataset (from ``data/public_exports/<id>/``)
- One Harmonized record (from ``data/harmonized/``)
- One lightweight versioned Catalog/Index record pinning exact child version DOIs
- Shared ``ihds-balance`` Zenodo Community
- Modern InvenioRDM REST API (``/api/records``) with streaming uploads, unchanged-file
  import on new versions, metadata-only in-place edits, rate-limit backoff, and strict
  pre-flight validation + privacy/sandbox-leakage safeguards.

Never uploads private ``data/integrated/`` builds or raw ``datasets/`` sources.
"""

from __future__ import annotations

import email.utils
import hashlib
import html
import http.client
import json
import os
import re
import shutil
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None  # type: ignore[assignment]

from ihds_balance import _resources
from ihds_balance import integration as ihds
from ihds_balance import public_export

DEFAULT_CONFIG_REL = Path("catalog") / "zenodo_config.json"
DEFAULT_STATE_REL = Path("catalog") / "zenodo_releases.json"
SANDBOX_HOST_MARKER = "sandbox.zenodo.org"
SANDBOX_DOI_PREFIX = "10.5072/"
VALID_ENVS = ("sandbox", "prod")
CONTENT_FINGERPRINT_VERSION = 2

# Strict per-environment bindings: (exact HTTPS hostname, required token_env, required doi_prefix) (R-5)
_ENV_BINDINGS: dict[str, tuple[str, str, str]] = {
    "sandbox": ("sandbox.zenodo.org", "ZENODO_SANDBOX_TOKEN", "10.5072"),
    "prod": ("zenodo.org", "ZENODO_TOKEN", "10.5281"),
}

# Keys excluded from per-dataset content_fingerprint so adding dataset #27 or updating
# whole-repo catalog/policy/semantics/toolkit hashes never marks unchanged datasets dirty (C-1).
# Per-dataset privacy rule effects remain fingerprinted via public_export_provenance.rules_applied
# and the exported Parquet file bytes.
_VOLATILE_MANIFEST_KEYS = frozenset(
    {
        "created_utc",
        "exported_utc",
        "source_release_created_utc",
        "git_commit",
        "git_dirty",
        "source_git_commit",
        "exporter_git_commit",
        "exporter_git_dirty",
        "exporter_sha256",
        "catalog_sha256",
        "bibliography_sha256",
        "lockfile_sha256",
        "toolkit_sha256",
        "notebook_sha256",
        "policy_sha256",
        "source_semantics_sha256",
        "qc_reasons_sha256",
        "duckdb_version",
        "toolkit_version",
    }
)


class ZenodoError(RuntimeError):
    """Base error for Zenodo publishing operations."""


class ZenodoSafetyError(ZenodoError):
    """Raised when a safety, privacy, validation, or prod-isolation gate fails."""


class ZenodoAPIError(ZenodoError):
    """Raised when an InvenioRDM HTTP request fails (never includes auth tokens)."""

    def __init__(self, status: int, method: str, path: str, body: str = "") -> None:
        self.status = int(status)
        self.method = method
        self.path = path
        self.body = body[:1000]
        super().__init__(f"InvenioRDM {method} {path} failed with HTTP {self.status}: {self.body}")


@dataclass(frozen=True)
class FileDigest:
    name: str
    path: Path
    size: int
    sha256: str
    md5: str


@dataclass
class SyncResult:
    target: str
    kind: str
    env: str
    action: str
    record_id: str | None = None
    draft_id: str | None = None
    concept_doi: str | None = None
    version_doi: str | None = None
    version: str | None = None
    uploaded_files: list[str] = field(default_factory=list)
    imported_files: list[str] = field(default_factory=list)
    deleted_files: list[str] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class PublishResult:
    target: str
    kind: str
    env: str
    record_id: str
    parent_id: str | None
    concept_doi: str | None
    version_doi: str | None
    record_url: str
    community_attached: bool
    community_review_status: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class AuditRecordResult:
    target: str
    kind: str
    record_id: str
    checks: list[ihds.Check]

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


# ---------------------------------------------------------------------------
# Configuration, state persistence, and safety guards
# ---------------------------------------------------------------------------


def load_zenodo_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load and validate Zenodo environment bindings (exact HTTPS host, token_env, doi_prefix) (R-5)."""
    path = Path(config_path) if config_path is not None else ihds.repo_root() / DEFAULT_CONFIG_REL
    cfg = json.loads(path.read_text(encoding="utf-8"))
    envs = cfg.get("environments")
    if not isinstance(envs, Mapping):
        raise ZenodoSafetyError("Zenodo config missing 'environments' mapping.")
    for env_name, (expected_host, expected_token_env, expected_prefix) in _ENV_BINDINGS.items():
        ecfg = envs.get(env_name)
        if not isinstance(ecfg, Mapping):
            continue
        raw_url = str(ecfg.get("base_url") or "").strip()
        parsed = urllib.parse.urlsplit(raw_url)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() != expected_host:
            raise ZenodoSafetyError(
                f"Zenodo config env={env_name!r} base_url must use https://{expected_host}; got {raw_url!r}"
            )
        tok_env = str(ecfg.get("token_env") or "").strip()
        if tok_env != expected_token_env:
            raise ZenodoSafetyError(
                f"Zenodo config env={env_name!r} token_env must be {expected_token_env!r}; got {tok_env!r}"
            )
        doi_pref = str(ecfg.get("doi_prefix") or "").strip().rstrip("/")
        if doi_pref and doi_pref != expected_prefix:
            raise ZenodoSafetyError(
                f"Zenodo config env={env_name!r} doi_prefix must be {expected_prefix!r}; got {doi_pref!r}"
            )
    return cfg


def _assert_doi_prefix_for_env(env: str, doi: str | None, *, context: str) -> None:
    """Assert that a minted/reserved DOI matches the exact environment prefix (R-5)."""
    if not doi or env not in _ENV_BINDINGS:
        return
    expected_prefix = _ENV_BINDINGS[env][2] + "/"
    if not str(doi).strip().lower().startswith(expected_prefix.lower()):
        raise ZenodoSafetyError(
            f"DOI {doi!r} in {context} does not match expected prefix {expected_prefix!r} for env={env!r}."
        )


def _empty_state(community_slug: str = "ihds-balance") -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "sandbox": {
            "community": {"slug": community_slug, "id": None},
            "index": None,
            "harmonized": None,
            "datasets": {},
        },
        "prod": {
            "community": {"slug": community_slug, "id": None},
            "index": None,
            "harmonized": None,
            "datasets": {},
        },
    }


def load_zenodo_state(state_path: Path | None = None, *, community_slug: str = "ihds-balance") -> dict[str, Any]:
    path = Path(state_path) if state_path is not None else ihds.repo_root() / DEFAULT_STATE_REL
    if not path.is_file():
        return _empty_state(community_slug)
    data = json.loads(path.read_text(encoding="utf-8"))
    for env in VALID_ENVS:
        env_block = data.setdefault(env, {})
        env_block.setdefault("community", {"slug": community_slug, "id": None})
        env_block.setdefault("index", None)
        env_block.setdefault("harmonized", None)
        env_block.setdefault("datasets", {})
    return data


def assert_no_sandbox_leakage(obj: object, *, context: str = "prod payload") -> None:
    """Hard-fail if any sandbox.zenodo.org URL or 10.5072/ test DOI appears in a prod structure."""

    def _walk(val: object, trail: str) -> None:
        if isinstance(val, Mapping):
            for k, v in val.items():
                _walk(k, f"{trail}.{k}")
                _walk(v, f"{trail}.{k}")
        elif isinstance(val, (list, tuple)):
            for idx, v in enumerate(val):
                _walk(v, f"{trail}[{idx}]")
        elif isinstance(val, str):
            low = val.lower()
            if SANDBOX_HOST_MARKER in low or SANDBOX_DOI_PREFIX in low:
                raise ZenodoSafetyError(
                    f"Sandbox URL or 10.5072 test DOI leaked into {context} at {trail}: {val!r}"
                )

    _walk(obj, "$")


def _state_lock_path(path: Path) -> Path:
    """Keep advisory lock outside tracked repo directories so catalog/ stays git-clean (R-9)."""
    key = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"ihds_zenodo_state_{key}.lock"


def save_zenodo_state(
    state: Mapping[str, Any],
    state_path: Path | None = None,
    *,
    touched_slot: tuple[str, str, str] | None = None,
) -> Path:
    """Atomically write ``catalog/zenodo_releases.json`` with advisory locking, slot merge, fsync, and prod isolation (R-3/R-9)."""
    if "prod" in state:
        assert_no_sandbox_leakage(state["prod"], context="zenodo_releases.json['prod']")
    path = Path(state_path) if state_path is not None else ihds.repo_root() / DEFAULT_STATE_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _state_lock_path(path)
    lock_fh = lock_path.open("a+", encoding="utf-8") if _fcntl is not None else None
    try:
        if lock_fh is not None and _fcntl is not None:
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
        to_write: Mapping[str, Any] = state
        if touched_slot is not None and path.is_file():
            # R-3: Re-read latest on-disk state under lock and merge only the touched slot so
            # concurrent CLI runs updating disjoint slots never overwrite each other.
            disk_state = load_zenodo_state(path)
            t_env, t_kind, t_target = touched_slot
            new_val = _get_state_slot(state, t_env, t_kind, t_target)
            if new_val is not None:
                _set_state_slot(disk_state, t_env, t_kind, t_target, json.loads(json.dumps(new_val)))
            if isinstance(state.get(t_env), Mapping) and "community" in state[t_env]:
                comm_in = state[t_env]["community"]
                if isinstance(comm_in, Mapping) and comm_in.get("id"):
                    disk_state[t_env]["community"] = dict(comm_in)
            if "prod" in disk_state:
                assert_no_sandbox_leakage(disk_state["prod"], context="zenodo_releases.json['prod']")
            to_write = disk_state
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        payload = json.dumps(to_write, indent=2, sort_keys=False) + "\n"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if lock_fh is not None:
            try:
                if _fcntl is not None:
                    _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)
            finally:
                lock_fh.close()
    return path


def resolve_token(env: str, config: Mapping[str, Any], *, required: bool = True) -> str | None:
    if env not in VALID_ENVS:
        raise ValueError(f"Unsupported Zenodo environment {env!r}; expected one of {VALID_ENVS}")
    env_cfg = config["environments"][env]
    env_var = str(env_cfg["token_env"])
    token = os.environ.get(env_var, "").strip()
    if required and not token:
        raise ZenodoSafetyError(
            f"Missing required authentication token environment variable {env_var!r} for env={env!r}. "
            f"Export {env_var} before running write/publish operations against {env_cfg['base_url']}."
        )
    return token or None


# ---------------------------------------------------------------------------
# Hashing, fingerprinting, and semantic version bumping
# ---------------------------------------------------------------------------


def hash_file(path: Path) -> FileDigest:
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    size = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            size += len(chunk)
            h_sha.update(chunk)
            h_md5.update(chunk)
    return FileDigest(
        name=path.name,
        path=path,
        size=size,
        sha256=h_sha.hexdigest(),
        md5=h_md5.hexdigest(),
    )


def _strip_volatile_keys(obj: object) -> object:
    if isinstance(obj, Mapping):
        return {
            str(k): _strip_volatile_keys(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
            if str(k) not in _VOLATILE_MANIFEST_KEYS
        }
    if isinstance(obj, list):
        return [_strip_volatile_keys(v) for v in obj]
    return obj


def compute_canonical_manifest_sha256(manifest_doc: Mapping[str, Any]) -> str:
    """Canonical SHA-256 of a manifest after stripping volatile build/export provenance keys (C-1 / C-3)."""
    raw = json.dumps(_strip_volatile_keys(manifest_doc), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_content_fingerprint(
    files: Sequence[FileDigest],
    manifest_doc: Mapping[str, Any] | None = None,
) -> str:
    """Per-dataset content fingerprint immune to whole-repo catalog/git churn (Section 5.3)."""
    payload: dict[str, Any] = {
        "files": [
            {"name": f.name, "size": f.size, "sha256": f.sha256}
            for f in sorted(files, key=lambda x: x.name)
            if f.name != "metadata.json"
        ]
    }
    if manifest_doc is not None:
        payload["manifest"] = _strip_volatile_keys(manifest_doc)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _normalize_creators_for_fp(creators: Any) -> list[dict[str, Any]]:
    """Canonicalize creator entries so locally built and server-expanded metadata hash identically (Z-2)."""
    out: list[dict[str, Any]] = []
    for c in creators or []:
        if not isinstance(c, Mapping):
            continue
        p = c.get("person_or_org") if isinstance(c.get("person_or_org"), Mapping) else {}
        idents = sorted(
            {
                (str(i.get("scheme") or "").strip().lower(), str(i.get("identifier") or "").strip())
                for i in (p.get("identifiers") or [])
                if isinstance(i, Mapping) and i.get("identifier")
            }
        )
        out.append(
            {
                "family_name": str(p.get("family_name") or "").strip(),
                "given_name": str(p.get("given_name") or "").strip(),
                "identifiers": idents,
            }
        )
    return out


def _creators_match(got_creators: Sequence[Any], expected_creators: Sequence[Any]) -> bool:
    """Shared creator family_name + identifier matcher (Z-10)."""
    if len(got_creators) != len(expected_creators):
        return False
    for exp_c, got_c in zip(expected_creators, got_creators, strict=True):
        exp_p = (exp_c.get("person_or_org") or {}) if isinstance(exp_c, Mapping) else {}
        got_p = (got_c.get("person_or_org") or {}) if isinstance(got_c, Mapping) else {}
        if exp_p.get("family_name") != got_p.get("family_name"):
            return False
        got_ids = {(i.get("scheme"), i.get("identifier")) for i in (got_p.get("identifiers") or []) if isinstance(i, Mapping)}
        for ident in exp_p.get("identifiers") or []:
            if isinstance(ident, Mapping) and (ident.get("scheme"), ident.get("identifier")) not in got_ids:
                return False
    return True


def compute_metadata_fingerprint(record_payload: Mapping[str, Any]) -> str:
    """Stable SHA-256 of canonical Zenodo metadata invariant to server-expanded read-only fields (Z-2)."""
    meta = record_payload.get("metadata") if isinstance(record_payload.get("metadata"), Mapping) else {}
    access_raw = record_payload.get("access") if isinstance(record_payload.get("access"), Mapping) else {}
    rt_raw = meta.get("resource_type")
    rt_id = str(rt_raw.get("id") or "") if isinstance(rt_raw, Mapping) else str(rt_raw or "")
    rights_ids = sorted(
        {
            str(r.get("id") or "").strip().lower()
            for r in (meta.get("rights") or [])
            if isinstance(r, Mapping) and r.get("id")
        }
    )
    subjects = sorted(
        {
            str(s.get("subject") or "").strip()
            for s in (meta.get("subjects") or [])
            if isinstance(s, Mapping) and s.get("subject")
        }
    )
    rel_ids = sorted(
        {
            (
                str(r.get("scheme") or "doi").strip().lower(),
                str(r.get("identifier") or "").strip().lower(),
                str((r.get("relation_type") or {}).get("id") or "").strip().lower(),
            )
            for r in (meta.get("related_identifiers") or [])
            if isinstance(r, Mapping) and r.get("identifier")
        }
    )
    canonical = {
        "access": {
            "record": str(access_raw.get("record") or "public"),
            "files": str(access_raw.get("files") or "public"),
        },
        "metadata": {
            "resource_type": rt_id,
            "title": str(meta.get("title") or "").strip(),
            "description": str(meta.get("description") or "").strip(),
            "creators": _normalize_creators_for_fp(meta.get("creators")),
            "rights": rights_ids,
            "subjects": subjects,
            "related_identifiers": rel_ids,
        },
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def bump_patch_version(version: str | None) -> str:
    if not version:
        return "1.0.0"
    parts = version.strip().lstrip("v").split(".")
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        return f"{parts[0]}.{parts[1]}.{int(parts[2]) + 1}"
    return f"{version}.1"


# ---------------------------------------------------------------------------
# Strict pre-flight bundle collection & Index/Harmonized README builders
# ---------------------------------------------------------------------------


def _assert_not_private_dir(directory: Path, root: Path) -> None:
    resolved = directory.resolve()
    for forbidden_rel in (Path("data") / "integrated", Path("datasets")):
        forbidden = (root / forbidden_rel).resolve()
        if resolved == forbidden or forbidden in resolved.parents:
            raise ZenodoSafetyError(
                f"Refusing to publish from private/raw directory {resolved}. "
                "Export minimized public packages via `export-public` first."
            )


def collect_dataset_bundle(
    dataset: str,
    *,
    public_exports_root: Path | None = None,
    catalog_path: Path | None = None,
    policy_path: Path | None = None,
) -> tuple[Path, dict[str, Any], list[FileDigest]]:
    """Validate and hash a single Option-A public dataset package before any Zenodo upload."""
    root = ihds.repo_root()
    pub_root = Path(public_exports_root) if public_exports_root is not None else root / "data" / "public_exports"
    export_dir = pub_root / dataset
    if not export_dir.is_dir() or not (export_dir / "metadata.json").is_file():
        raise ZenodoSafetyError(
            f"Public export package missing for {dataset!r}: {export_dir}. "
            f"Run `python -m ihds_balance.cli export-public --only {dataset}` first."
        )
    _assert_not_private_dir(export_dir, root)

    manifest = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
    if manifest.get("release_tier") != "public_export":
        raise ZenodoSafetyError(
            f"{export_dir / 'metadata.json'} has release_tier={manifest.get('release_tier')!r}; "
            "expected 'public_export'."
        )

    val_checks = ihds.validate_release(
        export_dir,
        strict=True,
        profile="public_export",
        expected_dataset=dataset,
        check_canonical_source=True,
        catalog_path=catalog_path,
    )
    scan_checks = public_export.scan_public_export(export_dir, dataset, policy_path=policy_path)
    failed = [c for c in val_checks + scan_checks if not c.ok]
    if failed:
        summary = "; ".join(f"{c.name} (expected={c.expected}, got={c.observed})" for c in failed[:6])
        raise ZenodoSafetyError(f"Pre-upload validation/privacy check failed for {dataset}: {summary}")

    files: list[FileDigest] = []
    for p in sorted(export_dir.iterdir(), key=lambda x: x.name):
        if p.is_dir():
            raise ZenodoSafetyError(f"Flat Zenodo package {export_dir} must not contain subdirectories: {p.name}")
        files.append(hash_file(p))
    return export_dir, manifest, files


def _render_harmonized_readme(
    manifest: Mapping[str, Any],
    derived_rows: Sequence[Mapping[str, str]],
) -> str:
    derived = manifest.get("derived_from_datasets", [])
    cfg = manifest.get("harmonization_config", {})
    resources = manifest.get("resources", {})
    lic_counts: dict[str, int] = {}
    for row in derived_rows:
        spdx = row.get("license_spdx") or "unknown"
        lic_counts[spdx] = lic_counts.get(spdx, 0) + 1
    lic_summary = ", ".join(f"{cnt} `{spdx}`" for spdx, cnt in sorted(lic_counts.items()))
    odc_ds = sorted(str(row["dataset"]) for row in derived_rows if row.get("license_spdx") == "ODC-BY-1.0")
    odc_note = (
        f" including `ODC-BY-1.0` for {', '.join(f'`{d}`' for d in odc_ds)}"
        if odc_ds
        else ""
    )
    lines = [
        "# `ihds_balance` Harmonized Standing Balance Release",
        "",
        "- **Release tier:** `harmonized`",
        f"- **Schema version:** `{manifest.get('schema_version')}`",
        f"- **Compilation license:** `CC-BY-4.0` (constituent integrated datasets retain their original permissive licenses: {lic_summary or 'see table below'}; downstream users must preserve upstream attributions{odc_note})",
        f"- **Constituent datasets:** `{len(derived)}` ({', '.join(f'`{d}`' for d in derived)})",
        "- **Canonical coordinate frame:** `X = ML (right +)`, `Y = AP (anterior +)`, `Z = V (up +)` (right-handed, force `on_participant`)",
        f"- **Signal standardization:** `fs = {cfg.get('target_fs_hz', 100.0)} Hz`, 4th-order zero-phase Butterworth LPF `{cfg.get('lpf_cutoff_hz', 10.0)} Hz` (skipped if upstream LPF <= 10 Hz), demeaned COP/CoM/horizontal GRF, `T >= {cfg.get('min_duration_s', 20.0)} s`, `fs >= {cfg.get('min_fs_hz', 20.0)} Hz`.",
        "",
        "## Files",
        "",
        "| Resource | File | Rows | Columns |",
        "|---|---|---:|---:|",
    ]
    if isinstance(resources, Mapping):
        for rname, rmeta in resources.items():
            if isinstance(rmeta, Mapping):
                lines.append(
                    f"| `{rname}` | `{rmeta.get('path')}` | {int(rmeta.get('rows', 0)):,} | {int(rmeta.get('column_count', 0))} |"
                )
    lines.append("| `features_csv` | `features.csv` | flat CSV companion of `features.parquet` | — |")
    lines.extend(
        [
            "",
            "## Cite Both (Pinned Integrated Releases & Original Upstream Sources)",
            "",
            "When using this harmonized dataset, cite **both** `ihds_balance` and the original upstream studies/deposits "
            "(each constituent retains its listed SPDX license):",
            "",
            "| Dataset | License | Pinned `ihds_balance` Integrated DOI | Original Upstream Data DOI |",
            "|---|---|---|---|",
        ]
    )
    for row in derived_rows:
        ds_id = row["dataset"]
        spdx = row.get("license_spdx") or "—"
        ihds_doi = row.get("ihds_version_doi") or "—"
        up_doi = row.get("upstream_doi_data") or "—"
        ihds_cell = f"<https://doi.org/{ihds_doi}>" if ihds_doi != "—" else "—"
        up_cell = f"<https://doi.org/{up_doi}>" if up_doi != "—" else "—"
        lines.append(f"| `{ds_id}` | `{spdx}` | {ihds_cell} | {up_cell} |")
    lines.append("")
    return "\n".join(lines)


#: Required files for a production Harmonized Zenodo bundle (Audit #2).
REQUIRED_PROD_HARMONIZED_FILES: frozenset[str] = frozenset(
    {
        "metadata.json",
        "subjects.parquet",
        "records.parquet",
        "features.parquet",
        "features.csv",
        "cop_signals.parquet",
        "grf_signals.parquet",
        "com_signals.parquet",
    }
)

#: Exact 7 public deliverable filenames allowed in a published Zenodo Index bundle (Audit #16).
PUBLIC_INDEX_ALLOWLIST: frozenset[str] = frozenset(
    {
        "catalog.json",
        "datasets.json",
        "references.bib",
        "participant_overlap.json",
        "protocol_metadata.json",
        "public_privacy_policy.json",
        "README.md",
    }
)


def _intended_files_dict(local_files: Sequence[FileDigest]) -> dict[str, dict[str, Any]]:
    return {
        f.name: {"size": f.size, "sha256": f.sha256, "md5": f.md5}
        for f in sorted(local_files, key=lambda x: x.name)
    }


def _is_frozen_v1_harmonized_manifest(
    manifest: Mapping[str, Any],
    env_state: Mapping[str, Any],
    harmonized_dir: Path | None,
) -> bool:
    """Return True ONLY when ``harmonized_dir`` matches the exact frozen published v1.0.0 release (INCLUDING README.md)."""
    if harmonized_dir is None or "input_lineage" in manifest:
        return False
    h_slot = env_state.get("harmonized")
    if not isinstance(h_slot, Mapping) or h_slot.get("status") != "published" or h_slot.get("version") != "1.0.0":
        return False
    pub_files = h_slot.get("files")
    if not isinstance(pub_files, Mapping) or "metadata.json" not in pub_files:
        return False
    for fname, fmeta in pub_files.items():
        p = Path(harmonized_dir) / str(fname)
        if not p.is_file():
            return False
        if hash_file(p).sha256 != fmeta.get("sha256"):
            return False
    return True


def _required_consumed_resources(hspec: Mapping[str, Any], exp_resources: Mapping[str, Any]) -> set[str]:
    """Return the complete set of public_export resource names required to harmonize one dataset."""
    req: set[str] = {"trials"}
    if "subjects" in exp_resources:
        req.add("subjects")
    if str(hspec.get("grain") or "") == "epoch":
        req.add("epochs")
    for mod in ("cop", "com", "grf"):
        mspec = hspec.get(mod)
        if isinstance(mspec, Mapping) and mspec.get("resource"):
            req.add(str(mspec["resource"]))
    return req


def verify_harmonized_constituent_digests(
    manifest: Mapping[str, Any],
    env_state: Mapping[str, Any],
    *,
    public_exports_root: Path | None = None,
    harmonization_map_path: Path | None = None,
    harmonized_dir: Path | None = None,
) -> None:
    """Verify production Harmonized bundle identity, contributors, provenance, and exact per-input lineage (Audit #2)."""
    root = ihds.repo_root()
    pub_root = Path(public_exports_root) if public_exports_root is not None else root / "data" / "public_exports"
    hmap_path = Path(harmonization_map_path) if harmonization_map_path is not None else root / "catalog" / "harmonization_map.json"

    # 1. Identity, publishability, and clean provenance checks
    if manifest.get("dataset") != "ihds_balance_harmonized":
        raise ZenodoSafetyError(
            f"Refusing prod Harmonized sync: manifest dataset={manifest.get('dataset')!r} != 'ihds_balance_harmonized'."
        )
    if manifest.get("stage") != "harmonization" or manifest.get("release_tier") != "harmonized":
        raise ZenodoSafetyError(
            f"Refusing prod Harmonized sync: expected stage='harmonization' & release_tier='harmonized', "
            f"got stage={manifest.get('stage')!r}, release_tier={manifest.get('release_tier')!r}."
        )
    if manifest.get("publishable") is False:
        raise ZenodoSafetyError("Refusing prod Harmonized sync: manifest is explicitly marked publishable=False.")
    if manifest.get("git_dirty") is not False:
        raise ZenodoSafetyError(
            f"Refusing prod Harmonized sync: dirty/unverified Git provenance (git_dirty={manifest.get('git_dirty')!r})."
        )

    # 2. Reviewed contributor inventory must match the full harmonized dataset map
    hmap = json.loads(hmap_path.read_text(encoding="utf-8"))
    hmap_ds = hmap.get("harmonized_datasets") or hmap.get("datasets") or {}
    expected_contributors = sorted(str(k) for k in hmap_ds.keys())
    actual_contributors = sorted(str(x) for x in (manifest.get("derived_from_datasets") or []))
    if actual_contributors != expected_contributors:
        missing = sorted(set(expected_contributors) - set(actual_contributors))
        extra = sorted(set(actual_contributors) - set(expected_contributors))
        raise ZenodoSafetyError(
            f"Refusing prod Harmonized sync: contributor inventory mismatch "
            f"(expected {len(expected_contributors)} harmonized datasets; missing={missing}, extra={extra})."
        )

    # 3. Verify every constituent is published in state AND local public_export matches published state
    frozen_v1 = _is_frozen_v1_harmonized_manifest(manifest, env_state, harmonized_dir)
    lineage = manifest.get("input_lineage")
    if not frozen_v1 and not isinstance(lineage, Mapping):
        raise ZenodoSafetyError(
            "Refusing prod Harmonized sync: manifest lacks per-input 'input_lineage' binding consumed bytes to published "
            "constituents (only the exact frozen published v1.0.0 release is exempt for read-only noop verification)."
        )

    ds_state = env_state.get("datasets", {}) if isinstance(env_state.get("datasets"), Mapping) else {}
    for ds_id in actual_contributors:
        entry = ds_state.get(ds_id)
        if not isinstance(entry, Mapping) or entry.get("status") != "published" or not entry.get("version_doi"):
            raise ZenodoSafetyError(f"Constituent {ds_id!r} is not published with a version DOI in state.")
        exp_dir = pub_root / str(ds_id)
        if not (exp_dir / "metadata.json").is_file():
            raise ZenodoSafetyError(f"Local public_export missing for constituent {ds_id!r}: {exp_dir}")
        pub_files = entry.get("files") or {}
        local_meta_dig = hash_file(exp_dir / "metadata.json")
        exp_manifest = json.loads((exp_dir / "metadata.json").read_text(encoding="utf-8"))
        local_bundle_digs: list[FileDigest] = []
        meta_matches_published_fp = False

        for fname, fmeta in sorted(pub_files.items()):
            if not (fname.endswith(".parquet") or fname == "metadata.json"):
                continue
            p = exp_dir / fname
            if not p.is_file():
                raise ZenodoSafetyError(f"Constituent {ds_id!r} missing local file {fname!r} vs published state.")
            dig = local_meta_dig if fname == "metadata.json" else hash_file(p)
            local_bundle_digs.append(dig)
            if fname.endswith(".parquet") and dig.sha256 != fmeta.get("sha256"):
                raise ZenodoSafetyError(
                    f"Constituent {ds_id!r} file {fname!r} local SHA-256 differs from published Zenodo version "
                    f"{entry.get('version_doi')}; rebuild/reconcile before publishing Harmonized."
                )

        # C-3: metadata.json embeds volatile timestamps/git commits on re-export. Accept either an exact
        # byte match OR an exact canonical content_fingerprint match (all non-metadata files + non-volatile
        # manifest fields identical to the published Zenodo version).
        pub_meta_entry = pub_files.get("metadata.json")
        if isinstance(pub_meta_entry, Mapping) and pub_meta_entry.get("sha256"):
            if local_meta_dig.sha256 == pub_meta_entry.get("sha256"):
                meta_matches_published_fp = True
            else:
                pub_fp = entry.get("content_fingerprint")
                all_local_files = [
                    hash_file(fp) for fp in sorted(exp_dir.iterdir(), key=lambda x: x.name) if fp.is_file()
                ]
                local_fp = compute_content_fingerprint(all_local_files, exp_manifest)
                if pub_fp and local_fp == pub_fp:
                    meta_matches_published_fp = True
                else:
                    raise ZenodoSafetyError(
                        f"Constituent {ds_id!r} file 'metadata.json' local SHA-256 and content_fingerprint differ "
                        f"from published Zenodo version {entry.get('version_doi')}; rebuild/reconcile before publishing Harmonized."
                    )

        # 4. Bind the harmonized bundle's recorded input_lineage directly to the published constituent digests
        if not frozen_v1:
            assert isinstance(lineage, Mapping)
            ds_lin = lineage.get(ds_id)
            if not isinstance(ds_lin, Mapping):
                raise ZenodoSafetyError(f"Harmonized manifest input_lineage missing entry for constituent {ds_id!r}.")
            pub_meta_sha = (pub_files.get("metadata.json") or {}).get("sha256")
            lin_meta_sha = str(ds_lin.get("manifest_sha256") or "").lower()
            if pub_meta_sha:
                exact_pub_match = lin_meta_sha == str(pub_meta_sha).lower()
                reexported_fp_match = meta_matches_published_fp and lin_meta_sha == local_meta_dig.sha256.lower()
                if not (exact_pub_match or reexported_fp_match):
                    raise ZenodoSafetyError(
                        f"Harmonized input_lineage manifest_sha256 mismatch for {ds_id!r}: "
                        f"bundle={ds_lin.get('manifest_sha256')} != published={pub_meta_sha}"
                    )
            res_hashes = ds_lin.get("resources_sha256")
            if not isinstance(res_hashes, Mapping) or not res_hashes:
                raise ZenodoSafetyError(f"Harmonized input_lineage missing resources_sha256 for {ds_id!r}.")
            exp_resources = exp_manifest.get("resources") if isinstance(exp_manifest.get("resources"), Mapping) else {}
            hspec = hmap_ds.get(ds_id) if isinstance(hmap_ds, Mapping) else None
            if isinstance(hspec, Mapping):
                required_res = _required_consumed_resources(hspec, exp_resources)
                missing_res = sorted(required_res - set(res_hashes.keys()))
                if missing_res:
                    raise ZenodoSafetyError(
                        f"Harmonized input_lineage for {ds_id!r} omits required consumed resource(s): {missing_res} "
                        f"(recorded={sorted(res_hashes.keys())}, required={sorted(required_res)})."
                    )
            for rname, rsha in sorted(res_hashes.items()):
                rm = exp_resources.get(rname) if isinstance(exp_resources, Mapping) else None
                fname_key = str(rm["path"]) if isinstance(rm, Mapping) and rm.get("path") else f"{ds_id}__{rname}.parquet"
                pub_fmeta = pub_files.get(fname_key)
                if not isinstance(pub_fmeta, Mapping) or not pub_fmeta.get("sha256"):
                    raise ZenodoSafetyError(
                        f"Harmonized input_lineage resource {ds_id}.{rname} ({fname_key}) not found in published Zenodo state."
                    )
                if str(rsha).lower() != str(pub_fmeta["sha256"]).lower():
                    raise ZenodoSafetyError(
                        f"Harmonized input_lineage SHA-256 mismatch for {ds_id}.{rname} ({fname_key}): "
                        f"bundle={rsha} != published={pub_fmeta['sha256']}"
                    )


def collect_harmonized_bundle(
    *,
    harmonized_dir: Path | None = None,
    catalog_path: Path | None = None,
    derived_rows: Sequence[Mapping[str, str]] = (),
    ensure_readme: bool = True,
    env: str = "sandbox",
) -> tuple[Path, dict[str, Any], list[FileDigest]]:
    """Validate and hash the harmonized release directory before Zenodo upload."""
    root = ihds.repo_root()
    hdir = Path(harmonized_dir) if harmonized_dir is not None else root / "data" / "harmonized"
    if not hdir.is_dir() or not (hdir / "metadata.json").is_file():
        raise ZenodoSafetyError(f"Harmonized release missing: {hdir}")
    _assert_not_private_dir(hdir, root)

    manifest = json.loads((hdir / "metadata.json").read_text(encoding="utf-8"))
    if env == "prod":
        if manifest.get("dataset") != "ihds_balance_harmonized":
            raise ZenodoSafetyError(f"Prod harmonized manifest dataset mismatch: {manifest.get('dataset')!r}")
        if manifest.get("publishable") is False:
            raise ZenodoSafetyError("Refusing to collect prod harmonized bundle marked publishable=False.")
        missing_prod = sorted(f for f in REQUIRED_PROD_HARMONIZED_FILES if not (hdir / f).is_file())
        if missing_prod:
            raise ZenodoSafetyError(
                f"Prod harmonized bundle {hdir} is missing required deliverable(s): {missing_prod}"
            )

    # Validate BEFORE writing or modifying README.md on disk (Audit #2)
    checks = ihds.validate_release(
        hdir,
        strict=True,
        profile="harmonization",
        expected_dataset="ihds_balance_harmonized",
        check_canonical_source=False,
        require_clean_git=(env == "prod"),
        catalog_path=catalog_path,
    )
    failed = [c for c in checks if not c.ok]
    if failed:
        summary = "; ".join(f"{c.name} (expected={c.expected}, got={c.observed})" for c in failed[:6])
        raise ZenodoSafetyError(f"Pre-upload harmonization validation failed: {summary}")

    readme_text = _render_harmonized_readme(manifest, derived_rows)
    if env == "prod":
        assert_no_sandbox_leakage(manifest, context="harmonized metadata.json")
        assert_no_sandbox_leakage(readme_text, context="harmonized README.md")
    if ensure_readme:
        readme_path = hdir / "README.md"
        if not readme_path.is_file() or readme_path.read_text(encoding="utf-8") != readme_text:
            readme_path.write_text(readme_text, encoding="utf-8")

    # Verify features.csv row count and recorded SHA-256 digest (S05 / R-6)
    csv_path = hdir / "features.csv"
    if csv_path.is_file():
        expected_rows = int(((manifest.get("resources") or {}).get("features") or {}).get("rows", -1))
        with csv_path.open("r", encoding="utf-8") as fh:
            csv_rows = sum(1 for _ in fh) - 1
        if expected_rows >= 0 and csv_rows != expected_rows:
            raise ZenodoSafetyError(
                f"Harmonized features.csv row count ({csv_rows}) does not match features.parquet ({expected_rows})."
            )
        expected_csv_sha = str(manifest.get("features_csv_sha256") or "").strip().lower()
        if expected_csv_sha:
            actual_csv_sha = hash_file(csv_path).sha256.lower()
            if actual_csv_sha != expected_csv_sha:
                raise ZenodoSafetyError(
                    f"Harmonized features.csv SHA-256 mismatch: disk={actual_csv_sha} != manifest={expected_csv_sha}."
                )
        if env == "prod":
            # Fast check on text headers/sample + full scan for sandbox markers
            csv_text = csv_path.read_text(encoding="utf-8", errors="ignore")
            assert_no_sandbox_leakage(csv_text, context="harmonized features.csv")

    files: list[FileDigest] = []
    for p in sorted(hdir.iterdir(), key=lambda x: x.name):
        if p.is_dir():
            raise ZenodoSafetyError(f"Harmonized release {hdir} must be flat; found directory {p.name}")
        if not ensure_readme and p.name == "README.md":
            # In dry-run mode, hash the prospective README bytes without mutating disk (S04)
            rb = readme_text.encode("utf-8")
            files.append(
                FileDigest(
                    name="README.md",
                    path=p,
                    size=len(rb),
                    sha256=hashlib.sha256(rb).hexdigest(),
                    md5=hashlib.md5(rb).hexdigest(),
                )
            )
        else:
            files.append(hash_file(p))
    if not ensure_readme and not any(f.name == "README.md" for f in files):
        rb = readme_text.encode("utf-8")
        files.append(
            FileDigest(
                name="README.md",
                path=hdir / "README.md",
                size=len(rb),
                sha256=hashlib.sha256(rb).hexdigest(),
                md5=hashlib.md5(rb).hexdigest(),
            )
        )
        files.sort(key=lambda x: x.name)
    return hdir, manifest, files


# Generic structural privacy gate patterns for the Index bundle (R-7: never hard-code sensitive values in regex literals)
_INDEX_FORBIDDEN_DISCLOSURE_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("singleton_enumeration", re.compile(r"\([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?(?:/[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?){2,}\)")),
    ("rare_cell_count_disclosure", re.compile(r"\b[A-Z][a-z]+\s*=\s*[1-5]\b")),
    ("oreilly25_raw_code", public_export._OREILLY_UNMAPPED_PREFIX_RE),
    ("home_path", public_export._HOME_PATH_RE),
    ("mac_address", public_export._MAC_RE),
)


def _sanitize_public_catalog_for_index(full_cat: Mapping[str, Any]) -> dict[str, Any]:
    """Produce a privacy-sanitized public datasets.json for the Zenodo Index (B01 / C-4)."""
    public_cat = json.loads(json.dumps(full_cat))
    sanitized_datasets: list[dict[str, Any]] = []
    for d in public_cat.get("datasets", []):
        if not isinstance(d, dict):
            continue
        d.pop("local_source_dir", None)
        ds_id = str(d.get("id") or "")
        d_clean = public_export._sanitize_json_obj(d, dataset=ds_id, opaque_maps={})
        assert isinstance(d_clean, dict)
        # C-4: Apply clinical overlap wording redaction uniformly across all dataset entries
        # (including bargiotas21's overlap caveat referencing audiffren16).
        caveats = d_clean.get("known_qc_caveats")
        if isinstance(caveats, list):
            d_clean["known_qc_caveats"] = [
                re.sub(r"\b9\s+Parkinsonism\s+Faller\s+subjects\b", "9 Faller subjects", c, flags=re.I)
                if isinstance(c, str)
                else c
                for c in caveats
            ]
        if ds_id == "oreilly25":
            raw_dump = json.dumps(d_clean)
            if public_export._OREILLY_UNMAPPED_PREFIX_RE.search(raw_dump):
                raise ZenodoSafetyError(
                    "Index privacy gate failed: oreilly25 raw subject codes remained in public datasets.json"
                )
        sanitized_datasets.append(d_clean)
    public_cat["datasets"] = sanitized_datasets
    return public_cat


def _sanitize_privacy_policy_for_index(raw_policy: Mapping[str, Any]) -> dict[str, Any]:
    """Sanitize public_privacy_policy.json for the Zenodo Index (C-4).

    Preserves every machine-readable rule (dataset/resource/column/action) while stripping
    dropped singleton attribute enumerations, rare demographic cell counts, and clinical
    overlap labels from free-text ``rationale`` strings.
    """
    doc = json.loads(json.dumps(raw_policy))
    for rule in doc.get("rules", []):
        if not isinstance(rule, dict):
            continue
        rat = rule.get("rationale")
        if not isinstance(rat, str):
            continue
        col = str(rule.get("column") or "")
        if col == "nationality":
            rule["rationale"] = "Sensitive demographic attribute with rare/singleton categories unnecessary for sway analysis"
        elif col == "skin_color":
            rule["rationale"] = (
                "Sensitive demographic attribute (LGPD Art. 5 II / GDPR Art. 9) with rare categories unnecessary for sway analysis"
            )
        else:
            # Strip any parenthetical singleton enumerations or rare cell counts if present
            cleaned = re.sub(r"\s*\([^)]*(?:=|(?:/[A-Z][a-z]+){2,})[^)]*\)", "", rat)
            cleaned = re.sub(r"\bparkinsonism\b", "clinical cohort", cleaned, flags=re.I)
            rule["rationale"] = cleaned.strip()
    return doc


def _assert_index_privacy_clean(public_paths: Sequence[Path]) -> None:
    """Run an all-file privacy scan over every deliverable in a staged Index bundle (C-4)."""
    for p in public_paths:
        text = p.read_text(encoding="utf-8", errors="ignore")
        for label, rx in _INDEX_FORBIDDEN_DISCLOSURE_RES:
            m = rx.search(text)
            if m is not None:
                raise ZenodoSafetyError(
                    f"Index privacy gate failed ({label}) in {p.name}: matched {m.group(0)!r}"
                )
        if p.name in {"datasets.json", "participant_overlap.json", "public_privacy_policy.json"}:
            if "parkinsonism" in text.lower():
                raise ZenodoSafetyError(
                    f"Index privacy gate failed: clinical overlap term 'parkinsonism' remained in {p.name}"
                )
        if p.name == "participant_overlap.json" and "diagnosis_via_overlap" in text.lower():
            raise ZenodoSafetyError(
                f"Index privacy gate failed: 'diagnosis_via_overlap' remained in {p.name}"
            )


def _sanitize_participant_overlap_for_index(raw_overlap: Mapping[str, Any]) -> dict[str, Any]:
    """Strip clinical disease labels from the public Index copy of participant_overlap.json (LLMs, findings B3 and B02)."""
    doc = json.loads(json.dumps(raw_overlap))
    for item in doc.get("confirmed_overlaps", []):
        if not isinstance(item, dict):
            continue
        if item.get("pair_id") == "audiffren16_bargiotas21":
            item["pooling_rule"] = (
                "Do not pool both datasets without dropping one copy of these 9 overlapping subjects (18 trials). "
                "See individual dataset metadata for cohort details."
            )
        for pair in item.get("subject_pairs", []):
            if isinstance(pair, dict):
                pair.pop("bargiotas21_disease", None)
    text_dump = json.dumps(doc)
    if "parkinsonism" in text_dump.lower() or "diagnosis_via_overlap" in text_dump.lower():
        raise ZenodoSafetyError(
            "Index privacy gate failed: clinical overlap label remained in public participant_overlap.json"
        )
    return doc


def build_index_bundle(
    env: str,
    state: Mapping[str, Any],
    *,
    out_dir: Path | None = None,
    catalog_path: Path | None = None,
    repo_root: Path | None = None,
    require_complete: bool | None = None,
) -> tuple[Path, dict[str, Any], list[FileDigest]]:
    """Build the lightweight Catalog/Index Zenodo record bundle for ``env``."""
    root = Path(repo_root) if repo_root is not None else ihds.repo_root()
    cat_path = Path(catalog_path) if catalog_path is not None else root / "catalog" / "datasets.json"
    default_stage = root / "data" / "public_exports" / f"_index_{env}"
    target_dir = Path(out_dir) if out_dir is not None else default_stage
    if target_dir.exists():
        # Z-6: Never overwrite a non-empty user-supplied --out directory unless it carries our own staging marker
        marker = target_dir / ".ihds_index_stage"
        existing_entries = list(target_dir.iterdir())
        if target_dir.resolve() != default_stage.resolve() and existing_entries and not marker.is_file():
            raise ZenodoSafetyError(
                f"Refusing to overwrite non-empty --out directory {target_dir} that was not created by build_index_bundle "
                "(missing .ihds_index_stage marker). Choose an empty or new output directory."
            )

    # Audit #16: Build completely in a sibling temporary directory and promote atomically so a
    # validation failure or interrupted rebuild NEVER destroys the previous local Index bundle.
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = target_dir.parent / f".{target_dir.name}.tmp.{os.getpid()}.{hashlib.sha256(os.urandom(8)).hexdigest()[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=False)
    try:
        (stage_dir / ".ihds_index_stage").write_text("ihds_balance_index_stage\n", encoding="utf-8")

        env_state = state[env]
        full_cat = json.loads(cat_path.read_text(encoding="utf-8"))
        cat_by_id = {str(d["id"]): d for d in full_cat["datasets"] if d.get("status") == "included"}

        enforce_complete = (env == "prod") if require_complete is None else require_complete

        # 1. Privacy-sanitized public datasets.json (B01)
        public_cat = _sanitize_public_catalog_for_index(full_cat)
        (stage_dir / "datasets.json").write_text(json.dumps(public_cat, indent=2) + "\n", encoding="utf-8")

        # 2. Machine-readable catalog.json pinning exact published child DOIs and SHA-256 digests
        published_datasets: dict[str, Any] = {}
        missing_or_unpub: list[str] = []
        for ds_id in sorted(cat_by_id):
            entry = env_state.get("datasets", {}).get(ds_id)
            if not isinstance(entry, Mapping) or entry.get("status") != "published" or not entry.get("version_doi"):
                missing_or_unpub.append(ds_id)
                continue
            cat_d = cat_by_id[ds_id]
            published_datasets[ds_id] = {
                "record_id": entry.get("record_id"),
                "parent_id": entry.get("parent_id"),
                "concept_doi": entry.get("concept_doi"),
                "version_doi": entry.get("version_doi"),
                "version": entry.get("version"),
                "record_url": entry.get("record_url"),
                "license_spdx": cat_d.get("license_spdx"),
                "upstream_doi_data": cat_d.get("doi_data"),
                "upstream_doi_article": cat_d.get("doi_article"),
                "files": {
                    fname: {"size": fmeta.get("size"), "sha256": fmeta.get("sha256")}
                    for fname, fmeta in sorted((entry.get("files") or {}).items())
                },
            }

        harm_entry = env_state.get("harmonized")
        published_harm = None
        if isinstance(harm_entry, Mapping) and harm_entry.get("status") == "published" and harm_entry.get("version_doi"):
            published_harm = {
                "record_id": harm_entry.get("record_id"),
                "parent_id": harm_entry.get("parent_id"),
                "concept_doi": harm_entry.get("concept_doi"),
                "version_doi": harm_entry.get("version_doi"),
                "version": harm_entry.get("version"),
                "record_url": harm_entry.get("record_url"),
                "license_spdx": "CC-BY-4.0",
                "files": {
                    fname: {"size": fmeta.get("size"), "sha256": fmeta.get("sha256")}
                    for fname, fmeta in sorted((harm_entry.get("files") or {}).items())
                },
            }

        if enforce_complete:
            if missing_or_unpub:
                raise ZenodoSafetyError(
                    f"Cannot build complete {env!r} Index: {len(missing_or_unpub)} integrated dataset(s) not yet published "
                    f"with a version DOI ({missing_or_unpub[:8]})."
                )
            if published_harm is None:
                raise ZenodoSafetyError(
                    f"Cannot build complete {env!r} Index: Harmonized record is not yet published with a version DOI."
                )

        index_doc = {
            "schema_version": "1.0",
            "environment": env,
            "community_slug": env_state.get("community", {}).get("slug", "ihds-balance"),
            "dataset_count": len(published_datasets),
            "datasets": published_datasets,
            "harmonized": published_harm,
        }
        (stage_dir / "catalog.json").write_text(json.dumps(index_doc, indent=2) + "\n", encoding="utf-8")

        # 3. Copy canonical reference files (sanitizing participant_overlap.json for public Index)
        bib_p = root / "references.bib"
        if bib_p.is_file():
            shutil.copy2(bib_p, stage_dir / "references.bib")
        pol_p = root / "catalog" / "public_privacy_policy.json"
        if pol_p.is_file():
            pol_clean = _sanitize_privacy_policy_for_index(json.loads(pol_p.read_text(encoding="utf-8")))
            (stage_dir / "public_privacy_policy.json").write_text(
                json.dumps(pol_clean, indent=2) + "\n", encoding="utf-8"
            )
        ov_p = root / "catalog" / "participant_overlap.json"
        if ov_p.is_file():
            ov_clean = _sanitize_participant_overlap_for_index(json.loads(ov_p.read_text(encoding="utf-8")))
            (stage_dir / "participant_overlap.json").write_text(json.dumps(ov_clean, indent=2) + "\n", encoding="utf-8")
        pm_p = root / "catalog" / "protocol_metadata.json"
        if not pm_p.is_file():
            raise ZenodoSafetyError(f"Missing required protocol metadata registry for Index bundle: {pm_p}")
        try:
            pm_doc = json.loads(pm_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ZenodoSafetyError(f"Malformed JSON in {pm_p}: {exc}") from exc
        cat_included = list(cat_by_id.keys())
        hmap_p = root / "catalog" / "harmonization_map.json"
        harm_ids_check: set[str] | None = None
        if hmap_p.is_file():
            hmap_doc = json.loads(hmap_p.read_text(encoding="utf-8"))
            harm_ids_check = set((hmap_doc.get("harmonized_datasets") or {}).keys())
        try:
            _resources.validate_protocol_metadata(
                pm_doc,
                expected_dataset_ids=cat_included or None,
                harmonized_ids=harm_ids_check,
            )
        except ValueError as exc:
            raise ZenodoSafetyError(f"Invalid {pm_p} for Zenodo Index bundle: {exc}") from exc
        (stage_dir / "protocol_metadata.json").write_text(json.dumps(pm_doc, indent=2) + "\n", encoding="utf-8")

        # 4. Generate collection README.md
        readme_lines = [
            "# IHDS Balance — Catalog & Release Index",
            "",
            "Lightweight versioned catalog snapshot pinning the exact Zenodo version DOIs, licenses, "
            "file SHA-256 checksums, bibliography (`references.bib`), quiet-standing protocol metadata "
            "(`protocol_metadata.json`), cross-study participant overlap registry (`participant_overlap.json`), "
            "and Option-A public privacy policy (`public_privacy_policy.json`) "
            "for the **Integrated and Harmonized Dataset of Standing Balance (`ihds_balance`)**.",
            "",
            f"- **Environment:** `{env}`",
            f"- **Published integrated datasets in this index:** `{len(published_datasets)}`",
            f"- **Harmonized release included:** `{'yes' if published_harm else 'no'}`",
            "",
            "## Published Records",
            "",
            "| Target | License | Version | Version DOI | Concept DOI |",
            "|---|---|---|---|---|",
        ]
        for ds_id, info in published_datasets.items():
            vdoi = info.get("version_doi") or "—"
            cdoi = info.get("concept_doi") or "—"
            readme_lines.append(
                f"| `{ds_id}` | `{info.get('license_spdx')}` | `{info.get('version')}` | `{vdoi}` | `{cdoi}` |"
            )
        if published_harm:
            readme_lines.append(
                f"| `harmonized` | `CC-BY-4.0` | `{published_harm.get('version')}` | "
                f"`{published_harm.get('version_doi') or '—'}` | `{published_harm.get('concept_doi') or '—'}` |"
            )
        readme_lines.extend(
            [
                "",
                "## Quickstart (`readdata` + DuckDB)",
                "",
                "```python",
                "from readdata import Release",
                "rel = Release.zenodo(<record_id>)           # production zenodo.org record ID from catalog.json",
                "con = rel.connect()                         # DuckDB connection (HTTP range reads on all table sizes)",
                "trials = con.sql('SELECT * FROM trials').pl()",
                "signals = rel.lazyframe('signals').limit(100).collect()  # Polars range read (files >= 256 KiB)",
                "```",
                "",
                "> **Note on small Zenodo files (< 256 KiB) with Polars:** Zenodo's HTTP server currently returns an "
                "overflowed `Content-Range` header when Polars sends a `bytes=-262144` suffix range on files smaller "
                "than 256 KiB (e.g., `subjects`/`trials`/`sources`). Use DuckDB (`rel.connect()`) or "
                "`pl.read_parquet(rel.open_resource('trials'))` for small metadata tables; `rel.lazyframe(...)` "
                "works directly on larger Parquet signal tables (>= 256 KiB).",
                "",
            ]
        )
        readme_text = "\n".join(readme_lines)
        (stage_dir / "README.md").write_text(readme_text, encoding="utf-8")

        # 5. Full-bundle sandbox-leakage scan & exact 7-file public deliverable allowlist (B04 / Audit #16)
        public_paths = [
            p
            for p in sorted(stage_dir.iterdir(), key=lambda x: x.name)
            if p.is_file() and p.name != ".ihds_index_stage"
        ]
        found_names = {p.name for p in public_paths}
        if found_names != PUBLIC_INDEX_ALLOWLIST:
            raise ZenodoSafetyError(
                f"Index bundle deliverable mismatch: expected exact allowlist {sorted(PUBLIC_INDEX_ALLOWLIST)}, "
                f"got {sorted(found_names)}"
            )
        _assert_index_privacy_clean(public_paths)
        if env == "prod":
            for p in public_paths:
                assert_no_sandbox_leakage(p.read_text(encoding="utf-8", errors="ignore"), context=f"index/{p.name}")

        # 6. Atomic sibling promotion (swap via backup so existing target_dir is never lost on error)
        backup_dir: Path | None = None
        if target_dir.exists():
            backup_dir = target_dir.parent / f".{target_dir.name}.bak.{os.getpid()}.{hashlib.sha256(os.urandom(4)).hexdigest()[:6]}"
            target_dir.rename(backup_dir)
        try:
            stage_dir.rename(target_dir)
        except BaseException:
            if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
                backup_dir.rename(target_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except BaseException:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    final_paths = [
        p
        for p in sorted(target_dir.iterdir(), key=lambda x: x.name)
        if p.is_file() and p.name != ".ihds_index_stage"
    ]
    files = [hash_file(p) for p in final_paths]
    return target_dir, index_doc, files


# ---------------------------------------------------------------------------
# InvenioRDM metadata payload builders
# ---------------------------------------------------------------------------


def _dedup_related_identifiers(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for item in items:
        ident = str(item.get("identifier", "")).strip()
        if not ident:
            continue
        scheme = str(item.get("scheme", "doi")).strip().lower()
        rel_id = str((item.get("relation_type") or {}).get("id", "")).strip().lower()
        key = (scheme, ident.lower(), rel_id)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "identifier": ident,
                "scheme": scheme,
                "relation_type": {"id": rel_id},
            }
        )
    return out


def _spdx_to_zenodo_rights(spdx: str, config: Mapping[str, Any]) -> list[dict[str, str]]:
    mapping = config.get("spdx_to_zenodo_license", {})
    zid = mapping.get(spdx)
    if not zid:
        raise ZenodoSafetyError(f"Unmapped SPDX license {spdx!r}; allowed: {sorted(mapping)}")
    return [{"id": str(zid)}]


def _format_upstream_attribution(source: Mapping[str, Any]) -> str:
    attr = source.get("attribution")
    if isinstance(attr, Mapping):
        creators = attr.get("creators")
        creator_str = "; ".join(str(c) for c in creators) if isinstance(creators, list) else str(creators or "")
        title = str(attr.get("title") or "")
        year = str(attr.get("year") or "")
        doi = str(attr.get("doi") or source.get("doi_data") or "")
        parts = [p for p in (creator_str, f"({year})" if year else "", title, f"DOI: {doi}" if doi else "") if p]
        return " ".join(parts)
    return str(attr or "")


def build_dataset_record_payload(
    dataset: str,
    cat_entry: Mapping[str, Any],
    manifest_doc: Mapping[str, Any],
    config: Mapping[str, Any],
    env_state: Mapping[str, Any],
    *,
    env: str,
    version: str = "1.0.0",
    publication_date: str | None = None,
) -> dict[str, Any]:
    """Build an InvenioRDM REST API record payload for one integrated public dataset."""
    pub_date = publication_date or datetime.now(UTC).strftime("%Y-%m-%d")
    src = manifest_doc.get("source", {}) if isinstance(manifest_doc.get("source"), Mapping) else {}
    spdx = str(src.get("license_spdx") or cat_entry.get("license_spdx") or "")
    doi_data = str(src.get("doi_data") or cat_entry.get("doi_data") or "").strip()
    doi_concept = str(cat_entry.get("doi_data_concept") or "").strip()
    doi_article = str(src.get("doi_article") or cat_entry.get("doi_article") or "").strip()
    scope = str(manifest_doc.get("eligible_scope") or cat_entry.get("eligible_scope") or "").strip()
    attribution = _format_upstream_attribution(src)

    # Build DataCite related_identifiers (including composite deposits like oslo_standstill26 and lions16)
    rel_ids: list[dict[str, Any]] = []
    if doi_data:
        rel_ids.append({"identifier": doi_data, "scheme": "doi", "relation_type": {"id": "isderivedfrom"}})
    if doi_concept and doi_concept.lower() != doi_data.lower():
        rel_ids.append({"identifier": doi_concept, "scheme": "doi", "relation_type": {"id": "isderivedfrom"}})

    for comp in cat_entry.get("component_sources") or []:
        if isinstance(comp, Mapping):
            c_doi = str(comp.get("doi") or "").strip()
            c_concept = str(comp.get("doi_concept") or "").strip()
            if c_doi:
                rel_ids.append({"identifier": c_doi, "scheme": "doi", "relation_type": {"id": "isderivedfrom"}})
            if c_concept and c_concept.lower() != c_doi.lower():
                rel_ids.append({"identifier": c_concept, "scheme": "doi", "relation_type": {"id": "isderivedfrom"}})

    for ed in cat_entry.get("editions") or []:
        if isinstance(ed, Mapping):
            v_doi = str(ed.get("version_doi") or "").strip()
            c_doi = str(ed.get("concept_doi") or "").strip()
            if v_doi:
                rel_ids.append({"identifier": v_doi, "scheme": "doi", "relation_type": {"id": "isderivedfrom"}})
            if c_doi and c_doi.lower() != v_doi.lower():
                rel_ids.append({"identifier": c_doi, "scheme": "doi", "relation_type": {"id": "isderivedfrom"}})

    if doi_article and doi_article.lower() != doi_data.lower():
        rel_ids.append({"identifier": doi_article, "scheme": "doi", "relation_type": {"id": "isdocumentedby"}})

    index_entry = env_state.get("index")
    if isinstance(index_entry, Mapping) and index_entry.get("concept_doi"):
        rel_ids.append(
            {
                "identifier": str(index_entry["concept_doi"]),
                "scheme": "doi",
                "relation_type": {"id": "ispartof"},
            }
        )

    resources = manifest_doc.get("resources", {}) if isinstance(manifest_doc.get("resources"), Mapping) else {}
    res_items = "".join(
        f"<li><code>{html.escape(str(rm.get('path', rname)))}</code> "
        f"({int(rm.get('rows', 0)):,} rows, {int(rm.get('column_count', 0))} columns)</li>"
        for rname, rm in resources.items()
        if isinstance(rm, Mapping)
    )

    desc_parts = [
        f"<p><strong>IHDS Balance — Integrated Public Release: <code>{html.escape(dataset)}</code></strong></p>",
        "<p>Part of the <em>Integrated and Harmonized Dataset of Standing Balance (ihds_balance)</em>. "
        "Converted to typed Parquet (v1, ZSTD, float64) with a <code>readdata</code>-compatible "
        "<code>metadata.json</code> manifest and Option-A privacy minimization.</p>",
    ]
    if scope:
        desc_parts.append(f"<p><strong>Eligible scope:</strong> {html.escape(scope)}</p>")
    if res_items:
        desc_parts.append(f"<p><strong>Tables:</strong></p><ul>{res_items}</ul>")
    desc_parts.append(
        "<p><strong>Cite both:</strong> When using this integrated package, please cite both the original "
        "upstream study/deposit and this <code>ihds_balance</code> integrated release.</p>"
    )
    if attribution:
        desc_parts.append(f"<p><strong>Upstream attribution:</strong> {html.escape(attribution)}</p>")

    subjects = [{"subject": str(s)} for s in list(config.get("default_subjects", [])) + [dataset, "integrated release"]]
    payload: dict[str, Any] = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": f"{config['project_name']} — {dataset} (Integrated Standing Balance Dataset)",
            "publication_date": pub_date,
            "version": version,
            "creators": json.loads(json.dumps(config["creators"])),
            "description": "\n".join(desc_parts),
            "rights": _spdx_to_zenodo_rights(spdx, config),
            "subjects": subjects,
            "related_identifiers": _dedup_related_identifiers(rel_ids),
            "publisher": "Zenodo",
        },
    }
    if env == "prod":
        assert_no_sandbox_leakage(payload, context=f"dataset {dataset} prod metadata")
    return payload


def build_harmonized_record_payload(
    manifest_doc: Mapping[str, Any],
    cat_by_id: Mapping[str, Mapping[str, Any]],
    config: Mapping[str, Any],
    env_state: Mapping[str, Any],
    *,
    env: str,
    version: str = "1.0.0",
    publication_date: str | None = None,
    allow_partial_pilot: bool = False,
) -> tuple[dict[str, Any], list[dict[str, str]], list[str]]:
    """Build InvenioRDM metadata payload for the Harmonized record.

    Returns ``(payload, derived_rows, warnings)``.
    """
    if env == "prod" and allow_partial_pilot:
        raise ZenodoSafetyError("--allow-partial-pilot is forbidden for env='prod'.")
    pub_date = publication_date or datetime.now(UTC).strftime("%Y-%m-%d")
    derived_list = [str(d) for d in manifest_doc.get("derived_from_datasets", [])]
    ds_state = env_state.get("datasets", {}) if isinstance(env_state.get("datasets"), Mapping) else {}

    rel_ids: list[dict[str, Any]] = []
    derived_rows: list[dict[str, str]] = []
    missing_published: list[str] = []
    warnings: list[str] = []

    for ds_id in derived_list:
        cat_d = cat_by_id.get(ds_id) or {}
        upstream_doi = str(cat_d.get("doi_data") or "").strip()
        spdx = str(cat_d.get("license_spdx") or "")
        entry = ds_state.get(ds_id)
        if isinstance(entry, Mapping) and entry.get("status") == "published" and entry.get("version_doi"):
            vdoi = str(entry["version_doi"])
            rel_ids.append({"identifier": vdoi, "scheme": "doi", "relation_type": {"id": "isderivedfrom"}})
            derived_rows.append(
                {
                    "dataset": ds_id,
                    "license_spdx": spdx,
                    "ihds_version_doi": vdoi,
                    "upstream_doi_data": upstream_doi,
                }
            )
        else:
            missing_published.append(ds_id)
            if upstream_doi:
                rel_ids.append({"identifier": upstream_doi, "scheme": "doi", "relation_type": {"id": "isderivedfrom"}})
            derived_rows.append(
                {
                    "dataset": ds_id,
                    "license_spdx": spdx,
                    "ihds_version_doi": "",
                    "upstream_doi_data": upstream_doi,
                }
            )

    if missing_published:
        if env == "prod":
            raise ZenodoSafetyError(
                f"Cannot build production Harmonized Zenodo metadata until all {len(derived_list)} constituent integrated "
                f"datasets are published in prod (missing {len(missing_published)}: {missing_published[:8]})."
            )
        warnings.append(
            f"Harmonized pilot fallback: {len(missing_published)} constituent dataset(s) not yet published in "
            f"{env!r}; linked upstream DOIs temporarily ({', '.join(missing_published[:5])}"
            f"{'...' if len(missing_published) > 5 else ''})."
        )

    index_entry = env_state.get("index")
    if isinstance(index_entry, Mapping) and index_entry.get("status") == "published" and index_entry.get("concept_doi"):
        rel_ids.append(
            {
                "identifier": str(index_entry["concept_doi"]),
                "scheme": "doi",
                "relation_type": {"id": "ispartof"},
            }
        )

    lic_counts: dict[str, int] = {}
    for row in derived_rows:
        sp = row["license_spdx"] or "unknown"
        lic_counts[sp] = lic_counts.get(sp, 0) + 1
    lic_text = ", ".join(f"{cnt} {sp}" for sp, cnt in sorted(lic_counts.items()))

    desc = (
        "<p><strong>IHDS Balance — Harmonized Standing Balance Dataset</strong></p>"
        f"<p>Harmonized multi-study standing balance corpus derived from {len(derived_list)} open quiet-standing "
        "datasets under a unified canonical coordinate frame (<code>X=ML right+</code>, <code>Y=AP anterior+</code>, "
        "<code>Z=V up+</code>, right-handed, force <code>on_participant</code>), standardized 100 Hz / 10 Hz low-pass "
        "filtered signals (<code>cop_signals.parquet</code>, <code>grf_signals.parquet</code>, "
        "<code>com_signals.parquet</code>), and a flat per-trial postural sway feature table "
        "(<code>features.parquet</code> and <code>features.csv</code>).</p>"
        f"<p><strong>Licensing &amp; attribution:</strong> This harmonized compilation is released under "
        f"<code>CC-BY-4.0</code>; constituent datasets retain their original permissive licenses ({html.escape(lic_text)}, "
        "including <code>ODC-BY-1.0</code> for <code>streepey21</code>). Please cite both this harmonized release and the "
        "pinned integrated &amp; original upstream studies listed in Related Identifiers and <code>README.md</code>.</p>"
    )
    subjects = [{"subject": str(s)} for s in list(config.get("default_subjects", [])) + ["harmonized dataset", "posturography"]]

    payload: dict[str, Any] = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": f"{config['project_name']} — Harmonized Standing Balance Dataset",
            "publication_date": pub_date,
            "version": version,
            "creators": json.loads(json.dumps(config["creators"])),
            "description": desc,
            "rights": _spdx_to_zenodo_rights("CC-BY-4.0", config),
            "subjects": subjects,
            "related_identifiers": _dedup_related_identifiers(rel_ids),
            "publisher": "Zenodo",
        },
    }
    if env == "prod":
        assert_no_sandbox_leakage(payload, context="harmonized prod metadata")
    return payload, derived_rows, warnings


def build_index_record_payload(
    config: Mapping[str, Any],
    env_state: Mapping[str, Any],
    *,
    env: str,
    version: str = "1.0.0",
    publication_date: str | None = None,
) -> dict[str, Any]:
    """Build InvenioRDM metadata payload for the lightweight Catalog/Index record."""
    pub_date = publication_date or datetime.now(UTC).strftime("%Y-%m-%d")
    rel_ids: list[dict[str, Any]] = []
    ds_count = 0
    for ds_id in sorted(env_state.get("datasets", {})):
        entry = env_state["datasets"][ds_id]
        if isinstance(entry, Mapping) and entry.get("status") == "published" and entry.get("version_doi"):
            ds_count += 1
            rel_ids.append(
                {
                    "identifier": str(entry["version_doi"]),
                    "scheme": "doi",
                    "relation_type": {"id": "haspart"},
                }
            )
    harm = env_state.get("harmonized")
    if isinstance(harm, Mapping) and harm.get("status") == "published" and harm.get("version_doi"):
        rel_ids.append(
            {
                "identifier": str(harm["version_doi"]),
                "scheme": "doi",
                "relation_type": {"id": "haspart"},
            }
        )

    desc = (
        "<p><strong>IHDS Balance — Catalog &amp; Release Index</strong></p>"
        f"<p>Versioned collection index for the <em>Integrated and Harmonized Dataset of Standing Balance "
        f"(ihds_balance)</em>, pinning exact Zenodo version DOIs, licenses, file SHA-256 digests, bibliography "
        f"(<code>references.bib</code>), quiet-standing protocol metadata (<code>protocol_metadata.json</code>), "
        f"participant overlap registry (<code>participant_overlap.json</code>), "
        f"and Option-A public privacy policy (<code>public_privacy_policy.json</code>) across "
        f"{ds_count} published integrated dataset record(s).</p>"
    )
    subjects = [{"subject": str(s)} for s in list(config.get("default_subjects", [])) + ["dataset catalog", "release index"]]
    payload: dict[str, Any] = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": f"{config['project_name']} — Catalog / Release Index",
            "publication_date": pub_date,
            "version": version,
            "creators": json.loads(json.dumps(config["creators"])),
            "description": desc,
            "rights": _spdx_to_zenodo_rights("CC-BY-4.0", config),
            "subjects": subjects,
            "related_identifiers": _dedup_related_identifiers(rel_ids),
            "publisher": "Zenodo",
        },
    }
    if env == "prod":
        assert_no_sandbox_leakage(payload, context="index prod metadata")
    return payload


# ---------------------------------------------------------------------------
# InvenioRDM REST API HTTP client (stdlib streaming + rate-limit retry)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HTTPResponse:
    status: int
    headers: Mapping[str, str]
    body: bytes

    def json(self) -> Any:
        if not self.body:
            return {}
        return json.loads(self.body.decode("utf-8"))


TransportFn = Callable[[str, str, dict[str, str], bytes | Path | None, float], HTTPResponse]


def _parse_retry_after(header_val: str | None, *, default: float, max_seconds: float = 120.0) -> float:
    """Parse numeric or HTTP-date Retry-After header and clamp to [1.0, max_seconds] (C-8)."""
    if not header_val:
        return min(max_seconds, max(1.0, float(default)))
    raw = str(header_val).strip()
    try:
        secs = float(raw)
        if secs == secs:  # not NaN
            return min(max_seconds, max(1.0, secs))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.now(UTC)).total_seconds()
        return min(max_seconds, max(1.0, delta))
    except (TypeError, ValueError, OverflowError):
        return min(max_seconds, max(1.0, float(default)))


def _default_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | Path | None,
    timeout: float,
) -> HTTPResponse:
    """Stdlib HTTPS transport with true streaming file upload (zero large-file RAM overhead)."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("https", "http"):
        raise ZenodoError(f"Unsupported URL scheme: {parsed.scheme!r}")
    target_path = parsed.path or "/"
    if parsed.query:
        target_path = f"{target_path}?{parsed.query}"

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname or "", parsed.port, timeout=timeout)
    try:
        conn.putrequest(method, target_path)
        for k, v in headers.items():
            conn.putheader(k, v)
        if isinstance(body, Path):
            size = body.stat().st_size
            conn.putheader("Content-Length", str(size))
            conn.endheaders()
            with body.open("rb") as fh:
                for chunk in iter(lambda: fh.read(4 << 20), b""):
                    conn.send(chunk)
        elif body is not None:
            conn.putheader("Content-Length", str(len(body)))
            conn.endheaders()
            conn.send(body)
        else:
            if method in ("POST", "PUT", "PATCH"):
                conn.putheader("Content-Length", "0")
            conn.endheaders()
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return HTTPResponse(status=resp.status, headers=resp_headers, body=raw)
    finally:
        conn.close()


class InvenioRDMClient:
    """Thin, rate-limit-aware client for Zenodo's modern InvenioRDM REST API."""

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        user_agent: str = "ihds_balance/0.3.1",
        timeout: float = 60.0,
        upload_timeout: float = 900.0,
        max_retries: int = 5,
        min_request_interval_s: float = 0.65,
        transport: TransportFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token
        self.user_agent = user_agent
        self.timeout = timeout
        self.upload_timeout = upload_timeout
        self.max_retries = max_retries
        self.min_request_interval_s = min_request_interval_s
        self._transport = transport or _default_transport
        self._sleep = sleep_fn
        self._last_request_ts = 0.0

    def _pace(self) -> None:
        if self.min_request_interval_s <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_request_ts
        if self._last_request_ts > 0 and elapsed < self.min_request_interval_s:
            self._sleep(self.min_request_interval_s - elapsed)
        self._last_request_ts = time.monotonic()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        file_path: Path | None = None,
        authenticated: bool = True,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        expected_statuses: Sequence[int] = (200, 201, 202, 204),
        retry_on_ambiguous: bool = True,
    ) -> HTTPResponse:
        if path.startswith("http://") or path.startswith("https://"):
            url = path
        else:
            url = f"{self.base_url}{path}"

        headers: dict[str, str] = {
            "User-Agent": self.user_agent,
            "Accept": "application/vnd.inveniordm.v1+json",
        }
        if authenticated and self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        body: bytes | Path | None = None
        if file_path is not None:
            headers["Content-Type"] = "application/octet-stream"
            body = file_path
        elif json_body is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(json_body).encode("utf-8")
        if extra_headers:
            headers.update(extra_headers)

        req_timeout = timeout or (self.upload_timeout if file_path is not None else self.timeout)

        for attempt in range(self.max_retries + 1):
            self._pace()
            try:
                resp = self._transport(method, url, headers, body, req_timeout)
            except (OSError, http.client.HTTPException, TimeoutError) as exc:
                if not retry_on_ambiguous or attempt >= self.max_retries:
                    raise ZenodoError(f"Network error on {method} {path}: {exc}") from exc
                self._sleep(min(60.0, 2.0**attempt))
                continue

            if resp.status in expected_statuses:
                return resp

            # HTTP 429 is always safe to retry (server rejected before mutating); 5xx only when idempotent
            if resp.status == 429 and attempt < self.max_retries:
                delay = _parse_retry_after(
                    resp.headers.get("retry-after"),
                    default=min(60.0, 2.0 ** (attempt + 1)),
                    max_seconds=120.0,
                )
                self._sleep(delay)
                continue
            if retry_on_ambiguous and resp.status in (500, 502, 503, 504) and attempt < self.max_retries:
                self._sleep(min(60.0, 2.0 ** (attempt + 1)))
                continue

            body_text = resp.body.decode("utf-8", errors="replace")
            raise ZenodoAPIError(resp.status, method, path, body_text)

        raise ZenodoError(f"Exhausted retries for {method} {path}")

    @staticmethod
    def _assert_no_draft_errors(data: Mapping[str, Any], *, action: str) -> dict[str, Any]:
        errs = data.get("errors")
        if errs:
            raise ZenodoError(f"InvenioRDM validation errors on {action}: {json.dumps(errs)[:1000]}")
        return dict(data)

    # --- Records & Drafts ---

    def create_draft(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        data = self._request("POST", "/api/records", json_body=payload, expected_statuses=(201, 200), retry_on_ambiguous=False).json()
        return self._assert_no_draft_errors(data, action="create_draft")

    def get_draft(self, record_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/records/{record_id}/draft").json()

    def get_record(self, record_id: str, *, authenticated: bool = True) -> dict[str, Any]:
        return self._request("GET", f"/api/records/{record_id}", authenticated=authenticated).json()

    def update_draft(self, record_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        data = self._request("PUT", f"/api/records/{record_id}/draft", json_body=payload).json()
        return self._assert_no_draft_errors(data, action=f"update_draft({record_id})")

    def edit_published_record(self, record_id: str) -> dict[str, Any]:
        """Open a metadata-only edit draft on an already-published record (no new DOI)."""
        return self._request(
            "POST", f"/api/records/{record_id}/draft", expected_statuses=(200, 201), retry_on_ambiguous=False
        ).json()

    def create_new_version(self, record_id: str) -> dict[str, Any]:
        """Create a new version draft from the latest published version."""
        return self._request("POST", f"/api/records/{record_id}/versions", expected_statuses=(201, 200), retry_on_ambiguous=False).json()

    def reserve_doi(self, record_id: str) -> dict[str, Any]:
        return self._request(
            "POST", f"/api/records/{record_id}/draft/pids/doi", expected_statuses=(200, 201), retry_on_ambiguous=False
        ).json()

    def publish_draft(self, record_id: str) -> dict[str, Any]:
        # Publish is non-idempotent on network/5xx timeouts; use generous timeout + retry_on_ambiguous=False
        # (callers reconcile by querying GET /api/records/{id}).
        return self._request(
            "POST",
            f"/api/records/{record_id}/draft/actions/publish",
            expected_statuses=(202, 200, 201),
            timeout=180.0,
            retry_on_ambiguous=False,
        ).json()

    # --- Draft Files ---

    def list_draft_files(self, record_id: str) -> list[dict[str, Any]]:
        data = self._request("GET", f"/api/records/{record_id}/draft/files").json()
        return list(data.get("entries", []))

    def import_files_from_previous(self, record_id: str) -> list[dict[str, Any]]:
        data = self._request(
            "POST",
            f"/api/records/{record_id}/draft/actions/files-import",
            expected_statuses=(200, 201),
            retry_on_ambiguous=False,
        ).json()
        return list(data.get("entries", []))

    def init_draft_files(self, record_id: str, keys: Sequence[str]) -> list[dict[str, Any]]:
        payload = [{"key": k} for k in keys]
        data = self._request(
            "POST",
            f"/api/records/{record_id}/draft/files",
            json_body=payload,
            expected_statuses=(201, 200),
            retry_on_ambiguous=False,
        ).json()
        return list(data.get("entries", []))

    def upload_draft_file_content(self, record_id: str, key: str, file_path: Path) -> dict[str, Any]:
        enc = urllib.parse.quote(key, safe="")
        return self._request(
            "PUT",
            f"/api/records/{record_id}/draft/files/{enc}/content",
            file_path=file_path,
            expected_statuses=(200, 201),
        ).json()

    def commit_draft_file(self, record_id: str, key: str) -> dict[str, Any]:
        enc = urllib.parse.quote(key, safe="")
        return self._request(
            "POST",
            f"/api/records/{record_id}/draft/files/{enc}/commit",
            expected_statuses=(200, 201),
        ).json()

    def delete_draft_file(self, record_id: str, key: str) -> None:
        enc = urllib.parse.quote(key, safe="")
        self._request(
            "DELETE",
            f"/api/records/{record_id}/draft/files/{enc}",
            expected_statuses=(204, 200),
        )

    # --- Communities ---

    def get_community(self, slug: str) -> dict[str, Any] | None:
        try:
            return self._request("GET", f"/api/communities/{urllib.parse.quote(slug, safe='')}").json()
        except ZenodoAPIError as exc:
            if exc.status == 404:
                return None
            raise

    def add_record_to_community(self, record_id: str, community_id: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/records/{record_id}/communities",
            json_body={"communities": [{"id": community_id}]},
            expected_statuses=(200, 201, 202),
            retry_on_ambiguous=False,
        ).json()

    def get_request(self, request_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/requests/{request_id}").json()

    def accept_request(self, request_id: str, *, comment: str = "Auto-accepted by ihds_balance curator CLI") -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/requests/{request_id}/actions/accept",
            json_body={"payload": {"content": comment, "format": "html"}},
            expected_statuses=(200, 201, 202),
            retry_on_ambiguous=False,
        ).json()


# ---------------------------------------------------------------------------
# High-level Sync, Publish, and Audit workflows
# ---------------------------------------------------------------------------


def _extract_record_identifiers(rec: Mapping[str, Any], base_url: str) -> dict[str, str | None]:
    rec_id = str(rec.get("id") or "")
    parent = rec.get("parent") if isinstance(rec.get("parent"), Mapping) else {}
    parent_id = str(parent.get("id")) if parent.get("id") else None
    pids = rec.get("pids") if isinstance(rec.get("pids"), Mapping) else {}
    vdoi = str((pids.get("doi") or {}).get("identifier") or "") or None
    parent_pids = parent.get("pids") if isinstance(parent.get("pids"), Mapping) else {}
    cdoi = str((parent_pids.get("doi") or {}).get("identifier") or "") or None
    links = rec.get("links") if isinstance(rec.get("links"), Mapping) else {}
    web_url = str(links.get("self_html") or f"{base_url.rstrip('/')}/records/{rec_id}")
    return {
        "record_id": rec_id or None,
        "parent_id": parent_id,
        "version_doi": vdoi,
        "concept_doi": cdoi,
        "record_url": web_url,
    }


def _sync_draft_files(
    client: InvenioRDMClient,
    draft_id: str,
    local_files: Sequence[FileDigest],
    result: SyncResult,
) -> dict[str, dict[str, Any]]:
    """Reconcile draft files on Zenodo against local_files with MD5 checksum verification."""
    local_by_name = {f.name: f for f in local_files}
    remote_entries = client.list_draft_files(draft_id)
    remote_by_name = {str(e["key"]): e for e in remote_entries}

    # 1. Delete stale or mismatched remote files
    for rname, rentry in sorted(remote_by_name.items()):
        lf = local_by_name.get(rname)
        rstatus = str(rentry.get("status") or "")
        rchk = str(rentry.get("checksum") or "")
        expected_chk = f"md5:{lf.md5}" if lf else ""
        if lf is None or rstatus != "completed" or rchk != expected_chk:
            client.delete_draft_file(draft_id, rname)
            result.deleted_files.append(rname)
            remote_by_name.pop(rname, None)

    # 2. Identify files still needed
    to_upload = [f for f in sorted(local_files, key=lambda x: x.name) if f.name not in remote_by_name]
    for f in sorted(local_files, key=lambda x: x.name):
        if f.name in remote_by_name:
            result.skipped_files.append(f.name)

    if to_upload:
        client.init_draft_files(draft_id, [f.name for f in to_upload])
        for f in to_upload:
            expected_chk = f"md5:{f.md5}"
            committed: dict[str, Any] | None = None
            try:
                client.upload_draft_file_content(draft_id, f.name, f.path)
            except ZenodoError as exc:
                # Z-4: Before failing/retrying a timed-out multi-GB upload, check if server already completed it
                if isinstance(exc, ZenodoAPIError) and 400 <= exc.status < 500:
                    raise
                try:
                    cur_entries = {str(e["key"]): e for e in client.list_draft_files(draft_id)}
                    cur = cur_entries.get(f.name)
                    if (
                        isinstance(cur, Mapping)
                        and cur.get("status") == "completed"
                        and str(cur.get("checksum") or "") == expected_chk
                        and (cur.get("size") is None or int(cur["size"]) == f.size)
                    ):
                        committed = dict(cur)
                except ZenodoError:
                    pass
                if committed is None:
                    raise
            if committed is None:
                committed = client.commit_draft_file(draft_id, f.name)
            rchk = str(committed.get("checksum") or "")
            if rchk != expected_chk:
                raise ZenodoError(
                    f"Zenodo MD5 checksum mismatch after committing {f.name} on draft {draft_id}: "
                    f"expected {expected_chk}, got {rchk!r}"
                )
            rsize = committed.get("size")
            if rsize is not None and int(rsize) != f.size:
                raise ZenodoError(
                    f"Zenodo file size mismatch after committing {f.name} on draft {draft_id}: "
                    f"expected {f.size}, got {rsize}"
                )
            remote_by_name[f.name] = committed
            result.uploaded_files.append(f.name)

    # 3. Build verified file state dict
    files_state: dict[str, dict[str, Any]] = {}
    for f in sorted(local_files, key=lambda x: x.name):
        rentry = remote_by_name[f.name]
        rchk = str(rentry.get("checksum") or "")
        if rchk != f"md5:{f.md5}":
            raise ZenodoError(f"Unverified remote checksum for {f.name} on draft {draft_id}: {rchk!r}")
        files_state[f.name] = {
            "size": f.size,
            "sha256": f.sha256,
            "md5": f.md5,
            "zenodo_checksum": rchk,
        }
    return files_state


def _get_state_slot(state: dict[str, Any], env: str, kind: str, target: str) -> dict[str, Any] | None:
    env_block = state[env]
    if kind == "dataset":
        val = env_block["datasets"].get(target)
        return val if isinstance(val, dict) else None
    val = env_block.get(kind)
    return val if isinstance(val, dict) else None


def _set_state_slot(state: dict[str, Any], env: str, kind: str, target: str, entry: dict[str, Any]) -> None:
    if kind == "dataset":
        state[env]["datasets"][target] = entry
    else:
        state[env][kind] = entry


def sync_record(
    *,
    env: str,
    kind: str,
    target: str,
    local_files: Sequence[FileDigest],
    manifest_doc: Mapping[str, Any] | None,
    record_payload: dict[str, Any],
    config: Mapping[str, Any],
    state: dict[str, Any],
    state_path: Path | None,
    client: InvenioRDMClient | None,
    dry_run: bool = False,
    explicit_version: str | None = None,
    warnings: Sequence[str] = (),
) -> SyncResult:
    """Idempotently create/resume a draft, update metadata, or mint a new version draft."""
    if env == "prod":
        assert_no_sandbox_leakage(record_payload, context=f"sync {kind}:{target} prod payload")

    content_fp = compute_content_fingerprint(local_files, manifest_doc)
    metadata_fp = compute_metadata_fingerprint(record_payload)
    existing = _get_state_slot(state, env, kind, target)

    # Determine desired action
    if existing is None:
        planned_action = "created_draft"
        target_version = explicit_version or str(record_payload["metadata"].get("version") or "1.0.0")
    elif existing.get("status") == "draft" and existing.get("draft_id"):
        planned_action = "updated_draft"
        target_version = explicit_version or str(existing.get("version") or "1.0.0")
    elif existing.get("status") == "published":
        # R-2: Exact byte-level match on every recorded file ALWAYS counts as unchanged content,
        # regardless of fingerprint schema version. Otherwise compare v2 content_fingerprint.
        rec_files = existing.get("files") if isinstance(existing.get("files"), Mapping) else {}
        exact_files_match = (
            bool(rec_files)
            and {f.name for f in local_files} == set(rec_files.keys())
            and all(
                int(rec_files[f.name].get("size", -1)) == f.size
                and str(rec_files[f.name].get("sha256") or "").lower() == f.sha256.lower()
                for f in local_files
            )
        )
        stored_fp_ver = existing.get("fingerprint_version")
        if exact_files_match:
            same_content = True
        elif stored_fp_ver is not None and int(stored_fp_ver) != CONTENT_FINGERPRINT_VERSION:
            raise ZenodoSafetyError(
                f"Stored content_fingerprint version mismatch for {env}:{kind}:{target} "
                f"(stored v{stored_fp_ver} != current v{CONTENT_FINGERPRINT_VERSION}); migrate state before syncing."
            )
        else:
            same_content = existing.get("content_fingerprint") == content_fp
        same_meta = existing.get("metadata_fingerprint") == metadata_fp
        if same_content and same_meta:
            return SyncResult(
                target=target,
                kind=kind,
                env=env,
                action="noop",
                record_id=existing.get("record_id"),
                draft_id=None,
                concept_doi=existing.get("concept_doi"),
                version_doi=existing.get("version_doi"),
                version=existing.get("version"),
                skipped_files=[f.name for f in local_files],
                warnings=list(warnings),
            )
        if same_content:
            planned_action = "edited_published_metadata"
            target_version = str(existing.get("version") or "1.0.0")
        else:
            planned_action = "created_new_version"
            target_version = explicit_version or bump_patch_version(existing.get("version"))
    else:
        planned_action = "created_draft"
        target_version = explicit_version or "1.0.0"

    # Audit #4: Strictly limit the frozen v1.0.0 legacy harmonized exemption to an exact noop decision.
    # Any successor version or metadata edit on prod MUST come from a fresh lineage-bound build.
    if (
        env == "prod"
        and kind == "harmonized"
        and isinstance(manifest_doc, Mapping)
        and "input_lineage" not in manifest_doc
    ):
        raise ZenodoSafetyError(
            f"Refusing prod Harmonized action {planned_action!r} (target version {target_version!r}) from a legacy "
            "manifest lacking 'input_lineage'. Only an exact unchanged v1.0.0 noop is exempt; rebuild the harmonized "
            "bundle with recorded input_lineage before minting or editing a successor release."
        )

    record_payload["metadata"]["version"] = target_version

    if dry_run:
        return SyncResult(
            target=target,
            kind=kind,
            env=env,
            action=f"dry_run:{planned_action}",
            record_id=existing.get("record_id") if existing else None,
            draft_id=existing.get("draft_id") if existing else None,
            concept_doi=existing.get("concept_doi") if existing else None,
            version_doi=existing.get("version_doi") if existing else None,
            version=target_version,
            uploaded_files=[f.name for f in local_files] if planned_action != "edited_published_metadata" else [],
            warnings=list(warnings),
        )

    if client is None:
        raise ZenodoError("InvenioRDMClient is required when dry_run=False")

    result = SyncResult(
        target=target,
        kind=kind,
        env=env,
        action=planned_action,
        version=target_version,
        warnings=list(warnings),
    )
    base_url = str(config["environments"][env]["base_url"])
    now_utc = datetime.now(UTC).isoformat(timespec="seconds")

    intended_files = _intended_files_dict(local_files)
    if planned_action != "edited_published_metadata" and not intended_files:
        raise ZenodoSafetyError(f"Refusing to sync {kind}:{target} with an empty file inventory.")

    if planned_action == "created_draft":
        draft = client.create_draft(record_payload)
        ids = _extract_record_identifiers(draft, base_url)
        draft_id = str(ids["record_id"])
        # Z-3 / Audit #3: Persist draft_id, intended_files, and sync_complete=False BEFORE uploading!
        entry = {
            "kind": kind,
            "id": target,
            "status": "draft",
            "edit_mode": "new_record",
            "sync_complete": False,
            "record_id": draft_id,
            "draft_id": draft_id,
            "parent_id": ids["parent_id"],
            "concept_doi": ids["concept_doi"],
            "version_doi": ids["version_doi"],
            "version": target_version,
            "record_url": ids["record_url"],
            "community_attached": False,
            "community_review_status": "not_requested",
            "fingerprint_version": CONTENT_FINGERPRINT_VERSION,
            "content_fingerprint": content_fp,
            "metadata_fingerprint": metadata_fp,
            "intended_files": intended_files,
            "files": {},
            "updated_utc": now_utc,
        }
        _set_state_slot(state, env, kind, target, entry)
        save_zenodo_state(state, state_path, touched_slot=(env, kind, target))

        if not ids["version_doi"]:
            try:
                reserved = client.reserve_doi(draft_id)
                ids = _extract_record_identifiers(reserved, base_url)
                _assert_doi_prefix_for_env(env, ids["version_doi"], context=f"reserve_doi({kind}:{target})")
                _assert_doi_prefix_for_env(env, ids["concept_doi"], context=f"reserve_doi({kind}:{target})")
                entry["parent_id"] = ids["parent_id"] or entry.get("parent_id")
                entry["concept_doi"] = ids["concept_doi"] or entry.get("concept_doi")
                entry["version_doi"] = ids["version_doi"] or entry.get("version_doi")
                entry["record_url"] = ids["record_url"] or entry.get("record_url")
                _set_state_slot(state, env, kind, target, entry)
                save_zenodo_state(state, state_path, touched_slot=(env, kind, target))
            except ZenodoAPIError as exc:
                result.warnings.append(f"DOI pre-reservation returned HTTP {exc.status}; DOI will be minted on publish.")

        entry["files"] = _sync_draft_files(client, draft_id, local_files, result)
        entry["sync_complete"] = True
        entry["updated_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        _set_state_slot(state, env, kind, target, entry)
        save_zenodo_state(state, state_path, touched_slot=(env, kind, target))

    elif planned_action == "updated_draft":
        assert existing is not None
        draft_id = str(existing["draft_id"])
        live_draft = client.get_draft(draft_id)
        update_payload = json.loads(json.dumps(record_payload))
        # Preserve reserved/registered pids and existing publication_date on PUT /draft (B1)
        if isinstance(live_draft.get("pids"), Mapping) and live_draft["pids"]:
            update_payload["pids"] = json.loads(json.dumps(live_draft["pids"]))
        live_pub_date = (live_draft.get("metadata") or {}).get("publication_date")
        if live_pub_date:
            update_payload["metadata"]["publication_date"] = live_pub_date
        if existing.get("edit_mode") == "metadata_only" and existing.get("content_fingerprint") != content_fp:
            raise ZenodoSafetyError(
                f"Refusing to overwrite content_fingerprint while metadata-only edit draft {draft_id} is open."
            )
        # Audit #3: Mark sync_complete=False and persist intended_files before mutating draft
        existing["sync_complete"] = False
        if existing.get("edit_mode") != "metadata_only":
            existing["intended_files"] = intended_files
        _set_state_slot(state, env, kind, target, existing)
        save_zenodo_state(state, state_path)

        draft = client.update_draft(draft_id, update_payload)
        ids = _extract_record_identifiers(draft, base_url)
        existing["parent_id"] = ids["parent_id"] or existing.get("parent_id")
        existing["concept_doi"] = ids["concept_doi"] or existing.get("concept_doi")
        existing["version_doi"] = ids["version_doi"] or existing.get("version_doi")
        existing["version"] = target_version
        existing["content_fingerprint"] = content_fp
        existing["metadata_fingerprint"] = metadata_fp
        if existing.get("edit_mode") != "metadata_only":
            existing["files"] = _sync_draft_files(client, draft_id, local_files, result)
        existing["sync_complete"] = True
        existing["updated_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        _set_state_slot(state, env, kind, target, existing)
        save_zenodo_state(state, state_path)

    elif planned_action == "edited_published_metadata":
        assert existing is not None
        rec_id = str(existing["record_id"])
        # REL-02: Snapshot immutable last-published consumer pin before opening an edit draft
        last_pub = {k: v for k, v in existing.items() if k != "last_published"}
        opened = client.edit_published_record(rec_id)
        existing["last_published"] = last_pub
        existing["status"] = "draft"
        existing["edit_mode"] = "metadata_only"
        existing["sync_complete"] = False
        existing["draft_id"] = rec_id
        existing["updated_utc"] = now_utc
        _set_state_slot(state, env, kind, target, existing)
        save_zenodo_state(state, state_path)

        update_payload = json.loads(json.dumps(record_payload))
        # Preserve registered pids and original publication_date verbatim (LLMs, findings B1 and B09)
        if isinstance(opened.get("pids"), Mapping) and opened["pids"]:
            update_payload["pids"] = json.loads(json.dumps(opened["pids"]))
        orig_pub_date = (opened.get("metadata") or {}).get("publication_date")
        if orig_pub_date:
            update_payload["metadata"]["publication_date"] = orig_pub_date
        draft = client.update_draft(rec_id, update_payload)
        ids = _extract_record_identifiers(draft, base_url)
        if existing.get("version_doi") and ids["version_doi"] and ids["version_doi"] != existing["version_doi"]:
            raise ZenodoSafetyError(
                f"Metadata-only edit altered version_doi on {rec_id}: {existing['version_doi']} -> {ids['version_doi']}"
            )
        existing["metadata_fingerprint"] = metadata_fp
        existing["version_doi"] = ids["version_doi"] or existing.get("version_doi")
        existing["concept_doi"] = ids["concept_doi"] or existing.get("concept_doi")
        existing["sync_complete"] = True
        existing["updated_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        _set_state_slot(state, env, kind, target, existing)
        save_zenodo_state(state, state_path)
        result.skipped_files = [f.name for f in local_files]

    elif planned_action == "created_new_version":
        assert existing is not None
        latest_id = str(existing["record_id"])
        # REL-02: Snapshot immutable last-published consumer pin before mutating slot to vNext draft
        last_pub = {k: v for k, v in existing.items() if k != "last_published"}
        new_draft = client.create_new_version(latest_id)
        ids = _extract_record_identifiers(new_draft, base_url)
        new_draft_id = str(ids["record_id"])
        # Z-3 / Audit #3: Persist draft_id, intended_files, and sync_complete=False IMMEDIATELY!
        entry = {
            "kind": kind,
            "id": target,
            "status": "draft",
            "edit_mode": "new_version",
            "sync_complete": False,
            "previous_record_id": latest_id,
            "last_published": last_pub,
            "record_id": new_draft_id,
            "draft_id": new_draft_id,
            "parent_id": ids["parent_id"] or existing.get("parent_id"),
            "concept_doi": ids["concept_doi"] or existing.get("concept_doi"),
            "version_doi": ids["version_doi"],
            "version": target_version,
            "record_url": ids["record_url"],
            "community_attached": bool(existing.get("community_attached", False)),
            "community_review_status": str(existing.get("community_review_status", "not_requested")),
            "content_fingerprint": content_fp,
            "metadata_fingerprint": metadata_fp,
            "intended_files": intended_files,
            "files": {},
            "updated_utc": now_utc,
        }
        _set_state_slot(state, env, kind, target, entry)
        save_zenodo_state(state, state_path)

        imported = client.import_files_from_previous(new_draft_id)
        result.imported_files = [str(e["key"]) for e in imported]
        updated = client.update_draft(new_draft_id, record_payload)
        ids = _extract_record_identifiers(updated, base_url)
        entry["parent_id"] = ids["parent_id"] or entry.get("parent_id")
        entry["concept_doi"] = ids["concept_doi"] or entry.get("concept_doi")
        entry["version_doi"] = ids["version_doi"] or entry.get("version_doi")
        entry["record_url"] = ids["record_url"] or entry.get("record_url")
        entry["files"] = _sync_draft_files(client, new_draft_id, local_files, result)
        entry["sync_complete"] = True
        entry["updated_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
        _set_state_slot(state, env, kind, target, entry)
        save_zenodo_state(state, state_path)

    saved = _get_state_slot(state, env, kind, target)
    assert saved is not None
    result.record_id = saved.get("record_id")
    result.draft_id = saved.get("draft_id")
    result.concept_doi = saved.get("concept_doi")
    result.version_doi = saved.get("version_doi")
    return result


def _parent_community_ids(rec: Mapping[str, Any]) -> list[str]:
    parent = rec.get("parent") if isinstance(rec.get("parent"), Mapping) else {}
    comms = parent.get("communities") if isinstance(parent.get("communities"), Mapping) else {}
    ids = comms.get("ids")
    return [str(x) for x in ids] if isinstance(ids, list) else []


def _verify_draft_before_publish(
    *,
    env: str,
    kind: str,
    target: str,
    draft: Mapping[str, Any],
    entry: Mapping[str, Any],
    config: Mapping[str, Any],
) -> None:
    """Verify server-side draft metadata & sandbox isolation BEFORE minting a DOI (Codex B03)."""
    if env == "prod":
        assert_no_sandbox_leakage(draft, context=f"pre-publish draft {kind}:{target}")
    meta = draft.get("metadata") if isinstance(draft.get("metadata"), Mapping) else {}
    access = draft.get("access") if isinstance(draft.get("access"), Mapping) else {}
    if access.get("record") != "public" or access.get("files") != "public":
        raise ZenodoSafetyError(f"Draft {draft.get('id')} does not have public record/files access: {access}")
    title = str(meta.get("title") or "")
    if not title or (kind == "dataset" and target not in title):
        raise ZenodoSafetyError(f"Draft {draft.get('id')} title mismatch for {kind}:{target}: {title!r}")
    # Verify configured creator family_name + ORCID (when configured)
    cfg_creators = config.get("creators") or []
    draft_creators = meta.get("creators") or []
    if not _creators_match(draft_creators, cfg_creators):
        raise ZenodoSafetyError(
            f"Draft {draft.get('id')} creators mismatch: got {draft_creators} != expected {cfg_creators}"
        )
    if entry.get("version") and str(meta.get("version") or "") != str(entry["version"]):
        raise ZenodoSafetyError(
            f"Draft {draft.get('id')} version mismatch: expected {entry['version']!r}, got {meta.get('version')!r}"
        )
    # Audit #3: Compare live metadata fingerprint (rights, related_identifiers, creators, title, description, access)
    approved_fp = entry.get("metadata_fingerprint")
    if approved_fp:
        live_fp = compute_metadata_fingerprint(draft)
        if live_fp != str(approved_fp):
            raise ZenodoSafetyError(
                f"Draft {draft.get('id')} live metadata fingerprint mismatch before publish "
                f"(rights, relations, or metadata altered remotely): live={live_fp} != approved={approved_fp}"
            )


def _publish_with_reconcile(
    client: InvenioRDMClient,
    draft_id: str,
    *,
    is_edit_draft: bool = False,
    before_updated: str | None = None,
    expected_rel_key: tuple[str, str, str] | None = None,
    expected_metadata_fp: str | None = None,
) -> dict[str, Any]:
    """Call publish_draft with 0 blind retries; reconcile ONLY on ambiguous network/timeout/5xx errors (Z-1)."""
    try:
        return client.publish_draft(draft_id)
    except ZenodoAPIError as exc:
        # Never reconcile 4xx rejections (validation/permission/conflict): the draft was NOT published!
        if 400 <= exc.status < 500:
            raise
    except ZenodoError:
        pass

    # Ambiguous transport/timeout/5xx error: verify draft state; even if GET /draft itself errored,
    # also probe GET /api/records/{draft_id} so an already-published record can be reconciled (R-4).
    draft_gone = False
    draft_probe_error: Exception | None = None
    try:
        client.get_draft(draft_id)
    except ZenodoAPIError as d_exc:
        if d_exc.status == 404:
            draft_gone = True
        else:
            draft_probe_error = d_exc
    except ZenodoError as d_exc:
        draft_probe_error = d_exc

    if not draft_gone:
        if draft_probe_error is None:
            raise ZenodoError(
                f"Publish of draft {draft_id} encountered a network/server error and the draft still exists; not marked published."
            )
        # Draft probe itself failed with a transient error: check if the published record already exists
        try:
            rec = client.get_record(draft_id, authenticated=True)
        except ZenodoError:
            raise ZenodoError(
                f"Publish of draft {draft_id} encountered a network/server error and reconciliation could not verify state ({draft_probe_error})."
            ) from draft_probe_error
    else:
        rec = client.get_record(draft_id, authenticated=True)
    has_doi = bool(rec.get("id") and (rec.get("pids") or {}).get("doi", {}).get("identifier"))
    if not has_doi:
        raise ZenodoError(f"Reconciliation for {draft_id} found no minted DOI on published record.")
    if is_edit_draft and before_updated is not None and rec.get("updated") == before_updated:
        if expected_rel_key is None and expected_metadata_fp is None:
            raise ZenodoError(
                f"Reconciliation for edit draft {draft_id} found unchanged 'updated' timestamp ({before_updated})."
            )
    if is_edit_draft and expected_metadata_fp is not None:
        live_fp = compute_metadata_fingerprint(rec)
        if live_fp != str(expected_metadata_fp):
            raise ZenodoError(
                f"Reconciliation for edit draft {draft_id} found public metadata fingerprint mismatch "
                f"(live={live_fp} != intended={expected_metadata_fp}); edit draft may have been discarded "
                "without applying intended metadata changes."
            )
    if expected_rel_key is not None:
        rels = {
            (
                str(r.get("scheme", "doi")).strip().lower(),
                str(r.get("identifier", "")).strip().lower(),
                str((r.get("relation_type") or {}).get("id", "")).strip().lower(),
            )
            for r in ((rec.get("metadata") or {}).get("related_identifiers") or [])
            if isinstance(r, Mapping)
        }
        if expected_rel_key not in rels:
            raise ZenodoError(
                f"Reconciliation for {draft_id} did not find expected related_identifier {expected_rel_key}."
            )
    return rec


def attach_record_to_community(
    *,
    env: str,
    record_id: str,
    config: Mapping[str, Any],
    state: dict[str, Any],
    state_path: Path | None,
    client: InvenioRDMClient,
    published_record: Mapping[str, Any] | None = None,
) -> tuple[bool, str, list[str]]:
    """Attach a published record to the configured community and VERIFY live membership (Codex B08)."""
    warnings: list[str] = []
    base_url = str(config["environments"][env]["base_url"])
    comm_slug = str(config.get("community_slug") or "ihds-balance")
    comm_state = state[env].setdefault("community", {"slug": comm_slug, "id": None})
    comm_id = comm_state.get("id")
    if not comm_id:
        comm_obj = client.get_community(comm_slug)
        if comm_obj and comm_obj.get("id"):
            comm_id = str(comm_obj["id"])
            comm_state["id"] = comm_id
            save_zenodo_state(state, state_path)
        else:
            warnings.append(
                f"Zenodo Community {comm_slug!r} was not found on {base_url}; record not attached."
            )
            return False, "community_not_found", warnings

    parent_comms = _parent_community_ids(published_record) if published_record is not None else []
    if comm_id in parent_comms:
        return True, "included", warnings

    try:
        resp = client.add_record_to_community(record_id, comm_id)
        resp_errors = resp.get("errors") if isinstance(resp, Mapping) else None
        if resp_errors:
            warnings.append(f"Community inclusion returned errors for record {record_id}: {resp_errors}")
            return False, "error_rejected", warnings

        processed = resp.get("processed", []) if isinstance(resp, Mapping) else []
        req_id = None
        for item in processed:
            if isinstance(item, Mapping) and item.get("request_id"):
                req_id = str(item["request_id"])
                break

        if req_id:
            # Check request status before accepting; under review_policy=open it may already be accepted
            req_status = ""
            try:
                req_obj = client.get_request(req_id)
                req_status = str(req_obj.get("status") or "").lower()
            except ZenodoAPIError:
                req_status = ""
            if req_status != "accepted":
                try:
                    client.accept_request(req_id)
                except ZenodoAPIError as exc:
                    warnings.append(
                        f"Auto-accept of community request {req_id} returned HTTP {exc.status}; verifying live membership."
                    )

        # Authoritative check: re-read the published record and confirm comm_id in parent.communities.ids
        live_rec = client.get_record(record_id, authenticated=True)
        if comm_id in _parent_community_ids(live_rec):
            return True, "accepted" if req_id else "included", warnings
        if req_id:
            warnings.append(f"Community request {req_id} is pending curator approval for record {record_id}.")
            return False, "submitted", warnings
        warnings.append(f"Record {record_id} was not confirmed in community {comm_slug!r} after POST /communities.")
        return False, "unconfirmed", warnings
    except ZenodoAPIError as exc:
        warnings.append(f"Failed to attach record {record_id} to community {comm_slug!r}: {exc}")
        return False, f"error_http_{exc.status}", warnings
    except ZenodoError as exc:
        # R-10: Network/transport error after a minted DOI must warn, not abort as [FAIL]
        warnings.append(f"Network error attaching record {record_id} to community {comm_slug!r}: {exc}")
        return False, "error_network", warnings


def publish_record(
    *,
    env: str,
    kind: str,
    target: str,
    config: Mapping[str, Any],
    state: dict[str, Any],
    state_path: Path | None,
    client: InvenioRDMClient,
    yes_publish: bool = False,
    skip_community: bool = False,
) -> PublishResult:
    """Publish a verified draft and attach it to the configured Zenodo Community."""
    if not yes_publish:
        raise ZenodoSafetyError(
            f"Refusing to publish {kind}:{target} to {env!r} without explicit confirmation (--yes-publish)."
        )

    entry = _get_state_slot(state, env, kind, target)
    if entry is None:
        raise ZenodoError(f"No draft found in state for {env}:{kind}:{target}. Run `sync-zenodo` first.")
    if entry.get("status") != "draft" or not entry.get("draft_id"):
        raise ZenodoError(f"Record {env}:{kind}:{target} is not in draft state (status={entry.get('status')!r}).")
    # Audit #3: Refuse to publish any draft whose sync did not complete cleanly
    if entry.get("sync_complete") is not True:
        raise ZenodoSafetyError(
            f"Draft {entry['draft_id']} for {env}:{kind}:{target} has incomplete sync state "
            f"(sync_complete={entry.get('sync_complete')!r}); re-run `sync-zenodo` before publishing."
        )

    draft_id = str(entry["draft_id"])
    base_url = str(config["environments"][env]["base_url"])
    is_edit = entry.get("edit_mode") == "metadata_only"

    # 1. Pre-publish live server draft metadata & sandbox verification (Codex B03 / Audit #3 / R-4)
    published: dict[str, Any] | None = None
    try:
        live_draft = client.get_draft(draft_id)
    except ZenodoAPIError as exc:
        if exc.status == 404:
            # R-4: Draft is gone (404) -> check if it was already published remotely with exact expected files & DOI prefix
            cand_rec = client.get_record(draft_id, authenticated=True)
            cand_ids = _extract_record_identifiers(cand_rec, base_url)
            if not cand_ids["version_doi"]:
                raise ZenodoError(f"Draft {draft_id} returned 404 and published record has no minted DOI.") from exc
            _assert_doi_prefix_for_env(env, cand_ids["version_doi"], context=f"reconcile({kind}:{target})")
            if not is_edit:
                expected_files = entry.get("intended_files") or entry.get("files") or {}
                raw_files = (cand_rec.get("files") or {}).get("entries") or {}
                remote_files = (
                    {str(e["key"]): e for e in raw_files}
                    if isinstance(raw_files, list)
                    else {str(k): v for k, v in raw_files.items()}
                )
                if not expected_files or set(remote_files) != set(expected_files):
                    raise ZenodoSafetyError(
                        f"Refusing to adopt already-published record {draft_id}: file list mismatch "
                        f"(remote={sorted(remote_files)}, expected={sorted(expected_files)})."
                    ) from exc
                for fname, fmeta in expected_files.items():
                    re_f = remote_files[fname]
                    if re_f.get("checksum") != f"md5:{fmeta['md5']}":
                        raise ZenodoSafetyError(
                            f"Refusing to adopt already-published record {draft_id}: MD5 mismatch on {fname!r}."
                        ) from exc
            published = cand_rec
        else:
            raise

    if published is None:
        _verify_draft_before_publish(env=env, kind=kind, target=target, draft=live_draft, entry=entry, config=config)

        # 2. Verify files on the draft match intended inventory before publishing (skip only for metadata-only edit drafts)
        if not is_edit:
            remote_files = {str(e["key"]): e for e in client.list_draft_files(draft_id)}
            expected_files = entry.get("intended_files") or entry.get("files") or {}
            if not expected_files:
                raise ZenodoSafetyError(
                    f"Draft {draft_id} for {env}:{kind}:{target} has an empty intended file inventory; refusing to publish."
                )
            if set(remote_files) != set(expected_files):
                raise ZenodoSafetyError(
                    f"Draft {draft_id} file list mismatch before publish: "
                    f"remote={sorted(remote_files)}, expected={sorted(expected_files)}"
                )
            for fname, fmeta in expected_files.items():
                re_f = remote_files[fname]
                if re_f.get("status") != "completed" or re_f.get("checksum") != f"md5:{fmeta['md5']}":
                    raise ZenodoSafetyError(
                        f"Draft {draft_id} file {fname!r} failed pre-publish checksum/status verification: {re_f}"
                    )
                if re_f.get("size") is not None and int(re_f["size"]) != int(fmeta["size"]):
                    raise ZenodoSafetyError(
                        f"Draft {draft_id} file {fname!r} size mismatch before publish: {re_f.get('size')} != {fmeta['size']}"
                    )

        published = _publish_with_reconcile(
            client,
            draft_id,
            is_edit_draft=is_edit,
            expected_metadata_fp=entry.get("metadata_fingerprint") if is_edit else None,
        )

    ids = _extract_record_identifiers(published, base_url)
    _assert_doi_prefix_for_env(env, ids["version_doi"], context=f"publish({kind}:{target})")
    _assert_doi_prefix_for_env(env, ids["concept_doi"], context=f"publish({kind}:{target})")
    record_id = str(ids["record_id"] or draft_id)

    # Save published identifiers IMMEDIATELY before post-publish checks/community attachment
    warnings: list[str] = []
    entry.pop("last_published", None)
    entry.pop("intended_files", None)
    entry.pop("sync_complete", None)
    entry["status"] = "published"
    entry["edit_mode"] = None
    entry["fingerprint_version"] = CONTENT_FINGERPRINT_VERSION
    entry["record_id"] = record_id
    entry["draft_id"] = None
    entry["parent_id"] = ids["parent_id"] or entry.get("parent_id")
    entry["concept_doi"] = ids["concept_doi"] or entry.get("concept_doi")
    entry["version_doi"] = ids["version_doi"] or entry.get("version_doi")
    entry["record_url"] = ids["record_url"]
    entry["publication_date"] = (published.get("metadata") or {}).get("publication_date") or entry.get("publication_date")
    entry["updated_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    _set_state_slot(state, env, kind, target, entry)
    save_zenodo_state(state, state_path, touched_slot=(env, kind, target))

    if env == "prod":
        assert_no_sandbox_leakage(published, context=f"published {kind}:{target} prod response")

    # Community attachment (preserve existing attachment status if --skip-community)
    if skip_community:
        comm_attached = bool(entry.get("community_attached", False))
        comm_status = str(entry.get("community_review_status") or "skipped")
    else:
        comm_attached, comm_status, comm_warns = attach_record_to_community(
            env=env,
            record_id=record_id,
            config=config,
            state=state,
            state_path=state_path,
            client=client,
            published_record=published,
        )
        warnings.extend(comm_warns)

    entry["community_attached"] = comm_attached
    entry["community_review_status"] = comm_status
    entry["updated_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    _set_state_slot(state, env, kind, target, entry)
    save_zenodo_state(state, state_path)

    return PublishResult(
        target=target,
        kind=kind,
        env=env,
        record_id=record_id,
        parent_id=entry.get("parent_id"),
        concept_doi=entry.get("concept_doi"),
        version_doi=entry.get("version_doi"),
        record_url=str(entry.get("record_url") or ""),
        community_attached=comm_attached,
        community_review_status=comm_status,
        warnings=warnings,
    )


def backfill_ispartof(
    *,
    env: str,
    kind: str,
    target: str,
    index_concept_doi: str,
    config: Mapping[str, Any],
    state: dict[str, Any],
    state_path: Path | None,
    client: InvenioRDMClient,
    yes_publish: bool = False,
    sync_creators: bool = False,
) -> dict[str, Any]:
    """Surgical metadata-only edit adding ``IsPartOf -> index_concept_doi`` (and optionally syncing creators).

    Preserves live server ``pids``, ``publication_date``, ``version``, files, and communities
    verbatim without ever minting a new version or altering other metadata (LLMs, findings B1 and B09).
    """
    if not yes_publish:
        raise ZenodoSafetyError("Refusing to execute backfill-ispartof without --yes-publish.")
    if env == "prod":
        assert_no_sandbox_leakage(index_concept_doi, context="backfill index_concept_doi")
    entry = _get_state_slot(state, env, kind, target)
    if entry is None or entry.get("status") != "published" or not entry.get("record_id"):
        raise ZenodoSafetyError(f"Cannot backfill IsPartOf on non-published record {env}:{kind}:{target}.")

    rec_id = str(entry["record_id"])
    base_url = str(config["environments"][env]["base_url"])
    live_before = client.get_record(rec_id, authenticated=True)
    before_ids = _extract_record_identifiers(live_before, base_url)
    before_meta = live_before.get("metadata") or {}
    before_pub_date = before_meta.get("publication_date")
    before_version = before_meta.get("version")
    before_comms = sorted(_parent_community_ids(live_before))
    before_files = sorted(((live_before.get("files") or {}).get("entries") or {}).keys()) if isinstance((live_before.get("files") or {}).get("entries"), Mapping) else sorted(e["key"] for e in ((live_before.get("files") or {}).get("entries") or []))

    existing_rels = list(before_meta.get("related_identifiers") or [])
    target_key = ("doi", index_concept_doi.strip().lower(), "ispartof")
    has_rel = any(
        (
            str(r.get("scheme", "doi")).strip().lower(),
            str(r.get("identifier", "")).strip().lower(),
            str((r.get("relation_type") or {}).get("id", "")).strip().lower(),
        )
        == target_key
        for r in existing_rels
        if isinstance(r, Mapping)
    )
    desired_creators = json.loads(json.dumps(config["creators"])) if sync_creators else None
    creators_match = True
    if desired_creators is not None:
        creators_match = _creators_match(before_meta.get("creators") or [], desired_creators)
    if has_rel and creators_match:
        return {"target": target, "record_id": rec_id, "action": "noop", "version_doi": before_ids["version_doi"]}

    # Open edit draft and copy live server fields verbatim (preserving pids, publication_date, version, files)
    draft = client.edit_published_record(rec_id)
    new_rels = _dedup_related_identifiers(
        existing_rels
        + [{"identifier": index_concept_doi.strip(), "scheme": "doi", "relation_type": {"id": "ispartof"}}]
    )
    meta_copy = json.loads(json.dumps(draft.get("metadata") or before_meta))
    # Collapse InvenioRDM read-only expanded vocabulary fields (icon/title/props) back to {"id": ...} for PUT /draft
    if isinstance(meta_copy.get("rights"), list):
        meta_copy["rights"] = [
            {"id": r["id"]} if isinstance(r, Mapping) and r.get("id") else r
            for r in meta_copy["rights"]
        ]
    if isinstance(meta_copy.get("resource_type"), Mapping) and meta_copy["resource_type"].get("id"):
        meta_copy["resource_type"] = {"id": meta_copy["resource_type"]["id"]}
    meta_copy["related_identifiers"] = new_rels
    if desired_creators is not None:
        meta_copy["creators"] = desired_creators
    if before_pub_date:
        meta_copy["publication_date"] = before_pub_date

    put_payload: dict[str, Any] = {
        "access": json.loads(json.dumps(draft.get("access") or live_before.get("access") or {"record": "public", "files": "public"})),
        "files": {"enabled": bool((draft.get("files") or {}).get("enabled", True))},
        "metadata": meta_copy,
    }
    if isinstance(draft.get("pids"), Mapping) and draft["pids"]:
        put_payload["pids"] = json.loads(json.dumps(draft["pids"]))
    elif isinstance(live_before.get("pids"), Mapping) and live_before["pids"]:
        put_payload["pids"] = json.loads(json.dumps(live_before["pids"]))
    if env == "prod":
        assert_no_sandbox_leakage(put_payload, context=f"backfill-ispartof {kind}:{target}")

    updated = client.update_draft(rec_id, put_payload)
    upd_ids = _extract_record_identifiers(updated, base_url)
    if before_ids["version_doi"] and upd_ids["version_doi"] != before_ids["version_doi"]:
        raise ZenodoSafetyError(
            f"Backfill PUT altered version_doi on {rec_id}: {before_ids['version_doi']} -> {upd_ids['version_doi']}"
        )

    published = _publish_with_reconcile(
        client,
        rec_id,
        is_edit_draft=True,
        before_updated=live_before.get("updated"),
        expected_rel_key=target_key,
    )
    after_ids = _extract_record_identifiers(published, base_url)
    after_meta = published.get("metadata") or {}
    after_comms = sorted(_parent_community_ids(published))
    after_files = sorted(((published.get("files") or {}).get("entries") or {}).keys()) if isinstance((published.get("files") or {}).get("entries"), Mapping) else sorted(e["key"] for e in ((published.get("files") or {}).get("entries") or []))

    # Z-1: Positively assert the new IsPartOf relation actually landed on the published record!
    after_rels = {
        (
            str(r.get("scheme", "doi")).strip().lower(),
            str(r.get("identifier", "")).strip().lower(),
            str((r.get("relation_type") or {}).get("id", "")).strip().lower(),
        )
        for r in (after_meta.get("related_identifiers") or [])
        if isinstance(r, Mapping)
    }
    if target_key not in after_rels:
        raise ZenodoSafetyError(
            f"Backfill publish on {rec_id} succeeded without target IsPartOf relation {index_concept_doi!r}."
        )

    # Post-publish invariance assertions (Codex B09)
    for label, b_val, a_val in (
        ("record_id", before_ids["record_id"], after_ids["record_id"]),
        ("parent_id", before_ids["parent_id"], after_ids["parent_id"]),
        ("version_doi", before_ids["version_doi"], after_ids["version_doi"]),
        ("concept_doi", before_ids["concept_doi"], after_ids["concept_doi"]),
        ("publication_date", before_pub_date, after_meta.get("publication_date")),
        ("version", before_version, after_meta.get("version")),
        ("files", before_files, after_files),
        ("communities", before_comms, after_comms),
    ):
        if b_val != a_val:
            raise ZenodoSafetyError(f"Backfill invariance check failed for {rec_id} ({label}): {b_val!r} != {a_val!r}")

    entry["metadata_fingerprint"] = compute_metadata_fingerprint(put_payload)
    entry["updated_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    _set_state_slot(state, env, kind, target, entry)
    save_zenodo_state(state, state_path)
    return {"target": target, "record_id": rec_id, "action": "backfilled", "version_doi": after_ids["version_doi"]}


def open_zenodo_readdata_release(env: str, record_id: str, config: Mapping[str, Any]) -> Any:
    """Open a published Zenodo/Sandbox record via ``readdata`` (Section 2 & 5.5)."""
    from readdata import Release

    if env == "prod":
        return Release.zenodo(record_id)
    base_url = str(config["environments"][env]["base_url"]).rstrip("/")
    return Release.http(f"{base_url}/api/records/{record_id}/files", suffix="/content", flat=True)


def audit_published_record(
    *,
    env: str,
    kind: str,
    target: str,
    entry: Mapping[str, Any],
    config: Mapping[str, Any],
    client: InvenioRDMClient,
    check_range_reads: bool = True,
    expected_license_id: str | None = None,
    expected_community_id: str | None = None,
    expected_ispartof_doi: str | None = None,
    expected_haspart_dois: Sequence[str] | None = None,
) -> AuditRecordResult:
    """Read-only anonymous verification of a published Zenodo record, metadata, relations, and HTTP range reads."""
    record_id = str(entry.get("record_id") or "")
    checks: list[ihds.Check] = []
    if not record_id or entry.get("status") != "published":
        return AuditRecordResult(
            target=target,
            kind=kind,
            record_id=record_id,
            checks=[ihds.Check("record is published in state", "published", str(entry.get("status")), False)],
        )

    try:
        rec = client.get_record(record_id, authenticated=False)
    except Exception as exc:
        return AuditRecordResult(
            target=target,
            kind=kind,
            record_id=record_id,
            checks=[ihds.Check("public GET /api/records/{id}", "HTTP 200", f"{type(exc).__name__}: {exc}", False)],
        )

    base_url = str(config["environments"][env]["base_url"])
    ids = _extract_record_identifiers(rec, base_url)
    meta = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
    access = rec.get("access") if isinstance(rec.get("access"), Mapping) else {}

    checks.append(ihds.Check.equal("public record_id matches", record_id, ids["record_id"]))
    if entry.get("version_doi"):
        checks.append(ihds.Check.equal("version_doi matches", entry["version_doi"], ids["version_doi"]))
    if entry.get("concept_doi"):
        checks.append(ihds.Check.equal("concept_doi matches", entry["concept_doi"], ids["concept_doi"]))
    if entry.get("version"):
        checks.append(ihds.Check.equal("version matches", entry["version"], meta.get("version")))
    checks.append(ihds.Check.equal("public access record/files", ("public", "public"), (access.get("record"), access.get("files"))))

    # Prod sandbox-leakage check on live published metadata (Codex B11)
    if env == "prod":
        try:
            assert_no_sandbox_leakage(rec, context=f"audit {kind}:{target}")
            checks.append(ihds.Check("no sandbox markers in published metadata", "clean", "clean", True))
        except ZenodoSafetyError as exc:
            checks.append(ihds.Check("no sandbox markers in published metadata", "clean", str(exc), False))

    # Creator & ORCID check
    cfg_creators = config.get("creators") or []
    got_creators = meta.get("creators") or []
    creators_ok = _creators_match(got_creators, cfg_creators)
    checks.append(ihds.Check("creators and ORCID match config", "exact match", "exact match" if creators_ok else str(got_creators), creators_ok))

    # License check
    if expected_license_id:
        got_rights = [str(r.get("id") or "") for r in (meta.get("rights") or []) if isinstance(r, Mapping)]
        checks.append(ihds.Check("license matches catalog", expected_license_id, ", ".join(got_rights), expected_license_id in got_rights))

    # Community membership check
    if expected_community_id:
        got_comms = _parent_community_ids(rec)
        checks.append(
            ihds.Check(
                "attached to configured community",
                expected_community_id,
                ", ".join(got_comms) or "none",
                expected_community_id in got_comms,
            )
        )

    # Related identifiers checks (IsPartOf / HasPart)
    rel_set = {
        (
            str(r.get("relation_type", {}).get("id", "")).lower(),
            str(r.get("identifier", "")).lower(),
        )
        for r in (meta.get("related_identifiers") or [])
        if isinstance(r, Mapping)
    }
    if expected_ispartof_doi:
        has_ispartof = ("ispartof", expected_ispartof_doi.lower()) in rel_set
        checks.append(ihds.Check("IsPartOf links Index concept DOI", expected_ispartof_doi, "present" if has_ispartof else "missing", has_ispartof))
    if expected_haspart_dois is not None:
        got_hasparts = sorted(ident for rel_t, ident in rel_set if rel_t == "haspart")
        exp_hasparts = sorted(d.lower() for d in expected_haspart_dois)
        checks.append(ihds.Check.equal("Index HasPart matches all published child DOIs", exp_hasparts, got_hasparts))

    # Verify files + MD5 checksums on public record
    remote_files_entries = (rec.get("files") or {}).get("entries", {})
    if isinstance(remote_files_entries, list):
        remote_map = {str(e["key"]): e for e in remote_files_entries}
    elif isinstance(remote_files_entries, Mapping):
        remote_map = {str(k): v for k, v in remote_files_entries.items()}
    else:
        remote_map = {}

    expected_files = entry.get("files") or {}
    checks.append(ihds.Check.equal("published file set matches state", sorted(expected_files), sorted(remote_map)))
    if kind == "index":
        ver_str = str(entry.get("version") or "0.0.0")
        ver_parts = tuple(int(p) for p in ver_str.split(".")[:3] if p.isdigit())
        # Index v1.0.0 / v1.1.0 predate protocol_metadata.json (6 files); v1.2.0+ require the full 7-file allowlist.
        req_index_files = (
            PUBLIC_INDEX_ALLOWLIST
            if ver_parts >= (1, 2, 0) or "protocol_metadata.json" in expected_files
            else (PUBLIC_INDEX_ALLOWLIST - {"protocol_metadata.json"})
        )
        checks.append(
            ihds.Check.equal(
                "Index published files match required version allowlist",
                sorted(req_index_files),
                sorted(remote_map),
            )
        )

    md5_mismatches: list[str] = []
    size_mismatches: list[str] = []
    for fname, fmeta in sorted(expected_files.items()):
        rf = remote_map.get(fname)
        if not isinstance(rf, Mapping):
            continue
        if int(rf.get("size", -1)) != int(fmeta["size"]):
            size_mismatches.append(f"{fname}({rf.get('size')}!={fmeta['size']})")
        if str(rf.get("checksum") or "") != f"md5:{fmeta['md5']}":
            md5_mismatches.append(f"{fname}({rf.get('checksum')}!=md5:{fmeta['md5']})")
    checks.append(
        ihds.Check("all remote file sizes match", "0 mismatches", "0 mismatches" if not size_mismatches else ", ".join(size_mismatches), not size_mismatches)
    )
    checks.append(
        ihds.Check("all remote MD5 checksums match", "0 mismatches", "0 mismatches" if not md5_mismatches else ", ".join(md5_mismatches), not md5_mismatches)
    )

    if check_range_reads and kind in ("dataset", "harmonized") and "metadata.json" in expected_files:
        try:
            rel = open_zenodo_readdata_release(env, record_id, config)
            remote_meta = rel.metadata
            res_names = sorted((remote_meta.get("resources") or {}).keys())
            checks.append(ihds.Check("readdata loads remote metadata.json", ">=1 resource", f"{len(res_names)} resources", len(res_names) >= 1))

            resources_meta = remote_meta.get("resources") or {}
            pq_candidates = sorted(
                (int(expected_files[str(rmeta["path"])]["size"]), rname, str(rmeta["path"]))
                for rname, rmeta in resources_meta.items()
                if isinstance(rmeta, Mapping)
                and str(rmeta.get("path", "")) in expected_files
                and str(rmeta.get("path", "")).endswith(".parquet")
            )
            if pq_candidates:
                _, small_rname, small_fname = pq_candidates[0]
                small_url = f"{base_url.rstrip('/')}/api/records/{record_id}/files/{urllib.parse.quote(small_fname, safe='')}/content"

                import duckdb
                import polars as pl

                con = duckdb.connect()
                try:
                    n_rows = con.sql(f"SELECT count(*) FROM read_parquet({ihds.sql_literal(small_url)})").fetchall()[0][0]
                finally:
                    con.close()
                checks.append(ihds.Check(f"DuckDB remote range read ({small_fname})", ">0 rows", f"{n_rows} rows", int(n_rows) > 0))

                with rel.open_resource(small_rname) as fh:
                    small_df = pl.read_parquet(fh)
                checks.append(
                    ihds.Check(
                        f"readdata open_resource + Polars ({small_rname})",
                        ">0 rows",
                        f"{small_df.height} rows",
                        small_df.height > 0,
                    )
                )

                large_candidates = [c for c in pq_candidates if c[0] >= 262_144]
                if large_candidates:
                    _, large_rname, large_fname = large_candidates[0]
                    pl_df = rel.lazyframe(large_rname).limit(1).collect()
                    checks.append(
                        ihds.Check(
                            f"readdata/Polars lazyframe range read ({large_fname})",
                            "1 row",
                            f"{pl_df.height} row",
                            pl_df.height == 1,
                        )
                    )
        except Exception as exc:
            checks.append(ihds.Check("anonymous readdata/DuckDB/Polars range read", "success", f"{type(exc).__name__}: {exc}", False))

    return AuditRecordResult(target=target, kind=kind, record_id=record_id, checks=checks)
