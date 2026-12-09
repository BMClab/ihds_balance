"""Phase Z1a: Local Option-A public release exporter and full-artifact privacy scanner.

Transforms private faithful integrated releases under ``data/integrated/<dataset>/``
into Zenodo-ready Option-2 flat public packages under ``data/public_exports/<dataset>/``
(``<dataset>__<table>.parquet``, sanitized ``metadata.json`` with ``release_tier="public_export"``,
and generated ``README.md``) by applying every rule in ``catalog/public_privacy_policy.json``.

Does NOT perform any network or Zenodo upload operations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from ihds_balance import integration as ihds

DEFAULT_POLICY_REL = Path("catalog") / "public_privacy_policy.json"

# Regex patterns enforced by the full-artifact privacy scanner (C-6 / R-8)
_MONTH_NAMES = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DATE_RE = re.compile(
    r"(?:19|20)\d{2}[-_/.](?:0[1-9]|1[0-2])[-_/.](?:0[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])[-_/.](?:0?[1-9]|1[0-2])[-_/.](?:19|20)\d{2}"
    r"|(?:19|20)\d{2}[-_/]\d{2}[-_/]\d{2}|\d{2}[-_/]\d{2}[-_/](?:19|20)\d{2}"
    r"|(?<![0-9])(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?![0-9])"
    rf"|\b(?:0?[1-9]|[12]\d|3[01])[-/\s]{_MONTH_NAMES}[-/\s](?:19|20)\d{{2}}\b"
    rf"|\b{_MONTH_NAMES}\s+(?:0?[1-9]|[12]\d|3[01]),?\s+(?:19|20)\d{{2}}\b",
    re.I,
)
_MAC_RE = re.compile(
    r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{2}(?:[_:-][0-9A-Fa-f]{2}){5}(?![0-9A-Fa-f])"
    r"|(?<![0-9A-Fa-f])[0-9A-Fa-f]{4}(?:\.[0-9A-Fa-f]{4}){2}(?![0-9A-Fa-f])"
)
_UNSEP_MAC_RE = re.compile(
    r"(?<![0-9A-Fa-f])(?=[0-9A-Fa-f]{12}(?![0-9A-Fa-f]))(?=[0-9]*[A-Fa-f])(?=[A-Fa-f]*[0-9])[0-9A-Fa-f]{12}"
)
_OSLO_TRIAL_ID_RE = re.compile(r"^(?:ec|nm)20\d{2}_(?:[A-Z]|\d{1,2})_\d{2}$")
_AGE_COL_RE = re.compile(r"(?:^|_)age(?:$|_)", re.I)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_HOME_PATH_RE = re.compile(r"(?:[A-Za-z]:\\(?:Users|Documents|Desktop)\\|/Users/|/home/|/media/|\\\\[A-Za-z0-9._-]+\\[A-Za-z0-9._-]+|Desktop\\|Documents\\)", re.I)
_SENSITIVE_COL_NAME_RE = re.compile(
    r"(name|date|recorded_at|save_at|timestamp|comment|medication|surgery|illness|disability|orthosis|history|(?:^|_)phone(?:$|_)|(?:^|_)mobile(?:$|_)|email|birth|(?:^|_)dob(?:$|_)|(?:^|_)ssn(?:$|_)|(?:^|_)cpf(?:$|_)|address|street|serial)",
    re.I,
)
_OREILLY_UNMAPPED_PREFIX_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2,3}_(?:Trial_\d+|T\d{2})\b")
_OREILLY_SUBJECT_MENTION_RE = re.compile(r"\bsubject\s+([A-Z]{2,3})(?![A-Za-z0-9_])", re.I)
_JENSENIUS_TS_FILENAME_RE = re.compile(r"\bS\d+_\d+_20\d{2}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}\.txt\b")
_ISO_SESSION_TS_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}T\d{2}[-:]\d{2}[-:]\d{2}\b")
_CLOCK_HMS_RE = re.compile(r"\b(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d\b")
_README_VERSION_DATE_RE = re.compile(r"'version':\s*'(?:19|20)\d{2}-\d{2}-\d{2}'")
_DRYAD_VERSION_ARCHIVE_RE = re.compile(r"doi_10_5061_dryad_[A-Za-z0-9_]+__v(?:19|20)\d{6}\.zip", re.I)
_NUMERIC_AGE_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*$")
_AGE_NUM_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")

_VALID_POLICY_ACTIONS = frozenset(
    {
        "drop",
        "coarsen_int_years",
        "opaque_id",
        "redact_opaque_id",
        "keep_verified_non_identifying",
        "keep_verified_relative",
        "preserve_topcode",
    }
)

# Keys inside metadata.json that legitimately hold build/verification dates or hashes (not participant dates)
_META_DATE_SAFE_KEYS = frozenset(
    {
        "created_utc",
        "exported_utc",
        "source_release_created_utc",
        "license_verified_date",
        "updated",
        "sha256",
        "git_commit",
        "source_git_commit",
        "exporter_git_commit",
        "notebook_sha256",
        "catalog_sha256",
        "source_semantics_sha256",
        "qc_reasons_sha256",
        "toolkit_sha256",
        "exporter_sha256",
        "bibliography_sha256",
        "lockfile_sha256",
        "policy_sha256",
    }
)


def _safe_child_path(base_dir: Path, rel_name: str) -> Path:
    """Resolve ``rel_name`` as a direct single-segment filename under ``base_dir``."""
    if not isinstance(rel_name, str) or not rel_name or "/" in rel_name or "\\" in rel_name or rel_name in {".", ".."}:
        raise ValueError(f"Unsafe manifest resource path (must be a plain filename): {rel_name!r}")
    base_resolved = base_dir.resolve()
    target = (base_dir / rel_name).resolve()
    if target.parent != base_resolved:
        raise ValueError(f"Manifest resource path escapes directory {base_dir}: {rel_name!r}")
    return base_dir / rel_name


def _is_short_uppercase_code(val: str) -> bool:
    return 1 <= len(val) <= 3 and val.isalpha() and val.isupper()


def _fsync_dir_contents(directory: Path) -> None:
    """Best-effort fsync of files in ``directory`` and the directory entry itself."""
    for child in directory.iterdir():
        if child.is_file():
            try:
                with child.open("rb") as fh:
                    os.fsync(fh.fileno())
            except OSError:
                pass
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _validate_policy_doc(doc: object) -> dict[str, object]:
    """Validate privacy policy schema, action names, and duplicate rules at load time."""
    if not isinstance(doc, dict):
        raise ValueError("Privacy policy JSON root must be an object")
    rules = doc.get("rules")
    if not isinstance(rules, list):
        raise ValueError("Privacy policy must contain a 'rules' list")
    seen: set[tuple[str, str, str]] = set()
    for i, rule in enumerate(rules):
        if not isinstance(rule, Mapping):
            raise ValueError(f"Privacy policy rule #{i} must be an object")
        for req_key in ("dataset", "resource", "column", "action"):
            val = rule.get(req_key)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Privacy policy rule #{i} missing non-empty string field {req_key!r}")
        action = str(rule["action"])
        if action not in _VALID_POLICY_ACTIONS:
            raise ValueError(
                f"Privacy policy rule #{i} ({rule['dataset']}.{rule['resource']}.{rule['column']}): "
                f"unknown action {action!r}; valid actions: {sorted(_VALID_POLICY_ACTIONS)}"
            )
        key = (str(rule["dataset"]), str(rule["resource"]), str(rule["column"]))
        if key in seen:
            raise ValueError(f"Duplicate privacy policy rule for {key[0]}.{key[1]}.{key[2]}")
        seen.add(key)
    return doc


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_privacy_policy(policy_path: Path | None = None) -> tuple[dict[str, object], str]:
    path = Path(policy_path) if policy_path is not None else ihds.repo_root() / DEFAULT_POLICY_REL
    raw = path.read_bytes()
    doc = _validate_policy_doc(json.loads(raw.decode("utf-8")))
    return doc, hashlib.sha256(raw).hexdigest()


def _rules_for_dataset(policy: Mapping[str, object], dataset: str) -> dict[str, dict[str, dict[str, object]]]:
    """Return nested mapping ``{resource: {column: rule}}`` for ``dataset``."""
    out: dict[str, dict[str, dict[str, object]]] = {}
    for rule in policy.get("rules", []):  # type: ignore[union-attr]
        if isinstance(rule, Mapping) and rule.get("dataset") == dataset:
            res = str(rule["resource"])
            col = str(rule["column"])
            out.setdefault(res, {})[col] = dict(rule)
    return out


def _modifying_actions() -> frozenset[str]:
    return frozenset({"drop", "coarsen_int_years", "opaque_id", "redact_opaque_id"})


def _build_opaque_maps(
    con: duckdb.DuckDBPyConnection,
    dataset: str,
    src_dir: Path,
    ds_rules: Mapping[str, Mapping[str, Mapping[str, object]]],
) -> dict[str, dict[str, str]]:
    """Build deterministic, cross-table-consistent opaque ID maps for ``dataset``."""
    maps: dict[str, dict[str, str]] = {}

    if dataset == "oreilly25":
        subj_pq = src_dir / "subjects.parquet"
        subjs = [
            str(r[0])
            for r in con.sql(f"SELECT DISTINCT subject FROM read_parquet({ihds.sql_literal(subj_pq)}) ORDER BY 1").fetchall()
            if r[0] is not None
        ]
        subj_map: dict[str, str] = {}
        idx = 1
        for s in subjs:
            if _is_short_uppercase_code(s):
                subj_map[s] = f"oreilly25_s{idx:02d}"
                idx += 1
            else:
                subj_map[s] = s
        maps["subject"] = subj_map

        trial_pq = src_dir / "trials.parquet"
        trials = [
            str(r[0])
            for r in con.sql(f"SELECT DISTINCT trial FROM read_parquet({ihds.sql_literal(trial_pq)}) ORDER BY 1").fetchall()
            if r[0] is not None
        ]
        trial_map: dict[str, str] = {}
        for t in trials:
            mapped = t
            for old_s, new_s in subj_map.items():
                if old_s != new_s and mapped.startswith(f"{old_s}_"):
                    mapped = f"{new_s}_{mapped[len(old_s) + 1:]}"
                    break
            trial_map[t] = mapped
        maps["trial"] = trial_map
        return maps

    if dataset == "jensenius26":
        bf_pq = src_dir / "balance_files.parquet"
        bfiles = [
            str(r[0])
            for r in con.sql(
                f"SELECT DISTINCT balance_file FROM read_parquet({ihds.sql_literal(bf_pq)}) WHERE balance_file IS NOT NULL ORDER BY 1"
            ).fetchall()
        ]
        maps["balance_file"] = {bf: f"jensenius26_bf_{i:03d}" for i, bf in enumerate(bfiles, 1)}

        br_pq = src_dir / "breathing.parquet"
        br_files = [
            str(r[0])
            for r in con.sql(
                f"SELECT DISTINCT breathing_file FROM read_parquet({ihds.sql_literal(br_pq)}) WHERE breathing_file IS NOT NULL ORDER BY 1"
            ).fetchall()
        ]
        maps["breathing_file"] = {f: f"jensenius26_br_{i:03d}" for i, f in enumerate(br_files, 1)}

        devs = [
            str(r[0])
            for r in con.sql(
                f"SELECT DISTINCT device FROM read_parquet({ihds.sql_literal(br_pq)}) WHERE device IS NOT NULL ORDER BY 1"
            ).fetchall()
        ]
        maps["device"] = {d: f"jensenius26_dev_{i:02d}" for i, d in enumerate(devs, 1)}
        return maps

    # Generic fallback for any future dataset with opaque_id rules
    for rname, col_rules in ds_rules.items():
        pq = src_dir / f"{rname}.parquet"
        if not pq.is_file():
            continue
        for cname, rule in col_rules.items():
            if rule.get("action") == "opaque_id" and cname not in maps:
                vals = [
                    str(r[0])
                    for r in con.sql(
                        f"SELECT DISTINCT {ihds.sql_identifier(cname)} FROM read_parquet({ihds.sql_literal(pq)}) "
                        f"WHERE {ihds.sql_identifier(cname)} IS NOT NULL ORDER BY 1"
                    ).fetchall()
                ]
                maps[cname] = {v: f"{dataset}_{cname}_{i:04d}" for i, v in enumerate(vals, 1)}
    return maps


def _redact_string(text: str, *, dataset: str, opaque_maps: Mapping[str, Mapping[str, str]]) -> str:
    """Sanitize a prose/filename string so no dates, MACs, or short upstream subject codes leak."""
    out = text
    if dataset == "oreilly25":
        subj_map = opaque_maps.get("subject", {})
        for old_s, new_s in sorted(subj_map.items(), key=lambda kv: -len(kv[0])):
            if old_s == new_s:
                continue
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(old_s)}(?![A-Za-z0-9])")
            out = pat.sub(new_s, out)
        out = _OREILLY_UNMAPPED_PREFIX_RE.sub("[redacted-subject-trial]", out)
    if dataset == "jensenius26":
        bf_map = opaque_maps.get("balance_file", {})
        for old_bf, new_bf in bf_map.items():
            if old_bf in out:
                out = out.replace(old_bf, new_bf)
        out = _JENSENIUS_TS_FILENAME_RE.sub("[redacted-balance-file]", out)
        out = _ISO_SESSION_TS_RE.sub("[redacted-timestamp]", out)
        out = _CLOCK_HMS_RE.sub("[redacted-time]", out)
    if dataset == "audiffren16":
        out = re.sub(r"Parkinsonism\s+diagnosis\s*\(diagnosis_via_overlap\)", "participant overlap (see participant_overlap.json)", out, flags=re.I)
        out = re.sub(r"\bParkinsonism\b", "overlapping cohort", out, flags=re.I)
    # Generic guard for MAC addresses in prose (lookarounds preserve surrounding delimiters)
    out = _MAC_RE.sub("[redacted-mac]", out)
    return out


def _sanitize_json_obj(
    obj: object,
    *,
    dataset: str,
    opaque_maps: Mapping[str, Mapping[str, str]],
    parent_key: str | None = None,
) -> object:
    if isinstance(obj, dict):
        return {
            k: (v if k in _META_DATE_SAFE_KEYS else _sanitize_json_obj(v, dataset=dataset, opaque_maps=opaque_maps, parent_key=k))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_sanitize_json_obj(v, dataset=dataset, opaque_maps=opaque_maps, parent_key=parent_key) for v in obj]
    if isinstance(obj, str):
        return _redact_string(obj, dataset=dataset, opaque_maps=opaque_maps)
    return obj


def _render_public_readme(
    dataset: str,
    cat_entry: Mapping[str, object],
    doc: Mapping[str, object],
    applied_rules: Sequence[Mapping[str, object]],
    opaque_maps: Mapping[str, Mapping[str, str]],
) -> str:
    src = doc.get("source", {}) if isinstance(doc.get("source"), Mapping) else {}
    spdx = src.get("license_spdx", cat_entry.get("license_spdx", "unknown"))
    doi_data = src.get("doi_data", cat_entry.get("doi_data", ""))
    doi_art = src.get("doi_article", cat_entry.get("doi_article"))
    attribution = src.get("attribution", "")
    scope = doc.get("eligible_scope", cat_entry.get("eligible_scope", ""))
    caveats = cat_entry.get("known_qc_caveats", [])

    lines = [
        f"# `ihds_balance` Public Integrated Release — `{dataset}`",
        "",
        "- **Release tier:** `public_export` (Option-A privacy-minimized public package)",
        f"- **Schema version:** `{doc.get('schema_version')}`",
        f"- **License:** `{spdx}` (inherited from upstream deposit; redistribute with attribution)",
        f"- **Upstream data DOI:** <https://doi.org/{doi_data}>" if doi_data else "- **Upstream data DOI:** n/a",
    ]
    if doi_art:
        lines.append(f"- **Upstream article DOI:** <https://doi.org/{doi_art}>")
    if scope:
        lines.append(f"- **Eligible scope:** {scope}")
    lines.extend(
        [
            "",
            "## Cite Both",
            "",
            "When using this package, please cite **both** the original upstream study/deposit and `ihds_balance`:",
            "",
            f"1. **Original source:** {attribution}" if attribution else "1. **Original source:** see `metadata.json` -> `source`.",
            "2. **Integrated package:** `ihds_balance` (BMClab — Integrated & Harmonized Dataset of Standing Balance; see `metadata.json` for exact release provenance).",
            "",
            "## Files",
            "",
            "| Resource | File | Rows | Columns |",
            "|---|---|---:|---:|",
        ]
    )
    resources = doc.get("resources", {})
    if isinstance(resources, Mapping):
        for rname, rmeta in resources.items():
            if isinstance(rmeta, Mapping):
                lines.append(
                    f"| `{rname}` | `{rmeta.get('path')}` | {int(rmeta.get('rows', 0)):,} | {int(rmeta.get('column_count', 0))} |"
                )

    lines.extend(["", "## Privacy Minimization Applied (Option A)", ""])
    if applied_rules:
        for r in applied_rules:
            lines.append(f"- `{r['resource']}.{r['column']}`: `{r['action']}`")
    else:
        lines.append("- No sensitive or identifying fields required modification; verified clean by automated privacy scan.")

    if caveats:
        lines.extend(["", "## Known Quality-Control Caveats", ""])
        for c in caveats:
            lines.append(f"- {_redact_string(str(c), dataset=dataset, opaque_maps=opaque_maps)}")

    lines.append("")
    return "\n".join(lines)


def export_dataset_public(
    dataset: str,
    *,
    integrated_root: Path | None = None,
    out_root: Path | None = None,
    policy_path: Path | None = None,
    catalog_path: Path | None = None,
    link_unchanged: bool = True,
) -> tuple[Path, list[ihds.Check]]:
    """Export one integrated dataset into an Option-A flat public package and validate + scan it."""
    root = ihds.repo_root()
    src_root = Path(integrated_root) if integrated_root is not None else root / "data" / "integrated"
    dst_root = Path(out_root) if out_root is not None else root / "data" / "public_exports"
    src_dir = src_root / dataset
    if not (src_dir / "metadata.json").is_file():
        raise FileNotFoundError(f"Integrated release not found: {src_dir}")

    policy, policy_sha = load_privacy_policy(policy_path)
    ds_rules = _rules_for_dataset(policy, dataset)
    cat_entry = ihds.catalog_entry(dataset, catalog_path=catalog_path)
    src_manifest = json.loads((src_dir / "metadata.json").read_text(encoding="utf-8"))

    dst_dir = dst_root / dataset
    stage_dir = dst_root / f".{dataset}.pub_stage.{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    try:
        opaque_maps = _build_opaque_maps(con, dataset, src_dir, ds_rules)
        src_resources: dict[str, dict[str, object]] = dict(src_manifest["resources"])
        pub_resources: dict[str, dict[str, object]] = {}
        applied_rules: list[dict[str, object]] = []
        mod_actions = _modifying_actions()

        # H-3: verify every modifying policy rule targets an existing resource in the manifest
        for rname_rule, col_rules_check in ds_rules.items():
            mod_cols = [c for c, r in col_rules_check.items() if r.get("action") in mod_actions]
            if mod_cols and rname_rule not in src_resources:
                raise ValueError(
                    f"Privacy policy for {dataset} has modifying rule(s) on missing resource "
                    f"{rname_rule!r}: {sorted(mod_cols)}"
                )

        for rname, rmeta in src_resources.items():
            src_pq = _safe_child_path(src_dir, str(rmeta["path"]))
            pub_fname = f"{dataset}__{rname}.parquet"
            dst_pq = stage_dir / pub_fname
            col_rules = ds_rules.get(rname, {})
            active_rules = {c: r for c, r in col_rules.items() if r.get("action") in mod_actions}

            new_rmeta = json.loads(json.dumps(rmeta))
            new_rmeta["path"] = pub_fname

            if not active_rules:
                # Zero privacy modifications needed on this table: hardlink (or copy) byte-identically
                linked = False
                if link_unchanged:
                    try:
                        os.link(src_pq, dst_pq)
                        linked = True
                    except OSError:
                        linked = False
                if not linked:
                    shutil.copy2(src_pq, dst_pq)
            else:
                cols_info = con.sql(f"DESCRIBE SELECT * FROM read_parquet({ihds.sql_literal(src_pq)})").fetchall()
                existing_cols = {c[0] for c in cols_info}
                missing_rule_cols = sorted(set(active_rules) - existing_cols)
                if missing_rule_cols:
                    raise ValueError(
                        f"Privacy policy for {dataset}.{rname} references missing column(s): {missing_rule_cols}"
                    )
                select_exprs: list[str] = []
                dropped_cols: set[str] = set()
                for col_name, _col_type, *_ in cols_info:
                    rule = active_rules.get(col_name)
                    if rule is None:
                        select_exprs.append(ihds.sql_identifier(col_name))
                        continue
                    action = str(rule["action"])
                    applied_rules.append({"resource": rname, "column": col_name, "action": action})
                    if action == "drop":
                        dropped_cols.add(col_name)
                        continue
                    elif action == "coarsen_int_years":
                        select_exprs.append(f"CAST(floor({ihds.sql_identifier(col_name)}) AS DOUBLE) AS {ihds.sql_identifier(col_name)}")
                    elif action == "opaque_id":
                        cmap = opaque_maps.get(col_name)
                        if cmap is None:
                            raise RuntimeError(f"{dataset}.{rname}.{col_name}: missing opaque_id map")
                        # Register tiny mapping table in DuckDB for exact, fast join/CASE mapping
                        map_tbl = f"_map_{rname}_{col_name}"
                        con.execute(f"CREATE OR REPLACE TEMP TABLE {map_tbl} (old_v VARCHAR, new_v VARCHAR)")
                        con.executemany(f"INSERT INTO {map_tbl} VALUES (?, ?)", list(cmap.items()))
                        # Guard against silent NULL creation for any unmapped non-NULL input value
                        n_unmapped = con.sql(
                            f"SELECT count(*) FROM read_parquet({ihds.sql_literal(src_pq)}) "
                            f"WHERE {ihds.sql_identifier(col_name)} IS NOT NULL "
                            f"AND {ihds.sql_identifier(col_name)} NOT IN (SELECT old_v FROM {map_tbl})"
                        ).fetchall()[0][0]
                        if n_unmapped > 0:
                            raise RuntimeError(f"{dataset}.{rname}.{col_name}: {n_unmapped} non-NULL values missing from opaque_id map")
                        select_exprs.append(
                            f"(SELECT new_v FROM {map_tbl} WHERE old_v = {ihds.sql_identifier(col_name)}) AS {ihds.sql_identifier(col_name)}"
                        )
                    elif action == "redact_opaque_id":
                        raw_vals = [
                            str(r[0])
                            for r in con.sql(
                                f"SELECT DISTINCT {ihds.sql_identifier(col_name)} FROM read_parquet({ihds.sql_literal(src_pq)}) "
                                f"WHERE {ihds.sql_identifier(col_name)} IS NOT NULL"
                            ).fetchall()
                        ]
                        rmap = {v: _redact_string(v, dataset=dataset, opaque_maps=opaque_maps) for v in raw_vals}
                        map_tbl = f"_rmap_{rname}_{col_name}"
                        con.execute(f"CREATE OR REPLACE TEMP TABLE {map_tbl} (old_v VARCHAR, new_v VARCHAR)")
                        con.executemany(f"INSERT INTO {map_tbl} VALUES (?, ?)", list(rmap.items()))
                        select_exprs.append(
                            f"(SELECT new_v FROM {map_tbl} WHERE old_v = {ihds.sql_identifier(col_name)}) AS {ihds.sql_identifier(col_name)}"
                        )
                    else:
                        raise ValueError(f"Unsupported privacy action: {action!r}")

                tbl_name = f"pub_{rname}"
                # REL-04: deterministic row ordering using declared primary key (or source row order)
                pk_raw = rmeta.get("primary_key")
                pk_cols = [str(c) for c in pk_raw if isinstance(c, str) and c not in dropped_cols] if isinstance(pk_raw, list) else []
                con.execute(
                    f"CREATE OR REPLACE TEMP TABLE {tbl_name} AS "
                    f"SELECT {', '.join(select_exprs)} FROM read_parquet({ihds.sql_literal(src_pq)})"
                )
                written = ihds.write_parquet(
                    con,
                    tbl_name,
                    dst_pq,
                    order_by=pk_cols or None,
                    metadata={"ihds.dataset": dataset, "ihds.release_tier": "public_export"},
                )
                con.execute(f"DROP TABLE {tbl_name}")
                new_rmeta["rows"] = written.rows
                new_rmeta["column_count"] = written.columns
                new_rmeta["bytes"] = written.bytes
                new_rmeta["row_groups"] = written.row_groups
                new_rmeta["sha256"] = _sha256_file(dst_pq)
                if isinstance(new_rmeta.get("columns"), dict):
                    for dc in dropped_cols:
                        new_rmeta["columns"].pop(dc, None)
                    for col_name, rule in active_rules.items():
                        if col_name in new_rmeta["columns"] and rule["action"] == "coarsen_int_years":
                            cmeta = new_rmeta["columns"][col_name]
                            cmeta["description"] = f"{cmeta.get('description', '')} (Coarsened to integer years via floor() for public export.)".strip()
                        elif col_name in new_rmeta["columns"] and rule["action"] in {"opaque_id", "redact_opaque_id"}:
                            cmeta = new_rmeta["columns"][col_name]
                            cmeta["description"] = f"{cmeta.get('description', '')} (Replaced with opaque public identifier.)".strip()

            pub_resources[rname] = new_rmeta

        # Build sanitized public metadata.json
        pub_doc = _sanitize_json_obj(src_manifest, dataset=dataset, opaque_maps=opaque_maps)
        assert isinstance(pub_doc, dict)
        pub_doc["release_tier"] = "public_export"
        exporter_commit, exporter_dirty = ihds._git_provenance(root)
        pub_doc["public_export_provenance"] = {
            "source_git_commit": src_manifest.get("git_commit"),
            "source_release_created_utc": src_manifest.get("created_utc"),
            "exporter_git_commit": exporter_commit,
            "exporter_git_dirty": exporter_dirty,
            "exporter_sha256": _sha256_file(Path(__file__).resolve()),
            "toolkit_sha256": _sha256_file(Path(ihds.__file__).resolve()),
            "policy_sha256": policy_sha,
            "exported_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "rules_applied": applied_rules,
        }
        mods = list(pub_doc.get("modifications", [])) if isinstance(pub_doc.get("modifications"), list) else []
        mods.append(
            {
                "kind": "public_privacy_minimization",
                "description": (
                    f"Applied Option-A public privacy minimization policy ({len(applied_rules)} column rule(s)) "
                    "and flat Option-2 Zenodo file naming (<dataset>__<table>.parquet) with sanitized metadata and README."
                ),
            }
        )
        pub_doc["modifications"] = mods
        pub_doc["resources"] = pub_resources
        # Final sanitization pass over resource column descriptions too
        pub_doc["resources"] = _sanitize_json_obj(pub_resources, dataset=dataset, opaque_maps=opaque_maps)

        (stage_dir / "metadata.json").write_text(json.dumps(pub_doc, indent=2) + "\n", encoding="utf-8")
        readme_text = _render_public_readme(dataset, cat_entry, pub_doc, applied_rules, opaque_maps)
        (stage_dir / "README.md").write_text(readme_text, encoding="utf-8")

        # Collect any replaced raw subject codes so the scan also verifies zero residual leaks
        forbidden_tokens = sorted(
            {
                old_v
                for old_v, new_v in opaque_maps.get("subject", {}).items()
                if old_v != new_v and len(old_v) >= 2
            }
        )

        # Validate public_export profile + full-artifact privacy scan BEFORE promoting!
        val_checks = ihds.validate_release(
            stage_dir,
            strict=True,
            profile="public_export",
            expected_dataset=dataset,
            check_canonical_source=True,
            catalog_path=catalog_path,
        )
        scan_checks = scan_public_export(
            stage_dir,
            dataset,
            policy_path=policy_path,
            forbidden_tokens=forbidden_tokens or None,
        )
        all_checks = val_checks + scan_checks
        ihds.require(all_checks)

        # Durable promote: fsync staged files first; never delete backup if restore fails
        _fsync_dir_contents(stage_dir)
        dst_root.mkdir(parents=True, exist_ok=True)
        backup = dst_root / f".{dataset}.pub_backup.{os.getpid()}"
        if backup.exists():
            shutil.rmtree(backup)
        had_old = dst_dir.exists()
        promoted = False
        try:
            if had_old:
                os.replace(dst_dir, backup)
            os.replace(stage_dir, dst_dir)
            promoted = True
        except BaseException:
            if had_old and backup.exists() and not dst_dir.exists():
                os.replace(backup, dst_dir)
            raise
        finally:
            if promoted and backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
        return dst_dir, all_checks
    finally:
        con.close()
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def scan_public_export(
    export_dir: Path,
    dataset: str,
    *,
    policy_path: Path | None = None,
    forbidden_tokens: Sequence[str] | None = None,
) -> list[ihds.Check]:
    """Full-artifact privacy scanner checking every exported Parquet table, metadata.json, and README.md."""
    export_dir = Path(export_dir)
    policy, _ = load_privacy_policy(policy_path)
    ds_rules = _rules_for_dataset(policy, dataset)
    doc = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
    resources: Mapping[str, Mapping[str, object]] = doc["resources"]
    forbidden_res = [
        re.compile(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])")
        for tok in (forbidden_tokens or [])
        if tok
    ]

    checks: list[ihds.Check] = []
    con = duckdb.connect()
    try:
        dropped_leaks: list[str] = []
        frac_age_leaks: list[str] = []
        over_89_leaks: list[str] = []
        pattern_leaks: list[str] = []

        for rname, rmeta in resources.items():
            pq_path = _safe_child_path(export_dir, str(rmeta["path"]))
            cols = con.sql(f"DESCRIBE SELECT * FROM read_parquet({ihds.sql_literal(pq_path)})").fetchall()
            col_map = {c[0]: c[1] for c in cols}
            r_rules = ds_rules.get(rname, {})

            # 1. Verify zero dropped columns remain in Parquet or manifest
            for col_name, rule in r_rules.items():
                if rule.get("action") == "drop":
                    if col_name in col_map or (isinstance(rmeta.get("columns"), Mapping) and col_name in rmeta["columns"]):
                        dropped_leaks.append(f"{rname}.{col_name}")
                elif rule.get("action") == "coarsen_int_years" and col_name in col_map:
                    n_frac = con.sql(
                        f"SELECT count(*) FROM read_parquet({ihds.sql_literal(pq_path)}) "
                        f"WHERE {ihds.sql_identifier(col_name)} IS NOT NULL "
                        f"AND {ihds.sql_identifier(col_name)} != floor({ihds.sql_identifier(col_name)})"
                    ).fetchall()[0][0]
                    if n_frac > 0:
                        frac_age_leaks.append(f"{rname}.{col_name}({n_frac})")

            # 2. Check numeric AND string ages <= 89 across any *_age* column (preserving explicit top-code ">89" where authorized) (C-6)
            for cname, ctype in col_map.items():
                is_age_col = bool(_AGE_COL_RE.search(cname))
                if is_age_col and any(t in ctype for t in ("DOUBLE", "FLOAT", "BIGINT", "INT", "DECIMAL")):
                    n_over = con.sql(
                        f"SELECT count(*) FROM read_parquet({ihds.sql_literal(pq_path)}) "
                        f"WHERE {ihds.sql_identifier(cname)} > 89"
                    ).fetchall()[0][0]
                    if n_over > 0:
                        over_89_leaks.append(f"{rname}.{cname}({n_over})")
                elif is_age_col and "VARCHAR" in ctype:
                    allow_topcode = r_rules.get(cname, {}).get("action") == "preserve_topcode"
                    age_vals = [
                        str(r[0])
                        for r in con.sql(
                            f"SELECT DISTINCT {ihds.sql_identifier(cname)} FROM read_parquet({ihds.sql_literal(pq_path)}) "
                            f"WHERE {ihds.sql_identifier(cname)} IS NOT NULL"
                        ).fetchall()
                    ]
                    bad_ages: list[str] = []
                    for av in age_vals:
                        if allow_topcode and av.strip() == ">89":
                            continue
                        nums = [float(tok) for tok in _AGE_NUM_TOKEN_RE.findall(av)]
                        if any(val > 89.0 for val in nums):
                            bad_ages.append(av.strip())
                    if bad_ages:
                        over_89_leaks.append(f"{rname}.{cname}({','.join(bad_ages[:3])})")

            # 2b. Flag any native DATE, TIME, or TIMESTAMP columns unless explicitly approved in policy (R-8)
            for cname, ctype in col_map.items():
                if "DATE" in ctype or "TIMESTAMP" in ctype or ctype == "TIME" or ctype.startswith("TIME "):
                    allowed = r_rules.get(cname, {}).get("action") in {
                        "keep_verified_relative",
                        "keep_verified_non_identifying",
                    }
                    if not allowed:
                        pattern_leaks.append(f"temporal_type:{rname}.{cname}({ctype})")

            # 2c. Flag unreviewed potentially sensitive column names (R-8: fail-closed unless classified in policy)
            if rname != "sources":
                for cname in col_map:
                    if _SENSITIVE_COL_NAME_RE.search(cname) and cname not in r_rules:
                        pattern_leaks.append(f"unreviewed_col:{rname}.{cname}")

            # 3. Scan string columns for leaked dates, MACs, emails, home paths, and unmapped oreilly25 codes
            n_rows = int(rmeta.get("rows", 0))
            str_cols = [c for c, t in col_map.items() if "VARCHAR" in t and c not in {"sha256", "signal_sha256"}]
            if n_rows > 500_000:
                # FK columns on high-row child tables are subset-verified against parent tables (which are scanned in full)
                fk_cols = {c for fk in rmeta.get("foreign_keys", []) for c in fk.get("columns", [])}
                str_cols = [c for c in str_cols if c not in fk_cols - ({"trial"} if dataset == "oreilly25" else set())]
            for cname in str_cols:
                vals = [
                    str(r[0])
                    for r in con.sql(
                        f"SELECT DISTINCT {ihds.sql_identifier(cname)} FROM read_parquet({ihds.sql_literal(pq_path)}) "
                        f"WHERE {ihds.sql_identifier(cname)} IS NOT NULL"
                    ).fetchall()
                ]
                for v in vals:
                    is_oslo_trial = dataset == "oslo_standstill26" and cname == "trial" and bool(_OSLO_TRIAL_ID_RE.match(v))
                    if not is_oslo_trial and _DATE_RE.search(v):
                        pattern_leaks.append(f"date:{rname}.{cname}={v[:40]}")
                        break
                    if _MAC_RE.search(v) or _UNSEP_MAC_RE.search(v):
                        pattern_leaks.append(f"mac:{rname}.{cname}={v[:40]}")
                        break
                    if _EMAIL_RE.search(v):
                        pattern_leaks.append(f"email:{rname}.{cname}={v[:40]}")
                        break
                    if _HOME_PATH_RE.search(v):
                        pattern_leaks.append(f"home_path:{rname}.{cname}={v[:40]}")
                        break
                    if dataset == "oreilly25":
                        if cname == "subject" and _is_short_uppercase_code(v):
                            pattern_leaks.append(f"oreilly25_code:{rname}.{cname}={v[:40]}")
                            break
                        if cname in {"trial", "file"} and _OREILLY_UNMAPPED_PREFIX_RE.search(v):
                            pattern_leaks.append(f"oreilly25_code:{rname}.{cname}={v[:40]}")
                            break
                    if any(rx.search(v) for rx in forbidden_res):
                        pattern_leaks.append(f"forbidden_token:{rname}.{cname}={v[:40]}")
                        break

        checks.append(ihds.Check("privacy scan: 0 dropped columns remain", "0", "0" if not dropped_leaks else ", ".join(dropped_leaks), not dropped_leaks))
        checks.append(ihds.Check("privacy scan: 0 fractional ages on coarsened columns", "0", "0" if not frac_age_leaks else ", ".join(frac_age_leaks), not frac_age_leaks))
        checks.append(ihds.Check("privacy scan: 0 numeric ages > 89", "0", "0" if not over_89_leaks else ", ".join(over_89_leaks), not over_89_leaks))
        checks.append(ihds.Check("privacy scan: 0 PII/date/MAC/code patterns in Parquet tables", "0", "0" if not pattern_leaks else ", ".join(pattern_leaks[:5]), not pattern_leaks))

        # 4. Scan metadata.json prose & README.md
        prose_leaks: list[str] = []

        def _check_prose(text: str, path: str, *, allow_version_date: bool = False) -> None:
            if _MAC_RE.search(text):
                prose_leaks.append(f"mac:{path}")
            if _EMAIL_RE.search(text):
                prose_leaks.append(f"email:{path}")
            if _HOME_PATH_RE.search(text):
                prose_leaks.append(f"home_path:{path}")
            if _ISO_SESSION_TS_RE.search(text) or _JENSENIUS_TS_FILENAME_RE.search(text):
                prose_leaks.append(f"session_ts:{path}")
            date_target = _DRYAD_VERSION_ARCHIVE_RE.sub("", _README_VERSION_DATE_RE.sub("", text)) if allow_version_date else text
            if not (allow_version_date and path.endswith(".version")) and _DATE_RE.search(date_target):
                prose_leaks.append(f"date:{path}")
            if dataset == "jensenius26" and _CLOCK_HMS_RE.search(text):
                prose_leaks.append(f"clock_hms:{path}")
            if dataset == "oreilly25":
                if _OREILLY_UNMAPPED_PREFIX_RE.search(text):
                    prose_leaks.append(f"oreilly25_code:{path}")
                else:
                    m_sm = _OREILLY_SUBJECT_MENTION_RE.search(text)
                    if m_sm is not None and _is_short_uppercase_code(m_sm.group(1)):
                        prose_leaks.append(f"oreilly25_code:{path}")
            if any(rx.search(text) for rx in forbidden_res):
                prose_leaks.append(f"forbidden_token:{path}")

        def _walk_meta(obj: object, path: str) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(k, str):
                        _check_prose(k, f"{path}.<key:{k}>", allow_version_date=True)
                    if k in _META_DATE_SAFE_KEYS:
                        continue
                    _walk_meta(v, f"{path}.{k}")
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    _walk_meta(v, f"{path}[{i}]")
            elif isinstance(obj, str):
                _check_prose(obj, path, allow_version_date=True)

        _walk_meta(doc, "metadata")
        readme_path = export_dir / "README.md"
        if readme_path.is_file():
            rtxt = readme_path.read_text(encoding="utf-8")
            _check_prose(rtxt, "README.md", allow_version_date=True)

        checks.append(
            ihds.Check(
                "privacy scan: 0 leaked timestamps/MACs/codes in metadata.json & README.md",
                "0",
                "0" if not prose_leaks else ", ".join(prose_leaks[:5]),
                not prose_leaks,
            )
        )
        return checks
    finally:
        con.close()


def scan_harmonized_release(harmonized_dir: Path) -> list[ihds.Check]:
    """Run privacy checks across harmonized metadata/summary Parquet tables, metadata.json, and README.md (R-8)."""
    hdir = Path(harmonized_dir)
    doc = json.loads((hdir / "metadata.json").read_text(encoding="utf-8"))
    resources: Mapping[str, Mapping[str, object]] = doc.get("resources") or {}
    checks: list[ihds.Check] = []
    con = duckdb.connect()
    try:
        over_89_leaks: list[str] = []
        pattern_leaks: list[str] = []
        for rname in ("subjects", "records", "features"):
            rmeta = resources.get(rname)
            if not isinstance(rmeta, Mapping) or not rmeta.get("path"):
                continue
            pq_path = hdir / str(rmeta["path"])
            if not pq_path.is_file():
                continue
            desc = con.sql(f"DESCRIBE SELECT * FROM read_parquet({ihds.sql_literal(pq_path)})").fetchall()
            col_map = {str(r[0]): str(r[1]).upper() for r in desc}
            for cname, ctype in col_map.items():
                if _AGE_COL_RE.search(cname) and any(t in ctype for t in ("DOUBLE", "FLOAT", "BIGINT", "INT", "DECIMAL")):
                    n_over = con.sql(
                        f"SELECT count(*) FROM read_parquet({ihds.sql_literal(pq_path)}) "
                        f"WHERE {ihds.sql_identifier(cname)} > 89"
                    ).fetchall()[0][0]
                    if n_over > 0:
                        over_89_leaks.append(f"{rname}.{cname}({n_over})")
                if "DATE" in ctype or "TIMESTAMP" in ctype or ctype == "TIME" or ctype.startswith("TIME "):
                    pattern_leaks.append(f"temporal_type:{rname}.{cname}({ctype})")
                if "VARCHAR" in ctype and cname not in {"sha256", "signal_sha256"}:
                    vals = [
                        str(r[0])
                        for r in con.sql(
                            f"SELECT DISTINCT {ihds.sql_identifier(cname)} FROM read_parquet({ihds.sql_literal(pq_path)}) "
                            f"WHERE {ihds.sql_identifier(cname)} IS NOT NULL"
                        ).fetchall()
                    ]
                    for v in vals:
                        if _DATE_RE.search(v):
                            pattern_leaks.append(f"date:{rname}.{cname}={v[:40]}")
                            break
                        if _MAC_RE.search(v) or _UNSEP_MAC_RE.search(v):
                            pattern_leaks.append(f"mac:{rname}.{cname}={v[:40]}")
                            break
                        if _EMAIL_RE.search(v):
                            pattern_leaks.append(f"email:{rname}.{cname}={v[:40]}")
                            break
                        if _HOME_PATH_RE.search(v):
                            pattern_leaks.append(f"home_path:{rname}.{cname}={v[:40]}")
                            break
        checks.append(
            ihds.Check("harmonized privacy scan: 0 numeric ages > 89", "0", "0" if not over_89_leaks else ", ".join(over_89_leaks), not over_89_leaks)
        )
        checks.append(
            ihds.Check("harmonized privacy scan: 0 PII/date/MAC/path patterns", "0", "0" if not pattern_leaks else ", ".join(pattern_leaks[:5]), not pattern_leaks)
        )
    finally:
        con.close()
    return checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export local Option-A public packages for ihds_balance datasets.")
    parser.add_argument("--only", help="Comma-separated dataset IDs to export")
    parser.add_argument("--all", action="store_true", help="Export all 26 included datasets")
    parser.add_argument("--in", dest="in_dir", type=Path, default=None, help="Integrated root (default: data/integrated)")
    parser.add_argument("--out", type=Path, default=None, help="Output root (default: data/public_exports)")
    parser.add_argument("--copy", action="store_true", help="Copy unchanged Parquet files instead of hardlinking")
    args = parser.parse_args(argv)

    root = ihds.repo_root()
    cat = json.loads((root / "catalog" / "datasets.json").read_text(encoding="utf-8"))
    included = [str(d["id"]) for d in cat["datasets"] if d["status"] == "included"]
    if args.only:
        targets = [s.strip() for s in args.only.split(",") if s.strip()]
    elif args.all:
        targets = included
    else:
        parser.error("Specify --only <ids> or --all")
        return 2

    ok = 0
    failed = 0
    for ds in targets:
        try:
            dst, checks = export_dataset_public(
                ds,
                integrated_root=args.in_dir,
                out_root=args.out,
                link_unchanged=not args.copy,
            )
            print(f"[OK]   {ds}: exported -> {dst} ({len(checks)} validation+privacy checks passed)", flush=True)
            ok += 1
        except Exception as exc:
            print(f"[FAIL] {ds}: {exc}", file=sys.stderr, flush=True)
            failed += 1
    print(f"Summary: selected={len(targets)}, exported={ok}, failed={failed}", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
