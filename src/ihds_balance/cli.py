"""Catalog-driven CLI for building, verifying, exporting, and publishing ihds_balance releases.

Usage:
    # Build & verify local integrated / harmonized releases (backward-compatible default mode)
    uv run python -m ihds_balance.cli --verify-only
    uv run python -m ihds_balance.cli --verify-only --verify-sources --require-clean-git
    uv run python -m ihds_balance.cli --only santos16,lions16 --out /tmp/ihds_scratch --write

    # Option-A public export + Option-2 Zenodo/InvenioRDM publishing workflows
    uv run python -m ihds_balance.cli export-public --only santos16,oreilly25
    uv run python -m ihds_balance.cli sync-zenodo --env sandbox --only santos16,oreilly25 --harmonized --dry-run
    uv run python -m ihds_balance.cli publish-zenodo --env sandbox --only santos16 --yes-publish
    uv run python -m ihds_balance.cli publish-index --env sandbox --yes-publish
    uv run python -m ihds_balance.cli audit-zenodo --env sandbox --all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb

from ihds_balance import integration as ihds
from ihds_balance import public_export
from ihds_balance import zenodo_publish as zp

_SUBCOMMANDS = frozenset(
    {
        "export-public",
        "sync-zenodo",
        "publish-zenodo",
        "publish-index",
        "backfill-ispartof",
        "attach-community",
        "audit-zenodo",
    }
)


def _included_datasets(root: Path) -> list[dict[str, object]]:
    cat = json.loads((root / "catalog" / "datasets.json").read_text(encoding="utf-8"))
    return [d for d in cat["datasets"] if d.get("status") == "included"]


def _parse_dataset_selection(
    only: str | None,
    select_all: bool,
    by_id: dict[str, dict[str, object]],
    *,
    allow_empty: bool = False,
) -> tuple[list[str], str | None]:
    if only is not None and select_all:
        return [], "Error: --only and --all are mutually exclusive."
    if only is not None:
        selected = [s.strip() for s in only.split(",") if s.strip()]
        if not selected:
            return [], "Error: --only must specify at least one dataset ID."
        if len(selected) != len(set(selected)):
            dups = sorted({s for s in selected if selected.count(s) > 1})
            return [], f"Error: duplicate dataset IDs in --only: {dups}"
        unknown = [s for s in selected if s not in by_id]
        if unknown:
            return [], f"Error: unknown dataset IDs: {unknown}"
        return selected, None
    if select_all:
        return list(by_id.keys()), None
    if allow_empty:
        return [], None
    return [], "Error: specify --only <ids> or --all."


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_source_inventory(
    ds: str,
    rdir: Path,
    cat_entry: dict[str, object],
    datasets_root: Path,
) -> list[str]:
    """Resolve and verify every sources.parquet row against local source files."""
    errors: list[str] = []
    meta = json.loads((rdir / "metadata.json").read_text(encoding="utf-8"))
    src_root_kind = meta.get("source_root_kind")
    if ds == "fukuchi26" and src_root_kind == "ppds_cache":
        src_base = Path.home() / ".cache" / "ppds" / "24544934"
    else:
        local_dir = str(cat_entry.get("local_source_dir") or "")
        src_base = datasets_root / local_dir
    if not src_base.is_dir():
        return [f"source base directory missing: {src_base}"]
    con = duckdb.connect()
    rows = con.sql(f"SELECT file, bytes, sha256 FROM read_parquet({ihds.sql_literal(rdir / 'sources.parquet')})").fetchall()
    con.close()
    for rel, expected_bytes, expected_sha in rows:
        rel_str = str(rel)
        if ".." in Path(rel_str).parts:
            errors.append(f"disallowed '..' in source path: {rel_str}")
            continue
        p = src_base / rel_str
        if not p.is_file():
            errors.append(f"missing source file: {p}")
            continue
        if p.stat().st_size != int(expected_bytes):
            errors.append(f"size mismatch for {rel_str}: expected {expected_bytes}, got {p.stat().st_size}")
            continue
        actual_sha = _sha256(p)
        if actual_sha.lower() != str(expected_sha).lower():
            errors.append(f"SHA-256 mismatch for {rel_str}")
    return errors


# ---------------------------------------------------------------------------
# Subcommand handlers: export-public, sync-zenodo, publish-zenodo, publish-index, audit-zenodo
# ---------------------------------------------------------------------------


def _cmd_export_public(argv: list[str], root: Path) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ihds_balance.cli export-public",
        description="Apply Option-A privacy policy and export Zenodo-ready flat public dataset packages.",
    )
    parser.add_argument("--only", type=str, default=None, help="Comma-separated dataset IDs")
    parser.add_argument("--all", action="store_true", help="Export all 26 included datasets")
    parser.add_argument("--integrated-root", type=Path, default=None, help="Source data/integrated directory")
    parser.add_argument("--out", type=Path, default=None, help="Destination data/public_exports directory")
    parser.add_argument("--policy", type=Path, default=None, help="Path to public_privacy_policy.json")
    parser.add_argument("--no-link", action="store_true", help="Copy unchanged Parquet files instead of hardlinking")
    args = parser.parse_args(argv)

    included = _included_datasets(root)
    by_id = {str(d["id"]): d for d in included}
    selected, err = _parse_dataset_selection(args.only, args.all, by_id)
    if err:
        print(err, file=sys.stderr)
        return 2

    failures = 0
    for ds in selected:
        try:
            dst, checks = public_export.export_dataset_public(
                ds,
                integrated_root=args.integrated_root,
                out_root=args.out,
                policy_path=args.policy,
                link_unchanged=not args.no_link,
            )
            print(f"[OK]   {ds} -> {dst} ({len(checks)} checks)")
        except Exception as exc:
            print(f"[FAIL] {ds}: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


def _cmd_sync_zenodo(argv: list[str], root: Path) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ihds_balance.cli sync-zenodo",
        description="Idempotently sync validated public exports and/or harmonized release to Zenodo drafts.",
    )
    parser.add_argument("--env", choices=zp.VALID_ENVS, required=True, help="Target Zenodo environment")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated dataset IDs")
    parser.add_argument("--all", action="store_true", help="Sync all 26 included datasets")
    parser.add_argument("--harmonized", action="store_true", help="Sync the harmonized release record")
    parser.add_argument("--public-exports", type=Path, default=None, help="Override data/public_exports root")
    parser.add_argument("--harmonized-dir", type=Path, default=None, help="Override data/harmonized directory")
    parser.add_argument("--config", type=Path, default=None, help="Override catalog/zenodo_config.json")
    parser.add_argument("--state", type=Path, default=None, help="Override catalog/zenodo_releases.json")
    parser.add_argument("--version", type=str, default=None, help="Explicit version string for new records/versions")
    parser.add_argument("--dry-run", action="store_true", help="Validate bundles & build payloads without HTTP calls")
    parser.add_argument(
        "--allow-partial-pilot",
        action="store_true",
        help="Allow harmonized metadata to link upstream DOIs for constituents not yet published in target env",
    )
    args = parser.parse_args(argv)

    included = _included_datasets(root)
    by_id = {str(d["id"]): d for d in included}
    selected, err = _parse_dataset_selection(args.only, args.all, by_id, allow_empty=args.harmonized)
    if err:
        print(err, file=sys.stderr)
        return 2
    if not selected and not args.harmonized:
        print("Error: specify --only <ids>, --all, and/or --harmonized.", file=sys.stderr)
        return 2

    config = zp.load_zenodo_config(args.config)
    state_path = args.state if args.state is not None else root / zp.DEFAULT_STATE_REL
    state = zp.load_zenodo_state(state_path, community_slug=str(config.get("community_slug", "ihds-balance")))

    client: zp.InvenioRDMClient | None = None
    if not args.dry_run:
        token = zp.resolve_token(args.env, config, required=True)
        client = zp.InvenioRDMClient(
            base_url=str(config["environments"][args.env]["base_url"]),
            token=token,
            user_agent=str(config.get("user_agent", "ihds_balance/0.2.0")),
        )

    failures = 0
    for ds in selected:
        try:
            _, manifest, files = zp.collect_dataset_bundle(ds, public_exports_root=args.public_exports)
            payload = zp.build_dataset_record_payload(
                ds,
                by_id[ds],
                manifest,
                config,
                state[args.env],
                env=args.env,
                version=args.version or "1.0.0",
            )
            res = zp.sync_record(
                env=args.env,
                kind="dataset",
                target=ds,
                local_files=files,
                manifest_doc=manifest,
                record_payload=payload,
                config=config,
                state=state,
                state_path=state_path,
                client=client,
                dry_run=args.dry_run,
                explicit_version=args.version,
            )
            print(
                f"[OK]   {args.env}:dataset:{ds} action={res.action} version={res.version} "
                f"draft={res.draft_id} uploaded={len(res.uploaded_files)} imported={len(res.imported_files)} "
                f"skipped={len(res.skipped_files)} doi={res.version_doi}"
            )
            for w in res.warnings:
                print(f"       [WARN] {w}")
        except Exception as exc:
            print(f"[FAIL] {args.env}:dataset:{ds}: {exc}", file=sys.stderr)
            failures += 1

    if args.harmonized:
        try:
            hdir = args.harmonized_dir if args.harmonized_dir is not None else root / "data" / "harmonized"
            manifest_raw = json.loads((hdir / "metadata.json").read_text(encoding="utf-8"))
            if args.env == "prod":
                zp.verify_harmonized_constituent_digests(
                    manifest_raw,
                    state[args.env],
                    public_exports_root=args.public_exports,
                    harmonized_dir=hdir,
                )
            payload, derived_rows, warns = zp.build_harmonized_record_payload(
                manifest_raw,
                by_id,
                config,
                state[args.env],
                env=args.env,
                version=args.version or "1.0.0",
                allow_partial_pilot=args.allow_partial_pilot or (args.env == "sandbox"),
            )
            _, manifest, files = zp.collect_harmonized_bundle(
                harmonized_dir=hdir,
                derived_rows=derived_rows,
                ensure_readme=not args.dry_run and ("input_lineage" in manifest_raw),
                env=args.env,
            )
            res = zp.sync_record(
                env=args.env,
                kind="harmonized",
                target="harmonized",
                local_files=files,
                manifest_doc=manifest,
                record_payload=payload,
                config=config,
                state=state,
                state_path=state_path,
                client=client,
                dry_run=args.dry_run,
                explicit_version=args.version,
                warnings=warns,
            )
            print(
                f"[OK]   {args.env}:harmonized action={res.action} version={res.version} "
                f"draft={res.draft_id} uploaded={len(res.uploaded_files)} imported={len(res.imported_files)} "
                f"skipped={len(res.skipped_files)} doi={res.version_doi}"
            )
            for w in res.warnings:
                print(f"       [WARN] {w}")
        except Exception as exc:
            print(f"[FAIL] {args.env}:harmonized: {exc}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


def _cmd_publish_zenodo(argv: list[str], root: Path) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ihds_balance.cli publish-zenodo",
        description="Publish verified Zenodo drafts and attach them to the configured community.",
    )
    parser.add_argument("--env", choices=zp.VALID_ENVS, required=True, help="Target Zenodo environment")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated dataset IDs")
    parser.add_argument("--all", action="store_true", help="Publish all datasets currently in draft state")
    parser.add_argument("--harmonized", action="store_true", help="Publish the harmonized draft record")
    parser.add_argument("--config", type=Path, default=None, help="Override catalog/zenodo_config.json")
    parser.add_argument("--state", type=Path, default=None, help="Override catalog/zenodo_releases.json")
    parser.add_argument("--yes-publish", action="store_true", help="Required confirmation flag to mint/publish DOIs")
    parser.add_argument("--skip-community", action="store_true", help="Publish without community submission")
    args = parser.parse_args(argv)

    config = zp.load_zenodo_config(args.config)
    state_path = args.state if args.state is not None else root / zp.DEFAULT_STATE_REL
    state = zp.load_zenodo_state(state_path, community_slug=str(config.get("community_slug", "ihds-balance")))

    included = _included_datasets(root)
    by_id = {str(d["id"]): d for d in included}
    if args.all and args.only is not None:
        print("Specify either --all or --only, not both.", file=sys.stderr)
        return 2
    if args.all and args.only is None:
        selected = [
            ds
            for ds in by_id
            if isinstance(state[args.env]["datasets"].get(ds), dict)
            and state[args.env]["datasets"][ds].get("status") == "draft"
        ]
    else:
        selected, err = _parse_dataset_selection(args.only, args.all, by_id, allow_empty=args.harmonized)
        if err:
            print(err, file=sys.stderr)
            return 2

    if not selected and not args.harmonized:
        print("No draft records selected for publication.", file=sys.stderr)
        return 2

    token = zp.resolve_token(args.env, config, required=True)
    client = zp.InvenioRDMClient(
        base_url=str(config["environments"][args.env]["base_url"]),
        token=token,
        user_agent=str(config.get("user_agent", "ihds_balance/0.2.0")),
    )

    failures = 0
    for ds in selected:
        try:
            res = zp.publish_record(
                env=args.env,
                kind="dataset",
                target=ds,
                config=config,
                state=state,
                state_path=state_path,
                client=client,
                yes_publish=args.yes_publish,
                skip_community=args.skip_community,
            )
            print(
                f"[PUB]  {args.env}:dataset:{ds} record={res.record_id} version_doi={res.version_doi} "
                f"concept_doi={res.concept_doi} community={res.community_review_status}"
            )
            for w in res.warnings:
                print(f"       [WARN] {w}")
        except Exception as exc:
            print(f"[FAIL] {args.env}:dataset:{ds}: {exc}", file=sys.stderr)
            failures += 1

    if args.harmonized:
        try:
            res = zp.publish_record(
                env=args.env,
                kind="harmonized",
                target="harmonized",
                config=config,
                state=state,
                state_path=state_path,
                client=client,
                yes_publish=args.yes_publish,
                skip_community=args.skip_community,
            )
            print(
                f"[PUB]  {args.env}:harmonized record={res.record_id} version_doi={res.version_doi} "
                f"concept_doi={res.concept_doi} community={res.community_review_status}"
            )
            for w in res.warnings:
                print(f"       [WARN] {w}")
        except Exception as exc:
            print(f"[FAIL] {args.env}:harmonized: {exc}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


def _cmd_publish_index(argv: list[str], root: Path) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ihds_balance.cli publish-index",
        description="Build, sync, and optionally publish the lightweight Catalog/Index Zenodo record.",
    )
    parser.add_argument("--env", choices=zp.VALID_ENVS, required=True, help="Target Zenodo environment")
    parser.add_argument("--out", type=Path, default=None, help="Staging directory for index files")
    parser.add_argument("--config", type=Path, default=None, help="Override catalog/zenodo_config.json")
    parser.add_argument("--state", type=Path, default=None, help="Override catalog/zenodo_releases.json")
    parser.add_argument("--version", type=str, default=None, help="Explicit version string")
    parser.add_argument("--dry-run", action="store_true", help="Build index bundle locally without HTTP calls")
    parser.add_argument("--yes-publish", action="store_true", help="Publish the synced index draft")
    parser.add_argument("--skip-community", action="store_true", help="Publish without community submission")
    args = parser.parse_args(argv)

    config = zp.load_zenodo_config(args.config)
    state_path = args.state if args.state is not None else root / zp.DEFAULT_STATE_REL
    state = zp.load_zenodo_state(state_path, community_slug=str(config.get("community_slug", "ihds-balance")))

    try:
        import tempfile as _tempfile

        default_stage = root / "data" / "public_exports" / f"_index_{args.env}"
        target_stage = args.out if args.out is not None else default_stage
        preserve_existing = args.dry_run and target_stage.exists() and any(target_stage.iterdir())
        if preserve_existing:
            with _tempfile.TemporaryDirectory(prefix="ihds_index_dryrun_") as _tmp_idx:
                stage_dir, index_doc, files = zp.build_index_bundle(
                    args.env,
                    state,
                    out_dir=Path(_tmp_idx) / "index",
                    repo_root=root,
                )
                payload = zp.build_index_record_payload(
                    config,
                    state[args.env],
                    env=args.env,
                    version=args.version or "1.0.0",
                )
                sync_res = zp.sync_record(
                    env=args.env,
                    kind="index",
                    target="index",
                    local_files=files,
                    manifest_doc=None,
                    record_payload=payload,
                    config=config,
                    state=state,
                    state_path=state_path,
                    client=None,
                    dry_run=True,
                    explicit_version=args.version,
                )
                print(
                    f"[OK]   {args.env}:index staged={stage_dir} datasets={index_doc['dataset_count']} "
                    f"action={sync_res.action} version={sync_res.version} draft={sync_res.draft_id}"
                )
                return 0

        stage_dir, index_doc, files = zp.build_index_bundle(args.env, state, out_dir=args.out, repo_root=root)
        payload = zp.build_index_record_payload(
            config,
            state[args.env],
            env=args.env,
            version=args.version or "1.0.0",
        )

        client: zp.InvenioRDMClient | None = None
        if not args.dry_run:
            token = zp.resolve_token(args.env, config, required=True)
            client = zp.InvenioRDMClient(
                base_url=str(config["environments"][args.env]["base_url"]),
                token=token,
                user_agent=str(config.get("user_agent", "ihds_balance/0.2.0")),
            )

        sync_res = zp.sync_record(
            env=args.env,
            kind="index",
            target="index",
            local_files=files,
            manifest_doc=None,
            record_payload=payload,
            config=config,
            state=state,
            state_path=state_path,
            client=client,
            dry_run=args.dry_run,
            explicit_version=args.version,
        )
        print(
            f"[OK]   {args.env}:index staged={stage_dir} datasets={index_doc['dataset_count']} "
            f"action={sync_res.action} version={sync_res.version} draft={sync_res.draft_id}"
        )

        if args.dry_run or not args.yes_publish or sync_res.action == "noop":
            return 0

        assert client is not None
        pub_res = zp.publish_record(
            env=args.env,
            kind="index",
            target="index",
            config=config,
            state=state,
            state_path=state_path,
            client=client,
            yes_publish=True,
            skip_community=args.skip_community,
        )
        print(
            f"[PUB]  {args.env}:index record={pub_res.record_id} version_doi={pub_res.version_doi} "
            f"concept_doi={pub_res.concept_doi} community={pub_res.community_review_status}"
        )
        for w in pub_res.warnings:
            print(f"       [WARN] {w}")
        return 0
    except (zp.ZenodoError, OSError) as exc:
        print(f"[FAIL] {args.env}:index: {exc}", file=sys.stderr)
        return 1


def _cmd_backfill_ispartof(argv: list[str], root: Path) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ihds_balance.cli backfill-ispartof",
        description="Surgically backfill IsPartOf -> Index concept DOI on published records (relation-only, zero new versions).",
    )
    parser.add_argument("--env", choices=zp.VALID_ENVS, required=True, help="Target Zenodo environment")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated dataset IDs")
    parser.add_argument("--all", action="store_true", help="Backfill all published datasets + harmonized")
    parser.add_argument("--harmonized", action="store_true", help="Backfill the published harmonized record")
    parser.add_argument("--config", type=Path, default=None, help="Override catalog/zenodo_config.json")
    parser.add_argument("--state", type=Path, default=None, help="Override catalog/zenodo_releases.json")
    parser.add_argument("--yes-publish", action="store_true", help="Required confirmation flag")
    parser.add_argument("--sync-creators", action="store_true", help="Also sync creators list from zenodo_config.json in-place")
    args = parser.parse_args(argv)

    config = zp.load_zenodo_config(args.config)
    state_path = args.state if args.state is not None else root / zp.DEFAULT_STATE_REL
    state = zp.load_zenodo_state(state_path, community_slug=str(config.get("community_slug", "ihds-balance")))
    env_state = state[args.env]

    index_entry = env_state.get("index")
    if not isinstance(index_entry, dict) or index_entry.get("status") != "published" or not index_entry.get("concept_doi"):
        print(f"Error: published Index with concept_doi is required in env={args.env!r} before backfill.", file=sys.stderr)
        return 2
    index_concept_doi = str(index_entry["concept_doi"])

    included = _included_datasets(root)
    by_id = {str(d["id"]): d for d in included}
    if args.all and args.only is not None:
        print("Specify either --all or --only, not both.", file=sys.stderr)
        return 2
    if args.all and args.only is None:
        selected_ds = [
            ds for ds in sorted(by_id)
            if isinstance(env_state["datasets"].get(ds), dict)
            and env_state["datasets"][ds].get("status") == "published"
        ]
        do_harm = isinstance(env_state.get("harmonized"), dict) and env_state["harmonized"].get("status") == "published"
    else:
        selected_ds, err = _parse_dataset_selection(args.only, False, by_id, allow_empty=args.harmonized)
        if err:
            print(err, file=sys.stderr)
            return 2
        do_harm = args.harmonized

    if not selected_ds and not do_harm:
        print("No published records selected for backfill.", file=sys.stderr)
        return 2

    token = zp.resolve_token(args.env, config, required=True)
    client = zp.InvenioRDMClient(
        base_url=str(config["environments"][args.env]["base_url"]),
        token=token,
        user_agent=str(config.get("user_agent", "ihds_balance/0.2.0")),
    )

    failures = 0
    for ds in selected_ds:
        try:
            res = zp.backfill_ispartof(
                env=args.env,
                kind="dataset",
                target=ds,
                index_concept_doi=index_concept_doi,
                config=config,
                state=state,
                state_path=state_path,
                client=client,
                yes_publish=args.yes_publish,
                sync_creators=args.sync_creators,
            )
            print(f"[OK]   {args.env}:dataset:{ds} action={res['action']} record={res['record_id']} doi={res['version_doi']}")
        except Exception as exc:
            print(f"[FAIL] {args.env}:dataset:{ds}: {exc}", file=sys.stderr)
            failures += 1

    if do_harm:
        try:
            res = zp.backfill_ispartof(
                env=args.env,
                kind="harmonized",
                target="harmonized",
                index_concept_doi=index_concept_doi,
                config=config,
                state=state,
                state_path=state_path,
                client=client,
                yes_publish=args.yes_publish,
                sync_creators=args.sync_creators,
            )
            print(f"[OK]   {args.env}:harmonized action={res['action']} record={res['record_id']} doi={res['version_doi']}")
        except Exception as exc:
            print(f"[FAIL] {args.env}:harmonized: {exc}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


def _cmd_attach_community(argv: list[str], root: Path) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ihds_balance.cli attach-community",
        description="Idempotently attach already-published records to the configured Zenodo Community and verify membership.",
    )
    parser.add_argument("--env", choices=zp.VALID_ENVS, required=True, help="Target Zenodo environment")
    parser.add_argument("--all", action="store_true", help="Attach all published records in target env")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated dataset IDs")
    parser.add_argument("--config", type=Path, default=None, help="Override catalog/zenodo_config.json")
    parser.add_argument("--state", type=Path, default=None, help="Override catalog/zenodo_releases.json")
    args = parser.parse_args(argv)

    config = zp.load_zenodo_config(args.config)
    state_path = args.state if args.state is not None else root / zp.DEFAULT_STATE_REL
    state = zp.load_zenodo_state(state_path, community_slug=str(config.get("community_slug", "ihds-balance")))
    env_state = state[args.env]

    if args.all and args.only is not None:
        print("Specify either --all or --only, not both.", file=sys.stderr)
        return 2

    targets: list[tuple[str, str, dict[str, object]]] = []
    if args.all:
        for ds in sorted(env_state["datasets"]):
            e = env_state["datasets"][ds]
            if isinstance(e, dict) and e.get("status") == "published":
                targets.append(("dataset", ds, e))
        for k in ("harmonized", "index"):
            e = env_state.get(k)
            if isinstance(e, dict) and e.get("status") == "published":
                targets.append((k, k, e))
    elif args.only:
        unknown_ids: list[str] = []
        not_published: list[str] = []
        for ds in [s.strip() for s in args.only.split(",") if s.strip()]:
            if ds in ("harmonized", "index"):
                e = env_state.get(ds)
                if isinstance(e, dict) and e.get("status") == "published":
                    targets.append((ds, ds, e))
                else:
                    not_published.append(ds)
                continue
            if ds not in env_state["datasets"]:
                unknown_ids.append(ds)
                continue
            e = env_state["datasets"][ds]
            if isinstance(e, dict) and e.get("status") == "published":
                targets.append(("dataset", ds, e))
            else:
                not_published.append(ds)
        if unknown_ids:
            print(f"Unknown dataset ID(s) in --only: {', '.join(unknown_ids)}", file=sys.stderr)
            return 2
        if not_published:
            print(f"Record(s) not in published state: {', '.join(not_published)}", file=sys.stderr)
            return 2
    if not targets:
        print("No published records selected.", file=sys.stderr)
        return 2

    token = zp.resolve_token(args.env, config, required=True)
    client = zp.InvenioRDMClient(
        base_url=str(config["environments"][args.env]["base_url"]),
        token=token,
        user_agent=str(config.get("user_agent", "ihds_balance/0.2.0")),
    )
    failures = 0
    for kind, target, entry in targets:
        rec_id = str(entry["record_id"])
        try:
            attached, status, warns = zp.attach_record_to_community(
                env=args.env,
                record_id=rec_id,
                config=config,
                state=state,
                state_path=state_path,
                client=client,
            )
            entry["community_attached"] = attached
            entry["community_review_status"] = status
            zp.save_zenodo_state(state, state_path)
            tag = "[OK]  " if attached else "[FAIL]"
            print(f"{tag} {args.env}:{kind}:{target} record={rec_id} attached={attached} status={status}")
            for w in warns:
                print(f"       [WARN] {w}")
            if not attached:
                failures += 1
        except zp.ZenodoError as exc:
            print(f"[FAIL] {args.env}:{kind}:{target} record={rec_id}: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


def _cmd_audit_zenodo(argv: list[str], root: Path) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ihds_balance.cli audit-zenodo",
        description="Read-only anonymous verification of published Zenodo records, metadata, relations, community, and HTTP range reads.",
    )
    parser.add_argument("--env", choices=zp.VALID_ENVS, required=True, help="Target Zenodo environment")
    parser.add_argument("--only", type=str, default=None, help="Comma-separated dataset IDs")
    parser.add_argument("--all", action="store_true", help="Audit all published records (requires all 28 in prod)")
    parser.add_argument("--harmonized", action="store_true", help="Audit the published harmonized record")
    parser.add_argument("--index", action="store_true", help="Audit the published catalog/index record")
    parser.add_argument("--config", type=Path, default=None, help="Override catalog/zenodo_config.json")
    parser.add_argument("--state", type=Path, default=None, help="Override catalog/zenodo_releases.json")
    parser.add_argument("--skip-range-reads", action="store_true", help="Check metadata/MD5 only without DuckDB/Polars range reads")
    parser.add_argument("--require-ispartof", action="store_true", help="Require IsPartOf -> Index concept DOI on datasets & harmonized")
    parser.add_argument("--require-community", action="store_true", help="Require membership in configured community")
    args = parser.parse_args(argv)

    config = zp.load_zenodo_config(args.config)
    state_path = args.state if args.state is not None else root / zp.DEFAULT_STATE_REL
    state = zp.load_zenodo_state(state_path, community_slug=str(config.get("community_slug", "ihds-balance")))
    env_state = state[args.env]
    included = _included_datasets(root)
    by_id = {str(d["id"]): d for d in included}
    spdx_map = config.get("spdx_to_zenodo_license", {})

    if args.all and args.only is not None:
        print("Specify either --all or --only, not both.", file=sys.stderr)
        return 2

    targets: list[tuple[str, str, dict[str, object]]] = []
    missing_expected: list[str] = []
    if args.all:
        if args.env == "prod":
            for ds_id in sorted(by_id):
                entry = env_state["datasets"].get(ds_id)
                if isinstance(entry, dict) and entry.get("status") == "published":
                    targets.append(("dataset", ds_id, entry))
                else:
                    missing_expected.append(f"dataset:{ds_id}")
            for k in ("harmonized", "index"):
                entry = env_state.get(k)
                if isinstance(entry, dict) and entry.get("status") == "published":
                    targets.append((k, k, entry))
                else:
                    missing_expected.append(k)
        else:
            for ds_id in sorted(env_state["datasets"]):
                entry = env_state["datasets"][ds_id]
                if isinstance(entry, dict) and entry.get("status") == "published":
                    targets.append(("dataset", ds_id, entry))
            if isinstance(env_state.get("harmonized"), dict) and env_state["harmonized"].get("status") == "published":
                targets.append(("harmonized", "harmonized", env_state["harmonized"]))
            if isinstance(env_state.get("index"), dict) and env_state["index"].get("status") == "published":
                targets.append(("index", "index", env_state["index"]))
    else:
        if args.only:
            for ds_id in [s.strip() for s in args.only.split(",") if s.strip()]:
                entry = env_state["datasets"].get(ds_id)
                if not isinstance(entry, dict):
                    print(f"[FAIL] {args.env}:dataset:{ds_id}: not found in state", file=sys.stderr)
                    return 1
                targets.append(("dataset", ds_id, entry))
        if args.harmonized:
            entry = env_state.get("harmonized")
            if not isinstance(entry, dict):
                print(f"[FAIL] {args.env}:harmonized: not found in state", file=sys.stderr)
                return 1
            targets.append(("harmonized", "harmonized", entry))
        if args.index:
            entry = env_state.get("index")
            if not isinstance(entry, dict):
                print(f"[FAIL] {args.env}:index: not found in state", file=sys.stderr)
                return 1
            targets.append(("index", "index", entry))

    if not targets and not missing_expected:
        print(f"No published records found to audit in env={args.env!r}.", file=sys.stderr)
        return 2

    client = zp.InvenioRDMClient(
        base_url=str(config["environments"][args.env]["base_url"]),
        token=None,
        user_agent=str(config.get("user_agent", "ihds_balance/0.2.0")),
        min_request_interval_s=1.1,
    )

    index_entry = env_state.get("index")
    index_concept_doi = (
        str(index_entry["concept_doi"])
        if isinstance(index_entry, dict) and index_entry.get("status") == "published" and index_entry.get("concept_doi")
        else None
    )
    comm_id = str((env_state.get("community") or {}).get("id") or "") or None
    expected_child_dois = [
        str(env_state["datasets"][ds]["version_doi"])
        for ds in sorted(env_state["datasets"])
        if isinstance(env_state["datasets"][ds], dict)
        and env_state["datasets"][ds].get("status") == "published"
        and env_state["datasets"][ds].get("version_doi")
    ]
    if isinstance(env_state.get("harmonized"), dict) and env_state["harmonized"].get("status") == "published" and env_state["harmonized"].get("version_doi"):
        expected_child_dois.append(str(env_state["harmonized"]["version_doi"]))

    failures = len(missing_expected)
    for m in missing_expected:
        print(f"[FAIL] {args.env}:{m}: expected published record missing or still draft", file=sys.stderr)

    for kind, target, entry in targets:
        exp_lic = (
            spdx_map.get(str(by_id[target]["license_spdx"]))
            if kind == "dataset" and target in by_id
            else spdx_map.get("CC-BY-4.0")
        )
        res = zp.audit_published_record(
            env=args.env,
            kind=kind,
            target=target,
            entry=entry,
            config=config,
            client=client,
            check_range_reads=not args.skip_range_reads,
            expected_license_id=exp_lic,
            expected_community_id=comm_id if (args.require_community or (args.env == "prod" and comm_id)) else None,
            expected_ispartof_doi=index_concept_doi if (args.require_ispartof and kind in ("dataset", "harmonized")) else None,
            expected_haspart_dois=expected_child_dois if kind == "index" else None,
        )
        if res.ok:
            print(f"[OK]   {args.env}:{kind}:{target} record={res.record_id} ({len(res.checks)} checks)")
        else:
            bad = [(c.name, c.expected, c.observed) for c in res.checks if not c.ok]
            print(f"[FAIL] {args.env}:{kind}:{target} record={res.record_id}: {bad}", file=sys.stderr)
            failures += 1
    print(f"Audit summary ({args.env}): checked={len(targets)}, missing={len(missing_expected)}, failed={failures}")
    return 1 if failures else 0


def _resolve_cli_repo_root() -> Path | None:
    try:
        return ihds.repo_root()
    except FileNotFoundError:
        print(
            "Error: the `ihds-balance` maintainer CLI requires a repository checkout "
            "(containing catalog/datasets.json) or IHDS_REPO_ROOT to be set.\n"
            "For data analysis in a wheel install, import `ihds_balance` in Python "
            "(e.g. `ihds_balance.load_harmonized()`).",
            file=sys.stderr,
        )
        return None


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if raw_argv and raw_argv[0] in _SUBCOMMANDS:
        sub, rest = raw_argv[0], raw_argv[1:]
        root = _resolve_cli_repo_root()
        if root is None:
            return 2
        if sub == "export-public":
            return _cmd_export_public(rest, root)
        if sub == "sync-zenodo":
            return _cmd_sync_zenodo(rest, root)
        if sub == "publish-zenodo":
            return _cmd_publish_zenodo(rest, root)
        if sub == "publish-index":
            return _cmd_publish_index(rest, root)
        if sub == "backfill-ispartof":
            return _cmd_backfill_ispartof(rest, root)
        if sub == "attach-community":
            return _cmd_attach_community(rest, root)
        if sub == "audit-zenodo":
            return _cmd_audit_zenodo(rest, root)

    parser = argparse.ArgumentParser(
        description="Build and/or verify cataloged ihds_balance releases (maintainer CLI).",
        epilog=(
            "Subcommands (invoke as `ihds-balance <subcommand> --help`): "
            + ", ".join(sorted(_SUBCOMMANDS))
        ),
    )
    parser.add_argument("--only", type=str, default=None, help="Comma-separated non-empty unique dataset IDs")
    parser.add_argument("--all", action="store_true", help="Select all 26 included catalog datasets")
    parser.add_argument("--datasets", type=Path, default=None, help="Override source datasets root")
    parser.add_argument("--out", type=Path, default=None, help="Output root (default: <repo>/data/integrated)")
    parser.add_argument("--ppds-cache", action="store_true", help="Pass --ppds-cache to fukuchi26")
    parser.add_argument("--write", action="store_true", help="Pass --write to each notebook")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    parser.add_argument("--verify-only", action="store_true", help="Validate materialized releases without rebuilding")
    parser.add_argument(
        "--strict",
        dest="strict",
        action="store_true",
        default=True,
        help="Use strict IHDS validation + canonical source check (default: on)",
    )
    parser.add_argument("--generic", dest="strict", action="store_false", help="Use generic (non-strict) validation")
    parser.add_argument(
        "--require-clean-git",
        action="store_true",
        help="Require git_dirty=False in verified manifests (publication gate)",
    )
    parser.add_argument(
        "--verify-sources",
        action="store_true",
        help="Resolve and verify byte size + SHA-256 of every sources.parquet row against local sources",
    )
    parser.add_argument(
        "--profile",
        choices=("integration", "public_export", "harmonization"),
        default=None,
        help="Semantic validation profile (defaults to integration when --verify-only with strict mode)",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Verify a single release directory directly (used with --verify-only --profile harmonization)",
    )
    args = parser.parse_args(raw_argv)

    if args.verify_only and (args.write or args.dry_run):
        print("Error: --verify-only cannot be combined with --write or --dry-run.", file=sys.stderr)
        return 2

    if args.dir is not None:
        if not args.verify_only:
            print("Error: --dir can only be used with --verify-only.", file=sys.stderr)
            return 2
        if args.verify_sources:
            print(
                "Error: --verify-sources is not supported with --dir; use --only <dataset> --verify-only --verify-sources.",
                file=sys.stderr,
            )
            return 2
        rdir = args.dir.resolve()
        checks = ihds.validate_release(
            rdir,
            strict=args.strict,
            profile=args.profile,
            check_canonical_source=False,
            require_clean_git=args.require_clean_git,
        )
        bad = [c for c in checks if not c.ok]
        if bad:
            print(f"[FAIL] {rdir}: {[(c.name, c.expected, c.observed) for c in bad]}")
            return 1
        print(f"[OK]   {rdir} ({len(checks)} checks)")
        return 0

    root = _resolve_cli_repo_root()
    if root is None:
        return 2

    included = _included_datasets(root)
    by_id = {str(d["id"]): d for d in included}

    if args.only is not None and args.all:
        print("Error: --only and --all are mutually exclusive.", file=sys.stderr)
        return 2

    if args.only is not None:
        selected, err = _parse_dataset_selection(args.only, False, by_id)
        if err:
            print(err, file=sys.stderr)
            return 2
    elif args.all or args.verify_only:
        selected = [str(d["id"]) for d in included]
    else:
        parser.error("Specify --only <ids>, --all, --verify-only, or a subcommand (export-public, sync-zenodo, publish-zenodo, publish-index, audit-zenodo).")
        return 2

    out_root = args.out.resolve() if args.out is not None else (root / "data" / "integrated")
    datasets_root = (
        args.datasets.resolve()
        if args.datasets is not None
        else Path(os.environ.get("IHDS_DATASETS") or (root / "datasets")).expanduser().resolve()
    )

    if args.verify_only:
        verified = 0
        failures = 0
        for ds in selected:
            rdir = out_root / ds
            if not (rdir / "metadata.json").is_file():
                print(f"[MISSING] {ds}: {rdir}")
                failures += 1
                continue
            effective_profile = args.profile if args.profile is not None else ("integration" if args.strict else None)
            checks = ihds.validate_release(
                rdir,
                strict=args.strict,
                profile=effective_profile,
                expected_dataset=ds,
                check_canonical_source=args.strict,
                require_clean_git=args.require_clean_git,
            )
            bad = [c for c in checks if not c.ok]
            src_errs = (
                _verify_source_inventory(ds, rdir, by_id[ds], datasets_root)
                if args.verify_sources and not bad
                else []
            )
            if bad or src_errs:
                print(
                    f"[FAIL] {ds}: checks={[(c.name, c.expected, c.observed) for c in bad]} "
                    f"sources={src_errs[:5]}"
                )
                failures += 1
            else:
                suffix = " + sources verified" if args.verify_sources else ""
                print(f"[OK]   {ds} ({len(checks)} checks{suffix})")
                verified += 1
        print(f"Summary: selected={len(selected)}, verified={verified}, failed={failures}")
        return 1 if failures else 0

    for ds in selected:
        nb = root / str(by_id[ds]["notebook"])
        cmd = [sys.executable, str(nb), "--", "--out", str(out_root)]
        if ds == "fukuchi26" and args.ppds_cache:
            cmd.append("--ppds-cache")
        elif args.datasets is not None:
            cmd.extend(["--datasets", str(datasets_root)])
        if args.write:
            cmd.append("--write")
        print("$", " ".join(cmd))
        if not args.dry_run:
            res = subprocess.run(cmd, cwd=root)
            if res.returncode != 0:
                print(f"[FAIL] {ds} exited with {res.returncode}", file=sys.stderr)
                return res.returncode
            if args.write:
                rdir = out_root / ds
                effective_profile = args.profile if args.profile is not None else ("integration" if args.strict else None)
                checks = ihds.validate_release(
                    rdir,
                    strict=args.strict,
                    profile=effective_profile,
                    expected_dataset=ds,
                    check_canonical_source=args.strict,
                    require_clean_git=args.require_clean_git,
                )
                bad = [c for c in checks if not c.ok]
                if bad:
                    print(f"[FAIL] post-build validation failed for {ds}: {bad}", file=sys.stderr)
                    return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
