"""Unit tests for the catalog-driven integration CLI (ihds_balance.cli)."""

from __future__ import annotations

import hashlib

import duckdb

from ihds_balance import cli
from ihds_balance import integration as ihds


def test_cli_argument_validation_errors():
    """ENG-01 / P2-05: reject empty --only, duplicates, mutually exclusive --all+--only, and unknown IDs."""
    assert cli.main(["--only", ""]) == 2
    assert cli.main(["--only", " , "]) == 2
    assert cli.main(["--only", "santos16,santos16"]) == 2
    assert cli.main(["--only", "definitely_unknown_dataset"]) == 2
    assert cli.main(["--all", "--only", "santos16"]) == 2


def test_cli_dry_run_and_verify_only_pass_and_fail(tmp_path):
    """CLI --dry-run succeeds and --verify-only enforces strict validation by default and returns non-zero on failure."""
    rc_dry = cli.main(["--only", "santos16", "--out", str(tmp_path), "--dry-run"])
    assert rc_dry == 0

    # Missing release directory fails verify-only
    rc_miss = cli.main(["--only", "santos16", "--out", str(tmp_path), "--verify-only"])
    assert rc_miss == 1

    # Build a valid strict synthetic santos16 release in tmp_path/santos16
    con = duckdb.connect()
    con.execute("CREATE TABLE trials (trial VARCHAR, qc_recommended_include BOOLEAN, qc_reasons VARCHAR[])")
    con.execute("INSERT INTO trials VALUES ('t1', TRUE, [])")
    con.execute("CREATE TABLE signals (trial VARCHAR, time DOUBLE)")
    con.execute("INSERT INTO signals VALUES ('t1', 0.0)")
    src_file = tmp_path / "ds_src" / "Santos16" / "data" / "a.txt"
    src_file.parent.mkdir(parents=True)
    src_file.write_text("hello", encoding="utf-8")
    src_sha = hashlib.sha256(src_file.read_bytes()).hexdigest()
    con.execute(
        "CREATE TABLE sources AS SELECT 'a.txt' AS file, 'data' AS role, 5::BIGINT AS bytes, ? AS sha256",
        [src_sha],
    )
    rel_dir = tmp_path / "out_rel" / "santos16"
    rel_dir.mkdir(parents=True)
    w = {
        "trials": ihds.write_parquet(con, "trials", rel_dir / "trials.parquet"),
        "signals": ihds.write_parquet(con, "signals", rel_dir / "signals.parquet"),
        "sources": ihds.write_parquet(con, "sources", rel_dir / "sources.parquet"),
    }
    s16_src = ihds.manifest_source_block("santos16")
    ihds.write_manifest(
        rel_dir,
        w,
        dataset="santos16",
        stage="integration",
        producer="ihds_balance notebooks/santos16_integration.py",
        source=s16_src,
        resource_meta={
            "trials": {
                "primary_key": ["trial"],
                "columns": ihds.column_dictionary(
                    con,
                    "trials",
                    {
                        "trial": {"description": "t"},
                        "qc_recommended_include": {"description": "flag"},
                        "qc_reasons": {"description": "tags"},
                    },
                ),
            },
            "signals": {
                "primary_key": ["trial", "time"],
                "foreign_keys": [{"columns": ["trial"], "ref_table": "trials", "ref_columns": ["trial"]}],
                "columns": ihds.column_dictionary(con, "signals", {"trial": {"description": "t"}, "time": {"description": "s"}}),
            },
            "sources": {
                "primary_key": ["file"],
                "columns": ihds.column_dictionary(
                    con,
                    "sources",
                    {"file": {"description": "f"}, "role": {"description": "r"}, "bytes": {"description": "b"}, "sha256": {"description": "h"}},
                ),
            },
        },
        coordinate_system={"convention": "AMTI Optima", "axes": {"x": "ap", "y": "ml", "z": "down"}},
        extra={"references": {"data": f"https://doi.org/{s16_src['doi_data']}"}},
    )

    rc_ok = cli.main(
        [
            "--only",
            "santos16",
            "--datasets",
            str(tmp_path / "ds_src"),
            "--out",
            str(tmp_path / "out_rel"),
            "--verify-only",
            "--verify-sources",
        ]
    )
    assert rc_ok == 0

    # Corrupting source file causes --verify-sources to return non-zero
    src_file.write_text("tampered", encoding="utf-8")
    rc_bad_src = cli.main(
        [
            "--only",
            "santos16",
            "--datasets",
            str(tmp_path / "ds_src"),
            "--out",
            str(tmp_path / "out_rel"),
            "--verify-only",
            "--verify-sources",
        ]
    )
    assert rc_bad_src == 1

    # --dir with --verify-sources must fail explicitly (exit 2) rather than silently ignoring --verify-sources
    rc_dir_src = cli.main(["--verify-only", "--dir", str(tmp_path / "out_rel" / "santos16"), "--verify-sources"])
    assert rc_dir_src == 2


def test_cli_zenodo_subcommands_guards_and_fake_transport(tmp_path, monkeypatch):
    """E-3 & A-16: exercise publish-zenodo, publish-index, attach-community, and audit-zenodo CLI paths."""
    import json

    from ihds_balance import zenodo_publish as zp

    state_p = tmp_path / "zenodo_state.json"
    st = zp.load_zenodo_state(state_p)
    st["sandbox"]["datasets"]["santos16"] = {
        "status": "draft",
        "record_id": "101",
        "draft_id": "101",
        "version": "1.0.0",
        "content_fingerprint": "a" * 64,
        "metadata_fingerprint": "b" * 64,
        "files": {"README.md": {"size": 4, "md5": "d41d8cd98f00b204e9800998ecf8427e", "sha256": "c" * 64}},
    }
    zp.save_zenodo_state(st, state_p)

    # 1. publish-index --dry-run builds cleanly into --out without any token or network
    idx_out = tmp_path / "idx_dry"
    rc_idx = cli.main(["publish-index", "--env", "sandbox", "--state", str(state_p), "--out", str(idx_out), "--dry-run"])
    assert rc_idx == 0
    assert (idx_out / "catalog.json").is_file()

    # 2. publish-index --env prod --dry-run refuses incomplete prod state
    rc_prod_idx = cli.main(["publish-index", "--env", "prod", "--state", str(state_p), "--out", str(tmp_path / "idx_p"), "--dry-run"])
    assert rc_prod_idx == 1

    # 3. A-16 / A-12: attach-community, audit-zenodo, backfill-ispartof, and --verify-only flag conflicts return exit 2
    assert cli.main(["attach-community", "--env", "sandbox", "--state", str(state_p), "--all", "--only", "santos16"]) == 2
    assert cli.main(["audit-zenodo", "--env", "sandbox", "--state", str(state_p), "--all", "--only", "santos16"]) == 2
    assert cli.main(["--verify-only", "--write", "--only", "santos16"]) == 2
    assert cli.main(["--verify-only", "--dry-run", "--only", "santos16"]) == 2

    # 4. publish-zenodo without --yes-publish fails safely even with token set (never mutates remote)
    orig_client_cls = zp.InvenioRDMClient
    monkeypatch.setenv("ZENODO_SANDBOX_TOKEN", "fake-sandbox-token")
    monkeypatch.setattr(
        zp,
        "InvenioRDMClient",
        lambda *a, **kw: orig_client_cls(
            "https://sandbox.zenodo.org",
            token="fake-sandbox-token",
            min_request_interval_s=0.0,
            transport=lambda *ta: zp.HTTPResponse(500, {}, b"should-not-be-called"),
        ),
    )
    rc_no_yes = cli.main(["publish-zenodo", "--env", "sandbox", "--state", str(state_p), "--only", "santos16", "--skip-community"])
    assert rc_no_yes == 1  # ZenodoSafetyError caught and reported as failure

    # 5. C-4: audit-zenodo with passing fake record asserts rc==0; broken license asserts rc==1
    cfg = zp.load_zenodo_config()
    st2 = zp.load_zenodo_state(state_p)
    st2["sandbox"]["datasets"]["santos16"] = {
        "status": "published",
        "record_id": "202",
        "parent_id": "201",
        "version": "1.0.0",
        "version_doi": "10.5072/zenodo.202",
        "concept_doi": "10.5072/zenodo.201",
        "record_url": "https://sandbox.zenodo.org/records/202",
        "files": {"README.md": {"size": 2, "md5": "4124bc0a9335c27f086f24ba207a4912", "sha256": "e" * 64}},
    }
    zp.save_zenodo_state(st2, state_p)

    fake_rec = {
        "id": "202",
        "access": {"record": "public", "files": "public"},
        "parent": {"id": "201", "pids": {"doi": {"identifier": "10.5072/zenodo.201"}}, "communities": {"entries": []}},
        "pids": {"doi": {"identifier": "10.5072/zenodo.202"}},
        "metadata": {
            "title": "IHDS Balance — santos16",
            "version": "1.0.0",
            "rights": [{"id": "cc-by-4.0"}],
            "creators": cfg["creators"],
            "related_identifiers": [
                {"identifier": "10.6084/m9.figshare.3394432", "scheme": "doi", "relation_type": {"id": "isderivedfrom"}},
                {"identifier": "10.7717/peerj.2648", "scheme": "doi", "relation_type": {"id": "isdocumentedby"}},
            ],
        },
        "files": {"entries": {"README.md": {"key": "README.md", "size": 2, "checksum": "md5:4124bc0a9335c27f086f24ba207a4912"}}},
    }

    def fake_audit_transport(method, url, headers, body, timeout):
        if url.endswith("/records/202"):
            return zp.HTTPResponse(200, {}, json.dumps(fake_rec).encode("utf-8"))
        if url.endswith("/records/202/files"):
            return zp.HTTPResponse(200, {}, json.dumps({"entries": [fake_rec["files"]["entries"]["README.md"]]}).encode("utf-8"))
        return zp.HTTPResponse(404, {}, b"{}")

    monkeypatch.setattr(
        zp,
        "InvenioRDMClient",
        lambda *a, **kw: orig_client_cls(
            "https://sandbox.zenodo.org",
            token=None,
            min_request_interval_s=0.0,
            transport=fake_audit_transport,
        ),
    )
    assert cli.main(["audit-zenodo", "--env", "sandbox", "--state", str(state_p), "--only", "santos16", "--skip-range-reads"]) == 0

    # Mutate rights license -> MUST fail with exit 1
    fake_rec["metadata"]["rights"] = [{"id": "mit"}]
    assert cli.main(["audit-zenodo", "--env", "sandbox", "--state", str(state_p), "--only", "santos16", "--skip-range-reads"]) == 1

