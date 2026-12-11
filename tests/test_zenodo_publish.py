"""Unit and lifecycle tests for the Option-2 Zenodo/InvenioRDM publisher CLI."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from ihds_balance import cli
from ihds_balance import zenodo_publish as zp

REPO = Path(__file__).resolve().parents[1]


class FakeInvenioRDMServer:
    """In-memory InvenioRDM REST API server for deterministic lifecycle testing."""

    def __init__(self, *, doi_prefix: str = "10.5072", fail_first_n_429: int = 0) -> None:
        self.doi_prefix = doi_prefix
        self.fail_first_n_429 = fail_first_n_429
        self.calls: list[tuple[str, str]] = []
        self._next_id = 1000
        self._next_parent = 500
        self._next_req = 1
        self.drafts: dict[str, dict[str, Any]] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.draft_files: dict[str, dict[str, dict[str, Any]]] = {}
        self.record_files: dict[str, dict[str, dict[str, Any]]] = {}
        self.communities: dict[str, dict[str, Any]] = {
            "ihds-balance": {"id": "comm-uuid-ihds-balance", "slug": "ihds-balance"}
        }
        self.requests: dict[str, dict[str, Any]] = {}
        self.tamper_next_commit_md5: bool = False

    def _new_id(self) -> str:
        self._next_id += 1
        return str(self._next_id)

    def _new_parent(self) -> str:
        self._next_parent += 1
        return str(self._next_parent)

    def _resp(self, status: int, data: Any = None, headers: dict[str, str] | None = None) -> zp.HTTPResponse:
        body = b"" if data is None else json.dumps(data).encode("utf-8")
        return zp.HTTPResponse(status=status, headers=headers or {}, body=body)

    def transport(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | Path | None,
        timeout: float,
    ) -> zp.HTTPResponse:
        path = urllib.parse.urlsplit(url).path
        self.calls.append((method, path))

        if self.fail_first_n_429 > 0:
            self.fail_first_n_429 -= 1
            return self._resp(429, {"message": "Too many requests"}, headers={"retry-after": "0.01"})

        # POST /api/records — create draft
        if method == "POST" and path == "/api/records":
            payload = json.loads(body.decode("utf-8")) if isinstance(body, bytes) else {}
            rid = self._new_id()
            pid = self._new_parent()
            draft = {
                "id": rid,
                "parent": {"id": pid, "pids": {"doi": {"identifier": f"{self.doi_prefix}/zenodo.{pid}"}}, "communities": {"ids": []}},
                "pids": {},
                "metadata": payload.get("metadata", {}),
                "access": payload.get("access", {}),
                "files": {"enabled": True},
                "links": {"self_html": f"https://sandbox.zenodo.org/records/{rid}"},
            }
            self.drafts[rid] = draft
            self.draft_files[rid] = {}
            return self._resp(201, draft)

        # GET /api/communities/<slug>
        m = re.fullmatch(r"/api/communities/([^/]+)", path)
        if m and method == "GET":
            slug = urllib.parse.unquote(m.group(1))
            if slug in self.communities:
                return self._resp(200, self.communities[slug])
            return self._resp(404, {"message": "Not found"})

        # GET /api/requests/<req_id>
        m = re.fullmatch(r"/api/requests/([^/]+)", path)
        if m and method == "GET":
            req_id = m.group(1)
            req = self.requests.get(req_id)
            if not req:
                return self._resp(404, {"message": "Request not found"})
            return self._resp(200, req)

        # POST /api/requests/<req_id>/actions/accept
        m = re.fullmatch(r"/api/requests/([^/]+)/actions/accept", path)
        if m and method == "POST":
            req_id = m.group(1)
            req = self.requests.get(req_id)
            if not req:
                return self._resp(404, {"message": "Request not found"})
            rec = self.records[req["record_id"]]
            if req["community_id"] not in rec["parent"]["communities"]["ids"]:
                rec["parent"]["communities"]["ids"].append(req["community_id"])
            req["status"] = "accepted"
            return self._resp(200, req)

        # POST /api/records/<id>/communities
        m = re.fullmatch(r"/api/records/([^/]+)/communities", path)
        if m and method == "POST":
            rid = m.group(1)
            payload = json.loads(body.decode("utf-8")) if isinstance(body, bytes) else {}
            processed = []
            for item in payload.get("communities", []):
                req_id = f"req-{self._next_req}"
                self._next_req += 1
                self.requests[req_id] = {"id": req_id, "record_id": rid, "community_id": item["id"], "status": "submitted"}
                processed.append({"community": item["id"], "request_id": req_id})
            return self._resp(200, {"processed": processed})

        # POST /api/records/<id>/versions — new version from published record
        m = re.fullmatch(r"/api/records/([^/]+)/versions", path)
        if m and method == "POST":
            old_id = m.group(1)
            old = self.records[old_id]
            new_id = self._new_id()
            draft = {
                "id": new_id,
                "previous_id": old_id,
                "parent": json.loads(json.dumps(old["parent"])),
                "pids": {},
                "metadata": json.loads(json.dumps(old["metadata"])),
                "access": json.loads(json.dumps(old["access"])),
                "files": {"enabled": True},
                "links": {"self_html": f"https://sandbox.zenodo.org/records/{new_id}"},
            }
            self.drafts[new_id] = draft
            self.draft_files[new_id] = {}
            return self._resp(201, draft)

        # POST /api/records/<id>/draft — edit metadata of published record
        m = re.fullmatch(r"/api/records/([^/]+)/draft", path)
        if m and method == "POST":
            rid = m.group(1)
            rec = self.records[rid]
            self.drafts[rid] = json.loads(json.dumps(rec))
            self.draft_files[rid] = json.loads(json.dumps(self.record_files[rid]))
            return self._resp(201, self.drafts[rid])

        # GET / PUT /api/records/<id>/draft
        if m and method == "GET":
            rid = m.group(1)
            if rid not in self.drafts:
                return self._resp(404, {"message": "Draft not found"})
            return self._resp(200, self.drafts[rid])
        if m and method == "PUT":
            rid = m.group(1)
            payload = json.loads(body.decode("utf-8")) if isinstance(body, bytes) else {}
            draft = self.drafts[rid]
            draft["metadata"] = payload.get("metadata", draft["metadata"])
            draft["access"] = payload.get("access", draft["access"])
            if "pids" in payload:
                draft["pids"] = payload["pids"]
            else:
                draft["pids"] = {}
            return self._resp(200, draft)

        # POST /api/records/<id>/draft/pids/doi
        m = re.fullmatch(r"/api/records/([^/]+)/draft/pids/doi", path)
        if m and method == "POST":
            rid = m.group(1)
            draft = self.drafts[rid]
            draft["pids"] = {"doi": {"identifier": f"{self.doi_prefix}/zenodo.{rid}"}}
            return self._resp(201, draft)

        # POST /api/records/<id>/draft/actions/files-import
        m = re.fullmatch(r"/api/records/([^/]+)/draft/actions/files-import", path)
        if m and method == "POST":
            rid = m.group(1)
            prev_id = self.drafts[rid]["previous_id"]
            self.draft_files[rid] = json.loads(json.dumps(self.record_files[prev_id]))
            return self._resp(201, {"entries": list(self.draft_files[rid].values())})

        # POST /api/records/<id>/draft/actions/publish
        m = re.fullmatch(r"/api/records/([^/]+)/draft/actions/publish", path)
        if m and method == "POST":
            rid = m.group(1)
            draft = self.drafts.pop(rid)
            if not draft.get("pids", {}).get("doi"):
                draft["pids"] = {"doi": {"identifier": f"{self.doi_prefix}/zenodo.{rid}"}}
            files = self.draft_files.pop(rid)
            draft["files"] = {"enabled": True, "entries": {k: v for k, v in files.items()}}
            self.records[rid] = draft
            self.record_files[rid] = files
            return self._resp(202, draft)

        # GET / POST /api/records/<id>/draft/files
        m = re.fullmatch(r"/api/records/([^/]+)/draft/files", path)
        if m and method == "GET":
            rid = m.group(1)
            return self._resp(200, {"entries": list(self.draft_files[rid].values())})
        if m and method == "POST":
            rid = m.group(1)
            items = json.loads(body.decode("utf-8")) if isinstance(body, bytes) else []
            for it in items:
                k = it["key"]
                self.draft_files[rid][k] = {"key": k, "status": "pending", "size": 0, "checksum": ""}
            return self._resp(201, {"entries": list(self.draft_files[rid].values())})

        # PUT /api/records/<id>/draft/files/<key>/content
        m = re.fullmatch(r"/api/records/([^/]+)/draft/files/([^/]+)/content", path)
        if m and method == "PUT":
            rid, key = m.group(1), urllib.parse.unquote(m.group(2))
            raw = body.read_bytes() if isinstance(body, Path) else (body or b"")
            md5 = hashlib.md5(raw).hexdigest()
            self.draft_files[rid][key]["_raw_size"] = len(raw)
            self.draft_files[rid][key]["_raw_md5"] = md5
            return self._resp(200, self.draft_files[rid][key])

        # POST /api/records/<id>/draft/files/<key>/commit
        m = re.fullmatch(r"/api/records/([^/]+)/draft/files/([^/]+)/commit", path)
        if m and method == "POST":
            rid, key = m.group(1), urllib.parse.unquote(m.group(2))
            ent = self.draft_files[rid][key]
            md5 = "0" * 32 if self.tamper_next_commit_md5 else ent.pop("_raw_md5")
            self.tamper_next_commit_md5 = False
            ent["size"] = ent.pop("_raw_size")
            ent["status"] = "completed"
            ent["checksum"] = f"md5:{md5}"
            return self._resp(200, ent)

        # DELETE /api/records/<id>/draft/files/<key>
        m = re.fullmatch(r"/api/records/([^/]+)/draft/files/([^/]+)", path)
        if m and method == "DELETE":
            rid, key = m.group(1), urllib.parse.unquote(m.group(2))
            self.draft_files[rid].pop(key, None)
            return self._resp(204)

        # GET /api/records/<id> (public)
        m = re.fullmatch(r"/api/records/([^/]+)", path)
        if m and method == "GET":
            rid = m.group(1)
            if rid not in self.records:
                return self._resp(404, {"message": "Not found"})
            return self._resp(200, self.records[rid])

        return self._resp(404, {"message": f"Unhandled mock route: {method} {path}"})


def _make_dummy_bundle(tmp_path: Path, files: dict[str, bytes]) -> list[zp.FileDigest]:
    bdir = tmp_path / "bundle"
    bdir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (bdir / name).write_bytes(data)
    return [zp.hash_file(bdir / name) for name in sorted(files)]


def test_dataset_payload_licenses_creators_and_composite_relations():
    config = zp.load_zenodo_config()
    cat = json.loads((REPO / "catalog" / "datasets.json").read_text(encoding="utf-8"))
    by_id = {d["id"]: d for d in cat["datasets"] if d.get("status") == "included"}
    env_state = {
        "index": {"concept_doi": "10.5281/zenodo.9999999"},
        "datasets": {},
    }

    # Check all 26 licenses map cleanly and creators never list upstream authors
    for ds_id, entry in by_id.items():
        manifest = {"dataset": ds_id, "source": {"license_spdx": entry["license_spdx"], "doi_data": entry["doi_data"], "doi_article": entry.get("doi_article")}, "resources": {}}
        payload = zp.build_dataset_record_payload(ds_id, entry, manifest, config, env_state, env="prod")
        meta = payload["metadata"]
        assert meta["resource_type"] == {"id": "dataset"}
        assert meta["creators"] == config["creators"]
        assert meta["rights"][0]["id"] in {"cc-by-4.0", "cc0-1.0", "odc-by-1.0"}
        rel_pairs = {(r["relation_type"]["id"], r["identifier"]) for r in meta["related_identifiers"]}
        assert ("isderivedfrom", entry["doi_data"]) in rel_pairs
        assert ("ispartof", "10.5281/zenodo.9999999") in rel_pairs

    # Verify composite deposit oslo_standstill26 includes umbrella + all 7 edition DOIs
    oslo_entry = by_id["oslo_standstill26"]
    oslo_payload = zp.build_dataset_record_payload(
        "oslo_standstill26", oslo_entry, {"source": {"license_spdx": "CC-BY-4.0", "doi_data": oslo_entry["doi_data"]}, "resources": {}}, config, env_state, env="prod"
    )
    oslo_derived = {r["identifier"] for r in oslo_payload["metadata"]["related_identifiers"] if r["relation_type"]["id"] == "isderivedfrom"}
    assert oslo_entry["doi_data"] in oslo_derived
    assert oslo_entry["doi_data_concept"] in oslo_derived
    for ed in oslo_entry["editions"]:
        assert ed["version_doi"] in oslo_derived
        assert ed["concept_doi"] in oslo_derived

    # Verify composite deposit lions16 includes S1 and S2 DOIs
    lions_entry = by_id["lions16"]
    lions_payload = zp.build_dataset_record_payload(
        "lions16", lions_entry, {"source": {"license_spdx": "CC-BY-4.0", "doi_data": lions_entry["doi_data"]}, "resources": {}}, config, env_state, env="prod"
    )
    lions_derived = {r["identifier"] for r in lions_payload["metadata"]["related_identifiers"] if r["relation_type"]["id"] == "isderivedfrom"}
    assert "10.1371/journal.pone.0164400.s001" in lions_derived
    assert "10.1371/journal.pone.0164400.s002" in lions_derived

    # Verify ODC-BY-1.0 dataset streepey21 maps to odc-by-1.0
    streepey_entry = by_id["streepey21"]
    streepey_payload = zp.build_dataset_record_payload(
        "streepey21", streepey_entry, {"source": {"license_spdx": "ODC-BY-1.0", "doi_data": streepey_entry["doi_data"]}, "resources": {}}, config, env_state, env="prod"
    )
    assert streepey_payload["metadata"]["rights"] == [{"id": "odc-by-1.0"}]


def test_sandbox_leakage_and_private_dir_safety_guards(tmp_path: Path):
    # 1. Sandbox URL / 10.5072 DOI rejected in prod state or prod metadata
    with pytest.raises(zp.ZenodoSafetyError, match="10.5072"):
        zp.assert_no_sandbox_leakage({"related": [{"identifier": "10.5072/zenodo.12345"}]})
    with pytest.raises(zp.ZenodoSafetyError, match="sandbox.zenodo.org"):
        zp.assert_no_sandbox_leakage({"url": "https://sandbox.zenodo.org/records/12345"})

    bad_state = zp._empty_state()
    bad_state["prod"]["datasets"]["santos16"] = {"version_doi": "10.5072/zenodo.999"}
    with pytest.raises(zp.ZenodoSafetyError):
        zp.save_zenodo_state(bad_state, tmp_path / "zenodo_releases.json")

    # 2. Refusal to publish directly from data/integrated
    with pytest.raises(zp.ZenodoSafetyError, match="private/raw"):
        zp._assert_not_private_dir(REPO / "data" / "integrated" / "santos16", REPO)

    # 3. Harmonized prod refuses if constituents are not yet published in prod
    config = zp.load_zenodo_config()
    cat = json.loads((REPO / "catalog" / "datasets.json").read_text(encoding="utf-8"))
    by_id = {d["id"]: d for d in cat["datasets"] if d.get("status") == "included"}
    harm_manifest = {"derived_from_datasets": ["santos16", "santos17"]}
    with pytest.raises(zp.ZenodoSafetyError, match="constituent integrated"):
        zp.build_harmonized_record_payload(harm_manifest, by_id, config, {"datasets": {}}, env="prod")

    # Sandbox pilot permits fallback with explicit warning
    payload, dois, warns = zp.build_harmonized_record_payload(harm_manifest, by_id, config, {"datasets": {}}, env="sandbox")
    assert len(dois) == 2
    assert warns and "fallback" in warns[0].lower()
    assert payload["metadata"]["rights"] == [{"id": "cc-by-4.0"}]


def test_anti_churn_content_fingerprint_ignores_volatile_repo_fields(tmp_path: Path):
    files = _make_dummy_bundle(
        tmp_path,
        {
            "santos16__trials.parquet": b"PAR1-trials-bytes",
            "metadata.json": b'{"created_utc":"2026-12-07T00:00:00Z"}',
            "README.md": b"# santos16\n",
        },
    )
    m1 = {
        "dataset": "santos16",
        "created_utc": "2026-12-07T10:00:00+00:00",
        "git_commit": "aaaa1111",
        "catalog_sha256": "111111",
        "resources": {"trials": {"path": "santos16__trials.parquet", "sha256": "abc"}},
    }
    m2 = {
        "dataset": "santos16",
        "created_utc": "2026-12-08T12:00:00+00:00",
        "git_commit": "bbbb2222",
        "catalog_sha256": "999999",
        "resources": {"trials": {"path": "santos16__trials.parquet", "sha256": "abc"}},
    }
    assert zp.compute_content_fingerprint(files, m1) == zp.compute_content_fingerprint(files, m2)


def test_full_inveniordm_lifecycle_draft_publish_noop_meta_edit_new_version_index_audit(tmp_path: Path):
    config = zp.load_zenodo_config()
    state_path = tmp_path / "zenodo_releases.json"
    state = zp.load_zenodo_state(state_path)
    server = FakeInvenioRDMServer(doi_prefix="10.5072", fail_first_n_429=1)
    client = zp.InvenioRDMClient(
        "https://sandbox.zenodo.org",
        token="fake-token-never-logged",
        min_request_interval_s=0.0,
        transport=server.transport,
        sleep_fn=lambda _: None,
    )

    files_v1 = _make_dummy_bundle(
        tmp_path / "v1",
        {
            "santos16__trials.parquet": b"trials-v1",
            "santos16__signals.parquet": b"signals-v1",
            "metadata.json": b'{"dataset":"santos16"}',
            "README.md": b"# santos16\n",
        },
    )
    manifest_v1 = {"dataset": "santos16", "resources": {"trials": {"rows": 10}}}
    payload_v1 = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": "IHDS Balance — santos16",
            "publication_date": "2026-12-07",
            "version": "1.0.0",
            "creators": config["creators"],
            "description": "<p>v1</p>",
            "rights": [{"id": "cc-by-4.0"}],
            "related_identifiers": [],
        },
    }

    # 1. Create draft + upload all 4 files (also exercises 429 Retry-After backoff!)
    res1 = zp.sync_record(
        env="sandbox",
        kind="dataset",
        target="santos16",
        local_files=files_v1,
        manifest_doc=manifest_v1,
        record_payload=json.loads(json.dumps(payload_v1)),
        config=config,
        state=state,
        state_path=state_path,
        client=client,
    )
    assert res1.action == "created_draft"
    assert len(res1.uploaded_files) == 4
    assert res1.version_doi == f"10.5072/zenodo.{res1.record_id}"

    # 2. Re-sync while still in draft -> skips all 4 already-committed matching files!
    res_resume = zp.sync_record(
        env="sandbox",
        kind="dataset",
        target="santos16",
        local_files=files_v1,
        manifest_doc=manifest_v1,
        record_payload=json.loads(json.dumps(payload_v1)),
        config=config,
        state=state,
        state_path=state_path,
        client=client,
    )
    assert res_resume.action == "updated_draft"
    assert res_resume.uploaded_files == []
    assert len(res_resume.skipped_files) == 4

    # 3. Publish requires explicit yes_publish=True
    with pytest.raises(zp.ZenodoSafetyError, match="--yes-publish"):
        zp.publish_record(
            env="sandbox",
            kind="dataset",
            target="santos16",
            config=config,
            state=state,
            state_path=state_path,
            client=client,
            yes_publish=False,
        )

    pub1 = zp.publish_record(
        env="sandbox",
        kind="dataset",
        target="santos16",
        config=config,
        state=state,
        state_path=state_path,
        client=client,
        yes_publish=True,
    )
    assert pub1.record_id == res1.record_id
    assert pub1.community_attached is True
    assert pub1.community_review_status == "accepted"

    # 4. Re-sync published record with unchanged files + volatile manifest timestamp change -> NO-OP!
    manifest_v1_volatile = dict(manifest_v1, created_utc="2026-12-99T00:00:00Z", catalog_sha256="changed-repo-hash")
    calls_before = len(server.calls)
    res_noop = zp.sync_record(
        env="sandbox",
        kind="dataset",
        target="santos16",
        local_files=files_v1,
        manifest_doc=manifest_v1_volatile,
        record_payload=json.loads(json.dumps(payload_v1)),
        config=config,
        state=state,
        state_path=state_path,
        client=client,
    )
    assert res_noop.action == "noop"
    assert len(server.calls) == calls_before  # zero API calls!

    # 5. Metadata-only edit (same files, updated description) -> in-place edit, same record_id & version!
    payload_meta = json.loads(json.dumps(payload_v1))
    payload_meta["metadata"]["description"] = "<p>v1 updated description</p>"
    res_meta = zp.sync_record(
        env="sandbox",
        kind="dataset",
        target="santos16",
        local_files=files_v1,
        manifest_doc=manifest_v1,
        record_payload=payload_meta,
        config=config,
        state=state,
        state_path=state_path,
        client=client,
    )
    assert res_meta.action == "edited_published_metadata"
    assert res_meta.record_id == pub1.record_id
    assert res_meta.version == "1.0.0"
    assert res_meta.uploaded_files == []

    pub_meta = zp.publish_record(
        env="sandbox",
        kind="dataset",
        target="santos16",
        config=config,
        state=state,
        state_path=state_path,
        client=client,
        yes_publish=True,
    )
    assert pub_meta.record_id == pub1.record_id
    assert pub_meta.version_doi == pub1.version_doi

    # 6. Content change (1 file changed, 3 files unchanged) -> new version + files-import + upload ONLY 1 file!
    files_v2 = _make_dummy_bundle(
        tmp_path / "v2",
        {
            "santos16__trials.parquet": b"trials-v2-modified",
            "santos16__signals.parquet": b"signals-v1",  # unchanged!
            "metadata.json": b'{"dataset":"santos16"}',  # unchanged!
            "README.md": b"# santos16\n",  # unchanged!
        },
    )
    res_v2 = zp.sync_record(
        env="sandbox",
        kind="dataset",
        target="santos16",
        local_files=files_v2,
        manifest_doc=manifest_v1,
        record_payload=json.loads(json.dumps(payload_meta)),
        config=config,
        state=state,
        state_path=state_path,
        client=client,
    )
    assert res_v2.action == "created_new_version"
    assert res_v2.version == "1.0.1"
    assert res_v2.record_id != pub1.record_id
    assert len(res_v2.imported_files) == 4
    assert res_v2.deleted_files == ["santos16__trials.parquet"]
    assert res_v2.uploaded_files == ["santos16__trials.parquet"]
    assert sorted(res_v2.skipped_files) == ["README.md", "metadata.json", "santos16__signals.parquet"]

    pub2 = zp.publish_record(
        env="sandbox",
        kind="dataset",
        target="santos16",
        config=config,
        state=state,
        state_path=state_path,
        client=client,
        yes_publish=True,
    )
    assert pub2.concept_doi == pub1.concept_doi
    assert pub2.version_doi != pub1.version_doi

    # 7. Index bundle builder + privacy sanitization + sync + publish + idempotent re-run
    idx_dir, idx_doc, idx_files = zp.build_index_bundle("sandbox", state, out_dir=tmp_path / "idx", repo_root=REPO)
    assert idx_doc["dataset_count"] == 1
    assert idx_doc["datasets"]["santos16"]["version_doi"] == pub2.version_doi
    pub_ds_json = json.loads((idx_dir / "datasets.json").read_text(encoding="utf-8"))
    assert all("local_source_dir" not in d for d in pub_ds_json["datasets"])
    # B01: oreilly25 raw subject codes must be redacted in public Index datasets.json
    oreilly_pub = next(d for d in pub_ds_json["datasets"] if d["id"] == "oreilly25")
    oreilly_dump = json.dumps(oreilly_pub)
    assert zp.public_export._OREILLY_UNMAPPED_PREFIX_RE.search(oreilly_dump) is None and "oreilly25_s01" in oreilly_dump
    # Claude B3 / Codex B02: clinical label stripped from public Index participant_overlap.json
    ov_pub_text = (idx_dir / "participant_overlap.json").read_text(encoding="utf-8")
    assert "parkinsonism" not in ov_pub_text.lower()
    assert "bargiotas21_disease" not in ov_pub_text
    assert "faller_00" in ov_pub_text  # deduplication IDs preserved!

    # B07: prod Index refuses incomplete state
    with pytest.raises(zp.ZenodoSafetyError, match="Cannot build complete 'prod' Index"):
        zp.build_index_bundle("prod", state, out_dir=tmp_path / "idx_prod", repo_root=REPO)

    idx_payload = zp.build_index_record_payload(config, state["sandbox"], env="sandbox")
    has_parts = [r["identifier"] for r in idx_payload["metadata"]["related_identifiers"] if r["relation_type"]["id"] == "haspart"]
    assert has_parts == [pub2.version_doi]

    idx_sync = zp.sync_record(
        env="sandbox",
        kind="index",
        target="index",
        local_files=idx_files,
        manifest_doc=None,
        record_payload=idx_payload,
        config=config,
        state=state,
        state_path=state_path,
        client=client,
    )
    assert idx_sync.action == "created_draft"
    idx_pub = zp.publish_record(
        env="sandbox",
        kind="index",
        target="index",
        config=config,
        state=state,
        state_path=state_path,
        client=client,
        yes_publish=True,
    )
    assert idx_pub.record_id == idx_sync.record_id

    # 7b. Surgical backfill_ispartof preserves pids, publication_date, version, files, communities!
    bf1 = zp.backfill_ispartof(
        env="sandbox",
        kind="dataset",
        target="santos16",
        index_concept_doi=str(idx_pub.concept_doi),
        config=config,
        state=state,
        state_path=state_path,
        client=client,
        yes_publish=True,
    )
    assert bf1["action"] == "backfilled"
    assert bf1["version_doi"] == pub2.version_doi
    assert server.records[pub2.record_id]["metadata"]["publication_date"] == "2026-12-07"
    assert "comm-uuid-ihds-balance" in server.records[pub2.record_id]["parent"]["communities"]["ids"]

    # Re-running backfill is an idempotent no-op
    bf2 = zp.backfill_ispartof(
        env="sandbox",
        kind="dataset",
        target="santos16",
        index_concept_doi=str(idx_pub.concept_doi),
        config=config,
        state=state,
        state_path=state_path,
        client=client,
        yes_publish=True,
    )
    assert bf2["action"] == "noop"

    # Re-building index when nothing changed -> NO-OP
    _, _, idx_files_2 = zp.build_index_bundle("sandbox", state, out_dir=tmp_path / "idx2", repo_root=REPO)
    idx_sync_2 = zp.sync_record(
        env="sandbox",
        kind="index",
        target="index",
        local_files=idx_files_2,
        manifest_doc=None,
        record_payload=zp.build_index_record_payload(config, state["sandbox"], env="sandbox"),
        config=config,
        state=state,
        state_path=state_path,
        client=client,
    )
    assert idx_sync_2.action == "noop"

    # 8. Live read-only audit (metadata, license, ORCID, IsPartOf, community, MD5)
    audit_res = zp.audit_published_record(
        env="sandbox",
        kind="dataset",
        target="santos16",
        entry=state["sandbox"]["datasets"]["santos16"],
        config=config,
        client=client,
        check_range_reads=False,
        expected_license_id="cc-by-4.0",
        expected_community_id="comm-uuid-ihds-balance",
        expected_ispartof_doi=str(idx_pub.concept_doi),
    )
    assert audit_res.ok, [(c.name, c.expected, c.observed) for c in audit_res.checks if not c.ok]

    # Tamper remote MD5 -> audit detects it
    server.records[pub2.record_id]["files"]["entries"]["README.md"]["checksum"] = "md5:" + ("f" * 32)
    audit_bad = zp.audit_published_record(
        env="sandbox",
        kind="dataset",
        target="santos16",
        entry=state["sandbox"]["datasets"]["santos16"],
        config=config,
        client=client,
        check_range_reads=False,
    )
    assert not audit_bad.ok


def test_commit_md5_mismatch_raises(tmp_path: Path):
    config = zp.load_zenodo_config()
    state_path = tmp_path / "zenodo_releases.json"
    state = zp.load_zenodo_state(state_path)
    server = FakeInvenioRDMServer()
    server.tamper_next_commit_md5 = True
    client = zp.InvenioRDMClient(
        "https://sandbox.zenodo.org",
        token="fake",
        min_request_interval_s=0.0,
        transport=server.transport,
    )
    files = _make_dummy_bundle(tmp_path, {"README.md": b"hello"})
    payload = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {"title": "t", "version": "1.0.0", "creators": config["creators"]},
    }
    with pytest.raises(zp.ZenodoError, match="MD5 checksum mismatch"):
        zp.sync_record(
            env="sandbox",
            kind="dataset",
            target="santos16",
            local_files=files,
            manifest_doc=None,
            record_payload=payload,
            config=config,
            state=state,
            state_path=state_path,
            client=client,
        )


def test_cli_sync_zenodo_and_publish_index_dry_run(tmp_path: Path):
    """End-to-end CLI dry-run smoke test against materialized local public_exports & harmonized."""
    pub_aud = REPO / "data" / "public_exports" / "audiffren16" / "metadata.json"
    if not pub_aud.is_file():
        pytest.skip("data/public_exports not materialized locally")

    state_file = tmp_path / "zenodo_releases.json"
    rc = cli.main(
        [
            "sync-zenodo",
            "--env",
            "sandbox",
            "--only",
            "audiffren16,laboissiere16,priplata03,oreilly25",
            "--harmonized",
            "--state",
            str(state_file),
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not state_file.exists()  # dry-run writes no state

    rc_idx = cli.main(
        [
            "publish-index",
            "--env",
            "sandbox",
            "--out",
            str(tmp_path / "index_stage"),
            "--state",
            str(state_file),
            "--dry-run",
        ]
    )
    assert rc_idx == 0
    assert (tmp_path / "index_stage" / "catalog.json").is_file()
    assert (tmp_path / "index_stage" / "datasets.json").is_file()
    assert (tmp_path / "index_stage" / "README.md").is_file()


def test_z1_rejected_edit_draft_publish_raises_and_leaves_state_unchanged(tmp_path: Path):
    """Z-1: HTTP 400 on edit-draft publish must raise ZenodoAPIError and NEVER report success or mutate state."""
    config = zp.load_zenodo_config()
    state_path = tmp_path / "zenodo_releases.json"
    state = zp.load_zenodo_state(state_path)
    server = FakeInvenioRDMServer()
    client = zp.InvenioRDMClient(
        "https://sandbox.zenodo.org",
        token="fake",
        min_request_interval_s=0.0,
        transport=server.transport,
    )
    files = _make_dummy_bundle(tmp_path, {"README.md": b"v1"})
    payload = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": "IHDS Balance - santos16",
            "description": "desc",
            "version": "1.0.0",
            "creators": config["creators"],
            "rights": [{"id": "cc-by-4.0"}],
            "related_identifiers": [],
        },
    }
    zp.sync_record(
        env="sandbox", kind="dataset", target="santos16", local_files=files, manifest_doc=None,
        record_payload=json.loads(json.dumps(payload)), config=config, state=state, state_path=state_path, client=client,
    )
    pub = zp.publish_record(
        env="sandbox", kind="dataset", target="santos16", config=config, state=state, state_path=state_path,
        client=client, yes_publish=True, skip_community=True,
    )

    # Now wrap transport so POST .../draft/actions/publish returns 400 Bad Request
    def rejecting_transport(method: str, url: str, headers: dict[str, str], body: bytes | Path | None, timeout: float):
        if method == "POST" and url.endswith("/draft/actions/publish"):
            return zp.HTTPResponse(status=400, headers={}, body=b'{"message": "Validation error"}')
        return server.transport(method, url, headers, body, timeout)

    bad_client = zp.InvenioRDMClient(
        "https://sandbox.zenodo.org",
        token="fake",
        min_request_interval_s=0.0,
        transport=rejecting_transport,
    )
    before_state = json.loads(state_path.read_text(encoding="utf-8"))
    with pytest.raises(zp.ZenodoAPIError) as exc_info:
        zp.backfill_ispartof(
            env="sandbox", kind="dataset", target="santos16", index_concept_doi="10.5072/zenodo.999999",
            config=config, state=state, state_path=state_path, client=bad_client, yes_publish=True,
        )
    assert exc_info.value.status == 400
    assert json.loads(state_path.read_text(encoding="utf-8")) == before_state
    assert pub.record_id in server.drafts  # Edit draft remained open, NOT falsely marked backfilled


def test_z2_backfill_then_sync_is_noop(tmp_path: Path):
    """Z-2: after backfill_ispartof (with server-expanded metadata), the next sync_record produces noop."""
    config = zp.load_zenodo_config()
    state_path = tmp_path / "zenodo_releases.json"
    state = zp.load_zenodo_state(state_path)
    server = FakeInvenioRDMServer()
    client = zp.InvenioRDMClient(
        "https://sandbox.zenodo.org",
        token="fake",
        min_request_interval_s=0.0,
        transport=server.transport,
    )
    files = _make_dummy_bundle(tmp_path, {"README.md": b"v1"})
    base_payload = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": "IHDS Balance - santos16",
            "description": "desc",
            "version": "1.0.0",
            "creators": config["creators"],
            "rights": [{"id": "cc-by-4.0"}],
            "subjects": [{"subject": "balance"}],
            "related_identifiers": [],
        },
    }
    zp.sync_record(
        env="sandbox", kind="dataset", target="santos16", local_files=files, manifest_doc=None,
        record_payload=json.loads(json.dumps(base_payload)), config=config, state=state, state_path=state_path, client=client,
    )
    pub = zp.publish_record(
        env="sandbox", kind="dataset", target="santos16", config=config, state=state, state_path=state_path,
        client=client, yes_publish=True, skip_community=True,
    )
    # Simulate InvenioRDM server-expanded extra read-only fields on the live record
    server.records[pub.record_id]["metadata"]["publisher"] = "Zenodo"
    server.records[pub.record_id]["metadata"]["rights"] = [{"id": "cc-by-4.0", "title": {"en": "CC BY 4.0"}, "icon": "cc-by"}]
    server.records[pub.record_id]["metadata"]["resource_type"] = {"id": "dataset", "title": {"en": "Dataset"}}

    bf = zp.backfill_ispartof(
        env="sandbox", kind="dataset", target="santos16", index_concept_doi="10.5072/zenodo.777777",
        config=config, state=state, state_path=state_path, client=client, yes_publish=True,
    )
    assert bf["action"] == "backfilled"

    # Rebuild local payload WITH the same IsPartOf -> sync_record MUST return noop!
    local_with_index = json.loads(json.dumps(base_payload))
    local_with_index["metadata"]["related_identifiers"].append(
        {"identifier": "10.5072/zenodo.777777", "scheme": "doi", "relation_type": {"id": "ispartof"}}
    )
    res = zp.sync_record(
        env="sandbox", kind="dataset", target="santos16", local_files=files, manifest_doc=None,
        record_payload=local_with_index, config=config, state=state, state_path=state_path, client=client,
    )
    assert res.action == "noop"


def test_z3_rel02_draft_persisted_immediately_and_last_published_preserved(tmp_path: Path):
    """Z-3 & REL-02: new-version draft ID is saved immediately and last_published consumer pin stays intact during draft."""
    from ihds_balance import data as ihds_data

    config = zp.load_zenodo_config()
    state_path = tmp_path / "zenodo_releases.json"
    state = zp.load_zenodo_state(state_path)
    server = FakeInvenioRDMServer()
    client = zp.InvenioRDMClient(
        "https://sandbox.zenodo.org",
        token="fake",
        min_request_interval_s=0.0,
        transport=server.transport,
    )
    files_v1 = _make_dummy_bundle(tmp_path / "v1", {"README.md": b"v1"})
    payload = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": "IHDS Balance - santos16",
            "description": "desc",
            "version": "1.0.0",
            "creators": config["creators"],
            "rights": [{"id": "cc-by-4.0"}],
            "related_identifiers": [],
        },
    }
    zp.sync_record(
        env="sandbox", kind="dataset", target="santos16", local_files=files_v1, manifest_doc=None,
        record_payload=json.loads(json.dumps(payload)), config=config, state=state, state_path=state_path, client=client,
    )
    pub_v1 = zp.publish_record(
        env="sandbox", kind="dataset", target="santos16", config=config, state=state, state_path=state_path,
        client=client, yes_publish=True, skip_community=True,
    )

    # Simulate failure right after POST /versions (during import_files_from_previous)
    def fail_on_import(method: str, url: str, headers: dict[str, str], body: bytes | Path | None, timeout: float):
        if method == "POST" and url.endswith("/actions/files-import"):
            return zp.HTTPResponse(status=500, headers={}, body=b"boom")
        return server.transport(method, url, headers, body, timeout)

    flaky_client = zp.InvenioRDMClient(
        "https://sandbox.zenodo.org",
        token="fake",
        max_retries=0,
        min_request_interval_s=0.0,
        transport=fail_on_import,
    )
    files_v2 = _make_dummy_bundle(tmp_path / "v2", {"README.md": b"v2-updated"})
    with pytest.raises(zp.ZenodoAPIError):
        zp.sync_record(
            env="sandbox", kind="dataset", target="santos16", local_files=files_v2, manifest_doc=None,
            record_payload=json.loads(json.dumps(payload)), config=config, state=state, state_path=state_path, client=flaky_client,
        )
    # Z-3: draft_id WAS saved to disk despite mid-step failure (no orphaned draft!)
    saved = json.loads(state_path.read_text(encoding="utf-8"))["sandbox"]["datasets"]["santos16"]
    assert saved["status"] == "draft" and saved["draft_id"] is not None
    # REL-02: consumer pin resolver STILL returns published v1 while v2 draft is in flight!
    resolved = ihds_data._resolve_published_slot(saved)
    assert resolved["status"] == "published" and resolved["record_id"] == pub_v1.record_id


def test_z4_z5_z6_upload_timeout_and_index_dir_and_cli_unknown_only(tmp_path: Path):
    """Z-4, Z-5, Z-6: default upload_timeout >= 900 s, build_index_bundle refuses user dir without marker, attach-community rejects unknown ID."""
    c = zp.InvenioRDMClient("https://sandbox.zenodo.org", token="fake")
    assert c.upload_timeout >= 900.0

    # Z-6: Refuse to wipe a non-empty user directory even if it only holds README.md
    user_dir = tmp_path / "my_notes"
    user_dir.mkdir()
    (user_dir / "README.md").write_text("user content — do not delete!", encoding="utf-8")
    state = zp.load_zenodo_state(tmp_path / "s.json")
    with pytest.raises(zp.ZenodoSafetyError, match="missing .ihds_index_stage marker"):
        zp.build_index_bundle("sandbox", state, out_dir=user_dir)
    assert (user_dir / "README.md").read_text(encoding="utf-8") == "user content — do not delete!"

    # Z-5: attach-community --only rejects unknown dataset ID cleanly (rc == 2, no traceback)
    rc = cli.main(["attach-community", "--env", "sandbox", "--only", "nonexistent_ds", "--state", str(tmp_path / "s.json")])
    assert rc == 2


def test_audit_2_3_16_prod_admission_sync_integrity_and_index_allowlist(tmp_path: Path):
    """Audit #2 (prod harmonized admission), #3 (interrupted sync & live metadata drift), #16 (exact 7-file index)."""
    import shutil

    config = zp.load_zenodo_config()

    # --- Audit #16: Index staging marker stays on disk for safety, excluded from exact 7-file public allowlist ---
    idx_state = zp.load_zenodo_state(tmp_path / "idx_state.json")
    idx_out = tmp_path / "idx_stage"
    _, _, idx_files_1 = zp.build_index_bundle("sandbox", idx_state, out_dir=idx_out, repo_root=REPO)
    assert (idx_out / ".ihds_index_stage").is_file()
    assert {f.name for f in idx_files_1} == zp.PUBLIC_INDEX_ALLOWLIST
    assert len(idx_files_1) == 7
    assert (idx_out / "protocol_metadata.json").is_file()
    assert json.loads((idx_out / "protocol_metadata.json").read_text(encoding="utf-8")) == json.loads(
        (REPO / "catalog" / "protocol_metadata.json").read_text(encoding="utf-8")
    )
    _, _, idx_files_2 = zp.build_index_bundle("sandbox", idx_state, out_dir=idx_out, repo_root=REPO)
    assert [(f.name, f.sha256) for f in idx_files_1] == [(f.name, f.sha256) for f in idx_files_2]

    # Negative check: missing or malformed protocol_metadata.json raises ZenodoSafetyError and preserves prior bundle
    fake_repo = tmp_path / "fake_repo"
    (fake_repo / "catalog").mkdir(parents=True)
    for fn in ("datasets.json", "harmonization_map.json", "participant_overlap.json", "public_privacy_policy.json"):
        shutil.copy2(REPO / "catalog" / fn, fake_repo / "catalog" / fn)
    shutil.copy2(REPO / "references.bib", fake_repo / "references.bib")
    with pytest.raises(zp.ZenodoSafetyError, match="Missing required protocol metadata"):
        zp.build_index_bundle("sandbox", idx_state, out_dir=idx_out, repo_root=fake_repo)
    assert (idx_out / "protocol_metadata.json").is_file()  # previous staged bundle preserved

    (fake_repo / "catalog" / "protocol_metadata.json").write_text('{"schema_version": "1.1", "datasets": []}', encoding="utf-8")
    with pytest.raises(zp.ZenodoSafetyError, match="Invalid .*protocol_metadata.json"):
        zp.build_index_bundle("sandbox", idx_state, out_dir=idx_out, repo_root=fake_repo)
    assert (idx_out / "protocol_metadata.json").is_file()

    # --- Audit #3: Interrupted sync, live rights tampering, and live relation removal all block publish ---
    state_path = tmp_path / "s3.json"
    state = zp.load_zenodo_state(state_path)
    server = FakeInvenioRDMServer(doi_prefix="10.5072")

    def interrupt_before_files(method: str, url: str, headers: dict[str, str], body: bytes | Path | None, timeout: float):
        if method == "POST" and url.endswith("/files"):
            return zp.HTTPResponse(status=500, headers={}, body=b"interrupted")
        return server.transport(method, url, headers, body, timeout)

    flaky = zp.InvenioRDMClient("https://sandbox.zenodo.org", token="fake", max_retries=0, min_request_interval_s=0.0, transport=interrupt_before_files)
    good_client = zp.InvenioRDMClient("https://sandbox.zenodo.org", token="fake", min_request_interval_s=0.0, transport=server.transport)
    bundle = _make_dummy_bundle(tmp_path / "b3", {"README.md": b"hello", "santos16__trials.parquet": b"pq"})
    payload = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": "IHDS Balance - santos16",
            "publication_date": "2026-12-09",
            "version": "1.0.0",
            "creators": config["creators"],
            "description": "<p>test</p>",
            "rights": [{"id": "cc-by-4.0"}],
            "related_identifiers": [{"scheme": "doi", "identifier": "10.6084/m9.figshare.3394432.v2", "relation_type": {"id": "isderivedfrom"}}],
        },
    }
    with pytest.raises(zp.ZenodoAPIError):
        zp.sync_record(
            env="sandbox", kind="dataset", target="santos16", local_files=bundle, manifest_doc=None,
            record_payload=json.loads(json.dumps(payload)), config=config, state=state, state_path=state_path, client=flaky,
        )
    # Persisted intended_files + sync_complete=False blocks publish with ZERO publish HTTP calls!
    pub_calls_before = sum(1 for m, u in server.calls if m == "POST" and u.endswith("/actions/publish"))
    with pytest.raises(zp.ZenodoSafetyError, match="incomplete sync state"):
        zp.publish_record(
            env="sandbox", kind="dataset", target="santos16", config=config, state=state, state_path=state_path,
            client=good_client, yes_publish=True, skip_community=True,
        )
    assert sum(1 for m, u in server.calls if m == "POST" and u.endswith("/actions/publish")) == pub_calls_before

    # Safe resumption completes sync cleanly
    resumed = zp.sync_record(
        env="sandbox", kind="dataset", target="santos16", local_files=bundle, manifest_doc=None,
        record_payload=json.loads(json.dumps(payload)), config=config, state=state, state_path=state_path, client=good_client,
    )
    assert resumed.action == "updated_draft" and state["sandbox"]["datasets"]["santos16"]["sync_complete"] is True
    did = str(resumed.draft_id)

    # Live rights tampering (cc-by-4.0 -> cc0-1.0) MUST block publish with ZERO publish calls!
    server.drafts[did]["metadata"]["rights"] = [{"id": "cc0-1.0"}]
    with pytest.raises(zp.ZenodoSafetyError, match="live metadata fingerprint mismatch"):
        zp.publish_record(
            env="sandbox", kind="dataset", target="santos16", config=config, state=state, state_path=state_path,
            client=good_client, yes_publish=True, skip_community=True,
        )
    assert sum(1 for m, u in server.calls if m == "POST" and u.endswith("/actions/publish")) == pub_calls_before

    # Restore rights, then remove an upstream relation -> MUST also block publish with ZERO publish calls!
    server.drafts[did]["metadata"]["rights"] = [{"id": "cc-by-4.0"}]
    server.drafts[did]["metadata"]["related_identifiers"] = []
    with pytest.raises(zp.ZenodoSafetyError, match="live metadata fingerprint mismatch"):
        zp.publish_record(
            env="sandbox", kind="dataset", target="santos16", config=config, state=state, state_path=state_path,
            client=good_client, yes_publish=True, skip_community=True,
        )
    assert sum(1 for m, u in server.calls if m == "POST" and u.endswith("/actions/publish")) == pub_calls_before

    # Restore relation -> publish now succeeds!
    server.drafts[did]["metadata"]["related_identifiers"] = payload["metadata"]["related_identifiers"]
    pub_ok = zp.publish_record(
        env="sandbox", kind="dataset", target="santos16", config=config, state=state, state_path=state_path,
        client=good_client, yes_publish=True, skip_community=True,
    )
    assert pub_ok.record_id == did

    # --- Audit #2: Production harmonized admission blocks synthetic/non-publishable/incomplete/mismatched lineage ---
    mini_copy = tmp_path / "mini_copy"
    shutil.copytree(REPO / "tests" / "fixtures" / "mini_harmonized", mini_copy)
    readme_before = (mini_copy / "README.md").exists()
    # 2a. Synthetic fixture fails prod CLI dry-run and does not touch README.md
    rc_mini = cli.main(["sync-zenodo", "--env", "prod", "--harmonized", "--harmonized-dir", str(mini_copy), "--dry-run"])
    assert rc_mini == 1
    assert (mini_copy / "README.md").exists() == readme_before

    # 2b. Diagnostic non-publishable bundle or missing signal/CSV rejected by collect_harmonized_bundle(env='prod')
    mini_doc = json.loads((mini_copy / "metadata.json").read_text(encoding="utf-8"))
    mini_doc["publishable"] = False
    (mini_copy / "metadata.json").write_text(json.dumps(mini_doc), encoding="utf-8")
    with pytest.raises(zp.ZenodoSafetyError, match="publishable=False"):
        zp.collect_harmonized_bundle(harmonized_dir=mini_copy, env="prod", ensure_readme=False)
    mini_doc["publishable"] = True
    (mini_copy / "metadata.json").write_text(json.dumps(mini_doc), encoding="utf-8")
    # mini_harmonized intentionally lacks com_signals.parquet -> prod collector MUST reject!
    with pytest.raises(zp.ZenodoSafetyError, match="missing required deliverable"):
        zp.collect_harmonized_bundle(harmonized_dir=mini_copy, env="prod", ensure_readme=False)

    # 2c. Per-input lineage binding: authorized 1-dataset map succeeds; 1 wrong constituent hash fails!
    pub_dir = tmp_path / "pub_exp" / "santos16"
    pub_dir.mkdir(parents=True)
    (pub_dir / "santos16__trials.parquet").write_bytes(b"real-trials-bytes")
    trials_dig = zp.hash_file(pub_dir / "santos16__trials.parquet")
    exp_manifest = {"dataset": "santos16", "resources": {"trials": {"path": "santos16__trials.parquet", "sha256": trials_dig.sha256}}}
    (pub_dir / "metadata.json").write_text(json.dumps(exp_manifest), encoding="utf-8")
    meta_dig = zp.hash_file(pub_dir / "metadata.json")
    hmap_1 = tmp_path / "hmap_1.json"
    hmap_1.write_text(json.dumps({"datasets": {"santos16": {}}}), encoding="utf-8")
    env_st = {
        "datasets": {
            "santos16": {
                "status": "published",
                "version_doi": "10.5281/zenodo.24955414",
                "files": {
                    "metadata.json": {"sha256": meta_dig.sha256},
                    "santos16__trials.parquet": {"sha256": trials_dig.sha256},
                },
            }
        }
    }
    valid_h_manifest = {
        "dataset": "ihds_balance_harmonized",
        "stage": "harmonization",
        "release_tier": "harmonized",
        "publishable": True,
        "git_dirty": False,
        "derived_from_datasets": ["santos16"],
        "input_lineage": {
            "santos16": {
                "manifest_sha256": meta_dig.sha256,
                "resources_sha256": {"trials": trials_dig.sha256},
            }
        },
    }
    zp.verify_harmonized_constituent_digests(
        valid_h_manifest, env_st, public_exports_root=tmp_path / "pub_exp", harmonization_map_path=hmap_1
    )
    bad_lineage = json.loads(json.dumps(valid_h_manifest))
    bad_lineage["input_lineage"]["santos16"]["resources_sha256"]["trials"] = "0" * 64
    with pytest.raises(zp.ZenodoSafetyError, match="input_lineage SHA-256 mismatch"):
        zp.verify_harmonized_constituent_digests(
            bad_lineage, env_st, public_exports_root=tmp_path / "pub_exp", harmonization_map_path=hmap_1
        )


def test_codex_4_14_15_16_17_18_publish_and_validation_guards(tmp_path: Path) -> None:
    """Codex #4, #14, #15, #16, #17, #18: harmonized lineage gate, strict parity, fingerprint stability, atomic index, edit reconcile, public caveats."""
    import shutil

    import duckdb

    from ihds_balance import integration as ihds_int

    config = zp.load_zenodo_config(REPO / zp.DEFAULT_CONFIG_REL)

    # --- #4: Legacy v1.0.0 exemption is noop-only (including README) & new-style checks full consumed resources ---
    pub_dir = tmp_path / "pub4" / "santos16"
    pub_dir.mkdir(parents=True)
    (pub_dir / "santos16__trials.parquet").write_bytes(b"trials-v1")
    (pub_dir / "santos16__signals.parquet").write_bytes(b"signals-v1")
    t_dig = zp.hash_file(pub_dir / "santos16__trials.parquet")
    s_dig = zp.hash_file(pub_dir / "santos16__signals.parquet")
    exp_m = {
        "dataset": "santos16",
        "resources": {
            "trials": {"path": "santos16__trials.parquet", "sha256": t_dig.sha256},
            "signals": {"path": "santos16__signals.parquet", "sha256": s_dig.sha256},
        },
    }
    (pub_dir / "metadata.json").write_text(json.dumps(exp_m), encoding="utf-8")
    m_dig = zp.hash_file(pub_dir / "metadata.json")
    hmap_req = tmp_path / "hmap_req.json"
    hmap_req.write_text(json.dumps({"harmonized_datasets": {"santos16": {"grain": "trial", "cop": {"resource": "signals"}}}}), encoding="utf-8")

    h_legacy_dir = tmp_path / "h_legacy"
    h_legacy_dir.mkdir()
    legacy_manifest = {
        "dataset": "ihds_balance_harmonized",
        "stage": "harmonization",
        "release_tier": "harmonized",
        "publishable": True,
        "git_dirty": False,
        "derived_from_datasets": ["santos16"],
    }
    (h_legacy_dir / "metadata.json").write_text(json.dumps(legacy_manifest), encoding="utf-8")
    (h_legacy_dir / "README.md").write_text("v1.0.0 exact readme\n", encoding="utf-8")
    hm_dig = zp.hash_file(h_legacy_dir / "metadata.json")
    hr_dig = zp.hash_file(h_legacy_dir / "README.md")
    h_files = [hm_dig, hr_dig]
    h_payload = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": "IHDS Balance - Harmonized",
            "publication_date": "2026-12-09",
            "version": "1.0.0",
            "creators": config["creators"],
            "description": "<p>v1</p>",
            "rights": [{"id": "cc-by-4.0"}],
            "related_identifiers": [{"scheme": "doi", "identifier": "10.5281/zenodo.24955414", "relation_type": {"id": "isderivedfrom"}}],
        },
    }
    h_cfp = zp.compute_content_fingerprint(h_files, legacy_manifest)
    h_mfp = zp.compute_metadata_fingerprint(h_payload)
    env_st4 = {
        "datasets": {
            "santos16": {
                "status": "published",
                "version_doi": "10.5281/zenodo.24955414",
                "files": {
                    "metadata.json": {"sha256": m_dig.sha256},
                    "santos16__trials.parquet": {"sha256": t_dig.sha256},
                    "santos16__signals.parquet": {"sha256": s_dig.sha256},
                },
            }
        },
        "harmonized": {
            "status": "published",
            "version": "1.0.0",
            "record_id": "24983199",
            "version_doi": "10.5281/zenodo.24983199",
            "concept_doi": "10.5281/zenodo.24983198",
            "content_fingerprint": h_cfp,
            "metadata_fingerprint": h_mfp,
            "files": {
                "metadata.json": {"sha256": hm_dig.sha256},
                "README.md": {"sha256": hr_dig.sha256},
            },
        },
    }
    # 4a. Exact unchanged v1.0.0 passes verification AND sync_record returns noop
    zp.verify_harmonized_constituent_digests(
        legacy_manifest, env_st4, public_exports_root=tmp_path / "pub4", harmonization_map_path=hmap_req, harmonized_dir=h_legacy_dir
    )
    st4_full = {"prod": env_st4, "sandbox": {}}
    res_noop = zp.sync_record(
        env="prod", kind="harmonized", target="harmonized", local_files=h_files, manifest_doc=legacy_manifest,
        record_payload=json.loads(json.dumps(h_payload)), config=config, state=st4_full, state_path=None, client=None, dry_run=True,
    )
    assert res_noop.action == "noop"

    # 4b. Changing contributor DOI on legacy v1.0.0 manifest MUST refuse to edit or mint v1.0.1!
    h_payload_new_doi = json.loads(json.dumps(h_payload))
    h_payload_new_doi["metadata"]["related_identifiers"][0]["identifier"] = "10.5281/zenodo.99999999"
    with pytest.raises(zp.ZenodoSafetyError, match="legacy manifest lacking 'input_lineage'"):
        zp.sync_record(
            env="prod", kind="harmonized", target="harmonized", local_files=h_files, manifest_doc=legacy_manifest,
            record_payload=h_payload_new_doi, config=config, state=st4_full, state_path=None, client=None, dry_run=True,
        )

    # 4c. Changing README.md invalidates the frozen v1.0.0 exemption!
    (h_legacy_dir / "README.md").write_text("tampered readme\n", encoding="utf-8")
    with pytest.raises(zp.ZenodoSafetyError, match="lacks per-input 'input_lineage'"):
        zp.verify_harmonized_constituent_digests(
            legacy_manifest, env_st4, public_exports_root=tmp_path / "pub4", harmonization_map_path=hmap_req, harmonized_dir=h_legacy_dir
        )

    # 4d. New-style manifest omitting required COP 'signals' resource MUST fail!
    partial_lineage = {
        **legacy_manifest,
        "input_lineage": {"santos16": {"manifest_sha256": m_dig.sha256, "resources_sha256": {"trials": t_dig.sha256}}},
    }
    with pytest.raises(zp.ZenodoSafetyError, match="omits required consumed resource.*signals"):
        zp.verify_harmonized_constituent_digests(
            partial_lineage, env_st4, public_exports_root=tmp_path / "pub4", harmonization_map_path=hmap_req
        )

    # --- #15 / C-1: Exporter Git commit / repo-wide policy_sha256 are volatile; per-dataset rules_applied or Parquet bytes alter fingerprint ---
    b15 = _make_dummy_bundle(tmp_path / "b15", {"santos16__trials.parquet": b"pq1"})
    man_a = {
        "dataset": "santos16",
        "duckdb_version": "1.2.0",
        "toolkit_version": "0.2.0",
        "source_semantics_sha256": "s" * 64,
        "qc_reasons_sha256": "r" * 64,
        "public_export_provenance": {
            "exporter_git_commit": "aaaa111",
            "exporter_git_dirty": False,
            "exporter_sha256": "1" * 64,
            "policy_sha256": "p" * 64,
            "rules_applied": [{"resource": "trials", "column": "date", "action": "drop"}],
        },
    }
    man_b = json.loads(json.dumps(man_a))
    man_b["duckdb_version"] = "1.3.0"
    man_b["toolkit_version"] = "0.3.0"
    man_b["source_semantics_sha256"] = "t" * 64
    man_b["qc_reasons_sha256"] = "u" * 64
    man_b["public_export_provenance"]["exporter_git_commit"] = "bbbb222"
    man_b["public_export_provenance"]["exporter_git_dirty"] = True
    man_b["public_export_provenance"]["exporter_sha256"] = "2" * 64
    man_b["public_export_provenance"]["policy_sha256"] = "q" * 64
    assert zp.compute_content_fingerprint(b15, man_a) == zp.compute_content_fingerprint(b15, man_b)
    man_rule = json.loads(json.dumps(man_a))
    man_rule["public_export_provenance"]["rules_applied"].append({"resource": "trials", "column": "age", "action": "coarsen_int_years"})
    assert zp.compute_content_fingerprint(b15, man_a) != zp.compute_content_fingerprint(b15, man_rule)
    b15_mod = _make_dummy_bundle(tmp_path / "b15_mod", {"santos16__trials.parquet": b"pq2"})
    assert zp.compute_content_fingerprint(b15, man_a) != zp.compute_content_fingerprint(b15_mod, man_a)

    # --- #16: Failed Index rebuild preserves all 6 existing local files byte-for-byte ---
    idx_dir = tmp_path / "idx_atomic"
    sbx_state = zp.load_zenodo_state(tmp_path / "s16.json")
    zp.build_index_bundle("sandbox", sbx_state, out_dir=idx_dir, repo_root=REPO)
    before_bytes = {p.name: p.read_bytes() for p in idx_dir.iterdir() if p.is_file()}
    assert len(before_bytes) == 8  # 7 public files + .ihds_index_stage
    with pytest.raises(zp.ZenodoSafetyError, match="Cannot build complete"):
        zp.build_index_bundle("prod", sbx_state, out_dir=idx_dir, repo_root=REPO, require_complete=True)
    after_bytes = {p.name: p.read_bytes() for p in idx_dir.iterdir() if p.is_file()}
    assert after_bytes == before_bytes

    # --- #17: Ambiguous edit-draft publish reconciles ONLY when live public metadata matches intended fingerprint ---
    s17_path = tmp_path / "s17.json"
    st17 = zp.load_zenodo_state(s17_path)
    srv = FakeInvenioRDMServer(doi_prefix="10.5072")
    c_ok = zp.InvenioRDMClient("https://sandbox.zenodo.org", token="fake", min_request_interval_s=0.0, transport=srv.transport)
    b17 = _make_dummy_bundle(tmp_path / "b17", {"README.md": b"r", "santos16__trials.parquet": b"pq"})
    p17 = {
        "access": {"record": "public", "files": "public"},
        "files": {"enabled": True},
        "metadata": {
            "resource_type": {"id": "dataset"},
            "title": "IHDS Balance - santos16",
            "publication_date": "2026-12-09",
            "version": "1.0.0",
            "creators": config["creators"],
            "description": "<p>old description</p>",
            "rights": [{"id": "cc-by-4.0"}],
            "related_identifiers": [],
        },
    }
    zp.sync_record(
        env="sandbox", kind="dataset", target="santos16", local_files=b17, manifest_doc=None,
        record_payload=json.loads(json.dumps(p17)), config=config, state=st17, state_path=s17_path, client=c_ok,
    )
    pub17 = zp.publish_record(
        env="sandbox", kind="dataset", target="santos16", config=config, state=st17, state_path=s17_path,
        client=c_ok, yes_publish=True, skip_community=True,
    )
    # Create metadata-only edit draft
    p17_new = json.loads(json.dumps(p17))
    p17_new["metadata"]["description"] = "<p>updated description</p>"
    zp.sync_record(
        env="sandbox", kind="dataset", target="santos16", local_files=b17, manifest_doc=None,
        record_payload=p17_new, config=config, state=st17, state_path=s17_path, client=c_ok,
    )
    assert st17["sandbox"]["datasets"]["santos16"]["edit_mode"] == "metadata_only"

    # Case 17a: Discard draft on server + return 500 on publish -> live record still has OLD metadata -> MUST FAIL!
    def discard_and_500(method: str, url: str, headers: dict[str, str], body: bytes | Path | None, timeout: float):
        if method == "POST" and url.endswith("/actions/publish"):
            srv.drafts.pop(pub17.record_id, None)
            return zp.HTTPResponse(status=500, headers={}, body=b"timeout")
        return srv.transport(method, url, headers, body, timeout)

    c_discard = zp.InvenioRDMClient("https://sandbox.zenodo.org", token="fake", max_retries=0, min_request_interval_s=0.0, transport=discard_and_500)
    with pytest.raises(zp.ZenodoError, match="public metadata fingerprint mismatch"):
        zp.publish_record(
            env="sandbox", kind="dataset", target="santos16", config=config, state=st17, state_path=s17_path,
            client=c_discard, yes_publish=True, skip_community=True,
        )
    assert st17["sandbox"]["datasets"]["santos16"]["status"] == "draft"  # local state preserved!

    # Case 17b: Re-create edit draft, commit on server + return 500 -> live record has NEW metadata -> MUST SUCCEED!
    srv.drafts[pub17.record_id] = json.loads(json.dumps(srv.records[pub17.record_id]))
    srv.drafts[pub17.record_id]["metadata"]["description"] = "<p>updated description</p>"

    def commit_and_500(method: str, url: str, headers: dict[str, str], body: bytes | Path | None, timeout: float):
        if method == "POST" and url.endswith("/actions/publish"):
            srv.transport(method, url, headers, body, timeout)  # actually commits edit
            return zp.HTTPResponse(status=500, headers={}, body=b"lost response")
        return srv.transport(method, url, headers, body, timeout)

    c_commit = zp.InvenioRDMClient("https://sandbox.zenodo.org", token="fake", max_retries=0, min_request_interval_s=0.0, transport=commit_and_500)
    pub_rec = zp.publish_record(
        env="sandbox", kind="dataset", target="santos16", config=config, state=st17, state_path=s17_path,
        client=c_commit, yes_publish=True, skip_community=True,
    )
    assert pub_rec.record_id == pub17.record_id
    assert st17["sandbox"]["datasets"]["santos16"]["status"] == "published"

    # --- #14: Strict validation catches swapped modality flags and single-cell CSV corruption ---
    mini_m = tmp_path / "mini_14"
    shutil.copytree(REPO / "tests" / "fixtures" / "mini_harmonized", mini_m)
    # 14a. Corrupt one non-key CSV cell (cop_sd_ap) -> MUST fail typed column parity
    csv_p = mini_m / "features.csv"
    csv_lines = csv_p.read_text(encoding="utf-8").splitlines()
    hdr = csv_lines[0].split(",")
    sd_idx = hdr.index("cop_sd_ap")
    row1 = csv_lines[1].split(",")
    row1[sd_idx] = "9999999.0"
    csv_lines[1] = ",".join(row1)
    csv_p.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    checks_csv = ihds_int.validate_release(mini_m, strict=True, profile="harmonization")
    failed_csv = {c.name: c.observed for c in checks_csv if not c.ok}
    assert any("full typed column parity" in k and "cop_sd_ap" in v for k, v in failed_csv.items()), failed_csv

    # 14b. Flip has_cop on one COP-bearing record -> MUST fail exact record_id set parity
    mini_f = tmp_path / "mini_14b"
    shutil.copytree(REPO / "tests" / "fixtures" / "mini_harmonized", mini_f)
    con = duckdb.connect()
    rec_pq = mini_f / "records.parquet"
    con.execute(
        f"COPY (SELECT * REPLACE (CASE WHEN record_id = (SELECT min(record_id) FROM read_parquet('{rec_pq}')) "
        f"THEN FALSE ELSE has_cop END AS has_cop) FROM read_parquet('{rec_pq}')) TO '{rec_pq}.new' (FORMAT PARQUET)"
    )
    con.close()
    (mini_f / "records.parquet.new").replace(rec_pq)
    checks_flag = ihds_int.validate_release(mini_f, strict=True, profile="harmonization")
    failed_flag = {c.name: c.observed for c in checks_flag if not c.ok}
    assert any("cop_signals exact record_id set" in k for k in failed_flag), failed_flag

    # --- #18: Boari21 & Santos16 caveats clearly distinguish private integration from public Parquet ---
    cat = json.loads((REPO / "catalog" / "datasets.json").read_text(encoding="utf-8"))
    by_id = {d["id"]: d for d in cat["datasets"]}
    for ds_id in ("boari21", "santos16"):
        caveat_blob = " ".join(by_id[ds_id].get("known_qc_caveats") or [])
        assert "Option-A public export" in caveat_blob and "dropped" in caveat_blob


def test_claude_c1_c3_c4_c8_fingerprint_reexport_index_privacy_and_retries(tmp_path: Path):
    """Regression tests for Claude C-1, C-3, C-4, and C-8."""
    # --- C-3: Re-exported metadata.json (new exported_utc only) still passes constituent verification via content_fingerprint ---
    pub_root = tmp_path / "pub_c3"
    ds_dir = pub_root / "santos16"
    ds_dir.mkdir(parents=True)
    pq = ds_dir / "santos16__trials.parquet"
    pq.write_bytes(b"PARQUET_BYTES_FIXED")
    man_pub = {
        "dataset": "santos16",
        "exported_utc": "2026-12-01T00:00:00Z",
        "resources": {"trials": {"path": "santos16__trials.parquet"}},
        "public_export_provenance": {"policy_sha256": "a" * 64, "rules_applied": []},
    }
    meta_p = ds_dir / "metadata.json"
    meta_p.write_text(json.dumps(man_pub), encoding="utf-8")
    pub_t_dig = zp.hash_file(pq)
    pub_m_dig = zp.hash_file(meta_p)
    pub_fp = zp.compute_content_fingerprint([pub_t_dig, pub_m_dig], man_pub)

    # Simulate a fresh local re-export with updated exported_utc and policy_sha256 only
    man_re = json.loads(json.dumps(man_pub))
    man_re["exported_utc"] = "2026-12-09T12:00:00Z"
    man_re["public_export_provenance"]["policy_sha256"] = "b" * 64
    meta_p.write_text(json.dumps(man_re), encoding="utf-8")
    re_m_dig = zp.hash_file(meta_p)
    assert re_m_dig.sha256 != pub_m_dig.sha256

    hmap_p = tmp_path / "hmap_c3.json"
    hmap_p.write_text(json.dumps({"harmonized_datasets": {"santos16": {"trials_table": "trials"}}}), encoding="utf-8")
    env_st = {
        "datasets": {
            "santos16": {
                "status": "published",
                "version_doi": "10.5281/zenodo.999",
                "content_fingerprint": pub_fp,
                "files": {
                    "santos16__trials.parquet": {"sha256": pub_t_dig.sha256, "size": pub_t_dig.size},
                    "metadata.json": {"sha256": pub_m_dig.sha256, "size": pub_m_dig.size},
                },
            }
        }
    }
    harm_man = {
        "dataset": "ihds_balance_harmonized",
        "stage": "harmonization",
        "release_tier": "harmonized",
        "publishable": True,
        "git_dirty": False,
        "derived_from_datasets": ["santos16"],
        "input_lineage": {
            "santos16": {
                "manifest_sha256": re_m_dig.sha256,
                "resources_sha256": {"trials": pub_t_dig.sha256},
            }
        },
    }
    # Should succeed because Parquet bytes + canonical manifest content_fingerprint match published Zenodo state
    zp.verify_harmonized_constituent_digests(
        harm_man, env_st, public_exports_root=pub_root, harmonization_map_path=hmap_p
    )
    # Tampering a non-volatile field (rules_applied) MUST still fail
    man_bad = json.loads(json.dumps(man_re))
    man_bad["public_export_provenance"]["rules_applied"] = [{"column": "age", "action": "drop"}]
    meta_p.write_text(json.dumps(man_bad), encoding="utf-8")
    with pytest.raises(zp.ZenodoSafetyError, match="content_fingerprint differ"):
        zp.verify_harmonized_constituent_digests(
            harm_man, env_st, public_exports_root=pub_root, harmonization_map_path=hmap_p
        )

    # --- C-4 / R-7: Index bundle passes structural privacy gate (no rare-cell counts, singleton lists, or clinical overlap terms) ---
    idx_out = tmp_path / "idx_c4"
    st_c4 = zp.load_zenodo_state(tmp_path / "st_c4.json")
    zp.build_index_bundle("sandbox", st_c4, out_dir=idx_out, repo_root=REPO)
    pol_text = (idx_out / "public_privacy_policy.json").read_text(encoding="utf-8")
    ds_text = (idx_out / "datasets.json").read_text(encoding="utf-8")
    ov_text = (idx_out / "participant_overlap.json").read_text(encoding="utf-8")
    for label, rx in zp._INDEX_FORBIDDEN_DISCLOSURE_RES:
        assert rx.search(pol_text) is None, f"Index policy tripped structural privacy gate {label}"
    assert "parkinsonism" not in ds_text.lower()
    assert "parkinsonism" not in ov_text.lower()
    assert "parkinsonism" not in pol_text.lower()
    # Structured policy rules must remain intact
    pol_obj = json.loads(pol_text)
    assert any(r["dataset"] == "santos16" and r["column"] == "nationality" and r["action"] == "drop" for r in pol_obj["rules"])

    # --- R-3 / R-9: State lock lives outside state dir and touched_slot merge prevents lost updates ---
    st_race_path = tmp_path / "race_dir" / "zenodo_releases.json"
    st_a = zp.load_zenodo_state(st_race_path)
    st_b = zp.load_zenodo_state(st_race_path)
    st_b["sandbox"]["datasets"]["santos16"] = {"status": "published", "record_id": "10"}
    zp.save_zenodo_state(st_b, st_race_path, touched_slot=("sandbox", "dataset", "santos16"))
    st_a["sandbox"]["datasets"]["boari21"] = {"status": "draft", "draft_id": "20"}
    zp.save_zenodo_state(st_a, st_race_path, touched_slot=("sandbox", "dataset", "boari21"))
    merged = zp.load_zenodo_state(st_race_path)
    assert merged["sandbox"]["datasets"]["santos16"]["record_id"] == "10"
    assert merged["sandbox"]["datasets"]["boari21"]["draft_id"] == "20"
    assert not list((tmp_path / "race_dir").glob("*.lock"))  # R-9: lock is in temp dir, not repo

    # --- R-5: load_zenodo_config enforces exact HTTPS hostname, token_env, and doi_prefix per environment ---
    bad_cfg_p = tmp_path / "bad_cfg.json"
    bad_cfg = zp.load_zenodo_config()
    bad_cfg["environments"]["sandbox"]["base_url"] = "https://zenodo.org"
    bad_cfg_p.write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(zp.ZenodoSafetyError, match="sandbox.zenodo.org"):
        zp.load_zenodo_config(bad_cfg_p)
    bad_cfg2 = zp.load_zenodo_config()
    bad_cfg2["environments"]["prod"]["base_url"] = "http://zenodo.org"
    bad_cfg_p.write_text(json.dumps(bad_cfg2), encoding="utf-8")
    with pytest.raises(zp.ZenodoSafetyError, match="https://zenodo.org"):
        zp.load_zenodo_config(bad_cfg_p)

    # --- C-8: Non-idempotent POSTs do not retry on 5xx, and Retry-After is capped at 120 s (and parses HTTP-date) ---
    calls: list[tuple[str, str]] = []
    sleeps: list[float] = []

    def transport_502(method: str, url: str, headers: dict[str, str], body: object, timeout: float) -> zp.HTTPResponse:
        calls.append((method, url))
        return zp.HTTPResponse(status=502, headers={}, body=b"bad gateway")

    client = zp.InvenioRDMClient(
        "https://sandbox.zenodo.org",
        token="fake",
        max_retries=3,
        min_request_interval_s=0.0,
        transport=transport_502,
        sleep_fn=sleeps.append,
    )
    for fn in (
        lambda: client.edit_published_record("1"),
        lambda: client.reserve_doi("1"),
        lambda: client.import_files_from_previous("1"),
        lambda: client.init_draft_files("1", ["a.parquet"]),
        lambda: client.add_record_to_community("1", "comm"),
        lambda: client.accept_request("req1"),
    ):
        calls.clear()
        with pytest.raises(zp.ZenodoAPIError):
            fn()
        assert len(calls) == 1, f"Non-idempotent POST retried on 502: {calls}"

    assert zp._parse_retry_after("99999", default=2.0) == 120.0
    assert zp._parse_retry_after("0.1", default=2.0) == 1.0
    assert zp._parse_retry_after("Wed, 21 Oct 2099 07:28:00 GMT", default=2.0) == 120.0
    assert zp._parse_retry_after("Wed, 21 Oct 2000 07:28:00 GMT", default=2.0) == 1.0



