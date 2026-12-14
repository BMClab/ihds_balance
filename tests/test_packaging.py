"""Tests verifying wheel packaging, registry snapshot parity, CLI help, and non-checkout fallback."""

from __future__ import annotations

import hashlib
import importlib.resources as importlib_resources
import json
import tomllib
from pathlib import Path
from unittest import mock

import pytest

from ihds_balance import _resources, cli, confidence, data, integration, query


def test_packaged_registry_matches_root_catalog_byte_for_byte() -> None:
    """Prevent silent drift between root catalog/references.bib and packaged src/ihds_balance/_registry/."""
    root = integration.repo_root()
    pkg_dir = importlib_resources.files("ihds_balance._registry")

    for name in _resources.PACKAGED_REGISTRY_FILES:
        src_path = root / (Path(name) if name == "references.bib" else (Path("catalog") / name))
        assert src_path.is_file(), f"Missing source registry file: {src_path}"
        pkg_file = pkg_dir.joinpath(name)
        assert pkg_file.is_file(), f"Missing packaged registry file: {name}"
        assert pkg_file.read_bytes() == src_path.read_bytes(), (
            f"Packaged registry file src/ihds_balance/_registry/{name} differs from {src_path}. "
            "Sync src/ihds_balance/_registry/ after editing catalog/ or references.bib."
        )

    import ihds_balance

    pyproj = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    ver = pyproj["project"]["version"]
    assert ihds_balance.__version__ == ver

    # P-8: verify CITATION.cff and README.md citation stay synchronized with pyproject.toml version
    cff_text = (root / "CITATION.cff").read_text(encoding="utf-8")
    assert f'version: "{ver}"' in cff_text or f"version: {ver}" in cff_text
    readme_text = (root / "README.md").read_text(encoding="utf-8")
    assert f"v{ver}" in readme_text or f"version = {{{ver}}}" in readme_text


def test_non_bundled_catalog_files_valid_schema() -> None:
    """P-12: verify non-bundled catalog JSON registries parse cleanly and contain required top-level keys."""
    import json

    root = integration.repo_root()
    expected = {
        "public_privacy_policy.json": ("schema_version", "rules"),
        "qc_reasons.json": ("schema_version", "tags"),
        "source_semantics.json": ("schema_version", "datasets"),
        "zenodo_config.json": ("environments", "creators", "community_slug"),
    }
    for fname, req_keys in expected.items():
        path = root / "catalog" / fname
        assert path.is_file(), f"Missing catalog file {path}"
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(doc, dict)
        for k in req_keys:
            assert k in doc and doc[k], f"{fname} missing non-empty required key {k!r}"


def test_invalid_ihds_repo_root_and_partial_checkout_raise(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never silently fall back to wheel snapshots when IHDS_REPO_ROOT is invalid or checkout is partial."""
    monkeypatch.setenv("IHDS_REPO_ROOT", str(tmp_path / "does_not_exist"))
    with pytest.raises(FileNotFoundError, match="IHDS_REPO_ROOT"):
        _resources.optional_repo_root()

    # Valid datasets.json in checkout, but missing harmonization_map.json -> must raise, NOT silently mix wheel!
    (tmp_path / "catalog").mkdir()
    (tmp_path / "catalog" / "datasets.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("IHDS_REPO_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Registry file missing in repository checkout"):
        _resources.read_registry_text("harmonization_map.json")


def test_public_api_and_cli_help_work_without_repo_checkout(tmp_path, monkeypatch) -> None:
    """Simulate a standalone wheel install outside any git checkout."""
    # Isolate from a harmonized release cached on this machine (signal-domain checks are then "not_assessed")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty-cache"))
    with mock.patch.object(_resources, "optional_repo_root", return_value=None):
        ds_all = data.list_datasets()
        assert ds_all.height == 26
        assert {"instruction_class", "foot_placement_class", "stance_width_category"} <= set(ds_all.columns)
        ds_harm = data.list_datasets(harmonized_only=True)
        assert ds_harm.height == 17

        txt = query.cite("santos16")
        assert "`santos16`" in txt
        assert "10.5281/zenodo.25021565" in txt

        bib = query.export_bibtex(["santos16", "boari21"], include_methods=["quijoux21"])
        assert "ihds_balance_harmonized" in bib
        assert "quijoux2021review" in bib

        ct = confidence.dataset_confidence_table(data=None, harmonized_only=True)
        assert ct.height == 17
        by_ds = {r["dataset"]: r for r in ct.iter_rows(named=True)}
        assert by_ds["santos16"]["signal_domain_concern"] == "not_assessed"
        assert by_ds["santos16"]["metadata_domain_concern"] == "not_assessed"
        assert by_ds["funato16"]["coordinate_domain_concern"] == "major_concerns"
        assert by_ds["audiffren16"]["independence_domain_concern"] == "major_concerns"

    # CLI --help works cleanly outside a checkout; maintainer subcommands exit 2 with a clear message
    with mock.patch.object(integration, "repo_root", side_effect=FileNotFoundError("no checkout")):
        with pytest.raises(SystemExit) as exc:
            cli.main(["--help"])
        assert exc.value.code == 0
        assert cli.main(["export-public"]) == 2


def test_notebook_assets_wheel_in_sync_with_src_and_registry() -> None:
    """E-2: Ensure the committed notebook-assets/*.whl matches src/ihds_balance/ byte-for-byte."""
    import zipfile

    root = integration.repo_root()
    pyproj = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    ver = pyproj["project"]["version"]
    whl_path = root / "notebook-assets" / f"ihds_balance-{ver}-py3-none-any.whl"
    assert whl_path.is_file(), f"Missing committed notebook wheel: {whl_path}"

    digest = hashlib.sha256(whl_path.read_bytes()).hexdigest()
    asset = Path("notebook-assets", "sha256", digest, whl_path.name)
    assert (root / asset).read_bytes() == whl_path.read_bytes()
    url = f"https://raw.githubusercontent.com/BMClab/ihds_balance/main/{asset.as_posix()}#sha256={digest}"
    for example in (root / "examples").glob("0*.py"):
        header = example.read_text(encoding="utf-8").split("# ///\n", 1)[0]
        assert f'"ihds_balance @ {url}"' in header, example
    for version in ("0.2.0", "0.3.0"):
        assert (root / "notebook-assets" / f"ihds_balance-{version}-py3-none-any.whl").is_file()

    src_root = root / "src" / "ihds_balance"
    expected_members: dict[str, bytes] = {}
    for p in sorted(src_root.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        rel = f"ihds_balance/{p.relative_to(src_root).as_posix()}"
        expected_members[rel] = p.read_bytes()

    with zipfile.ZipFile(whl_path) as zf:
        prod = json.loads((root / "catalog" / "zenodo_releases.json").read_text(encoding="utf-8"))["prod"]
        metadata = zf.read(f"ihds_balance-{ver}.dist-info/METADATA").decode()
        assert f"Project-URL: DatasetIndex, https://doi.org/{prod['index']['version_doi']}" in metadata.splitlines()
        wheel_members = {
            name: zf.read(name)
            for name in zf.namelist()
            if name.startswith("ihds_balance/") and not name.endswith("/")
        }

    assert set(wheel_members) == set(expected_members), (
        f"Wheel member mismatch vs src/ihds_balance/ "
        f"(extra={sorted(set(wheel_members) - set(expected_members))}, "
        f"missing={sorted(set(expected_members) - set(wheel_members))}). "
        "Rebuild with: uv build --wheel --out-dir dist/wheels && cp dist/wheels/ihds_balance-*.whl notebook-assets/"
    )
    drifted = [k for k in sorted(expected_members) if wheel_members[k] != expected_members[k]]
    assert not drifted, (
        f"notebook-assets wheel is out of sync with src/ihds_balance/ on {drifted}. "
        "Rebuild with: uv build --wheel --out-dir dist/wheels && cp dist/wheels/ihds_balance-*.whl notebook-assets/"
    )


def test_pinned_harmonized_doi_and_record_id_consistent_across_repo() -> None:
    """E-11: Verify the pinned Harmonized record ID & DOI in catalog/zenodo_releases.json match all repo references."""
    import json

    root = integration.repo_root()
    rel = json.loads((root / "catalog" / "zenodo_releases.json").read_text(encoding="utf-8"))
    harm = rel["prod"]["harmonized"]
    rec_id = str(harm["record_id"])
    ver_doi = str(harm["version_doi"])
    assert rec_id in ver_doi

    for rel_path in (
        "pyproject.toml",
        "CITATION.cff",
        "README.md",
        ".github/workflows/ci.yml",
        "src/ihds_balance/data.py",
        "scripts/download_harmonized.py",
    ):
        txt = (root / rel_path).read_text(encoding="utf-8")
        assert rec_id in txt, f"Pinned Harmonized record_id {rec_id!r} missing from {rel_path}"

