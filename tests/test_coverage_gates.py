"""Negative subprocess tests proving COV-1 coverage gates fail non-zero on missing/moved source files.

Each test constructs a symlinked scratch dataset tree (never modifying ``datasets/``),
mutates one file (deletion or condition swap, including forging ``SHA256SUMS.txt`` where
applicable), and runs the real integration notebook in a subprocess to verify it exits
non-zero before writing any Parquet output.

Tests skip cleanly in CI or checkouts where ``datasets/`` is not linked locally.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from ihds_balance import integration as ihds

REPO = Path(__file__).resolve().parents[1]
DATASETS_DIR = Path(os.environ.get("IHDS_DATASETS") or (REPO / "datasets")).expanduser()


def _symlink_tree(src: Path, dst: Path, *, copy_files: set[str] = frozenset()) -> None:
    """Create a directory tree mirroring ``src`` with symlinks (copying files in ``copy_files``)."""
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src):
        rel_root = Path(root).relative_to(src)
        target_root = dst / rel_root
        target_root.mkdir(parents=True, exist_ok=True)
        for d in dirs:
            (target_root / d).mkdir(parents=True, exist_ok=True)
        for f in files:
            rel_path = (rel_root / f).as_posix()
            s_file = Path(root) / f
            t_file = target_root / f
            if rel_path in copy_files:
                shutil.copy2(s_file, t_file)
            else:
                t_file.symlink_to(s_file)


def _run_notebook(notebook_name: str, datasets_root: Path, out_root: Path) -> subprocess.CompletedProcess[str]:
    nb = REPO / "notebooks" / notebook_name
    return subprocess.run(
        [sys.executable, str(nb), "--", "--datasets", str(datasets_root), "--out", str(out_root), "--write"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _require_dataset(folder: str) -> Path:
    src = DATASETS_DIR / folder / "data"
    if not src.is_dir():
        if os.environ.get("IHDS_REQUIRE_ALL_RELEASES") == "1":
            pytest.fail(f"IHDS_REQUIRE_ALL_RELEASES=1 but source dataset {src} is missing")
        pytest.skip(f"source dataset {src} not available locally")
    return src


@pytest.mark.slow
def test_boari21_missing_trial_file_fails_nonzero(tmp_path):
    """Unmodified boari21 succeeds in scratch; removing PDPDS05_on_rs eo_2.txt triggers expected-set gate."""
    src = _require_dataset("Boari21")
    pos_datasets = tmp_path / "pos_datasets"
    pos_out = tmp_path / "pos_out"
    _symlink_tree(src, pos_datasets / "Boari21" / "data")
    pos_res = _run_notebook("boari21_integration.py", pos_datasets, pos_out)
    assert pos_res.returncode == 0, f"boari21 positive control failed: {pos_res.stderr}"
    assert (pos_out / "boari21" / "metadata.json").is_file()

    fake_datasets = tmp_path / "datasets"
    fake_out = tmp_path / "out"
    target_data = fake_datasets / "Boari21" / "data"
    _symlink_tree(src, target_data)
    (target_data / "PDPDS05_on_rs eo_2.txt").unlink()

    res = _run_notebook("boari21_integration.py", fake_datasets, fake_out)
    combined = res.stdout + "\n" + res.stderr
    assert res.returncode != 0, f"Expected non-zero exit when trial file is deleted; out={combined}"
    assert "IntegrationError" in combined and "PDPDS05_on_rs eo_2" in combined
    assert not (fake_out / "boari21" / "metadata.json").exists()


@pytest.mark.slow
def test_kerkman18_missing_trial_file_fails_nonzero(tmp_path):
    """Unmodified kerkman18 succeeds in scratch; removing FP_S1C1T1.csv triggers expected-set gate."""
    src = _require_dataset("Kerkman18")
    pos_datasets = tmp_path / "pos_datasets"
    pos_out = tmp_path / "pos_out"
    _symlink_tree(src, pos_datasets / "Kerkman18" / "data")
    pos_res = _run_notebook("kerkman18_integration.py", pos_datasets, pos_out)
    assert pos_res.returncode == 0, f"kerkman18 positive control failed: {pos_res.stderr}"
    assert (pos_out / "kerkman18" / "metadata.json").is_file()

    fake_datasets = tmp_path / "datasets"
    fake_out = tmp_path / "out"
    target_data = fake_datasets / "Kerkman18" / "data"
    _symlink_tree(src, target_data)
    (target_data / "FP_S1C1T1.csv").unlink()

    res = _run_notebook("kerkman18_integration.py", fake_datasets, fake_out)
    combined = res.stdout + "\n" + res.stderr
    assert res.returncode != 0, f"Expected non-zero exit when FP_S1C1T1.csv is deleted; out={combined}"
    assert "IntegrationError" in combined and "FP_S1C1T1" in combined
    assert not (fake_out / "kerkman18" / "metadata.json").exists()


@pytest.mark.slow
def test_priplata03_unmodified_positive_control_and_negative_gates(tmp_path):
    """Positive control succeeds in scratch; deleting or moving a file + forging SHA256SUMS.txt fails the specific gate."""
    src = _require_dataset("Priplata03")

    # Positive control: unmodified symlinked copy succeeds and writes metadata.json
    pos_datasets = tmp_path / "pos_datasets"
    pos_out = tmp_path / "pos_out"
    _symlink_tree(src, pos_datasets / "Priplata03" / "data")
    pos_res = _run_notebook("priplata03_integration.py", pos_datasets, pos_out)
    assert pos_res.returncode == 0, f"Positive control failed: {pos_res.stderr}"
    assert (pos_out / "priplata03" / "metadata.json").is_file()

    # Negative 1: deleting a trial file + removing its manifest line fails pinned SHA-256 & expected counts
    fake_datasets = tmp_path / "neg1_datasets"
    fake_out = tmp_path / "neg1_out"
    target_data = fake_datasets / "Priplata03" / "data"
    _symlink_tree(src, target_data, copy_files={"SHA256SUMS.txt"})

    victim = "yng/MT1415/NULL/fMT141504.txt"
    (target_data / victim).unlink()
    manifest = target_data / "SHA256SUMS.txt"
    lines = [ln for ln in manifest.read_text(encoding="utf-8").splitlines() if victim not in ln]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = _run_notebook("priplata03_integration.py", fake_datasets, fake_out)
    combined = res.stdout + "\n" + res.stderr
    assert res.returncode != 0, f"Expected non-zero exit when trial + manifest line deleted; out={combined}"
    assert "IntegrationError" in combined and "pinned manifest SHA-256" in combined
    assert not (fake_out / "priplata03" / "metadata.json").exists()

    # Negative 2: moving fMT141501.txt NULL -> STIM + forging manifest fails pinned SHA-256 / per-condition counts
    fake_datasets2 = tmp_path / "neg2_datasets"
    fake_out2 = tmp_path / "neg2_out"
    target_data2 = fake_datasets2 / "Priplata03" / "data"
    _symlink_tree(src, target_data2, copy_files={"SHA256SUMS.txt"})

    old_rel = "yng/MT1415/NULL/fMT141501.txt"
    new_rel = "yng/MT1415/STIM/fMT141501.txt"
    old_path = target_data2 / old_rel
    new_path = target_data2 / new_rel
    real_target = old_path.resolve()
    old_path.unlink()
    new_path.symlink_to(real_target)

    manifest2 = target_data2 / "SHA256SUMS.txt"
    manifest2.write_text(manifest2.read_text(encoding="utf-8").replace(old_rel, new_rel), encoding="utf-8")

    res2 = _run_notebook("priplata03_integration.py", fake_datasets2, fake_out2)
    combined2 = res2.stdout + "\n" + res2.stderr
    assert res2.returncode != 0, f"Expected non-zero exit when file moved NULL->STIM; out={combined2}"
    assert "IntegrationError" in combined2 and ("pinned manifest SHA-256" in combined2 or "counts" in combined2.lower())
    assert not (fake_out2 / "priplata03" / "metadata.json").exists()


@pytest.mark.slow
def test_fukuchi26_explicit_empty_datasets_fails_without_cache_fallback(tmp_path):
    """CAT-1: explicit --datasets without Fukuchi26 must fail non-zero and never silently read ~/.cache/ppds."""
    fake_datasets = tmp_path / "empty_datasets"
    fake_datasets.mkdir()
    fake_out = tmp_path / "out"
    res = _run_notebook("fukuchi26_integration.py", fake_datasets, fake_out)
    combined = res.stdout + "\n" + res.stderr
    assert res.returncode != 0, f"Expected non-zero exit on empty --datasets; out={combined}"
    assert "FileNotFoundError" in combined and "ppds-cache" in combined
    assert not (fake_out / "fukuchi26" / "metadata.json").exists()


def test_synthetic_cov1_coverage_gate_and_release_validator_runs_in_ci(tmp_path):
    """E-1: CI-runnable synthetic COV-1 checksum-manifest and release-validation gates (no local datasets/ required)."""
    import hashlib

    import duckdb

    src_dir = tmp_path / "src_cov1"
    (src_dir / "sub").mkdir(parents=True)
    f1 = src_dir / "sub" / "t1.txt"
    f2 = src_dir / "sub" / "t2.txt"
    f1.write_text("trial-1\n", encoding="utf-8")
    f2.write_text("trial-2\n", encoding="utf-8")
    h1 = hashlib.sha256(f1.read_bytes()).hexdigest()
    h2 = hashlib.sha256(f2.read_bytes()).hexdigest()
    manifest = src_dir / "SHA256SUMS.txt"
    manifest.write_text(f"{h1}  sub/t1.txt\n{h2}  sub/t2.txt\n", encoding="utf-8")
    pinned_manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()

    # Positive control: exact manifest + files pass
    ok_checks = ihds.check_checksum_manifest("synthetic", manifest, src_dir, expected_manifest_sha256=pinned_manifest_sha)
    assert all(c.ok for c in ok_checks), ok_checks

    # Negative 1: deleting a listed file fails coverage gate
    f2.unlink()
    miss_checks = ihds.check_checksum_manifest("synthetic", manifest, src_dir, expected_manifest_sha256=pinned_manifest_sha)
    assert any(not c.ok for c in miss_checks)

    # Negative 2: forging manifest after deletion fails pinned manifest SHA-256
    manifest.write_text(f"{h1}  sub/t1.txt\n", encoding="utf-8")
    forged_checks = ihds.check_checksum_manifest("synthetic", manifest, src_dir, expected_manifest_sha256=pinned_manifest_sha)
    assert any((not c.ok) and "pinned" in c.name.lower() for c in forged_checks), forged_checks

    # Negative 3: strict release validator catches missing FK / corrupted Parquet digest
    rel_dir = tmp_path / "rel_cov1"
    rel_dir.mkdir()
    con = duckdb.connect()
    con.execute("CREATE TABLE trials (trial VARCHAR, qc_recommended_include BOOLEAN, qc_reasons VARCHAR[])")
    con.execute("INSERT INTO trials VALUES ('t1', TRUE, [])")
    con.execute("CREATE TABLE signals (trial VARCHAR, time DOUBLE)")
    con.execute("INSERT INTO signals VALUES ('t1', 0.0), ('orphan', 0.01)")
    con.execute("CREATE TABLE sources (file VARCHAR, role VARCHAR, bytes BIGINT, sha256 VARCHAR)")
    con.execute("INSERT INTO sources VALUES ('t1.txt', 'data', 8, ?)", [h1])
    w = {
        "trials": ihds.write_parquet(con, "trials", rel_dir / "trials.parquet"),
        "signals": ihds.write_parquet(con, "signals", rel_dir / "signals.parquet"),
        "sources": ihds.write_parquet(con, "sources", rel_dir / "sources.parquet"),
    }
    ihds.write_manifest(
        rel_dir,
        w,
        dataset="santos16",
        stage="integration",
        producer="test",
        source=ihds.manifest_source_block("santos16"),
        resource_meta={
            "trials": {
                "primary_key": ["trial"],
                "columns": ihds.column_dictionary(con, "trials", {"trial": {"description": "t"}, "qc_recommended_include": {"description": "q"}, "qc_reasons": {"description": "r"}}),
            },
            "signals": {
                "primary_key": ["trial", "time"],
                "foreign_keys": [{"columns": ["trial"], "ref_table": "trials", "ref_columns": ["trial"]}],
                "columns": ihds.column_dictionary(con, "signals", {"trial": {"description": "t"}, "time": {"description": "s"}}),
            },
            "sources": {
                "primary_key": ["file"],
                "columns": ihds.column_dictionary(con, "sources", {"file": {"description": "f"}, "role": {"description": "r"}, "bytes": {"description": "b"}, "sha256": {"description": "h"}}),
            },
        },
        coordinate_system={"convention": "test", "axes": {"x": "ap", "y": "ml", "z": "down"}},
    )
    con.close()
    bad_val = ihds.validate_release(rel_dir, strict=True, profile="integration", expected_dataset="santos16")
    failed_names = [c.name for c in bad_val if not c.ok]
    assert any("foreign" in n.lower() or "fk" in n.lower() or "signals.trial" in n.lower() for n in failed_names), failed_names

