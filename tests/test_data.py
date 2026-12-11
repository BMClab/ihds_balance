"""Tests for ihds_balance.data (release-pinned loaders, cache, manifest validation, and SO(3) frames)."""

from __future__ import annotations

import hashlib
import io
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
import pytest

from ihds_balance import data as ihds_data
from ihds_balance import integration as ihds
from ihds_balance import signal_processing as sp


def test_list_datasets_catalog_counts() -> None:
    df_all = ihds_data.list_datasets()
    assert df_all.height == 26
    expected_cols = {
        "dataset",
        "in_harmonized",
        "license_spdx",
        "zenodo_record_id",
        "zenodo_version_doi",
        "zenodo_concept_doi",
        "size_mb",
        "protocol_scope",
        "instruction_class",
        "instruction_evidence",
        "foot_placement_class",
        "stance_width_category",
        "arms_position",
        "footwear",
        "foot_heel_distance_cm",
        "foot_distance_landmark",
        "foot_angle_deg",
        "foot_angle_reference",
        "visual_target",
        "instruction_summary",
        "foot_placement_summary",
        "condition_notes",
        "primary_source",
    }
    assert expected_cols <= set(df_all.columns)
    assert df_all.schema["foot_heel_distance_cm"] == pl.Float64
    assert df_all.schema["foot_angle_deg"] == pl.Float64
    assert df_all.schema["n_files"] == pl.Int64
    assert df_all.schema["in_harmonized"] == pl.Boolean
    for non_null_col in (
        "zenodo_record_id",
        "protocol_scope",
        "instruction_class",
        "instruction_evidence",
        "foot_placement_class",
        "stance_width_category",
        "foot_distance_landmark",
        "foot_angle_reference",
        "arms_position",
        "footwear",
        "primary_source",
    ):
        assert df_all.filter(pl.col(non_null_col).is_null()).height == 0, f"Null in {non_null_col}"

    santos = df_all.filter(pl.col("dataset") == "santos16").row(0, named=True)
    assert santos["instruction_class"] == "still_as_possible"
    assert santos["foot_heel_distance_cm"] == 10.0
    assert santos["foot_angle_deg"] == 20.0

    priplata = df_all.filter(pl.col("dataset") == "priplata03").row(0, named=True)
    assert priplata["foot_heel_distance_cm"] == 8.0
    assert priplata["foot_angle_deg"] == 40.0
    assert priplata["footwear"] == "on_insoles"

    df_harm = ihds_data.list_datasets(harmonized_only=True)
    assert df_harm.height == 17
    assert df_harm.filter(~pl.col("in_harmonized")).height == 0


def test_default_cache_dir_respects_xdg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    p = ihds_data.default_cache_dir("24983199")
    assert p == tmp_path / "xdg" / "ihds_balance" / "zenodo" / "24983199"


def test_load_harmonized_local_pinned() -> None:
    root = ihds.repo_root()
    if not (root / "data" / "harmonized" / "metadata.json").is_file():
        pytest.skip("Local data/harmonized not materialized")

    ds = ihds_data.load_harmonized()
    assert ds.info.source_kind == "local"
    assert ds.info.record_id == "25021565"
    assert ds.info.version_doi == "10.5281/zenodo.25021565"
    assert ds.info.matches_pinned is True
    assert ds.subjects.height == 747
    assert ds.records.height == 5313
    assert ds.features.height == 5313

    rids = ds.records.select("record_id").head(2).to_series().to_list()
    sig = ds.signals("cop", lazy=False, record_ids=rids)
    assert isinstance(sig, pl.DataFrame)
    assert set(sig.select("record_id").unique().to_series().to_list()) == set(rids)


def test_load_dataset_synthetic_tier_and_unknown_guards(tmp_path: Path) -> None:
    # Always runs even in CI without local data/public_exports/!
    fake_priv = tmp_path / "copied_priv"
    fake_priv.mkdir()
    (fake_priv / "metadata.json").write_text(json.dumps({"dataset": "santos16", "release_tier": "integrated"}), encoding="utf-8")
    with pytest.raises(ValueError, match="private-tier manifest"):
        ihds_data.load_dataset("santos16", source=fake_priv)

    # Synthetic checkout private data/integrated/ path guard works even from a non-checkout wheel install
    fake_repo = tmp_path / "repo"
    (fake_repo / "catalog").mkdir(parents=True)
    (fake_repo / "catalog" / "datasets.json").write_text("{}", encoding="utf-8")
    priv_dir = fake_repo / "data" / "integrated" / "santos16"
    priv_dir.mkdir(parents=True)
    (priv_dir / "metadata.json").write_text(json.dumps({"dataset": "santos16"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to load private integrated tier"):
        ihds_data.load_dataset("santos16", source=priv_dir)

    with pytest.raises(ValueError, match="Unknown dataset"):
        ihds_data.load_dataset("nonexistent99")


def test_load_dataset_local_pinned_tier_and_identity_guards() -> None:
    root = ihds.repo_root()
    if not (root / "data" / "public_exports" / "santos16" / "metadata.json").is_file():
        pytest.skip("Local data/public_exports/santos16 not materialized")

    ds = ihds_data.load_dataset("santos16")
    assert ds.info.source_kind == "local"
    assert ds.dataset_id == "santos16"
    assert ds.info.matches_pinned is True
    trials = ds.table("trials", lazy=False)
    assert isinstance(trials, pl.DataFrame) and trials.height > 0

    with pytest.raises(ValueError, match="Refusing to load private integrated tier"):
        ihds_data.load_dataset("santos16", source=root / "data" / "integrated" / "santos16")

    boari_dir = root / "data" / "public_exports" / "boari21"
    if (boari_dir / "metadata.json").is_file():
        with pytest.raises(ValueError, match="belongs to dataset 'boari21'"):
            ihds_data.load_dataset("santos16", source=boari_dir)


def test_download_zenodo_file_atomic_verified_and_unknown_table_rejected(tmp_path: Path) -> None:
    payload = b'{"hello": "ihds_balance"}'
    md5_hex = hashlib.md5(payload).hexdigest()
    sha_hex = hashlib.sha256(payload).hexdigest()
    meta = {"size": len(payload), "md5": md5_hex, "sha256": sha_hex}
    dest = tmp_path / "metadata.json"

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    with mock.patch("ihds_balance.data._urlopen", return_value=_FakeResp(payload)) as m_open:
        out = ihds_data._download_zenodo_file("24983199", "metadata.json", dest, expected_meta=meta)
        assert out == dest
        assert dest.read_bytes() == payload
        assert m_open.call_count == 1

        out2 = ihds_data._download_zenodo_file("24983199", "metadata.json", dest, expected_meta=meta)
        assert out2 == dest
        assert m_open.call_count == 1

    # Corrupted download fails verification and cleans up .part file
    dest_bad = tmp_path / "bad.json"
    with mock.patch("ihds_balance.data._urlopen", return_value=_FakeResp(b"corrupted")):
        with pytest.raises(RuntimeError, match="Checksum/size verification failed"):
            ihds_data._download_zenodo_file("24983199", "bad.json", dest_bad, expected_meta=meta)
    assert not dest_bad.exists()
    assert list(tmp_path.glob("*.part*")) == []

    # Unknown requested file rejected cleanly
    with pytest.raises(ValueError, match="unknown release file"):
        ihds_data._download_release_files("24983199", {"metadata.json": meta}, tmp_path, only_files=["bogus.parquet"])


def test_interleave_address_families_alternates_starting_with_resolver_choice() -> None:
    v6 = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (f"2001:db8::{i}", 443, 0, 0)) for i in (1, 2, 3)]
    v4 = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (f"192.0.2.{i}", 443)) for i in (1, 2)]
    ordered = ihds_data._interleave_address_families(v6 + v4)
    assert [info[4][0] for info in ordered] == ["2001:db8::1", "192.0.2.1", "2001:db8::2", "192.0.2.2", "2001:db8::3"]
    assert ihds_data._interleave_address_families([]) == []


def test_create_connection_fails_over_past_dead_addresses_quickly() -> None:
    """A black-holed or refusing first address must cost at most the per-address connect timeout."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed:
        closed.bind(("127.0.0.1", 0))
        refused = closed.getsockname()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        live = server.getsockname()
        infos = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", 9)),  # RFC 5737 TEST-NET-1: never routed
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", refused),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", live),
        ]
        with mock.patch("ihds_balance.data.socket.getaddrinfo", return_value=infos):
            t0 = time.monotonic()
            sock = ihds_data._create_connection_with_fallback(("zenodo.test", 443), 30.0, connect_timeout=0.5)
            elapsed = time.monotonic() - t0
        with sock:
            assert sock.getpeername() == live
            assert sock.gettimeout() == 30.0
        assert elapsed < 5

        with mock.patch("ihds_balance.data.socket.getaddrinfo", return_value=infos[1:2]):
            with pytest.raises(OSError):
                ihds_data._create_connection_with_fallback(("zenodo.test", 443), 30.0, connect_timeout=0.5)


def test_data_module_imports_without_ssl() -> None:
    """Pyodide < 314 (browser notebooks) lacks ssl by default; importing must still work, without the HTTPS fallback."""
    assert ihds_data._FALLBACK_HANDLERS, "HTTPS fallback should be active when ssl is available"
    code = (
        "import sys; sys.modules['ssl'] = None\n"
        "import ihds_balance.data as d\n"
        "assert d._FALLBACK_HANDLERS == (), d._FALLBACK_HANDLERS\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr


def test_download_reports_progress_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"x" * 2_500_000
    files_meta = {"signals.parquet": {"size": len(payload)}}

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    monkeypatch.setattr(ihds_data, "_PROGRESS_INTERVAL_S", 0.0)
    with mock.patch("ihds_balance.data._urlopen", side_effect=lambda *a, **k: _FakeResp(payload)) as m_open:
        ihds_data._download_release_files("777", files_meta, tmp_path / "cache")
        err = capsys.readouterr().err
        assert "1 of 1 file(s) of Zenodo record 777 are not in the local cache; downloading 2.5 MB" in err
        assert "Downloading signals.parquet (2.5 MB) from Zenodo record 777" in err
        assert "signals.parquet: 1.0 MB of 2.5 MB (42%)" in err
        assert "signals.parquet: done, 2.5 MB" in err

        # Already cached and verified: no download and no output
        ihds_data._download_release_files("777", files_meta, tmp_path / "cache")
        assert m_open.call_count == 1
        assert capsys.readouterr().err == ""

        ihds_data._download_zenodo_file("777", "quiet.dat", tmp_path / "quiet.dat", progress=False)
        assert capsys.readouterr().err == ""


@pytest.mark.parametrize("target_frame", sorted(sp.RHS_PRESETS))
def test_to_frame_exact_so3_rotation_and_ap_only_nulls(target_frame: str) -> None:
    grf = pl.DataFrame(
        {
            "record_id": ["r1", "r1"],
            "sample": [0, 1],
            "grf_ml": [1.5, -2.0],
            "grf_ap": [3.0, 4.5],
            "grf_v": [700.0, 695.0],
        }
    )
    rot_df = ihds_data.to_frame(grf, target_frame, modality="grf")
    assert isinstance(rot_df, pl.DataFrame)
    assert {"grf_x", "grf_y", "grf_z", "grf_frame"} <= set(rot_df.columns)
    assert "grf_ml" not in rot_df.columns
    assert rot_df["grf_frame"].to_list() == [target_frame, target_frame]

    R = sp.rotation_matrix_between("ml_ap_v_rhs", target_frame)
    src = np.column_stack([grf["grf_ml"].to_numpy(), grf["grf_ap"].to_numpy(), grf["grf_v"].to_numpy()])
    expected = src @ R.T
    got = np.column_stack([rot_df["grf_x"].to_numpy(), rot_df["grf_y"].to_numpy(), rot_df["grf_z"].to_numpy()])
    np.testing.assert_allclose(got, expected, atol=1e-12)

    cop = pl.DataFrame(
        {
            "record_id": ["funato", "santos"],
            "sample": [0, 0],
            "cop_ml": [None, 5.0],
            "cop_ap": [12.0, -3.0],
        }
    )
    cop_rot = ihds_data.to_frame(cop.lazy(), target_frame, modality="cop").collect()
    for row_idx, axis in enumerate(("x", "y", "z")):
        val_funato = cop_rot[f"cop_{axis}"][0]
        if abs(R[row_idx, 0]) > 1e-12:
            assert val_funato is None
        else:
            expected_val = float(R[row_idx, 1] * 12.0)
            assert val_funato is not None
            assert np.isclose(val_funato, expected_val, atol=1e-12)


def test_check_local_against_pinned_warns_on_mismatch(tmp_path: Path) -> None:
    mpath = tmp_path / "metadata.json"
    mpath.write_text(json.dumps({"changed": True}), encoding="utf-8")
    pinned = {"version_doi": "10.5281/zenodo.24983199", "files": {"metadata.json": {"sha256": "0" * 64}}}
    with pytest.warns(UserWarning, match="differs from pinned Zenodo release"):
        matched = ihds_data._check_local_against_pinned(tmp_path, pinned, "harmonized")
    assert matched is False

    # Passing an integrated release directory to load_harmonized() MUST raise ValueError
    wrong_dir = tmp_path / "integrated_santos16"
    wrong_dir.mkdir()
    (wrong_dir / "metadata.json").write_text(
        json.dumps({"stage": "integration", "release_tier": "public_export", "dataset": "santos16"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not a harmonized IHDS Balance release"):
        ihds_data.load_harmonized(source=wrong_dir)


def test_tk07_same_size_modified_local_file_is_not_marked_pinned(tmp_path: Path) -> None:
    """TK-07: a same-size changed local file (e.g. README or Parquet) must fail matches_pinned check."""
    meta_bytes = json.dumps({"dataset": "santos16", "release_tier": "public_export"}).encode("utf-8")
    readme_orig = b"Hello world 1234"
    readme_mod = b"Hello world 9999"  # identical length!
    assert len(readme_orig) == len(readme_mod)

    (tmp_path / "metadata.json").write_bytes(meta_bytes)
    (tmp_path / "README.md").write_bytes(readme_orig)
    pinned = {
        "version_doi": "10.5281/zenodo.24955414",
        "files": {
            "metadata.json": {"size": len(meta_bytes), "sha256": hashlib.sha256(meta_bytes).hexdigest()},
            "README.md": {"size": len(readme_orig), "sha256": hashlib.sha256(readme_orig).hexdigest()},
        },
    }
    assert ihds_data._check_local_against_pinned(tmp_path, pinned, "public_export:santos16") is True

    # Modify README.md keeping exact byte size -> MUST warn and return False
    (tmp_path / "README.md").write_bytes(readme_mod)
    with pytest.warns(UserWarning, match="failed pinned checksum verification"):
        matched = ihds_data._check_local_against_pinned(tmp_path, pinned, "public_export:santos16")
    assert matched is False


def test_c7_c10_size_only_entry_missing_metadata_key_and_path_containment(tmp_path: Path) -> None:
    """C-7 & C-10: size-only entry verifies by size, missing metadata.json in files_meta doesn't KeyError, path traversal blocked."""
    f = tmp_path / "only.dat"
    f.write_bytes(b"abcde")
    assert ihds_data._verify_file_against_entry(f, {"size": 5}) is True
    assert ihds_data._verify_file_against_entry(f, {"size": 6}) is False

    # Missing metadata.json entry in files_meta must not raise KeyError
    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    with mock.patch("ihds_balance.data._urlopen", return_value=_FakeResp(b"abcde")) as m_open:
        ihds_data._download_release_files("123", {"only file.dat": {"size": 5}}, tmp_path / "dl")
        called_url = m_open.call_args[0][0].full_url
        assert "only%20file.dat" in called_url

    # Path traversal containment guard (Audit #15: portable across POSIX & Windows)
    with pytest.raises(ValueError, match="escapes local release directory"):
        ihds_data._safe_local_resource_path(tmp_path, "../escape.parquet")
    abs_outside = str((tmp_path.parent / "outside.parquet").resolve())
    with pytest.raises(ValueError, match="absolute or empty"):
        ihds_data._safe_local_resource_path(tmp_path, abs_outside)
    # Leading-slash POSIX-style path must also be rejected on every platform
    with pytest.raises(ValueError):
        ihds_data._safe_local_resource_path(tmp_path, "/etc/passwd")


def test_audit_9_unmatched_local_release_has_content_verified_false() -> None:
    """Audit #9: a failed pinned digest must yield matches_pinned=False AND content_verified=False."""
    mini = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "mini_harmonized"
    with pytest.warns(UserWarning, match="differs from pinned Zenodo release"):
        h = ihds_data.load_harmonized(source=mini)
    assert h.info.matches_pinned is False
    assert h.info.content_verified is False


def test_emscripten_remote_parquet_and_signals_pushdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pyodide/Emscripten remote reads fall back to DuckDB Release.table() with record_id pushdown."""
    mini = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "mini_harmonized"
    with pytest.warns(UserWarning, match="differs from pinned Zenodo release"):
        h_local = ihds_data.load_harmonized(source=mini)
    sample_rid = str(h_local.records["record_id"][0])
    expected_cop = h_local.signals("cop", lazy=False, record_ids=[sample_rid])

    # Construct a HarmonizedDataset pretending local_root=None (remote) with a large-byte manifest entry
    meta = dict(h_local.release.metadata)
    res_copy = {k: dict(v) for k, v in meta["resources"].items()}
    res_copy["features"]["bytes"] = 5_000_000  # force >= SMALL_FILE_THRESHOLD_BYTES branch

    class _RemoteProxy:
        metadata = {**meta, "resources": res_copy}

        def table(self, name: str, *, connection: object = None) -> object:
            return h_local.release.table(name, connection=connection)

        def table_names(self) -> list[str]:
            return h_local.release.table_names()

        def lazyframe(self, name: str) -> object:
            raise AssertionError("lazyframe() must not be called under emscripten")

    monkeypatch.setattr(ihds_data.sys, "platform", "emscripten")
    h_remote = ihds_data.HarmonizedDataset(_RemoteProxy(), h_local.info, local_root=None)  # type: ignore[arg-type]
    assert h_remote.features.height == h_local.features.height
    got_cop = h_remote.signals("cop", lazy=False, record_ids=[sample_rid])
    assert got_cop.shape == expected_cop.shape
    assert got_cop["record_id"].unique().to_list() == [sample_rid]
    empty_cop = h_remote.signals("cop", lazy=False, record_ids=[])
    assert empty_cop.height == 0
    assert empty_cop.columns == expected_cop.columns


def test_claude_a1_a2_local_download_rejection_and_symlink_support(tmp_path: Path) -> None:
    """Claude A-1 (source='local' + download=True raises ValueError) & A-2 (symlinked Parquet files allowed)."""
    with pytest.raises(ValueError, match="source='local' cannot be combined with download=True"):
        ihds_data.load_harmonized(source="local", download=True)
    with pytest.raises(ValueError, match="source='local' cannot be combined with download=True"):
        ihds_data.load_dataset("santos16", source="local", download=True)

    # A-2: Symlinked Parquet inside release directory must pass _safe_local_resource_path
    ext_dir = tmp_path / "bulk_storage"
    ext_dir.mkdir()
    real_pq = ext_dir / "records.parquet"
    real_pq.write_bytes(b"parquet-bytes")
    rel_dir = tmp_path / "release"
    rel_dir.mkdir()
    link_pq = rel_dir / "records.parquet"
    link_pq.symlink_to(real_pq)
    resolved = ihds_data._safe_local_resource_path(rel_dir, "records.parquet")
    assert resolved == link_pq and resolved.read_bytes() == b"parquet-bytes"
    # Lexical '..' traversal and drive-qualified paths are still blocked
    with pytest.raises(ValueError, match="escapes local release directory"):
        ihds_data._safe_local_resource_path(rel_dir, "../bulk_storage/records.parquet")
    with pytest.raises(ValueError, match="drive-qualified"):
        ihds_data._safe_local_resource_path(rel_dir, "C:records.parquet")


def test_claude_a2_a6_chained_to_frame_and_scalar_record_id() -> None:
    """A-2: Chained to_frame respects existing frame column; A-6: bare string record_ids works."""
    sig = pl.DataFrame({"record_id": ["r1", "r2"], "cop_ml": [3.5, -1.0], "cop_ap": [23.5, 4.0]})
    direct = ihds_data.to_frame(sig, "ap_ml_down_rhs", modality="cop")
    step1 = ihds_data.to_frame(sig, "ap_left_up_rhs", modality="cop")
    chained = ihds_data.to_frame(step1, "ap_ml_down_rhs", modality="cop")
    assert np.allclose(chained["cop_x"].to_numpy(), direct["cop_x"].to_numpy())
    assert np.allclose(chained["cop_y"].to_numpy(), direct["cop_y"].to_numpy())
    assert np.allclose(chained["cop_z"].to_numpy(), direct["cop_z"].to_numpy())
    with pytest.raises(ValueError, match="disagrees with existing cop_frame"):
        ihds_data.to_frame(step1, "ap_ml_down_rhs", modality="cop", from_frame="ml_ap_v_rhs")

    # A-6: bare string record_ids in HarmonizedDataset.signals() must not split into characters
    mini = ihds.repo_root() / "tests" / "fixtures" / "mini_harmonized"
    with pytest.warns(UserWarning, match="differs from pinned Zenodo release"):
        h = ihds_data.load_harmonized(source=mini)
    rid0 = str(h.records["record_id"][0])
    sub = h.signals("cop", lazy=False, record_ids=rid0)
    assert isinstance(sub, pl.DataFrame) and sub.height > 0 and sub["record_id"].unique().to_list() == [rid0]

