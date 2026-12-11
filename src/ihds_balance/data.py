"""Release-pinned data access, local disk caching, and SO(3) frame conversion for ``ihds_balance``.

Loads the published Harmonized Standing Balance release (``10.5281/zenodo.25021565``) and
any of the 26 integrated public releases directly from local directories, a version-pinned
disk cache (``$XDG_CACHE_HOME/ihds_balance/zenodo/<record_id>/``), or Zenodo via ``readdata``.

Handles Zenodo's upstream ``< 256 KiB`` suffix-range ``Content-Range`` bug transparently by
streaming small metadata tables through ``readdata.Release.open_resource()``.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import sys
import time
import urllib.parse
import urllib.request
import uuid
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import duckdb
import polars as pl
from readdata import Release

from ihds_balance import _resources
from ihds_balance import signal_processing as sp

ZENODO_BASE = "https://zenodo.org"
DEFAULT_HARMONIZED_RECORD_ID = "25021565"
SMALL_FILE_THRESHOLD_BYTES = 262_144
_DOWNLOAD_CHUNK_BYTES = 1 << 20  # 1 MiB
# Per-address TCP connect limit: an unreachable IPv6 (or IPv4) route costs seconds instead of the
# OS default (~75 s per address on macOS), and the other address family is tried next (RFC 8305).
_CONNECT_TIMEOUT_S = 10.0
_READ_TIMEOUT_S = 180.0
# Minimum interval between progress lines printed to stderr while a download runs
_PROGRESS_INTERVAL_S = 10.0
# Only cache mtime+size hashes for large files (>= 16 MiB); smaller files are always hashed directly
# so same-size edits within the same filesystem timestamp tick are never missed (TK-07 + C-8).
_HASH_CACHE_MIN_BYTES = 16 << 20
_HASH_CACHE_MEM: dict[tuple[str, int, int, int, int], tuple[str, str]] = {}


def _resolve_published_slot(slot: Any) -> dict[str, Any]:
    """REL-02: Return the last-published consumer view if a slot has an in-flight draft."""
    if not isinstance(slot, Mapping):
        return {}
    if slot.get("status") != "published" and isinstance(slot.get("last_published"), Mapping):
        return dict(slot["last_published"])
    return dict(slot)


def _load_prod_releases(repo_root: Path | None = None) -> dict[str, Any]:
    raw_prod = _resources.read_registry_json("zenodo_releases.json", repo_root=repo_root)["prod"]
    out = dict(raw_prod)
    if "harmonized" in out:
        out["harmonized"] = _resolve_published_slot(out["harmonized"])
    if isinstance(out.get("datasets"), Mapping):
        out["datasets"] = {k: _resolve_published_slot(v) for k, v in out["datasets"].items()}
    if "index" in out:
        out["index"] = _resolve_published_slot(out["index"])
    return out


def _load_catalog(repo_root: Path | None = None) -> dict[str, Any]:
    return _resources.read_registry_json("datasets.json", repo_root=repo_root)


def default_cache_dir(record_id: str | int) -> Path:
    """Return the version-pinned local cache directory for a Zenodo record ID."""
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "ihds_balance" / "zenodo" / str(record_id).strip()


def _hash_cache_file() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "ihds_balance" / "_hash_cache.json"


def _hash_file_md5_sha256(path: Path, *, use_cache: bool = True) -> tuple[str, str]:
    st = path.stat()
    cache_key: tuple[str, int, int, int, int] | None = None
    if use_cache and st.st_size >= _HASH_CACHE_MIN_BYTES:
        cache_key = (str(path.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
        hit = _HASH_CACHE_MEM.get(cache_key)
        if hit is not None:
            return hit
        cfile = _hash_cache_file()
        if cfile.is_file():
            try:
                disk = json.loads(cfile.read_text(encoding="utf-8"))
                dk = "|".join(str(x) for x in cache_key)
                if isinstance(disk, dict) and isinstance(disk.get(dk), list) and len(disk[dk]) == 2:
                    pair = (str(disk[dk][0]), str(disk[dk][1]))
                    _HASH_CACHE_MEM[cache_key] = pair
                    return pair
            except Exception:
                pass

    h_md5 = hashlib.md5()
    h_sha = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_DOWNLOAD_CHUNK_BYTES), b""):
            h_md5.update(chunk)
            h_sha.update(chunk)
    res = (h_md5.hexdigest(), h_sha.hexdigest())
    if cache_key is not None:
        _HASH_CACHE_MEM[cache_key] = res
        cfile = _hash_cache_file()
        try:
            cfile.parent.mkdir(parents=True, exist_ok=True)
            disk = json.loads(cfile.read_text(encoding="utf-8")) if cfile.is_file() else {}
            if not isinstance(disk, dict):
                disk = {}
            disk["|".join(str(x) for x in cache_key)] = list(res)
            if len(disk) > 512:
                # Keep cache bounded
                for old_k in list(disk.keys())[:-256]:
                    disk.pop(old_k, None)
            tmp = cfile.with_name(f".{cfile.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(disk), encoding="utf-8")
            os.replace(tmp, cfile)
        except OSError:
            pass
    return res


def _verify_file_against_entry(
    path: Path,
    fmeta: Mapping[str, Any],
    *,
    use_hash_cache: bool = True,
) -> bool:
    if not path.is_file() or not fmeta:
        return False
    expected_size = fmeta.get("size")
    if expected_size is not None and path.stat().st_size != int(expected_size):
        return False
    has_digest = bool(fmeta.get("md5") or fmeta.get("sha256"))
    if not has_digest:
        # C-7: If entry specifies only size (no digest), verify by size rather than failing unconditionally
        return expected_size is not None
    md5_hex, sha_hex = _hash_file_md5_sha256(path, use_cache=use_hash_cache)
    if fmeta.get("md5") and md5_hex != str(fmeta["md5"]).lower():
        return False
    if fmeta.get("sha256") and sha_hex != str(fmeta["sha256"]).lower():
        return False
    return True


def _interleave_address_families(infos: Sequence[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Alternate address families (RFC 8305 §4), keeping the resolver's preferred family first."""
    queues: dict[Any, list[tuple[Any, ...]]] = {}
    for info in infos:
        queues.setdefault(info[0], []).append(info)
    ordered: list[tuple[Any, ...]] = []
    while any(queues.values()):
        for queue in queues.values():
            if queue:
                ordered.append(queue.pop(0))
    return ordered


def _create_connection_with_fallback(
    address: tuple[str, int],
    timeout: Any = None,
    source_address: tuple[str, int] | None = None,
    *,
    connect_timeout: float | None = None,
) -> socket.socket:
    """Drop-in for ``socket.create_connection`` that fails over quickly between addresses.

    ``socket.create_connection`` tries addresses in resolver order and waits out the full timeout on
    each one, so a host with a broken IPv6 route stalls for minutes before IPv4 is tried. Here each
    address gets at most ``connect_timeout`` seconds and IPv6/IPv4 candidates alternate; ``timeout``
    applies to the established connection.
    """
    host, port = address
    read_timeout = timeout if isinstance(timeout, (int, float)) else socket.getdefaulttimeout()
    per_address = _CONNECT_TIMEOUT_S if connect_timeout is None else connect_timeout
    if read_timeout is not None:
        per_address = min(per_address, read_timeout)
    last_exc: OSError | None = None
    for family, socktype, proto, _canonname, sockaddr in _interleave_address_families(
        socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    ):
        sock = socket.socket(family, socktype, proto)
        try:
            sock.settimeout(per_address)
            if source_address:
                sock.bind(source_address)
            sock.connect(sockaddr)
        except OSError as exc:
            sock.close()
            last_exc = exc
            continue
        sock.settimeout(read_timeout)
        return sock
    if last_exc is not None:
        raise last_exc
    raise OSError(f"getaddrinfo returned no addresses for {host!r}")


# http.client.HTTPSConnection and urllib's HTTPSHandler exist only when the ssl module imports. Pyodide
# before 314 does not load ssl by default, and the browser (WASM) example notebooks install this package
# there, so the fallback is defined only when HTTPS support is present; importing must never fail.
_FALLBACK_HANDLERS: tuple[type[urllib.request.BaseHandler], ...] = ()
if hasattr(http.client, "HTTPSConnection"):

    class _FallbackHTTPSConnection(http.client.HTTPSConnection):
        """HTTPS connection whose TCP connect uses :func:`_create_connection_with_fallback`."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._create_connection = _create_connection_with_fallback

    class _FallbackHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request) -> http.client.HTTPResponse:
            return self.do_open(_FallbackHTTPSConnection, req, context=self._context)

    _FALLBACK_HANDLERS = (_FallbackHTTPSHandler,)


def _urlopen(req: urllib.request.Request, *, timeout: float) -> Any:
    """Open ``req`` like ``urllib.request.urlopen`` (proxies, redirects) with fast address failover."""
    return urllib.request.build_opener(*_FALLBACK_HANDLERS).open(req, timeout=timeout)


def _format_bytes(n: int | float) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{int(n)} B"


def _report(message: str) -> None:
    """Print a download status line to stderr (shown by scripts, notebooks, and ``make``)."""
    print(f"[ihds_balance] {message}", file=sys.stderr, flush=True)


def _download_zenodo_file(
    record_id: str,
    filename: str,
    dest: Path,
    *,
    expected_meta: Mapping[str, Any] | None = None,
    user_agent: str = "ihds_balance/0.2.0",
    progress: bool = True,
) -> Path:
    """Atomically download one file from production Zenodo and verify MD5 + SHA-256.

    With ``progress=True`` a line is printed to stderr when the download starts, then every
    ``_PROGRESS_INTERVAL_S`` seconds while it runs, so long downloads never look like a hang.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if expected_meta is not None and _verify_file_against_entry(dest, expected_meta):
        return dest

    expected_size = int(expected_meta["size"]) if expected_meta and expected_meta.get("size") is not None else None
    quoted_name = urllib.parse.quote(filename, safe="")
    url = f"{ZENODO_BASE}/api/records/{record_id}/files/{quoted_name}/content"
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    tmp = dest.with_name(f".{dest.name}.part.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    if progress:
        size_txt = f" ({_format_bytes(expected_size)})" if expected_size is not None else ""
        _report(f"Downloading {filename}{size_txt} from Zenodo record {record_id}")
    received = 0
    try:
        with _urlopen(req, timeout=_READ_TIMEOUT_S) as resp, tmp.open("wb") as fh:
            start = last_report = time.monotonic()
            while chunk := resp.read(_DOWNLOAD_CHUNK_BYTES):
                fh.write(chunk)
                received += len(chunk)
                now = time.monotonic()
                if progress and now - last_report >= _PROGRESS_INTERVAL_S:
                    last_report = now
                    done_txt = _format_bytes(received)
                    if expected_size:
                        done_txt += f" of {_format_bytes(expected_size)} ({100 * received / expected_size:.0f}%)"
                    _report(f"  {filename}: {done_txt}, {_format_bytes(received / max(now - start, 1e-6))}/s")
        if expected_meta is not None and not _verify_file_against_entry(tmp, expected_meta, use_hash_cache=False):
            raise RuntimeError(
                f"Checksum/size verification failed after downloading {filename} from Zenodo record {record_id}"
            )
        os.replace(tmp, dest)
        elapsed = time.monotonic() - start
        if progress and elapsed >= _PROGRESS_INTERVAL_S:
            _report(f"  {filename}: done, {_format_bytes(received)} in {elapsed:.0f} s")
        return dest
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _download_release_files(
    record_id: str,
    files_meta: Mapping[str, Mapping[str, Any]],
    cache_path: Path,
    *,
    only_files: Sequence[str] | None = None,
) -> Path:
    cache_path.mkdir(parents=True, exist_ok=True)
    if only_files is not None:
        unknown = [f for f in only_files if f not in files_meta]
        if unknown:
            raise ValueError(f"Requested unknown release file(s) {unknown}; available: {sorted(files_meta)}")
        wanted = set(only_files)
    else:
        wanted = set(files_meta.keys())
    if "metadata.json" in files_meta:
        wanted.add("metadata.json")
    pending = [
        fname
        for fname in sorted(wanted)
        if not (files_meta.get(fname) and _verify_file_against_entry(cache_path / fname, files_meta[fname]))
    ]
    if pending:
        total = sum(int((files_meta.get(fname) or {}).get("size") or 0) for fname in pending)
        _report(
            f"{len(pending)} of {len(wanted)} file(s) of Zenodo record {record_id} are not in the local cache; "
            f"downloading {_format_bytes(total)} into {cache_path}"
        )
    for fname in pending:
        _download_zenodo_file(record_id, fname, cache_path / fname, expected_meta=files_meta.get(fname))
    return cache_path


def _safe_local_resource_path(local_root: Path, rel_path: str) -> Path:
    """C-10 / A-2: Validate ``rel_path`` lexically inside ``local_root`` without rejecting legitimate symlinks."""
    if not rel_path or "\\" in rel_path or rel_path.startswith("/") or Path(rel_path).is_absolute():
        raise ValueError(f"Unsafe manifest resource path (absolute or empty): {rel_path!r}")
    # Block Windows drive letters (e.g. C:foo) and any '..' traversal segment on every OS
    if len(rel_path) >= 2 and rel_path[1] == ":" and rel_path[0].isalpha():
        raise ValueError(f"Unsafe manifest resource path (drive-qualified): {rel_path!r}")
    parts = Path(rel_path).parts
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"Manifest resource path escapes local release directory {local_root}: {rel_path!r}")
    return local_root.joinpath(*parts)


def _read_resource_polars(
    release: Release,
    resource_name: str,
    *,
    local_root: Path | None,
    lazy: bool = False,
    pinned_files: Mapping[str, Mapping[str, Any]] | None = None,
    verify_cache: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    """Read a Parquet resource via Polars, safely handling Zenodo's < 256 KiB suffix-range bug."""
    rmeta = (release.metadata.get("resources") or {}).get(resource_name)
    if not isinstance(rmeta, Mapping):
        raise KeyError(f"Resource {resource_name!r} not found in manifest (available: {sorted(release.table_names())})")
    rel_path = str(rmeta["path"])
    if local_root is not None:
        fpath = _safe_local_resource_path(local_root, rel_path)
        if not fpath.is_file():
            raise FileNotFoundError(
                f"Local Parquet file missing: {fpath}. If using a partial cache, call load_* with download=True."
            )
        if verify_cache and isinstance(pinned_files, Mapping) and rel_path in pinned_files:
            if not _verify_file_against_entry(fpath, pinned_files[rel_path]):
                raise RuntimeError(f"Cached file failed checksum verification against pinned release: {fpath}")
        return pl.scan_parquet(fpath) if lazy else pl.read_parquet(fpath)

    # Remote Zenodo release: small files (< 256 KiB) must stream via open_resource()
    # to avoid Zenodo's upstream uint64 underflow on Polars's Range: bytes=-262144 footer read.
    size_bytes = int(rmeta.get("bytes") or 0)
    if size_bytes < SMALL_FILE_THRESHOLD_BYTES:
        with release.open_resource(resource_name) as fh:
            df = pl.read_parquet(fh)
        return df.lazy() if lazy else df
    # Under Pyodide/WebAssembly (Emscripten), Polars remote scan_parquet is unavailable;
    # fall back to DuckDB + readdata's browser ReleaseFileSystem over HTTP byte ranges.
    if sys.platform == "emscripten":
        con = duckdb.connect()
        try:
            df = release.table(resource_name, connection=con).pl()
        finally:
            con.close()
        return df.lazy() if lazy else df
    lf = release.lazyframe(resource_name)
    return lf if lazy else lf.collect()


def _check_local_against_pinned(
    local_dir: Path,
    pinned_entry: Mapping[str, Any] | None,
    label: str,
    *,
    check_all_present: bool = True,
) -> bool | None:
    """Verify local metadata.json and all pinned files against pinned Zenodo release (TK-07)."""
    if not isinstance(pinned_entry, Mapping):
        return None
    files_meta = pinned_entry.get("files") or {}
    pinned_meta = files_meta.get("metadata.json")
    if not isinstance(pinned_meta, Mapping) or not (pinned_meta.get("sha256") or pinned_meta.get("md5")):
        return None
    mpath = local_dir / "metadata.json"
    if not mpath.is_file():
        return False
    if not _verify_file_against_entry(mpath, pinned_meta):
        warnings.warn(
            f"Local {label} at {local_dir} differs from pinned Zenodo release "
            f"{pinned_entry.get('version_doi')} (metadata.json digest mismatch). "
            "Pass source='zenodo' to use the exact published release.",
            UserWarning,
            stacklevel=3,
        )
        return False
    missing_optional: list[str] = []
    for fname, fmeta in files_meta.items():
        if fname == "metadata.json":
            continue
        fpath = _safe_local_resource_path(local_dir, fname)
        if not fpath.is_file():
            # A-4: Distinguish an intact partial copy (e.g. from download_harmonized.py --only without README.md)
            # from a modified local build. Missing README.md / features.csv / unrequested signal files are incomplete,
            # not modified, as long as metadata.json and every present file match pinned digests.
            missing_optional.append(fname)
            continue
        if fmeta.get("size") is not None and fpath.stat().st_size != int(fmeta["size"]):
            warnings.warn(
                f"Local {label} file {fname!r} at {local_dir} size differs from pinned Zenodo release.",
                UserWarning,
                stacklevel=3,
            )
            return False
        if check_all_present and not _verify_file_against_entry(fpath, fmeta):
            warnings.warn(
                f"Local {label} file {fname!r} at {local_dir} failed pinned checksum verification.",
                UserWarning,
                stacklevel=3,
            )
            return False
    if missing_optional:
        # Missing only companion README.md/features.csv (all Parquet tables present and verified) stays pinned=True
        missing_tables = [f for f in missing_optional if f.endswith(".parquet")]
        if missing_tables:
            warnings.warn(
                f"Local {label} at {local_dir} is a partial copy missing pinned table(s) {missing_tables}; "
                "all present files match the pinned Zenodo release.",
                UserWarning,
                stacklevel=3,
            )
            return False
    return True


def _validate_local_harmonized_manifest(local_dir: Path) -> dict[str, Any]:
    """Ensure ``local_dir`` contains a harmonized release manifest (never an integrated/private release)."""
    mpath = local_dir / "metadata.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Harmonized metadata.json not found in {local_dir}")
    meta = json.loads(mpath.read_text(encoding="utf-8"))
    stage = str(meta.get("stage") or "").strip().lower()
    tier = str(meta.get("release_tier") or "").strip().lower()
    if stage != "harmonization" or tier != "harmonized":
        raise ValueError(
            f"Directory {local_dir} is not a harmonized IHDS Balance release "
            f"(found stage={meta.get('stage')!r}, release_tier={meta.get('release_tier')!r}, "
            f"dataset={meta.get('dataset')!r}). Use load_dataset() for integrated releases."
        )
    return meta


def _validate_local_dataset_manifest(local_dir: Path, expected_dataset_id: str) -> dict[str, Any]:
    """Ensure local manifest matches expected dataset ID and is NOT a private integrated-tier export."""
    mpath = local_dir / "metadata.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"metadata.json not found in {local_dir}")
    meta = json.loads(mpath.read_text(encoding="utf-8"))
    tier = str(meta.get("release_tier") or "").strip().lower()
    if tier in ("integrated", "private", "faithful_private", "internal"):
        raise ValueError(
            f"Refusing to load private-tier manifest (release_tier={tier!r}) at {local_dir} via public load_dataset(). "
            "Use data/public_exports/<dataset> or source='zenodo'."
        )
    actual_ds = meta.get("dataset") or meta.get("dataset_id")
    if actual_ds is None:
        # Infer from resource path prefixes like "santos16__trials.parquet"
        res_paths = [str(r.get("path", "")) for r in (meta.get("resources") or {}).values() if isinstance(r, Mapping)]
        prefixes = {p.split("__", 1)[0] for p in res_paths if "__" in p}
        if len(prefixes) == 1:
            actual_ds = next(iter(prefixes))
    if actual_ds is not None and str(actual_ds) != expected_dataset_id:
        raise ValueError(
            f"Local manifest at {local_dir} belongs to dataset {actual_ds!r}, not requested {expected_dataset_id!r}."
        )
    return meta


def _cache_has_complete_release(cache_dir: Path, files_meta: Mapping[str, Mapping[str, Any]]) -> bool:
    if not files_meta:
        return False
    for fname, fmeta in files_meta.items():
        if not _verify_file_against_entry(cache_dir / fname, fmeta):
            return False
    return True


@dataclass(frozen=True)
class ReleaseInfo:
    kind: Literal["harmonized", "dataset"]
    name: str
    record_id: str | None
    version_doi: str | None
    concept_doi: str | None
    source_kind: Literal["local", "cache", "zenodo"]
    location: str
    matches_pinned: bool | None
    version: str | None = None
    content_verified: bool = False


class HarmonizedDataset:
    """Handle to the IHDS Balance Harmonized Standing Balance release."""

    def __init__(
        self,
        release: Release,
        info: ReleaseInfo,
        *,
        local_root: Path | None = None,
        pinned_files: Mapping[str, Mapping[str, Any]] | None = None,
        verify_cache: bool = False,
    ) -> None:
        self.release = release
        self.info = info
        self.local_root = local_root
        self._pinned_files = pinned_files
        self._verify_cache = verify_cache
        self._cache: dict[str, pl.DataFrame] = {}

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self.release.metadata)

    @property
    def table_names(self) -> list[str]:
        return list(self.release.table_names())

    def table(self, name: str, *, lazy: bool = False) -> pl.DataFrame | pl.LazyFrame:
        if not lazy and name in self._cache:
            return self._cache[name]
        out = _read_resource_polars(
            self.release,
            name,
            local_root=self.local_root,
            lazy=lazy,
            pinned_files=self._pinned_files,
            verify_cache=self._verify_cache,
        )
        if not lazy and isinstance(out, pl.DataFrame) and name in ("subjects", "records", "features"):
            self._cache[name] = out
        return out

    @property
    def subjects(self) -> pl.DataFrame:
        out = self.table("subjects", lazy=False)
        assert isinstance(out, pl.DataFrame)
        return out

    @property
    def records(self) -> pl.DataFrame:
        out = self.table("records", lazy=False)
        assert isinstance(out, pl.DataFrame)
        return out

    @property
    def features(self) -> pl.DataFrame:
        out = self.table("features", lazy=False)
        assert isinstance(out, pl.DataFrame)
        return out

    def signals(
        self,
        modality: Literal["cop", "grf", "com"] = "cop",
        *,
        lazy: bool = True,
        record_ids: Sequence[str] | None = None,
    ) -> pl.LazyFrame | pl.DataFrame:
        rname = f"{modality}_signals"
        if sys.platform == "emscripten" and self.local_root is None:
            con = duckdb.connect()
            try:
                rel = self.release.table(rname, connection=con)
                if record_ids is not None:
                    rids = [record_ids] if isinstance(record_ids, str) else [str(r) for r in record_ids]
                    if not rids:
                        df = rel.limit(0).pl()
                    else:
                        rel.create_view("_ihds_sig_src")
                        placeholders = ", ".join(["?"] * len(rids))
                        df = con.sql(
                            f"SELECT * FROM _ihds_sig_src WHERE record_id IN ({placeholders})",
                            params=rids,
                        ).pl()
                else:
                    df = rel.pl()
            finally:
                con.close()
            return df.lazy() if lazy else df
        lf = self.table(rname, lazy=True)
        assert isinstance(lf, pl.LazyFrame)
        if record_ids is not None:
            id_list = [record_ids] if isinstance(record_ids, str) else list(record_ids)
            lf = lf.filter(pl.col("record_id").is_in(id_list))
        return lf if lazy else lf.collect()

    @property
    def cop_signals(self) -> pl.LazyFrame:
        out = self.signals("cop", lazy=True)
        assert isinstance(out, pl.LazyFrame)
        return out

    @property
    def grf_signals(self) -> pl.LazyFrame:
        out = self.signals("grf", lazy=True)
        assert isinstance(out, pl.LazyFrame)
        return out

    @property
    def com_signals(self) -> pl.LazyFrame:
        out = self.signals("com", lazy=True)
        assert isinstance(out, pl.LazyFrame)
        return out

    def connect(self) -> duckdb.DuckDBPyConnection:
        """Open a DuckDB connection with all harmonized tables registered."""
        if self._verify_cache and self.local_root is not None and self._pinned_files:
            for fname, fmeta in self._pinned_files.items():
                fpath = self.local_root / fname
                if fpath.is_file() and not _verify_file_against_entry(fpath, fmeta):
                    raise ValueError(
                        f"Cached file {fpath} failed pinned checksum verification before DuckDB connect(); "
                        "re-download with download=True or remove the corrupted cache directory."
                    )
        return self.release.connect()


class IntegratedDataset:
    """Handle to one of the 26 published IHDS Balance integrated public dataset releases."""

    def __init__(
        self,
        dataset_id: str,
        release: Release,
        info: ReleaseInfo,
        *,
        local_root: Path | None = None,
        pinned_files: Mapping[str, Mapping[str, Any]] | None = None,
        verify_cache: bool = False,
    ) -> None:
        self.dataset_id = dataset_id
        self.release = release
        self.info = info
        self.local_root = local_root
        self._pinned_files = pinned_files
        self._verify_cache = verify_cache

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self.release.metadata)

    @property
    def table_names(self) -> list[str]:
        return list(self.release.table_names())

    def table(self, name: str, *, lazy: bool = False) -> pl.DataFrame | pl.LazyFrame:
        return _read_resource_polars(
            self.release,
            name,
            local_root=self.local_root,
            lazy=lazy,
            pinned_files=self._pinned_files,
            verify_cache=self._verify_cache,
        )

    def connect(self) -> duckdb.DuckDBPyConnection:
        if self._verify_cache and self.local_root is not None and self._pinned_files:
            for fname, fmeta in self._pinned_files.items():
                fpath = self.local_root / fname
                if fpath.is_file() and not _verify_file_against_entry(fpath, fmeta):
                    raise ValueError(
                        f"Cached file {fpath} failed pinned checksum verification before DuckDB connect(); "
                        "re-download with download=True or remove the corrupted cache directory."
                    )
        return self.release.connect()


def load_harmonized(
    source: str | Path = "auto",
    *,
    cache_dir: Path | None = None,
    download: bool = False,
    tables: Sequence[str] | None = None,
    repo_root: Path | None = None,
) -> HarmonizedDataset:
    """Load the IHDS Balance Harmonized Standing Balance release (local, cached, or Zenodo)."""
    prod = _load_prod_releases(repo_root)
    pinned = prod.get("harmonized") or {}
    record_id = str(pinned.get("record_id") or DEFAULT_HARMONIZED_RECORD_ID)
    vdoi = pinned.get("version_doi")
    cdoi = pinned.get("concept_doi")
    rel_version = str(pinned.get("version") or "1.0.0")
    files_meta = pinned.get("files") or {}

    root = _resources.optional_repo_root(repo_root)
    cdir = Path(cache_dir) if cache_dir is not None else default_cache_dir(record_id)

    is_local_only = isinstance(source, str) and source == "local"
    if is_local_only and download:
        raise ValueError("source='local' cannot be combined with download=True; use source='auto' or source='zenodo'.")
    if not (isinstance(source, str) and source in ("auto", "local", "zenodo")):
        local_dir = Path(source).expanduser().resolve()
        _validate_local_harmonized_manifest(local_dir)
        matched = _check_local_against_pinned(local_dir, pinned, "harmonized", check_all_present=True)
        rel = Release.local(local_dir)
        return HarmonizedDataset(
            rel,
            ReleaseInfo(
                "harmonized",
                "harmonized",
                record_id,
                vdoi,
                cdoi,
                "local",
                str(local_dir),
                matched,
                version=rel_version,
                content_verified=(matched is True),
            ),
            local_root=local_dir,
            pinned_files=files_meta,
        )

    if (source == "auto" or is_local_only) and not download:
        cands: list[Path] = []
        if root is not None:
            cands.append(root / "data" / "harmonized")
        cands.append(Path.cwd() / "ihds_harmonized")
        if root is not None:
            cands.append(root / "ihds_harmonized")
        fallback_local: tuple[Path, bool | None] | None = None
        for cand in cands:
            if not (cand / "metadata.json").is_file():
                continue
            try:
                _validate_local_harmonized_manifest(cand)
            except (FileNotFoundError, ValueError, json.JSONDecodeError):
                continue
            matched = _check_local_against_pinned(cand, pinned, "harmonized", check_all_present=True)
            if matched is True:
                rel = Release.local(cand)
                return HarmonizedDataset(
                    rel,
                    ReleaseInfo(
                        "harmonized",
                        "harmonized",
                        record_id,
                        vdoi,
                        cdoi,
                        "local",
                        str(cand),
                        True,
                        version=rel_version,
                        content_verified=True,
                    ),
                    local_root=cand,
                    pinned_files=files_meta,
                )
            if fallback_local is None and (cand / "records.parquet").is_file():
                fallback_local = (cand, matched)
        if _cache_has_complete_release(cdir, files_meta):
            rel = Release.local(cdir)
            return HarmonizedDataset(
                rel,
                ReleaseInfo(
                    "harmonized",
                    "harmonized",
                    record_id,
                    vdoi,
                    cdoi,
                    "cache",
                    str(cdir),
                    True,
                    version=rel_version,
                    content_verified=True,
                ),
                local_root=cdir,
                pinned_files=files_meta,
                verify_cache=True,
            )
        if fallback_local is not None:
            cand, matched = fallback_local
            rel = Release.local(cand)
            return HarmonizedDataset(
                rel,
                ReleaseInfo(
                    "harmonized",
                    "harmonized",
                    record_id,
                    vdoi,
                    cdoi,
                    "local",
                    str(cand),
                    matched,
                    version=rel_version,
                    content_verified=(matched is True),
                ),
                local_root=cand,
                pinned_files=files_meta,
            )
        if is_local_only:
            searched = [str(p) for p in [*cands, cdir]]
            raise FileNotFoundError(
                "No complete local harmonized release found for source='local'. "
                f"Searched: {searched}. Pass an explicit directory path or use source='auto'/'zenodo'."
            )

    if download:
        if not files_meta:
            raise ValueError(
                f"Cannot download harmonized release {record_id!r}: pinned release registry has an empty 'files' manifest (A-13)."
            )
        only_files: list[str] | None = None
        if tables is not None:
            only_files = ["metadata.json"]
            for t in tables:
                fname = f"{t}.parquet" if not t.endswith((".parquet", ".csv", ".json", ".md")) else t
                only_files.append(fname)
        _download_release_files(record_id, files_meta, cdir, only_files=only_files)
        rel = Release.local(cdir)
        return HarmonizedDataset(
            rel,
            ReleaseInfo(
                "harmonized",
                "harmonized",
                record_id,
                vdoi,
                cdoi,
                "cache",
                str(cdir),
                True,
                version=rel_version,
                content_verified=True,
            ),
            local_root=cdir,
            pinned_files=files_meta,
            verify_cache=True,
        )

    rel = Release.zenodo(record_id)
    return HarmonizedDataset(
        rel,
        ReleaseInfo(
            "harmonized",
            "harmonized",
            record_id,
            vdoi,
            cdoi,
            "zenodo",
            f"{ZENODO_BASE}/records/{record_id}",
            None,
            version=rel_version,
            content_verified=False,
        ),
        local_root=None,
    )


def load_dataset(
    dataset_id: str,
    source: str | Path = "auto",
    *,
    cache_dir: Path | None = None,
    download: bool = False,
    tables: Sequence[str] | None = None,
    repo_root: Path | None = None,
) -> IntegratedDataset:
    """Load one of the 26 published integrated public datasets (never reads private ``data/integrated/``)."""
    prod = _load_prod_releases(repo_root)
    ds_map = prod.get("datasets") or {}
    if dataset_id not in ds_map:
        raise ValueError(f"Unknown dataset {dataset_id!r}; available: {sorted(ds_map)}")
    pinned = ds_map[dataset_id]
    record_id = str(pinned["record_id"])
    vdoi = pinned.get("version_doi")
    cdoi = pinned.get("concept_doi")
    rel_version = str(pinned.get("version") or "1.0.0")
    files_meta = pinned.get("files") or {}

    root = _resources.optional_repo_root(repo_root)
    cdir = Path(cache_dir) if cache_dir is not None else default_cache_dir(record_id)

    is_local_only = isinstance(source, str) and source == "local"
    if is_local_only and download:
        raise ValueError("source='local' cannot be combined with download=True; use source='auto' or source='zenodo'.")
    if not (isinstance(source, str) and source in ("auto", "local", "zenodo")):
        local_dir = Path(source).expanduser().resolve()
        # Check both current checkout root AND any repo containing local_dir (guards wheel installs!)
        candidate_roots: list[Path] = []
        if root is not None:
            candidate_roots.append(root)
        for p in (local_dir, *local_dir.parents):
            if (p / "catalog" / "datasets.json").is_file() and p not in candidate_roots:
                candidate_roots.append(p)
                break
        for r_chk in candidate_roots:
            priv = (r_chk / "data" / "integrated").resolve()
            if local_dir == priv or priv in local_dir.parents:
                raise ValueError(
                    f"Refusing to load private integrated tier {local_dir} via public load_dataset(). "
                    "Use data/public_exports/<dataset> or source='zenodo'."
                )
        _validate_local_dataset_manifest(local_dir, dataset_id)
        matched = _check_local_against_pinned(local_dir, pinned, f"public_export:{dataset_id}", check_all_present=True)
        rel = Release.local(local_dir)
        return IntegratedDataset(
            dataset_id,
            rel,
            ReleaseInfo(
                "dataset",
                dataset_id,
                record_id,
                vdoi,
                cdoi,
                "local",
                str(local_dir),
                matched,
                version=rel_version,
                content_verified=(matched is True),
            ),
            local_root=local_dir,
            pinned_files=files_meta,
        )

    if (source == "auto" or is_local_only) and not download:
        local_cands: list[Path] = []
        if root is not None:
            local_cands.append(root / "data" / "public_exports" / dataset_id)
        local_cands.append(Path.cwd() / "data" / "public_exports" / dataset_id)
        fallback_ds: tuple[Path, bool | None] | None = None
        for cand in local_cands:
            if not (cand / "metadata.json").is_file():
                continue
            try:
                _validate_local_dataset_manifest(cand, dataset_id)
            except (FileNotFoundError, ValueError, json.JSONDecodeError):
                continue
            matched = _check_local_against_pinned(cand, pinned, f"public_export:{dataset_id}", check_all_present=True)
            if matched is True:
                rel = Release.local(cand)
                return IntegratedDataset(
                    dataset_id,
                    rel,
                    ReleaseInfo(
                        "dataset",
                        dataset_id,
                        record_id,
                        vdoi,
                        cdoi,
                        "local",
                        str(cand),
                        True,
                        version=rel_version,
                        content_verified=True,
                    ),
                    local_root=cand,
                    pinned_files=files_meta,
                )
            if fallback_ds is None:
                fallback_ds = (cand, matched)
        if _cache_has_complete_release(cdir, files_meta):
            _validate_local_dataset_manifest(cdir, dataset_id)
            rel = Release.local(cdir)
            return IntegratedDataset(
                dataset_id,
                rel,
                ReleaseInfo(
                    "dataset",
                    dataset_id,
                    record_id,
                    vdoi,
                    cdoi,
                    "cache",
                    str(cdir),
                    True,
                    version=rel_version,
                    content_verified=True,
                ),
                local_root=cdir,
                pinned_files=files_meta,
                verify_cache=True,
            )
        if fallback_ds is not None:
            cand, matched = fallback_ds
            rel = Release.local(cand)
            return IntegratedDataset(
                dataset_id,
                rel,
                ReleaseInfo(
                    "dataset",
                    dataset_id,
                    record_id,
                    vdoi,
                    cdoi,
                    "local",
                    str(cand),
                    matched,
                    version=rel_version,
                    content_verified=(matched is True),
                ),
                local_root=cand,
                pinned_files=files_meta,
            )
        if is_local_only:
            searched = [str(p) for p in [*local_cands, cdir]]
            raise FileNotFoundError(
                f"No complete local public export found for dataset {dataset_id!r} with source='local'. "
                f"Searched: {searched}. Pass an explicit path or use source='auto'/'zenodo'."
            )

    if download:
        if not files_meta:
            raise ValueError(
                f"Cannot download dataset {dataset_id!r} ({record_id!r}): pinned release registry has an empty 'files' manifest (A-13)."
            )
        only_files: list[str] | None = None
        if tables is not None:
            only_files = ["metadata.json"]
            for t in tables:
                fname = f"{dataset_id}__{t}.parquet" if not t.endswith((".parquet", ".json", ".md")) else t
                only_files.append(fname)
        _download_release_files(record_id, files_meta, cdir, only_files=only_files)
        _validate_local_dataset_manifest(cdir, dataset_id)
        rel = Release.local(cdir)
        return IntegratedDataset(
            dataset_id,
            rel,
            ReleaseInfo(
                "dataset",
                dataset_id,
                record_id,
                vdoi,
                cdoi,
                "cache",
                str(cdir),
                True,
                version=rel_version,
                content_verified=True,
            ),
            local_root=cdir,
            pinned_files=files_meta,
            verify_cache=True,
        )

    rel = Release.zenodo(record_id)
    return IntegratedDataset(
        dataset_id,
        rel,
        ReleaseInfo(
            "dataset",
            dataset_id,
            record_id,
            vdoi,
            cdoi,
            "zenodo",
            f"{ZENODO_BASE}/records/{record_id}",
            None,
            version=rel_version,
            content_verified=False,
        ),
        local_root=None,
    )


_LIST_DATASETS_SCHEMA: dict[str, pl.DataType] = {
    "dataset": pl.Utf8,
    "in_harmonized": pl.Boolean,
    "license_spdx": pl.Utf8,
    "zenodo_record_id": pl.Utf8,
    "zenodo_version_doi": pl.Utf8,
    "zenodo_concept_doi": pl.Utf8,
    "upstream_doi_data": pl.Utf8,
    "upstream_doi_article": pl.Utf8,
    "n_files": pl.Int64,
    "size_mb": pl.Float64,
    "protocol_scope": pl.Utf8,
    "instruction_class": pl.Utf8,
    "instruction_evidence": pl.Utf8,
    "foot_placement_class": pl.Utf8,
    "stance_width_category": pl.Utf8,
    "arms_position": pl.Utf8,
    "footwear": pl.Utf8,
    "foot_heel_distance_cm": pl.Float64,
    "foot_distance_landmark": pl.Utf8,
    "foot_angle_deg": pl.Float64,
    "foot_angle_reference": pl.Utf8,
    "visual_target": pl.Utf8,
    "instruction_summary": pl.Utf8,
    "foot_placement_summary": pl.Utf8,
    "condition_notes": pl.Utf8,
    "primary_source": pl.Utf8,
}


def list_datasets(*, harmonized_only: bool = False, repo_root: Path | None = None) -> pl.DataFrame:
    """Return a Polars DataFrame summarizing all 26 published IHDS Balance datasets and protocol metadata."""
    cat = _load_catalog(repo_root)
    prod = _load_prod_releases(repo_root)
    hmap = _resources.read_registry_json("harmonization_map.json", repo_root=repo_root)
    harm_ids = set((hmap.get("harmonized_datasets") or {}).keys())
    included_ids = [str(d["id"]) for d in cat["datasets"] if d.get("status") == "included"]
    pmeta_doc = _resources.read_registry_json("protocol_metadata.json", repo_root=repo_root)
    pmeta_by_id = _resources.validate_protocol_metadata(
        pmeta_doc,
        expected_dataset_ids=included_ids,
        harmonized_ids=harm_ids,
    )

    rows: list[dict[str, Any]] = []
    for d in cat["datasets"]:
        if d.get("status") != "included":
            continue
        ds_id = str(d["id"])
        in_harm = ds_id in harm_ids
        if harmonized_only and not in_harm:
            continue
        z = (prod.get("datasets") or {}).get(ds_id) or {}
        files = z.get("files") or {}
        total_mb = round(sum(int(fm.get("size", 0)) for fm in files.values()) / 1e6, 2)
        pm = pmeta_by_id[ds_id]
        rows.append(
            {
                "dataset": ds_id,
                "in_harmonized": in_harm,
                "license_spdx": d.get("license_spdx"),
                "zenodo_record_id": z.get("record_id"),
                "zenodo_version_doi": z.get("version_doi"),
                "zenodo_concept_doi": z.get("concept_doi"),
                "upstream_doi_data": d.get("doi_data"),
                "upstream_doi_article": d.get("doi_article"),
                "n_files": len(files),
                "size_mb": total_mb,
                "protocol_scope": pm["protocol_scope"],
                "instruction_class": pm["instruction_class"],
                "instruction_evidence": pm["instruction_evidence"],
                "foot_placement_class": pm["foot_placement_class"],
                "stance_width_category": pm["stance_width_category"],
                "arms_position": pm["arms_position"],
                "footwear": pm["footwear"],
                "foot_heel_distance_cm": (
                    float(pm["foot_heel_distance_cm"]) if pm["foot_heel_distance_cm"] is not None else None
                ),
                "foot_distance_landmark": pm["foot_distance_landmark"],
                "foot_angle_deg": float(pm["foot_angle_deg"]) if pm["foot_angle_deg"] is not None else None,
                "foot_angle_reference": pm["foot_angle_reference"],
                "visual_target": pm["visual_target"],
                "instruction_summary": pm["instruction_summary"],
                "foot_placement_summary": pm["foot_placement_summary"],
                "condition_notes": pm["condition_notes"],
                "primary_source": pm["primary_source"],
            }
        )
    if not rows:
        return pl.DataFrame(schema=_LIST_DATASETS_SCHEMA)
    return pl.DataFrame(rows, schema=_LIST_DATASETS_SCHEMA).sort("dataset")


def to_frame(
    signals: pl.DataFrame | pl.LazyFrame,
    target_frame: str,
    *,
    modality: Literal["cop", "com", "grf"] = "cop",
    from_frame: str | None = None,
    keep_original: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    """Rotate harmonized signal table columns into any proper SO(3) frame in ``signal_processing.RHS_PRESETS``.

    Produces explicit Cartesian columns ``{modality}_x``, ``{modality}_y``, ``{modality}_z``
    and ``{modality}_frame``. Automatically detects an existing ``{modality}_frame`` column
    on chained calls (raising ``ValueError`` if it disagrees with an explicit ``from_frame``) (A-2).
    """
    if target_frame not in sp.RHS_PRESETS:
        raise ValueError(f"Unknown target_frame {target_frame!r}; allowed: {sorted(sp.RHS_PRESETS)}")
    schema_names = set(signals.collect_schema().names()) if isinstance(signals, pl.LazyFrame) else set(signals.columns)
    frame_col = f"{modality}_frame"

    detected_frame: str | None = None
    if frame_col in schema_names:
        if isinstance(signals, pl.DataFrame):
            u_frames = [str(v) for v in signals.select(frame_col).drop_nulls().unique().to_series().to_list()]
        else:
            u_frames = [str(v) for v in signals.select(frame_col).drop_nulls().unique().collect().to_series().to_list()]
        if len(u_frames) > 1:
            raise ValueError(f"Column {frame_col!r} contains mixed coordinate frames {u_frames}; rotate one frame at a time.")
        if len(u_frames) == 1:
            detected_frame = u_frames[0]

    if from_frame is None:
        eff_from = detected_frame or "ml_ap_v_rhs"
    else:
        if detected_frame is not None and detected_frame != from_frame:
            raise ValueError(
                f"Explicit from_frame={from_frame!r} disagrees with existing {frame_col}={detected_frame!r} (A-2)."
            )
        eff_from = from_frame

    if eff_from not in sp.RHS_PRESETS:
        raise ValueError(f"Unknown from_frame {eff_from!r}; allowed: {sorted(sp.RHS_PRESETS)}")

    rot = sp.rotation_matrix_between(eff_from, target_frame)

    ml_col, ap_col, v_col = f"{modality}_ml", f"{modality}_ap", f"{modality}_v"
    x_col, y_col, z_col = f"{modality}_x", f"{modality}_y", f"{modality}_z"

    if eff_from == "ml_ap_v_rhs" and ap_col in schema_names and not (detected_frame is not None and {x_col, y_col, z_col} <= schema_names):
        c0 = pl.col(ml_col) if ml_col in schema_names else pl.lit(None, dtype=pl.Float64)
        c1 = pl.col(ap_col)
        if v_col in schema_names:
            c2 = pl.col(v_col)
        elif modality == "cop":
            c2 = pl.lit(0.0, dtype=pl.Float64)
        else:
            c2 = pl.lit(None, dtype=pl.Float64)
        orig_cols = [c for c in (ml_col, ap_col, v_col) if c in schema_names]
    elif {x_col, y_col, z_col} <= schema_names:
        c0, c1, c2 = pl.col(x_col), pl.col(y_col), pl.col(z_col)
        orig_cols = []
    else:
        raise ValueError(
            f"Expected anatomical columns ({ml_col}/{ap_col}) for canonical frame or Cartesian "
            f"columns ({x_col}, {y_col}, {z_col}) for from_frame={eff_from!r}; found {sorted(schema_names)}"
        )

    src_exprs = (c0, c1, c2)
    axis_exprs: list[pl.Expr] = []
    for row_idx, out_axis in enumerate(("x", "y", "z")):
        terms: list[pl.Expr] = []
        for col_idx in range(3):
            coef = float(rot[row_idx, col_idx])
            if abs(coef) > 1e-12:
                terms.append(src_exprs[col_idx] * coef)
        if not terms:
            expr = pl.lit(0.0, dtype=pl.Float64)
        else:
            expr = terms[0]
            for t in terms[1:]:
                expr = expr + t
        axis_exprs.append(expr.alias(f"{modality}_{out_axis}"))

    out = signals.with_columns(axis_exprs + [pl.lit(target_frame).alias(f"{modality}_frame")])
    if not keep_original and orig_cols:
        out = out.drop(orig_cols)
    return out
