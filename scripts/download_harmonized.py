#!/usr/bin/env python3
"""Download the whole IHDS Balance harmonized dataset from Zenodo in one go.

Fetches every file of the harmonized Zenodo record (pinned version by
default), verifies each file's size and MD5 checksum against the Zenodo
API, and skips files that are already present and intact. Only the
Python standard library is required.

Usage, from the repository root:

    python3 scripts/download_harmonized.py                     # all files -> ./ihds_harmonized/
    python3 scripts/download_harmonized.py --only features.csv,features.parquet
    python3 scripts/download_harmonized.py --out /path/to/dir --dry-run

After downloading, the local copy can be verified and queried with
``readdata`` (``Release.local(...)`` + ``verify()`` + ``connect()``);
see the "Quickstart" section of README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ZENODO_BASE = "https://zenodo.org"
_FALLBACK_RECORD = "25021565"  # IHDS Balance — Harmonized, v1.1.0 (pinned version)
USER_AGENT = "ihds_balance/0.2.0"
MAX_RETRIES = 4
CHUNK = 1 << 20  # 1 MiB
_MD5_HEX_RE = re.compile(r"^[0-9a-f]{32}$")
_CATALOG_RELEASES = Path(__file__).resolve().parents[1] / "catalog" / "zenodo_releases.json"


def _load_pinned_harmonized_catalog() -> tuple[str, dict[str, dict]]:
    """Load pinned Harmonized record ID and per-file SHA-256 digests from catalog/zenodo_releases.json (E-7/E-11)."""
    if _CATALOG_RELEASES.is_file():
        try:
            doc = json.loads(_CATALOG_RELEASES.read_text(encoding="utf-8"))
            harm = (doc.get("prod") or {}).get("harmonized") or {}
            rec_id = str(harm.get("record_id") or "").strip()
            files = harm.get("files") if isinstance(harm.get("files"), dict) else {}
            if rec_id:
                return rec_id, files
        except (OSError, ValueError, TypeError):
            pass
    return _FALLBACK_RECORD, {}


DEFAULT_RECORD, _PINNED_FILES = _load_pinned_harmonized_catalog()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_zenodo_https_url(url: str) -> None:
    """Ensure every download URL stays on https://zenodo.org/ (A-14)."""
    if not str(url).startswith(f"{ZENODO_BASE}/"):
        raise SystemExit(f"Refusing non-Zenodo or non-HTTPS download URL: {url!r}")


def _open_with_retry(url: str, *, timeout: float) -> http.client.HTTPResponse:
    """Open ``url`` with User-Agent and exponential backoff on HTTP 429/5xx or transient network errors (Z-9)."""
    _assert_zenodo_https_url(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            return urllib.request.urlopen(req, timeout=timeout)  # noqa: S310 (fixed Zenodo host)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else float(min(60, 2 ** (attempt + 1)))
                print(f"  HTTP {exc.code} from Zenodo; retrying in {delay:.0f}s...", file=sys.stderr, flush=True)
                time.sleep(delay)
                continue
            raise SystemExit(f"Zenodo HTTP {exc.code} error for {url}: {exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                delay = float(min(60, 2 ** (attempt + 1)))
                print(f"  Transient network error ({exc}); retrying in {delay:.0f}s...", file=sys.stderr, flush=True)
                time.sleep(delay)
                continue
            raise SystemExit(f"Network error downloading {url}: {exc}") from exc
    raise SystemExit(f"Failed to download {url} after {MAX_RETRIES + 1} attempts: {last_exc}")


def fetch_entries(record: str) -> list[dict]:
    url = f"{ZENODO_BASE}/api/records/{record}/files"
    with _open_with_retry(url, timeout=60) as resp:
        payload = json.load(resp)
    entries = payload.get("entries")
    if not entries:
        raise SystemExit(f"No files found for Zenodo record {record} ({url}).")
    return entries


def md5_of(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 (checksum provided by Zenodo, not a security control)
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_md5(entry: dict) -> str:
    checksum = str(entry.get("checksum") or "").strip().lower()
    if not checksum.startswith("md5:"):
        raise SystemExit(f"Missing or unsupported checksum for {entry.get('key')!r}: {checksum!r}")
    hex_digest = checksum.split(":", 1)[1].strip()
    if not _MD5_HEX_RE.fullmatch(hex_digest):
        raise SystemExit(f"Malformed MD5 checksum for {entry.get('key')!r}: {checksum!r}")
    return hex_digest


def safe_dest(out_dir: Path, key: str) -> Path:
    """Resolve ``key`` strictly as a single filename inside ``out_dir`` (no path traversal)."""
    if not key or "/" in key or "\\" in key or key in (".", "..") or Path(key).name != key:
        raise SystemExit(f"Refusing unsafe filename from Zenodo API: {key!r}")
    dest = (out_dir / key).resolve()
    if dest.parent != out_dir.resolve():
        raise SystemExit(f"Refusing path outside output directory: {key!r}")
    return dest


def is_intact(path: Path, entry: dict, *, expected_sha256: str | None = None) -> bool:
    want = expected_md5(entry)
    if not path.is_file() or path.stat().st_size != int(entry["size"]):
        return False
    if md5_of(path) != want:
        return False
    if expected_sha256 and sha256_of(path).lower() != expected_sha256.lower():
        return False
    return True


def download(entry: dict, dest: Path, *, expected_sha256: str | None = None) -> None:
    """Download ``entry`` atomically, retrying mid-stream errors and verifying MD5 + pinned SHA-256 (E-7)."""
    url = entry["links"]["content"]
    total = int(entry["size"])
    want_md5 = expected_md5(entry)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        done = 0
        h_md5 = hashlib.md5()  # noqa: S324 (checksum provided by Zenodo)
        h_sha = hashlib.sha256()
        try:
            with _open_with_retry(url, timeout=300) as resp, tmp.open("wb") as fh:
                while chunk := resp.read(CHUNK):
                    fh.write(chunk)
                    h_md5.update(chunk)
                    h_sha.update(chunk)
                    done += len(chunk)
                    print(f"\r  {entry['key']}: {done / 1e6:.1f}/{total / 1e6:.1f} MB", end="", flush=True)
            print()
            if tmp.stat().st_size != total:
                raise OSError(f"Size mismatch for {entry['key']}: got {done}, expected {total} bytes.")
            if h_md5.hexdigest() != want_md5:
                raise SystemExit(f"MD5 mismatch for {entry['key']}; download discarded.")
            if expected_sha256 and h_sha.hexdigest().lower() != expected_sha256.lower():
                raise SystemExit(
                    f"Pinned SHA-256 mismatch for {entry['key']}: "
                    f"got {h_sha.hexdigest()}, expected {expected_sha256}; download discarded."
                )
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            tmp.unlink(missing_ok=True)
            last_exc = exc
            if attempt < MAX_RETRIES:
                delay = float(min(60, 2 ** (attempt + 1)))
                print(
                    f"\n  Stream error on {entry['key']} ({exc}); retrying in {delay:.0f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
                continue
            raise SystemExit(f"Failed downloading {entry['key']} after {MAX_RETRIES + 1} attempts: {last_exc}") from exc
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", default=DEFAULT_RECORD, help=f"Zenodo record ID (default: {DEFAULT_RECORD}, harmonized v1.1.0)")
    parser.add_argument("--out", type=Path, default=Path("ihds_harmonized"), help="Output directory (default: ./ihds_harmonized)")
    parser.add_argument("--only", default=None, help="Comma-separated file names to download (default: all files)")
    parser.add_argument("--overwrite", action="store_true", help="Re-download files even if already present and intact")
    parser.add_argument("--dry-run", action="store_true", help="List the files that would be downloaded and exit")
    args = parser.parse_args(argv)

    entries = fetch_entries(args.record)
    if args.only is not None:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        if not wanted:
            raise SystemExit("Empty --only selection; specify one or more comma-separated filenames.")
        known = {entry["key"] for entry in entries}
        unknown = wanted - known
        if unknown:
            raise SystemExit(f"Unknown file(s) for record {args.record}: {', '.join(sorted(unknown))}")
        entries = [entry for entry in entries if entry["key"] in wanted]

    total_mb = sum(int(entry["size"]) for entry in entries) / 1e6
    print(f"Zenodo record {args.record}: {len(entries)} file(s), {total_mb:.1f} MB -> {args.out}/")
    for entry in entries:
        expected_md5(entry)
        print(f"  {entry['key']} ({int(entry['size']) / 1e6:.2f} MB)")
    if args.dry_run:
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    pinned_for_record = _PINNED_FILES if str(args.record) == str(DEFAULT_RECORD) else {}
    if pinned_for_record and args.only is None:
        api_keys = {str(e["key"]) for e in entries}
        missing_pinned = sorted(set(pinned_for_record.keys()) - api_keys)
        if missing_pinned:
            raise SystemExit(
                f"Zenodo API file listing for record {args.record} is missing pinned file(s): {missing_pinned}"
            )
    for entry in entries:
        key = str(entry["key"])
        dest = safe_dest(args.out, key)
        pin_sha = str((pinned_for_record.get(key) or {}).get("sha256") or "") or None
        if not args.overwrite and is_intact(dest, entry, expected_sha256=pin_sha):
            print(f"  {key}: already present and intact, skipping")
            continue
        download(entry, dest, expected_sha256=pin_sha)
    print(f"Done. Harmonized dataset downloaded to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
