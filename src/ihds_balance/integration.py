"""Integrate one source dataset into validated Parquet tables.

Integration gathers a dataset's metadata file(s) and data files into typed,
validated Parquet tables while keeping raw signal values, sampling rates and
coordinate systems unchanged. To make data easy to access across SQL, Python,
R and MATLAB, integration adopts lowercase ``snake_case`` unit-free column
names and records source units, coordinate/axis conventions, original source
column names, quality-control (QC) flags/windows, data licenses/attribution,
and every modification made in ``metadata.json``. Harmonization (common
variable names, units, axes, rounding and sampling across datasets) is a later,
separate step.

A dataset notebook says where its files are and how to read them into DuckDB
tables. This module does the parts that are the same for every dataset:

* ``inventory``: classify every file in the source folder as metadata, data or
  documented-as-ignored, and flag anything unrecognized.
* ``source_manifest``: record the size and SHA-256 of every file used.
* ``catalog_entry`` and ``manifest_source_block``: pull canonical license,
  DOI, repository and attribution metadata from ``catalog/datasets.json`` and
  ``references.bib`` so every release manifest carries redistribution rights.
* ``to_snake_case``, ``rename_table`` and ``check_column_names``: normalize and
  verify unit-free lowercase ``snake_case`` column names.
* ``check_text_table``, ``check_keys``, ``check_signals``,
  ``check_expected_set``, ``check_counts`` and ``check_checksum_manifest``:
  generic integrity and coverage checks shared by notebooks and tests.
* ``write_parquet``, ``write_manifest``, ``validate_release`` and
  ``ReleaseStaging``: stage, verify and promote Parquet tables plus a
  ``readdata``-compatible ``metadata.json`` with provenance and QC metadata.

Tables are passed around as SQL sources: a table or view name, or any
expression valid after ``FROM`` such as ``read_parquet('...')``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import uuid
import warnings
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import duckdb

from ihds_balance import __version__

#: Parquet writer settings shared by all integrated tables.
PARQUET_OPTIONS: Mapping[str, str] = {
    "FORMAT": "parquet",
    "COMPRESSION": "zstd",
    "PARQUET_VERSION": "v1",
}

#: Types DuckDB may infer when sniffing a text table. Anything that is not an
#: integer or a decimal number stays text, so values such as ``Yes``/``No``,
#: dates and durations keep their source representation until harmonization.
TEXT_TYPE_CANDIDATES: tuple[str, ...] = ("BIGINT", "DOUBLE", "VARCHAR")

#: Allowed permissive SPDX identifiers for integrated open datasets.
ALLOWED_PERMISSIVE_LICENSES: frozenset[str] = frozenset({"CC0-1.0", "CC-BY-4.0", "ODC-BY-1.0"})

#: Canonical license text URLs for each allowed SPDX identifier.
LICENSE_URLS: Mapping[str, str] = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "ODC-BY-1.0": "https://opendatacommons.org/licenses/by/1-0/",
}


class IntegrationError(RuntimeError):
    """A required check failed."""


# --------------------------------------------------------------------------- checks


@dataclass(frozen=True)
class Check:
    """The outcome of one check, kept for the record whether it passed or not."""

    name: str
    expected: str
    observed: str
    ok: bool

    @classmethod
    def equal(cls, name: str, expected: object, observed: object) -> Check:
        return cls(name, str(expected), str(observed), expected == observed)


def require(checks: Iterable[Check]) -> list[Check]:
    """Return the checks if all passed; otherwise raise listing the failures."""
    checks = list(checks)
    failed = [c for c in checks if not c.ok]
    if failed:
        lines = "\n".join(f"- {c.name}: expected {c.expected}, observed {c.observed}" for c in failed)
        raise IntegrationError(f"{len(failed)} of {len(checks)} checks failed:\n{lines}")
    return checks


def checks_table(checks: Iterable[Check]) -> list[dict[str, str]]:
    """Rows for displaying checks as a table."""
    return [
        {"ok": "✅" if c.ok else "❌", "check": c.name, "expected": c.expected, "observed": c.observed}
        for c in checks
    ]


# --------------------------------------------------------------------------- SQL text


def sql_literal(value: str | os.PathLike[str]) -> str:
    """Quote a string or path as a SQL string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(name: str) -> str:
    """Quote a column or table name, e.g. ``Time[s]``."""
    return '"' + name.replace('"', '""') + '"'


def sql_list(values: Iterable[str | os.PathLike[str]]) -> str:
    """A SQL list of string literals, e.g. for ``read_csv([...])``."""
    return "[" + ", ".join(sql_literal(v) for v in values) + "]"


def sql_struct(mapping: Mapping[str, str]) -> str:
    """A SQL struct literal with string values, e.g. for ``columns=`` or ``KV_METADATA``."""
    return "{" + ", ".join(f"{sql_literal(k)}: {sql_literal(v)}" for k, v in mapping.items()) + "}"


def describe(con: duckdb.DuckDBPyConnection, source: str) -> list[tuple[str, str]]:
    """Column names and types of a SQL source."""
    return [(r[0], r[1]) for r in con.sql(f"DESCRIBE SELECT * FROM {source}").fetchall()]


def fingerprint(con: duckdb.DuckDBPyConnection, source: str) -> tuple[int, int]:
    """Row count and an order-independent hash of all rows of a SQL source.

    Two sources with the same columns (in the same order and with the same
    types) and the same multiset of rows have the same fingerprint.
    """
    columns = ", ".join(sql_identifier(name) for name, _ in describe(con, source))
    rows, digest = con.sql(
        f"SELECT count(*), coalesce(sum(hash({columns})::HUGEINT), 0) FROM {source}"
    ).fetchall()[0]
    return int(rows), int(digest)


def fingerprint_by_key(
    con: duckdb.DuckDBPyConnection,
    source: str,
    key_col: str,
) -> dict[object, tuple[int, int]]:
    """Per-key row count and order-independent multiset row hash of a SQL source.

    Binds every sample row to its grouping key and exact column values (catching
    swapped keys, shifted channels, or compensating value changes in O(1) memory).
    """
    columns = ", ".join(sql_identifier(name) for name, _ in describe(con, source))
    k = sql_identifier(key_col)
    rows = con.sql(
        f"SELECT {k}, count(*), coalesce(sum(hash({columns})::HUGEINT), 0) FROM {source} GROUP BY {k}"
    ).fetchall()
    return {r[0]: (int(r[1]), int(r[2])) for r in rows}


# --------------------------------------------------------------------------- sources


@dataclass(frozen=True)
class Inventory:
    """Every file in a dataset's source folder, classified."""

    source_dir: Path
    metadata: tuple[str, ...]
    data: tuple[str, ...]
    ignored: Mapping[str, str]
    unrecognized: tuple[str, ...]
    missing_metadata: tuple[str, ...] = field(default=())
    missing_ignored: tuple[str, ...] = field(default=())
    strict_ignored: bool = False
    groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    ambiguous: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    ignored_overlap: tuple[str, ...] = field(default=())

    def paths(self, names: Iterable[str]) -> list[Path]:
        return [self.source_dir / name for name in names]

    def checks(self) -> list[Check]:
        checks = [
            Check(
                "metadata files present",
                "none missing",
                ", ".join(self.missing_metadata) or "none missing",
                not self.missing_metadata,
            ),
        ]
        if self.groups:
            for role, files in self.groups.items():
                checks.append(Check(f"{role} files found", "at least 1", str(len(files)), len(files) > 0))
        else:
            checks.append(Check("data files found", "at least 1", str(len(self.data)), len(self.data) > 0))
        if self.ambiguous:
            checks.append(
                Check(
                    "every data file matches a single role",
                    "no ambiguous files",
                    "; ".join(f"{n}: {', '.join(r)}" for n, r in self.ambiguous.items()),
                    False,
                )
            )
        if self.ignored_overlap:
            checks.append(
                Check(
                    "ignored files do not overlap metadata or data patterns",
                    "no overlapping files",
                    ", ".join(self.ignored_overlap),
                    False,
                )
            )
        if self.missing_ignored:
            checks.append(
                Check(
                    "documented ignored files absent on disk",
                    "none missing" if self.strict_ignored else "recorded",
                    ", ".join(self.missing_ignored),
                    not self.strict_ignored,
                )
            )
        checks.append(
            Check(
                "every file is used or documented as ignored",
                "no unrecognized files",
                ", ".join(self.unrecognized) or "no unrecognized files",
                not self.unrecognized,
            )
        )
        return checks


def inventory(
    source_dir: Path,
    *,
    metadata: Sequence[str],
    data_pattern: str | None = None,
    data_patterns: Mapping[str, str] | None = None,
    ignored: Mapping[str, str] | None = None,
    recursive: bool = False,
    strict_ignored: bool = False,
) -> Inventory:
    """Classify the files inside ``source_dir``.

    Pass either ``data_pattern`` (a single regex for all data files) or
    ``data_patterns`` (a mapping ``role -> regex`` for multi-modal datasets such
    as separate force, angle and marker files). Regular expressions are matched
    against whole file names (or POSIX relative paths from ``source_dir`` when
    ``recursive=True``). ``ignored`` maps names deliberately left out to reasons.
    Classifications are strictly disjoint: any file present in ``ignored`` that
    also matches ``metadata`` or a data pattern is excluded from data/metadata
    and recorded in ``ignored_overlap`` (causing ``checks()`` to fail). Any
    ``ignored`` entry absent from ``source_dir`` is recorded in
    ``missing_ignored`` (failing ``checks()`` when ``strict_ignored=True``).
    """
    if (data_pattern is None) == (data_patterns is None):
        raise ValueError("Pass exactly one of data_pattern or data_patterns")
    ignored = dict(ignored or {})
    if recursive:
        names = sorted(p.relative_to(source_dir).as_posix() for p in source_dir.rglob("*") if p.is_file())
    else:
        names = sorted(p.name for p in source_dir.iterdir() if p.is_file())
    names_set = set(names)
    ignored_set = {n for n in ignored if n in names_set}
    missing_ignored = tuple(n for n in ignored if n not in names_set)
    metadata_set = set(metadata)
    overlap: set[str] = {n for n in ignored_set if n in metadata_set}
    present_metadata = tuple(n for n in metadata if n in names_set and n not in ignored_set)
    if data_patterns is not None:
        groups: dict[str, tuple[str, ...]] = {}
        for role, pat in data_patterns.items():
            matched_role = [n for n in names if re.fullmatch(pat, n) and n not in metadata_set]
            for n in matched_role:
                if n in ignored_set:
                    overlap.add(n)
            groups[role] = tuple(n for n in matched_role if n not in ignored_set)
        matches_by_file: dict[str, list[str]] = {}
        for role, files in groups.items():
            for n in files:
                matches_by_file.setdefault(n, []).append(role)
        ambiguous = {n: tuple(roles) for n, roles in matches_by_file.items() if len(roles) > 1}
        data = tuple(sorted(matches_by_file))
    else:
        assert data_pattern is not None
        groups = {}
        ambiguous = {}
        matched_data = [n for n in names if re.fullmatch(data_pattern, n) and n not in metadata_set]
        for n in matched_data:
            if n in ignored_set:
                overlap.add(n)
        data = tuple(n for n in matched_data if n not in ignored_set)
    used = set(present_metadata) | set(data)
    return Inventory(
        source_dir=source_dir,
        metadata=present_metadata,
        data=data,
        ignored={n: r for n, r in ignored.items() if n in names_set},
        unrecognized=tuple(n for n in names if n not in used and n not in ignored_set),
        missing_metadata=tuple(n for n in metadata if n not in names_set),
        missing_ignored=missing_ignored,
        strict_ignored=strict_ignored,
        groups=groups,
        ambiguous=ambiguous,
        ignored_overlap=tuple(sorted(overlap)),
    )


#: Default case-insensitive tokens treated as missing by ``opt_float`` / ``opt_int``.
_DEFAULT_MISSING_TOKENS: frozenset[str] = frozenset({"", "na", "nan", "none"})


def sha256_file(path: Path | str) -> str:
    """Return the lowercase hex SHA-256 digest of a file using streaming reads."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sha256(path: Path) -> str:
    return sha256_file(path)


def opt_str(val: str | None) -> str | None:
    """Strip an optional text token, returning ``None`` when absent or blank."""
    if val is None:
        return None
    s = val.strip()
    return s if s else None


def opt_float(
    val: str | None,
    *,
    missing_tokens: frozenset[str] = _DEFAULT_MISSING_TOKENS,
) -> float | None:
    """Parse an optional float token, returning ``None`` on blank or missing-value tokens."""
    if val is None:
        return None
    s = val.strip()
    if not s or s.lower() in missing_tokens:
        return None
    return float(s)


def opt_int(
    val: str | None,
    *,
    missing_tokens: frozenset[str] = _DEFAULT_MISSING_TOKENS,
) -> int | None:
    """Parse an optional integer token (accepting integral float strings like ``'1.0'``)."""
    fval = opt_float(val, missing_tokens=missing_tokens)
    if fval is None:
        return None
    if not math.isfinite(fval) or not fval.is_integer():
        raise ValueError(f"Expected integral value, got {val!r}")
    return int(fval)


def opt_bool(val: str | None) -> bool | None:
    """Parse an optional boolean token (``true/1/yes`` vs ``false/0/no``)."""
    if val is None:
        return None
    s = val.strip().lower()
    if not s:
        return None
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise ValueError(f"Unexpected boolean token: {val!r}")


def read_tsv_records(
    raw_bytes: bytes,
    *,
    delimiter: str = "\t",
    encoding: str = "utf-8-sig",
    errors: str = "replace",
    skip_comments: bool = True,
) -> list[dict[str, str]]:
    """Decode delimited text bytes into ``csv.DictReader`` rows, skipping blank and optional ``#`` lines."""
    lines = [
        line
        for line in raw_bytes.decode(encoding, errors=errors).splitlines()
        if line.strip() and not (skip_comments and line.startswith("#"))
    ]
    return list(csv.DictReader(lines, delimiter=delimiter))


def source_manifest(
    con: duckdb.DuckDBPyConnection, inv: Inventory, *, table: str = "sources", workers: int = 8
) -> str:
    """Create a table listing each file used, its role, size and SHA-256. Returns the table name."""
    if inv.groups:
        data_files = [(n, role) for role, files in inv.groups.items() for n in files]
    else:
        data_files = [(n, "data") for n in inv.data]
    files = [(n, "metadata") for n in inv.metadata] + data_files
    with ThreadPoolExecutor(max_workers=workers) as pool:
        digests = list(pool.map(_sha256, inv.paths(n for n, _ in files)))
    rows = [
        (name, role, (inv.source_dir / name).stat().st_size, digest)
        for (name, role), digest in zip(files, digests, strict=True)
    ]
    con.execute(
        f"CREATE OR REPLACE TABLE {sql_identifier(table)} "
        "(file VARCHAR, role VARCHAR, bytes BIGINT, sha256 VARCHAR)"
    )
    con.executemany(f"INSERT INTO {sql_identifier(table)} VALUES (?, ?, ?, ?)", rows)
    return sql_identifier(table)


def read_headers(paths: Iterable[Path], *, encoding: str = "utf-8") -> dict[str, list[str]]:
    """Group files by their first line (without the line ending)."""
    headers: dict[str, list[str]] = {}
    for path in paths:
        with path.open(encoding=encoding) as f:
            headers.setdefault(f.readline().rstrip("\r\n"), []).append(path.name)
    return headers


# --------------------------------------------------------------------------- naming


_SNAKE_CASE_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
_TRAILING_UNIT_RE = re.compile(r"\s*(?:\[[^\]]*\]|\([^)]*\))\s*$")


def to_snake_case(name: str) -> str:
    """Convert a source column header to a unit-free lowercase ``snake_case`` identifier.

    Strips a trailing bracketed or parenthesized unit such as ``[s]`` or ``(N)``,
    splits CamelCase boundaries, replaces non-alphanumeric separators with ``_``,
    and lowercases the result. For ambiguous acronyms (e.g. ``COPx`` -> ``cop_x``),
    pass an explicit mapping or override.
    """
    stem = _TRAILING_UNIT_RE.sub("", name.strip())
    stem = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", stem)
    stem = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", stem)
    stem = re.sub(r"[^A-Za-z0-9]+", "_", stem)
    return stem.strip("_").lower()


def is_snake_case(name: str) -> bool:
    """Return True if ``name`` is a valid lowercase ASCII ``snake_case`` identifier."""
    return bool(_SNAKE_CASE_RE.fullmatch(name))


def rename_table(
    con: duckdb.DuckDBPyConnection,
    source: str,
    target: str,
    column_map: Mapping[str, str],
) -> dict[str, str]:
    """Create or replace ``target`` from ``source`` renaming columns via ``column_map``.

    ``column_map`` maps source column names to target names. Every column of
    ``source`` not present in ``column_map`` keeps its name. Raises ``ValueError``
    if ``column_map`` references unknown columns or produces duplicate target
    names. Returns a dict of ``{source_name: target_name}`` for columns whose
    name changed.
    """
    src_cols = [name for name, _ in describe(con, source)]
    unknown = [c for c in column_map if c not in src_cols]
    if unknown:
        raise ValueError(f"column_map references columns not in {source}: {unknown}")
    new_cols = [column_map.get(c, c) for c in src_cols]
    seen: dict[str, str] = {}
    dupes: list[str] = []
    for c in new_cols:
        key_ci = c.lower()
        if key_ci in seen:
            dupes.append(f"{seen[key_ci]} / {c}")
        else:
            seen[key_ci] = c
    if dupes:
        raise ValueError(f"column_map produces duplicate (case-insensitive) target column names: {sorted(dupes)}")
    select_expr = ", ".join(
        f"{sql_identifier(old)} AS {sql_identifier(new)}" if old != new else sql_identifier(old)
        for old, new in zip(src_cols, new_cols, strict=True)
    )
    con.execute(f"CREATE OR REPLACE TABLE {sql_identifier(target)} AS SELECT {select_expr} FROM {source}")
    actual_cols = [name for name, _ in describe(con, target)]
    if actual_cols != new_cols:
        raise ValueError(f"rename_table resulted in unexpected columns: expected {new_cols}, observed {actual_cols}")
    return {old: new for old, new in zip(src_cols, new_cols, strict=True) if old != new}


def check_column_names(con: duckdb.DuckDBPyConnection, source: str, *, label: str | None = None) -> list[Check]:
    """Every column in ``source`` is a plain ASCII lowercase ``snake_case`` identifier."""
    cols = [name for name, _ in describe(con, source)]
    invalid = [c for c in cols if not is_snake_case(c)]
    tag = label or source
    return [
        Check(
            f"{tag}: column names are lowercase snake_case without units",
            f"{len(cols)} valid identifiers",
            "all valid" if not invalid else f"invalid: {', '.join(invalid)}",
            not invalid,
        )
    ]


# --------------------------------------------------------------------------- generic checks


_TEXT_PARSERS = {"BIGINT": int, "DOUBLE": float, "VARCHAR": str}


def _cell_equal(parse: object, text: str, value: object) -> bool:
    if text == "":
        return value is None
    try:
        expected = parse(text)  # type: ignore[operator]
    except ValueError:
        return False
    if isinstance(expected, float) and isinstance(value, float) and math.isnan(expected) and math.isnan(value):
        return True
    return expected == value


def check_text_table(
    con: duckdb.DuckDBPyConnection,
    table: str,
    path: Path,
    *,
    delimiter: str = "\t",
    encoding: str = "utf-8",
    column_map: Mapping[str, str] | None = None,
) -> list[Check]:
    """Every cell of ``table`` equals its source text, parsed exactly by Python.

    Use it for small text tables such as metadata files: it re-reads ``path``
    with the ``csv`` module and compares, in file order, each value with
    ``int(text)``, ``float(text)`` (correctly rounded) or the text itself, and
    an empty field with NULL. Supports the types in ``TEXT_TYPE_CANDIDATES``.
    If columns were renamed on load, pass ``column_map`` (``source_name -> name``).
    """
    with path.open(newline="", encoding=encoding) as f:
        rows = list(csv.reader(f, delimiter=delimiter))
    raw_header = rows[0] if rows else []
    header = [column_map.get(h, h) for h in raw_header] if column_map else raw_header
    text_rows = rows[1:] if rows else []
    schema = describe(con, table)
    typed_rows = con.sql(f"SELECT * FROM {table}").fetchall()
    unsupported = sorted({kind for _, kind in schema if kind not in _TEXT_PARSERS})
    columns_match = header == [name for name, _ in schema]
    mismatches: dict[str, int] = {}
    ragged_rows = 0
    comparable = bool(rows) and not unsupported and columns_match and len(text_rows) == len(typed_rows)
    if comparable:
        parsers = [_TEXT_PARSERS[kind] for _, kind in schema]
        for text_row, typed_row in zip(text_rows, typed_rows, strict=True):
            if len(text_row) != len(schema):
                ragged_rows += 1
                continue
            for (name, _), parse, text, value in zip(schema, parsers, text_row, typed_row, strict=True):
                if not _cell_equal(parse, text, value):
                    mismatches[name] = mismatches.get(name, 0) + 1
    if not rows:
        observed = "empty file"
    elif unsupported:
        observed = f"unsupported types {unsupported}"
    elif not columns_match:
        observed = "column names differ"
    elif len(text_rows) != len(typed_rows):
        observed = "row counts differ"
    elif ragged_rows or mismatches:
        parts = ([f"{ragged_rows} ragged rows"] if ragged_rows else []) + [
            f"{n}: {k}" for n, k in mismatches.items()
        ]
        observed = ", ".join(parts)
    else:
        observed = "0 differences"
    return [
        Check.equal(f"{path.name}: column names", header, [name for name, _ in schema]),
        Check.equal(f"{path.name}: rows", len(text_rows), len(typed_rows)),
        Check(
            f"{path.name}: every value equals its source text",
            f"{len(text_rows) * len(schema):,} values, 0 differences",
            observed,
            comparable and not ragged_rows and not mismatches,
        ),
    ]


_INT_TYPES = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT"}


def _key_types_compatible(t1: str, t2: str) -> bool:
    if t1 == t2:
        return True
    return t1 in _INT_TYPES and t2 in _INT_TYPES


def check_keys(
    con: duckdb.DuckDBPyConnection,
    trials: str,
    signals: str,
    key: str,
    *,
    label: str | None = None,
) -> list[Check]:
    """The trial key is unique in ``trials``, types match, and both tables have the same key set."""
    prefix = f"{label}: " if label else ""
    k = sql_identifier(key)
    t_schema = dict(describe(con, trials))
    s_schema = dict(describe(con, signals))
    t_type = t_schema.get(key)
    s_type = s_schema.get(key)
    types_ok = t_type is not None and s_type is not None and _key_types_compatible(t_type, s_type)
    rows, distinct, nulls = con.sql(
        f"SELECT count(*), count(DISTINCT {k}), count(*) FILTER (WHERE {k} IS NULL) FROM {trials}"
    ).fetchall()[0]
    s_distinct, s_nulls = con.sql(
        f"SELECT count(DISTINCT {k}), count(*) FILTER (WHERE {k} IS NULL) FROM {signals}"
    ).fetchall()[0]
    if types_ok:
        only_trials, only_signals = con.sql(
            f"""
            WITH t AS (SELECT DISTINCT {k} AS k FROM {trials} WHERE {k} IS NOT NULL),
                 s AS (SELECT DISTINCT {k} AS k FROM {signals} WHERE {k} IS NOT NULL)
            SELECT (SELECT count(*) FROM t ANTI JOIN s USING (k)),
                   (SELECT count(*) FROM s ANTI JOIN t USING (k))
            """
        ).fetchall()[0]
    else:
        only_trials, only_signals = distinct, s_distinct
    return [
        Check(
            f"{prefix}{key} column types are compatible",
            f"matching types (metadata={t_type})",
            f"metadata={t_type}, signals={s_type}",
            types_ok,
        ),
        Check.equal(f"{prefix}{key} has no missing values in the metadata", 0, nulls),
        Check.equal(f"{prefix}{key} has no missing values in the signals", 0, s_nulls),
        Check.equal(f"{prefix}{key} is unique in the metadata", rows, distinct),
        Check.equal(f"{prefix}distinct {key} counts match", distinct, s_distinct),
        Check.equal(f"{prefix}every {key} in the metadata has signals", 0, only_trials),
        Check.equal(f"{prefix}every {key} in the signals has metadata", 0, only_signals),
    ]


def check_signals(
    con: duckdb.DuckDBPyConnection,
    signals: str,
    *,
    key: str,
    time: str,
    sampling_rate: float,
    samples_per_key: int | None = None,
    start_time: float | None = None,
    tolerance: float = 1e-9,
    allow_nulls: bool = False,
    label: str | None = None,
) -> list[Check]:
    """Checks for time series sampled at a constant rate, one series per key.

    ``key`` and ``time`` must never be missing, every floating-point value must
    be finite, time stamps must not repeat within a key, and consecutive time
    stamps must differ by ``1/sampling_rate`` within ``tolerance``. By default
    value columns may not contain NULLs; set ``allow_nulls=True`` for modalities
    with legitimate missing samples (such as occluded optical markers) so the
    NULL count is recorded without failing the check.
    """
    prefix = f"{label}: " if label else ""
    columns = describe(con, signals)
    values = [name for name, _ in columns if name != key]
    floats = [name for name, kind in columns if kind in ("DOUBLE", "FLOAT")]
    k, t = sql_identifier(key), sql_identifier(time)
    nulls = " + ".join(f"({sql_identifier(c)} IS NULL)::INT" for c in values) or "0"
    nonfinite = " + ".join(f"coalesce(NOT isfinite({sql_identifier(c)}), false)::INT" for c in floats) or "0"
    step = 1.0 / sampling_rate
    (
        n_keys,
        null_keys,
        null_times,
        n_min,
        n_max,
        keys_with_repeats,
        keys_without_dt,
        t0_min,
        t0_max,
        max_step_error,
        n_nulls,
        n_nonfinite,
    ) = con.sql(
        f"""
        WITH _ihds_sig AS (
            SELECT {k} AS k, {t} AS t_raw, {t}::DOUBLE AS t, {nulls} AS nulls, {nonfinite} AS nonfinite
            FROM {signals}
        ), _ihds_dt AS (
            SELECT k, t_raw, t, t - lag(t) OVER (PARTITION BY k ORDER BY t_raw) AS dt
            FROM _ihds_sig
            WHERE k IS NOT NULL
        ), _ihds_per_key AS (
            SELECT k, count(*) AS n, count(DISTINCT t_raw) AS n_t, min(t) AS t0,
                   max(abs(dt - {step!r})) AS step_error
            FROM _ihds_dt
            GROUP BY k
        ), _ihds_totals AS (
            SELECT count(*) FILTER (WHERE k IS NULL) AS null_keys,
                   count(*) FILTER (WHERE t_raw IS NULL) AS null_times,
                   coalesce(sum(nulls), 0) AS n_nulls,
                   coalesce(sum(nonfinite), 0) AS n_nonfinite
            FROM _ihds_sig
        )
        SELECT (SELECT count(*) FROM _ihds_per_key),
               _ihds_totals.null_keys,
               _ihds_totals.null_times,
               (SELECT min(n) FROM _ihds_per_key),
               (SELECT max(n) FROM _ihds_per_key),
               (SELECT count(*) FILTER (WHERE n_t <> n) FROM _ihds_per_key),
               (SELECT count(*) FILTER (WHERE n < 2) FROM _ihds_per_key),
               (SELECT min(t0) FROM _ihds_per_key),
               (SELECT max(t0) FROM _ihds_per_key),
               (SELECT max(step_error) FROM _ihds_per_key),
               _ihds_totals.n_nulls,
               _ihds_totals.n_nonfinite
        FROM _ihds_totals
        """
    ).fetchall()[0]
    if max_step_error is None:
        step_observed = "no Δt"
    elif keys_without_dt:
        step_observed = f"{keys_without_dt} series with < 2 samples; max |Δt − {step:g}| = {max_step_error:.3g}"
    else:
        step_observed = f"max |Δt − {step:g}| = {max_step_error:.3g}"
    step_ok = (
        max_step_error is not None
        and not math.isnan(max_step_error)
        and keys_without_dt == 0
        and max_step_error <= tolerance
    )
    if allow_nulls:
        null_checks = [
            Check.equal(f"{prefix}{time} has no missing values", 0, null_times),
            Check(f"{prefix}missing signal values (allowed)", "documented", f"{n_nulls:,} NULL cells", True),
        ]
    else:
        null_checks = [Check.equal(f"{prefix}no missing values", 0, n_nulls)]
    checks = [
        Check.equal(f"{prefix}{key} has no missing values in the signals", 0, null_keys),
        *null_checks,
        Check.equal(f"{prefix}no NaN or infinite values", 0, n_nonfinite),
        Check.equal(f"{prefix}no repeated {time} within a {key}", 0, keys_with_repeats),
        Check(
            f"{prefix}constant sampling at {sampling_rate:g} Hz",
            f"|Δt − {step:g}| ≤ {tolerance:g}",
            step_observed,
            step_ok,
        ),
    ]
    if samples_per_key is not None:
        checks.append(
            Check(
                f"{prefix}samples per {key}",
                str(samples_per_key),
                "no series" if n_min is None else (f"{n_min}" if n_min == n_max else f"{n_min} to {n_max}"),
                n_min == n_max == samples_per_key,
            )
        )
    if start_time is not None:
        t0_valid = (
            t0_min is not None
            and t0_max is not None
            and not math.isnan(t0_min)
            and not math.isnan(t0_max)
        )
        checks.append(
            Check(
                f"{prefix}first {time} of every {key}",
                f"{start_time:g}",
                "no samples"
                if t0_min is None or t0_max is None
                else (f"{t0_min:g}" if t0_min == t0_max else f"{t0_min:g} to {t0_max:g}"),
                t0_valid
                and abs(t0_min - start_time) <= tolerance
                and abs(t0_max - start_time) <= tolerance,
            )
        )
    checks.append(Check(f"{prefix}series found", "at least 1", str(n_keys), n_keys > 0))
    return checks


def check_expected_set(
    name: str,
    expected: Iterable[str],
    observed: Iterable[str],
    *,
    allow_missing: Iterable[str] = (),
) -> Check:
    """Assert that ``observed`` equals ``expected - allow_missing`` exactly."""
    exp_set = set(expected)
    allow_set = set(allow_missing)
    obs_set = set(observed)
    invalid_allow = sorted(allow_set - exp_set)
    target = exp_set - allow_set
    missing = sorted(target - obs_set)
    unexpected = sorted(obs_set - target)
    ok = not invalid_allow and not missing and not unexpected
    if ok:
        obs_desc = f"{len(obs_set)} matching items"
    else:
        parts = []
        if invalid_allow:
            parts.append(f"allow_missing not in expected ({len(invalid_allow)}): {', '.join(invalid_allow[:5])}")
        if missing:
            parts.append(f"missing ({len(missing)}): {', '.join(missing[:5])}")
        if unexpected:
            parts.append(f"unexpected ({len(unexpected)}): {', '.join(unexpected[:5])}")
        obs_desc = "; ".join(parts)
    exp_desc = f"{len(target)} expected items" + (f" ({len(allow_set)} documented missing)" if allow_set else "")
    return Check(name, exp_desc, obs_desc, ok)


def check_counts(
    name: str,
    expected: Mapping[object, int],
    observed: Mapping[object, int],
) -> Check:
    """Assert exact per-group non-negative integer counts preserving key types (e.g., ``1`` != ``'1'``)."""
    invalid: list[str] = []
    exp_dict: dict[tuple[str, object], int] = {}
    obs_dict: dict[tuple[str, object], int] = {}
    for label, src, dst in (("expected", expected, exp_dict), ("observed", observed, obs_dict)):
        for k, v in src.items():
            if not _is_strict_int(v) or v < 0:
                invalid.append(f"{label}[{k!r}]={v!r} (must be non-negative int)")
            else:
                dst[(type(k).__qualname__, k)] = v
    if invalid:
        return Check(
            name,
            "non-negative integer counts",
            "; ".join(invalid[:8]),
            False,
        )
    diffs = []
    for tk in sorted(set(exp_dict) | set(obs_dict), key=lambda x: (x[0], repr(x[1]))):
        ev = exp_dict.get(tk)
        ov = obs_dict.get(tk)
        if ev != ov:
            diffs.append(f"{tk[1]!r} ({tk[0]}): exp={ev} obs={ov}")
    return Check(
        name,
        f"{len(exp_dict)} groups matching expected counts",
        "all match" if not diffs else "; ".join(diffs[:8]) + (f" (+{len(diffs) - 8} more)" if len(diffs) > 8 else ""),
        not diffs,
    )


def check_checksum_manifest(
    name: str,
    manifest_path: Path,
    root_dir: Path,
    *,
    expected_manifest_sha256: str | None = None,
    file_pattern: str | None = None,
    workers: int = 8,
) -> list[Check]:
    """Verify an upstream SHA-256 manifest file and every matching file on disk.

    Optionally pins the manifest file itself via ``expected_manifest_sha256`` so
    deleting both a file and its checksum line cannot pass silently. Requires at
    least one valid matching checksum record.
    """
    checks: list[Check] = []
    if not manifest_path.is_file():
        return [Check(f"{name}: checksum manifest exists", str(manifest_path.name), "missing", False)]
    actual_manifest_sha = _sha256(manifest_path)
    if expected_manifest_sha256 is not None:
        checks.append(
            Check.equal(
                f"{name}: pinned manifest SHA-256",
                expected_manifest_sha256.lower(),
                actual_manifest_sha.lower(),
            )
        )
    expected: dict[str, str] = {}
    malformed = 0
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            malformed += 1
            continue
        digest, rel = parts[0].lower(), parts[1].strip().lstrip("*")
        if file_pattern is None or re.fullmatch(file_pattern, rel):
            expected[rel] = digest
    if malformed:
        checks.append(Check.equal(f"{name}: manifest lines well-formed", 0, malformed))
    if not expected:
        checks.append(
            Check(
                f"{name}: checksum manifest contains >= 1 matching entry",
                ">= 1 record",
                "0 records",
                False,
            )
        )
        return checks
    missing = sorted(rel for rel in expected if not (root_dir / rel).is_file())
    checks.append(
        Check(
            f"{name}: all {len(expected)} listed files exist",
            "0 missing",
            "0 missing" if not missing else f"{len(missing)} missing: {', '.join(missing[:5])}",
            not missing,
        )
    )
    present = sorted(rel for rel in expected if (root_dir / rel).is_file())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        digests = list(pool.map(_sha256, [root_dir / rel for rel in present]))
    mismatched = [rel for rel, d in zip(present, digests, strict=True) if d.lower() != expected[rel]]
    checks.append(
        Check(
            f"{name}: SHA-256 digests match manifest",
            f"{len(expected)} matching",
            f"{len(present) - len(mismatched)}/{len(expected)} matching"
            + (f"; mismatched: {', '.join(mismatched[:5])}" if mismatched else ""),
            not missing and not mismatched,
        )
    )
    return checks


# --------------------------------------------------------------------------- catalog & attribution


def repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing ``catalog/datasets.json``.

    Checks ``$IHDS_REPO_ROOT`` when set, then walks upward from ``start`` (or
    this module).
    """
    env_root = os.environ.get("IHDS_REPO_ROOT")
    if start is None and env_root:
        candidate = Path(env_root).expanduser().resolve()
        if (candidate / "catalog" / "datasets.json").is_file():
            return candidate
    base = Path(start) if start is not None else Path(__file__).resolve()
    for candidate in (base, *base.parents):
        if (candidate / "catalog" / "datasets.json").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate repository root containing catalog/datasets.json "
        "(run from a checkout or set IHDS_REPO_ROOT)"
    )


def parse_bibtex(bib_path: Path) -> dict[str, dict[str, str]]:
    """Parse a BibTeX file into ``{key: {entry_type, field: value, ...}}``."""
    text = bib_path.read_text(encoding="utf-8")
    entries: dict[str, dict[str, str]] = {}
    i = 0
    n = len(text)
    while i < n:
        at = text.find("@", i)
        if at == -1:
            break
        m = re.match(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", text[at:])
        if not m:
            i = at + 1
            continue
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        pos = at + m.end()
        depth = 1
        body_start = pos
        while pos < n and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        body = text[body_start : pos - 1]
        fields: dict[str, str] = {"_entry_type": entry_type}
        j = 0
        blen = len(body)
        while j < blen:
            fm = re.match(r"\s*([A-Za-z0-9_-]+)\s*=\s*", body[j:])
            if not fm:
                j += 1
                continue
            fname = fm.group(1).lower()
            j += fm.end()
            if j >= blen:
                break
            if body[j] == "{":
                d = 1
                vstart = j + 1
                j += 1
                while j < blen and d > 0:
                    if body[j] == "{":
                        d += 1
                    elif body[j] == "}":
                        d -= 1
                    j += 1
                val = body[vstart : j - 1]
            elif body[j] == '"':
                vstart = j + 1
                j += 1
                while j < blen and body[j] != '"':
                    if body[j] == "\\" and j + 1 < blen:
                        j += 2
                        continue
                    j += 1
                val = body[vstart:j]
                j += 1
            else:
                vstart = j
                while j < blen and body[j] not in ",\n\r":
                    j += 1
                val = body[vstart:j]
            fields[fname] = re.sub(r"\s+", " ", val.strip())
            while j < blen and body[j] in " \t\r\n,":
                j += 1
        entries[key] = fields
        i = pos
    return entries


def catalog_entry(dataset: str, *, catalog_path: Path | None = None) -> dict[str, object]:
    """Return the canonical catalog entry for ``dataset`` from ``catalog/datasets.json``."""
    cpath = Path(catalog_path) if catalog_path is not None else repo_root() / "catalog" / "datasets.json"
    doc = json.loads(cpath.read_text(encoding="utf-8"))
    for entry in doc["datasets"]:
        if entry["id"] == dataset:
            return dict(entry)
    raise KeyError(f"Dataset {dataset!r} not found in {cpath}")


def _clean_bib_text(value: str) -> str:
    return value.replace("{", "").replace("}", "").strip()


def manifest_source_block(
    dataset: str,
    *,
    catalog_path: Path | None = None,
    bib_path: Path | None = None,
) -> dict[str, object]:
    """Build the standardized release-manifest ``source`` license/attribution block."""
    entry = catalog_entry(dataset, catalog_path=catalog_path)
    spdx = str(entry["license_spdx"])
    if spdx not in ALLOWED_PERMISSIVE_LICENSES:
        raise ValueError(f"Dataset {dataset!r} license {spdx!r} is not in allowed permissive set")
    root = Path(catalog_path).parents[1] if catalog_path is not None else repo_root()
    bpath = Path(bib_path) if bib_path is not None else root / "references.bib"
    creators: list[str] = []
    bib_title: str | None = None
    bib_year: int | str | None = entry.get("year")
    bib_publisher: str | None = str(entry.get("repository") or "") or None
    if bpath.is_file():
        bib = parse_bibtex(bpath)
        keys = list(entry.get("bibtex_keys") or [])  # type: ignore[arg-type]
        preferred = next((k for k in keys if str(k).endswith("_data") and k in bib), None) or next(
            (k for k in keys if k in bib), None
        )
        if preferred:
            rec = bib[preferred]
            if rec.get("author"):
                creators = [_clean_bib_text(a) for a in rec["author"].split(" and ") if a.strip()]
            if rec.get("title"):
                bib_title = _clean_bib_text(rec["title"])
            if rec.get("year"):
                bib_year = int(rec["year"]) if rec["year"].isdigit() else rec["year"]
            if rec.get("publisher"):
                bib_publisher = _clean_bib_text(rec["publisher"])
    result: dict[str, object] = {
        "license_spdx": spdx,
        "license_url": LICENSE_URLS[spdx],
        "license_verified_date": entry.get("license_verified_date"),
        "repository": entry.get("repository"),
        "doi_data": entry.get("doi_data"),
        "doi_data_concept": entry.get("doi_data_concept"),
        "doi_article": entry.get("doi_article"),
        "version": entry.get("version"),
        "attribution": {
            "creators": creators,
            "title": bib_title or entry.get("title"),
            "year": bib_year,
            "publisher": bib_publisher,
            "version": entry.get("version"),
            "doi": entry.get("doi_data"),
        },
    }
    comp = entry.get("component_sources")
    if isinstance(comp, list) and comp:
        result["component_sources"] = [dict(c) for c in comp]
    return result


def _git_provenance(root: Path) -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            ).stdout.strip()
        )
        return commit, dirty
    except Exception:
        return None, None


# --------------------------------------------------------------------------- writing


@dataclass(frozen=True)
class WrittenTable:
    path: Path
    rows: int
    columns: int
    bytes: int
    row_groups: int
    checks: list[Check]

    def summary(self) -> dict[str, object]:
        return {
            "file": self.path.name,
            "rows": self.rows,
            "columns": self.columns,
            "MB": round(self.bytes / 1e6, 2),
            "row groups": self.row_groups,
        }


def provenance(dataset: str, stage: str, producer: str, **extra: str) -> dict[str, str]:
    """Deterministic key-value metadata stored in the footer of each Parquet file.

    Omits wall-clock timestamps (which are recorded in ``metadata.json``) so
    consecutive rebuilds from identical inputs produce byte-identical Parquet
    files.
    """
    return {
        "ihds.dataset": dataset,
        "ihds.stage": stage,
        "ihds.producer": producer,
        "ihds.toolkit_version": __version__,
        "ihds.duckdb_version": duckdb.__version__,
        **{f"ihds.{k}": v for k, v in extra.items()},
    }


def write_parquet(
    con: duckdb.DuckDBPyConnection,
    source: str,
    path: Path,
    *,
    order_by: Sequence[str] = (),
    metadata: Mapping[str, str] | None = None,
    options: Mapping[str, str] = PARQUET_OPTIONS,
) -> WrittenTable:
    """Write ``source`` to ``path`` as Parquet, verified before it replaces any existing file.

    The file is first written next to ``path``. Its schema and content
    fingerprint are compared with ``source``; only if both match is it moved to
    ``path``. Otherwise the partial file is removed and ``IntegrationError`` is
    raised, leaving any earlier ``path`` untouched.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.partial")
    order = f" ORDER BY {', '.join(sql_identifier(c) for c in order_by)}" if order_by else ""
    settings = ", ".join(f"{k} {v}" for k, v in options.items())
    if metadata:
        settings += f", KV_METADATA {sql_struct(metadata)}"
    try:
        con.execute(f"COPY (SELECT * FROM {source}{order}) TO {sql_literal(partial)} ({settings})")
        written = f"read_parquet({sql_literal(partial)})"
        expected_schema, observed_schema = describe(con, source), describe(con, written)
        expected_print, observed_print = fingerprint(con, source), fingerprint(con, written)
        checks = require(
            [
                Check(
                    f"{path.name}: column names and types",
                    f"{len(expected_schema)} columns as in the source",
                    "identical"
                    if observed_schema == expected_schema
                    else f"differs: {sorted(set(observed_schema) ^ set(expected_schema))}",
                    observed_schema == expected_schema,
                ),
                Check(
                    f"{path.name}: rows and content",
                    f"{expected_print[0]:,} rows identical to the source",
                    "identical"
                    if observed_print == expected_print
                    else f"{observed_print[0]:,} rows, content differs",
                    observed_print == expected_print,
                ),
            ]
        )
        row_groups = con.sql(
            f"SELECT num_row_groups FROM parquet_file_metadata({sql_literal(partial)})"
        ).fetchall()[0][0]
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return WrittenTable(
        path=path,
        rows=expected_print[0],
        columns=len(expected_schema),
        bytes=path.stat().st_size,
        row_groups=int(row_groups),
        checks=checks,
    )


def column_dictionary(
    con: duckdb.DuckDBPyConnection,
    source: str,
    specs: Mapping[str, Mapping[str, object]],
    *,
    source_names: Mapping[str, str] | None = None,
) -> dict[str, dict[str, object]]:
    """Build a per-column metadata dictionary verified against ``source``'s schema.

    ``specs`` maps each column name in ``source`` to metadata fields such as
    ``description``, ``unit`` (UCUM) and ``axis``. ``source_names`` optionally
    maps ``column_name -> original_source_header`` (recorded as ``source_name``
    when it differs from the normalized column name). Raises ``ValueError`` if
    ``specs`` does not match the columns of ``source``.
    """
    schema = describe(con, source)
    actual = [name for name, _ in schema]
    missing = [c for c in actual if c not in specs]
    extra = [c for c in specs if c not in actual]
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing specs for {missing}")
        if extra:
            parts.append(f"unknown columns in specs {extra}")
        raise ValueError(f"column_dictionary mismatch for {source}: {'; '.join(parts)}")
    source_names = source_names or {}
    out: dict[str, dict[str, object]] = {}
    for name, dtype in schema:
        spec = dict(specs[name])
        if "type" in spec and str(spec["type"]).lower() != dtype.lower():
            raise ValueError(
                f"column_dictionary cannot override calculated type for {source}.{name}: "
                f"calculated {dtype.lower()!r}, got {spec['type']!r}"
            )
        entry: dict[str, object] = {"type": dtype.lower(), **spec}
        orig = source_names.get(name)
        if orig is not None and orig != name:
            entry.setdefault("source_name", orig)
        out[name] = entry
    return out


_RESERVED_RESOURCE_FIELDS = frozenset(
    {"path", "format", "bytes", "rows", "row_groups", "sha256", "column_count"}
)
_RESERVED_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "dataset",
        "stage",
        "producer",
        "toolkit_version",
        "created_utc",
        "duckdb_version",
        "git_commit",
        "git_dirty",
        "notebook_sha256",
        "catalog_sha256",
        "toolkit_sha256",
        "bibliography_sha256",
        "lockfile_sha256",
        "source",
        "resources",
        "coordinate_system",
        "modifications",
    }
)

MANIFEST_SCHEMA_VERSION = "1.1"
HARMONIZED_SCHEMA_VERSION = "1.2"
ALLOWED_TIME_BASES = frozenset({"uniform", "nominal", "irregular", "event", "summary"})
ALLOWED_FORCE_POLARITIES = frozenset({"on_participant", "on_plate", "uncalibrated"})
ALLOWED_POSITIVE_DIRECTIONS = frozenset(
    {"anterior", "posterior", "right", "left", "up", "down", "unverified", "not_applicable"}
)


def source_semantics_entry(dataset: str, *, root: Path | None = None) -> dict[str, object] | None:
    """Return immutable source-fact semantics for ``dataset`` from ``catalog/source_semantics.json``."""
    base = root if root is not None else repo_root()
    spath = base / "catalog" / "source_semantics.json"
    if not spath.is_file():
        return None
    doc = json.loads(spath.read_text(encoding="utf-8"))
    entry = doc.get("datasets", {}).get(dataset)
    return dict(entry) if isinstance(entry, Mapping) else None


def registered_qc_reasons(*, root: Path | None = None) -> set[str]:
    """Return the canonical set of enumerated ``qc_reasons`` tags from ``catalog/qc_reasons.json``."""
    base = root if root is not None else repo_root()
    qpath = base / "catalog" / "qc_reasons.json"
    doc = json.loads(qpath.read_text(encoding="utf-8"))
    return set(doc["tags"].keys())


def _normalize_references(extra_dict: dict[str, object], source_block: Mapping[str, object] | None) -> None:
    refs = extra_dict.get("references")
    if isinstance(refs, Mapping):
        norm = dict(refs)
        if "source_dataset" in norm and "data" not in norm:
            norm["data"] = norm.pop("source_dataset")
        if source_block:
            if source_block.get("doi_data") and "data" not in norm:
                norm["data"] = f"https://doi.org/{source_block['doi_data']}"
            if source_block.get("doi_data_concept") and "data_concept" not in norm:
                norm["data_concept"] = f"https://doi.org/{source_block['doi_data_concept']}"
            if source_block.get("doi_article") and "article" not in norm:
                norm["article"] = f"https://doi.org/{source_block['doi_article']}"
        extra_dict["references"] = norm


def write_manifest(
    directory: Path,
    tables: Mapping[str, WrittenTable],
    *,
    dataset: str,
    stage: str,
    producer: str,
    resource_meta: Mapping[str, Mapping[str, object]] | None = None,
    coordinate_system: Mapping[str, object] | None = None,
    modifications: Sequence[Mapping[str, object]] | None = None,
    source: Mapping[str, object] | None = None,
    auto_catalog: bool = True,
    catalog_path: Path | None = None,
    bib_path: Path | None = None,
    extra: Mapping[str, object] | None = None,
) -> Path:
    """Write a ``readdata``-compatible ``metadata.json`` manifest for ``tables``.

    ``resource_meta`` attaches per-table metadata (such as ``description``,
    ``primary_key``, and ``columns``) to each resource entry, following BMClab's
    PPDS release dictionary convention. Always stores ``column_count`` as an
    integer and reserves ``columns`` strictly for per-column dictionaries.
    Automatically records code provenance (``git_commit``, ``git_dirty``,
    ``notebook_sha256``, ``catalog_sha256``) and, when ``dataset`` is present in
    ``catalog/datasets.json`` (or ``source`` is passed), embeds the canonical
    ``source`` license and attribution block.
    """
    if not is_snake_case(dataset):
        raise ValueError(f"dataset name must be lowercase snake_case: {dataset!r}")
    if extra:
        bad_top = sorted(k for k in extra if k in _RESERVED_MANIFEST_FIELDS)
        if bad_top:
            raise ValueError(f"extra cannot override reserved manifest fields: {bad_top}")
    directory.mkdir(parents=True, exist_ok=True)
    resource_meta = resource_meta or {}
    unknown_resources = [k for k in resource_meta if k not in tables]
    if unknown_resources:
        raise ValueError(f"resource_meta references unknown tables: {unknown_resources}")
    resources: dict[str, dict[str, object]] = {}
    for name, table in tables.items():
        entry: dict[str, object] = {
            "path": table.path.relative_to(directory).as_posix(),
            "format": "parquet",
            "bytes": table.bytes,
            "rows": table.rows,
            "column_count": table.columns,
            "row_groups": table.row_groups,
            "sha256": _sha256(table.path),
        }
        if name in resource_meta:
            extra_res = dict(resource_meta[name])
            bad_res = sorted(k for k in extra_res if k in _RESERVED_RESOURCE_FIELDS)
            if bad_res:
                raise ValueError(
                    f"resource_meta[{name!r}] cannot override calculated resource fields: {bad_res}"
                )
            if "columns" in extra_res and not isinstance(extra_res["columns"], Mapping):
                raise ValueError(
                    f"resource_meta[{name!r}]['columns'] must be a per-column mapping, not {type(extra_res['columns']).__name__}"
                )
            entry.update(extra_res)
        resources[name] = entry

    resolved_source: dict[str, object] | None = dict(source) if source is not None else None
    cat_entry_doc: dict[str, object] | None = None
    sem_entry: dict[str, object] | None = None
    git_commit: str | None = None
    git_dirty: bool | None = None
    notebook_sha: str | None = None
    catalog_sha: str | None = None
    source_semantics_sha: str | None = None
    qc_reasons_sha: str | None = None
    toolkit_sha: str | None = None
    bib_sha: str | None = None
    lock_sha: str | None = None
    try:
        root = Path(catalog_path).parents[1] if catalog_path is not None else repo_root()
    except FileNotFoundError:
        root = None
    if root is not None:
        cpath = Path(catalog_path) if catalog_path is not None else root / "catalog" / "datasets.json"
        if cpath.is_file():
            catalog_sha = _sha256(cpath)
            if auto_catalog:
                try:
                    cat_entry_doc = catalog_entry(dataset, catalog_path=cpath)
                except KeyError:
                    cat_entry_doc = None
            if resolved_source is None and auto_catalog and cat_entry_doc is not None:
                resolved_source = manifest_source_block(dataset, catalog_path=cpath, bib_path=bib_path)
        sem_path = root / "catalog" / "source_semantics.json"
        if sem_path.is_file():
            source_semantics_sha = _sha256(sem_path)
        qcr_path = root / "catalog" / "qc_reasons.json"
        if qcr_path.is_file():
            qc_reasons_sha = _sha256(qcr_path)
        if auto_catalog:
            sem_entry = source_semantics_entry(dataset, root=root)
        bpath = Path(bib_path) if bib_path is not None else root / "references.bib"
        if bpath.is_file():
            bib_sha = _sha256(bpath)
        lpath = root / "uv.lock"
        if lpath.is_file():
            lock_sha = _sha256(lpath)
        tpath = Path(__file__).resolve()
        if tpath.is_file():
            toolkit_sha = _sha256(tpath)
        git_commit, git_dirty = _git_provenance(root)
        _prod_rel = producer.removeprefix("ihds_balance ").strip()
        nb_candidate = root / _prod_rel
        if nb_candidate.is_file():
            notebook_sha = _sha256(nb_candidate)

    # H-1', H-3', H-6', H-7: enrich coordinate_system and resource/column source facts from catalog/source_semantics.json
    _legacy_polarity = {
        "applied_to_subject": "on_participant",
        "applied_by_subject_on_platform": "on_plate",
        "raw_transducer_voltage": "uncalibrated",
    }
    cs_doc: dict[str, object] | None = dict(coordinate_system) if coordinate_system else None
    if cs_doc is not None and isinstance(cs_doc.get("force_polarity"), str):
        cs_doc["force_polarity"] = _legacy_polarity.get(cs_doc["force_polarity"], cs_doc["force_polarity"])
    if sem_entry is not None:
        if cs_doc is None:
            cs_doc = {}
        if "frames" in sem_entry and "frames" not in cs_doc:
            cs_doc["frames"] = sem_entry["frames"]
        if "derivation_params" in sem_entry and "derivation_params" not in cs_doc:
            cs_doc["derivation_params"] = sem_entry["derivation_params"]
        sem_res = sem_entry.get("resources")
        if isinstance(sem_res, Mapping):
            for rname, rmeta in resources.items():
                s_rmeta = sem_res.get(rname)
                if isinstance(s_rmeta, Mapping):
                    for k, v in s_rmeta.items():
                        if k not in rmeta:
                            rmeta[k] = v
        sem_cols = sem_entry.get("columns")
        frames_map = cs_doc.get("frames") if isinstance(cs_doc.get("frames"), Mapping) else {}
        for rname, rmeta in resources.items():
            if rname in {"subjects", "trials", "sources"}:
                continue
            col_dict = rmeta.get("columns")
            if not isinstance(col_dict, Mapping):
                continue
            s_cmeta = sem_cols.get(rname) if isinstance(sem_cols, Mapping) else None
            rframe = rmeta.get("frame")
            rframe_def = frames_map.get(rframe) if isinstance(rframe, str) and isinstance(frames_map, Mapping) else None
            axis_dirs = rframe_def.get("axis_directions") if isinstance(rframe_def, Mapping) else None
            enriched_cols: dict[str, object] = {}
            for cname, cspec in col_dict.items():
                if not isinstance(cspec, Mapping):
                    enriched_cols[cname] = cspec
                    continue
                merged = dict(cspec)
                if isinstance(s_cmeta, Mapping) and isinstance(s_cmeta.get(cname), Mapping):
                    for k, v in s_cmeta[cname].items():
                        merged.setdefault(k, v)
                if "axis" in merged:
                    if isinstance(rframe, str):
                        merged.setdefault("frame", rframe)
                    ax_val = str(merged["axis"])
                    merged.setdefault("source_axis", ax_val)
                    if isinstance(axis_dirs, Mapping) and ax_val in axis_dirs:
                        merged.setdefault("source_positive_direction", axis_dirs[ax_val])
                    else:
                        merged.setdefault("source_positive_direction", "unverified")
                enriched_cols[cname] = merged
            rmeta["columns"] = enriched_cols

    extra_dict = dict(extra) if extra else {}
    _normalize_references(extra_dict, resolved_source)
    if stage == "integration" and "release_tier" not in extra_dict:
        extra_dict["release_tier"] = "integrated"
    elif stage == "harmonization" and "release_tier" not in extra_dict:
        extra_dict["release_tier"] = "harmonized"
    if cat_entry_doc is not None and stage == "integration":
        if "eligible_scope" not in extra_dict and cat_entry_doc.get("eligible_scope"):
            extra_dict["eligible_scope"] = cat_entry_doc["eligible_scope"]
        if "processing_level" not in extra_dict and cat_entry_doc.get("processing_level"):
            extra_dict["processing_level"] = list(cat_entry_doc["processing_level"])  # type: ignore[arg-type]
        if "processing_level_by_modality" not in extra_dict and cat_entry_doc.get("processing_level_by_modality"):
            extra_dict["processing_level_by_modality"] = dict(cat_entry_doc["processing_level_by_modality"])  # type: ignore[arg-type]

    resolved_schema_version = (
        HARMONIZED_SCHEMA_VERSION if stage == "harmonization" else MANIFEST_SCHEMA_VERSION
    )
    doc: dict[str, object] = {
        "schema_version": resolved_schema_version,
        "dataset": dataset,
        "stage": stage,
        "producer": producer,
        "toolkit_version": __version__,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "duckdb_version": duckdb.__version__,
        **({"git_commit": git_commit} if git_commit is not None else {}),
        **({"git_dirty": git_dirty} if git_dirty is not None else {}),
        **({"notebook_sha256": notebook_sha} if notebook_sha is not None else {}),
        **({"catalog_sha256": catalog_sha} if catalog_sha is not None else {}),
        **({"source_semantics_sha256": source_semantics_sha} if source_semantics_sha is not None else {}),
        **({"qc_reasons_sha256": qc_reasons_sha} if qc_reasons_sha is not None else {}),
        **({"toolkit_sha256": toolkit_sha} if toolkit_sha is not None else {}),
        **({"bibliography_sha256": bib_sha} if bib_sha is not None else {}),
        **({"lockfile_sha256": lock_sha} if lock_sha is not None else {}),
        **({"source": resolved_source} if resolved_source is not None else {}),
        **extra_dict,
        **({"coordinate_system": cs_doc} if cs_doc else {}),
        **({"modifications": [dict(m) for m in modifications]} if modifications else {}),
        "resources": resources,
    }
    path = directory / "metadata.json"
    partial = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.partial")
    try:
        partial.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


# --------------------------------------------------------------------------- release validation & staging


_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_float_sql_type(sql_type: str) -> bool:
    t = sql_type.strip().upper()
    return t in {"DOUBLE", "FLOAT", "REAL", "FLOAT4", "FLOAT8"}


def _registered_included_datasets(catalog_path: Path | None = None) -> set[str]:
    cpath = Path(catalog_path) if catalog_path is not None else repo_root() / "catalog" / "datasets.json"
    doc = json.loads(cpath.read_text(encoding="utf-8"))
    return {str(d["id"]) for d in doc["datasets"] if d.get("status") == "included"}


def validate_release(
    directory: Path,
    *,
    require_source: bool = False,
    strict: bool = False,
    profile: str | None = None,
    expected_dataset: str | None = None,
    check_canonical_source: bool = False,
    require_clean_git: bool = False,
    allow_empty_diagnostic: bool = False,
    allowed_extra_files: Iterable[str] = (),
    catalog_path: Path | None = None,
    bib_path: Path | None = None,
) -> list[Check]:
    """Validate a written integrated release against its ``metadata.json`` manifest.

    Profiles (``profile``):
    * ``None`` (default): generic (``strict=False``) or strict IHDS checks (``strict=True``).
    * ``"integration"``: implies ``strict=True`` and adds H-8 semantic checks
      (``schema_version``, ``eligible_scope``, ``processing_level``,
      ``coordinate_system.convention`` & ``frames``, per-resource ``time_base``
      & ``upstream_filter``, valid ``force_polarity`` / ``source_positive_direction``,
      uniform ``trials.qc_recommended_include`` & ``qc_reasons``, and enumerated
      ``catalog/qc_reasons.json`` membership).
    * ``"public_export"``: implies ``"integration"`` semantic checks plus
      ``README.md`` allowance, ``release_tier == "public_export"``, and
      ``public_export_provenance`` presence.
    * ``"harmonization"``: validates harmonized release manifests
      (``stage == "harmonization"``, ``derived_from_datasets``, canonical frame,
      ``readdata`` SHA-256 digests, and table key integrity).
    """
    import pyarrow.parquet as pq
    from readdata import Release

    if profile is not None and profile not in {"integration", "public_export", "harmonization"}:
        raise ValueError(f"Unknown validation profile {profile!r}; expected integration, public_export, or harmonization")
    if profile in {"integration", "public_export"}:
        strict = True
    if profile == "public_export" and not tuple(allowed_extra_files):
        allowed_extra_files = ("README.md",)
    if strict:
        require_source = True

    manifest_path = directory / "metadata.json"
    if not manifest_path.is_file():
        return [Check("release manifest exists", "metadata.json", "missing", False)]
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping) or not isinstance(doc.get("resources"), Mapping):
            raise ValueError("manifest root must be a JSON object with a 'resources' mapping")
    except Exception as exc:
        return [Check("release manifest is valid JSON object", "valid metadata.json", f"{type(exc).__name__}: {exc}", False)]

    checks: list[Check] = []
    try:
        rel = Release.local(directory)
        rel.verify(require_hash=True)
    except Exception as exc:
        checks.append(Check("readdata manifest SHA-256 verification", "all hashes valid", str(exc), False))
    else:
        checks.append(Check("readdata manifest SHA-256 verification", "all hashes valid", "all hashes valid", True))

    resources: Mapping[str, Mapping[str, object]] = doc["resources"]
    declared_paths = {str(meta.get("path", "")) for meta in resources.values() if isinstance(meta, Mapping)}
    actual_files = sorted(
        p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()
    )
    allowed_files = declared_paths | {"metadata.json"} | {str(f) for f in allowed_extra_files}
    if profile == "public_export":
        allowed_files = allowed_files | {"README.md"}
    elif profile == "harmonization":
        allowed_files = allowed_files | {"README.md", "features.csv"}
    stray = sorted(p for p in actual_files if p not in allowed_files)
    checks.append(
        Check(
            "no undeclared files in release directory",
            "0 stray files",
            "0 stray files" if not stray else ", ".join(stray),
            not stray,
        )
    )

    dataset_id = doc.get("dataset")
    if expected_dataset is not None:
        checks.append(Check.equal("manifest dataset matches expected_dataset", expected_dataset, dataset_id))

    if strict and profile != "harmonization":
        try:
            included_ids = _registered_included_datasets(catalog_path)
        except Exception as exc:
            checks.append(Check("catalog readable for strict validation", "valid catalog/datasets.json", str(exc), False))
            included_ids = set()
        checks.append(
            Check(
                "manifest dataset is a registered included catalog dataset",
                "registered included dataset ID",
                repr(dataset_id),
                isinstance(dataset_id, str) and dataset_id in included_ids,
            )
        )
        checks.append(Check.equal("strict IHDS contract: manifest stage is integration", "integration", doc.get("stage")))
        has_core = "trials" in resources and "sources" in resources
        data_resources = sorted(k for k in resources if k not in {"trials", "sources", "subjects"})
        checks.append(
            Check(
                "strict IHDS contract: required core tables (trials, sources) present",
                "trials and sources",
                f"present: {sorted(k for k in ('trials', 'sources') if k in resources)}",
                has_core,
            )
        )
        checks.append(
            Check(
                "strict IHDS contract: at least one modality/data resource present",
                ">= 1 data resource",
                f"{len(data_resources)} ({', '.join(data_resources[:4])})",
                len(data_resources) >= 1,
            )
        )
        unlinked_data = [
            k
            for k in data_resources
            if isinstance(resources.get(k), Mapping)
            and not resources[k].get("foreign_keys")
            and not resources[k].get("existence_keys")
        ]
        checks.append(
            Check(
                "strict IHDS contract: every modality resource declares foreign_keys or existence_keys",
                "0 unlinked modality resources",
                "0 unlinked" if not unlinked_data else f"unlinked: {unlinked_data}",
                not unlinked_data,
            )
        )
        gc = doc.get("git_commit")
        checks.append(
            Check(
                "strict IHDS contract: git_commit is 40-char hex",
                "40-char lowercase hex",
                repr(gc),
                isinstance(gc, str) and bool(_HEX40_RE.fullmatch(gc.lower())),
            )
        )
        bad_hashes = [
            k
            for k in (
                "notebook_sha256",
                "catalog_sha256",
                "toolkit_sha256",
                "bibliography_sha256",
                "lockfile_sha256",
            )
            if not (isinstance(doc.get(k), str) and bool(_HEX64_RE.fullmatch(str(doc.get(k)).lower())))
        ]
        checks.append(
            Check(
                "strict IHDS contract: provenance SHA-256 digests valid",
                "5 valid 64-char hex digests",
                "all valid" if not bad_hashes else f"missing/invalid {bad_hashes}",
                not bad_hashes,
            )
        )
        if require_clean_git:
            checks.append(
                Check.equal("publication gate: git_dirty is False", False, doc.get("git_dirty"))
            )

    source_block = doc.get("source")
    if isinstance(source_block, Mapping):
        spdx = source_block.get("license_spdx")
        spdx_ok = isinstance(spdx, str) and spdx in ALLOWED_PERMISSIVE_LICENSES
        checks.append(
            Check(
                "manifest source license is permissive",
                f"one of {sorted(ALLOWED_PERMISSIVE_LICENSES)}",
                str(spdx),
                spdx_ok,
            )
        )
        expected_url = LICENSE_URLS.get(str(spdx)) if spdx_ok else None
        actual_url = source_block.get("license_url")
        checks.append(
            Check(
                "manifest source carries valid doi_data and canonical license_url",
                f"non-empty doi_data and license_url={expected_url!r}",
                f"doi_data={source_block.get('doi_data')!r}, license_url={actual_url!r}",
                bool(source_block.get("doi_data")) and actual_url == expected_url,
            )
        )
        attr = source_block.get("attribution")
        attr_ok = (
            isinstance(attr, Mapping)
            and isinstance(attr.get("creators"), list)
            and len(attr["creators"]) >= 1
            and all(isinstance(c, str) and bool(c.strip()) for c in attr["creators"])
            and bool(attr.get("title"))
            and attr.get("year") is not None
            and bool(attr.get("publisher"))
            and bool(attr.get("doi"))
            and attr.get("doi") == source_block.get("doi_data")
        )
        checks.append(
            Check(
                "manifest source carries complete attribution block",
                "creators, title, year, publisher, matching doi",
                "complete" if attr_ok else repr(attr),
                attr_ok,
            )
        )
        refs = doc.get("references")
        if strict and isinstance(refs, Mapping) and refs.get("data") is not None:
            doi_str = str(source_block.get("doi_data") or "").lower()
            ref_data_str = str(refs.get("data") or "").lower()
            checks.append(
                Check(
                    "strict IHDS contract: references.data consistent with source.doi_data",
                    f"contains {doi_str!r}",
                    repr(refs.get("data")),
                    bool(doi_str) and doi_str in ref_data_str,
                )
            )
        if isinstance(dataset_id, str) and profile != "harmonization" and (strict or check_canonical_source):
            try:
                canonical = manifest_source_block(dataset_id, catalog_path=catalog_path, bib_path=bib_path)
            except Exception as exc:
                checks.append(
                    Check("manifest source matches catalog metadata", "catalog entry resolvable", str(exc), False)
                )
            else:
                checks.append(
                    Check.equal(
                        "manifest source license_spdx matches catalog",
                        canonical["license_spdx"],
                        source_block.get("license_spdx"),
                    )
                )
                checks.append(
                    Check.equal(
                        "manifest source doi_data matches catalog",
                        canonical["doi_data"],
                        source_block.get("doi_data"),
                    )
                )
                if check_canonical_source:
                    checks.append(
                        Check(
                            "manifest source matches complete canonical source block",
                            "exact match with catalog + references.bib",
                            "exact match"
                            if dict(source_block) == canonical
                            else f"diff keys: {sorted(k for k in set(source_block) | set(canonical) if source_block.get(k) != canonical.get(k))}",
                            dict(source_block) == canonical,
                        )
                    )
    elif require_source:
        checks.append(Check("manifest carries source license/attribution block", "present", "missing", False))

    with duckdb.connect() as con:
        views: dict[str, str] = {}
        schemas: dict[str, dict[str, str]] = {}
        for name, meta in resources.items():
            if not isinstance(meta, Mapping) or "path" not in meta:
                checks.append(Check(f"{name}: resource entry well-formed", "mapping with path", repr(meta), False))
                continue
            rpath = directory / str(meta["path"])
            if not rpath.is_file():
                checks.append(Check(f"{name}: resource file exists", str(meta["path"]), "missing", False))
                continue
            view = f"read_parquet({sql_literal(rpath)})"
            try:
                pf = pq.ParquetFile(rpath)
                actual_row_groups = pf.num_row_groups
                actual_bytes = rpath.stat().st_size
                schema = describe(con, view)
                actual_rows = con.sql(f"SELECT count(*) FROM {view}").fetchall()[0][0]
            except Exception as exc:
                checks.append(
                    Check(f"{name}: Parquet file readable", "valid Parquet file", f"{type(exc).__name__}: {exc}", False)
                )
                continue

            views[name] = view
            schemas[name] = dict(schema)

            declared_rows = meta.get("rows")
            checks.append(
                Check(
                    f"{name}: manifest row count",
                    str(actual_rows),
                    repr(declared_rows),
                    _is_strict_int(declared_rows) and declared_rows == actual_rows,
                )
            )
            if strict or "bytes" in meta:
                declared_b = meta.get("bytes")
                checks.append(
                    Check(
                        f"{name}: manifest byte size",
                        str(actual_bytes),
                        repr(declared_b),
                        _is_strict_int(declared_b) and declared_b == actual_bytes,
                    )
                )
            if strict or "column_count" in meta:
                declared_cc = meta.get("column_count")
                checks.append(
                    Check(
                        f"{name}: manifest column_count",
                        str(len(schema)),
                        repr(declared_cc),
                        _is_strict_int(declared_cc) and declared_cc == len(schema),
                    )
                )
            if strict or "row_groups" in meta:
                declared_rg = meta.get("row_groups")
                checks.append(
                    Check(
                        f"{name}: manifest row_groups",
                        str(actual_row_groups),
                        repr(declared_rg),
                        _is_strict_int(declared_rg) and declared_rg == actual_row_groups,
                    )
                )

            col_dict = meta.get("columns")
            if not isinstance(col_dict, Mapping) or not col_dict:
                checks.append(
                    Check(
                        f"{name}: manifest declares column dictionary",
                        "non-empty mapping",
                        type(col_dict).__name__,
                        False,
                    )
                )
            else:
                missing_type = [
                    c for c, spec in col_dict.items() if not isinstance(spec, Mapping) or "type" not in spec
                ]
                if missing_type:
                    checks.append(
                        Check(
                            f"{name}: every column spec declares a type",
                            "all specs have type",
                            f"missing type for {missing_type}",
                            False,
                        )
                    )
                else:
                    expected_lower = [(c, str(spec["type"]).lower()) for c, spec in col_dict.items()]
                    actual_lower = [(c, t.lower()) for c, t in schema]
                    checks.append(
                        Check(
                            f"{name}: Parquet schema matches manifest columns",
                            f"{len(expected_lower)} columns",
                            "identical"
                            if actual_lower == expected_lower
                            else f"differs: {set(actual_lower) ^ set(expected_lower)}",
                            actual_lower == expected_lower,
                        )
                    )

            pk = meta.get("primary_key")
            if not pk or not isinstance(pk, Sequence) or isinstance(pk, str):
                checks.append(
                    Check(
                        f"{name}: primary_key declared",
                        "non-empty list of column names",
                        repr(pk),
                        False,
                    )
                )
            else:
                pk_cols = [str(c) for c in pk]
                missing_pk = [c for c in pk_cols if c not in schemas[name]]
                if missing_pk:
                    checks.append(
                        Check(
                            f"{name}: primary_key {pk_cols} columns exist",
                            "all present",
                            f"missing {missing_pk}",
                            False,
                        )
                    )
                    continue
                null_cond = " OR ".join(f"{sql_identifier(c)} IS NULL" for c in pk_cols)
                pk_nulls = con.sql(f"SELECT count(*) FROM {view} WHERE {null_cond}").fetchall()[0][0]
                checks.append(Check.equal(f"{name}: primary_key {pk_cols} has no NULLs", 0, pk_nulls))
                float_pk_cols = [c for c in pk_cols if _is_float_sql_type(schemas[name][c])]
                if float_pk_cols:
                    nonfinite_cond = " OR ".join(
                        f"(isnan({sql_identifier(c)}) OR isinf({sql_identifier(c)}))" for c in float_pk_cols
                    )
                    pk_nonfinite = con.sql(f"SELECT count(*) FROM {view} WHERE {nonfinite_cond}").fetchall()[0][0]
                    checks.append(
                        Check.equal(f"{name}: primary_key {float_pk_cols} has no NaN/Inf", 0, pk_nonfinite)
                    )
                pk_expr = ", ".join(sql_identifier(c) for c in pk_cols)
                dup_groups = con.sql(
                    f"SELECT count(*) FROM (SELECT 1 FROM {view} GROUP BY {pk_expr} HAVING count(*) > 1)"
                ).fetchall()[0][0]
                checks.append(Check.equal(f"{name}: primary_key {pk_cols} is unique", 0, dup_groups))

        for name, meta in resources.items():
            if name not in views:
                continue
            for rel_kind, require_unique_parent in (("foreign_keys", True), ("existence_keys", False)):
                rels = meta.get(rel_kind) or []
                label = "foreign_key" if require_unique_parent else "existence_key"
                for fk in rels:  # type: ignore[union-attr]
                    cols = [str(c) for c in fk["columns"]]
                    ref_table = str(fk["ref_table"])
                    ref_cols = [str(c) for c in fk["ref_columns"]]
                    allow_nulls = bool(fk.get("allow_nulls", False))
                    if ref_table not in views:
                        checks.append(
                            Check(
                                f"{name}: {label} {cols} -> {ref_table}{ref_cols}",
                                "ref_table present",
                                f"missing ref_table {ref_table!r}",
                                False,
                            )
                        )
                        continue
                    types_ok = len(cols) == len(ref_cols) and all(
                        c in schemas[name]
                        and rc in schemas[ref_table]
                        and _key_types_compatible(schemas[name][c], schemas[ref_table][rc])
                        for c, rc in zip(cols, ref_cols, strict=True)
                    )
                    if not types_ok:
                        checks.append(
                            Check(
                                f"{name}: {label} {cols} -> {ref_table}{ref_cols}",
                                "compatible key column types",
                                f"{[schemas[name].get(c) for c in cols]} vs {[schemas[ref_table].get(rc) for rc in ref_cols]}",
                                False,
                            )
                        )
                        continue
                    float_ref_cols = [rc for rc in ref_cols if _is_float_sql_type(schemas[ref_table][rc])]
                    if float_ref_cols:
                        nf_cond = " OR ".join(
                            f"(isnan({sql_identifier(rc)}) OR isinf({sql_identifier(rc)}))" for rc in float_ref_cols
                        )
                        ref_nf = con.sql(f"SELECT count(*) FROM {views[ref_table]} WHERE {nf_cond}").fetchall()[0][0]
                        checks.append(
                            Check.equal(
                                f"{name}: {label} parent {ref_table}{float_ref_cols} has no NaN/Inf",
                                0,
                                ref_nf,
                            )
                        )
                    float_child_cols = [c for c in cols if _is_float_sql_type(schemas[name][c])]
                    if float_child_cols:
                        nf_cond = " OR ".join(
                            f"(isnan({sql_identifier(c)}) OR isinf({sql_identifier(c)}))" for c in float_child_cols
                        )
                        child_nf = con.sql(f"SELECT count(*) FROM {views[name]} WHERE {nf_cond}").fetchall()[0][0]
                        checks.append(
                            Check.equal(
                                f"{name}: {label} child {name}{float_child_cols} has no NaN/Inf",
                                0,
                                child_nf,
                            )
                        )
                    if require_unique_parent:
                        ref_expr = ", ".join(sql_identifier(rc) for rc in ref_cols)
                        parent_dups = con.sql(
                            f"SELECT count(*) FROM (SELECT 1 FROM {views[ref_table]} GROUP BY {ref_expr} HAVING count(*) > 1)"
                        ).fetchall()[0][0]
                        checks.append(
                            Check.equal(
                                f"{name}: {label} parent {ref_table}{ref_cols} is unique",
                                0,
                                parent_dups,
                            )
                        )
                    where = (
                        " AND ".join(f"c.{sql_identifier(c)} IS NOT NULL" for c in cols)
                        if allow_nulls
                        else "TRUE"
                    )
                    join_cond = " AND ".join(
                        f"c.{sql_identifier(c)} = p.{sql_identifier(rc)}"
                        for c, rc in zip(cols, ref_cols, strict=True)
                    )
                    orphans = con.sql(
                        f"""
                        SELECT count(*) FROM (
                            SELECT DISTINCT {", ".join(f"c.{sql_identifier(c)}" for c in cols)}
                            FROM {views[name]} AS c
                            WHERE {where}
                        ) AS c
                        ANTI JOIN (
                            SELECT DISTINCT {", ".join(f"p.{sql_identifier(rc)}" for rc in ref_cols)}
                            FROM {views[ref_table]} AS p
                        ) AS p ON {join_cond}
                        """
                    ).fetchall()[0][0]
                    checks.append(
                        Check.equal(f"{name}: {label} {cols} -> {ref_table}{ref_cols}", 0, orphans)
                    )

        # H-8 semantic validation profiles
        if profile in {"integration", "public_export"}:
            checks.append(Check.equal("semantic contract: manifest schema_version is 1.1", MANIFEST_SCHEMA_VERSION, doc.get("schema_version")))
            expected_tier = "integrated" if profile == "integration" else "public_export"
            checks.append(Check.equal(f"semantic contract: release_tier is {expected_tier}", expected_tier, doc.get("release_tier")))
            bad_sem_hashes = [
                k
                for k in ("source_semantics_sha256", "qc_reasons_sha256")
                if not (isinstance(doc.get(k), str) and bool(_HEX64_RE.fullmatch(str(doc.get(k)).lower())))
            ]
            checks.append(
                Check(
                    "semantic contract: semantic registry SHA-256 digests valid",
                    "2 valid 64-char hex digests",
                    "all valid" if not bad_sem_hashes else f"missing/invalid {bad_sem_hashes}",
                    not bad_sem_hashes,
                )
            )
            checks.append(Check("semantic contract: eligible_scope declared", "non-empty string", repr(doc.get("eligible_scope")), isinstance(doc.get("eligible_scope"), str) and bool(str(doc.get("eligible_scope")).strip())))

            # Validate processing_level elements against catalog allowed_processing_levels
            pl = doc.get("processing_level")
            try:
                cpath_for_pl = Path(catalog_path) if catalog_path is not None else repo_root() / "catalog" / "datasets.json"
                allowed_pl = set(json.loads(cpath_for_pl.read_text(encoding="utf-8")).get("allowed_processing_levels", []))
            except Exception:
                allowed_pl = set()
            pl_ok = (
                isinstance(pl, list)
                and len(pl) >= 1
                and all(isinstance(x, str) and (not allowed_pl or x in allowed_pl) for x in pl)
            )
            checks.append(Check("semantic contract: processing_level declared and valid", "non-empty list of allowed strings", repr(pl), pl_ok))

            cs = doc.get("coordinate_system")
            frames = cs.get("frames") if isinstance(cs, Mapping) else None
            allowed_handedness = {"right_handed", "left_handed", "unverified", "undocumented", "2d_planar", "not_applicable", "sensor_grid"}
            bad_frames: list[str] = []
            if isinstance(frames, Mapping) and len(frames) >= 1:
                for fname, fdef in frames.items():
                    if not isinstance(fdef, Mapping) or not isinstance(fdef.get("description"), str) or not fdef["description"].strip() or fdef.get("handedness") not in allowed_handedness:
                        bad_frames.append(str(fname))
            cs_ok = (
                isinstance(cs, Mapping)
                and isinstance(cs.get("convention"), str)
                and bool(str(cs.get("convention")).strip())
                and isinstance(frames, Mapping)
                and len(frames) >= 1
                and not bad_frames
            )
            checks.append(
                Check(
                    "semantic contract: coordinate_system declares convention and valid frames",
                    "convention + valid non-empty frames{}",
                    "valid" if cs_ok else f"bad_frames={bad_frames}, keys={list(cs.keys()) if isinstance(cs, Mapping) else cs}",
                    cs_ok,
                )
            )
            cs_fp = cs.get("force_polarity") if isinstance(cs, Mapping) else None
            checks.append(
                Check(
                    "semantic contract: top-level coordinate_system.force_polarity valid (if present)",
                    "None or allowed enum",
                    repr(cs_fp),
                    cs_fp is None or cs_fp in ALLOWED_FORCE_POLARITIES,
                )
            )

            frame_keys = set(frames.keys()) if isinstance(frames, Mapping) else set()
            bad_tb: list[str] = []
            bad_uf: list[str] = []
            bad_fp: list[str] = []
            bad_pd: list[str] = []
            bad_frame_ref: list[str] = []
            missing_axis_sem: list[str] = []
            for rname, rmeta in resources.items():
                if not isinstance(rmeta, Mapping):
                    continue
                if rname not in {"subjects", "trials", "sources"}:
                    tb = rmeta.get("time_base")
                    if tb not in ALLOWED_TIME_BASES:
                        bad_tb.append(f"{rname}={tb!r}")
                    if tb in {"uniform", "nominal", "irregular"}:
                        uf = rmeta.get("upstream_filter")
                        uf_ok = (
                            isinstance(uf, Mapping)
                            and (isinstance(uf.get("applied"), bool) or uf.get("applied") == "unknown")
                            and (
                                uf.get("cutoff_hz") is None
                                or (
                                    isinstance(uf.get("cutoff_hz"), (int, float))
                                    and not isinstance(uf.get("cutoff_hz"), bool)
                                    and math.isfinite(float(uf["cutoff_hz"]))
                                    and float(uf["cutoff_hz"]) > 0
                                )
                            )
                            and (uf.get("zero_phase") is None or isinstance(uf.get("zero_phase"), bool))
                        )
                        if not uf_ok:
                            bad_uf.append(f"{rname}={uf!r}")
                    rframe = rmeta.get("frame")
                    if rframe is not None and rframe not in frame_keys:
                        bad_frame_ref.append(f"{rname}.frame={rframe!r}")
                rfp = rmeta.get("force_polarity")
                if rfp is not None and rfp not in ALLOWED_FORCE_POLARITIES:
                    bad_fp.append(f"{rname}={rfp!r}")
                cdict = rmeta.get("columns")
                if isinstance(cdict, Mapping):
                    for cname, cspec in cdict.items():
                        if not isinstance(cspec, Mapping):
                            continue
                        cframe = cspec.get("frame")
                        if cframe is not None and cframe not in frame_keys:
                            bad_frame_ref.append(f"{rname}.{cname}.frame={cframe!r}")
                        spd = cspec.get("source_positive_direction")
                        if spd is not None and spd not in ALLOWED_POSITIVE_DIRECTIONS:
                            bad_pd.append(f"{rname}.{cname}={spd!r}")
                        cfp = cspec.get("force_polarity")
                        if cfp is not None and cfp not in ALLOWED_FORCE_POLARITIES:
                            bad_fp.append(f"{rname}.{cname}={cfp!r}")
                        if rname not in {"subjects", "trials", "sources"} and "axis" in cspec:
                            if not (
                                isinstance(cframe, str)
                                and cframe in frame_keys
                                and isinstance(cspec.get("source_axis"), str)
                                and bool(cspec["source_axis"])
                                and spd in ALLOWED_POSITIVE_DIRECTIONS
                            ):
                                missing_axis_sem.append(f"{rname}.{cname}")
            checks.append(Check("semantic contract: every non-core resource declares valid time_base", "0 invalid", "0 invalid" if not bad_tb else ", ".join(bad_tb), not bad_tb))
            checks.append(Check("semantic contract: every time-series resource declares valid upstream_filter", "0 invalid", "0 invalid" if not bad_uf else ", ".join(bad_uf[:5]), not bad_uf))
            checks.append(Check("semantic contract: all resource/column frame references exist in frames{}", "0 invalid", "0 invalid" if not bad_frame_ref else ", ".join(bad_frame_ref[:5]), not bad_frame_ref))
            checks.append(Check("semantic contract: all axis-tagged columns declare frame, source_axis, and source_positive_direction", "0 incomplete", "0 incomplete" if not missing_axis_sem else f"{len(missing_axis_sem)} ({', '.join(missing_axis_sem[:5])})", not missing_axis_sem))
            checks.append(Check("semantic contract: all force_polarity values valid", "0 invalid", "0 invalid" if not bad_fp else ", ".join(bad_fp), not bad_fp))
            checks.append(Check("semantic contract: all source_positive_direction values valid", "0 invalid", "0 invalid" if not bad_pd else ", ".join(bad_pd), not bad_pd))

            # H-2': uniform trials.qc_recommended_include & qc_reasons + enumerated qc_reasons.json membership
            t_schema = schemas.get("trials", {})
            checks.append(
                Check(
                    "semantic contract: trials declares qc_recommended_include (BOOLEAN) and qc_reasons (VARCHAR[])",
                    "both present",
                    f"qc_recommended_include={t_schema.get('qc_recommended_include')}, qc_reasons={t_schema.get('qc_reasons')}",
                    t_schema.get("qc_recommended_include") == "BOOLEAN" and t_schema.get("qc_reasons") == "VARCHAR[]",
                )
            )
            try:
                base_root = Path(catalog_path).parents[1] if catalog_path is not None else repo_root()
                valid_tags = registered_qc_reasons(root=base_root)
            except Exception as exc:
                checks.append(Check("semantic contract: catalog/qc_reasons.json readable", "valid registry", str(exc), False))
            else:
                unknown_tags: list[str] = []
                for rname, rview in views.items():
                    if "qc_reasons" in schemas.get(rname, {}):
                        obs_tags = [
                            str(r[0])
                            for r in con.sql(f"SELECT DISTINCT unnest(qc_reasons) FROM {rview} WHERE qc_reasons IS NOT NULL").fetchall()
                        ]
                        for tag in obs_tags:
                            if tag not in valid_tags:
                                unknown_tags.append(f"{rname}:{tag}")
                checks.append(
                    Check(
                        "semantic contract: all emitted qc_reasons tags registered in catalog/qc_reasons.json",
                        "0 unregistered tags",
                        "0 unregistered" if not unknown_tags else ", ".join(sorted(set(unknown_tags))),
                        not unknown_tags,
                    )
                )
            if profile == "public_export":
                checks.append(Check.equal("public_export contract: release_tier is public_export", "public_export", doc.get("release_tier")))
                pep = doc.get("public_export_provenance")
                pep_ok = (
                    isinstance(pep, Mapping)
                    and isinstance(pep.get("source_git_commit"), str)
                    and bool(_HEX40_RE.fullmatch(pep["source_git_commit"].lower()))
                    and isinstance(pep.get("policy_sha256"), str)
                    and bool(_HEX64_RE.fullmatch(pep["policy_sha256"].lower()))
                    and isinstance(pep.get("exported_utc"), str)
                    and bool(pep["exported_utc"].strip())
                )
                checks.append(
                    Check(
                        "public_export contract: public_export_provenance declared",
                        "source_git_commit (40-hex), policy_sha256 (64-hex), exported_utc",
                        repr(pep),
                        pep_ok,
                    )
                )
                checks.append(
                    Check(
                        "public_export contract: README.md present",
                        "README.md exists and non-empty",
                        "present" if (directory / "README.md").is_file() and (directory / "README.md").stat().st_size > 0 else "missing/empty",
                        (directory / "README.md").is_file() and (directory / "README.md").stat().st_size > 0,
                    )
                )
        elif profile == "harmonization":
            checks.append(Check.equal("harmonization contract: manifest stage is harmonization", "harmonization", doc.get("stage")))
            checks.append(Check.equal("harmonization contract: release_tier is harmonized", "harmonized", doc.get("release_tier")))
            _sv = doc.get("schema_version")
            checks.append(
                Check(
                    "harmonization contract: manifest schema_version is 1.1 or 1.2",
                    f"one of [{MANIFEST_SCHEMA_VERSION!r}, {HARMONIZED_SCHEMA_VERSION!r}]",
                    repr(_sv),
                    _sv in {MANIFEST_SCHEMA_VERSION, HARMONIZED_SCHEMA_VERSION},
                )
            )
            try:
                included_ids = _registered_included_datasets(catalog_path)
            except Exception:
                included_ids = set()
            dfd = doc.get("derived_from_datasets")
            empty_diag_ok = bool(allow_empty_diagnostic and doc.get("publishable") is False)
            dfd_ok = (
                isinstance(dfd, list)
                and (len(dfd) >= 1 or empty_diag_ok)
                and all(isinstance(x, str) and (not included_ids or x in included_ids) for x in dfd)
            )
            checks.append(
                Check(
                    "harmonization contract: derived_from_datasets valid registered IDs",
                    "list of included dataset IDs (empty allowed only for non-publishable diagnostic)"
                    if empty_diag_ok
                    else "non-empty list of included dataset IDs",
                    repr(dfd),
                    dfd_ok,
                )
            )
            cf = doc.get("canonical_frame")
            checks.append(Check.equal("harmonization contract: canonical_frame is ml_ap_v_rhs", "ml_ap_v_rhs", cf.get("name") if isinstance(cf, Mapping) else cf))
            req_tables = {"subjects", "records", "features"}
            missing_req = sorted(req_tables - set(resources.keys()))
            checks.append(Check("harmonization contract: required tables (subjects, records, features) present", "all present", "all present" if not missing_req else f"missing {missing_req}", not missing_req))
            gc = doc.get("git_commit")
            checks.append(Check("harmonization contract: git_commit is 40-char hex", "40-char lowercase hex", repr(gc), isinstance(gc, str) and bool(_HEX40_RE.fullmatch(gc.lower()))))
            bad_h_hashes = [
                k
                for k in ("harmonization_map_sha256", "toolkit_sha256")
                if not (isinstance(doc.get(k), str) and bool(_HEX64_RE.fullmatch(str(doc.get(k)).lower())))
            ]
            checks.append(Check("harmonization contract: provenance SHA-256 digests valid", "harmonization_map_sha256 & toolkit_sha256", "valid" if not bad_h_hashes else f"missing/invalid {bad_h_hashes}", not bad_h_hashes))
            if require_clean_git:
                checks.append(
                    Check.equal("publication gate: git_dirty is False", False, doc.get("git_dirty"))
                )

            # REL-03 & SCI-05: semantic completeness & CSV parity checks for harmonized releases
            is_pub = doc.get("publishable", True) is not False
            if "records" in views and "features" in views:
                n_rec_rows = int(con.sql(f"SELECT count(*) FROM {views['records']}").fetchall()[0][0])
                n_feat_rows = int(con.sql(f"SELECT count(*) FROM {views['features']}").fetchall()[0][0])
                if is_pub:
                    checks.append(
                        Check(
                            "harmonization contract: publishable bundle has non-empty records",
                            ">= 1 record",
                            str(n_rec_rows),
                            n_rec_rows >= 1,
                        )
                    )
                checks.append(
                    Check.equal(
                        "harmonization contract: records and features row counts match",
                        n_rec_rows,
                        n_feat_rows,
                    )
                )
                n_sym_diff = int(
                    con.sql(
                        f"SELECT count(*) FROM ("
                        f"  (SELECT record_id FROM {views['records']} EXCEPT SELECT record_id FROM {views['features']})"
                        f"  UNION ALL"
                        f"  (SELECT record_id FROM {views['features']} EXCEPT SELECT record_id FROM {views['records']})"
                        f")"
                    ).fetchall()[0][0]
                )
                checks.append(
                    Check.equal(
                        "harmonization contract: records and features 1:1 record_id parity",
                        0,
                        n_sym_diff,
                    )
                )
                obs_ds = sorted(
                    str(r[0])
                    for r in con.sql(f"SELECT DISTINCT dataset FROM {views['records']} WHERE dataset IS NOT NULL").fetchall()
                )
                decl_ds = sorted(str(x) for x in dfd) if isinstance(dfd, list) else []
                checks.append(
                    Check.equal(
                        "harmonization contract: derived_from_datasets matches represented datasets in records",
                        obs_ds,
                        decl_ds,
                    )
                )
                for sig_tbl, flag_col in (("cop_signals", "has_cop"), ("com_signals", "has_com"), ("grf_signals", "has_grf")):
                    if sig_tbl in views and flag_col in schemas.get("records", {}):
                        # Audit #14: Exact symmetric record_id set parity (not just counts!)
                        missing_in_sig = [
                            str(r[0])
                            for r in con.sql(
                                f"SELECT record_id FROM {views['records']} WHERE {flag_col} = TRUE "
                                f"EXCEPT SELECT DISTINCT record_id FROM {views[sig_tbl]} ORDER BY 1"
                            ).fetchall()
                        ]
                        extra_in_sig = [
                            str(r[0])
                            for r in con.sql(
                                f"SELECT DISTINCT record_id FROM {views[sig_tbl]} "
                                f"EXCEPT SELECT record_id FROM {views['records']} WHERE {flag_col} = TRUE ORDER BY 1"
                            ).fetchall()
                        ]
                        checks.append(
                            Check(
                                name=f"harmonization contract: {sig_tbl} exact record_id set matches records.{flag_col}",
                                expected="0 missing, 0 extra",
                                observed=(
                                    f"missing_in_signals={len(missing_in_sig)} ({missing_in_sig[:5]}), "
                                    f"extra_in_signals={len(extra_in_sig)} ({extra_in_sig[:5]})"
                                ),
                                ok=(not missing_in_sig and not extra_in_sig),
                            )
                        )

                # CSV parity & digest check when features.csv is present
                csv_file = directory / "features.csv"
                if csv_file.is_file():
                    if isinstance(doc.get("features_csv_sha256"), str):
                        obs_csv_sha = _sha256(csv_file)
                        checks.append(
                            Check.equal(
                                "harmonization contract: features.csv SHA-256 matches manifest",
                                str(doc["features_csv_sha256"]).lower(),
                                obs_csv_sha,
                            )
                        )
                    pq_cols = [r[0] for r in con.sql(f"DESCRIBE SELECT * FROM {views['features']}").fetchall()]
                    csv_rel = con.sql(
                        f"SELECT * FROM read_csv_auto({sql_literal(csv_file)}, HEADER=TRUE, ALL_VARCHAR=TRUE)"
                    )
                    csv_cols = list(csv_rel.columns)
                    checks.append(
                        Check.equal(
                            "harmonization contract: features.csv columns match features.parquet",
                            pq_cols,
                            csv_cols,
                        )
                    )
                    csv_n = int(
                        con.sql(
                            f"SELECT count(*) FROM read_csv_auto({sql_literal(csv_file)}, HEADER=TRUE, ALL_VARCHAR=TRUE)"
                        ).fetchall()[0][0]
                    )
                    checks.append(
                        Check.equal(
                            "harmonization contract: features.csv row count matches features.parquet",
                            n_feat_rows,
                            csv_n,
                        )
                    )
                    if csv_cols == pq_cols and csv_n == n_feat_rows and n_feat_rows > 0:
                        # Value-level cell parity check (re-serialize Parquet via DuckDB CSV and compare normalized hashes)
                        n_id_diff = int(
                            con.sql(
                                f"SELECT count(*) FROM ("
                                f"  SELECT record_id FROM {views['features']} EXCEPT "
                                f"  SELECT record_id FROM read_csv_auto({sql_literal(csv_file)}, HEADER=TRUE, ALL_VARCHAR=TRUE)"
                                f")"
                            ).fetchall()[0][0]
                        )
                        checks.append(
                            Check.equal(
                                "harmonization contract: features.csv record_id parity with features.parquet",
                                0,
                                n_id_diff,
                            )
                        )
                        # Audit #14: Exhaustive typed cell-level parity across ALL published CSV columns (nulls, booleans, numerics, strings)
                        pq_desc = con.sql(f"DESCRIBE SELECT * FROM {views['features']}").fetchall()
                        pq_types = {str(r[0]): str(r[1]).upper() for r in pq_desc}
                        mismatched_cols: dict[str, int] = {}
                        con.execute(
                            f"CREATE OR REPLACE TEMP VIEW _v_csv_all_varchar AS "
                            f"SELECT * FROM read_csv_auto({sql_literal(csv_file)}, HEADER=TRUE, ALL_VARCHAR=TRUE, NULLSTR='')"
                        )
                        for col in pq_cols:
                            if col == "record_id":
                                continue
                            qc = sql_identifier(col)
                            dtype = pq_types.get(col, "")
                            if any(tok in dtype for tok in ("DOUBLE", "FLOAT", "DECIMAL")):
                                pred = (
                                    f"((p.{qc} IS NULL) != (c.{qc} IS NULL)) OR "
                                    f"(p.{qc} IS NOT NULL AND ("
                                    f"  TRY_CAST(c.{qc} AS DOUBLE) IS NULL OR "
                                    f"  (isnan(CAST(p.{qc} AS DOUBLE)) != isnan(TRY_CAST(c.{qc} AS DOUBLE))) OR "
                                    f"  (NOT isnan(CAST(p.{qc} AS DOUBLE)) AND "
                                    f"   abs(CAST(p.{qc} AS DOUBLE) - TRY_CAST(c.{qc} AS DOUBLE)) > "
                                    f"   1e-9 * greatest(1.0, abs(CAST(p.{qc} AS DOUBLE))))"
                                    f"))"
                                )
                            elif "BOOL" in dtype:
                                pred = (
                                    f"((p.{qc} IS NULL) != (c.{qc} IS NULL)) OR "
                                    f"(p.{qc} IS NOT NULL AND ("
                                    f"  TRY_CAST(lower(c.{qc}) AS BOOLEAN) IS NULL OR "
                                    f"  CAST(p.{qc} AS BOOLEAN) != TRY_CAST(lower(c.{qc}) AS BOOLEAN)"
                                    f"))"
                                )
                            elif "INT" in dtype:
                                pred = (
                                    f"((p.{qc} IS NULL) != (c.{qc} IS NULL)) OR "
                                    f"(p.{qc} IS NOT NULL AND ("
                                    f"  TRY_CAST(c.{qc} AS BIGINT) IS NULL OR "
                                    f"  CAST(p.{qc} AS BIGINT) != TRY_CAST(c.{qc} AS BIGINT)"
                                    f"))"
                                )
                            else:
                                pred = (
                                    f"((p.{qc} IS NULL) != (c.{qc} IS NULL)) OR "
                                    f"(p.{qc} IS NOT NULL AND CAST(p.{qc} AS VARCHAR) != c.{qc})"
                                )
                            n_col_diff = int(
                                con.sql(
                                    f"SELECT count(*) FROM {views['features']} p "
                                    f"JOIN _v_csv_all_varchar c USING (record_id) "
                                    f"WHERE {pred}"
                                ).fetchall()[0][0]
                            )
                            if n_col_diff > 0:
                                mismatched_cols[col] = n_col_diff
                        checks.append(
                            Check(
                                name="harmonization contract: features.csv full typed column parity with features.parquet",
                                expected="0 mismatched columns",
                                observed=(
                                    "0 mismatched columns"
                                    if not mismatched_cols
                                    else f"{len(mismatched_cols)} mismatched column(s): {dict(list(mismatched_cols.items())[:10])}"
                                ),
                                ok=(len(mismatched_cols) == 0),
                            )
                        )
    return checks


class ReleaseStaging:
    """Transactional staging directory for validated release promotion.

    Writes all tables and ``metadata.json`` into an isolated sibling staging
    directory. Calling ``commit()`` derives the trusted expected dataset ID
    from ``dataset`` (or ``target_dir.name``), enforces strict IHDS validation
    + canonical source equality whenever the target is a registered included
    dataset or lives under an ``integrated/`` directory (failing closed if the
    catalog cannot be read), and swaps ``stage_dir`` into ``target_dir`` via
    ``target -> backup``, ``stage -> target`` with rollback if the second
    rename fails.

    Promotion linearizes immediately when ``os.replace(stage_dir, target_dir)``
    succeeds (``self._committed = True``). If removing the superseded backup
    directory subsequently fails, ``commit()`` records the error on
    ``self.cleanup_error`` and ``self.leftover_backup`` and returns cleanly
    even under ``warnings.simplefilter('error')``.
    """

    def __init__(
        self,
        target_dir: Path,
        *,
        dataset: str | None = None,
        strict: bool | None = None,
        check_canonical_source: bool | None = None,
        catalog_path: Path | None = None,
    ) -> None:
        self.target_dir = Path(target_dir)
        self.stage_dir = self.target_dir.parent / (
            f".{self.target_dir.name}.staging.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        )
        self._dataset = dataset
        self._strict = strict
        self._check_canonical_source = check_canonical_source
        self._catalog_path = catalog_path
        self._committed = False
        self.validation_checks: list[Check] = []
        self.cleanup_error: OSError | None = None
        self.leftover_backup: Path | None = None

    def __enter__(self) -> ReleaseStaging:
        self.target_dir.parent.mkdir(parents=True, exist_ok=True)
        stale_backups = sorted(self.target_dir.parent.glob(f".{self.target_dir.name}.backup.*"))
        if stale_backups and not self.target_dir.exists():
            raise IntegrationError(
                f"Interrupted previous commit detected: {self.target_dir} is missing while backup "
                f"{stale_backups[0].name} exists; restore or inspect it before staging a new release."
            )
        self.stage_dir.mkdir(parents=True, exist_ok=False)
        return self

    def commit(self) -> list[Check]:
        """Validate the staged release and promote it into ``target_dir`` with rollback."""
        strict_mode = self._strict
        canon_mode = self._check_canonical_source
        in_integrated_dir = self.target_dir.parent.name == "integrated"
        trusted_ds = self._dataset or self.target_dir.name
        expected_ds: str | None = self._dataset

        if strict_mode is None:
            try:
                included_ids = _registered_included_datasets(self._catalog_path)
            except Exception as exc:
                raise IntegrationError(
                    f"Cannot verify strict release eligibility: unreadable catalog ({exc})"
                ) from exc

            manifest_ds: str | None = None
            mpath = self.stage_dir / "metadata.json"
            if mpath.is_file():
                try:
                    raw_ds = json.loads(mpath.read_text(encoding="utf-8")).get("dataset")
                    manifest_ds = str(raw_ds) if isinstance(raw_ds, str) else None
                except Exception:
                    manifest_ds = None

            if in_integrated_dir or trusted_ds in included_ids or (manifest_ds in included_ids):
                strict_mode = True
                if canon_mode is None:
                    canon_mode = True
                expected_ds = trusted_ds
            else:
                strict_mode = False
                if canon_mode is None:
                    canon_mode = False
        elif strict_mode:
            expected_ds = trusted_ds
            if canon_mode is None:
                canon_mode = True

        self.validation_checks = require(
            validate_release(
                self.stage_dir,
                strict=bool(strict_mode),
                profile="integration" if strict_mode else None,
                expected_dataset=expected_ds,
                check_canonical_source=bool(canon_mode),
                catalog_path=self._catalog_path,
            )
        )
        backup_dir = self.target_dir.parent / (
            f".{self.target_dir.name}.backup.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        )
        had_existing = self.target_dir.exists()
        try:
            if had_existing:
                os.replace(self.target_dir, backup_dir)
            os.replace(self.stage_dir, self.target_dir)
            # Linearization point: target_dir now holds the promoted release.
            self._committed = True
        except BaseException:
            if had_existing and backup_dir.exists() and not self.target_dir.exists():
                os.replace(backup_dir, self.target_dir)
            raise
        if had_existing and backup_dir.exists():
            try:
                shutil.rmtree(backup_dir)
            except OSError as exc:
                self.cleanup_error = exc
                self.leftover_backup = backup_dir
                try:
                    warnings.warn(
                        f"Release promoted to {self.target_dir}, but failed to remove superseded backup "
                        f"{backup_dir}: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                except Warning:
                    # TXN-01: never convert a post-promotion cleanup warning into an ambiguous commit failure.
                    pass
        return self.validation_checks

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if not self._committed and self.stage_dir.exists():
            shutil.rmtree(self.stage_dir, ignore_errors=True)


# --------------------------------------------------------------------------- environment


def environment(
    packages: Sequence[str] = (
        "duckdb",
        "polars",
        "pyarrow",
        "numpy",
        "scipy",
        "openpyxl",
        "xlrd",
        "readdata",
        "marimo",
    ),
) -> dict[str, str]:
    """Python, platform and package versions, for the record."""
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for package in packages:
        try:
            info[package] = version(package)
        except PackageNotFoundError:
            info[package] = "not installed"
    return info
