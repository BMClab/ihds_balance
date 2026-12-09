"""Build alternative storage layouts of the integrated Santos16 data and check they hold the same content.

Usage, from the repository root, after running notebooks/santos16_integration.py:

    uv run --group bench python benchmarks/build_layouts.py [--output PATH]

Inputs: data/integrated/santos16/{trials,signals}.parquet and (optionally) the earlier single-file
output (<datasets>/Santos16/data/santos16.parquet, respecting $IHDS_DATASETS).
Outputs: data/benchmarks/santos16/ (git-ignored) and a timestamped JSON report under
benchmarks/results/runs/<UTC>/santos16_layouts.json (or --output). Exits non-zero without
overwriting --output if any layout fails verification or errors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq

from ihds_balance.integration import environment, fingerprint, sql_identifier, sql_literal

REPO = Path(__file__).resolve().parents[1]
DATASETS_ROOT = Path(os.environ.get("IHDS_DATASETS", REPO / "datasets"))
INTEGRATED = REPO / "data" / "integrated" / "santos16"
LEGACY = DATASETS_ROOT / "Santos16" / "data" / "santos16.parquet"
OUT = REPO / "data" / "benchmarks" / "santos16"
RUNS_DIR = REPO / "benchmarks" / "results" / "runs"

TRIALS = INTEGRATED / "trials.parquet"
SIGNALS = INTEGRATED / "signals.parquet"
SIGNAL_COLUMNS = ["time", "fx", "fy", "fz", "mx", "my", "mz", "cop_x", "cop_y"]
LEGACY_SIGNAL_MAP = {
    "Trial": "trial",
    "Time[s]": "time",
    "Fx[N]": "fx",
    "Fy[N]": "fy",
    "Fz[N]": "fz",
    "Mx[Nm]": "mx",
    "My[Nm]": "my",
    "Mz[Nm]": "mz",
    "COPx[cm]": "cop_x",
    "COPy[cm]": "cop_y",
}
TRIALS_PER_ROW_GROUP = 20  # about the 122,880-row default of the long layouts (20.5 trials)
NESTED_ROW_GROUP_BYTES = TRIALS_PER_ROW_GROUP * len(SIGNAL_COLUMNS) * 6000 * 8


def q(name: str) -> str:
    return sql_identifier(name)


def size(paths: list[Path]) -> int:
    return sum(p.stat().st_size for p in paths)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="JSON output path (default: benchmarks/results/runs/<UTC>/santos16_layouts.json)")
    args = parser.parse_args(argv)

    if not TRIALS.is_file() or not SIGNALS.is_file():
        sys.exit(f"Missing integrated santos16 tables under {INTEGRATED}; run notebooks/santos16_integration.py first.")

    utc_now = datetime.now(UTC)
    stamp = utc_now.strftime("%Y%m%dT%H%M%SZ")
    out_json = args.output or (RUNS_DIR / stamp / "santos16_layouts.json")

    OUT.mkdir(parents=True, exist_ok=True)
    input_fingerprints = {
        "trials.parquet": _sha256(TRIALS),
        "signals.parquet": _sha256(SIGNALS),
    }

    con = duckdb.connect()
    con.execute(f"CREATE VIEW trials AS SELECT * FROM read_parquet({sql_literal(TRIALS)})")
    con.execute(f"CREATE VIEW signals AS SELECT * FROM read_parquet({sql_literal(SIGNALS)})")
    joined = "(SELECT * FROM trials JOIN signals USING (trial))"
    reference_joined = fingerprint(con, joined)
    reference_signals = fingerprint(con, "signals")
    layouts: dict[str, dict] = {}

    def record(name, files, description, verified, build_s=None):
        layouts[name] = {
            "description": description,
            "files": [str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p) for p in files],
            "n_files": len(files),
            "bytes": size(files),
            "content_identical": verified,
            "build_seconds": build_s,
        }
        print(f"{name:22s} {size(files) / 1e6:8.1f} MB  identical={verified}  {description}")

    # L0: the earlier single denormalized file, as written by pandas + fastparquet (legacy headers).
    if LEGACY.is_file():
        legacy_select = ", ".join(f"{q(old)} AS {q(new)}" for old, new in LEGACY_SIGNAL_MAP.items())
        legacy_signals = f"(SELECT {legacy_select} FROM read_parquet({sql_literal(LEGACY)}))"
        record(
            "legacy_single",
            [LEGACY],
            "earlier output: one denormalized table, fastparquet, snappy, one row group",
            fingerprint(con, legacy_signals) == reference_signals,
        )

    # L1: one denormalized table written by DuckDB with zstd and default row groups.
    single = OUT / "single_denormalized.parquet"
    t = time.perf_counter()
    con.execute(f"COPY (SELECT * FROM {joined} ORDER BY trial, time) TO {sql_literal(single)} (FORMAT parquet, COMPRESSION zstd)")
    record("single", [single], "one denormalized table, zstd", fingerprint(con, f"read_parquet({sql_literal(single)})") == reference_joined, time.perf_counter() - t)

    # L2: the integration output.
    record("two_tables", [TRIALS, SIGNALS], "trials + signals (float64), zstd: the integration output", True)

    # L3: signals stored as decimals (exactly the six-decimal source text).
    decimal_dir = OUT / "decimal"
    decimal_dir.mkdir(exist_ok=True)
    casts = ", ".join(
        f"CAST({q(c)} AS DECIMAL({'9,3' if c == 'time' else '15,6'})) AS {q(c)}" for c in SIGNAL_COLUMNS
    )
    t = time.perf_counter()
    con.execute(f"COPY trials TO {sql_literal(decimal_dir / 'trials.parquet')} (FORMAT parquet, COMPRESSION zstd)")
    con.execute(
        f"COPY (SELECT trial, {casts} FROM signals) TO {sql_literal(decimal_dir / 'signals.parquet')} "
        "(FORMAT parquet, COMPRESSION zstd, PARQUET_VERSION v2)"
    )
    back = f"(SELECT trial, {', '.join(f'{q(c)}::DOUBLE AS {q(c)}' for c in SIGNAL_COLUMNS)} FROM read_parquet({sql_literal(decimal_dir / 'signals.parquet')}))"
    record(
        "two_tables_decimal",
        [decimal_dir / "trials.parquet", decimal_dir / "signals.parquet"],
        "trials + signals as DECIMAL(15,6), zstd, Parquet v2 encodings",
        fingerprint(con, back) == reference_signals,
        time.perf_counter() - t,
    )

    # L4: one file, one row per trial, metadata columns plus one list column per channel.
    nested = OUT / "single_nested.parquet"
    lists = ", ".join(f"list({q(c)} ORDER BY time) AS {q(c)}" for c in SIGNAL_COLUMNS)
    t = time.perf_counter()
    con.execute(
        f"COPY (SELECT * FROM trials JOIN (SELECT trial, {lists} FROM signals GROUP BY trial) USING (trial) ORDER BY trial) "
        f"TO {sql_literal(nested)} (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE_BYTES {NESTED_ROW_GROUP_BYTES})"
    )
    unnested = (
        f"(SELECT trial, {', '.join(f'unnest({q(c)}) AS {q(c)}' for c in SIGNAL_COLUMNS)} "
        f"FROM read_parquet({sql_literal(nested)}))"
    )
    record(
        "single_nested",
        [nested],
        f"one row per trial: metadata columns + 9 list columns, zstd, about {TRIALS_PER_ROW_GROUP} trials per row group",
        fingerprint(con, unnested) == reference_signals,
        time.perf_counter() - t,
    )
    print("   nested row groups:", pq.ParquetFile(nested).num_row_groups)

    # L5: one DuckDB database file with both tables.
    for name, signal_select, description in [
        ("duckdb_file", "SELECT * FROM signals", "DuckDB database: trials + signals (float64)"),
        ("duckdb_file_decimal", f"SELECT trial, {casts} FROM signals", "DuckDB database: trials + signals as DECIMAL(15,6)"),
    ]:
        db = OUT / f"{name}.duckdb"
        db.unlink(missing_ok=True)
        t = time.perf_counter()
        with duckdb.connect(db) as dbc:
            dbc.execute(f"CREATE TABLE trials AS SELECT * FROM read_parquet({sql_literal(TRIALS)}) ORDER BY trial")
            dbc.execute(
                f"CREATE TABLE signals AS SELECT * FROM ({signal_select.replace('FROM signals', f'FROM read_parquet({sql_literal(SIGNALS)})')}) "
                "ORDER BY trial, time"
            )
            dbc.execute("CHECKPOINT")
        build = time.perf_counter() - t
        con.execute(f"ATTACH {sql_literal(db)} AS {name} (READ_ONLY)")
        stored = f"{name}.signals" if name == "duckdb_file" else (
            f"(SELECT trial, {', '.join(f'{q(c)}::DOUBLE AS {q(c)}' for c in SIGNAL_COLUMNS)} FROM {name}.signals)"
        )
        record(name, [db], description, fingerprint(con, stored) == reference_signals, build)
        con.execute(f"DETACH {name}")

    # L6: HDF5 (optional bench dependency, imported lazily).
    try:
        import h5py

        h5 = OUT / "signals.h5"
        t = time.perf_counter()
        trials = [r[0] for r in con.sql("SELECT trial FROM trials ORDER BY trial").fetchall()]
        flat = con.sql(f"SELECT {', '.join(q(c) for c in SIGNAL_COLUMNS)} FROM signals ORDER BY trial, time").fetchnumpy()
        matrix = np.column_stack([flat[c] for c in SIGNAL_COLUMNS])
        counts = [r[1] for r in con.sql("SELECT trial, count(*) FROM signals GROUP BY trial ORDER BY trial").fetchall()]
        bounds = np.cumsum([0, *counts])
        with h5py.File(h5, "w") as f:
            f.attrs["columns"] = SIGNAL_COLUMNS
            for trial, start, end in zip(trials, bounds[:-1], bounds[1:], strict=True):
                f.create_dataset(trial, data=matrix[start:end], chunks=(end - start, len(SIGNAL_COLUMNS)), compression="gzip", compression_opts=4, shuffle=True)
        build = time.perf_counter() - t
        with h5py.File(h5, "r") as f:
            same = list(f) == trials and all(
                np.array_equal(f[tr][:], matrix[s:e]) for tr, s, e in zip(trials, bounds[:-1], bounds[1:], strict=True)
            )
        record("hdf5", [TRIALS, h5], "trials.parquet + HDF5 with one gzip+shuffle array per trial", same, build)
    except Exception as exc:
        layouts["hdf5"] = {"error": f"{type(exc).__name__}: {exc}"}
        print("hdf5 failed:", exc)

    # L7: Vortex (optional bench dependency, imported lazily).
    try:
        import vortex

        vx = OUT / "signals.vortex"
        t = time.perf_counter()
        vortex.io.write(pq.read_table(SIGNALS), str(vx))
        build = time.perf_counter() - t
        reference = pq.read_table(SIGNALS)
        roundtrip = vortex.open(str(vx)).to_arrow().read_all()
        same = roundtrip.cast(reference.schema).equals(reference)
        record("vortex_signals", [TRIALS, vx], "trials.parquet + signals in Vortex (default options)", same, build)
        layouts["vortex_signals"]["note"] = f"read back with types {sorted({str(t) for t in roundtrip.schema.types})}"
    except Exception as exc:
        layouts["vortex_signals"] = {"error": f"{type(exc).__name__}: {exc}"}
        print("vortex failed:", exc)

    mismatches = [k for k, v in layouts.items() if "error" not in v and not v.get("content_identical", False)]
    errors = [k for k, v in layouts.items() if "error" in v]
    if mismatches or errors:
        (OUT / "inputs.json").unlink(missing_ok=True)
        sys.exit(
            f"Refusing to write {out_json} or mark layouts fresh: layout failures detected "
            f"(mismatches={mismatches}, errors={errors}). "
            "Install optional bench dependencies with `uv sync --group bench`."
        )

    # BEN-02: write freshness stamp ONLY after all selected layouts pass verification, with output digests.
    output_digests: dict[str, dict[str, str]] = {}
    for lname, lmeta in layouts.items():
        if lname == "vortex_signals":
            continue
        fmap: dict[str, str] = {}
        for fstr in lmeta["files"]:
            fp = Path(fstr) if Path(fstr).is_absolute() else (REPO / fstr)
            fmap[fstr] = _sha256(fp)
        output_digests[lname] = fmap

    (OUT / "inputs.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "utc_timestamp": utc_now.isoformat(),
                "git_commit": _git_commit(),
                "input_sha256": input_fingerprints,
                "built_layouts": sorted(layouts.keys()),
                "output_sha256": output_digests,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "utc_timestamp": utc_now.isoformat(),
                "git_commit": _git_commit(),
                "input_sha256": input_fingerprints,
                "environment": environment(("duckdb", "polars", "pyarrow", "pandas", "h5py", "vortex-data")),
                "cpu_count": os.cpu_count(),
                "layouts": layouts,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("wrote", out_json.relative_to(REPO) if out_json.is_relative_to(REPO) else out_json)


if __name__ == "__main__":
    main()
