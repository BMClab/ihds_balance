"""Project the stored size of the Santos17 signals under each encoding, from a sample of trials.

Santos17 holds a large share of the collection's raw volume (about 7.4 GB of text). Each trial has
three tab-separated files with six-decimal values: forces (grf, 21 columns), joint angles (ang, 74)
and marker positions (mkr, 130). A systematic sample of trials is encoded as Parquet (float64 and
decimal) and as a DuckDB database, the ratio to the text size is measured per file kind, and the
full size is projected from the text size of all files of that kind.

Usage, from the repository root:

    uv run --group bench python benchmarks/project_sizes.py [--output PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from ihds_balance.integration import environment, fingerprint, sql_identifier, sql_list, sql_literal

REPO = Path(__file__).resolve().parents[1]
DATASETS_ROOT = Path(os.environ.get("IHDS_DATASETS", REPO / "datasets"))
SOURCE = DATASETS_ROOT / "Santos17" / "data"
RUNS_DIR = REPO / "benchmarks" / "results" / "runs"
KINDS = ("grf", "ang", "mkr")
SAMPLE_TRIALS = 15


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="JSON output path (default: benchmarks/results/runs/<UTC>/santos17_size_projection.json)")
    args = parser.parse_args(argv)

    if not SOURCE.is_dir():
        sys.exit(f"Missing Santos17 source directory: {SOURCE} (set $IHDS_DATASETS or link datasets/).")

    utc_now = datetime.now(UTC)
    out_json = args.output or (RUNS_DIR / utc_now.strftime("%Y%m%dT%H%M%SZ") / "santos17_size_projection.json")

    files = {k: sorted(SOURCE.glob(f"PDS*{k}.txt")) for k in KINDS}
    trials = sorted({re.sub(r"(grf|ang|mkr)\.txt$", "", p.name) for p in files["grf"]})
    if not trials:
        sys.exit(f"No PDS*grf.txt files found in {SOURCE}.")
    step = max(1, len(trials) // SAMPLE_TRIALS)
    sample = trials[::step][:SAMPLE_TRIALS]
    out = {
        "utc_timestamp": utc_now.isoformat(),
        "git_commit": _git_commit(),
        "sample_trials": sample,
        "n_trials": len(trials),
        "kinds": {},
    }
    con = duckdb.connect()
    with tempfile.TemporaryDirectory(prefix="ihds_proj_") as tmp_dir:
        tmp = Path(tmp_dir)
        for kind in KINDS:
            paths = [SOURCE / f"{t}{kind}.txt" for t in sample]
            text_sample = sum(p.stat().st_size for p in paths)
            text_all = sum(p.stat().st_size for p in files[kind])
            con.execute(
                f"CREATE OR REPLACE TABLE {kind} AS SELECT regexp_replace(parse_filename(filename, true), '{kind}$', '') AS Trial, "
                f"* EXCLUDE (filename) FROM read_csv({sql_list(paths)}, delim='\t', header=true, filename=true, "
                "sample_size=-1, auto_type_candidates=['DOUBLE'])"
            )
            columns = [r[0] for r in con.sql(f"DESCRIBE {kind}").fetchall() if r[0] != "Trial"]
            decimals = ", ".join(f"CAST({sql_identifier(c)} AS DECIMAL(18,6)) AS {sql_identifier(c)}" for c in columns)
            back = f"(SELECT Trial, {', '.join(f'{sql_identifier(c)}::DOUBLE AS {sql_identifier(c)}' for c in columns)} FROM {{}})"
            sizes, lossless = {}, {}

            pq64 = tmp / f"{kind}_float64.parquet"
            con.execute(f"COPY {kind} TO {sql_literal(pq64)} (FORMAT parquet, COMPRESSION zstd)")
            sizes["parquet_float64_zstd"] = pq64.stat().st_size

            pqdec = tmp / f"{kind}_decimal.parquet"
            con.execute(f"COPY (SELECT Trial, {decimals} FROM {kind}) TO {sql_literal(pqdec)} (FORMAT parquet, COMPRESSION zstd, PARQUET_VERSION v2)")
            sizes["parquet_decimal_zstd_v2"] = pqdec.stat().st_size
            lossless["parquet_decimal_zstd_v2"] = fingerprint(con, back.format(f"read_parquet({sql_literal(pqdec)})")) == fingerprint(con, kind)

            src = f"read_parquet({sql_literal(pq64)})"
            for name, select in (
                ("duckdb_float64", f"SELECT * FROM {src}"),
                ("duckdb_decimal", f"SELECT Trial, {decimals} FROM {src}"),
            ):
                db = tmp / f"{kind}_{name}.duckdb"
                with duckdb.connect(db) as dbc:
                    dbc.execute(f"CREATE TABLE t AS {select}")
                    dbc.execute("CHECKPOINT")
                sizes[name] = db.stat().st_size
                if name == "duckdb_decimal":
                    con.execute(f"ATTACH {sql_literal(db)} AS d (READ_ONLY)")
                    lossless[name] = fingerprint(con, back.format("d.t")) == fingerprint(con, kind)
                    con.execute("DETACH d")

            out["kinds"][kind] = {
                "columns": len(columns),
                "text_bytes_sample": text_sample,
                "text_bytes_all": text_all,
                "files_all": len(files[kind]),
                "sample_input_sha256": {
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
                },
                "sample_bytes": sizes,
                "ratio_to_text": {k: v / text_sample for k, v in sizes.items()},
                "projected_bytes_all": {k: round(v / text_sample * text_all) for k, v in sizes.items()},
                "decimal_lossless": lossless,
            }
            print(kind, {k: f"{v / text_sample:.3f}" for k, v in sizes.items()}, "lossless:", lossless)
    totals = {k: sum(out["kinds"][kind]["projected_bytes_all"][k] for kind in KINDS) for k in out["kinds"]["grf"]["projected_bytes_all"]}
    out["projected_total_bytes"] = totals
    out["text_total_bytes"] = sum(out["kinds"][k]["text_bytes_all"] for k in KINDS)
    out["environment"] = environment(("duckdb",))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("wrote", out_json.relative_to(REPO) if out_json.is_relative_to(REPO) else out_json)
    print("text", out["text_total_bytes"] / 1e9, "GB; projected GB:", {k: round(v / 1e9, 2) for k, v in totals.items()})


if __name__ == "__main__":
    main()
