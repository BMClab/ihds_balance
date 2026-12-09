"""Write small test files, one per candidate storage option, for checking readers in R, MATLAB and other languages.

Usage, from the repository root, after running notebooks/santos16_integration.py:

    uv run python benchmarks/interop/make_files.py [output folder]

Writes two Santos16 trials (12,000 samples) and their metadata, by default to data/interop/ (git-ignored):

    signals_float64_v1.parquet  float64, zstd, Parquet v1 pages      (the current integration output)
    signals_float64_v1_snappy.parquet  the same with snappy compression (older readers may lack zstd)
    signals_float64_v2.parquet  float64, zstd, Parquet v2 encodings  (DuckDB: BYTE_STREAM_SPLIT for doubles)
    signals_decimal_v1.parquet  DECIMAL(15,6) as INT64, zstd, v1 pages
    signals_decimal_v2.parquet  DECIMAL(15,6) as INT64, zstd, v2 encodings (DELTA_BINARY_PACKED)
    trials.parquet              metadata: text, integers and doubles, zstd, v1 pages
    sample.duckdb               DuckDB database, tables trials and signals (float64), storage format v2.0.0 (DuckDB 2.x only)
    sample_v1.duckdb            the same, storage format v1.0.0 (readable by DuckDB 1.0 and later,
                                e.g. MATLAB Database Toolbox, which uses DuckDB 1.4)
    expected.csv                every signal value as its shortest exact decimal text (the source digits)
    expected.f64                the same values as raw little-endian float64, row by row (exact reference for the checks)

Then run check_readers.R and check_readers.m from the same folder (see their headers).
"""

import sys
from array import array
from pathlib import Path

import duckdb

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "data" / "integrated" / "santos16"
TRIALS = ("BDS00001", "BDS01000")
SIGNALS = ["time", "fx", "fy", "fz", "mx", "my", "mz", "cop_x", "cop_y"]


def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    keys = ", ".join(f"'{t}'" for t in TRIALS)
    con.execute(f"CREATE TABLE signals AS SELECT * FROM read_parquet('{SRC / 'signals.parquet'}') WHERE trial IN ({keys}) ORDER BY trial, time")
    con.execute(f"CREATE TABLE trials AS SELECT * FROM read_parquet('{SRC / 'trials.parquet'}') WHERE trial IN ({keys}) ORDER BY trial")
    decimals = ", ".join(f"CAST({q(c)} AS DECIMAL(15,6)) AS {q(c)}" for c in SIGNALS)
    for name, select, version, codec in [
        ("signals_float64_v1", "SELECT * FROM signals", "v1", "zstd"),
        ("signals_float64_v1_snappy", "SELECT * FROM signals", "v1", "snappy"),
        ("signals_float64_v2", "SELECT * FROM signals", "v2", "zstd"),
        ("signals_decimal_v1", f"SELECT trial, {decimals} FROM signals", "v1", "zstd"),
        ("signals_decimal_v2", f"SELECT trial, {decimals} FROM signals", "v2", "zstd"),
        ("trials", "SELECT * FROM trials", "v1", "zstd"),
    ]:
        con.execute(f"COPY ({select}) TO '{out / name}.parquet' (FORMAT parquet, COMPRESSION {codec}, PARQUET_VERSION {version})")
    for name, version in [("sample", "latest"), ("sample_v1", "v1.0.0")]:
        db = out / f"{name}.duckdb"
        db.unlink(missing_ok=True)
        option = "" if version == "latest" else f" (STORAGE_VERSION '{version}')"
        con.execute(f"ATTACH '{db}' AS sample{option}")
        con.execute("CREATE TABLE sample.trials AS FROM trials")
        con.execute("CREATE TABLE sample.signals AS FROM signals")
        con.execute("DETACH sample")
    cols = ", ".join(f"CAST({q(c)} AS VARCHAR) AS {q(c)}" for c in SIGNALS)  # shortest text that round-trips
    con.execute(f"COPY (SELECT trial, {cols} FROM signals ORDER BY trial, time) TO '{out / 'expected.csv'}' (HEADER, DELIMITER ',', QUOTE '')")
    values = array("d", (v for row in con.sql(f"SELECT {', '.join(q(c) for c in SIGNALS)} FROM signals ORDER BY trial, time").fetchall() for v in row))
    if sys.byteorder != "little":
        values.byteswap()
    (out / "expected.f64").write_bytes(values.tobytes())
    for p in sorted(out.iterdir()):
        enc = ""
        if p.suffix == ".parquet":
            enc = sorted({e.strip() for (e,) in con.sql(f"SELECT DISTINCT unnest(string_split(encodings, ',')) FROM parquet_metadata('{p}')").fetchall()})
        print(f"{p.name:28s} {p.stat().st_size:>9,} B  {enc}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "data" / "interop")
