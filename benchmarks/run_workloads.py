"""Time representative workloads on each Santos16 layout, verifying every answer.

Usage, from the repository root, after benchmarks/build_layouts.py:

    uv run --group bench python benchmarks/run_workloads.py [--output PATH]

Each (layout, reader, workload) runs in a fresh process. On Linux, the layout's files are evicted
from the operating system's page cache (posix_fadvise DONTNEED) before the first, "cold" run; three
"warm" runs follow, each with a new reader. Only the benchmarked engine is imported in each worker
(before timing). Peak memory is measured on Linux via /proc/self/clear_refs and /proc/self/status.
Reference answers are passed to workers via np.savez + JSON in a per-run temporary directory
(no pickle). Results default to benchmarks/results/runs/<UTC>/santos16_workloads.json; the script
refuses to write output and exits non-zero if any measurement fails or is unverified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASETS_ROOT = Path(os.environ.get("IHDS_DATASETS", REPO / "datasets"))
BENCH = REPO / "data" / "benchmarks" / "santos16"
INTEGRATED = REPO / "data" / "integrated" / "santos16"
LEGACY = DATASETS_ROOT / "Santos16" / "data" / "santos16.parquet"
PUBLISHED_FEATURES = DATASETS_ROOT / "Santos16" / "data" / "BDSinfoCOP.txt"
RUNS_DIR = REPO / "benchmarks" / "results" / "runs"

SIG = ["time", "fx", "fy", "fz", "mx", "my", "mz", "cop_x", "cop_y"]
X, Y = "cop_x", "cop_y"
KEY = "trial"
TIME = "time"
TRIAL = "BDS01000"
COHORT = {"age_group": "Old", "vision": "Closed", "surface": "Foam"}
GROUP = ["age_group", "vision", "surface"]
LEGACY_COL_MAP = {
    "trial": "Trial",
    "time": "Time[s]",
    "fx": "Fx[N]",
    "fy": "Fy[N]",
    "fz": "Fz[N]",
    "mx": "Mx[Nm]",
    "my": "My[Nm]",
    "mz": "Mz[Nm]",
    "cop_x": "COPx[cm]",
    "cop_y": "COPy[cm]",
    "age_group": "AgeGroup",
    "vision": "Vision",
    "surface": "Surface",
}
FS = 100
REPEATS = 3

LAYOUT_FILES = {
    "legacy_single": [LEGACY],
    "single": [BENCH / "single_denormalized.parquet"],
    "two_tables": [INTEGRATED / "trials.parquet", INTEGRATED / "signals.parquet"],
    "two_tables_decimal": [BENCH / "decimal" / "trials.parquet", BENCH / "decimal" / "signals.parquet"],
    "single_nested": [BENCH / "single_nested.parquet"],
    "duckdb_file": [BENCH / "duckdb_file.duckdb"],
    "hdf5": [INTEGRATED / "trials.parquet", BENCH / "signals.h5"],
}
DENORMALIZED = {"legacy_single", "single"}
ALL = ["one_trial", "cohort", "features", "counts", "load_all"]
QUERIES = ["one_trial", "cohort", "features", "counts"]
MATRIX = {
    "legacy_single": {"duckdb": QUERIES, "polars": ALL, "pandas": ALL},
    "single": {"duckdb": QUERIES, "polars": ALL, "pandas": ALL},
    "two_tables": {"duckdb": QUERIES, "polars": ALL, "pandas": ALL},
    "two_tables_decimal": {"duckdb": QUERIES, "polars": ALL, "pandas": ALL},
    "single_nested": {"duckdb": QUERIES, "polars": ALL},
    "duckdb_file": {"duckdb": QUERIES},
    "hdf5": {"h5py": ["one_trial", "cohort", "features"]},
}


# --------------------------------------------------------------------------- shared numerics


def cop_speed(x: np.ndarray, y: np.ndarray) -> float:
    """Mean COP speed as defined by the dataset authors: path length / (samples / fs)."""
    return float(np.sum(np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2)) / (len(x) / FS))


def speeds(trials, counts, x, y) -> dict[str, float]:
    bounds = np.cumsum([0, *counts])
    return {str(t): cop_speed(x[s:e], y[s:e]) for t, s, e in zip(trials, bounds[:-1], bounds[1:], strict=True)}


# --------------------------------------------------------------------------- DuckDB


def lit(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def qi(name: str) -> str:
    return '"' + name + '"'


def _col(layout: str, name: str) -> str:
    return LEGACY_COL_MAP[name] if layout == "legacy_single" else name


def run_duckdb(layout: str, workload: str):
    import duckdb

    files = LAYOUT_FILES[layout]
    k_col = _col(layout, KEY)
    t_col = _col(layout, TIME)
    sig_cols = [_col(layout, c) for c in SIG]
    x_col, y_col = _col(layout, X), _col(layout, Y)
    grp_cols = [_col(layout, c) for c in GROUP]
    if layout == "duckdb_file":
        con = duckdb.connect(files[0], read_only=True)
        trials, signals = "trials", "signals"
    else:
        con = duckdb.connect()
        if layout in DENORMALIZED or layout == "single_nested":
            trials = signals = f"read_parquet({lit(files[0])})"
        else:
            trials, signals = f"read_parquet({lit(files[0])})", f"read_parquet({lit(files[1])})"
            if layout == "two_tables_decimal":
                signals = f"(SELECT {qi(k_col)}, {', '.join(f'{qi(c)}::DOUBLE AS {qi(c)}' for c in sig_cols)} FROM {signals})"
    where = " AND ".join(f"{qi(_col(layout, k))} = '{v}'" for k, v in COHORT.items())
    with con:
        if layout == "single_nested":
            if workload == "one_trial":
                t = con.sql(f"SELECT {', '.join(map(qi, sig_cols))} FROM {signals} WHERE {qi(k_col)} = ?", params=[TRIAL]).to_arrow_table()
                return np.column_stack([t[c].combine_chunks().flatten().to_numpy() for c in sig_cols])
            if workload == "cohort":
                rows = con.sql(f"SELECT {qi(k_col)}, list_aggregate({qi(x_col)}, 'stddev_pop') FROM {signals} WHERE {where}").fetchall()
                return dict(rows)
            if workload == "features":
                t = con.sql(f"SELECT {qi(k_col)}, {qi(x_col)}, {qi(y_col)} FROM {signals}").to_arrow_table()
                xs, ys = t[x_col].combine_chunks(), t[y_col].combine_chunks()
                counts = np.diff(xs.offsets.to_numpy())
                return speeds(t[k_col].to_pylist(), counts, xs.flatten().to_numpy(), ys.flatten().to_numpy())
        if workload == "one_trial":
            r = con.sql(f"SELECT {', '.join(map(qi, sig_cols))} FROM {signals} WHERE {qi(k_col)} = ? ORDER BY {qi(t_col)}", params=[TRIAL]).fetchnumpy()
            return np.column_stack([r[c] for c in sig_cols])
        if workload == "cohort":
            if layout in DENORMALIZED:
                q = f"SELECT {qi(k_col)}, stddev_pop({qi(x_col)}) FROM {signals} WHERE {where} GROUP BY {qi(k_col)}"
            else:
                q = f"SELECT {qi(k_col)}, stddev_pop(s.{qi(x_col)}) FROM {trials} t JOIN {signals} s USING ({qi(k_col)}) WHERE {where} GROUP BY {qi(k_col)}"
            return dict(con.sql(q).fetchall())
        if workload == "features":
            # BEN-01: explicitly order by trial and time so unsorted/interleaved inputs never corrupt COP speed.
            r = con.sql(
                f"SELECT {qi(k_col)}, {qi(x_col)}, {qi(y_col)} FROM {signals} ORDER BY {qi(k_col)}, {qi(t_col)}"
            ).fetchnumpy()
            counts = con.sql(
                f"SELECT {qi(k_col)}, count(*) FROM {signals} GROUP BY {qi(k_col)} ORDER BY {qi(k_col)}"
            ).fetchall()
            return speeds([c[0] for c in counts], [c[1] for c in counts], r[x_col], r[y_col])
        if workload == "counts":
            n = f"count(DISTINCT {qi(k_col)})" if layout in DENORMALIZED else "count(*)"
            rows = con.sql(f"SELECT {', '.join(map(qi, grp_cols))}, {n} FROM {trials} GROUP BY ALL").fetchall()
            return {tuple(r[:3]): r[3] for r in rows}
    raise ValueError(workload)


# --------------------------------------------------------------------------- Polars


def run_polars(layout: str, workload: str):
    import polars as pl

    files = LAYOUT_FILES[layout]
    k_col = _col(layout, KEY)
    t_col = _col(layout, TIME)
    sig_cols = [_col(layout, c) for c in SIG]
    x_col, y_col = _col(layout, X), _col(layout, Y)
    grp_cols = [_col(layout, c) for c in GROUP]
    cohort = pl.all_horizontal([pl.col(_col(layout, k)) == v for k, v in COHORT.items()])
    if workload == "load_all":
        frames = [pl.read_parquet(f) for f in files]
        return {"rows": [f.height for f in frames], "estimated_bytes": sum(f.estimated_size() for f in frames)}
    if layout == "single_nested":
        lf = pl.scan_parquet(files[0])
        if workload == "one_trial":
            row = lf.filter(pl.col(k_col) == TRIAL).select(sig_cols).collect()
            return np.column_stack([row[c][0].to_numpy() for c in sig_cols])
        if workload == "cohort":
            df = lf.filter(cohort).select(k_col, pl.col(x_col).list.eval(pl.element().std(ddof=0)).list.first()).collect()
            return dict(df.iter_rows())
        if workload == "features":
            df = lf.select(k_col, x_col, y_col).collect()
            return speeds(df[k_col].to_list(), df[x_col].list.len().to_numpy(), df[x_col].explode().to_numpy(), df[y_col].explode().to_numpy())
        if workload == "counts":
            df = lf.group_by(grp_cols).agg(pl.len()).collect()
            return {tuple(r[:3]): r[3] for r in df.iter_rows()}
    if layout in DENORMALIZED:
        trials = signals = pl.scan_parquet(files[0])
    else:
        trials, signals = pl.scan_parquet(files[0]), pl.scan_parquet(files[1])
        if layout == "two_tables_decimal":
            signals = signals.with_columns(pl.col(sig_cols).cast(pl.Float64))
    if workload == "one_trial":
        return signals.filter(pl.col(k_col) == TRIAL).select(sig_cols).sort(t_col).collect().to_numpy()
    if workload == "cohort":
        if layout in DENORMALIZED:
            q = signals.filter(cohort).group_by(k_col).agg(pl.col(x_col).std(ddof=0))
        else:
            q = trials.filter(cohort).select(k_col).join(signals.select(k_col, x_col), on=k_col).group_by(k_col).agg(pl.col(x_col).std(ddof=0))
        return dict(q.collect().iter_rows())
    if workload == "features":
        # BEN-01: explicitly sort by trial and time so interleaved inputs yield identical results.
        df = signals.select(k_col, t_col, x_col, y_col).sort([k_col, t_col]).collect()
        counts = df.group_by(k_col, maintain_order=True).len()
        return speeds(counts[k_col].to_list(), counts["len"].to_numpy(), df[x_col].to_numpy(), df[y_col].to_numpy())
    if workload == "counts":
        agg = pl.col(k_col).n_unique() if layout in DENORMALIZED else pl.len()
        df = trials.group_by(grp_cols).agg(agg).collect()
        return {tuple(r[:3]): r[3] for r in df.iter_rows()}
    raise ValueError(workload)


# --------------------------------------------------------------------------- pandas


def run_pandas(layout: str, workload: str):
    import pandas as pd

    files = LAYOUT_FILES[layout]
    k_col = _col(layout, KEY)
    t_col = _col(layout, TIME)
    sig_cols = [_col(layout, c) for c in SIG]
    x_col, y_col = _col(layout, X), _col(layout, Y)
    grp_cols = [_col(layout, c) for c in GROUP]
    trials_file = signals_file = files[0]
    if layout not in DENORMALIZED:
        trials_file, signals_file = files
    to_float = layout == "two_tables_decimal"
    if workload == "load_all":
        frames = [pd.read_parquet(f) for f in files]
        return {"rows": [len(f) for f in frames], "estimated_bytes": int(sum(f.memory_usage(deep=True).sum() for f in frames))}
    if workload == "one_trial":
        df = pd.read_parquet(signals_file, columns=sig_cols, filters=[(k_col, "==", TRIAL)])
        return df.sort_values(t_col).to_numpy(dtype=float)
    if workload == "cohort":
        if layout in DENORMALIZED:
            df = pd.read_parquet(signals_file, columns=[k_col, x_col], filters=[(_col(layout, k), "==", v) for k, v in COHORT.items()])
        else:
            t = pd.read_parquet(trials_file, columns=[k_col, *grp_cols], filters=[(_col(layout, k), "==", v) for k, v in COHORT.items()])
            df = pd.read_parquet(signals_file, columns=[k_col, x_col], filters=[(k_col, "in", t[k_col].tolist())])
        if to_float:
            df[x_col] = df[x_col].astype(float)
        return {str(k): float(v) for k, v in df.groupby(k_col, observed=True)[x_col].std(ddof=0).items()}
    if workload == "features":
        df = pd.read_parquet(signals_file, columns=[k_col, t_col, x_col, y_col]).sort_values([k_col, t_col], kind="mergesort")
        counts = df.groupby(k_col, sort=False, observed=True).size()
        return speeds(counts.index.tolist(), counts.to_numpy(), df[x_col].to_numpy(dtype=float), df[y_col].to_numpy(dtype=float))
    if workload == "counts":
        df = pd.read_parquet(trials_file, columns=[k_col, *grp_cols])
        if layout in DENORMALIZED:
            df = df.drop_duplicates()
        return {tuple(map(str, k)): int(v) for k, v in df.groupby(grp_cols, observed=True).size().items()}
    raise ValueError(workload)


# --------------------------------------------------------------------------- HDF5


def run_h5py(layout: str, workload: str):
    import h5py
    import polars as pl

    trials_file, h5 = LAYOUT_FILES[layout]
    with h5py.File(h5, "r") as f:
        ix, iy = SIG.index(X), SIG.index(Y)
        if workload == "one_trial":
            return f[TRIAL][:]
        if workload == "cohort":
            cohort = pl.all_horizontal([pl.col(k) == v for k, v in COHORT.items()])
            selected = pl.scan_parquet(trials_file).filter(cohort).select(KEY).collect()[KEY].to_list()
            return {t: float(np.std(f[t][:, ix])) for t in selected}
        if workload == "features":
            out = {}
            for t in f:
                a = f[t][:]
                out[t] = cop_speed(a[:, ix], a[:, iy])
            return out
    raise ValueError(workload)


RUNNERS = {"duckdb": run_duckdb, "polars": run_polars, "pandas": run_pandas, "h5py": run_h5py}


# --------------------------------------------------------------------------- reference and checks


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


def build_reference() -> dict:
    ref = {
        "one_trial": run_duckdb("two_tables", "one_trial"),
        "cohort": run_duckdb("two_tables", "cohort"),
        "features": run_duckdb("two_tables", "features"),
        "counts": run_duckdb("two_tables", "counts"),
    }
    if PUBLISHED_FEATURES.is_file():
        with PUBLISHED_FEATURES.open(newline="") as f:
            published = {r["Trial"]: float(r["COPvelo"]) for r in csv.DictReader(f, delimiter="\t")}
        rel = [abs(ref["features"][t] - v) / max(abs(v), 1e-12) for t, v in published.items()]
        max_rel = max(rel)
        same_trials = set(published) == set(ref["features"])
        ref["published_check"] = {
            "trials_compared": len(rel),
            "same_trials": same_trials,
            "max_relative_difference": max_rel,
            "ok": same_trials and max_rel <= 1e-12,
        }
        if not ref["published_check"]["ok"]:
            raise RuntimeError(f"Reference features disagree with published COPvelo: {ref['published_check']}")
    else:
        ref["published_check"] = {"skipped": f"{PUBLISHED_FEATURES} not found"}
    return ref


def save_reference(ref: dict, ref_dir: Path) -> None:
    np.savez(ref_dir / "one_trial.npz", arr=ref["one_trial"])
    payload = {
        "cohort": ref["cohort"],
        "features": ref["features"],
        "counts": [[list(k), v] for k, v in ref["counts"].items()],
        "published_check": ref["published_check"],
    }
    (ref_dir / "reference.json").write_text(json.dumps(payload), encoding="utf-8")


def load_reference(ref_dir: Path) -> dict:
    payload = json.loads((ref_dir / "reference.json").read_text(encoding="utf-8"))
    with np.load(ref_dir / "one_trial.npz") as npz:
        one_trial = npz["arr"].copy()
    return {
        "one_trial": one_trial,
        "cohort": payload["cohort"],
        "features": payload["features"],
        "counts": {tuple(k): v for k, v in payload["counts"]},
        "published_check": payload["published_check"],
    }


def verify(workload: str, result, ref: dict, layout: str) -> tuple[bool, str]:
    if workload == "load_all":
        expected = [11_580_000] if layout in DENORMALIZED else [1930] if layout == "single_nested" else [1930, 11_580_000]
        return result["rows"] == expected, f"rows {result['rows']} (row-count check only)"
    expected = ref[workload]
    if workload == "one_trial":
        ok = result.shape == expected.shape and np.array_equal(result, expected)
        return ok, f"shape {result.shape}, bitwise {'identical' if ok else 'different'}"
    if workload == "counts":
        got = {tuple(map(str, k)): int(v) for k, v in result.items()}
        want = {tuple(map(str, k)): int(v) for k, v in expected.items()}
        return got == want, f"{len(got)} groups"
    got = {str(k): float(v) for k, v in result.items()}
    if set(got) != set(expected):
        return False, f"{len(got)} trials, expected {len(expected)}"
    # BEN-01: explicitly reject any NaN or Inf before tolerance aggregation (Python max() can ignore a later NaN).
    bad_got = [k for k, v in got.items() if not np.isfinite(v)]
    bad_exp = [k for k, v in expected.items() if not np.isfinite(v)]
    if bad_got or bad_exp:
        return False, f"non-finite values detected (observed={bad_got[:5]}, expected={bad_exp[:5]})"
    tolerance = 1e-12 if workload == "features" else 1e-9
    worst = max(
        (abs(got[k] - v) if v == 0.0 else abs(got[k] - v) / abs(v))
        for k, v in expected.items()
    )
    return worst <= tolerance, f"{len(got)} trials, max diff {worst:.1e}"


# --------------------------------------------------------------------------- processes (Linux-guarded)


def evict(paths: list[Path]) -> None:
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def resident_bytes(paths: list[Path]) -> int | None:
    if shutil.which("fincore") is None:
        return None
    out = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES", *map(str, paths)], capture_output=True, text=True, check=True)
    return sum(int(v) for v in out.stdout.split())


def memory() -> dict[str, int] | None:
    """Current (VmRSS) and peak (VmHWM) resident memory of this process, in bytes (Linux only)."""
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return None
    with status_path.open() as f:
        return {k: int(v.split()[0]) * 1024 for k, v in (line.split(":", 1) for line in f if ":" in line) if k in ("VmRSS", "VmHWM")}


def _preload_engine(engine: str) -> None:
    if engine == "duckdb":
        import duckdb  # noqa: F401
    elif engine == "polars":
        import polars  # noqa: F401
    elif engine == "pandas":
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
    elif engine == "h5py":
        import h5py  # noqa: F401
        import polars  # noqa: F401


def worker(layout: str, engine: str, workload: str, ref_dir: str) -> None:
    _preload_engine(engine)

    ref = load_reference(Path(ref_dir))
    run = RUNNERS[engine]
    eviction_attempted = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
    evict(LAYOUT_FILES[layout])
    resident_before = resident_bytes(LAYOUT_FILES[layout])
    clear_refs = Path("/proc/self/clear_refs")
    if clear_refs.is_file():
        try:
            clear_refs.write_text("5")
        except OSError:
            pass
    mem_before = memory()
    base = mem_before["VmRSS"] if mem_before else None
    t = time.perf_counter()
    result = run(layout, workload)
    cold = time.perf_counter() - t
    ok, detail = verify(workload, result, ref, layout)
    warm = []
    warm_all_ok = True
    for _ in range(REPEATS):
        t = time.perf_counter()
        warm_res = run(layout, workload)
        warm.append(time.perf_counter() - t)
        w_ok, _ = verify(workload, warm_res, ref, layout)
        warm_all_ok = warm_all_ok and w_ok
    ok = ok and warm_all_ok
    mem_after = memory()
    peak = mem_after["VmHWM"] if mem_after else None
    record = {
        "layout": layout,
        "reader": engine,
        "workload": workload,
        "verified": ok,
        "warm_verified": warm_all_ok,
        "detail": detail,
        "cold_s": cold,
        "warm_median_s": statistics.median(warm),
        "warm_s": warm,
        "peak_extra_MiB": ((peak - base) / 2**20) if (peak is not None and base is not None) else None,
        "cache_eviction_status": (
            "verified_evicted"
            if (eviction_attempted and resident_before == 0)
            else ("attempted_unverified" if eviction_attempted else "skipped_non_linux")
        ),
        "resident_before_cold_bytes": resident_before,
    }
    if workload == "load_all":
        record["dataframe_MiB"] = result["estimated_bytes"] / 2**20
    print(json.dumps(record))


def main(argv: list[str] | None = None) -> None:
    args_list = sys.argv[1:] if argv is None else argv
    if len(args_list) == 5 and args_list[0] == "--worker":
        worker(*args_list[1:])
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None, help="JSON output path (default: benchmarks/results/runs/<UTC>/santos16_workloads.json)")
    args = parser.parse_args(args_list)

    trials_pq = INTEGRATED / "trials.parquet"
    signals_pq = INTEGRATED / "signals.parquet"
    if not trials_pq.is_file() or not signals_pq.is_file():
        sys.exit(f"Missing integrated santos16 tables under {INTEGRATED}; run notebooks/santos16_integration.py first.")

    current_fp = {"trials.parquet": _sha256(trials_pq), "signals.parquet": _sha256(signals_pq)}
    stamp_path = BENCH / "inputs.json"
    if not stamp_path.is_file():
        sys.exit(f"Missing {stamp_path}; rebuild benchmark layouts with `uv run --group bench python benchmarks/build_layouts.py`.")
    stamp_data = json.loads(stamp_path.read_text(encoding="utf-8"))
    if stamp_data.get("status") != "ok" or stamp_data.get("input_sha256") != current_fp:
        sys.exit(
            f"Benchmark layouts under {BENCH} are stale or unverified relative to {INTEGRATED}. "
            "Rebuild them with `uv run --group bench python benchmarks/build_layouts.py`."
        )
    built_layouts = set(stamp_data.get("built_layouts") or [])
    output_digests = stamp_data.get("output_sha256") or {}
    active_matrix = {layout: engines for layout, engines in MATRIX.items() if layout in built_layouts}
    if not active_matrix:
        sys.exit(f"No built benchmark layouts recorded in {stamp_path}.")
    for lname in active_matrix:
        expected_paths = {p.resolve() for p in LAYOUT_FILES[lname]}
        digest_map = output_digests.get(lname)
        if not isinstance(digest_map, dict) or not digest_map:
            sys.exit(f"Layout {lname!r} is missing required output_sha256 entries in {stamp_path}.")
        stamped_paths = {
            (Path(fstr) if Path(fstr).is_absolute() else (REPO / fstr)).resolve(): exp_sha
            for fstr, exp_sha in digest_map.items()
        }
        if set(stamped_paths.keys()) != expected_paths:
            sys.exit(
                f"Layout {lname!r} artifact paths in {stamp_path} do not match current LAYOUT_FILES "
                f"(check $IHDS_DATASETS and rebuild layouts)."
            )
        for fp, exp_sha in stamped_paths.items():
            if not fp.is_file() or _sha256(fp) != exp_sha:
                sys.exit(f"Layout artifact {fp} for {lname!r} is missing or modified since build_layouts.py.")

    from ihds_balance.integration import environment

    utc_now = datetime.now(UTC)
    out_json = args.output or (RUNS_DIR / utc_now.strftime("%Y%m%dT%H%M%SZ") / "santos16_workloads.json")

    ref = build_reference()
    print("reference vs published COPvelo:", ref["published_check"])
    cells = [(layout, e, w) for layout, engines in active_matrix.items() for e, ws in engines.items() for w in ws]
    records = []
    with tempfile.TemporaryDirectory(prefix="ihds_bench_ref_") as tmp_ref:
        save_reference(ref, Path(tmp_ref))
        for i, (layout, engine, workload) in enumerate(cells, 1):
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", layout, engine, workload, tmp_ref],
                capture_output=True,
                text=True,
                timeout=1800,
            )
            if proc.returncode:
                err_lines = proc.stderr.strip().splitlines()
                rec = {"layout": layout, "reader": engine, "workload": workload, "verified": False, "error": err_lines[-1] if err_lines else f"exit {proc.returncode}"}
            else:
                rec = json.loads(proc.stdout.strip().splitlines()[-1])
            records.append(rec)
            mem_s = f"+{rec['peak_extra_MiB']:7.0f} MiB" if rec.get("peak_extra_MiB") is not None else "n/a"
            print(
                f"[{i:2d}/{len(cells)}] {layout:19s} {engine:7s} {workload:10s} "
                + (
                    f"cold {rec['cold_s']:7.3f}s warm {rec['warm_median_s']:7.3f}s {mem_s}  {'ok' if rec['verified'] else 'FAIL'} {rec['detail']}"
                    if "error" not in rec
                    else f"ERROR {rec['error']}"
                ),
                flush=True,
            )

    failures = [r for r in records if "error" in r or not r.get("verified", False)]
    if failures:
        sys.exit(
            f"Refusing to write {out_json}: {len(failures)} of {len(records)} measurements failed or were unverified. "
            "Run with `uv run --group bench python benchmarks/run_workloads.py`."
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "utc_timestamp": utc_now.isoformat(),
                "git_commit": _git_commit(),
                "input_sha256": current_fp,
                "environment": environment(("duckdb", "polars", "pyarrow", "pandas", "h5py")),
                "cpu_count": os.cpu_count(),
                "method": __doc__,
                "published_check": ref["published_check"],
                "records": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("wrote", out_json.relative_to(REPO) if out_json.is_relative_to(REPO) else out_json)


if __name__ == "__main__":
    main()
