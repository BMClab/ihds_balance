"""Render the benchmark results as Markdown tables (standard library only).

    python3 benchmarks/report.py [--dir PATH]

Defaults to benchmarks/results/historical/2026-12-02-pre-snake-case (the tracked Dec 2
measurements reported in docs/technical_choices.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DEFAULT_RESULTS = Path(__file__).resolve().parent / "results" / "historical" / "2026-12-02-pre-snake-case"

LAYOUT_NAMES = {
    "legacy_single": "Earlier single file (pandas + fastparquet)",
    "single": "Single denormalized Parquet",
    "two_tables": "Trials + signals Parquet (float64)",
    "two_tables_decimal": "Trials + signals Parquet (decimal)",
    "single_nested": "Single nested Parquet (one row per trial)",
    "duckdb_file": "Single DuckDB database (float64)",
    "duckdb_file_decimal": "Single DuckDB database (decimal)",
    "hdf5": "Trials Parquet + HDF5 arrays",
    "vortex_signals": "Trials Parquet + Vortex signals",
}
WORKLOADS = ["one_trial", "cohort", "features", "counts"]


def ms(seconds: float) -> str:
    return f"{seconds * 1000:,.0f}" if seconds >= 0.1 else f"{seconds * 1000:,.1f}"


def layouts_table(results_dir: Path = DEFAULT_RESULTS) -> str:
    data = json.loads((results_dir / "santos16_layouts.json").read_text())["layouts"]
    rows = ["| Layout | Files | MB | Same content |", "|---|---:|---:|---|"]
    for key, v in sorted(data.items(), key=lambda kv: kv[1].get("bytes", 0)):
        if "error" in v:
            rows.append(f"| {LAYOUT_NAMES[key]} | | | not measured: {v['error']} |")
            continue
        rows.append(f"| {LAYOUT_NAMES[key]} | {v['n_files']} | {v['bytes'] / 1e6:,.0f} | {'yes' if v['content_identical'] else 'NO'} |")
    return "\n".join(rows)


def workloads_tables(results_dir: Path = DEFAULT_RESULTS) -> str:
    data = json.loads((results_dir / "santos16_workloads.json").read_text())
    records = data["records"]
    out = []
    evict_statuses = {r.get("cache_eviction_status") for r in records if "cache_eviction_status" in r}
    if evict_statuses == {"verified_evicted"} or not evict_statuses:
        cold_title = "First query, files evicted from the page cache (ms)"
    elif "skipped_non_linux" in evict_statuses:
        cold_title = "First query (ms; cache eviction skipped on non-Linux platform)"
    else:
        cold_title = f"First query (ms; cache eviction status: {', '.join(sorted(str(s) for s in evict_statuses))})"
    for metric, title in (("cold_s", cold_title),
                          ("warm_median_s", "Repeated query, new reader, files cached (median of 3, ms)")):
        out.append(f"**{title}**\n")
        out.append("| Layout | Reader | One trial | Cohort | Features (all trials) | Counts |")
        out.append("|---|---|---:|---:|---:|---:|")
        keys = sorted({(r["layout"], r["reader"]) for r in records}, key=lambda k: (list(LAYOUT_NAMES).index(k[0]), k[1]))
        for layout, reader in keys:
            cells = []
            for w in WORKLOADS:
                r = next((r for r in records if (r["layout"], r["reader"], r["workload"]) == (layout, reader, w)), None)
                if r is None:
                    cells.append("—")
                elif "error" in r or not r["verified"]:
                    cells.append("failed")
                else:
                    cells.append(ms(r[metric]))
            out.append(f"| {LAYOUT_NAMES[layout]} | {reader} | " + " | ".join(cells) + " |")
        out.append("")
    out.append("**Peak extra memory (MiB) and in-memory size of a full load**\n")
    out.append("| Layout | Reader | One trial | Cohort | Features | Full load: time (s) / peak (MiB) / DataFrame (MiB) |")
    out.append("|---|---|---:|---:|---:|---|")
    keys = sorted({(r["layout"], r["reader"]) for r in records}, key=lambda k: (list(LAYOUT_NAMES).index(k[0]), k[1]))
    for layout, reader in keys:
        cells = []
        for w in ["one_trial", "cohort", "features"]:
            r = next((r for r in records if (r["layout"], r["reader"], r["workload"]) == (layout, reader, w)), None)
            cells.append("—" if r is None or "error" in r or r.get("peak_extra_MiB") is None else f"{r['peak_extra_MiB']:,.0f}")
        r = next((r for r in records if (r["layout"], r["reader"], r["workload"]) == (layout, reader, "load_all")), None)
        if r is None:
            full = "—"
        elif "error" in r or not r["verified"]:
            full = "failed"
        else:
            peak_s = "n/a" if r.get("peak_extra_MiB") is None else f"{r['peak_extra_MiB']:,.0f}"
            df_s = "n/a" if r.get("dataframe_MiB") is None else f"{r['dataframe_MiB']:,.0f}"
            full = f"{r['cold_s']:.1f} / {peak_s} / {df_s}"
        out.append(f"| {LAYOUT_NAMES[layout]} | {reader} | " + " | ".join(cells) + f" | {full} |")
    failures = [r for r in records if "error" in r or not r["verified"]]
    out.append(f"\n{len(records) - len(failures)} of {len(records)} measurements returned the verified answer.")
    for r in failures:
        out.append(f"- {r['layout']} / {r['reader']} / {r['workload']}: {r.get('error') or r.get('detail')}")
    env = data["environment"]
    out.append(f"\nEnvironment: {', '.join(f'{k} {v}' for k, v in env.items())}, {data['cpu_count']} logical CPUs.")
    return "\n".join(out)


def projection_table(results_dir: Path = DEFAULT_RESULTS) -> str:
    path = results_dir / "santos17_size_projection.json"
    if not path.exists():
        return "(projection not run)"
    data = json.loads(path.read_text())
    names = {"parquet_float64_zstd": "Parquet float64", "parquet_decimal_zstd_v2": "Parquet decimal",
             "duckdb_float64": "DuckDB float64", "duckdb_decimal": "DuckDB decimal"}
    rows = ["| File kind | Columns | Text (GB) | " + " | ".join(names.values()) + " |", "|---|---:|---:|" + "---:|" * len(names)]
    for kind, v in data["kinds"].items():
        rows.append(f"| {kind} | {v['columns']} | {v['text_bytes_all'] / 1e9:.2f} | "
                    + " | ".join(f"{v['projected_bytes_all'][k] / 1e9:.2f}" for k in names) + " |")
    rows.append(f"| **Santos17 total** | | **{data['text_total_bytes'] / 1e9:.2f}** | "
                + " | ".join(f"**{data['projected_total_bytes'][k] / 1e9:.2f}**" for k in names) + " |")
    return "\n".join(rows) + f"\n\nProjected from {len(data['sample_trials'])} of {data['n_trials']} trials (GB = 10^9 bytes)."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=DEFAULT_RESULTS, help="Directory containing benchmark JSONs")
    args = parser.parse_args()
    print("## Layouts\n")
    print(layouts_table(args.dir))
    print("\n## Workloads\n")
    print(workloads_tables(args.dir))
    print("\n## Santos17 projection\n")
    print(projection_table(args.dir))
