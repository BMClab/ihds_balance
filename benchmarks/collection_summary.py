"""Generate the per-dataset integrated size and file-count table for docs/technical_choices.md.

Usage (standard library only):

    python3 benchmarks/collection_summary.py
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CATALOG = REPO / "catalog" / "datasets.json"
INTEGRATED = REPO / "data" / "integrated"


def render_table() -> str:
    cat = json.loads(CATALOG.read_text(encoding="utf-8"))
    included = [d for d in cat["datasets"] if d["status"] == "included"]
    lines = [
        "| Dataset | Parquet tables | Total rows | Size (MB, decimal) |",
        "|---|---:|---:|---:|",
    ]
    tot_tables = 0
    tot_rows = 0
    tot_bytes = 0
    for d in included:
        rdir = INTEGRATED / d["id"]
        meta_path = rdir / "metadata.json"
        if not meta_path.is_file():
            lines.append(f"| `{d['id']}` | — | — | not built locally |")
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pqs = sorted(rdir.glob("*.parquet"))
        n_tables = len(pqs)
        n_rows = sum(r["rows"] for r in meta["resources"].values())
        n_bytes = sum(p.stat().st_size for p in rdir.iterdir() if p.is_file())
        tot_tables += n_tables
        tot_rows += n_rows
        tot_bytes += n_bytes
        lines.append(f"| `{d['id']}` | {n_tables} | {n_rows:,} | {n_bytes / 1e6:,.2f} |")
    n_ds = len(included)
    lines.append(
        f"| **Total ({n_ds} datasets, {tot_tables + n_ds} files incl. manifests)** "
        f"| **{tot_tables}** | **{tot_rows:,}** | **{tot_bytes / 1e6:,.2f}** ({tot_bytes / 1e9:.2f} GB) |"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    print(render_table())
