# Historical Benchmark Results (2026-12-02, pre-snake_case)

These three JSON files record the original format/layout/workload/size-projection benchmark
measurements referenced in `docs/technical_choices.md`:

- `santos16_layouts.json`
- `santos16_workloads.json`
- `santos17_size_projection.json`

**Provenance note:** They were produced on **2026-12-02** before the repository-wide `snake_case`
column rename (when `santos16/trials.parquet` had 64 metadata columns instead of the current 66
and `two_tables` totaled `601,960,039 B` vs `601,957,721 B`). New runs of the benchmark scripts
write to git-ignored `benchmarks/results/runs/<UTC>/` (or an explicit `--output` path) with
`git_commit`, UTC timestamp, and input Parquet SHA-256 fingerprints, and refuse to overwrite
tracked files when any cell fails or is unverified.
