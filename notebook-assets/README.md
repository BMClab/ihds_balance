# Notebook runtime assets

The example notebooks in `examples/` embed PEP 723 `# /// script` headers referencing this pure-Python wheel so that **Edit in browser** (GitHub Pages WASM), **Open in marimo.app**, and **Open in molab** can install `ihds_balance` (pulling `readdata[release]`, `polars`, `duckdb`, `pyarrow`, `numpy`, and `scipy` from Pyodide/PyPI) without requiring a PyPI release first.

## Updating the wheel

1. After modifying `src/ihds_balance/` or `pyproject.toml`, rebuild the wheel into `dist/wheels` and copy it into `notebook-assets/` (building directly into `notebook-assets/` would create a `.gitignore` file):

   ```sh
   uv build --wheel --out-dir dist/wheels
   rm -f notebook-assets/ihds_balance-*.whl
   cp dist/wheels/ihds_balance-*.whl notebook-assets/
   ```

2. If the package version changed, update the wheel filename in the `# /// script` headers of `examples/0*.py`.
3. Optional (recommended after cutting a public release commit): pin the URL in `examples/0*.py` from `.../main/notebook-assets/...` to `.../<full-commit-sha>/notebook-assets/...` (or switch to `"ihds-balance>=0.2.0"` once published on PyPI) so exported notebooks stay reproducible against an immutable artifact.
