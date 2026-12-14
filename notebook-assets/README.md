# Notebook runtime assets

The PEP 723 headers in the example notebooks install the toolkit wheel in browser and hosted notebook environments. Each current header includes the wheel's SHA-256 in both the URL path and its integrity fragment. Keep these content-addressed copies available for readers of older notebooks.

## Updating the wheel

1. Build the current package and copy the wheel to its versioned compatibility path and its content-addressed path.

   ```sh
   uv build --wheel --out-dir dist/wheels
   wheel=$(uv run --no-sync python -c 'import tomllib; print("ihds_balance-" + tomllib.load(open("pyproject.toml", "rb"))["project"]["version"] + "-py3-none-any.whl")')
   digest=$(sha256sum "dist/wheels/$wheel" | cut -d' ' -f1)
   mkdir -p "notebook-assets/sha256/$digest"
   cp "dist/wheels/$wheel" "notebook-assets/$wheel"
   cp "dist/wheels/$wheel" "notebook-assets/sha256/$digest/$wheel"
   ```

2. Update the wheel requirement in each `examples/0*.py` header to `https://raw.githubusercontent.com/BMClab/ihds_balance/main/notebook-assets/sha256/<digest>/<wheel>#sha256=<digest>`.
3. Run `uv run pytest -q tests/test_packaging.py`. Ship the referenced file and headers together. Keep earlier versioned filenames used by the v0.2.0 and v0.3.0 tags.

The v0.2.0 compatibility wheel was rebuilt from the tag with the reviewer-name cleanup in comments and docstrings. Its publishing module and wheel RECORD are the only members whose bytes differ from the tagged wheel. The original release artifact remains available at its tag.
