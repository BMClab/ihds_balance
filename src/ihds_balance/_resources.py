"""Locate packaged or live-checkout registry files (``catalog/*.json`` and ``references.bib``).

Resolves a single authoritative registry source per call (never silently mixing files from a
partial checkout with bundled wheel snapshots):
- When ``repo_root`` is explicitly provided, reads strictly from that checkout.
- When ``IHDS_REPO_ROOT`` is set, requires it to point to a valid repository checkout.
- Otherwise, if running inside a repository checkout, reads strictly from that checkout;
  if installed as a standalone wheel without a checkout, reads from ``ihds_balance._registry``.
"""

from __future__ import annotations

import importlib.resources as importlib_resources
import json
import os
from pathlib import Path
from typing import Any

from ihds_balance import integration as ihds

PACKAGED_REGISTRY_FILES: tuple[str, ...] = (
    "datasets.json",
    "zenodo_releases.json",
    "harmonization_map.json",
    "participant_overlap.json",
    "protocol_metadata.json",
    "references.bib",
)


def optional_repo_root(repo_root: Path | None = None) -> Path | None:
    """Return an explicit/env/discovered repository root, or ``None`` in standalone wheel installs."""
    if repo_root is not None:
        return Path(repo_root).expanduser().resolve()
    env_root = os.environ.get("IHDS_REPO_ROOT", "").strip()
    if env_root:
        cand = Path(env_root).expanduser().resolve()
        if not (cand / "catalog" / "datasets.json").is_file():
            raise FileNotFoundError(
                f"IHDS_REPO_ROOT={env_root!r} does not contain catalog/datasets.json"
            )
        return cand
    try:
        return ihds.repo_root()
    except FileNotFoundError:
        return None


def read_registry_text(name: str, *, repo_root: Path | None = None) -> str:
    """Read a registry file (``'datasets.json'`` .. ``'references.bib'``) from one authoritative source."""
    root = optional_repo_root(repo_root)
    if root is not None:
        rel = Path(name) if name == "references.bib" else (Path("catalog") / name)
        fpath = root / rel
        if not fpath.is_file():
            raise FileNotFoundError(f"Registry file missing in repository checkout: {fpath}")
        return fpath.read_text(encoding="utf-8")
    resource = importlib_resources.files("ihds_balance._registry").joinpath(name)
    if not resource.is_file():
        raise FileNotFoundError(f"Packaged registry resource missing: {name}")
    return resource.read_text(encoding="utf-8")


def read_registry_json(name: str, *, repo_root: Path | None = None) -> dict[str, Any]:
    """Parse a JSON registry file from checkout or packaged ``ihds_balance._registry``."""
    return json.loads(read_registry_text(name, repo_root=repo_root))
