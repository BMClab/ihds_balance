"""Shared pytest configuration for IHDS Balance.

When tests are executed from a source archive without a ``.git`` directory
(e.g., a GitHub/Zenodo source tarball), provide a deterministic synthetic
``_git_provenance`` fallback so synthetic release-validation tests remain
runnable without weakening strict validation inside real Git checkouts.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ihds_balance import integration as ihds

_REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _fallback_git_provenance_outside_git_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (_REPO / ".git").exists():
        monkeypatch.setattr(ihds, "_git_provenance", lambda _root: ("0" * 40, False))


@pytest.fixture
def santos16_reference() -> Path:
    root = Path(os.environ.get("IHDS_DATASETS") or _REPO / "datasets").expanduser()
    reference = root / "Santos16" / "data" / "BDSinfoCOP.txt"
    if not reference.is_file():
        if os.environ.get("IHDS_REQUIRE_ALL_RELEASES", "").lower() in {"1", "true", "yes"}:
            pytest.fail(f"Missing required Santos16 velocity reference: {reference}")
        pytest.skip(f"Santos16 velocity reference unavailable: {reference}")
    return reference
