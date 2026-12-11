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
from collections.abc import Collection, Mapping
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


PROTOCOL_METADATA_VOCAB_FIELDS: tuple[str, ...] = (
    "instruction_class",
    "instruction_evidence",
    "foot_placement_class",
    "stance_width_category",
    "foot_distance_landmark",
    "foot_angle_reference",
    "arms_position",
    "footwear",
    "protocol_scope",
)

PROTOCOL_METADATA_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "dataset",
        "stage",
        "protocol_scope",
        "instruction_class",
        "instruction_evidence",
        "instruction_summary",
        "arms_position",
        "visual_target",
        "foot_placement_class",
        "stance_width_category",
        "foot_heel_distance_cm",
        "foot_distance_landmark",
        "foot_angle_deg",
        "foot_angle_reference",
        "foot_placement_summary",
        "footwear",
        "condition_notes",
        "primary_source",
    }
)


def validate_protocol_metadata(
    doc: Mapping[str, Any],
    *,
    expected_dataset_ids: Collection[str] | None = None,
    harmonized_ids: Collection[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate ``protocol_metadata.json`` structure, vocabularies, types, and cross-field invariants.

    Returns a mapping ``{dataset_id: entry_dict}`` on success, or raises ``ValueError``.
    """
    if not isinstance(doc, Mapping):
        raise ValueError("protocol_metadata.json root must be a JSON object")
    if not isinstance(doc.get("schema_version"), str) or not doc["schema_version"].strip():
        raise ValueError("protocol_metadata.json missing non-empty 'schema_version'")
    vocabs = doc.get("controlled_vocabularies")
    if not isinstance(vocabs, Mapping):
        raise ValueError("protocol_metadata.json missing 'controlled_vocabularies' mapping")
    for field in PROTOCOL_METADATA_VOCAB_FIELDS:
        vals = vocabs.get(field)
        if not isinstance(vals, list) or not vals or not all(isinstance(v, str) and v for v in vals):
            raise ValueError(f"protocol_metadata.json invalid controlled vocabulary for '{field}'")
    datasets = doc.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("protocol_metadata.json missing non-empty 'datasets' list")

    by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []
    harm_set = set(harmonized_ids) if harmonized_ids is not None else None
    for idx, row in enumerate(datasets):
        if not isinstance(row, Mapping):
            raise ValueError(f"protocol_metadata.json datasets[{idx}] must be an object")
        missing = PROTOCOL_METADATA_REQUIRED_KEYS - set(row.keys())
        extra = set(row.keys()) - PROTOCOL_METADATA_REQUIRED_KEYS
        if missing or extra:
            raise ValueError(
                f"protocol_metadata.json datasets[{idx}] key mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
            )
        ds_id = row["dataset"]
        if not isinstance(ds_id, str) or not ds_id.strip():
            raise ValueError(f"protocol_metadata.json datasets[{idx}] has invalid 'dataset' id")
        if ds_id in by_id:
            raise ValueError(f"protocol_metadata.json contains duplicate dataset id '{ds_id}'")
        ordered_ids.append(ds_id)
        by_id[ds_id] = dict(row)

        stage = row["stage"]
        if stage not in ("harmonized", "integrated_only"):
            raise ValueError(f"protocol_metadata.json '{ds_id}' invalid stage={stage!r}")
        if harm_set is not None:
            expected_stage = "harmonized" if ds_id in harm_set else "integrated_only"
            if stage != expected_stage:
                raise ValueError(
                    f"protocol_metadata.json '{ds_id}' stage={stage!r} disagrees with harmonization_map ({expected_stage!r})"
                )

        for field in PROTOCOL_METADATA_VOCAB_FIELDS:
            val = row[field]
            if not isinstance(val, str) or val not in vocabs[field]:
                raise ValueError(f"protocol_metadata.json '{ds_id}' invalid {field}={val!r}")

        for text_field in ("instruction_summary", "visual_target", "foot_placement_summary", "primary_source"):
            val = row[text_field]
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"protocol_metadata.json '{ds_id}' missing non-empty '{text_field}'")
        cnotes = row["condition_notes"]
        if cnotes is not None and (not isinstance(cnotes, str) or not cnotes.strip()):
            raise ValueError(f"protocol_metadata.json '{ds_id}' invalid 'condition_notes'")

        for num_field in ("foot_heel_distance_cm", "foot_angle_deg"):
            val = row[num_field]
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"protocol_metadata.json '{ds_id}' {num_field} must be float/int or null, got {val!r}")
                if float(val) < 0.0:
                    raise ValueError(f"protocol_metadata.json '{ds_id}' {num_field} must be >= 0, got {val!r}")

        # Cross-field measurement landmark / reference invariants
        if row["foot_heel_distance_cm"] is not None and row["foot_distance_landmark"] != "heels":
            raise ValueError(
                f"protocol_metadata.json '{ds_id}' sets foot_heel_distance_cm={row['foot_heel_distance_cm']!r} "
                f"but foot_distance_landmark={row['foot_distance_landmark']!r} != 'heels'"
            )
        if row["foot_angle_deg"] is not None and row["foot_angle_reference"] != "between_feet":
            raise ValueError(
                f"protocol_metadata.json '{ds_id}' sets foot_angle_deg={row['foot_angle_deg']!r} "
                f"but foot_angle_reference={row['foot_angle_reference']!r} != 'between_feet'"
            )
        if row["foot_placement_class"] == "feet_together" and row["stance_width_category"] != "narrow":
            raise ValueError(f"protocol_metadata.json '{ds_id}' feet_together must have stance_width_category='narrow'")
        if row["foot_placement_class"] == "shoulder_width_approx" and row["stance_width_category"] != "shoulder_width":
            raise ValueError(
                f"protocol_metadata.json '{ds_id}' shoulder_width_approx must have stance_width_category='shoulder_width'"
            )
        if row["foot_placement_class"] == "self_selected" and row["stance_width_category"] != "self_selected":
            raise ValueError(
                f"protocol_metadata.json '{ds_id}' self_selected must have stance_width_category='self_selected'"
            )
        if row["foot_placement_class"] == "single_leg" and row["stance_width_category"] != "single_leg":
            raise ValueError(f"protocol_metadata.json '{ds_id}' single_leg must have stance_width_category='single_leg'")
        if row["foot_placement_class"] == "edition_dependent" and row["stance_width_category"] != "edition_dependent":
            raise ValueError(
                f"protocol_metadata.json '{ds_id}' edition_dependent must have stance_width_category='edition_dependent'"
            )
        if row["foot_placement_class"] == "unreported" and row["stance_width_category"] != "unreported":
            raise ValueError(
                f"protocol_metadata.json '{ds_id}' unreported foot_placement_class must have stance_width_category='unreported'"
            )

    if expected_dataset_ids is not None:
        exp_list = list(expected_dataset_ids)
        if set(ordered_ids) != set(exp_list):
            raise ValueError(
                f"protocol_metadata.json dataset mismatch: missing={sorted(set(exp_list) - set(ordered_ids))}, "
                f"extra={sorted(set(ordered_ids) - set(exp_list))}"
            )
    return by_id
