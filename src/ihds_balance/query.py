"""Cohort selection, integrated covariate joins, pooling/LODO CV splitters, and BibTeX attribution.

Designed around the published IHDS Balance Harmonized schema (``subjects.parquet``,
``records.parquet``, ``features.parquet``) with transparent missingness reporting,
honest health-status categories, canonical participant-identity propagation across
aggregation & CV splits, and provenance-accurate "Cite Both" BibTeX export.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from ihds_balance import _resources
from ihds_balance import data as ihds_data
from ihds_balance import features as feat

SURFACE_VOCABULARY: frozenset[str] = frozenset(
    {"rigid", "foam", "wobble_board", "mobile_platform", "rotational_platform", "unknown"}
)

DEFAULT_AGE_BINS: dict[str, tuple[float | None, float | None]] = {
    "young": (None, 40.0),
    "middle": (40.0, 60.0),
    "older": (60.0, None),
}

CONDITION_ALIASES: dict[str, set[str]] = {
    "healthy": {"healthy"},
    "community": {"community_adult", "elderly_nonfaller"},
    "community_adult": {"community_adult"},
    "pd": {"parkinsons", "parkinsonian_syndrome"},
    "parkinsons": {"parkinsons"},
    "parkinsonian_syndrome": {"parkinsonian_syndrome"},
    "faller": {"elderly_faller"},
    "elderly_faller": {"elderly_faller"},
    "nonfaller": {"elderly_nonfaller"},
    "elderly_nonfaller": {"elderly_nonfaller"},
    "disability": {"community_adult_with_disability"},
    "community_adult_with_disability": {"community_adult_with_disability"},
    "conflict": {"elderly_faller_label_conflict"},
    "elderly_faller_label_conflict": {"elderly_faller_label_conflict"},
}

METHOD_BIBTEX: dict[str, str] = {
    "prieto96": """@article{prieto1996measures,
  author = {Prieto, T. E. and Myklebust, J. B. and Hoffmann, R. G. and Lovett, E. G. and Myklebust, B. M.},
  title = {Measures of postural steadiness: differences between healthy young and elderly adults},
  journal = {IEEE Transactions on Biomedical Engineering},
  year = {1996},
  volume = {43},
  number = {9},
  pages = {956--966},
  doi = {10.1109/10.532130}
}""",
    "duarte10": """@article{duarte2010revision,
  author = {Duarte, Marcos and Freitas, Sandra M. S. F.},
  title = {Revision of posturography based on force plate for balance evaluation},
  journal = {Revista Brasileira de Fisioterapia},
  year = {2010},
  volume = {14},
  number = {3},
  pages = {183--192},
  doi = {10.1590/S1413-35552010000300003}
}""",
    "collins93": """@article{collins1993open,
  author = {Collins, J. J. and De Luca, C. J.},
  title = {Open-loop and closed-loop control of posture: a random-walk analysis of center-of-pressure trajectories},
  journal = {Experimental Brain Research},
  year = {1993},
  volume = {95},
  number = {2},
  pages = {308--318},
  doi = {10.1007/BF00229788}
}""",
    "baratto02": """@article{baratto2002new,
  author = {Baratto, L. and Morasso, P. G. and Re, C. and Spada, G.},
  title = {A new look at posturographic analysis in the clinical context: sway-density versus other parameterization techniques},
  journal = {Motor Control},
  year = {2002},
  volume = {6},
  number = {3},
  pages = {246--270},
  doi = {10.1123/mcj.6.3.246}
}""",
    "quijoux21": """@article{quijoux2021review,
  author = {Quijoux, Flavien and Nicola{\\"i}, Alice and Chairi, Ikram and Bargiotas, Ioannis and Ricard, Damien and Yelnik, Alain and Oudre, Laurent and Bertin-Hugault, Fran{\\c{c}}ois and Vidal, Pierre-Paul and Vayatis, Nicolas and Buffat, St{\\'e}phane and Audiffren, Julien},
  title = {A review of center of pressure ({COP}) variables to quantify standing balance in elderly people: Algorithms and open-access code},
  journal = {Physiological Reports},
  year = {2021},
  volume = {9},
  number = {22},
  pages = {e15067},
  doi = {10.14814/phy2.15067}
}""",
    "yamamoto15": """@article{yamamoto2015universal,
  author = {Yamamoto, Tomohisa and Smith, Charles E. and Suzuki, Yasuyuki and Kiyono, Ken and Tanahashi, Takao and Sakoda, Saburo and Morasso, Pietro and Nomura, Taishin},
  title = {Universal and individual characteristics of postural sway during quiet standing in healthy young adults},
  journal = {Physiological Reports},
  year = {2015},
  volume = {3},
  number = {3},
  pages = {e12329},
  doi = {10.14814/phy2.12329}
}""",
    "julienne24": """@article{julienne2024normative,
  author = {Julienne, Angela and Verbecque, Evi and Besnard, St{\\'e}phane},
  title = {Normative data for instrumented posturography: a systematic review and meta-analysis},
  journal = {Frontiers in Human Neuroscience},
  year = {2024},
  volume = {18},
  pages = {1498107},
  doi = {10.3389/fnhum.2024.1498107}
}""",
    "nikolakopoulou20": """@article{nikolakopoulou2020cinema,
  author = {Nikolakopoulou, Adriani and Higgins, Julian P. T. and Papakonstantinou, Theodoros and Chaimani, Anna and Del Giovane, Cinzia and Egger, Matthias and Salanti, Georgia},
  title = {{CINeMA}: An approach for assessing confidence in the results of a network meta-analysis},
  journal = {PLOS Medicine},
  year = {2020},
  volume = {17},
  number = {4},
  pages = {e1003082},
  doi = {10.1371/journal.pmed.1003082}
}""",
}

_CONFIRMED_OVERLAP_PAIR = ("audiffren16", "bargiotas21")
_SEX_ALIASES: dict[str, str] = {
    "f": "F",
    "female": "F",
    "m": "M",
    "male": "M",
}
_OVERLAP_REGISTRY_CACHE: (
    tuple[
        list[tuple[str, str]],
        dict[tuple[str, str], str],
        dict[tuple[str, str], str],
        dict[tuple[str, str], tuple[str, str]],
    ]
    | None
) = None

# Frozen v1.0.0 harmonized Parquet labeled cherian26 as clinical_group="healthy", although
# health screening was undocumented in the source paper/dataset (fixed to "unknown" in
# harmonization.py for successor builds). Derived health_status corrects this on v1.0.0
# while preserving the archived clinical_group column verbatim.
_UNSCREENED_ARCHIVE_HEALTHY_DATASETS: frozenset[str] = frozenset({"cherian26"})


def _id_variants(ds: str, raw_id: str) -> tuple[str, str, str]:
    """Return raw, colon-namespaced, and release double-underscore-namespaced ID forms."""
    return (raw_id, f"{ds}:{raw_id}", f"{ds}__{raw_id}")


def _load_overlap_lookup() -> tuple[
    list[tuple[str, str]],
    dict[tuple[str, str], str],
    dict[tuple[str, str], str],
    dict[tuple[str, str], tuple[str, str]],
]:
    """Return ``(pairs, subject_lookup, trial_lookup, dup_trial_to_canon)`` from participant_overlap.json."""
    global _OVERLAP_REGISTRY_CACHE
    if _OVERLAP_REGISTRY_CACHE is not None:
        return _OVERLAP_REGISTRY_CACHE
    doc = _resources.read_registry_json("participant_overlap.json")
    pairs: list[tuple[str, str]] = []
    subj_map: dict[tuple[str, str], str] = {}
    trial_map: dict[tuple[str, str], str] = {}
    dup_trial_to_canon: dict[tuple[str, str], tuple[str, str]] = {}
    for entry in doc.get("confirmed_overlaps") or []:
        ds_list = [str(d) for d in (entry.get("datasets") or [])]
        if len(ds_list) != 2:
            continue
        ds_a, ds_b = ds_list[0], ds_list[1]
        canon_ds = str(entry.get("canonical_dataset") or ds_b)
        dup_ds = ds_a if canon_ds == ds_b else ds_b
        pair_id = str(entry.get("pair_id") or f"{ds_a}_{ds_b}")
        pairs.append((ds_a, ds_b))
        for idx, sp in enumerate(entry.get("subject_pairs") or [], start=1):
            canon = f"{pair_id}:{idx:03d}"
            sa = str(sp[f"{ds_a}_subject"])
            sb = str(sp[f"{ds_b}_subject"])
            for v in _id_variants(ds_a, sa):
                subj_map[(ds_a, v)] = canon
            for v in _id_variants(ds_b, sb):
                subj_map[(ds_b, v)] = canon
            for tr in sp.get("trials") or []:
                ta = str(tr[f"{ds_a}_trial"])
                tb = str(tr[f"{ds_b}_trial"])
                for v in _id_variants(ds_a, ta):
                    trial_map[(ds_a, v)] = canon
                for v in _id_variants(ds_b, tb):
                    trial_map[(ds_b, v)] = canon
                t_dup = ta if dup_ds == ds_a else tb
                t_can = tb if canon_ds == ds_b else ta
                for v in _id_variants(dup_ds, t_dup):
                    dup_trial_to_canon[(dup_ds, v)] = (canon_ds, t_can)
    _OVERLAP_REGISTRY_CACHE = (pairs, subj_map, trial_map, dup_trial_to_canon)
    return _OVERLAP_REGISTRY_CACHE


def _normalize_sex_filter(sex: str | Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in _as_list(sex):
        key = raw.strip().lower()
        if key not in _SEX_ALIASES:
            raise ValueError(
                f"Unknown sex value {raw!r}; expected one of 'F', 'M', 'female', 'male' (case-insensitive)."
            )
        norm = _SEX_ALIASES[key]
        if norm not in out:
            out.append(norm)
    return out


@dataclass(frozen=True)
class CohortSelection:
    """Result of ``select_cohort`` containing the filtered DataFrame and transparent coverage diagnostics."""

    df: pl.DataFrame
    coverage: dict[str, Any]
    source_info: ihds_data.ReleaseInfo | None = None


@dataclass(frozen=True)
class LODOFold:
    """One Leave-One-Dataset-Out split with confirmed overlap-group purging diagnostics."""

    test_dataset: str
    train_indices: np.ndarray
    test_indices: np.ndarray
    n_purged_overlap: int
    single_class_test: bool | None
    test_classes: list[Any] | None


def _as_list(val: str | Sequence[str]) -> list[str]:
    if isinstance(val, str):
        return [val]
    return [str(x) for x in val]


def canonical_person_key_expr(columns: Sequence[str] | set[str], *, alias: str = "person_key") -> pl.Expr:
    """Canonical participant key: ``coalesce(overlap_group_id, person_key, subject_id)``."""
    cols = set(columns)
    parts: list[pl.Expr] = []
    if "overlap_group_id" in cols:
        parts.append(pl.col("overlap_group_id").cast(pl.Utf8))
    if "person_key" in cols:
        parts.append(pl.col("person_key").cast(pl.Utf8))
    if "subject_id" in cols:
        parts.append(pl.col("subject_id").cast(pl.Utf8))
    if not parts:
        raise ValueError("DataFrame requires at least one of 'overlap_group_id', 'person_key', or 'subject_id'.")
    if len(parts) == 1:
        return parts[0].alias(alias)
    return pl.coalesce(parts).alias(alias)


def _require_overlap_resolution(df: pl.DataFrame, caller: str) -> None:
    """Guard against silent participant leakage when overlapping datasets lack valid overlap_group_id/person_key."""
    if "dataset" not in df.columns or df.height == 0:
        return
    present = {str(x) for x in df.select("dataset").drop_nulls().unique().to_series().to_list()}
    pairs, subj_lookup, trial_lookup, _ = _load_overlap_lookup()
    active_pairs = [(a, b) for a, b in pairs if a in present and b in present]
    if not active_pairs:
        return

    cols = set(df.columns)
    has_ov_col = "overlap_group_id" in cols
    has_pk_col = "person_key" in cols
    if not (has_ov_col or has_pk_col):
        pair_str = ", ".join(f"({a!r}, {b!r})" for a, b in active_pairs)
        raise ValueError(
            f"{caller} received confirmed overlapping dataset pair(s) {pair_str} without 'overlap_group_id' "
            "or 'person_key' (for example, raw features.parquet). Enrich with records.parquet or use "
            "select_cohort() first so confirmed cross-dataset participants cannot leak across splits."
        )

    # TK-02 / Audit #2: Validate overlap key completeness & consistency against participant_overlap.json
    # using raw, colon, and release double-underscore identifiers (including person_key aliases of subject_id).
    check_cols = [
        c
        for c in ("dataset", "subject_id", "source_subject_id", "record_id", "source_trial_id", "overlap_group_id", "person_key")
        if c in cols
    ]
    sub = df.select([*check_cols, canonical_person_key_expr(df.columns, alias="_eff_key")])
    pair_to_keys: dict[str, set[str]] = {}
    key_to_pairs: dict[str, set[str]] = {}
    null_known_rows = 0
    matched_known_rows = 0

    for row in sub.iter_rows(named=True):
        ds = row.get("dataset")
        if ds is None:
            continue
        ds_s = str(ds)
        canon: str | None = None
        for sc in ("subject_id", "source_subject_id", "person_key"):
            sv = row.get(sc)
            if sv is not None and (ds_s, str(sv)) in subj_lookup:
                canon = subj_lookup[(ds_s, str(sv))]
                break
        if canon is None:
            for tc in ("record_id", "source_trial_id"):
                tv = row.get(tc)
                if tv is not None and (ds_s, str(tv)) in trial_lookup:
                    canon = trial_lookup[(ds_s, str(tv))]
                    break
        if canon is None:
            continue

        matched_known_rows += 1
        ov_val = row.get("overlap_group_id") if has_ov_col else None
        pk_val = row.get("person_key") if has_pk_col else None
        eff_val = row.get("_eff_key")
        subj_val = row.get("subject_id")

        if eff_val is None or (has_ov_col and ov_val is None and (not has_pk_col or pk_val is None or pk_val == subj_val)):
            null_known_rows += 1
            continue
        eff_s = str(eff_val)
        # A known overlapping participant whose effective key is still a dataset-local subject ID cannot match its twin
        if (subj_val is not None and eff_s == str(subj_val)) or (ds_s, eff_s) in subj_lookup:
            null_known_rows += 1
            continue
        pair_to_keys.setdefault(canon, set()).add(eff_s)
        key_to_pairs.setdefault(eff_s, set()).add(canon)

    if null_known_rows > 0:
        raise ValueError(
            f"{caller} found {null_known_rows} row(s) of confirmed overlapping participant(s) with missing/null "
            "'overlap_group_id'/'person_key' (or unmerged dataset-local key). Re-enrich from authoritative records.parquet or subjects.parquet."
        )
    split_pairs = {p: sorted(ks) for p, ks in pair_to_keys.items() if len(ks) > 1}
    if split_pairs:
        raise ValueError(
            f"{caller} detected inconsistent/stale overlap keys for confirmed overlapping participant(s): "
            f"{dict(list(split_pairs.items())[:3])}. Each confirmed overlapping pair must share one canonical key."
        )
    merged_keys = {k: sorted(ps) for k, ps in key_to_pairs.items() if len(ps) > 1}
    if merged_keys:
        raise ValueError(
            f"{caller} detected distinct confirmed overlapping participants colliding on the same key: "
            f"{dict(list(merged_keys.items())[:3])}."
        )

    # Also guard null person_key when overlap_group_id is absent and no identifying columns matched
    if matched_known_rows == 0 and has_pk_col:
        if int(sub.select(pl.col("person_key").is_null().sum()).item()) > 0:
            raise ValueError(
                f"{caller} received null 'person_key' values while confirmed overlapping datasets are present."
            )


def _axial_mean_deg_expr(col: str) -> pl.Expr:
    """Vectorized Polars aggregation expression for signed axial angles in ``(-90, 90]`` deg."""
    finite = pl.col(col).cast(pl.Float64).filter(pl.col(col).is_finite())
    rad2 = finite * (math.pi / 90.0)
    s = rad2.sin().mean()
    c = rad2.cos().mean()
    r = (s * s + c * c).sqrt()
    ang = pl.arctan2(s, c) * (90.0 / math.pi)
    wrapped = (
        pl.when(ang <= -90.0)
        .then(ang + 180.0)
        .when(ang > 90.0)
        .then(ang - 180.0)
        .otherwise(ang)
    )
    return pl.when(r.is_not_null() & (r >= 1e-9)).then(wrapped).otherwise(pl.lit(None, dtype=pl.Float64)).alias(col)


def add_age_group(
    df: pl.DataFrame,
    *,
    age_bins: Mapping[str, tuple[float | None, float | None]] = DEFAULT_AGE_BINS,
    age_col: str = "age_years",
    out_col: str = "age_group",
) -> pl.DataFrame:
    """Derive categorical ``age_group`` from finite ``age_years`` using half-open ``[low, high)`` bins."""
    if age_col not in df.columns:
        raise ValueError(f"Column {age_col!r} not found in DataFrame (join subjects first).")
    col = pl.col(age_col)
    valid = col.is_not_null() & col.is_finite()
    expr: pl.Expr | None = None
    for label, (lo, hi) in age_bins.items():
        cond = valid
        if lo is not None:
            cond = cond & (col >= float(lo))
        if hi is not None:
            cond = cond & (col < float(hi))
        if expr is None:
            expr = pl.when(cond).then(pl.lit(label))
        else:
            expr = expr.when(cond).then(pl.lit(label))
    if expr is None:
        return df.with_columns(pl.lit(None, dtype=pl.Utf8).alias(out_col))
    return df.with_columns(expr.otherwise(pl.lit(None, dtype=pl.Utf8)).alias(out_col))


def add_health_status(
    df: pl.DataFrame,
    *,
    healthy_includes_community: bool = False,
    group_col: str = "clinical_group",
    out_col: str = "health_status",
) -> pl.DataFrame:
    """Map ``clinical_group`` onto explicit health categories without misclassifying community adults."""
    if group_col not in df.columns:
        raise ValueError(f"Column {group_col!r} not found in DataFrame.")
    g = pl.col(group_col)
    healthy_set = {"healthy", "community_adult", "elderly_nonfaller"} if healthy_includes_community else {"healthy"}
    clinical_set = {"parkinsons", "parkinsonian_syndrome", "elderly_faller", "community_adult_with_disability"}
    community_set = set() if healthy_includes_community else {"community_adult", "elderly_nonfaller"}

    # Audit #3: On frozen harmonized v1.0.0, cherian26 carried archived clinical_group="healthy"
    # despite undocumented health screening. Preserve clinical_group verbatim while mapping
    # its derived health_status to "unknown".
    is_unscreened_archive = (
        pl.col("dataset").is_in(sorted(_UNSCREENED_ARCHIVE_HEALTHY_DATASETS)) & (g == "healthy")
        if "dataset" in df.columns
        else pl.lit(False)
    )
    expr = pl.when(is_unscreened_archive).then(pl.lit("unknown")).when(g.is_in(sorted(healthy_set))).then(pl.lit("healthy"))
    if community_set:
        expr = expr.when(g.is_in(sorted(community_set))).then(pl.lit("community"))
    expr = (
        expr.when(g.is_in(sorted(clinical_set)))
        .then(pl.lit("clinical"))
        .when(g == "elderly_faller_label_conflict")
        .then(pl.lit("conflict"))
        .otherwise(pl.lit("unknown"))
        .alias(out_col)
    )
    return df.with_columns(expr)


def _prepare_query_frame(
    data_or_df: ihds_data.HarmonizedDataset | pl.DataFrame,
    *,
    subjects: pl.DataFrame | None = None,
    records: pl.DataFrame | None = None,
    base_table: Literal["records", "features"] = "features",
) -> pl.DataFrame:
    if isinstance(data_or_df, ihds_data.HarmonizedDataset):
        df = data_or_df.features if base_table == "features" else data_or_df.records
        rec_df = data_or_df.records
        sub_df = data_or_df.subjects
    else:
        df = data_or_df
        rec_df = records
        sub_df = subjects

    if rec_df is not None and "record_id" in df.columns and "record_id" in rec_df.columns:
        if "overlap_group_id" in df.columns and "overlap_group_id" in rec_df.columns:
            chk = df.select(["record_id", pl.col("overlap_group_id").cast(pl.Utf8).alias("_df_ov")]).join(
                rec_df.select(["record_id", pl.col("overlap_group_id").cast(pl.Utf8).alias("_auth_ov")]),
                on="record_id",
                how="inner",
                validate="m:1",
            )
            bad = chk.filter(
                (pl.col("_df_ov").is_null() != pl.col("_auth_ov").is_null())
                | (pl.col("_df_ov").is_not_null() & (pl.col("_df_ov") != pl.col("_auth_ov")))
            )
            if bad.height > 0:
                raise ValueError(
                    f"Input DataFrame has {bad.height} row(s) whose 'overlap_group_id' is stale or inconsistent "
                    "with the authoritative records table. Drop the stale column before enriching or re-select from records."
                )
        add_cols = [c for c in rec_df.columns if c not in df.columns]
        if add_cols:
            df = df.join(rec_df.select(["record_id", *add_cols]), on="record_id", how="left", validate="m:1")
    if sub_df is not None and "subject_id" in df.columns and "subject_id" in sub_df.columns:
        if "overlap_group_id" in df.columns and "overlap_group_id" in sub_df.columns:
            chk_s = df.select(["subject_id", pl.col("overlap_group_id").cast(pl.Utf8).alias("_df_ov")]).join(
                sub_df.select(["subject_id", pl.col("overlap_group_id").cast(pl.Utf8).alias("_auth_ov")]),
                on="subject_id",
                how="inner",
                validate="m:1",
            )
            bad_s = chk_s.filter(
                (pl.col("_df_ov").is_null() != pl.col("_auth_ov").is_null())
                | (pl.col("_df_ov").is_not_null() & (pl.col("_df_ov") != pl.col("_auth_ov")))
            )
            if bad_s.height > 0:
                raise ValueError(
                    f"Input DataFrame has {bad_s.height} row(s) whose 'overlap_group_id' is stale or inconsistent "
                    "with the authoritative subjects table."
                )
        add_cols = [c for c in sub_df.columns if c not in df.columns]
        if add_cols:
            df = df.join(sub_df.select(["subject_id", *add_cols]), on="subject_id", how="left", validate="m:1")
    return df


def _is_missing_expr(df: pl.DataFrame, col: str) -> pl.Expr:
    dt = df.schema[col]
    if dt in (pl.Float32, pl.Float64):
        return pl.col(col).is_null() | pl.col(col).is_nan() | (~pl.col(col).is_finite())
    return pl.col(col).is_null()


def _apply_nullable_filter(
    df: pl.DataFrame,
    col: str,
    predicate: pl.Expr,
    *,
    missing: Literal["exclude", "include", "raise"],
) -> pl.DataFrame:
    miss_expr = _is_missing_expr(df, col)
    n_miss = int(df.select(miss_expr.sum()).item())
    if missing == "raise" and n_miss > 0:
        raise ValueError(f"Column {col!r} has {n_miss} missing/non-finite rows and missing='raise' was specified.")
    if missing == "include":
        return df.filter(miss_expr | predicate)
    return df.filter((~miss_expr) & predicate)


def select_cohort(
    data_or_df: ihds_data.HarmonizedDataset | pl.DataFrame,
    *,
    subjects: pl.DataFrame | None = None,
    records: pl.DataFrame | None = None,
    base_table: Literal["records", "features"] = "features",
    datasets: str | Sequence[str] | None = None,
    age_range: tuple[float | None, float | None] | None = None,
    age_group: str | Sequence[str] | None = None,
    age_bins: Mapping[str, tuple[float | None, float | None]] = DEFAULT_AGE_BINS,
    sex: str | Sequence[str] | None = None,
    health_status: str | Sequence[str] | None = None,
    healthy_includes_community: bool = False,
    conditions: str | Sequence[str] | None = None,
    baseline_only: bool = False,
    vision: str | Sequence[str] | None = None,
    surface: str | Sequence[str] | None = None,
    modalities: Sequence[Literal["cop", "cop_2d", "com", "grf", "grf_3d"]] | None = None,
    modalities_mode: Literal["all", "any"] = "all",
    min_duration_s: float | None = None,
    max_duration_s: float | None = None,
    deduplicate_overlaps: Literal["pool_include", "within_selection", "none"] = "pool_include",
    missing: Literal["exclude", "include", "raise"] = "exclude",
) -> CohortSelection:
    """Filter harmonized records/features with explicit missingness handling and coverage diagnostics.

    ``baseline_only=True`` keeps only each dataset's single-task eyes-open, rigid-surface quiet-standing
    baseline condition (:data:`EO_RIGID_BASELINE_CONDITIONS`), dropping secondary-task, post-fatigue,
    post-perturbation, and visual-search recordings that share the same ``vision``/``surface`` labels.
    """
    if deduplicate_overlaps not in ("pool_include", "within_selection", "none"):
        raise ValueError(f"Unknown deduplicate_overlaps {deduplicate_overlaps!r}")
    if missing not in ("exclude", "include", "raise"):
        raise ValueError(f"Unknown missing policy {missing!r}")

    df = _prepare_query_frame(data_or_df, subjects=subjects, records=records, base_table=base_table)
    n_input = df.height
    n_missing_age_in = int(df.select(_is_missing_expr(df, "age_years").sum()).item()) if "age_years" in df.columns else None
    n_missing_sex_in = int(df.select(pl.col("sex").is_null().sum()).item()) if "sex" in df.columns else None

    if "age_years" in df.columns:
        # A-9: Recompute age_group from age_years (like health_status) so custom age_bins never reuse stale labels
        df = add_age_group(df, age_bins=age_bins)
    if "clinical_group" in df.columns:
        df = add_health_status(df, healthy_includes_community=healthy_includes_community)

    def _warn_unknown_values(param: str, requested: list[str], known: set[str]) -> None:
        bad = [v for v in requested if v not in known]
        if bad:
            warnings.warn(
                f"select_cohort({param}=...) received unrecognized value(s) {bad}; expected values in {sorted(known)}.",
                UserWarning,
                stacklevel=3,
            )

    if datasets is not None:
        ds_req = _as_list(datasets)
        if "dataset" in df.columns:
            known_ds = {str(x) for x in df.select("dataset").drop_nulls().unique().to_series().to_list()}
            _warn_unknown_values("datasets", ds_req, known_ds)
        df = df.filter(pl.col("dataset").is_in(ds_req))

    if age_range is not None:
        # Closed interval [lo, hi] (A-5); both endpoints inclusive.
        if "age_years" not in df.columns:
            raise ValueError("age_range filter requires 'age_years' (pass HarmonizedDataset or subjects=...).")
        lo, hi = age_range
        pred = pl.lit(True)
        if lo is not None:
            pred = pred & (pl.col("age_years") >= float(lo))
        if hi is not None:
            pred = pred & (pl.col("age_years") <= float(hi))
        df = _apply_nullable_filter(df, "age_years", pred, missing=missing)

    if age_group is not None:
        if "age_group" not in df.columns:
            raise ValueError("age_group filter requires 'age_years' (pass HarmonizedDataset or subjects=...).")
        ag_req = _as_list(age_group)
        known_bins = set((age_bins or DEFAULT_AGE_BINS).keys())
        _warn_unknown_values("age_group", ag_req, known_bins)
        # A-3: Evaluate missingness from age_years (not age_group) so known ages outside custom
        # age_bins are never misclassified as missing under missing='include' or 'raise'.
        ag_pred = pl.col("age_group").is_in(ag_req).fill_null(False)
        if "age_years" in df.columns:
            df = _apply_nullable_filter(df, "age_years", ag_pred, missing=missing)
        else:
            df = _apply_nullable_filter(df, "age_group", ag_pred, missing=missing)

    if sex is not None:
        if "sex" not in df.columns:
            raise ValueError("sex filter requires 'sex' (pass HarmonizedDataset or subjects=...).")
        sex_vals = _normalize_sex_filter(sex)
        df = _apply_nullable_filter(df, "sex", pl.col("sex").str.to_uppercase().is_in(sex_vals), missing=missing)

    if health_status is not None:
        if "health_status" not in df.columns:
            raise ValueError("health_status filter requires 'clinical_group'.")
        hs_vals = [h.lower() for h in _as_list(health_status)]
        _warn_unknown_values("health_status", hs_vals, {"healthy", "community", "clinical", "conflict", "unknown"})
        df = _apply_nullable_filter(df, "health_status", pl.col("health_status").is_in(hs_vals), missing=missing)

    if baseline_only:
        if "condition_raw" not in df.columns or "dataset" not in df.columns:
            raise ValueError("baseline_only requires 'dataset' and 'condition_raw'.")
        base_pred = pl.lit(False)
        for ds_name, ds_conds in EO_RIGID_BASELINE_CONDITIONS.items():
            base_pred = base_pred | ((pl.col("dataset") == ds_name) & pl.col("condition_raw").is_in(sorted(ds_conds)))
        df = df.filter(base_pred)

    if conditions is not None:
        if "clinical_group" not in df.columns:
            raise ValueError("conditions filter requires 'clinical_group'.")
        cond_req = _as_list(conditions)
        known_conds = set(CONDITION_ALIASES.keys()) | {
            str(x) for x in df.select("clinical_group").drop_nulls().unique().to_series().to_list()
        }
        _warn_unknown_values("conditions", [c.strip().lower() for c in cond_req], {k.lower() for k in known_conds})
        expanded: set[str] = set()
        for c in cond_req:
            key = c.strip().lower()
            expanded.update(CONDITION_ALIASES.get(key, {c}))
        cond_pred = pl.col("clinical_group").is_in(sorted(expanded))
        # A-8: Align conditions='healthy' with health_status='healthy' (cherian26 is unscreened)
        if "healthy" in expanded and "dataset" in df.columns and not any(c.strip().lower() == "cherian26" for c in cond_req):
            cond_pred = cond_pred & ~((pl.col("dataset") == "cherian26") & (pl.col("clinical_group") == "healthy"))
        df = _apply_nullable_filter(df, "clinical_group", cond_pred, missing=missing)

    if vision is not None:
        vis_vals = _as_list(vision)
        _warn_unknown_values("vision", vis_vals, {"open", "closed", "vr_moving", "vr", "other", "unknown"})
        df = _apply_nullable_filter(df, "vision", pl.col("vision").is_in(vis_vals), missing=missing)

    if surface is not None:
        surf_vals = _as_list(surface)
        _warn_unknown_values("surface", surf_vals, set(SURFACE_VOCABULARY))
        df = _apply_nullable_filter(df, "surface", pl.col("surface").is_in(surf_vals), missing=missing)

    if modalities is not None:
        mod_cols = [f"has_{m}" for m in modalities]
        missing_cols = [c for c in mod_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Modality filter requires columns {missing_cols} from records.parquet "
                "(pass HarmonizedDataset or records=...)."
            )
        if modalities_mode == "all":
            expr = pl.all_horizontal([pl.col(c) == True for c in mod_cols])  # noqa: E712
        elif modalities_mode == "any":
            expr = pl.any_horizontal([pl.col(c) == True for c in mod_cols])  # noqa: E712
        else:
            raise ValueError(f"Unknown modalities_mode {modalities_mode!r}")
        df = df.filter(expr)

    if min_duration_s is not None:
        df = _apply_nullable_filter(df, "duration_s", pl.col("duration_s") >= float(min_duration_s), missing=missing)
    if max_duration_s is not None:
        df = _apply_nullable_filter(df, "duration_s", pl.col("duration_s") <= float(max_duration_s), missing=missing)

    # Apply overlap deduplication AFTER all selection predicates so surviving copies are never dropped prematurely
    n_before_dedup = df.height
    if deduplicate_overlaps == "pool_include":
        if "pool_include" not in df.columns:
            raise ValueError("Column 'pool_include' not found; pass records/HarmonizedDataset or deduplicate_overlaps='none'.")
        present_before = (
            {str(x) for x in df.select("dataset").drop_nulls().unique().to_series().to_list()}
            if "dataset" in df.columns
            else set()
        )
        df = df.filter(pl.col("pool_include") == True)  # noqa: E712
        n_dropped_overlap = n_before_dedup - df.height
        if n_dropped_overlap > 0 and "audiffren16" in present_before and "bargiotas21" not in present_before:
            warnings.warn(
                f"deduplicate_overlaps='pool_include' dropped {n_dropped_overlap} overlapping 'audiffren16' row(s) "
                "even though 'bargiotas21' is not in this selection; pass deduplicate_overlaps='within_selection' "
                "or 'none' when analyzing 'audiffren16' alone (A-9).",
                UserWarning,
                stacklevel=2,
            )
    elif deduplicate_overlaps == "within_selection":
        if "duplicate_of" in df.columns and "record_id" in df.columns:
            # Drop a duplicate row ONLY when its canonical counterpart record_id actually survived the selection filters!
            surviving_ids = df.select("record_id").unique().to_series().to_list()
            is_dup = pl.col("duplicate_of").is_not_null() & pl.col("duplicate_of").is_in(surviving_ids).fill_null(False)
            df = df.filter(~is_dup)
        elif "dataset" in df.columns and ({"record_id", "source_trial_id"} & set(df.columns)):
            # Audit #1: Plain features.parquet omits duplicate_of and overlap_group_id; resolve confirmed
            # trial pairs directly from participant_overlap.json using canonical/release identifiers.
            pairs, _, _, dup_trial_to_canon = _load_overlap_lookup()
            present_ds = {str(x) for x in df.select("dataset").drop_nulls().unique().to_series().to_list()}
            if any(a in present_ds and b in present_ds for a, b in pairs):
                id_cols = [c for c in ("record_id", "source_trial_id") if c in df.columns]
                surviving_pairs: set[tuple[str, str]] = set()
                for row in df.select(["dataset", *id_cols]).iter_rows(named=True):
                    ds_val = row.get("dataset")
                    if ds_val is None:
                        continue
                    ds_s = str(ds_val)
                    for ic in id_cols:
                        iv = row.get(ic)
                        if iv is not None:
                            surviving_pairs.add((ds_s, str(iv)))
                keep_mask: list[bool] = []
                for row in df.select(["dataset", *id_cols]).iter_rows(named=True):
                    ds_val = row.get("dataset")
                    drop_row = False
                    if ds_val is not None:
                        ds_s = str(ds_val)
                        for ic in id_cols:
                            iv = row.get(ic)
                            if iv is not None and (ds_s, str(iv)) in dup_trial_to_canon:
                                canon_ds, canon_raw = dup_trial_to_canon[(ds_s, str(iv))]
                                if any((canon_ds, v) in surviving_pairs for v in _id_variants(canon_ds, canon_raw)):
                                    drop_row = True
                                break
                    keep_mask.append(not drop_row)
                df = df.filter(pl.Series(keep_mask))
        elif "overlap_group_id" in df.columns and "pool_include" in df.columns:
            # Fallback when duplicate_of/record_id are absent: drop non-pool_include row only if a pool_include row
            # for the same overlap_group_id survived in this selection.
            kept_groups = (
                df.filter((pl.col("pool_include") == True) & pl.col("overlap_group_id").is_not_null())  # noqa: E712
                .select("overlap_group_id")
                .unique()
                .to_series()
                .to_list()
            )
            if kept_groups:
                is_dup = (pl.col("pool_include") == False) & pl.col("overlap_group_id").is_in(kept_groups).fill_null(False)  # noqa: E712
                df = df.filter(~is_dup)
        elif "dataset" in df.columns:
            pairs, _, _, _ = _load_overlap_lookup()
            present_ds = {str(x) for x in df.select("dataset").drop_nulls().unique().to_series().to_list()}
            active = [(a, b) for a, b in pairs if a in present_ds and b in present_ds]
            if active:
                raise ValueError(
                    "deduplicate_overlaps='within_selection' cannot resolve confirmed overlap pairs "
                    f"{active} without 'duplicate_of', 'record_id'/'source_trial_id', or 'overlap_group_id'+'pool_include'."
                )

    n_dropped_overlap = n_before_dedup - df.height
    by_ds = (
        dict(df.group_by("dataset").len().sort("dataset").iter_rows())
        if "dataset" in df.columns and df.height > 0
        else {}
    )
    n_subjects = int(df.select(pl.col("subject_id").n_unique()).item()) if "subject_id" in df.columns and df.height > 0 else 0
    if ({"overlap_group_id", "person_key", "subject_id"} & set(df.columns)) and df.height > 0:
        if "overlap_group_id" not in df.columns and "person_key" not in df.columns and "dataset" in df.columns:
            # Resolve confirmed cross-dataset person identities from participant_overlap.json so plain
            # features.parquet reports the same n_matched_unique_persons as the enriched HarmonizedDataset.
            _, subj_lookup, trial_lookup, _ = _load_overlap_lookup()
            key_cols = [c for c in ("dataset", "subject_id", "source_subject_id", "record_id", "source_trial_id") if c in df.columns]
            resolved_keys: set[str] = set()
            for row in df.select(key_cols).iter_rows(named=True):
                ds_val = row.get("dataset")
                canon: str | None = None
                if ds_val is not None:
                    ds_s = str(ds_val)
                    for sc in ("subject_id", "source_subject_id"):
                        sv = row.get(sc)
                        if sv is not None and (ds_s, str(sv)) in subj_lookup:
                            canon = subj_lookup[(ds_s, str(sv))]
                            break
                    if canon is None:
                        for tc in ("record_id", "source_trial_id"):
                            tv = row.get(tc)
                            if tv is not None and (ds_s, str(tv)) in trial_lookup:
                                canon = trial_lookup[(ds_s, str(tv))]
                                break
                if canon is not None:
                    resolved_keys.add(canon)
                elif row.get("subject_id") is not None:
                    resolved_keys.add(str(row["subject_id"]))
            n_persons = len(resolved_keys)
        else:
            n_persons = int(df.select(canonical_person_key_expr(df.columns).n_unique()).item())
    else:
        n_persons = 0
    coverage = {
        "n_input_rows": n_input,
        "n_matched_rows": df.height,
        "n_dropped_overlap": n_dropped_overlap,
        "n_matched_subjects": n_subjects,
        "n_matched_unique_persons": n_persons,
        "n_input_missing_age": n_missing_age_in,
        "n_input_missing_sex": n_missing_sex_in,
        "n_matched_missing_age": int(df.select(_is_missing_expr(df, "age_years").sum()).item()) if "age_years" in df.columns else None,
        "n_matched_missing_sex": int(df.select(pl.col("sex").is_null().sum()).item()) if "sex" in df.columns else None,
        "by_dataset": by_ds,
    }
    src_info = (
        data_or_df.info
        if isinstance(data_or_df, (ihds_data.HarmonizedDataset, ihds_data.IntegratedDataset))
        else None
    )
    return CohortSelection(df=df, coverage=coverage, source_info=src_info)


def filter_records(
    data_or_df: ihds_data.HarmonizedDataset | pl.DataFrame,
    **kwargs: Any,
) -> pl.DataFrame:
    """Convenience wrapper around ``select_cohort(...)`` returning only the filtered Polars DataFrame."""
    return select_cohort(data_or_df, **kwargs).df


# Single-task quiet-standing baseline conditions per dataset (eyes open, rigid surface; no secondary task,
# fatigue, perturbation, or visual-search condition). Used by ``select_cohort(..., baseline_only=True)``.
EO_RIGID_BASELINE_CONDITIONS: dict[str, set[str]] = {
    "aprigio21": {"pre_fatigue"},
    "audiffren16": {"open_rigid"},
    "bargiotas21": {"open_rigid"},
    "boari21": {"med_on_rigid_open"},
    "engel25": {"static_vr_tunnel_eyes_open"},
    "hagio19": {"QSt"},
    "laboissiere16": {"open_rigid"},
    "leeuwis26": {"baseline"},
    "lions16": {"free_stable"},
    "mangalam25": {"rigid_none"},
    "santos16": {"open_rigid"},
    "santos17": {"open_rigid"},
    "streepey21": {"WON"},
    "wang20": {"quiet_baseline_Q1"},
}


def _resolve_covariate_source(source: str | Path | Mapping[str, str | Path], dataset: str) -> str | Path:
    """Resolve per-dataset source specification for ``attach_integrated_covariates``."""
    if isinstance(source, Mapping):
        if dataset in source:
            return source[dataset]
        raise KeyError(
            f"attach_integrated_covariates source mapping does not contain dataset {dataset!r} "
            f"(available keys: {sorted(source.keys())})."
        )
    if isinstance(source, str) and source in ("auto", "local", "zenodo"):
        return source
    p = Path(source)
    if (p / dataset / "metadata.json").is_file():
        return p / dataset
    return p


def _load_covariate_donor(
    dataset: str,
    *,
    source: str | Path,
    tables: Sequence[str],
    cache_dir: Path | None,
    repo_root: Path | None,
    download: bool,
    require_verified: bool = False,
) -> ihds_data.IntegratedDataset:
    """Open a donor dataset, preferring a checksum-verified local copy and downloading only ``tables`` if asked.

    With ``download=True`` a local copy that does not match the pinned release is never used: the
    requested tables are fetched into the checksum-verified cache instead. With
    ``require_verified=True`` a donor whose content is not checksum-verified raises ``ValueError``.
    """
    ds: ihds_data.IntegratedDataset | None = None
    if download and source == "auto":
        try:
            ds = ihds_data.load_dataset(dataset, source="local", cache_dir=cache_dir, repo_root=repo_root)
        except FileNotFoundError:
            ds = None
        if ds is None or not ds.info.content_verified:
            ds = ihds_data.load_dataset(
                dataset, source="auto", cache_dir=cache_dir, repo_root=repo_root, download=True, tables=tables
            )
    else:
        ds = ihds_data.load_dataset(dataset, source=source, cache_dir=cache_dir, repo_root=repo_root)
    if require_verified and not ds.info.content_verified:
        raise ValueError(
            f"Covariate donor {dataset!r} at {ds.info.location!r} is not checksum-verified against the pinned "
            "release. Pass download=True to use the verified cache, or drop require_verified for exploratory work."
        )
    return ds


def attach_integrated_covariates(
    data_or_df: ihds_data.HarmonizedDataset | pl.DataFrame,
    *,
    records: pl.DataFrame | None = None,
    subjects: pl.DataFrame | None = None,
    covariates: Sequence[str] = (
        "ipaq_category",
        "physical_activity_days_week",
        "falls_12m",
        "n_medication",
        "illness",
        "disability",
        "medication_state",
        "on_hoehn_yahr",
        "off_hoehn_yahr",
        "on_updrs_ii",
        "off_updrs_ii",
        "on_updrs_iii",
        "off_updrs_iii",
    ),
    source: str | Path | Mapping[str, str | Path] = "auto",
    cache_dir: Path | None = None,
    repo_root: Path | None = None,
    download: bool = False,
    require_verified: bool = False,
) -> tuple[pl.DataFrame, dict[str, dict[str, int]]]:
    """Join dataset-specific clinical & physical-activity covariates from public integrated releases.

    With ``download=True`` the few small donor tables (``trials``/``subjects``, tens of kB) are
    downloaded once into the checksum-verified cache and reused offline afterwards, instead of
    being read remotely from Zenodo on every call; a local copy that differs from the pinned release
    is then ignored in favour of that cache. ``require_verified=True`` raises ``ValueError`` if any
    donor table is not checksum-verified (use it together with ``download=True`` for publication runs).

    Enforces validated many-to-one joins (``validate="m:1"``), rejects colliding columns, accepts
    either ``"auto"``/``"local"``/``"zenodo"``, a root directory containing per-dataset folders,
    a single-dataset directory, or a ``Mapping[dataset, path]``, and reports three distinct
    coverage categories: ``n_measured``, ``n_missing_in_collected``, and ``n_not_collected``.
    """
    df = _prepare_query_frame(data_or_df, subjects=subjects, records=records, base_table="features")
    if "source_trial_id" not in df.columns or "dataset" not in df.columns:
        raise ValueError(
            "attach_integrated_covariates requires 'dataset' and 'source_trial_id' "
            "(pass HarmonizedDataset or records=...)."
        )
    wanted = list(dict.fromkeys(str(c) for c in covariates))
    existing = [c for c in wanted if c in df.columns]
    if existing:
        raise ValueError(f"Covariate column(s) already present in DataFrame: {existing}")

    wanted_set = set(wanted)
    present_ds = set(df.select("dataset").unique().to_series().to_list())
    collected_datasets: dict[str, set[str]] = {c: set() for c in wanted}
    donor_frames: list[pl.DataFrame] = []

    s16_cols_map = {
        "ipaq_s": "ipaq_category",
        "falls_12m": "falls_12m",
        "n_medication": "n_medication",
        "illness": "illness",
        "disability": "disability",
    }
    if "santos16" in present_ds and (wanted_set & set(s16_cols_map.values())):
        ds16 = _load_covariate_donor(
            "santos16",
            source=_resolve_covariate_source(source, "santos16"),
            tables=("trials",),
            cache_dir=cache_dir,
            repo_root=repo_root,
            download=download,
            require_verified=require_verified,
        )
        t16 = ds16.table("trials", lazy=False)
        assert isinstance(t16, pl.DataFrame)
        sel = [pl.lit("santos16").alias("dataset"), pl.col("trial").cast(pl.Utf8).alias("source_trial_id")]
        for src_c, dst_c in s16_cols_map.items():
            if dst_c in wanted_set and src_c in t16.columns:
                sel.append(pl.col(src_c).alias(dst_c))
                collected_datasets[dst_c].add("santos16")
        donor_frames.append(t16.select(sel))

    s17_cols_map = {
        "physical_activity": "physical_activity_days_week",
        "falls_12m": "falls_12m",
        "n_medication": "n_medication",
        "illness": "illness",
        "disability": "disability",
    }
    if "santos17" in present_ds and (wanted_set & set(s17_cols_map.values())):
        ds17 = _load_covariate_donor(
            "santos17",
            source=_resolve_covariate_source(source, "santos17"),
            tables=("trials",),
            cache_dir=cache_dir,
            repo_root=repo_root,
            download=download,
            require_verified=require_verified,
        )
        t17 = ds17.table("trials", lazy=False)
        assert isinstance(t17, pl.DataFrame)
        sel = [pl.lit("santos17").alias("dataset"), pl.col("trial").cast(pl.Utf8).alias("source_trial_id")]
        for src_c, dst_c in s17_cols_map.items():
            if dst_c in wanted_set and src_c in t17.columns:
                sel.append(pl.col(src_c).alias(dst_c))
                collected_datasets[dst_c].add("santos17")
        donor_frames.append(t17.select(sel))

    b21_subj_cols = [
        "on_hoehn_yahr",
        "off_hoehn_yahr",
        "on_updrs_ii",
        "off_updrs_ii",
        "on_updrs_iii",
        "off_updrs_iii",
    ]
    if "boari21" in present_ds and (wanted_set & ({"medication_state"} | set(b21_subj_cols))):
        ds21 = _load_covariate_donor(
            "boari21",
            source=_resolve_covariate_source(source, "boari21"),
            tables=("trials", "subjects"),
            cache_dir=cache_dir,
            repo_root=repo_root,
            download=download,
            require_verified=require_verified,
        )
        t21 = ds21.table("trials", lazy=False)
        s21 = ds21.table("subjects", lazy=False)
        assert isinstance(t21, pl.DataFrame) and isinstance(s21, pl.DataFrame)
        joined21 = t21.join(s21, on="id", how="left", validate="m:1")
        sel = [pl.lit("boari21").alias("dataset"), pl.col("trial").cast(pl.Utf8).alias("source_trial_id")]
        if "medication_state" in wanted_set and "medication" in joined21.columns:
            sel.append(pl.col("medication").cast(pl.Utf8).alias("medication_state"))
            collected_datasets["medication_state"].add("boari21")
        for c in b21_subj_cols:
            if c in wanted_set and c in joined21.columns:
                sel.append(pl.col(c))
                collected_datasets[c].add("boari21")
        donor_frames.append(joined21.select(sel))

    if donor_frames:
        cov_table = pl.concat(donor_frames, how="diagonal_relaxed")
        df = df.join(cov_table, on=["dataset", "source_trial_id"], how="left", validate="m:1")

    coverage: dict[str, dict[str, int]] = {}
    for c in sorted(wanted_set):
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, dtype=pl.Utf8).alias(c))
        ds_coll = sorted(collected_datasets[c])
        if ds_coll:
            in_coll = df.filter(pl.col("dataset").is_in(ds_coll))
            n_in_coll = in_coll.height
            n_measured = int(in_coll.select(pl.col(c).is_not_null().sum()).item())
            n_missing_in_coll = n_in_coll - n_measured
            n_not_coll = df.height - n_in_coll
        else:
            n_measured = 0
            n_missing_in_coll = 0
            n_not_coll = df.height
        coverage[c] = {
            "n_measured": n_measured,
            "n_missing_in_collected": n_missing_in_coll,
            "n_not_collected": n_not_coll,
        }
    return df, coverage


def aggregate_by_subject(
    df: pl.DataFrame,
    *,
    by: Sequence[str] | None = None,
    agg: Literal["median", "mean"] = "median",
    feature_cols: Sequence[str] | None = None,
    angle_convention: Literal["auto", "signed_axial", "absolute"] = "auto",
) -> pl.DataFrame:
    """Aggregate repeated trials to one row per subject-condition stratum.

    Groups by canonical ``person_key = coalesce(overlap_group_id, subject_id)``, preserves
    ``overlap_group_id`` for downstream overlap-purged CV splitters, uses axial circular
    averaging strictly for signed axial orientation columns (e.g. ``cop_ellipse_angle_deg``),
    and uses scalar mean/median for absolute ``[0, 90]`` angles (e.g. ``cop_ellipse_angle_abs_deg``,
    ``quijoux21__*``, ``yamamoto15__*``).

    When ``by`` is omitted, groups by whichever default protocol strata
    ``("dataset", "vision", "surface", "condition_raw")`` are present. When ``by`` is passed
    explicitly, raises ``ValueError`` if any requested grouping column is missing from ``df``
    (Audit #8: never silently drop a caller-requested grouping key).
    """
    if agg not in ("median", "mean"):
        raise ValueError(f"Unknown agg {agg!r}; expected 'median' or 'mean'.")
    if angle_convention not in ("auto", "signed_axial", "absolute"):
        raise ValueError(f"Unknown angle_convention {angle_convention!r}; expected 'auto', 'signed_axial', or 'absolute'.")
    _require_overlap_resolution(df, "aggregate_by_subject")
    person_expr = canonical_person_key_expr(df.columns, alias="person_key")
    work = df.with_columns(person_expr)
    n_null_pk = int(work.select(pl.col("person_key").is_null().sum()).item())
    if n_null_pk > 0:
        raise ValueError(
            f"aggregate_by_subject received {n_null_pk} row(s) with null canonical person_key/subject_id; "
            "drop or identify missing subject rows before aggregating (A-11)."
        )
    if by is None:
        default_by = ("dataset", "vision", "surface", "condition_raw")
        group_cols = ["person_key"] + [c for c in default_by if c in work.columns and c != "person_key"]
    else:
        missing_by = [str(c) for c in by if str(c) != "person_key" and str(c) not in work.columns]
        if missing_by:
            raise ValueError(
                f"aggregate_by_subject grouping column(s) not found in DataFrame: {missing_by}. "
                "If aggregating after compute_windowed_features(), pass keep_metadata_cols=... to retain custom labels."
            )
        group_cols = ["person_key"] + [str(c) for c in dict.fromkeys(by) if str(c) != "person_key"]

    if feature_cols is None:
        skip = set(group_cols) | {
            "subject_id",
            "record_id",
            "overlap_group_id",
            "duplicate_of",
            "source_trial_id",
            "source_subject_id",
            "n_samples",
        }
        numeric_dtypes = (pl.Float32, pl.Float64, pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64)
        num_cols = [c for c, dt in zip(work.columns, work.dtypes, strict=True) if c not in skip and dt in numeric_dtypes]
    else:
        num_cols = list(feature_cols)

    if angle_convention == "absolute":
        signed_angle_cols: list[str] = []
    elif angle_convention == "signed_axial":
        signed_angle_cols = [c for c in num_cols if "angle_deg" in c]
    else:
        signed_angle_cols = [c for c in num_cols if feat.is_signed_axial_angle(c)]
    regular_num_cols = [c for c in num_cols if c not in signed_angle_cols]

    agg_exprs: list[pl.Expr] = [pl.len().alias("n_records")]
    if "subject_id" in work.columns and "subject_id" not in group_cols:
        agg_exprs.append(pl.col("subject_id").first().alias("subject_id"))
    if "overlap_group_id" in work.columns and "overlap_group_id" not in group_cols:
        agg_exprs.append(pl.col("overlap_group_id").drop_nulls().first().alias("overlap_group_id"))
    for c in ("age_years", "sex", "height_m", "mass_kg", "clinical_group", "health_status", "age_group"):
        if c in work.columns and c not in group_cols and c not in regular_num_cols:
            agg_exprs.append(pl.col(c).first().alias(c))
    for c in regular_num_cols:
        agg_exprs.append(pl.col(c).median().alias(c) if agg == "median" else pl.col(c).mean().alias(c))
    for c in signed_angle_cols:
        agg_exprs.append(_axial_mean_deg_expr(c))

    return work.group_by(group_cols, maintain_order=True).agg(agg_exprs)


def subject_group_split(
    df: pl.DataFrame,
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leakage-free K-fold splits grouped strictly by canonical ``person_key``."""
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    _require_overlap_resolution(df, "subject_group_split")
    keys = df.select(canonical_person_key_expr(df.columns)).to_series().to_list()
    if any(k is None for k in keys):
        raise ValueError("subject_group_split received null canonical person_key value(s); drop or fill missing subject IDs first.")
    unique_groups = sorted(set(keys))
    if len(unique_groups) < n_splits:
        raise ValueError(f"Cannot make {n_splits} splits with only {len(unique_groups)} unique subject groups.")
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(unique_groups))
    group_to_fold = {g: i % n_splits for i, g in enumerate(perm)}
    fold_ids = np.array([group_to_fold[k] for k in keys], dtype=np.int64)
    all_idx = np.arange(len(keys), dtype=np.int64)
    splits = [(all_idx[fold_ids != f], all_idx[fold_ids == f]) for f in range(n_splits)]
    for tr, te in splits:
        if not {keys[i] for i in tr}.isdisjoint({keys[i] for i in te}):
            raise RuntimeError("Internal split invariant violated: participant leaked between train and test folds.")
    return splits


def leave_one_dataset_out(
    df: pl.DataFrame,
    *,
    target_col: str | None = None,
) -> list[LODOFold]:
    """Leave-One-Dataset-Out (LODO) splits that purge any canonical participant shared with the test fold."""
    if "dataset" not in df.columns:
        raise ValueError("leave_one_dataset_out requires 'dataset' column.")
    if target_col is not None and target_col not in df.columns:
        raise ValueError(f"leave_one_dataset_out target_col={target_col!r} not found in DataFrame columns (A-11).")
    _require_overlap_resolution(df, "leave_one_dataset_out")

    ds_arr = np.array(df.select(pl.col("dataset").cast(pl.Utf8)).to_series().to_list(), dtype=object)
    person_list = df.select(canonical_person_key_expr(df.columns)).to_series().to_list()
    if any(p is None for p in person_list):
        raise ValueError("leave_one_dataset_out received null canonical person_key value(s).")
    person_arr = np.array(person_list, dtype=object)
    y_arr = (
        df.select(pl.col(target_col)).to_series().to_list()
        if target_col is not None and target_col in df.columns
        else None
    )

    all_idx = np.arange(len(ds_arr), dtype=np.int64)
    folds: list[LODOFold] = []
    for ds_name in sorted(set(ds_arr.tolist())):
        test_mask = ds_arr == ds_name
        train_mask = ~test_mask
        test_persons = {v for v in person_arr[test_mask].tolist() if v is not None}
        leak_mask = train_mask & np.isin(person_arr, list(test_persons))
        n_purged = int(np.sum(leak_mask))
        train_mask = train_mask & ~leak_mask

        tr_idx = all_idx[train_mask]
        te_idx = all_idx[test_mask]
        if not set(person_arr[tr_idx].tolist()).isdisjoint(set(person_arr[te_idx].tolist())):
            raise RuntimeError(f"Internal LODO invariant violated for test_dataset={ds_name!r}: participant leaked.")

        single_cls: bool | None = None
        test_classes: list[Any] | None = None
        if y_arr is not None:
            vals = sorted({y_arr[i] for i in te_idx if y_arr[i] is not None}, key=str)
            test_classes = vals
            single_cls = len(vals) < 2

        folds.append(
            LODOFold(
                test_dataset=str(ds_name),
                train_indices=tr_idx,
                test_indices=te_idx,
                n_purged_overlap=n_purged,
                single_class_test=single_cls,
                test_classes=test_classes,
            )
        )
    return folds


# ---------------------------------------------------------------------------
# Provenance-aware "Cite Both" BibTeX generator
# ---------------------------------------------------------------------------


def _parse_bibtex_entries(bib_text: str) -> dict[str, str]:
    """Split ``references.bib`` into ``{citekey: raw_entry_text}`` preserving formatting & accents."""
    entries: dict[str, str] = {}
    ignored_types = {"comment", "string", "preamble"}
    starts = [m.start() for m in re.finditer(r"(?m)^@[A-Za-z]+\s*\{", bib_text)]
    for i, st in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(bib_text)
        chunk = bib_text[st:end].strip()
        m = re.match(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", chunk)
        if m and m.group(1).lower() not in ignored_types:
            entries[m.group(2)] = chunk
    return entries


def _release_year(entry: Mapping[str, Any] | None, default: int = 2026) -> int:
    # A-4: Always prefer original publication_date over later metadata updated timestamps
    if isinstance(entry, Mapping):
        for k in ("publication_date", "published_utc"):
            val = entry.get(k)
            if isinstance(val, str) and len(val) >= 4 and val[:4].isdigit():
                return int(val[:4])
    return default


def _bibtex_safe_path(loc: str) -> str:
    """Wrap filesystem path in LaTeX ``\\detokenize{...}`` with balanced braces (A-11)."""
    cleaned = str(loc).replace("{", "(").replace("}", ")")
    return f"\\detokenize{{{cleaned}}}"


def _resolve_dataset_ids(
    df_or_datasets: (
        pl.DataFrame
        | CohortSelection
        | ihds_data.HarmonizedDataset
        | ihds_data.IntegratedDataset
        | str
        | Sequence[str]
    ),
    valid_ids: set[str],
) -> list[str]:
    if isinstance(df_or_datasets, CohortSelection):
        df_or_datasets = df_or_datasets.df
    if isinstance(df_or_datasets, ihds_data.IntegratedDataset):
        raw = [df_or_datasets.dataset_id]
    elif isinstance(df_or_datasets, ihds_data.HarmonizedDataset):
        raw = sorted(df_or_datasets.records.select("dataset").unique().to_series().to_list())
    elif isinstance(df_or_datasets, pl.DataFrame):
        if "dataset" not in df_or_datasets.columns:
            raise ValueError("DataFrame has no 'dataset' column; pass dataset IDs explicitly to cite()/export_bibtex().")
        raw = sorted({str(x) for x in df_or_datasets.select("dataset").unique().to_series().to_list() if x is not None})
    elif isinstance(df_or_datasets, str):
        raw = [df_or_datasets]
    else:
        raw = sorted({str(x) for x in df_or_datasets})
    unknown = [d for d in raw if d not in valid_ids]
    if unknown:
        raise ValueError(f"Unknown dataset ID(s) {unknown}; available: {sorted(valid_ids)}")
    return raw


def _harmonized_dataset_ids(*, repo_root: Path | None = None) -> set[str]:
    hmap = _resources.read_registry_json("harmonization_map.json", repo_root=repo_root)
    return {str(k) for k in (hmap.get("harmonized_datasets") or {})}


def _resolve_citation_tiers(
    df_or_datasets: Any,
    ds_ids: list[str],
    cov_set: set[str],
    harm_ids: set[str],
    *,
    tier: Literal["auto", "harmonized", "integrated", "both"],
    include_harmonized: bool | None,
    include_integrated_zenodo: bool | None,
) -> tuple[bool, set[str]]:
    """Resolve consistent ``(use_harmonized, integrated_ds_set)`` shared by both ``cite`` and ``export_bibtex``."""
    if tier not in ("auto", "harmonized", "integrated", "both"):
        raise ValueError(f"Unknown tier {tier!r}; expected 'auto', 'harmonized', 'integrated', or 'both'.")

    from_integrated_obj = isinstance(df_or_datasets, ihds_data.IntegratedDataset)
    from_harmonized_obj = isinstance(df_or_datasets, (ihds_data.HarmonizedDataset, CohortSelection))

    if tier == "integrated":
        use_harm = False if include_harmonized is None else include_harmonized
        int_set = set(ds_ids) if include_integrated_zenodo is not False else set()
    elif tier == "harmonized":
        use_harm = True if include_harmonized is None else include_harmonized
        int_set = set(cov_set) if include_integrated_zenodo is None else (set(ds_ids) if include_integrated_zenodo else set())
    elif tier == "both":
        use_harm = True if include_harmonized is None else include_harmonized
        int_set = set(ds_ids) if include_integrated_zenodo is not False else set()
    else:
        if from_integrated_obj:
            use_harm = False if include_harmonized is None else include_harmonized
            int_set = set(ds_ids) if include_integrated_zenodo is not False else set()
        else:
            use_harm = (
                include_harmonized
                if include_harmonized is not None
                else (from_harmonized_obj or any(d in harm_ids for d in ds_ids))
            )
            if include_integrated_zenodo is not None:
                int_set = set(ds_ids) if include_integrated_zenodo else set(cov_set)
            else:
                int_set = {d for d in ds_ids if (d not in harm_ids) or (d in cov_set)}
    return use_harm, int_set


def export_bibtex(
    df_or_datasets: (
        pl.DataFrame
        | CohortSelection
        | ihds_data.HarmonizedDataset
        | ihds_data.IntegratedDataset
        | str
        | Sequence[str]
    ),
    *,
    tier: Literal["auto", "harmonized", "integrated", "both"] = "auto",
    include_harmonized: bool | None = None,
    include_integrated_zenodo: bool | None = None,
    include_methods: Sequence[str] = (),
    covariate_datasets: Sequence[str] = (),
    repo_root: Path | None = None,
) -> str:
    """Export exact BibTeX entries matching actual analyzed handle provenance & tier policy (TK-08)."""
    cat = _resources.read_registry_json("datasets.json", repo_root=repo_root)
    by_id = {str(d["id"]): d for d in cat["datasets"] if d.get("status") == "included"}
    valid_ids = set(by_id)
    harm_ids = _harmonized_dataset_ids(repo_root=repo_root)
    cov_list = _resolve_dataset_ids(covariate_datasets, valid_ids) if covariate_datasets else []
    ds_ids = sorted(set(_resolve_dataset_ids(df_or_datasets, valid_ids)) | set(cov_list))
    cov_set = set(cov_list)
    prod = ihds_data._load_prod_releases(repo_root=repo_root)
    bib_entries = _parse_bibtex_entries(_resources.read_registry_text("references.bib", repo_root=repo_root))

    use_harmonized, integrated_set = _resolve_citation_tiers(
        df_or_datasets,
        ds_ids,
        cov_set,
        harm_ids,
        tier=tier,
        include_harmonized=include_harmonized,
        include_integrated_zenodo=include_integrated_zenodo,
    )

    if isinstance(df_or_datasets, (ihds_data.HarmonizedDataset, ihds_data.IntegratedDataset)):
        handle_info: ihds_data.ReleaseInfo | None = df_or_datasets.info
    elif isinstance(df_or_datasets, CohortSelection):
        handle_info = df_or_datasets.source_info
    else:
        handle_info = None

    blocks: list[str] = []
    if use_harmonized:
        h_prod = prod.get("harmonized") if isinstance(prod.get("harmonized"), Mapping) else {}
        h_year = _release_year(h_prod)
        if handle_info is not None and handle_info.kind == "harmonized" and handle_info.matches_pinned is False:
            blocks.append(
                f"""% Local/unmatched harmonized build at {handle_info.location} (does NOT match pinned Zenodo release)
@misc{{ihds_balance_harmonized_local,
  author = {{Duarte, Marcos and Watanabe, Renato}},
  title = {{IHDS Balance -- Harmonized Standing Balance Dataset (local/unverified build)}},
  year = {{{h_year}}},
  note = {{Local modified or unpinned build at {_bibtex_safe_path(handle_info.location)}}}
}}"""
            )
        else:
            h_doi = (handle_info.version_doi if (handle_info is not None and handle_info.kind == "harmonized") else None) or h_prod.get("version_doi")
            h_ver = (handle_info.version if (handle_info is not None and handle_info.kind == "harmonized") else None) or h_prod.get("version", "1.0.0")
            if h_doi:
                blocks.append(
                    f"""@dataset{{ihds_balance_harmonized,
  author = {{Duarte, Marcos and Watanabe, Renato}},
  title = {{IHDS Balance -- Harmonized Standing Balance Dataset}},
  year = {{{h_year}}},
  version = {{{h_ver}}},
  publisher = {{Zenodo}},
  doi = {{{h_doi}}},
  url = {{https://doi.org/{h_doi}}}
}}"""
                )

    seen_keys: set[str] = set()
    for ds_id in ds_ids:
        entry = by_id[ds_id]
        for key in entry.get("bibtex_keys") or []:
            if key in bib_entries and key not in seen_keys:
                blocks.append(bib_entries[key])
                seen_keys.add(key)
        if ds_id in integrated_set:
            z = (prod.get("datasets") or {}).get(ds_id)
            z_year = _release_year(z if isinstance(z, Mapping) else None)
            if (
                handle_info is not None
                and handle_info.kind == "dataset"
                and handle_info.name == ds_id
                and handle_info.matches_pinned is False
            ):
                blocks.append(
                    f"""% Local/unmatched integrated build for {ds_id} at {handle_info.location} (does NOT match pinned Zenodo release)
@misc{{ihds_balance_{ds_id}_local,
  author = {{Duarte, Marcos and Watanabe, Renato}},
  title = {{IHDS Balance -- {ds_id} (Integrated Standing Balance Dataset, local/unverified build)}},
  year = {{{z_year}}},
  note = {{Local modified or unpinned build at {_bibtex_safe_path(handle_info.location)}}}
}}"""
                )
            else:
                zdoi = (
                    handle_info.version_doi
                    if (handle_info is not None and handle_info.kind == "dataset" and handle_info.name == ds_id)
                    else None
                ) or (z.get("version_doi") if isinstance(z, Mapping) else None)
                zver = (
                    handle_info.version
                    if (handle_info is not None and handle_info.kind == "dataset" and handle_info.name == ds_id)
                    else None
                ) or (z.get("version", "1.0.0") if isinstance(z, Mapping) else "1.0.0")
                if zdoi:
                    blocks.append(
                        f"""@dataset{{ihds_balance_{ds_id},
  author = {{Duarte, Marcos and Watanabe, Renato}},
  title = {{IHDS Balance -- {ds_id} (Integrated Standing Balance Dataset)}},
  year = {{{z_year}}},
  version = {{{zver}}},
  publisher = {{Zenodo}},
  doi = {{{zdoi}}},
  url = {{https://doi.org/{zdoi}}}
}}"""
                    )

    for mkey in dict.fromkeys(include_methods):
        if mkey not in METHOD_BIBTEX:
            raise ValueError(f"Unknown method citation key {mkey!r}; available: {sorted(METHOD_BIBTEX)}")
        blocks.append(METHOD_BIBTEX[mkey])

    return "\n\n".join(blocks) + ("\n" if blocks else "")


def cite(
    df_or_datasets: (
        pl.DataFrame
        | CohortSelection
        | ihds_data.HarmonizedDataset
        | ihds_data.IntegratedDataset
        | str
        | Sequence[str]
    ),
    *,
    tier: Literal["auto", "harmonized", "integrated", "both"] = "auto",
    include_harmonized: bool | None = None,
    include_integrated_zenodo: bool | None = None,
    include_methods: Sequence[str] = (),
    covariate_datasets: Sequence[str] = (),
    repo_root: Path | None = None,
) -> str:
    """Return a concise human-readable 'Cite Both' attribution summary matching ``export_bibtex`` tier provenance."""
    cat = _resources.read_registry_json("datasets.json", repo_root=repo_root)
    by_id = {str(d["id"]): d for d in cat["datasets"] if d.get("status") == "included"}
    valid_ids = set(by_id)
    harm_ids = _harmonized_dataset_ids(repo_root=repo_root)
    cov_list = _resolve_dataset_ids(covariate_datasets, valid_ids) if covariate_datasets else []
    ds_ids = sorted(set(_resolve_dataset_ids(df_or_datasets, valid_ids)) | set(cov_list))
    cov_set = set(cov_list)
    prod = ihds_data._load_prod_releases(repo_root=repo_root)

    use_harmonized, integrated_set = _resolve_citation_tiers(
        df_or_datasets,
        ds_ids,
        cov_set,
        harm_ids,
        tier=tier,
        include_harmonized=include_harmonized,
        include_integrated_zenodo=include_integrated_zenodo,
    )
    if isinstance(df_or_datasets, (ihds_data.HarmonizedDataset, ihds_data.IntegratedDataset)):
        handle_info: ihds_data.ReleaseInfo | None = df_or_datasets.info
    elif isinstance(df_or_datasets, CohortSelection):
        handle_info = df_or_datasets.source_info
    else:
        handle_info = None

    lines = ["Please cite both IHDS Balance and each constituent dataset used in this analysis:", ""]
    if use_harmonized:
        h_prod = prod.get("harmonized") if isinstance(prod.get("harmonized"), Mapping) else {}
        h_year = _release_year(h_prod)
        if handle_info is not None and handle_info.kind == "harmonized" and handle_info.matches_pinned is False:
            lines.append(
                f"- **IHDS Balance — Harmonized Standing Balance Dataset (local/unmatched build):** "
                f"Local modified or unpinned release at `{handle_info.location}` (does not match pinned Zenodo DOI)."
            )
        else:
            h_doi = (handle_info.version_doi if (handle_info is not None and handle_info.kind == "harmonized") else None) or h_prod.get("version_doi")
            h_ver = (handle_info.version if (handle_info is not None and handle_info.kind == "harmonized") else None) or h_prod.get("version", "1.0.0")
            if h_doi:
                lines.append(
                    f"- **IHDS Balance — Harmonized Standing Balance Dataset (v{h_ver}):** "
                    f"Duarte, M., & Watanabe, R. ({h_year}). Zenodo. https://doi.org/{h_doi}"
                )
    for ds_id in ds_ids:
        entry = by_id[ds_id]
        spdx = entry.get("license_spdx", "")
        doi_data = entry.get("doi_data", "")
        doi_art = entry.get("doi_article")
        parts = [f"License: {spdx}"]
        if doi_data:
            parts.append(f"Upstream data: https://doi.org/{doi_data}")
        if doi_art and doi_art != doi_data:
            parts.append(f"Article: https://doi.org/{doi_art}")
        if ds_id in integrated_set:
            if (
                handle_info is not None
                and handle_info.kind == "dataset"
                and handle_info.name == ds_id
                and handle_info.matches_pinned is False
            ):
                parts.append(f"IHDS integrated: local/unmatched build at {handle_info.location}")
            else:
                z = (prod.get("datasets") or {}).get(ds_id) or {}
                z_doi = (
                    handle_info.version_doi
                    if (handle_info is not None and handle_info.kind == "dataset" and handle_info.name == ds_id)
                    else None
                ) or z.get("version_doi")
                if z_doi:
                    parts.append(f"IHDS integrated: https://doi.org/{z_doi}")
        lines.append(f"- `{ds_id}` — " + " | ".join(parts))
    if include_methods:
        dedup_m = list(dict.fromkeys(include_methods))
        unknown_m = [m for m in dedup_m if m not in METHOD_BIBTEX]
        if unknown_m:
            raise ValueError(f"Unknown method citation key(s) {unknown_m}; available: {sorted(METHOD_BIBTEX)}")
        lines.append("")
        lines.append("Method references included: " + ", ".join(f"`{m}`" for m in dedup_m))
    return "\n".join(lines) + "\n"
