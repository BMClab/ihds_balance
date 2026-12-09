"""Phase H2: Config-driven harmonization pipeline for ``ihds_balance``.

Reads Option-A privacy-minimized public exports from ``data/public_exports/``
(never raw ``datasets/``), maps all 17 uniform-clock eligible datasets
(``fs >= 20 Hz``, ``T >= 20 s``) into the canonical right-handed dual frame
``ml_ap_v_rhs`` (``X = ML +right``, ``Y = AP +anterior``, ``Z = V +up``;
``grf_*`` reaction force on the participant), applies configurable zero-phase
low-pass filtering and polyphase resampling to 100 Hz, computes sway and GRF
features at full ``float64`` precision before signal rounding, and writes
validated harmonized outputs under ``data/harmonized/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pyarrow as pa
from scipy import interpolate, signal as scipy_signal

from ihds_balance import __version__, features as feat, integration as ihds, signal_processing as sp

CANONICAL_FRAME = {
    "name": "ml_ap_v_rhs",
    "handedness": "right_handed",
    "axes": {
        "x": {"anatomical": "ml", "positive_direction": "right"},
        "y": {"anatomical": "ap", "positive_direction": "anterior"},
        "z": {"anatomical": "v", "positive_direction": "up"},
    },
    "force_polarity": "on_participant",
    "units": {"time": "s", "cop": "mm", "cogv": "mm", "com": "mm", "grf": "N", "height": "m", "mass": "kg"},
}

UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
UNIT_TO_M = {"mm": 0.001, "cm": 0.01, "m": 1.0}


@dataclass(frozen=True, slots=True)
class HarmonizationConfig:
    """Reproducible parameter set for Phase H2 harmonization."""

    target_fs_hz: float = 100.0
    lpf_method: Literal["butterworth", "critically_damped"] = "butterworth"
    lpf_cutoff_hz: float = 10.0
    lpf_order: int = 4
    skip_lpf_if_already_filtered: bool = True
    min_fs_hz: float = 20.0
    min_duration_s: float = 20.0
    demean_cop: bool = True
    demean_com: bool = True
    demean_horizontal_grf: bool = True
    duration_mode: Literal["n_over_fs", "n_minus_1_over_fs"] = "n_over_fs"
    welch_window_s: float = 10.0
    default_caron_height_m: float = 1.70
    gravity_m_s2: float = 9.8
    round_cop_decimals: int = 3  # 0.001 mm
    round_com_decimals: int = 2  # 0.01 mm
    round_grf_decimals: int = 3  # 0.001 N
    write_signals: bool = True


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_sex(val: object) -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in {"f", "female", "woman"}:
        return "F"
    if s in {"m", "male", "man"}:
        return "M"
    return None


def _to_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _norm_vision(ds: str, row: Mapping[str, object]) -> str:
    """Normalize visual condition (D-12: distinguish moving VR scene from static open; never silence unknown explicit values)."""
    v = row.get("vision") or row.get("visual_condition")
    if v is not None and str(v).strip() != "":
        s = str(v).strip().lower()
        if s in {"open", "eo", "eyes_open", "vr_static"}:
            return "open"
        if s in {"vr_translating_0_1hz", "vr_moving"}:
            return "vr_moving"
        if s in {"closed", "ec", "eyes_closed"}:
            return "closed"
        return "unknown"
    if ds == "funato16":
        return "closed"
    if ds in {"aprigio21", "engel25", "hagio19", "leeuwis26", "lions16", "mangalam25", "wang20"}:
        return "open"
    return "unknown"


_RIGID_STANDING_DEFAULT_DATASETS: frozenset[str] = frozenset(
    {
        "aprigio21",
        "audiffren16",
        "bargiotas21",
        "cherian26",
        "engel25",
        "hagio19",
        "laboissiere16",
        "lau26",
        "leeuwis26",
        "streepey21",
        "wang20",
    }
)


def _norm_surface(ds: str, row: Mapping[str, object]) -> str:
    """Normalize surface condition; never silently map unrecognized values to 'rigid' (C-9)."""
    s_raw = row.get("surface") or row.get("platform") or row.get("floor")
    if s_raw is not None and str(s_raw).strip() != "":
        s = str(s_raw).strip().lower()
        if s in {"firm", "rigid", "solid", "rs", "stable", "fixed"}:
            return "rigid"
        if s in {"foam", "us"}:
            return "foam"
        if s in {"wobble_board"}:
            return "wobble_board"
        if s in {"mobile", "mobile_platform"}:
            return "mobile_platform"
        if s in {"rotational", "rotational_platform"}:
            return "rotational_platform"
        return "unknown"
    if ds in _RIGID_STANDING_DEFAULT_DATASETS:
        return "rigid"
    return "unknown"


_SCREENED_HEALTHY_DATASETS: frozenset[str] = frozenset(
    {
        "aprigio21",
        "funato16",
        "hagio19",
        "laboissiere16",
        "lau26",
        "leeuwis26",
        "lions16",
        "mangalam25",
        "streepey21",
        "wang20",
    }
)


def _norm_clinical_group(ds: str, subj_row: Mapping[str, object], trial_row: Mapping[str, object]) -> str:
    """Evidence-backed clinical group mapping (SCI-04: never assigns 'healthy' via an unscreened catch-all)."""
    if ds == "boari21":
        return "parkinsons"
    if ds == "bargiotas21":
        return "parkinsonian_syndrome"
    if ds == "engel25":
        g = str(subj_row.get("group") or trial_row.get("group") or "").strip().upper()
        if g == "PD":
            return "parkinsons"
        if g in {"HC", "CONTROL", "HEALTHY"}:
            return "healthy"
        return "unknown"
    if ds == "audiffren16":
        if subj_row.get("qc_faller_label_mismatch") or trial_row.get("qc_faller_label_mismatch"):
            return "elderly_faller_label_conflict"
        fg = str(subj_row.get("folder_group") or trial_row.get("folder_group") or "").strip().lower()
        if fg == "faller":
            return "elderly_faller"
        if fg in {"nonfaller", "non_faller", "non-faller"}:
            return "elderly_nonfaller"
        return "unknown"
    if ds in {"santos16", "santos17"}:
        dis = str(subj_row.get("disability") or trial_row.get("disability") or "").strip().lower()
        return "community_adult_with_disability" if dis == "yes" else "community_adult"
    if ds == "cherian26":
        # Upstream FreeMoCap validation archive documents participants/recordings without formal health screening
        return "unknown"
    if ds in _SCREENED_HEALTHY_DATASETS:
        return "healthy"
    return "unknown"


def _build_condition_raw(
    ds: str,
    unit: Mapping[str, object],
    t_meta: Mapping[str, object],
    vision: str,
    surface: str,
) -> str:
    if ds == "boari21":
        med = str(t_meta.get("medication", "unknown")).strip().lower()
        return f"med_{med}_{surface}_{vision}"
    if ds == "funato16":
        fl = str(t_meta.get("floor", "unknown")).strip().lower()
        return f"closed_{fl}"
    if ds == "lions16":
        return f"{t_meta.get('task', 'unknown')}_{t_meta.get('platform', 'unknown')}"
    if ds == "mangalam25":
        return f"{t_meta.get('surface', 'unknown')}_{t_meta.get('task', 'unknown')}"
    if ds == "wang20":
        ccode = str(t_meta.get("condition_code") or "").strip().upper()
        if ccode == "Q1":
            return "quiet_baseline_Q1"
        if ccode == "Q2":
            return "quiet_post_perturbation_Q2"
        if ccode:
            return f"quiet_{ccode}"
    if unit.get("condition") is not None:
        return str(unit["condition"])
    if t_meta.get("condition") is not None:
        return str(t_meta["condition"])
    return f"{vision}_{surface}"


def _load_overlap_maps(root: Path) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], tuple[str, str]]]:
    """Return ``(subj_to_group, aud_trial_to_barg_trial)`` from ``catalog/participant_overlap.json`` (stable sorted IDs)."""
    reg = json.loads((root / "catalog" / "participant_overlap.json").read_text(encoding="utf-8"))
    subj_group: dict[tuple[str, str], str] = {}
    dup_trial: dict[tuple[str, str], tuple[str, str]] = {}
    idx = 1
    for entry in reg.get("confirmed_overlaps", []):
        pid = entry.get("pair_id")
        if pid != "audiffren16_bargiotas21":
            raise ValueError(
                f"Unhandled confirmed participant overlap pair_id {pid!r} in catalog/participant_overlap.json. "
                "Update _load_overlap_maps() before harmonizing."
            )
        pairs_sorted = sorted(
            entry.get("subject_pairs", []),
            key=lambda p: (str(p["audiffren16_subject"]), str(p["bargiotas21_subject"])),
        )
        for sp_pair in pairs_sorted:
            gid = f"ovl_{idx:03d}"
            idx += 1
            a_s = str(sp_pair["audiffren16_subject"])
            b_s = str(sp_pair["bargiotas21_subject"])
            subj_group[("audiffren16", a_s)] = gid
            subj_group[("bargiotas21", b_s)] = gid
            for t in sp_pair.get("trials", []):
                dup_trial[("audiffren16", str(t["audiffren16_trial"]))] = ("bargiotas21", str(t["bargiotas21_trial"]))
    return subj_group, dup_trial


def _load_subjects_for_dataset(
    con: duckdb.DuckDBPyConnection,
    ds: str,
    pdir: Path,
    manifest: Mapping[str, object],
    subj_overlap: Mapping[tuple[str, str], str],
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    """Load harmonized subject rows and lookup map ``{raw_subject_id: subject_dict}``."""
    resources = manifest["resources"]  # type: ignore[index]
    has_subj = "subjects" in resources
    tbl_name = "subjects" if has_subj else "trials"
    pq_path = pdir / str(resources[tbl_name]["path"])
    col_meta = resources[tbl_name]["columns"]
    rel = con.sql(f"SELECT * FROM read_parquet({ihds.sql_literal(pq_path)})")
    col_names = list(rel.columns)
    rows = rel.fetchall()

    # Determine height/mass column names and units (C-9: require explicit recognized length unit for height)
    h_col = next((c for c in ("height",) if c in col_names), None)
    h_unit: str | None = None
    if h_col is not None:
        raw_u = col_meta.get(h_col, {}).get("unit") if isinstance(col_meta, Mapping) else None
        if not raw_u or str(raw_u) not in UNIT_TO_M:
            raise ValueError(
                f"Dataset {ds!r} {tbl_name}.{h_col} requires an explicit recognized length unit "
                f"(got {raw_u!r}; expected one of {sorted(UNIT_TO_M)})."
            )
        h_unit = str(raw_u)
    m_col = next((c for c in ("mass", "weight", "body_mass") if c in col_names), None)
    if m_col is not None and isinstance(col_meta, Mapping):
        m_u = col_meta.get(m_col, {}).get("unit")
        if m_u is not None and str(m_u) not in {"kg"}:
            raise ValueError(f"Dataset {ds!r} {tbl_name}.{m_col} has unsupported mass unit {m_u!r} (expected 'kg').")
    if "age" in col_names and isinstance(col_meta, Mapping):
        a_u = col_meta.get("age", {}).get("unit")
        if a_u is not None and str(a_u) not in {"a", "yr", "year", "years"}:
            raise ValueError(f"Dataset {ds!r} {tbl_name}.age has unsupported age unit {a_u!r}.")
    sex_col = next((c for c in ("sex", "gender") if c in col_names), None)
    id_col = "id" if (has_subj and "id" in col_names and "subject" not in col_names) else "subject"

    by_raw: dict[str, dict[str, object]] = {}
    out_rows: list[dict[str, object]] = []
    for raw_tuple in rows:
        rec = dict(zip(col_names, raw_tuple, strict=True))
        raw_sid = str(rec[id_col])
        if raw_sid in by_raw:
            continue
        h_val = _to_float(rec.get(h_col)) if h_col else None
        if h_val is not None and h_unit is not None:
            h_val = round(h_val * UNIT_TO_M[h_unit], 4)
        m_val = _to_float(rec.get(m_col)) if m_col else None
        age_val = _to_float(rec.get("age"))
        if age_val is not None:
            age_val = float(math.floor(age_val))
        sex_val = _norm_sex(rec.get(sex_col)) if sex_col else None
        cgrp = _norm_clinical_group(ds, rec, rec)
        ovl_gid = subj_overlap.get((ds, raw_sid))
        sdict = {
            "subject_id": f"{ds}__{raw_sid}",
            "dataset": ds,
            "source_subject_id": raw_sid,
            "age_years": age_val,
            "sex": sex_val,
            "height_m": h_val,
            "mass_kg": m_val,
            "clinical_group": cgrp,
            "overlap_group_id": ovl_gid,
            "_raw": rec,
        }
        by_raw[raw_sid] = sdict
        out_rows.append({k: v for k, v in sdict.items() if k != "_raw"})
    return out_rows, by_raw


def _upstream_cutoff(
    manifest: Mapping[str, object],
    resource: str,
    mod_spec: Mapping[str, object] | None = None,
) -> float | None:
    """Resolve upstream low-pass filter cutoff (Hz) from manifest and harmonization_map spec (lowest wins)."""
    cands: list[float] = []
    rmeta = manifest["resources"].get(resource, {})  # type: ignore[union-attr]
    uf = rmeta.get("upstream_filter") if isinstance(rmeta, Mapping) else None
    if isinstance(uf, Mapping) and uf.get("applied") is True and uf.get("cutoff_hz") is not None:
        cands.append(float(uf["cutoff_hz"]))
    if isinstance(mod_spec, Mapping) and mod_spec.get("upstream_cutoff_hz") is not None:
        cands.append(float(mod_spec["upstream_cutoff_hz"]))
    return min(cands) if cands else None


def _summarize_modality_certainty(mod_spec: Mapping[str, object] | None) -> tuple[str | None, str | None, bool | None, bool | None]:
    """Return ``(axis_confidence, polarity_confidence, ml_pol_verified, ap_pol_verified)`` for one modality spec."""
    if not isinstance(mod_spec, Mapping):
        return None, None, None, None
    rank = {"verified": 3, "inferred": 2, "assumed_positive": 2, "unverified": 1}
    ap = mod_spec.get("ap") if isinstance(mod_spec.get("ap"), Mapping) else None
    ml = mod_spec.get("ml") if isinstance(mod_spec.get("ml"), Mapping) else None
    v = mod_spec.get("v") if isinstance(mod_spec.get("v"), Mapping) else None
    axes_present = [a for a in (ml, ap, v) if a is not None]
    if not axes_present:
        return None, None, None, None
    ax_vals = [str(a.get("axis_confidence") or "unverified") for a in axes_present]
    pol_vals = [str(a.get("polarity_confidence") or "unverified") for a in axes_present]
    ax_min = min(ax_vals, key=lambda x: rank.get(x, 0))
    pol_min = min(pol_vals, key=lambda x: rank.get(x, 0))
    ml_ver = (str(ml.get("polarity_confidence")) == "verified") if ml is not None else None
    ap_ver = (str(ap.get("polarity_confidence")) == "verified") if ap is not None else None
    return ax_min, pol_min, ml_ver, ap_ver


def _build_slice_mask(
    arr_dict: Mapping[str, np.ndarray],
    *,
    grain: str,
    ep_sf: int | None,
    ep_ef: int | None,
    time_scale: float,
    ws: float | None,
    we: float | None,
    drop_trailing_samples: int = 0,
) -> slice | np.ndarray:
    """Module-level trial/epoch mask helper (eliminates B023 closures and L-1/L-2 hardcoded checks)."""
    if grain == "epoch" and ep_sf is not None and ep_ef is not None:
        frames = arr_dict["frame"]
        return (frames >= ep_sf) & (frames < ep_ef)
    t_s = arr_dict["time"] * time_scale
    if drop_trailing_samples > 0 and len(t_s) > drop_trailing_samples:
        m = np.ones(len(t_s), dtype=bool)
        m[-drop_trailing_samples:] = False
        if ws is not None and we is not None:
            m &= (t_s >= ws - 1e-9) & (t_s <= we + 1e-9)
        return m
    if ws is not None and we is not None:
        return (t_s >= ws - 1e-9) & (t_s <= we + 1e-9)
    return slice(None)


def _extract_force_axis(
    raw_d: Mapping[str, np.ndarray],
    mask: slice | np.ndarray,
    ax_spec: Mapping[str, object],
) -> np.ndarray:
    """Module-level GRF channel extractor (eliminates B023 closure warnings)."""
    if "cols" in ax_spec:
        cols_list = [str(c) for c in ax_spec["cols"]]  # type: ignore[union-attr]
        s_arr = np.zeros_like(raw_d[cols_list[0]][mask], dtype=np.float64)
        for c in cols_list:
            s_arr = s_arr + raw_d[c][mask]
    else:
        s_arr = raw_d[str(ax_spec["col"])][mask]
    return np.asarray(s_arr, dtype=np.float64) * float(ax_spec["net_sign"])  # type: ignore[arg-type]


def _verify_and_hash_consumed_resource(
    ds: str,
    pdir: Path,
    resources: Mapping[str, object],
    res_name: str,
    verified_hashes: dict[str, str],
) -> Path:
    """Verify a consumed public-export Parquet against its manifest SHA-256 before reading it (Audit #4)."""
    rm = resources.get(res_name)
    if not isinstance(rm, Mapping) or not rm.get("path"):
        raise ValueError(f"Public export for {ds!r} is missing required resource {res_name!r} in metadata.json.")
    rel_path = str(rm["path"])
    pq_p = (pdir / rel_path).resolve()
    pdir_res = pdir.resolve()
    try:
        pq_p.relative_to(pdir_res)
    except ValueError as exc:
        raise ValueError(f"Unsafe resource path {rel_path!r} for {ds}.{res_name}") from exc
    if not pq_p.is_file():
        raise FileNotFoundError(f"Missing consumed Parquet for {ds}.{res_name}: {pq_p}")
    if res_name in verified_hashes:
        return pq_p
    declared_sha = rm.get("sha256")
    if not isinstance(declared_sha, str) or not declared_sha.strip():
        raise ValueError(f"Public export manifest for {ds}.{res_name} lacks a declared sha256 digest.")
    actual_sha = _sha256_file(pq_p)
    if actual_sha.lower() != declared_sha.strip().lower():
        raise ValueError(
            f"Consumed Parquet checksum mismatch for {ds}.{res_name} ({pq_p.name}): "
            f"actual={actual_sha} != manifest={declared_sha}"
        )
    verified_hashes[res_name] = actual_sha
    return pq_p


def _cop_com_best_lag(
    cop_ap: np.ndarray,
    com_ap: np.ndarray,
    fs_hz: float,
    *,
    max_lag_s: float = 2.0,
) -> tuple[float | None, float | None, float | None]:
    """Return ``(best_lag_s, r0, r_best)`` maximizing ``corr(cop_ap[t + lag], com_ap[t])``.

    Positive lag means CoM leads COP on the nominal clock (e.g., upstream leading frame drops
    renumbered from 0); negative lag means CoM lags COP (e.g., unsynchronized optical capture).
    """
    n = min(len(cop_ap), len(com_ap))
    if n < 100 or fs_hz <= 0.0:
        return None, None, None
    x = np.asarray(cop_ap[:n], dtype=np.float64)
    y = np.asarray(com_ap[:n], dtype=np.float64)
    x = x - float(np.mean(x))
    y = y - float(np.mean(y))
    if float(np.std(x)) <= 0.0 or float(np.std(y)) <= 0.0:
        return None, None, None
    max_lag = min(int(round(max_lag_s * fs_hz)), n // 4)
    if max_lag < 1:
        r0 = float(np.corrcoef(x, y)[0, 1])
        return (0.0, r0, r0) if math.isfinite(r0) else (None, None, None)

    cc = scipy_signal.correlate(x, y, mode="full", method="fft")
    px = np.concatenate(([0.0], np.cumsum(x)))
    px2 = np.concatenate(([0.0], np.cumsum(x * x)))
    py = np.concatenate(([0.0], np.cumsum(y)))
    py2 = np.concatenate(([0.0], np.cumsum(y * y)))

    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
    sx_s = np.maximum(0, lags)
    sx_e = np.minimum(n, n + lags)
    sy_s = np.maximum(0, -lags)
    sy_e = np.minimum(n, n - lags)
    m = (sx_e - sx_s).astype(np.float64)

    sum_x = px[sx_e] - px[sx_s]
    sum_x2 = px2[sx_e] - px2[sx_s]
    sum_y = py[sy_e] - py[sy_s]
    sum_y2 = py2[sy_e] - py2[sy_s]

    var_x = np.maximum(0.0, sum_x2 - (sum_x * sum_x) / m)
    var_y = np.maximum(0.0, sum_y2 - (sum_y * sum_y) / m)
    denom = np.sqrt(var_x * var_y)
    cov = cc[(n - 1) + lags] - (sum_x * sum_y) / m
    r_vals = np.where(denom > 0.0, np.clip(cov / np.where(denom > 0.0, denom, 1.0), -1.0, 1.0), np.nan)

    r0 = float(r_vals[max_lag])
    if not math.isfinite(r0):
        return None, None, None
    if not np.any(np.isfinite(r_vals)):
        return None, None, None
    best_idx = int(np.nanargmax(r_vals))
    best_r = float(r_vals[best_idx])
    best_lag_s = float(lags[best_idx]) / float(fs_hz)
    return best_lag_s, r0, best_r


def _align_series_to_grid(
    arr: np.ndarray,
    t_arr: np.ndarray,
    t_grid: np.ndarray,
    *,
    demean: bool,
) -> np.ndarray:
    """Align a filtered/resampled uniform series onto physical target timestamps ``t_grid``."""
    if len(arr) == len(t_grid) and np.allclose(t_arr, t_grid, atol=1e-6, rtol=0.0):
        out = arr.copy()
    else:
        # Check if t_grid is an exact contiguous slice of t_arr
        dt = float(t_arr[1] - t_arr[0]) if len(t_arr) >= 2 else 0.0
        idx0 = int(round((float(t_grid[0]) - float(t_arr[0])) / dt)) if dt > 0 else -1
        if (
            0 <= idx0
            and idx0 + len(t_grid) <= len(t_arr)
            and np.allclose(t_arr[idx0 : idx0 + len(t_grid)], t_grid, atol=1e-6, rtol=0.0)
        ):
            out = arr[idx0 : idx0 + len(t_grid)].copy()
        else:
            cs = interpolate.CubicSpline(t_arr, arr, bc_type="natural")
            out = np.asarray(cs(t_grid), dtype=np.float64)
    if demean:
        out = sp.demean_signal(out)
    return out


def _fsync_dir(directory: Path) -> None:
    for child in directory.iterdir():
        if child.is_file():
            try:
                with child.open("rb") as fh:
                    os.fsync(fh.fileno())
            except OSError:
                pass
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _process_channel(
    arr: np.ndarray,
    *,
    fs_in: float,
    demean: bool,
    upstream_cutoff_hz: float | None,
    config: HarmonizationConfig,
) -> tuple[np.ndarray, bool, str, bool]:
    """Demean -> zero-phase LPF (if needed) -> polyphase resample to target_fs_hz."""
    x = sp.demean_signal(arr) if demean else np.asarray(arr, dtype=np.float64).copy()
    x, lpf_applied, lpf_note = sp.lowpass_signal(
        x,
        fs_in,
        cutoff_hz=config.lpf_cutoff_hz,
        method=config.lpf_method,
        order=config.lpf_order,
        upstream_cutoff_hz=upstream_cutoff_hz,
        skip_if_already_filtered=config.skip_lpf_if_already_filtered,
        skip_if_near_nyquist=True,
    )
    x, resampled = sp.resample_poly_signal(x, fs_in, config.target_fs_hz)
    return x, lpf_applied, lpf_note, resampled


def _load_grouped_modality(
    con: duckdb.DuckDBPyConnection,
    pq_path: Path,
    *,
    key_col: str,
    order_col: str,
    value_cols: Sequence[str],
    where_sql: str | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Load a modality Parquet table once into per-trial contiguous float64 NumPy arrays."""
    sel_cols = [key_col, order_col, *value_cols]
    sel_sql = ", ".join(ihds.sql_identifier(c) for c in sel_cols)
    w_clause = f" WHERE {where_sql}" if where_sql else ""
    q = (
        f"SELECT {sel_sql} FROM read_parquet({ihds.sql_literal(pq_path)}){w_clause} "
        f"ORDER BY {ihds.sql_identifier(key_col)}, {ihds.sql_identifier(order_col)}"
    )
    tbl = con.sql(q).fetchnumpy()
    keys = tbl[key_col]
    n = len(keys)
    if n == 0:
        return {}
    # Find trial group boundaries in one vectorized pass
    boundaries = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [n]])
    grouped: dict[str, dict[str, np.ndarray]] = {}
    for s, e in zip(starts, ends, strict=True):
        k = str(keys[s])
        sub: dict[str, np.ndarray] = {}
        for c in (order_col, *value_cols):
            raw_slice = tbl[c][s:e]
            if np.ma.isMaskedArray(raw_slice):
                sub[c] = np.asarray(np.ma.filled(raw_slice.astype(np.float64), np.nan), dtype=np.float64)
            else:
                sub[c] = np.asarray(raw_slice, dtype=np.float64)
        grouped[k] = sub
    return grouped


def run_harmonization(
    *,
    public_exports_root: Path | None = None,
    out_dir: Path | None = None,
    config: HarmonizationConfig | None = None,
    datasets: Sequence[str] | None = None,
    harmonization_map_path: Path | None = None,
    allow_empty: bool = False,
) -> tuple[Path, dict[str, object]]:
    """Run the Phase H2 harmonization pipeline across the 17 eligible public-export datasets."""
    cfg = config or HarmonizationConfig()
    root = ihds.repo_root()
    pub_root = Path(public_exports_root) if public_exports_root is not None else root / "data" / "public_exports"
    target_dir = Path(out_dir) if out_dir is not None else root / "data" / "harmonized"
    hmap_path = Path(harmonization_map_path) if harmonization_map_path is not None else root / "catalog" / "harmonization_map.json"
    hmap_doc = json.loads(hmap_path.read_text(encoding="utf-8"))
    hmap_sha = _sha256_file(hmap_path)
    hmap_datasets: Mapping[str, Mapping[str, object]] = hmap_doc["harmonized_datasets"]

    requested = list(datasets) if datasets is not None else list(hmap_datasets.keys())
    unknown = [d for d in requested if d not in hmap_datasets]
    if unknown:
        raise ValueError(f"Unknown or non-harmonized dataset IDs: {unknown}")

    subj_overlap, dup_trial_map = _load_overlap_maps(root)

    stage_dir = target_dir.parent / f".{target_dir.name}.h2_stage.{os.getpid()}"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    try:
        # Prepare streaming DuckDB tables for harmonized signals
        if cfg.write_signals:
            con.execute(
                "CREATE TABLE cop_signals (record_id VARCHAR, sample BIGINT, time DOUBLE, "
                "cop_ml DOUBLE, cop_ap DOUBLE, cogv_ml DOUBLE, cogv_ap DOUBLE)"
            )
            con.execute(
                "CREATE TABLE com_signals (record_id VARCHAR, sample BIGINT, time DOUBLE, "
                "com_ml DOUBLE, com_ap DOUBLE, com_v DOUBLE)"
            )
            con.execute(
                "CREATE TABLE grf_signals (record_id VARCHAR, sample BIGINT, time DOUBLE, "
                "grf_ml DOUBLE, grf_ap DOUBLE, grf_v DOUBLE)"
            )

        all_subjects: list[dict[str, object]] = []
        all_records: list[dict[str, object]] = []
        all_features: list[dict[str, object]] = []
        physics_summary: dict[str, dict[str, object]] = {}
        admitted_datasets: list[str] = []
        skipped_datasets: dict[str, str] = {}
        contributing_datasets: set[str] = set()
        input_lineage: dict[str, dict[str, object]] = {}

        for ds in requested:
            hspec = hmap_datasets[ds]
            native_fs = float(hspec["native_fs_hz"])
            mod_rates = [
                float(hspec[m].get("native_fs_hz", native_fs))
                for m in ("cop", "com", "grf")
                if isinstance(hspec.get(m), Mapping)
            ]
            max_mod_fs = max(mod_rates) if mod_rates else native_fs
            if max_mod_fs < cfg.min_fs_hz:
                skipped_datasets[ds] = f"all modality sampling rates ({max_mod_fs:g} Hz) < min_fs_hz ({cfg.min_fs_hz:g})"
                continue
            pdir = pub_root / ds
            mpath = pdir / "metadata.json"
            if not mpath.is_file():
                raise FileNotFoundError(f"Public export missing for {ds}: {pdir}")
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            if manifest.get("dataset") != ds:
                raise ValueError(
                    f"Public export manifest dataset mismatch for directory {ds!r}: "
                    f"expected dataset={ds!r}, got {manifest.get('dataset')!r}"
                )
            if manifest.get("release_tier") != "public_export":
                raise RuntimeError(f"Expected release_tier='public_export' for {ds}, got {manifest.get('release_tier')!r}")
            admitted_datasets.append(ds)

            resources = manifest["resources"]
            verified_hashes: dict[str, str] = {}
            if "subjects" in resources:
                _verify_and_hash_consumed_resource(ds, pdir, resources, "subjects", verified_hashes)
            trials_pq = _verify_and_hash_consumed_resource(ds, pdir, resources, "trials", verified_hashes)

            ds_subjs, subj_by_raw = _load_subjects_for_dataset(con, ds, pdir, manifest, subj_overlap)

            grain = str(hspec["grain"])
            time_unit = str(hspec.get("time_unit", "s"))
            time_scale = 0.001 if time_unit == "ms" else 1.0
            trial_overrides = hspec.get("trial_overrides") if isinstance(hspec.get("trial_overrides"), Mapping) else {}

            # Load trial/epoch schedule
            t_rel = con.sql(f"SELECT * FROM read_parquet({ihds.sql_literal(trials_pq)})")
            t_cols = list(t_rel.columns)
            t_cols_set = set(t_cols)
            t_rows_raw = t_rel.fetchall()
            trials_by_id = {str(r[t_cols.index("trial")]): dict(zip(t_cols, r, strict=True)) for r in t_rows_raw}

            if grain == "epoch":
                ep_pq = _verify_and_hash_consumed_resource(ds, pdir, resources, "epochs", verified_hashes)
                e_rel = con.sql(f"SELECT * FROM read_parquet({ihds.sql_literal(ep_pq)}) ORDER BY trial, start_frame")
                e_cols = list(e_rel.columns)
                e_rows_raw = e_rel.fetchall()
                work_units = [dict(zip(e_cols, r, strict=True)) for r in e_rows_raw]
            else:
                work_units = [trials_by_id[k] for k in sorted(trials_by_id)]

            # Pre-load modality arrays per dataset (avoids N-trial repeated Parquet scans!)
            cop_spec = hspec.get("cop") if isinstance(hspec.get("cop"), Mapping) else None
            com_spec = hspec.get("com") if isinstance(hspec.get("com"), Mapping) else None
            grf_spec = hspec.get("grf") if isinstance(hspec.get("grf"), Mapping) else None

            # Audit #4: require every configured QC / availability column to actually exist on trials
            for mod_label, m_spec in (("cop", cop_spec), ("com", com_spec), ("grf", grf_spec)):
                if not m_spec:
                    continue
                vcol = m_spec.get("valid_flag_col")
                if vcol:
                    if str(vcol) not in t_cols_set:
                        raise ValueError(f"Configured {mod_label} QC column {vcol!r} missing from {ds}.trials")
                elif "qc_recommended_include" not in t_cols_set:
                    raise ValueError(f"Required QC column 'qc_recommended_include' missing from {ds}.trials")
                acol = m_spec.get("availability_col")
                if acol and str(acol) not in t_cols_set:
                    raise ValueError(f"Configured {mod_label} availability column {acol!r} missing from {ds}.trials")

            cop_ax_c, cop_pol_c, cop_ml_ver, cop_ap_ver = _summarize_modality_certainty(cop_spec)
            com_ax_c, com_pol_c, com_ml_ver, com_ap_ver = _summarize_modality_certainty(com_spec)
            grf_ax_c, grf_pol_c, grf_ml_ver, grf_ap_ver = _summarize_modality_certainty(grf_spec)

            cop_data: dict[str, dict[str, np.ndarray]] = {}
            com_data: dict[str, dict[str, np.ndarray]] = {}
            grf_data: dict[str, dict[str, np.ndarray]] = {}

            # Determine which tables/columns to load
            needed_by_res: dict[str, set[str]] = {}
            if cop_spec:
                r = str(cop_spec["resource"])
                if cop_spec.get("derived") == "kistler_9281b_8ch":
                    needed_by_res.setdefault(r, set()).update(["fx12", "fx34", "fy14", "fy23", "fz1", "fz2", "fz3", "fz4"])
                elif cop_spec.get("derived") == "motek_y_up_moments":
                    needed_by_res.setdefault(r, set()).update(["fp1_for_x", "fp1_for_y", "fp1_for_z", "fp1_mom_x", "fp1_mom_y", "fp1_mom_z"])
                else:
                    for ax in ("ml", "ap"):
                        if isinstance(cop_spec.get(ax), Mapping):
                            needed_by_res.setdefault(r, set()).add(str(cop_spec[ax]["col"]))
            if com_spec:
                r = str(com_spec["resource"])
                for ax in ("ml", "ap", "v"):
                    needed_by_res.setdefault(r, set()).add(str(com_spec[ax]["col"]))
            if grf_spec:
                r = str(grf_spec["resource"])
                for ax in ("ml", "ap", "v"):
                    ax_s = grf_spec.get(ax)
                    if isinstance(ax_s, Mapping):
                        if "col" in ax_s:
                            needed_by_res.setdefault(r, set()).add(str(ax_s["col"]))
                        elif "cols" in ax_s:
                            needed_by_res.setdefault(r, set()).update(str(c) for c in ax_s["cols"])

            loaded_res: dict[str, dict[str, dict[str, np.ndarray]]] = {}
            for rname, vcols in needed_by_res.items():
                pq_p = _verify_and_hash_consumed_resource(ds, pdir, resources, rname, verified_hashes)
                where_sql = "tracker = 'qualisys'" if (ds == "cherian26" and rname == "com") else None
                order_col = "frame" if (ds == "cherian26" and rname == "com") else "time"
                loaded_res[rname] = _load_grouped_modality(
                    con, pq_p, key_col="trial", order_col=order_col, value_cols=sorted(vcols), where_sql=where_sql
                )

            if cop_spec:
                cop_data = loaded_res[str(cop_spec["resource"])]
            if com_spec:
                com_data = loaded_res[str(com_spec["resource"])]
            if grf_spec:
                grf_data = loaded_res[str(grf_spec["resource"])]

            cop_up_fc = _upstream_cutoff(manifest, str(cop_spec["resource"]), cop_spec) if cop_spec else None
            com_up_fc = _upstream_cutoff(manifest, str(com_spec["resource"]), com_spec) if com_spec else None
            grf_up_fc = _upstream_cutoff(manifest, str(grf_spec["resource"]), grf_spec) if grf_spec else None
            cop_centered_upstream = bool(cop_spec.get("mean_removed_upstream", False)) if cop_spec else False

            ds_cop_batches: list[pa.Table] = []
            ds_com_batches: list[pa.Table] = []
            ds_grf_batches: list[pa.Table] = []
            ds_grf_v_medians: list[float] = []
            ds_cop_com_ap_corrs: list[float] = []
            ds_cop_com_ml_corrs: list[float] = []
            ds_cop_com_lags: list[float] = []
            ds_skip_reasons: Counter[str] = Counter()
            com_cop_synchronized = bool(hspec.get("com_cop_synchronized", True))
            ds_included_count = 0
            ds_skipped_count = 0

            # Resolve trial->subject FK column from manifest (e.g. boari21 uses 'id' -> subjects.id)
            t_subj_col = "subject"
            for fk in resources["trials"].get("foreign_keys", []):
                if fk.get("ref_table") == "subjects" and fk.get("columns"):
                    t_subj_col = str(fk["columns"][0])
                    break

            for unit in work_units:
                trial_id = str(unit["trial"])
                t_meta = trials_by_id[trial_id]
                raw_sid = str(t_meta[t_subj_col])
                s_meta = subj_by_raw[raw_sid]
                if grain == "epoch":
                    cond_tag = str(unit["condition"])
                    record_id = f"{ds}__{trial_id}__{cond_tag}"
                else:
                    record_id = f"{ds}__{trial_id}"

                # Modality-aware QC + table-presence eligibility check (H-6 / Audit #4: no silent True defaults)
                qc_inc = bool(t_meta["qc_recommended_include"]) if "qc_recommended_include" in t_cols_set else False
                cop_ok = bool(cop_spec) and (trial_id in cop_data) and (
                    bool(t_meta[str(cop_spec["valid_flag_col"])])
                    if (cop_spec and cop_spec.get("valid_flag_col"))
                    else qc_inc
                )
                com_ok = bool(com_spec) and (trial_id in com_data) and (
                    bool(t_meta[str(com_spec["valid_flag_col"])])
                    if (com_spec and com_spec.get("valid_flag_col"))
                    else qc_inc
                )
                if com_spec and com_spec.get("availability_col"):
                    com_ok = com_ok and bool(t_meta[str(com_spec["availability_col"])])
                grf_ok = bool(grf_spec) and (trial_id in grf_data) and (
                    bool(t_meta[str(grf_spec["valid_flag_col"])])
                    if (grf_spec and grf_spec.get("valid_flag_col"))
                    else qc_inc
                )
                if not (cop_ok or com_ok or grf_ok):
                    ds_skipped_count += 1
                    ds_skip_reasons["qc_or_missing_modality"] += 1
                    continue

                # Window bounds (aprigio21 / leeuwis26 qc_window or cherian26 epoch frame slice)
                ws = _to_float(t_meta.get("qc_window_start_s"))
                we = _to_float(t_meta.get("qc_window_end_s"))
                ep_sf = int(unit["start_frame"]) if grain == "epoch" else None
                ep_ef = int(unit["end_frame"]) if grain == "epoch" else None
                t_ov = trial_overrides.get(trial_id) if isinstance(trial_overrides.get(trial_id), Mapping) else {}
                drop_trail = int(t_ov.get("drop_trailing_samples", 0))

                # --- 1. Process COP ---
                cop_ml_h: np.ndarray | None = None
                cop_ap_h: np.ndarray | None = None
                cop_t_h: np.ndarray | None = None
                cop_lpf_note = "not_applicable"
                raw_cop_mean_ml: float | None = None
                raw_cop_mean_ap: float | None = None
                cop_fs_in = float(cop_spec.get("native_fs_hz", native_fs)) if cop_spec else native_fs
                if cop_ok and cop_spec and cop_fs_in < cfg.min_fs_hz:
                    cop_ok = False
                    ds_skip_reasons["cop_below_min_fs"] += 1
                if cop_ok and cop_spec:
                    raw_d = cop_data[trial_id]
                    mask = _build_slice_mask(
                        raw_d,
                        grain=grain,
                        ep_sf=ep_sf,
                        ep_ef=ep_ef,
                        time_scale=time_scale,
                        ws=ws,
                        we=we,
                        drop_trailing_samples=drop_trail,
                    )
                    t_cop_raw = (raw_d["time"][mask] * time_scale) if "time" in raw_d else (np.arange(int(np.sum(mask)), dtype=np.float64) / cop_fs_in)
                    n_raw = len(t_cop_raw)
                    if (n_raw / cop_fs_in) < cfg.min_duration_s:
                        cop_ok = False
                        ds_skip_reasons["cop_short_duration"] += 1
                    else:
                        try:
                            if cop_spec.get("derived") == "kistler_9281b_8ch":
                                cx, cy, _, _, _ = sp.derive_cop_kistler_8ch(
                                    raw_d["fx12"][mask], raw_d["fx34"][mask], raw_d["fy14"][mask], raw_d["fy23"][mask],
                                    raw_d["fz1"][mask], raw_d["fz2"][mask], raw_d["fz3"][mask], raw_d["fz4"][mask],
                                    a_mm=float(cop_spec["a_mm"]), b_mm=float(cop_spec["b_mm"]), az0_mm=float(cop_spec["az0_mm"]),
                                )
                                ml_raw = cy * float(cop_spec["ml"]["net_sign"])
                                ap_raw = cx * float(cop_spec["ap"]["net_sign"])
                            elif cop_spec.get("derived") == "motek_y_up_moments":
                                cx_m, cz_m = sp.derive_cop_motek_y_up(
                                    raw_d["fp1_for_x"][mask], raw_d["fp1_for_y"][mask], raw_d["fp1_for_z"][mask],
                                    raw_d["fp1_mom_x"][mask], raw_d["fp1_mom_y"][mask], raw_d["fp1_mom_z"][mask],
                                )
                                ml_raw = cz_m * 1000.0 * float(cop_spec["ml"]["net_sign"])
                                ap_raw = cx_m * 1000.0 * float(cop_spec["ap"]["net_sign"])
                            else:
                                scale = UNIT_TO_MM[str(cop_spec["source_unit"])]
                                ap_sign = float(cop_spec["ap"]["net_sign"])
                                ml_sign = float(cop_spec["ml"]["net_sign"]) if isinstance(cop_spec.get("ml"), Mapping) else 1.0
                                subj_ovs = cop_spec.get("subject_overrides")
                                if isinstance(subj_ovs, Mapping) and raw_sid in subj_ovs and isinstance(subj_ovs[raw_sid], Mapping):
                                    ov = subj_ovs[raw_sid]
                                    if "ap_sign_multiplier" in ov:
                                        ap_sign *= float(ov["ap_sign_multiplier"])
                                    if "ml_sign_multiplier" in ov:
                                        ml_sign *= float(ov["ml_sign_multiplier"])
                                ap_raw = raw_d[str(cop_spec["ap"]["col"])][mask] * scale * ap_sign
                                if isinstance(cop_spec.get("ml"), Mapping):
                                    ml_raw = raw_d[str(cop_spec["ml"]["col"])][mask] * scale * ml_sign
                                else:
                                    ml_raw = None
                        except (ValueError, RuntimeError):
                            cop_ok = False
                            ds_skip_reasons["cop_derivation_error"] += 1
                            ap_raw = None  # type: ignore[assignment]
                            ml_raw = None

                        if cop_ok:
                            if not np.all(np.isfinite(ap_raw)) or (ml_raw is not None and not np.all(np.isfinite(ml_raw))):
                                cop_ok = False
                                ds_skip_reasons["cop_non_finite"] += 1
                            else:
                                # SCI-02: never fabricate absolute raw COP means for upstream-centered datasets (e.g. boari21)
                                if not cop_centered_upstream:
                                    raw_cop_mean_ap = float(np.mean(ap_raw))
                                    raw_cop_mean_ml = float(np.mean(ml_raw)) if ml_raw is not None else None
                                cop_ap_h, _, cop_lpf_note, _ = _process_channel(
                                    ap_raw, fs_in=cop_fs_in, demean=cfg.demean_cop, upstream_cutoff_hz=cop_up_fc, config=cfg
                                )
                                if ml_raw is not None:
                                    cop_ml_h, _, _, _ = _process_channel(
                                        ml_raw, fs_in=cop_fs_in, demean=cfg.demean_cop, upstream_cutoff_hz=cop_up_fc, config=cfg
                                    )
                                cop_t_h = float(t_cop_raw[0]) + np.arange(len(cop_ap_h), dtype=np.float64) / cfg.target_fs_hz

                # --- 2. Process CoM ---
                com_ml_h: np.ndarray | None = None
                com_ap_h: np.ndarray | None = None
                com_v_h: np.ndarray | None = None
                com_t_h: np.ndarray | None = None
                com_lpf_note = "not_applicable"
                com_fs_in = float(com_spec.get("native_fs_hz", native_fs)) if com_spec else native_fs
                if com_ok and com_spec and com_fs_in < cfg.min_fs_hz:
                    com_ok = False
                    ds_skip_reasons["com_below_min_fs"] += 1
                if com_ok and com_spec:
                    raw_d = com_data[trial_id]
                    mask = _build_slice_mask(
                        raw_d,
                        grain=grain,
                        ep_sf=ep_sf,
                        ep_ef=ep_ef,
                        time_scale=time_scale,
                        ws=ws,
                        we=we,
                        drop_trailing_samples=drop_trail,
                    )
                    n_raw = int(np.sum(mask)) if isinstance(mask, np.ndarray) else len(raw_d[next(iter(raw_d))])
                    t_com_raw = (raw_d["time"][mask] * time_scale) if "time" in raw_d else (np.arange(n_raw, dtype=np.float64) / com_fs_in)
                    if (n_raw / com_fs_in) < cfg.min_duration_s:
                        com_ok = False
                        ds_skip_reasons["com_short_duration"] += 1
                    else:
                        scale = UNIT_TO_MM[str(com_spec["source_unit"])]
                        ml_raw = raw_d[str(com_spec["ml"]["col"])][mask] * scale * float(com_spec["ml"]["net_sign"])
                        ap_raw = raw_d[str(com_spec["ap"]["col"])][mask] * scale * float(com_spec["ap"]["net_sign"])
                        v_raw = raw_d[str(com_spec["v"]["col"])][mask] * scale * float(com_spec["v"]["net_sign"])
                        if not (np.all(np.isfinite(ml_raw)) and np.all(np.isfinite(ap_raw)) and np.all(np.isfinite(v_raw))):
                            com_ok = False
                            ds_skip_reasons["com_non_finite"] += 1
                        else:
                            if ds == "engel25":
                                th = math.radians(7.5)
                                r_pitch = np.array(
                                    [[1.0, 0.0, 0.0], [0.0, math.cos(th), -math.sin(th)], [0.0, math.sin(th), math.cos(th)]],
                                    dtype=np.float64,
                                )
                                rotated = sp.rotate_axes(np.column_stack([ml_raw, ap_raw, v_raw]), matrix=r_pitch)
                                ml_raw, ap_raw, v_raw = rotated[:, 0], rotated[:, 1], rotated[:, 2]
                            com_ml_h, _, com_lpf_note, _ = _process_channel(
                                ml_raw, fs_in=com_fs_in, demean=cfg.demean_com, upstream_cutoff_hz=com_up_fc, config=cfg
                            )
                            com_ap_h, _, _, _ = _process_channel(
                                ap_raw, fs_in=com_fs_in, demean=cfg.demean_com, upstream_cutoff_hz=com_up_fc, config=cfg
                            )
                            com_v_h, _, _, _ = _process_channel(
                                v_raw, fs_in=com_fs_in, demean=cfg.demean_com, upstream_cutoff_hz=com_up_fc, config=cfg
                            )
                            com_t_h = float(t_com_raw[0]) + np.arange(len(com_ap_h), dtype=np.float64) / cfg.target_fs_hz

                # --- 3. Process GRF ---
                grf_ml_h: np.ndarray | None = None
                grf_ap_h: np.ndarray | None = None
                grf_v_h: np.ndarray | None = None
                grf_t_h: np.ndarray | None = None
                grf_lpf_note = "not_applicable"
                raw_grf_mean_ml: float | None = None
                raw_grf_mean_ap: float | None = None
                grf_fs_in = float(grf_spec.get("native_fs_hz", native_fs)) if grf_spec else native_fs
                if grf_ok and grf_spec and grf_fs_in < cfg.min_fs_hz:
                    grf_ok = False
                    ds_skip_reasons["grf_below_min_fs"] += 1
                if grf_ok and grf_spec:
                    raw_d = grf_data[trial_id]
                    mask = _build_slice_mask(
                        raw_d,
                        grain=grain,
                        ep_sf=ep_sf,
                        ep_ef=ep_ef,
                        time_scale=time_scale,
                        ws=ws,
                        we=we,
                        drop_trailing_samples=drop_trail,
                    )
                    t_grf_raw = (raw_d["time"][mask] * time_scale) if "time" in raw_d else (np.arange(int(np.sum(mask)), dtype=np.float64) / grf_fs_in)
                    n_raw = len(t_grf_raw)
                    if (n_raw / grf_fs_in) < cfg.min_duration_s:
                        grf_ok = False
                        ds_skip_reasons["grf_short_duration"] += 1
                    else:
                        v_raw = _extract_force_axis(raw_d, mask, grf_spec["v"])  # type: ignore[arg-type]
                        ml_raw = _extract_force_axis(raw_d, mask, grf_spec["ml"]) if isinstance(grf_spec.get("ml"), Mapping) else None
                        ap_raw = _extract_force_axis(raw_d, mask, grf_spec["ap"]) if isinstance(grf_spec.get("ap"), Mapping) else None
                        if not np.all(np.isfinite(v_raw)):
                            grf_ok = False
                            ds_skip_reasons["grf_non_finite"] += 1
                        else:
                            # Vertical GRF is NEVER demeaned!
                            grf_v_h, _, grf_lpf_note, _ = _process_channel(
                                v_raw, fs_in=grf_fs_in, demean=False, upstream_cutoff_hz=grf_up_fc, config=cfg
                            )
                            med_v = float(np.median(grf_v_h))
                            if med_v <= 50.0:
                                # H-6: drop GRF on this trial with recorded skip reason instead of aborting whole run
                                grf_ok = False
                                grf_v_h = None
                                ds_skip_reasons["grf_vertical_polarity_or_unload"] += 1
                            else:
                                ds_grf_v_medians.append(med_v)
                                if ml_raw is not None and np.all(np.isfinite(ml_raw)):
                                    raw_grf_mean_ml = float(np.mean(ml_raw))
                                    grf_ml_h, _, _, _ = _process_channel(
                                        ml_raw, fs_in=grf_fs_in, demean=cfg.demean_horizontal_grf, upstream_cutoff_hz=grf_up_fc, config=cfg
                                    )
                                if ap_raw is not None and np.all(np.isfinite(ap_raw)):
                                    raw_grf_mean_ap = float(np.mean(ap_raw))
                                    grf_ap_h, _, _, _ = _process_channel(
                                        ap_raw, fs_in=grf_fs_in, demean=cfg.demean_horizontal_grf, upstream_cutoff_hz=grf_up_fc, config=cfg
                                    )
                                grf_t_h = float(t_grf_raw[0]) + np.arange(len(grf_v_h), dtype=np.float64) / cfg.target_fs_hz

                if not (
                    (cop_ok and cop_ap_h is not None)
                    or (com_ok and com_ap_h is not None)
                    or (grf_ok and grf_v_h is not None)
                ):
                    ds_skipped_count += 1
                    continue

                # SCI-01 / Audit #10: Align paired COP and kinematic CoM (and GRF when co-present) onto their common
                # physical time support [max(t_start), min(t_end)] so staggered source clocks (e.g.
                # mangalam25 COP t0=0.001 s vs CoM t0=0.010 s) share exact physical sample timestamps
                # and are re-demeaned over the exact retained common window.
                # NEVER silently index-pair streams whose physical overlap fails min_duration_s!
                cop_com_aligned = False
                if cop_ok and com_ok and cop_ap_h is not None and com_ap_h is not None and cop_t_h is not None and com_t_h is not None:
                    t_start_c = max(float(cop_t_h[0]), float(com_t_h[0]))
                    t_end_c = min(float(cop_t_h[-1]), float(com_t_h[-1]))
                    n_common = (
                        int(math.floor((t_end_c - t_start_c) * cfg.target_fs_hz + 1e-6)) + 1
                        if t_end_c > t_start_c
                        else 0
                    )
                    if n_common >= 2 and (n_common / cfg.target_fs_hz) >= cfg.min_duration_s:
                        t_grid = t_start_c + np.arange(n_common, dtype=np.float64) / cfg.target_fs_hz
                        # Guard tiny floating-point endpoint overshoot above t_end_c
                        while len(t_grid) > 2 and (t_grid[-1] > float(cop_t_h[-1]) + 1e-9 or t_grid[-1] > float(com_t_h[-1]) + 1e-9):
                            t_grid = t_grid[:-1]
                        if (len(t_grid) / cfg.target_fs_hz) >= cfg.min_duration_s:
                            cop_ap_h = _align_series_to_grid(cop_ap_h, cop_t_h, t_grid, demean=cfg.demean_cop)
                            if cop_ml_h is not None:
                                cop_ml_h = _align_series_to_grid(cop_ml_h, cop_t_h, t_grid, demean=cfg.demean_cop)
                            com_ap_h = _align_series_to_grid(com_ap_h, com_t_h, t_grid, demean=cfg.demean_com)
                            if com_ml_h is not None:
                                com_ml_h = _align_series_to_grid(com_ml_h, com_t_h, t_grid, demean=cfg.demean_com)
                            if com_v_h is not None:
                                com_v_h = _align_series_to_grid(com_v_h, com_t_h, t_grid, demean=cfg.demean_com)
                            cop_t_h = t_grid
                            com_t_h = t_grid
                            cop_com_aligned = True
                            if grf_ok and grf_v_h is not None and grf_t_h is not None:
                                if float(grf_t_h[0]) <= float(t_grid[0]) + 1e-6 and float(grf_t_h[-1]) >= float(t_grid[-1]) - 1e-6:
                                    grf_v_h = _align_series_to_grid(grf_v_h, grf_t_h, t_grid, demean=False)
                                    if grf_ml_h is not None:
                                        grf_ml_h = _align_series_to_grid(grf_ml_h, grf_t_h, t_grid, demean=cfg.demean_horizontal_grf)
                                    if grf_ap_h is not None:
                                        grf_ap_h = _align_series_to_grid(grf_ap_h, grf_t_h, t_grid, demean=cfg.demean_horizontal_grf)
                                    grf_t_h = t_grid
                                else:
                                    grf_ok = False
                                    grf_v_h = grf_ml_h = grf_ap_h = grf_t_h = None
                                    ds_skip_reasons["grf_unaligned_with_common_grid"] += 1
                    if not cop_com_aligned:
                        # Common support failed min_duration_s: omit paired CoM rather than pairing unaligned clocks
                        com_ok = False
                        com_ml_h = com_ap_h = com_v_h = com_t_h = None
                        ds_skip_reasons["cop_com_insufficient_common_support"] += 1

                # D-3 / D-4: Measure AP COP-COM cross-correlation lag; drop misaligned CoM on supposedly synchronized streams
                rec_lag_s: float | None = None
                if cop_com_aligned and cop_ok and com_ok and cop_ap_h is not None and com_ap_h is not None:
                    lag_s, r0_ap, rbest_ap = _cop_com_best_lag(cop_ap_h, com_ap_h, cfg.target_fs_hz)
                    if lag_s is not None and r0_ap is not None and rbest_ap is not None:
                        if com_cop_synchronized and abs(lag_s) > 0.10 and (rbest_ap - r0_ap) > 0.15 and rbest_ap > 0.70:
                            com_ok = False
                            com_ml_h = com_ap_h = com_v_h = com_t_h = None
                            cop_com_aligned = False
                            ds_skip_reasons["cop_com_clock_lag_mismatch"] += 1
                        else:
                            rec_lag_s = round(lag_s, 4)
                            ds_cop_com_lags.append(lag_s)
                elif cop_ok and grf_ok and cop_ap_h is not None and grf_v_h is not None and cop_t_h is not None and grf_t_h is not None:
                    # Also verify physical-time overlap between COP and GRF when CoM is absent
                    t_start_g = max(float(cop_t_h[0]), float(grf_t_h[0]))
                    t_end_g = min(float(cop_t_h[-1]), float(grf_t_h[-1]))
                    n_g = (
                        int(math.floor((t_end_g - t_start_g) * cfg.target_fs_hz + 1e-6)) + 1
                        if t_end_g > t_start_g
                        else 0
                    )
                    if n_g >= 2 and (n_g / cfg.target_fs_hz) >= cfg.min_duration_s:
                        if abs(float(cop_t_h[0]) - float(grf_t_h[0])) > 1e-6 or len(cop_t_h) != len(grf_t_h):
                            t_grid = t_start_g + np.arange(n_g, dtype=np.float64) / cfg.target_fs_hz
                            while len(t_grid) > 2 and (t_grid[-1] > float(cop_t_h[-1]) + 1e-9 or t_grid[-1] > float(grf_t_h[-1]) + 1e-9):
                                t_grid = t_grid[:-1]
                            if (len(t_grid) / cfg.target_fs_hz) >= cfg.min_duration_s:
                                cop_ap_h = _align_series_to_grid(cop_ap_h, cop_t_h, t_grid, demean=cfg.demean_cop)
                                if cop_ml_h is not None:
                                    cop_ml_h = _align_series_to_grid(cop_ml_h, cop_t_h, t_grid, demean=cfg.demean_cop)
                                grf_v_h = _align_series_to_grid(grf_v_h, grf_t_h, t_grid, demean=False)
                                if grf_ml_h is not None:
                                    grf_ml_h = _align_series_to_grid(grf_ml_h, grf_t_h, t_grid, demean=cfg.demean_horizontal_grf)
                                if grf_ap_h is not None:
                                    grf_ap_h = _align_series_to_grid(grf_ap_h, grf_t_h, t_grid, demean=cfg.demean_horizontal_grf)
                                cop_t_h = t_grid
                                grf_t_h = t_grid
                            else:
                                grf_ok = False
                                grf_v_h = grf_ml_h = grf_ap_h = grf_t_h = None
                                ds_skip_reasons["cop_grf_insufficient_common_support"] += 1
                    else:
                        grf_ok = False
                        grf_v_h = grf_ml_h = grf_ap_h = grf_t_h = None
                        ds_skip_reasons["cop_grf_insufficient_common_support"] += 1

                # --- 4. Determine COGv (kinematic CoM projection OR Caron 1997 from COP) ---
                surface = _norm_surface(ds, unit if grain == "epoch" else t_meta)
                vision = _norm_vision(ds, unit if grain == "epoch" else t_meta)
                cond_raw = _build_condition_raw(ds, unit, t_meta, vision, surface)
                cogv_ml_h: np.ndarray | None = None
                cogv_ap_h: np.ndarray | None = None
                cogv_method = "not_applicable"
                cogv_h_used: float | None = None
                cogv_h_src = "not_applicable"

                # Evaluate map-level caron_cogv.inapplicable_where restrictions (C-9: unknown surface also ineligible)
                caron_spec = hspec.get("caron_cogv") if isinstance(hspec.get("caron_cogv"), Mapping) else {}
                caron_inapplicable = surface in {"mobile_platform", "wobble_board", "rotational_platform", "unknown"}
                inapp_where = caron_spec.get("inapplicable_where") if isinstance(caron_spec, Mapping) else None
                if isinstance(inapp_where, Mapping):
                    for col_k, bad_vals in inapp_where.items():
                        val_k = (unit if grain == "epoch" else t_meta).get(col_k)
                        if val_k is not None and str(val_k) in {str(b) for b in bad_vals}:
                            caron_inapplicable = True

                if com_ok and com_cop_synchronized and com_ap_h is not None and com_ml_h is not None:
                    cogv_ml_h = com_ml_h
                    cogv_ap_h = com_ap_h
                    cogv_method = "kinematic_com_projection"
                elif cop_ok and cop_ap_h is not None:
                    if caron_inapplicable:
                        cogv_method = "not_applicable_nonrigid_surface"
                    else:
                        meas_h = s_meta["height_m"]
                        if meas_h is not None:
                            cogv_h_used = float(meas_h)
                            cogv_h_src = "measured"
                        else:
                            cogv_h_used = float(cfg.default_caron_height_m)
                            cogv_h_src = f"assumed_default_{cfg.default_caron_height_m:.2f}m"
                        cogv_ap_h = sp.estimate_cogv_caron(
                            cop_ap_h, cfg.target_fs_hz, cogv_h_used, axis="ap", g=cfg.gravity_m_s2
                        )
                        if cop_ml_h is not None:
                            cogv_ml_h = sp.estimate_cogv_caron(
                                cop_ml_h, cfg.target_fs_hz, cogv_h_used, axis="ml", g=cfg.gravity_m_s2
                            )
                        cogv_method = "caron_1997"

                # Physics cross-check when both COP and kinematic CoM are present & time-aligned (Audit #10)
                rec_corr_ap: float | None = None
                rec_corr_ml: float | None = None
                if cop_com_aligned and cop_ok and com_ok and cop_ap_h is not None and com_ap_h is not None:
                    assert len(cop_ap_h) == len(com_ap_h)
                    n_ov = len(cop_ap_h)
                    if n_ov >= 100:
                        if float(np.std(cop_ap_h[:n_ov])) > 0.0 and float(np.std(com_ap_h[:n_ov])) > 0.0:
                            c_ap = float(np.corrcoef(cop_ap_h[:n_ov], com_ap_h[:n_ov])[0, 1])
                            if math.isfinite(c_ap):
                                rec_corr_ap = c_ap
                                ds_cop_com_ap_corrs.append(c_ap)
                        if cop_ml_h is not None and com_ml_h is not None:
                            if float(np.std(cop_ml_h[:n_ov])) > 0.0 and float(np.std(com_ml_h[:n_ov])) > 0.0:
                                c_ml = float(np.corrcoef(cop_ml_h[:n_ov], com_ml_h[:n_ov])[0, 1])
                                if math.isfinite(c_ml):
                                    rec_corr_ml = c_ml
                                    ds_cop_com_ml_corrs.append(c_ml)

                # --- 5. Compute full-precision features BEFORE rounding ---
                n_primary = len(cop_ap_h) if cop_ap_h is not None else (len(com_ap_h) if com_ap_h is not None else len(grf_v_h))  # type: ignore[arg-type]
                dur_h = feat.effective_duration(n_primary, cfg.target_fs_hz, duration_mode=cfg.duration_mode)

                # Two-pass deduplication (H-5): resolved after all records are emitted so we never drop both copies
                is_upsampled = any(
                    ok_m and fs_m < cfg.target_fs_hz
                    for ok_m, fs_m in ((cop_ok, cop_fs_in), (com_ok, com_fs_in), (grf_ok, grf_fs_in))
                )
                # SCI-03 & H-7: per-record active primary modality polarity verification flags
                if cop_ok and cop_ap_h is not None:
                    rec_ml_pol_ver, rec_ap_pol_ver = cop_ml_ver, cop_ap_ver
                elif com_ok and com_ap_h is not None:
                    rec_ml_pol_ver, rec_ap_pol_ver = com_ml_ver, com_ap_ver
                else:
                    rec_ml_pol_ver, rec_ap_pol_ver = grf_ml_ver, grf_ap_ver

                rec_row = {
                    "record_id": record_id,
                    "dataset": ds,
                    "subject_id": s_meta["subject_id"],
                    "source_trial_id": trial_id,
                    "grain": grain,
                    "vision": vision,
                    "surface": surface,
                    "clinical_group": s_meta["clinical_group"],
                    "condition_raw": cond_raw,
                    "native_fs_hz": native_fs,
                    "cop_native_fs_hz": cop_fs_in if cop_ok else None,
                    "com_native_fs_hz": com_fs_in if com_ok else None,
                    "grf_native_fs_hz": grf_fs_in if grf_ok else None,
                    "harmonized_fs_hz": cfg.target_fs_hz,
                    "is_upsampled": is_upsampled,
                    "n_samples": n_primary,
                    "duration_s": dur_h,
                    "has_cop": bool(cop_ok and cop_ap_h is not None),
                    "has_cop_2d": bool(cop_ok and cop_ap_h is not None and cop_ml_h is not None),
                    "has_com": bool(com_ok and com_ap_h is not None),
                    "has_grf": bool(grf_ok and grf_v_h is not None),
                    "has_grf_3d": bool(grf_ok and grf_v_h is not None and grf_ml_h is not None and grf_ap_h is not None),
                    "cogv_method": cogv_method,
                    "cogv_height_used_m": cogv_h_used,
                    "cogv_height_source": cogv_h_src,
                    "cop_lpf_status": cop_lpf_note,
                    "com_lpf_status": com_lpf_note,
                    "grf_lpf_status": grf_lpf_note,
                    "raw_cop_mean_ml_mm": raw_cop_mean_ml,
                    "raw_cop_mean_ap_mm": raw_cop_mean_ap,
                    "raw_cop_centered_upstream": cop_centered_upstream if (cop_ok and cop_ap_h is not None) else None,
                    "raw_grf_mean_ml_n": raw_grf_mean_ml,
                    "raw_grf_mean_ap_n": raw_grf_mean_ap,
                    "ml_polarity_verified": rec_ml_pol_ver,
                    "ap_polarity_verified": rec_ap_pol_ver,
                    "cop_axis_confidence": cop_ax_c if (cop_ok and cop_ap_h is not None) else None,
                    "cop_polarity_confidence": cop_pol_c if (cop_ok and cop_ap_h is not None) else None,
                    "com_axis_confidence": com_ax_c if (com_ok and com_ap_h is not None) else None,
                    "com_polarity_confidence": com_pol_c if (com_ok and com_ap_h is not None) else None,
                    "grf_axis_confidence": grf_ax_c if (grf_ok and grf_v_h is not None) else None,
                    "grf_polarity_confidence": grf_pol_c if (grf_ok and grf_v_h is not None) else None,
                    "cop_com_corr_ap": rec_corr_ap,
                    "cop_com_corr_ml": rec_corr_ml,
                    "cop_com_lag_s": rec_lag_s,
                    "overlap_group_id": s_meta["overlap_group_id"],
                    "duplicate_of": None,
                    "pool_include": True,
                }
                all_records.append(rec_row)

                feat_row: dict[str, object] = {
                    "record_id": record_id,
                    "dataset": ds,
                    "subject_id": s_meta["subject_id"],
                    "age_years": s_meta["age_years"],
                    "sex": s_meta["sex"],
                    "height_m": s_meta["height_m"],
                    "mass_kg": s_meta["mass_kg"],
                    "clinical_group": s_meta["clinical_group"],
                    "vision": vision,
                    "surface": surface,
                    "condition_raw": cond_raw,
                    "duration_s": dur_h,
                    "cogv_method": cogv_method,
                    "cogv_height_source": cogv_h_src,
                    "pool_include": True,
                }
                if cop_ok and cop_ap_h is not None:
                    feat_row.update(
                        feat.compute_planar_sway_features(
                            cop_ml_h, cop_ap_h, cfg.target_fs_hz, prefix="cop", duration_mode=cfg.duration_mode, welch_window_s=cfg.welch_window_s
                        )
                    )
                else:
                    feat_row.update({f"cop_{k}": None for k in _PLANAR_FEAT_KEYS})

                if cogv_ap_h is not None:
                    feat_row.update(
                        feat.compute_planar_sway_features(
                            cogv_ml_h, cogv_ap_h, cfg.target_fs_hz, prefix="cogv", duration_mode=cfg.duration_mode, welch_window_s=cfg.welch_window_s
                        )
                    )
                else:
                    feat_row.update({f"cogv_{k}": None for k in _PLANAR_FEAT_KEYS})

                if com_ok and com_ap_h is not None and com_ml_h is not None and com_v_h is not None:
                    feat_row.update(
                        feat.compute_planar_sway_features(
                            com_ml_h, com_ap_h, cfg.target_fs_hz, prefix="com", duration_mode=cfg.duration_mode, welch_window_s=cfg.welch_window_s
                        )
                    )
                    feat_row["com_sd_v"] = float(np.std(com_v_h, ddof=1))
                else:
                    feat_row.update({f"com_{k}": None for k in _PLANAR_FEAT_KEYS})
                    feat_row["com_sd_v"] = None

                if grf_ok and grf_v_h is not None:
                    feat_row.update(feat.compute_grf_features(grf_v_h, grf_ml_h, grf_ap_h))
                else:
                    feat_row.update({"grf_v_mean": None, "grf_v_sd": None, "grf_ml_sd": None, "grf_ap_sd": None})

                all_features.append(feat_row)
                ds_included_count += 1

                # --- 6. Round and stage harmonized signal arrays ---
                if cfg.write_signals:
                    if cop_ok and cop_ap_h is not None:
                        nc = len(cop_ap_h)
                        t_vec = np.arange(nc, dtype=np.float64) / cfg.target_fs_hz
                        # Audit #10: cogv written into cop_signals must be physically time-aligned to cop
                        cg_ml_arr: pa.Array
                        cg_ap_arr: pa.Array
                        if cogv_ap_h is not None and (cogv_method != "kinematic_com_projection" or cop_com_aligned):
                            if len(cogv_ap_h) != nc:
                                raise RuntimeError(
                                    f"Unaligned COGv length ({len(cogv_ap_h)}) vs COP length ({nc}) for {record_id}"
                                )
                            cg_ap_arr = pa.array(np.round(cogv_ap_h, cfg.round_cop_decimals), type=pa.float64())
                            cg_ml_arr = (
                                pa.array(np.round(cogv_ml_h, cfg.round_cop_decimals), type=pa.float64())
                                if cogv_ml_h is not None
                                else pa.nulls(nc, type=pa.float64())
                            )
                        else:
                            cg_ap_arr = pa.nulls(nc, type=pa.float64())
                            cg_ml_arr = pa.nulls(nc, type=pa.float64())
                        ds_cop_batches.append(
                            pa.table(
                                {
                                    "record_id": pa.array([record_id] * nc, type=pa.string()),
                                    "sample": pa.array(np.arange(nc, dtype=np.int64), type=pa.int64()),
                                    "time": pa.array(t_vec, type=pa.float64()),
                                    "cop_ml": pa.array(np.round(cop_ml_h, cfg.round_cop_decimals), type=pa.float64())
                                    if cop_ml_h is not None
                                    else pa.nulls(nc, type=pa.float64()),
                                    "cop_ap": pa.array(np.round(cop_ap_h, cfg.round_cop_decimals), type=pa.float64()),
                                    "cogv_ml": cg_ml_arr,
                                    "cogv_ap": cg_ap_arr,
                                }
                            )
                        )
                    if com_ok and com_ap_h is not None and com_ml_h is not None and com_v_h is not None:
                        nm = len(com_ap_h)
                        t_vec = np.arange(nm, dtype=np.float64) / cfg.target_fs_hz
                        ds_com_batches.append(
                            pa.table(
                                {
                                    "record_id": pa.array([record_id] * nm, type=pa.string()),
                                    "sample": pa.array(np.arange(nm, dtype=np.int64), type=pa.int64()),
                                    "time": pa.array(t_vec, type=pa.float64()),
                                    "com_ml": pa.array(np.round(com_ml_h, cfg.round_com_decimals), type=pa.float64()),
                                    "com_ap": pa.array(np.round(com_ap_h, cfg.round_com_decimals), type=pa.float64()),
                                    "com_v": pa.array(np.round(com_v_h, cfg.round_com_decimals), type=pa.float64()),
                                }
                            )
                        )
                    if grf_ok and grf_v_h is not None:
                        ng = len(grf_v_h)
                        t_vec = np.arange(ng, dtype=np.float64) / cfg.target_fs_hz
                        ds_grf_batches.append(
                            pa.table(
                                {
                                    "record_id": pa.array([record_id] * ng, type=pa.string()),
                                    "sample": pa.array(np.arange(ng, dtype=np.int64), type=pa.int64()),
                                    "time": pa.array(t_vec, type=pa.float64()),
                                    "grf_ml": pa.array(np.round(grf_ml_h, cfg.round_grf_decimals), type=pa.float64())
                                    if grf_ml_h is not None
                                    else pa.nulls(ng, type=pa.float64()),
                                    "grf_ap": pa.array(np.round(grf_ap_h, cfg.round_grf_decimals), type=pa.float64())
                                    if grf_ap_h is not None
                                    else pa.nulls(ng, type=pa.float64()),
                                    "grf_v": pa.array(np.round(grf_v_h, cfg.round_grf_decimals), type=pa.float64()),
                                }
                            )
                        )

            # Flush per-dataset signal batches into DuckDB and release RAM immediately
            if cfg.write_signals:
                for tname, batches in (
                    ("cop_signals", ds_cop_batches),
                    ("com_signals", ds_com_batches),
                    ("grf_signals", ds_grf_batches),
                ):
                    if batches:
                        cat_tbl = pa.concat_tables(batches)
                        con.register("_batch", cat_tbl)
                        con.execute(f"INSERT INTO {tname} SELECT * FROM _batch")
                        con.unregister("_batch")

            if ds_included_count > 0:
                all_subjects.extend(ds_subjs)
                contributing_datasets.add(ds)
                pep = manifest.get("public_export_provenance") if isinstance(manifest.get("public_export_provenance"), Mapping) else {}
                input_lineage[ds] = {
                    "manifest_sha256": _sha256_file(mpath),
                    "source_git_commit": pep.get("source_git_commit"),
                    "policy_sha256": pep.get("policy_sha256"),
                    "resources_sha256": dict(sorted(verified_hashes.items())),
                }
            else:
                skipped_datasets[ds] = "zero_records_emitted_after_qc_and_duration_filters"

            physics_summary[ds] = {
                "included_records": ds_included_count,
                "skipped_records": ds_skipped_count,
                "skip_reasons": dict(sorted(ds_skip_reasons.items())),
                "median_grf_v_n": round(float(np.median(ds_grf_v_medians)), 2) if ds_grf_v_medians else None,
                "median_cop_com_corr_ap": round(float(np.median(ds_cop_com_ap_corrs)), 3) if ds_cop_com_ap_corrs else None,
                "median_cop_com_corr_ml": round(float(np.median(ds_cop_com_ml_corrs)), 3) if ds_cop_com_ml_corrs else None,
                "median_cop_com_lag_s": round(float(np.median(ds_cop_com_lags)), 4) if ds_cop_com_lags else None,
            }

        # SCI-05: refuse empty publishable bundles unless caller explicitly opts in with allow_empty=True
        if not all_records and not allow_empty:
            raise ValueError(
                f"Harmonization produced 0 retained records across requested datasets {requested} "
                f"(skipped_datasets={skipped_datasets}). Pass allow_empty=True for an explicitly non-publishable empty run."
            )

        # H-5: Second pass over emitted records & subjects so duplicate_of / pool_include ONLY suppress
        # an overlapping copy when its canonical counterpart was ACTUALLY emitted!
        emitted_record_ids = {str(r["record_id"]) for r in all_records}
        for rec_r, feat_r in zip(all_records, all_features, strict=True):
            dup_target = dup_trial_map.get((str(rec_r["dataset"]), str(rec_r["source_trial_id"])))
            if dup_target is not None:
                cand_id = f"{dup_target[0]}__{dup_target[1]}"
                if cand_id in emitted_record_ids:
                    rec_r["duplicate_of"] = cand_id
                    rec_r["pool_include"] = False
                    feat_r["pool_include"] = False

        # Subject-level pool & retention flags (H-5 / Audit #17):
        # - has_retained_records: True iff the subject contributes >= 1 record to records.parquet
        # - subject_pool_include: True iff has_retained_records AND not an audiffren16 overlap duplicate
        #   whose canonical bargiotas21 counterpart was emitted (matches contributing deduplicated unique persons)
        subjects_with_records = {str(r["subject_id"]) for r in all_records}
        emitted_subj_by_ovl: dict[str, set[str]] = {}
        for rec_r in all_records:
            gid = rec_r.get("overlap_group_id")
            if gid is not None:
                emitted_subj_by_ovl.setdefault(str(gid), set()).add(str(rec_r["dataset"]))
        for s_r in all_subjects:
            has_rec = str(s_r["subject_id"]) in subjects_with_records
            s_r["has_retained_records"] = has_rec
            gid = s_r.get("overlap_group_id")
            if not has_rec:
                s_r["subject_pool_include"] = False
            elif gid is not None and str(s_r["dataset"]) == "audiffren16" and "bargiotas21" in emitted_subj_by_ovl.get(str(gid), set()):
                s_r["subject_pool_include"] = False
            else:
                s_r["subject_pool_include"] = True

        # Materialize subjects, records, features in DuckDB
        _register_dicts(con, "subjects", all_subjects, _SUBJECT_SCHEMA)
        _register_dicts(con, "records", all_records, _RECORD_SCHEMA)
        _register_dicts(con, "features", all_features, _FEATURE_SCHEMA)

        meta_kv = {"ihds.dataset": "ihds_balance_harmonized", "ihds.stage": "harmonization", "ihds.toolkit_version": __version__}
        written: dict[str, ihds.WrittenTable] = {
            "subjects": ihds.write_parquet(con, "subjects", stage_dir / "subjects.parquet", order_by=["subject_id"], metadata=meta_kv),
            "records": ihds.write_parquet(con, "records", stage_dir / "records.parquet", order_by=["record_id"], metadata=meta_kv),
            "features": ihds.write_parquet(con, "features", stage_dir / "features.parquet", order_by=["record_id"], metadata=meta_kv),
        }
        csv_path = stage_dir / "features.csv"
        con.execute(f"COPY (SELECT * FROM features ORDER BY record_id) TO {ihds.sql_literal(csv_path)} (HEADER, DELIMITER ',')")
        csv_sha = _sha256_file(csv_path)

        if cfg.write_signals:
            for sig_tbl in ("cop_signals", "com_signals", "grf_signals"):
                n_sig = con.sql(f"SELECT count(*) FROM {sig_tbl}").fetchall()[0][0]
                if n_sig > 0:
                    written[sig_tbl] = ihds.write_parquet(
                        con, sig_tbl, stage_dir / f"{sig_tbl}.parquet", order_by=["record_id", "sample"], metadata=meta_kv
                    )

        res_meta = _build_harmonized_resource_meta(con, written, cfg=cfg)
        contrib_sorted = sorted(contributing_datasets)
        is_publishable = bool(cfg.write_signals and len(all_records) > 0)
        ihds.write_manifest(
            stage_dir,
            written,
            dataset="ihds_balance_harmonized",
            stage="harmonization",
            producer="ihds_balance src/ihds_balance/harmonization.py",
            source={
                "license_spdx": "CC-BY-4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "license_verified_date": max(
                    (
                        str(d.get("license_verified_date") or "")
                        for d in json.loads((root / "catalog" / "datasets.json").read_text(encoding="utf-8")).get("datasets", [])
                        if d.get("status") == "included"
                    ),
                    default="2026-12-07",
                ),
                "repository": "ihds_balance",
                "doi_data": "derived_from_public_exports",
                "attribution": {
                    "creators": ["BMClab"],
                    "title": f"ihds_balance Harmonized Standing Balance Dataset (derived from {len(contrib_sorted)} datasets)",
                    "year": 2026,
                    "publisher": "BMClab",
                    "doi": "derived_from_public_exports",
                },
            },
            resource_meta=res_meta,
            coordinate_system={
                "convention": "Canonical dual RHS frame ml_ap_v_rhs (X=ML +right, Y=AP +anterior, Z=V +up; grf_* reaction force on participant)",
                "force_polarity": "on_participant",
                "frames": {"ml_ap_v_rhs": CANONICAL_FRAME},
            },
            auto_catalog=False,
            extra={
                "release_tier": "harmonized",
                "publishable": is_publishable,
                "canonical_frame": CANONICAL_FRAME,
                "requested_datasets": sorted(requested),
                "admitted_datasets": sorted(admitted_datasets),
                "skipped_datasets": skipped_datasets,
                "derived_from_datasets": contrib_sorted,
                "input_lineage": input_lineage,
                "features_csv_sha256": csv_sha,
                "harmonization_sha256": _sha256_file(Path(__file__).resolve()),
                "harmonization_map_sha256": hmap_sha,
                "signal_processing_sha256": _sha256_file(Path(sp.__file__).resolve()),
                "features_sha256": _sha256_file(Path(feat.__file__).resolve()),
                "overlap_registry_sha256": _sha256_file(root / "catalog" / "participant_overlap.json"),
                "harmonization_config": asdict(cfg),
                "physics_summary": physics_summary,
            },
        )

        # Validate harmonized release strictly before atomic promotion (Audit #14: allow empty only when allow_empty=True)
        val_checks = ihds.validate_release(
            stage_dir,
            strict=True,
            profile="harmonization",
            expected_dataset="ihds_balance_harmonized",
            allow_empty_diagnostic=allow_empty,
        )
        ihds.require(val_checks)

        _fsync_dir(stage_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        backup = target_dir.parent / f".{target_dir.name}.h2_backup.{os.getpid()}"
        if backup.exists():
            shutil.rmtree(backup)
        had_old = target_dir.exists()
        promoted = False
        try:
            if had_old:
                os.replace(target_dir, backup)
            os.replace(stage_dir, target_dir)
            promoted = True
        except BaseException:
            if had_old and backup.exists() and not target_dir.exists():
                os.replace(backup, target_dir)
            raise
        finally:
            if promoted and backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

        summary = {
            "out_dir": str(target_dir),
            "publishable": is_publishable,
            "requested_datasets": len(requested),
            "datasets": len(contrib_sorted),
            "contributing_datasets": contrib_sorted,
            "skipped_datasets": skipped_datasets,
            "subjects": len(all_subjects),
            "records": len(all_records),
            "pool_included_records": sum(1 for r in all_records if r["pool_include"]),
            "validation_checks_passed": len(val_checks),
            "physics_summary": physics_summary,
        }
        return target_dir, summary
    finally:
        con.close()
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


# --------------------------------------------------------------------------- Schemas & manifest helpers

_PLANAR_FEAT_KEYS = (
    "sd_ap", "rms_ap", "range_ap", "path_length_ap", "mean_vel_ap", "f_mean_ap", "f_median_ap", "f95_ap", "total_power_ap",
    "sd_ml", "rms_ml", "range_ml", "path_length_ml", "mean_vel_ml", "f_mean_ml", "f_median_ml", "f95_ml", "total_power_ml",
    "rms_rd", "mean_dist_rd", "path_length_2d", "mean_vel_2d", "ellipse_area_95", "ellipse_major_95", "ellipse_minor_95",
    "ellipse_angle_deg", "sway_area_rate",
)

_SUBJECT_SCHEMA = pa.schema(
    [
        ("subject_id", pa.string()),
        ("dataset", pa.string()),
        ("source_subject_id", pa.string()),
        ("age_years", pa.float64()),
        ("sex", pa.string()),
        ("height_m", pa.float64()),
        ("mass_kg", pa.float64()),
        ("clinical_group", pa.string()),
        ("overlap_group_id", pa.string()),
        ("has_retained_records", pa.bool_()),
        ("subject_pool_include", pa.bool_()),
    ]
)

_RECORD_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("dataset", pa.string()),
        ("subject_id", pa.string()),
        ("source_trial_id", pa.string()),
        ("grain", pa.string()),
        ("vision", pa.string()),
        ("surface", pa.string()),
        ("clinical_group", pa.string()),
        ("condition_raw", pa.string()),
        ("native_fs_hz", pa.float64()),
        ("cop_native_fs_hz", pa.float64()),
        ("com_native_fs_hz", pa.float64()),
        ("grf_native_fs_hz", pa.float64()),
        ("harmonized_fs_hz", pa.float64()),
        ("is_upsampled", pa.bool_()),
        ("n_samples", pa.int64()),
        ("duration_s", pa.float64()),
        ("has_cop", pa.bool_()),
        ("has_cop_2d", pa.bool_()),
        ("has_com", pa.bool_()),
        ("has_grf", pa.bool_()),
        ("has_grf_3d", pa.bool_()),
        ("cogv_method", pa.string()),
        ("cogv_height_used_m", pa.float64()),
        ("cogv_height_source", pa.string()),
        ("cop_lpf_status", pa.string()),
        ("com_lpf_status", pa.string()),
        ("grf_lpf_status", pa.string()),
        ("raw_cop_mean_ml_mm", pa.float64()),
        ("raw_cop_mean_ap_mm", pa.float64()),
        ("raw_cop_centered_upstream", pa.bool_()),
        ("raw_grf_mean_ml_n", pa.float64()),
        ("raw_grf_mean_ap_n", pa.float64()),
        ("ml_polarity_verified", pa.bool_()),
        ("ap_polarity_verified", pa.bool_()),
        ("cop_axis_confidence", pa.string()),
        ("cop_polarity_confidence", pa.string()),
        ("com_axis_confidence", pa.string()),
        ("com_polarity_confidence", pa.string()),
        ("grf_axis_confidence", pa.string()),
        ("grf_polarity_confidence", pa.string()),
        ("cop_com_corr_ap", pa.float64()),
        ("cop_com_corr_ml", pa.float64()),
        ("cop_com_lag_s", pa.float64()),
        ("overlap_group_id", pa.string()),
        ("duplicate_of", pa.string()),
        ("pool_include", pa.bool_()),
    ]
)

_FEATURE_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("dataset", pa.string()),
        ("subject_id", pa.string()),
        ("age_years", pa.float64()),
        ("sex", pa.string()),
        ("height_m", pa.float64()),
        ("mass_kg", pa.float64()),
        ("clinical_group", pa.string()),
        ("vision", pa.string()),
        ("surface", pa.string()),
        ("condition_raw", pa.string()),
        ("duration_s", pa.float64()),
        ("cogv_method", pa.string()),
        ("cogv_height_source", pa.string()),
        ("pool_include", pa.bool_()),
        *[(f"cop_{k}", pa.float64()) for k in _PLANAR_FEAT_KEYS],
        *[(f"cogv_{k}", pa.float64()) for k in _PLANAR_FEAT_KEYS],
        *[(f"com_{k}", pa.float64()) for k in _PLANAR_FEAT_KEYS],
        ("com_sd_v", pa.float64()),
        ("grf_v_mean", pa.float64()),
        ("grf_v_sd", pa.float64()),
        ("grf_ml_sd", pa.float64()),
        ("grf_ap_sd", pa.float64()),
    ]
)


def _register_dicts(con: duckdb.DuckDBPyConnection, name: str, rows: Sequence[Mapping[str, object]], schema: pa.Schema) -> None:
    cols = {f.name: pa.array([r.get(f.name) for r in rows], type=f.type) for f in schema}
    tbl = pa.table(cols, schema=schema)
    con.register(f"_tmp_{name}", tbl)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM _tmp_{name}")
    con.unregister(f"_tmp_{name}")


def _build_harmonized_resource_meta(
    con: duckdb.DuckDBPyConnection,
    written: Mapping[str, ihds.WrittenTable],
    *,
    cfg: HarmonizationConfig | None = None,
) -> dict[str, dict[str, object]]:
    c = cfg or HarmonizationConfig()
    fs_label = f"{c.target_fs_hz:g} Hz"
    cop_res = f"{10.0 ** (-c.round_cop_decimals):g} mm"
    com_res = f"{10.0 ** (-c.round_com_decimals):g} mm"
    grf_res = f"{10.0 ** (-c.round_grf_decimals):g} N"
    def _simple_specs(table: str) -> dict[str, dict[str, object]]:
        desc = con.sql(f"DESCRIBE {table}").fetchall()
        specs: dict[str, dict[str, object]] = {}
        for col, col_type, *_ in desc:
            entry: dict[str, object] = {"description": f"Harmonized {table}.{col}"}
            is_num = any(t in str(col_type).upper() for t in ("DOUBLE", "FLOAT", "BIGINT", "INT", "DECIMAL"))
            if is_num:
                if col in {"time", "duration_s", "cop_com_lag_s"}:
                    entry["unit"] = "s"
                elif col in {"age_years"}:
                    entry["unit"] = "a"
                elif col in {"height_m", "cogv_height_used_m"}:
                    entry["unit"] = "m"
                elif col in {"mass_kg"}:
                    entry["unit"] = "kg"
                elif col.endswith("_hz") or "_f_" in col or col.endswith(("_f95_ap", "_f95_ml")):
                    entry["unit"] = "Hz"
                elif col in {"sample", "n_samples", "cop_com_corr_ap", "cop_com_corr_ml"}:
                    entry["unit"] = "1"
                elif col.startswith(("raw_cop_", "cop_", "cogv_", "com_")):
                    if "area_95" in col or "total_power" in col:
                        entry["unit"] = "mm2"
                    elif "area_rate" in col:
                        entry["unit"] = "mm2/s"
                    elif "mean_vel" in col:
                        entry["unit"] = "mm/s"
                    elif "angle_deg" in col:
                        entry["unit"] = "deg"
                    else:
                        entry["unit"] = "mm"
                elif col.startswith(("raw_grf_", "grf_")):
                    entry["unit"] = "N"
            specs[col] = entry
        return ihds.column_dictionary(con, table, specs)

    meta: dict[str, dict[str, object]] = {
        "subjects": {
            "description": "Harmonized participant metadata across all included harmonized datasets.",
            "primary_key": ["subject_id"],
            "columns": _simple_specs("subjects"),
        },
        "records": {
            "description": "Harmonized trial/epoch index linking subjects, protocol conditions, QC/filter provenance, and overlap flags.",
            "primary_key": ["record_id"],
            "foreign_keys": [{"columns": ["subject_id"], "ref_table": "subjects", "ref_columns": ["subject_id"]}],
            "columns": _simple_specs("records"),
        },
        "features": {
            "description": "Wide flat table of harmonized metadata and full-precision postural sway & GRF summary features.",
            "primary_key": ["record_id"],
            "foreign_keys": [
                {"columns": ["record_id"], "ref_table": "records", "ref_columns": ["record_id"]},
                {"columns": ["subject_id"], "ref_table": "subjects", "ref_columns": ["subject_id"]},
            ],
            "columns": _simple_specs("features"),
        },
    }
    for sig_tbl, desc_txt in (
        ("cop_signals", f"Harmonized {fs_label} COP and COGv trajectories in ml_ap_v_rhs (mm, rounded to {cop_res})."),
        ("com_signals", f"Harmonized {fs_label} whole-body 3D CoM trajectories in ml_ap_v_rhs (mm, rounded to {com_res})."),
        ("grf_signals", f"Harmonized {fs_label} calibrated GRF reaction forces on participant in ml_ap_v_rhs (N, rounded to {grf_res})."),
    ):
        if sig_tbl in written:
            meta[sig_tbl] = {
                "description": desc_txt,
                "primary_key": ["record_id", "sample"],
                "foreign_keys": [{"columns": ["record_id"], "ref_table": "records", "ref_columns": ["record_id"]}],
                "columns": _simple_specs(sig_tbl),
            }
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ihds_balance Phase H2 harmonization pipeline on public exports.")
    parser.add_argument("--only", help="Comma-separated subset of harmonized dataset IDs")
    parser.add_argument("--public-exports", type=Path, default=None, help="Input public exports root (default: data/public_exports)")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: data/harmonized)")
    parser.add_argument("--lpf", choices=("butterworth", "critically_damped"), default="butterworth")
    parser.add_argument("--no-signals", action="store_true", help="Skip writing harmonized signal Parquet tables")
    args = parser.parse_args(argv)

    cfg = HarmonizationConfig(lpf_method=args.lpf, write_signals=not args.no_signals)
    ds_list = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
    out, summary = run_harmonization(
        public_exports_root=args.public_exports,
        out_dir=args.out,
        config=cfg,
        datasets=ds_list,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
