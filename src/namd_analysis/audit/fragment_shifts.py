"""Does a fragment's manifold of states move rigidly from one frame to the next?

For each declared fragment ``g`` and each frame, over the selected band window:

``centroid``      fragment-weighted mean energy, sum_b w_bg E_b / sum_b w_bg
``spread``        fragment-weighted standard deviation about that centroid
``local set``     the bands whose weight on ``g`` is at least ``character_min``
                  (the states that *belong* to the fragment manifold), with
                  their plain mean, standard deviation and range

For each consecutive pair of frames the shift is measured on the **shared**
local set -- bands localized on ``g`` in both frames -- so that a band joining
or leaving the manifold cannot masquerade as a shift:

``d_mean``            change of the shared-set mean energy
``d_std``             change of the shared-set standard deviation
``same_sign``         fraction of shared-set bands whose energy moved in the
                      majority direction
``rigidity_ratio``    R = |d_std| / |d_mean|
``deformation``       max_b |dE_b - d_mean| over the shared set, and its ratio
                      to |d_mean|; zero for an exact translation

A low R together with a high same-sign fraction and a small deformation ratio
says the states of the fragment moved together with their internal spacing
nearly preserved: an approximately rigid translation of the manifold.

What this does and does not establish
-------------------------------------
Coherent level motion with preserved internal spacing is consistent with a
transient change in the relative level alignment of the fragment.  Assigning
its microscopic origin specifically to electrostatic potential fluctuations
would require an independent potential-alignment analysis, such as a
carefully aligned LOCPOT; this module does not perform one, and nothing it
reports should be described as an electrostatic shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .band_tracking import same_sign_fraction
from .common import AuditInputError, AuditProvenance, frame_range_record
from .series import FragmentSeries

INTERPRETATION = (
    "Coherent level motion with preserved internal spacing is consistent with "
    "transient relative level-alignment changes, but assigning the microscopic "
    "origin specifically to electrostatic potential fluctuations would require an "
    "independent potential-alignment analysis such as LOCPOT. A low rigidity ratio "
    "is a diagnostic of rigid manifold translation, not a proof of its cause."
)

DEFAULT_CHARACTER_MIN = 0.80
DEFAULT_SHIFT_THRESHOLD = 0.12  # eV
DEFAULT_RIGIDITY_MAX = 0.40
DEFAULT_SAME_SIGN_MIN = 0.75
DEFAULT_MIN_SHARED = 2


def weighted_centroid(energies: np.ndarray, weights: np.ndarray) -> Optional[float]:
    total = float(np.sum(weights))
    if total <= 1.0e-12:
        return None
    return float(np.sum(energies * weights) / total)


def weighted_spread(energies: np.ndarray, weights: np.ndarray) -> Optional[float]:
    centroid = weighted_centroid(energies, weights)
    if centroid is None:
        return None
    variance = float(np.sum(weights * (energies - centroid) ** 2) / np.sum(weights))
    return float(np.sqrt(max(variance, 0.0)))


def _local_stats(values: np.ndarray) -> Dict[str, Optional[float]]:
    if values.size == 0:
        return {"mean": None, "std": None, "range": None}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "range": float(np.max(values) - np.min(values)),
    }


def _diff(a, b):
    return None if a is None or b is None else a - b


@dataclass
class FragmentShiftResult:
    frame_rows: List[Dict[str, Any]]
    step_rows: List[Dict[str, Any]]
    candidates: List[Dict[str, Any]]
    groups: List[str]
    provenance: AuditProvenance

    def frame_header(self) -> List[str]:
        header: List[str] = []
        for row in self.frame_rows:
            for key in row:
                if key not in header:
                    header.append(key)
        return header

    def summary(self) -> Dict[str, Any]:
        per_group = {}
        for group in self.groups:
            steps = [r for r in self.step_rows if r["group"] == group and r["rigidity_ratio"] is not None]
            ratios = [r["rigidity_ratio"] for r in steps]
            cands = [c for c in self.candidates if c["group"] == group]
            per_group[group] = {
                "steps_with_shared_manifold": len(steps),
                "candidate_coherent_shifts": len(cands),
                "candidate_frames": [c["frame"] for c in cands],
                "median_rigidity_ratio_of_candidates": (
                    float(np.median([c["rigidity_ratio"] for c in cands])) if cands else None
                ),
                "median_rigidity_ratio_all_steps": float(np.median(ratios)) if ratios else None,
            }
        return {
            "frames": len(self.frame_rows),
            "per_group": per_group,
            "interpretation": INTERPRETATION,
        }


STEP_HEADER = [
    "frame_before", "frame", "frame_gap", "group", "n_shared", "shared_bands",
    "membership_changed", "d_centroid", "d_spread", "d_mean", "d_std",
    "same_sign_fraction", "rigidity_ratio", "deformation", "deformation_ratio",
    "d_relative_to_reference", "candidate_coherent_shift", "reason",
]


def analyze_fragment_level_shifts(
    series: FragmentSeries,
    groups: Optional[Sequence[str]] = None,
    *,
    character_min: float = DEFAULT_CHARACTER_MIN,
    shift_threshold: float = DEFAULT_SHIFT_THRESHOLD,
    rigidity_max: float = DEFAULT_RIGIDITY_MAX,
    same_sign_min: float = DEFAULT_SAME_SIGN_MIN,
    min_shared: int = DEFAULT_MIN_SHARED,
    reference_group: Optional[str] = None,
    reference_band: Optional[int] = None,
    frame_scalars: Optional[Dict[int, Dict[str, Optional[float]]]] = None,
) -> FragmentShiftResult:
    """Per-frame manifold statistics and per-step rigidity for each fragment.

    ``reference_group`` adds each fragment's centroid relative to that
    fragment's centroid (a relative alignment); ``reference_band`` adds each
    local-set mean relative to one fixed band's energy.  ``frame_scalars``
    (for example E-fermi and TOTEN per frame from OUTCAR) are copied into the
    per-frame table unchanged.

    A step is a candidate coherent shift of ``g`` when, on the shared local
    set, ``|d_mean| >= shift_threshold``, ``same_sign >= same_sign_min``,
    ``R <= rigidity_max`` and at least ``min_shared`` bands are shared.  Only
    consecutive MD frames can be candidates.
    """
    names = list(groups) if groups else list(series.group_names)
    gidx = {name: series.group_index(name) for name in names}
    ref_idx = series.group_index(reference_group) if reference_group else None
    if reference_band is not None and int(reference_band) not in series.band_index():
        raise AuditInputError(f"reference band {reference_band} is outside the band window")
    if not 0.0 < character_min <= 1.0:
        raise AuditInputError("character_min must lie in (0, 1]")
    bands = np.asarray(series.bands, dtype=int)
    ref_b = series.band_index().get(int(reference_band)) if reference_band is not None else None

    frame_rows: List[Dict[str, Any]] = []
    for fi, frame in enumerate(series.frames):
        energies = series.energies[fi]
        row: Dict[str, Any] = {"frame": int(frame)}
        if frame_scalars and int(frame) in frame_scalars:
            row.update(frame_scalars[int(frame)])
        ref_centroid = (
            weighted_centroid(energies, series.weights[fi, :, ref_idx]) if ref_idx is not None else None
        )
        if ref_b is not None:
            row["reference_band_energy"] = float(energies[ref_b])
        for name, gi in gidx.items():
            key = name.lower()
            w = series.weights[fi, :, gi]
            centroid = weighted_centroid(energies, w)
            row[f"{key}_centroid"] = centroid
            row[f"{key}_spread"] = weighted_spread(energies, w)
            local = w >= character_min
            stats = _local_stats(energies[local])
            row[f"{key}_local_mean"] = stats["mean"]
            row[f"{key}_local_std"] = stats["std"]
            row[f"{key}_local_range"] = stats["range"]
            row[f"{key}_local_count"] = int(np.count_nonzero(local))
            row[f"{key}_local_bands"] = ";".join(map(str, bands[local].tolist()))
            if ref_idx is not None and name != reference_group:
                row[f"{key}_minus_{reference_group.lower()}_centroid"] = _diff(centroid, ref_centroid)
            if ref_b is not None:
                row[f"{key}_local_minus_reference_band"] = _diff(stats["mean"], float(energies[ref_b]))
        frame_rows.append(row)

    step_rows: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    for before, after, gap in series.steps():
        prev_row, row = frame_rows[before], frame_rows[after]
        e0, e1 = series.energies[before], series.energies[after]
        for name, gi in gidx.items():
            key = name.lower()
            w0, w1 = series.weights[before, :, gi], series.weights[after, :, gi]
            shared = (w0 >= character_min) & (w1 >= character_min)
            n_shared = int(np.count_nonzero(shared))
            membership_changed = bool(np.any((w0 >= character_min) != (w1 >= character_min)))
            d_mean = d_std = ssf = ratio = deformation = deformation_ratio = None
            if n_shared:
                deltas = e1[shared] - e0[shared]
                d_mean = float(np.mean(deltas))
                d_std = float(np.std(e1[shared]) - np.std(e0[shared]))
                ssf = same_sign_fraction(deltas)
                deformation = float(np.max(np.abs(deltas - d_mean)))
                if abs(d_mean) > 1.0e-12:
                    ratio = abs(d_std) / abs(d_mean)
                    deformation_ratio = deformation / abs(d_mean)
            d_rel = None
            rel_key = f"{key}_minus_{reference_group.lower()}_centroid" if reference_group else None
            if rel_key and rel_key in row:
                d_rel = _diff(row[rel_key], prev_row[rel_key])
            reasons = []
            if gap != 1:
                reasons.append(f"frames are {gap} apart; not a one-frame step")
            if n_shared < min_shared:
                reasons.append(f"{n_shared} band(s) localized on {name} in both frames (< {min_shared})")
            if d_mean is not None and abs(d_mean) < shift_threshold:
                reasons.append(f"|d_mean| {abs(d_mean):.3f} eV below {shift_threshold:g}")
            if ssf is not None and ssf < same_sign_min:
                reasons.append(f"same-sign fraction {ssf:.2f} below {same_sign_min:g}")
            if ratio is not None and ratio > rigidity_max:
                reasons.append(f"rigidity ratio {ratio:.2f} above {rigidity_max:g}")
            candidate = (
                not reasons and d_mean is not None and ratio is not None and ssf is not None
            )
            step = {
                "frame_before": int(series.frames[before]),
                "frame": int(series.frames[after]),
                "frame_gap": gap,
                "group": name,
                "n_shared": n_shared,
                "shared_bands": ";".join(map(str, bands[shared].tolist())),
                "membership_changed": membership_changed,
                "d_centroid": _diff(row[f"{key}_centroid"], prev_row[f"{key}_centroid"]),
                "d_spread": _diff(row[f"{key}_spread"], prev_row[f"{key}_spread"]),
                "d_mean": d_mean,
                "d_std": d_std,
                "same_sign_fraction": ssf,
                "rigidity_ratio": ratio,
                "deformation": deformation,
                "deformation_ratio": deformation_ratio,
                "d_relative_to_reference": d_rel,
                "candidate_coherent_shift": bool(candidate),
                "reason": "meets every criterion" if candidate else "; ".join(reasons),
            }
            step_rows.append(step)
            if candidate:
                candidates.append(step)
            if gap == 1:
                row[f"d_{key}_centroid"] = step["d_centroid"]
                # The per-frame local-set difference of the original diagnostic;
                # the shared-set d_mean above is what the candidate test uses.
                row[f"d_{key}_local_mean"] = _diff(row[f"{key}_local_mean"], prev_row[f"{key}_local_mean"])
                row[f"{key}_same_sign_fraction"] = ssf
                row[f"{key}_rigidity_ratio"] = ratio
                row[f"{key}_candidate"] = bool(candidate)

    provenance = AuditProvenance(
        audit="fragment-shifts",
        input_path=series.source.get("root") or series.source.get("manifest")
        or series.source.get("projection_character"),
        frames=frame_range_record(series.frames),
        bands=[int(b) for b in series.bands],
        thresholds={
            "character_min": character_min, "shift_threshold_eV": shift_threshold,
            "rigidity_max": rigidity_max, "same_sign_min": same_sign_min,
            "min_shared": min_shared, "reference_group": reference_group,
            "reference_band": reference_band,
            "rigidity_ratio_definition": "|d_std| / |d_mean| on bands localized in both frames",
        },
        extra={"series_source": series.source, "groups_analyzed": names,
               "interpretation": INTERPRETATION},
    )
    return FragmentShiftResult(frame_rows, step_rows, candidates, names, provenance)
