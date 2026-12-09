"""Is a one-frame KS-energy kink a band-index switch, a character exchange, or neither?

A fixed VASP band index is the n-th eigenvalue in energy order.  When the
energy of a fixed index jumps between consecutive frames there are three
different things it can be, and they mean different things for a NAMD
trajectory:

``index_reordering``
    a clean label swap: each state keeps its fragment composition, but the
    energy order changed, so neighbouring indices trade states.  Following
    states by character (not by index) maps every state onto one of nearly
    identical composition.  This is a labelling effect of the energy-ordered
    basis, the numerical band-index switching a fixed-index plot shows as a kink.

``character_exchange``
    the fragment composition carried by a fixed index changes *through
    mixing*: no reassignment of indices maps the states onto states of the
    same composition.  Whether this is part of a mixing region --
    avoided-crossing-like -- is a question for
    :mod:`~namd_analysis.audit.crossing_diagnostics`, which looks at a whole
    window; one step cannot answer it.

``collective_shift``
    several bands jump together, in the same direction, with their fragment
    identity unchanged.  The manifold moved; nothing was relabelled.
    :mod:`~namd_analysis.audit.fragment_shifts` tests whether it moved rigidly.

``single_band_jump``
    one band jumped with no change of character and no accompanying motion.
    Nothing here explains it; inspect the frame (and its SCF convergence).

``smooth``
    no band crossed the jump threshold and no dominant character changed.

A small gap between two bands is **not** used as evidence of anything here.
Two states can be close in energy without mixing, and an index reordering
through a large one-frame step never shows a small gap at a sampled frame.

Note what an energy jump at a fixed index can and cannot mean.  VASP sorts
bands by energy, and sorting cannot enlarge a change: if every state moves by
less than the threshold, so does every sorted index.  A fixed-index jump
therefore always means some *state* moved that far -- a relabelling changes
which state an index names, not how far the states moved.

The character-following step is a linear assignment on the overlap of
fragment-weight vectors between consecutive frames.  It can only match states
*inside the selected band window*: a state entering from outside the window
appears as a character change on the edge band, and such steps are flagged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .common import AuditInputError, AuditProvenance, frame_range_record
from .series import FragmentSeries

STEP_CLASSES = (
    "index_reordering",
    "character_exchange",
    "collective_shift",
    "single_band_jump",
    "smooth",
)

DEFAULT_JUMP_THRESHOLD = 0.12  # eV
DEFAULT_SAME_SIGN_MIN = 0.75
DEFAULT_MIN_COLLECTIVE_BANDS = 2
DEFAULT_MATCH_MIN = 0.5
#: Every relabelled state must overlap its match by at least this much for a
#: non-identity step to count as a clean label swap rather than an exchange.
DEFAULT_CLEAN_SWAP_MIN = 0.8


def same_sign_fraction(deltas: Sequence[float], eps: float = 1.0e-10) -> Optional[float]:
    """Fraction of the non-negligible shifts that share the majority sign."""
    values = np.asarray([d for d in deltas if np.isfinite(d)], dtype=float)
    if values.size == 0:
        return None
    values = values[np.abs(values) > eps]
    if values.size == 0:
        return 0.0
    return float(max(np.count_nonzero(values > 0), np.count_nonzero(values < 0)) / values.size)


#: Energy term (per eV) added to the assignment cost only to break ties between
#: states of indistinguishable character; far too small to override character.
TIE_BREAK_PER_EV = 1.0e-3
#: A non-identity match must beat the identity by this much total overlap.
DEFAULT_PERMUTATION_MARGIN = 0.1
#: A dominant-fragment flip counts only if some weight of that band moved this much.
DEFAULT_MIN_WEIGHT_CHANGE = 0.2


def character_assignment(
    w_before: np.ndarray,
    w_after: np.ndarray,
    e_before: Optional[np.ndarray] = None,
    e_after: Optional[np.ndarray] = None,
    margin: float = DEFAULT_PERMUTATION_MARGIN,
):
    """Match bands between two frames by fragment-weight overlap.

    Returns ``(perm, overlap)`` where ``perm[i]`` is the after-frame band index
    that best continues before-frame band ``i`` and ``overlap[i]`` is the dot
    product of their weight vectors (1 = identical character).

    Several states of the same fragment have near-identical weight vectors, so
    their mutual assignment is not determined by character.  Such ties are
    broken by energy continuity, and a non-identity match is kept only if it
    raises the total overlap by more than ``margin`` over leaving every index
    where it is.  Without both, a rigid shift of three PCBM-like states could be
    reported as a reshuffle of them.
    """
    similarity = w_before @ w_after.T
    cost = -similarity
    if e_before is not None and e_after is not None:
        cost = cost + TIE_BREAK_PER_EV * np.abs(e_after[None, :] - e_before[:, None])
    rows, cols = linear_sum_assignment(cost)
    perm = np.empty(len(rows), dtype=int)
    perm[rows] = cols
    identity = np.arange(len(perm))
    gain = float(similarity[identity, perm].sum() - np.trace(similarity))
    if gain <= margin:
        perm = identity
    return perm, similarity[identity, perm]


@dataclass
class StepDiagnosis:
    """One frame-to-frame step across the whole band window."""

    frame_before: int
    frame: int
    frame_gap: int
    classification: str
    max_abs_shift: float
    median_abs_shift: float
    bands_over_threshold: List[int]
    same_sign_fraction: Optional[float]
    dominant_changes: List[Dict[str, Any]]
    character_permutation: List[int]
    permutation_is_identity: bool
    tracked_max_abs_shift: float
    min_match_overlap: float
    edge_band_involved: bool
    note: str = ""

    def as_row(self, bands: Sequence[int]) -> Dict[str, Any]:
        return {
            "frame_before": self.frame_before,
            "frame": self.frame,
            "frame_gap": self.frame_gap,
            "classification": self.classification,
            "max_abs_shift": self.max_abs_shift,
            "median_abs_shift": self.median_abs_shift,
            "bands_over_threshold": ";".join(map(str, self.bands_over_threshold)),
            "same_sign_fraction": self.same_sign_fraction,
            "dominant_changes": ";".join(
                f"{c['band']}:{c['before']}->{c['after']}" for c in self.dominant_changes
            ),
            "character_follows": ";".join(
                f"{bands[i]}->{bands[j]}" for i, j in enumerate(self.character_permutation) if i != j
            ),
            "tracked_max_abs_shift": self.tracked_max_abs_shift,
            "min_match_overlap": self.min_match_overlap,
            "edge_band_involved": self.edge_band_involved,
            "note": self.note,
        }


STEP_HEADER = [
    "frame_before", "frame", "frame_gap", "classification", "max_abs_shift",
    "median_abs_shift", "bands_over_threshold", "same_sign_fraction",
    "dominant_changes", "character_follows", "tracked_max_abs_shift",
    "min_match_overlap", "edge_band_involved", "note",
]


def diagnose_step(
    series: FragmentSeries,
    before: int,
    after: int,
    jump_threshold: float = DEFAULT_JUMP_THRESHOLD,
    same_sign_min: float = DEFAULT_SAME_SIGN_MIN,
    min_collective_bands: int = DEFAULT_MIN_COLLECTIVE_BANDS,
    match_min: float = DEFAULT_MATCH_MIN,
    permutation_margin: float = DEFAULT_PERMUTATION_MARGIN,
    min_weight_change: float = DEFAULT_MIN_WEIGHT_CHANGE,
    clean_swap_min: float = DEFAULT_CLEAN_SWAP_MIN,
) -> StepDiagnosis:
    """Classify the step between rows *before* and *after* of *series*."""
    bands = [int(b) for b in series.bands]
    e0, e1 = series.energies[before], series.energies[after]
    w0, w1 = series.weights[before], series.weights[after]
    shift = e1 - e0
    abs_shift = np.abs(shift)
    over = [bands[i] for i in np.flatnonzero(abs_shift >= jump_threshold)]
    dom0 = np.argmax(w0, axis=1)
    dom1 = np.argmax(w1, axis=1)
    weight_change = np.max(np.abs(w1 - w0), axis=1)
    changes = [
        {"band": bands[i], "before": series.group_names[dom0[i]],
         "after": series.group_names[dom1[i]], "max_weight_change": float(weight_change[i])}
        for i in range(len(bands))
        if dom0[i] != dom1[i] and weight_change[i] >= min_weight_change
    ]
    marginal = [
        bands[i] for i in range(len(bands))
        if dom0[i] != dom1[i] and weight_change[i] < min_weight_change
    ]
    perm, overlap = character_assignment(w0, w1, e0, e1, permutation_margin)
    identity = bool(np.all(perm == np.arange(len(perm))))
    tracked = np.abs(e1[perm] - e0)
    moved = [i for i in range(len(perm)) if perm[i] != i]
    edge = any(i in (0, len(bands) - 1) for i in moved) or any(
        c["band"] in (bands[0], bands[-1]) for c in changes
    )
    ssf = same_sign_fraction(shift[abs_shift >= jump_threshold]) if over else same_sign_fraction(shift)
    frame_before, frame = int(series.frames[before]), int(series.frames[after])
    gap = frame - frame_before

    note = ""
    clean_swap = bool(moved) and float(np.min(overlap[moved])) >= clean_swap_min
    if clean_swap:
        kind = "index_reordering"
        note = (
            "a clean label swap: the relabelled states keep their composition, so "
            "the fixed indices name different states after the step"
        )
    elif changes or not identity:
        kind = "character_exchange"
        note = (
            "the fragment character carried by a fixed index changed through "
            "mixing; whether this is part of a mixing region needs a window, not one step"
        )
    elif len(over) >= min_collective_bands and ssf is not None and ssf >= same_sign_min:
        kind = "collective_shift"
        note = "several bands moved together with their fragment identity unchanged"
    elif over:
        kind = "single_band_jump"
        note = "a jump with no character change and no accompanying motion"
    else:
        kind = "smooth"
    if float(np.min(overlap)) < match_min and kind in ("index_reordering", "character_exchange"):
        note += "; the character match is weak (strongly mixed states), so the matching is ambiguous"
    if edge and kind in ("index_reordering", "character_exchange"):
        note += (
            "; an edge band of the window is involved, so a state entering from "
            "outside the window cannot be excluded -- widen the band window to check"
        )
    if marginal:
        note += (
            f"; dominant fragment of band(s) {marginal} flipped with less than "
            f"{min_weight_change:g} weight change (a strongly mixed state), not counted"
        )
    if gap != 1:
        note += f"; frames {frame_before} and {frame} are {gap} apart, so the change is not located to one step"

    return StepDiagnosis(
        frame_before=frame_before, frame=frame, frame_gap=gap, classification=kind,
        max_abs_shift=float(np.max(abs_shift)), median_abs_shift=float(np.median(abs_shift)),
        bands_over_threshold=over, same_sign_fraction=ssf, dominant_changes=changes,
        character_permutation=[int(p) for p in perm], permutation_is_identity=identity,
        tracked_max_abs_shift=float(np.max(tracked)),
        min_match_overlap=float(np.min(overlap[moved] if moved else overlap)),
        edge_band_involved=bool(edge), note=note.lstrip("; "),
    )


def detect_jumps(series: FragmentSeries, jump_threshold: float = DEFAULT_JUMP_THRESHOLD):
    """Every (step, band) whose fixed-index energy changes by at least the threshold.

    Only consecutive MD frames are compared: a difference across a gap in the
    loaded frames is not a one-frame jump.
    """
    events = []
    for before, after, gap in series.steps():
        if gap != 1:
            continue
        delta = series.energies[after] - series.energies[before]
        for j in np.flatnonzero(np.abs(delta) >= jump_threshold):
            events.append(
                {
                    "frame_before": int(series.frames[before]),
                    "frame": int(series.frames[after]),
                    "band": int(series.bands[j]),
                    "abs_jump": float(abs(delta[j])),
                    "e_before": float(series.energies[before, j]),
                    "e_after": float(series.energies[after, j]),
                }
            )
    events.sort(key=lambda e: e["abs_jump"], reverse=True)
    return events


JUMP_HEADER = ["frame_before", "frame", "band", "abs_jump", "e_before", "e_after"]


def band_records(series: FragmentSeries, frames: Optional[Sequence[int]] = None) -> List[Dict[str, Any]]:
    """One row per (frame, band): energy, every fragment weight, dominant fragment."""
    index = series.frame_index()
    wanted = series.frames if frames is None else [f for f in sorted(set(frames)) if f in index]
    dom, conf = series.dominant()
    rows = []
    for frame in wanted:
        fi = index[int(frame)]
        for bi, band in enumerate(series.bands):
            row = {"frame": int(frame), "band": int(band), "energy": float(series.energies[fi, bi])}
            for gi, group in enumerate(series.group_names):
                row[group.lower()] = float(series.weights[fi, bi, gi])
            row["dominant"] = series.group_names[dom[fi, bi]]
            row["dominant_weight"] = float(conf[fi, bi])
            rows.append(row)
    return rows


def record_header(series: FragmentSeries) -> List[str]:
    return ["frame", "band", "energy", *[g.lower() for g in series.group_names], "dominant", "dominant_weight"]


@dataclass
class BandSwitchingResult:
    centers: List[int]
    radius: int
    records: List[Dict[str, Any]]
    record_header: List[str]
    steps: List[StepDiagnosis]
    jumps: List[Dict[str, Any]]
    missing_frames: List[int]
    provenance: AuditProvenance
    bands: List[int] = field(default_factory=list)
    group_names: List[str] = field(default_factory=list)

    def step_rows(self) -> List[Dict[str, Any]]:
        return [step.as_row(self.bands) for step in self.steps]

    def summary(self) -> Dict[str, Any]:
        counts = {kind: 0 for kind in STEP_CLASSES}
        for step in self.steps:
            counts[step.classification] += 1
        return {
            "centers": self.centers,
            "radius": self.radius,
            "steps_examined": len(self.steps),
            "classification_counts": counts,
            "jumps_detected": len(self.jumps),
            "missing_frames": self.missing_frames,
            "interpretation": (
                "index_reordering: a clean label swap between indices, states keep "
                "their composition; character_exchange: composition carried by a fixed "
                "index changed through mixing; "
                "collective_shift: several bands moved together with unchanged "
                "identity. No step is called an avoided crossing on the strength of "
                "a small gap."
            ),
        }

    def report_text(self) -> str:
        lines: List[str] = []
        by_frame: Dict[int, List[Dict[str, Any]]] = {}
        for row in self.records:
            by_frame.setdefault(row["frame"], []).append(row)
        step_at = {step.frame: step for step in self.steps}
        groups = [g.lower() for g in self.group_names]
        for center in self.centers:
            lines.append("=" * 100)
            lines.append(f"Center frame {center} (showing +/- {self.radius} frames)")
            lines.append("=" * 100)
            for frame in range(center - self.radius, center + self.radius + 1):
                if frame not in by_frame:
                    lines.append(f"\nFrame {frame}: not available")
                    continue
                step = step_at.get(frame)
                tag = f"   [{step.classification}]" if step else ""
                lines.append(f"\nFrame {frame}{tag}")
                lines.append(" band      energy/eV  " + "".join(f"{g[:9]:>10s}" for g in groups) + "   dominant")
                for row in by_frame[frame]:
                    lines.append(
                        f" {row['band']:>5d}   {row['energy']:>11.6f}  "
                        + "".join(f"{row[g]:>10.3f}" for g in groups)
                        + f"   {row['dominant']}"
                    )
                if step and step.note:
                    lines.append(f"   step {step.frame_before}->{step.frame}: {step.note}")
        return "\n".join(lines)


def analyze_band_switching(
    series: FragmentSeries,
    frames: Optional[Sequence[int]] = None,
    *,
    auto: bool = False,
    radius: int = 2,
    jump_threshold: float = DEFAULT_JUMP_THRESHOLD,
    same_sign_min: float = DEFAULT_SAME_SIGN_MIN,
    min_collective_bands: int = DEFAULT_MIN_COLLECTIVE_BANDS,
    match_min: float = DEFAULT_MATCH_MIN,
    permutation_margin: float = DEFAULT_PERMUTATION_MARGIN,
    min_weight_change: float = DEFAULT_MIN_WEIGHT_CHANGE,
    clean_swap_min: float = DEFAULT_CLEAN_SWAP_MIN,
    max_auto_centers: Optional[int] = None,
) -> BandSwitchingResult:
    """Inspect explicit frames and/or automatically detected jumps.

    For every centre frame, the ``radius`` neighbours on each side are listed
    (energy, fragment weights, dominant fragment per band) and every step
    between loaded neighbours is classified by :func:`diagnose_step`.
    """
    if radius < 0:
        raise AuditInputError("radius must be non-negative")
    jumps = detect_jumps(series, jump_threshold) if auto else []
    centers = sorted({int(f) for f in (frames or [])})
    auto_centers: List[int] = []
    for event in jumps:
        if event["frame"] not in auto_centers:
            auto_centers.append(event["frame"])
    if max_auto_centers is not None:
        auto_centers = auto_centers[:max_auto_centers]
    centers = sorted(set(centers) | set(auto_centers))
    if not centers:
        raise AuditInputError("no frames selected: pass frames and/or auto=True")

    index = series.frame_index()
    wanted = sorted({f for c in centers for f in range(c - radius, c + radius + 1)})
    present = [f for f in wanted if f in index]
    missing = [f for f in wanted if f not in index]
    steps = []
    for frame in present:
        if frame - 1 in index:
            steps.append(
                diagnose_step(series, index[frame - 1], index[frame], jump_threshold,
                              same_sign_min, min_collective_bands, match_min,
                              permutation_margin, min_weight_change, clean_swap_min)
            )
    provenance = AuditProvenance(
        audit="band-switching",
        input_path=series.source.get("root") or series.source.get("manifest")
        or series.source.get("projection_character"),
        frames=frame_range_record(present),
        bands=[int(b) for b in series.bands],
        thresholds={
            "jump_threshold_eV": jump_threshold, "same_sign_min": same_sign_min,
            "min_collective_bands": min_collective_bands, "match_min": match_min,
            "permutation_margin": permutation_margin, "min_weight_change": min_weight_change,
            "clean_swap_min": clean_swap_min,
            "radius": radius, "auto": auto,
        },
        extra={"series_source": series.source, "centers": centers},
    )
    return BandSwitchingResult(
        centers=centers, radius=radius, records=band_records(series, present),
        record_header=record_header(series), steps=steps, jumps=jumps,
        missing_frames=missing, provenance=provenance,
        bands=[int(b) for b in series.bands], group_names=list(series.group_names),
    )
