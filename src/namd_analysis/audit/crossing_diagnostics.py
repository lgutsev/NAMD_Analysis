"""Named event windows: gaps, fragment-character evolution, convergence, NAC.

For each named window, and each pair of the bands it concerns, this module
reports:

* the energies of those bands at every frame of the window (and padding),
* the minimum gap inside the window, where it occurs, and the gaps at the
  window edges,
* the fragment character of both bands at the window edges and at the minimum
  gap, and a *character contrast* ``D = 0.5 * sum_g |w_1g - w_2g|`` (0 when the
  two states have identical composition, 1 when they share none),
* whether the two bands **exchanged** dominant character across the window,
* the SCF convergence status of every frame in the window, if audited,
* the largest |NAC| between the two states in the window, if NATXT is given,
* when the series carries captured weight, a normalization check of each
  band's change across the window (first to last frame): whether the raw
  PAW-sphere weights or the captured-weight denominator carried it, and how
  far the capture moved (see :mod:`namd_analysis.capture`).

Labels are deliberately conservative.  An avoided crossing is a statement
about diabatic states and their coupling; a PROCAR and an EIGTXT do not
contain a diabatic transformation, so nothing here *confirms* one:

``avoided_crossing_like``
    the pair exchanges dominant character across the window **and** the gap
    has an interior minimum below ``gap_threshold`` **and** the two states are
    most mixed near that minimum.  Reported as "consistent with an avoided
    crossing".
``character_exchange_region``
    the pair exchanges character, but the gap and mixing pattern do not
    single out one interior minimum.
``small_gap_without_exchange``
    the states come close but keep their identities.  A small gap alone is
    not read as an avoided crossing.
``no_exchange``
    neither.

A window whose role is ``control`` is never given a crossing label.

Several windows from one trajectory are several regions of one recycled
nuclear trajectory.  They are analyzed and reported one by one; nothing here
averages, pools or combines them, and there is no aggregate across windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .. import capture as cap
from .common import NOT_POOLED_NOTE, AuditEvent, AuditInputError, AuditProvenance
from .series import FragmentSeries

LABELS = {
    "avoided_crossing_like": "consistent with an avoided crossing (avoided-crossing-like region)",
    "character_exchange_region": "character-exchange region",
    "small_gap_without_exchange": "small gap without character exchange; not read as an avoided crossing",
    "no_exchange": "no character exchange",
    "control": "control window; no crossing interpretation is attached",
    "insufficient_frames": "too few frames of the window are available to classify",
}

DEFAULT_GAP_THRESHOLD = 0.05  # eV
DEFAULT_PADDING = 0
#: Captured-projection floor for the window normalization check.  A median over
#: a few window frames is not a campaign median, so only this floor applies.
DEFAULT_MIN_CAPTURE = 0.5


def character_contrast(w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """Total-variation distance between two fragment compositions, per frame."""
    return 0.5 * np.sum(np.abs(np.asarray(w1) - np.asarray(w2)), axis=-1)


@dataclass
class PairDiagnosis:
    event: str
    band_a: int
    band_b: int
    classification: str
    label: str
    min_gap: Optional[float]
    min_gap_frame: Optional[int]
    gap_first: Optional[float]
    gap_last: Optional[float]
    interior_minimum: bool
    exchanged: bool
    dominant_a_first: Optional[str]
    dominant_a_last: Optional[str]
    dominant_b_first: Optional[str]
    dominant_b_last: Optional[str]
    contrast_first: Optional[float]
    contrast_last: Optional[float]
    min_contrast: Optional[float]
    min_contrast_frame: Optional[int]
    weights_at_min_gap: Dict[str, Dict[str, float]] = field(default_factory=dict)
    nac: Optional[Dict[str, Any]] = None
    normalization_check: str = cap.NOT_EVALUATED
    denominator_share_a: Optional[float] = None
    denominator_share_b: Optional[float] = None
    min_captured: Optional[float] = None
    capture_relative_range_a: Optional[float] = None
    capture_relative_range_b: Optional[float] = None

    def as_row(self) -> Dict[str, Any]:
        row = {k: getattr(self, k) for k in PAIR_HEADER if hasattr(self, k)}
        row["min_gap_meV"] = None if self.min_gap is None else 1000.0 * self.min_gap
        if self.nac:
            row["max_abs_nac"] = self.nac.get("max_abs_nac")
            row["max_abs_nac_frame"] = self.nac.get("max_abs_nac_frame")
            row["abs_nac_at_min_gap"] = self.nac.get("abs_nac_at_min_gap")
        return row


PAIR_HEADER = [
    "event", "band_a", "band_b", "classification", "label", "min_gap", "min_gap_meV",
    "min_gap_frame", "gap_first", "gap_last", "interior_minimum", "exchanged",
    "dominant_a_first", "dominant_a_last", "dominant_b_first", "dominant_b_last",
    "contrast_first", "contrast_last", "min_contrast", "min_contrast_frame",
    "max_abs_nac", "max_abs_nac_frame", "abs_nac_at_min_gap",
    "normalization_check", "denominator_share_a", "denominator_share_b", "min_captured",
    "capture_relative_range_a", "capture_relative_range_b",
]


@dataclass
class EventDiagnosis:
    event: AuditEvent
    bands: List[int]
    frames_requested: List[int]
    frames_available: List[int]
    frames_missing: List[int]
    pairs: List[PairDiagnosis]
    trace_rows: List[Dict[str, Any]]
    convergence: Optional[Dict[str, Any]]
    padding: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "event": self.event.as_dict(),
            "bands": self.bands,
            "padding": self.padding,
            "frames_in_window": len(self.frames_requested),
            "frames_available_in_window": len(self.frames_available),
            "frames_missing_in_window": self.frames_missing,
            "pairs": [pair.as_row() | {"weights_at_min_gap": pair.weights_at_min_gap}
                      for pair in self.pairs],
            "convergence": self.convergence,
        }


def _dominant(series: FragmentSeries, fi: int, bi: int) -> str:
    return series.group_names[int(np.argmax(series.weights[fi, bi]))]


def _window_capture(series: FragmentSeries, rows: Sequence[int], a: int, b: int,
                    min_capture: float) -> Dict[str, Any]:
    """Normalization check of both bands from the first to the last window frame."""
    if series.captured is None:
        return {}
    first, last = rows[0], rows[-1]
    out: Dict[str, Any] = {}
    statuses = []
    lows = []
    for key, col in (("a", a), ("b", b)):
        column = series.captured[rows, col]
        low = cap.low_capture_mask(column, min_capture)
        check = cap.normalization_check(
            series.weights[first, col], series.weights[last, col],
            float(series.captured[first, col]), float(series.captured[last, col]),
            bool(low[0]), bool(low[-1]),
        )
        statuses.append(check["status"])
        lows.append(float(np.min(column)))
        out[f"denominator_share_{key}"] = check["denominator_share"]
        mean = float(np.mean(column))
        out[f"capture_relative_range_{key}"] = (
            float((np.max(column) - np.min(column)) / mean) if mean > 0 else None
        )
    out["normalization_check"] = cap.worst_status(*statuses)
    out["min_captured"] = min(lows)
    return out


def _nac_summary(couplings, bmin: int, band_a: int, band_b: int, frames: Sequence[int],
                 min_gap_frame: Optional[int]) -> Dict[str, Any]:
    i, j = band_a - bmin, band_b - bmin
    nstates = couplings.energies.shape[1]
    if not (0 <= i < nstates and 0 <= j < nstates):
        return {"available": False, "note": f"bands {band_a}/{band_b} are outside the NAMD basis"}
    lookup = {int(f): k for k, f in enumerate(couplings.frames)}
    rows = [(f, lookup[f]) for f in frames if f in lookup]
    if couplings.nac is None or not rows:
        return {"available": False, "note": "no NATXT rows cover this window"}
    values = [(f, float(couplings.nac[k, i, j])) for f, k in rows]
    frame_max, value_max = max(values, key=lambda item: item[1])
    at_gap = dict(values).get(min_gap_frame) if min_gap_frame is not None else None
    return {
        "available": True,
        "states": [i, j],
        "max_abs_nac": value_max,
        "max_abs_nac_frame": frame_max,
        "abs_nac_at_min_gap": at_gap,
        "unit": "eV",
        "rows_used": len(values),
        "frame_convention": "NATXT row r is MD frame couplings.frames[r]",
    }


def analyze_crossing_window(
    series: FragmentSeries,
    event: AuditEvent,
    *,
    bands: Optional[Sequence[int]] = None,
    padding: int = DEFAULT_PADDING,
    gap_threshold: float = DEFAULT_GAP_THRESHOLD,
    convergence_status: Optional[Mapping[int, str]] = None,
    couplings=None,
    nac_bmin: Optional[int] = None,
    min_capture: float = DEFAULT_MIN_CAPTURE,
) -> EventDiagnosis:
    """Diagnose one named window.  Only this window's frames enter its numbers."""
    target = sorted(int(b) for b in (bands or event.bands or series.bands))
    band_at = series.band_index()
    absent = [b for b in target if b not in band_at]
    if absent:
        raise AuditInputError(f"event {event.name}: bands {absent} are not in the loaded window")
    if len(target) < 2:
        raise AuditInputError(f"event {event.name}: at least two bands are needed for a gap")
    frame_at = series.frame_index()
    requested = event.frames(0)
    available = [f for f in requested if f in frame_at]
    missing = [f for f in requested if f not in frame_at]
    shown = [f for f in event.frames(padding) if f in frame_at]

    trace_rows: List[Dict[str, Any]] = []
    for frame in shown:
        fi = frame_at[frame]
        for band in target:
            bi = band_at[band]
            row = {
                "event": event.name, "frame": frame, "in_window": event.contains(frame),
                "band": band, "energy": float(series.energies[fi, bi]),
            }
            for gi, group in enumerate(series.group_names):
                row[group.lower()] = float(series.weights[fi, bi, gi])
            row["dominant"] = _dominant(series, fi, bi)
            trace_rows.append(row)

    pairs: List[PairDiagnosis] = []
    rows_in = [frame_at[f] for f in available]
    for band_a, band_b in combinations(target, 2):
        a, b = band_at[band_a], band_at[band_b]
        if len(rows_in) < 2:
            pairs.append(PairDiagnosis(
                event.name, band_a, band_b, "insufficient_frames", LABELS["insufficient_frames"],
                None, None, None, None, False, False, None, None, None, None, None, None, None, None,
            ))
            continue
        gaps = np.abs(series.energies[rows_in, a] - series.energies[rows_in, b])
        k = int(np.argmin(gaps))
        contrast = character_contrast(series.weights[rows_in, a], series.weights[rows_in, b])
        kc = int(np.argmin(contrast))
        first, last = rows_in[0], rows_in[-1]
        dom = {
            "a_first": _dominant(series, first, a), "a_last": _dominant(series, last, a),
            "b_first": _dominant(series, first, b), "b_last": _dominant(series, last, b),
        }
        exchanged = (
            dom["a_first"] != dom["b_first"]
            and dom["a_first"] == dom["b_last"]
            and dom["b_first"] == dom["a_last"]
        )
        interior = 0 < k < len(gaps) - 1 and gaps[k] < gaps[0] and gaps[k] < gaps[-1]
        mixed_near_gap = abs(kc - k) <= 1
        if event.role == "control":
            kind = "control"
        elif exchanged and interior and gaps[k] <= gap_threshold and mixed_near_gap:
            kind = "avoided_crossing_like"
        elif exchanged:
            kind = "character_exchange_region"
        elif gaps[k] <= gap_threshold:
            kind = "small_gap_without_exchange"
        else:
            kind = "no_exchange"
        min_frame = available[k]
        fi_min = frame_at[min_frame]
        weights_at_min = {
            str(band): {g: float(series.weights[fi_min, idx, gi]) for gi, g in enumerate(series.group_names)}
            for band, idx in ((band_a, a), (band_b, b))
        }
        nac = None
        if couplings is not None:
            if nac_bmin is None:
                raise AuditInputError("nac_bmin is required to map bands onto NATXT states")
            nac = _nac_summary(couplings, nac_bmin, band_a, band_b, available, min_frame)
        pairs.append(PairDiagnosis(
            event=event.name, band_a=band_a, band_b=band_b, classification=kind, label=LABELS[kind],
            min_gap=float(gaps[k]), min_gap_frame=min_frame,
            gap_first=float(gaps[0]), gap_last=float(gaps[-1]), interior_minimum=bool(interior),
            exchanged=bool(exchanged),
            dominant_a_first=dom["a_first"], dominant_a_last=dom["a_last"],
            dominant_b_first=dom["b_first"], dominant_b_last=dom["b_last"],
            contrast_first=float(contrast[0]), contrast_last=float(contrast[-1]),
            min_contrast=float(contrast[kc]), min_contrast_frame=available[kc],
            weights_at_min_gap=weights_at_min, nac=nac,
            **_window_capture(series, rows_in, a, b, min_capture),
        ))

    convergence = None
    if convergence_status is not None:
        statuses = {f: convergence_status.get(f) for f in requested}
        convergence = {
            "frames_audited": sum(1 for s in statuses.values() if s is not None),
            "not_audited": [f for f, s in statuses.items() if s is None],
            "pass": sum(1 for s in statuses.values() if s == "PASS"),
            "warn": [f for f, s in statuses.items() if s == "WARN"],
            "fail": [f for f, s in statuses.items() if s == "FAIL"],
            "all_pass": all(s == "PASS" for s in statuses.values()),
        }
    return EventDiagnosis(
        event=event, bands=target, frames_requested=requested, frames_available=available,
        frames_missing=missing, pairs=pairs, trace_rows=trace_rows, convergence=convergence,
        padding=padding,
    )


@dataclass
class CrossingAudit:
    events: List[EventDiagnosis]
    provenance: AuditProvenance

    def pair_rows(self) -> List[Dict[str, Any]]:
        return [pair.as_row() for event in self.events for pair in event.pairs]

    def trace_rows(self) -> List[Dict[str, Any]]:
        return [row for event in self.events for row in event.trace_rows]

    def summary(self) -> Dict[str, Any]:
        # Per event only.  There is intentionally no cross-event statistic.
        return {
            "events": [event.as_dict() for event in self.events],
            "pooled": False,
            "not_pooled_note": NOT_POOLED_NOTE,
            "labels": LABELS,
            "normalization_check_note": cap.CHECK_NOTE,
            "language": (
                "'avoided_crossing_like' means consistent with an avoided crossing. "
                "Nothing here confirms one: a PROCAR and an EIGTXT carry no diabatic "
                "transformation, and a small gap alone is never read as one."
            ),
        }

    def summary_text(self) -> str:
        lines = ["Event-window crossing diagnostics", "=" * 72]
        for event in self.events:
            e = event.event
            lines.append(f"{e.name}  frames {e.first}-{e.last}  role={e.role}")
            if event.frames_missing:
                lines.append(f"  missing frames: {event.frames_missing}")
            for pair in event.pairs:
                gap = "n/a" if pair.min_gap is None else f"{1000 * pair.min_gap:.1f} meV at frame {pair.min_gap_frame}"
                lines.append(f"  bands {pair.band_a}/{pair.band_b}: min gap = {gap}; {pair.label}")
                if pair.normalization_check != cap.NOT_EVALUATED:
                    lines.append(
                        f"      normalization check: {pair.normalization_check} "
                        f"(min captured {pair.min_captured:.3g})"
                    )
                if pair.nac and pair.nac.get("available"):
                    lines.append(
                        f"      max |NAC| = {pair.nac['max_abs_nac']:.4g} eV at frame "
                        f"{pair.nac['max_abs_nac_frame']}"
                    )
            if event.convergence is not None:
                c = event.convergence
                lines.append(
                    f"  SCF: {c['pass']}/{len(event.frames_requested)} PASS"
                    + (f", FAIL {c['fail']}" if c["fail"] else "")
                    + (f", WARN {c['warn']}" if c["warn"] else "")
                    + (f", not audited {c['not_audited']}" if c["not_audited"] else "")
                )
        lines.append("")
        lines.append(NOT_POOLED_NOTE)
        return "\n".join(lines)


def analyze_crossing_windows(
    series: FragmentSeries,
    events: Sequence[AuditEvent],
    *,
    padding: int = DEFAULT_PADDING,
    gap_threshold: float = DEFAULT_GAP_THRESHOLD,
    convergence_status: Optional[Mapping[int, str]] = None,
    couplings=None,
    nac_bmin: Optional[int] = None,
    convergence_source: Optional[str] = None,
    min_capture: float = DEFAULT_MIN_CAPTURE,
) -> CrossingAudit:
    """Run :func:`analyze_crossing_window` on each event, separately."""
    if not events:
        raise AuditInputError("no event windows were given")
    results = [
        analyze_crossing_window(
            series, event, padding=padding, gap_threshold=gap_threshold,
            convergence_status=convergence_status, couplings=couplings, nac_bmin=nac_bmin,
            min_capture=min_capture,
        )
        for event in events
    ]
    provenance = AuditProvenance(
        audit="crossings",
        input_path=series.source.get("root") or series.source.get("manifest")
        or series.source.get("projection_character"),
        frames={"per_event": {e.name: [e.first, e.last] for e in events}, "padding": padding},
        bands=[int(b) for b in series.bands],
        thresholds={"gap_threshold_eV": gap_threshold, "contrast_definition": "0.5*sum_g|w_ag-w_bg|",
                    "min_capture": min_capture},
        events=[event.as_dict() for event in events],
        extra={
            "series_source": series.source,
            "convergence_source": convergence_source,
            "nac": None if couplings is None else {
                "bmin": nac_bmin, "unit_declared": couplings.nac_unit, "dt_fs": couplings.dt_fs,
            },
        },
    )
    return CrossingAudit(results, provenance)
