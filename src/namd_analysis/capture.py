"""How much of a state the fragment character actually describes.

PROCAR character is ``w_ig = W_ig / C_i`` with ``C_i = sum_g W_ig`` the
PAW-sphere weight that fell inside the declared groups.  Two facts decide what
low capture can and cannot do to it:

* Dividing by ``C_i`` scales every group of one frame/band sample by the same
  factor.  It **cannot** change which group dominates or the ratio between two
  groups, so it cannot create a dominance swap, or mixing between groups that
  have no raw weight, out of nothing.  A "raw swap" check on one sample is
  therefore always identical to the normalized one and is not reported.
* What it can do is (a) inflate a small share: ``W = 0.045`` at ``C = 0.445``
  reads as ``w = 0.10``, while the weight outside every sphere is unassigned and
  could change the picture, and (b) move ``w`` between two frames when only
  ``C`` moved.

So a low-capture sample is reported as character that is **undetermined**, not
mixed, and a change of character between two frames is split exactly into
the part carried by the raw weights and the part carried by the denominator.
Neither check repairs or discards anything.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

#: How far below the campaign median a sample's capture may fall before its
#: character is called undetermined, in absolute captured weight.
DEFAULT_CAPTURE_MARGIN = 0.05

#: Share of a normalized change carried by the denominator above which the
#: change is called a normalization effect rather than a change of raw weight.
DENOMINATOR_SHARE_LIMIT = 0.5

#: Per-sample character labels.
DOMINANT = "dominant"
MIXED = "mixed"
UNDETERMINED = "undetermined"

#: Outcomes of :func:`normalization_check`.
RAW_CONFIRMED = "raw_confirmed"
LOW_CAPTURE = "raw_confirmed_low_capture"
SUSPECT = "normalization_suspect"
NOT_EVALUATED = "not_evaluated"

CHECK_ORDER = (SUSPECT, LOW_CAPTURE, RAW_CONFIRMED, NOT_EVALUATED)

CHECK_NOTE = (
    "normalization_check splits each band's largest change of normalized "
    "fragment weight between two frames exactly into a raw-weight term "
    "(W_after - W_before) / C_after and a denominator term "
    "W_before * (1/C_after - 1/C_before). 'normalization_suspect': the "
    f"denominator term carries at least {DENOMINATOR_SHARE_LIMIT:g} of the "
    "change, so the character moved mainly because the captured weight moved. "
    "'raw_confirmed_low_capture': the raw weights carry the change, but one of "
    "the frames has low capture, so the size of the change is inflated by 1/C "
    "and the unassigned weight is not described. 'raw_confirmed': the raw "
    "weights carry the change and capture is adequate at both frames. "
    "'not_evaluated': no captured weight was available"
)


def capture_rule(
    threshold: float,
    margin: Optional[float] = DEFAULT_CAPTURE_MARGIN,
    reference: Optional[float] = None,
) -> Dict[str, Any]:
    """The low-capture definition in force, for a report."""
    floor = None if reference is None or margin is None else float(reference - margin)
    text = f"captured < {threshold:g}"
    if floor is not None:
        text += f" or captured < campaign median {reference:.4g} - {margin:g} = {floor:.4g}"
    return {
        "min_projection_weight": float(threshold),
        "capture_margin": None if margin is None else float(margin),
        "reference_median_capture": None if reference is None else float(reference),
        "low_capture_floor": floor,
        "definition": text,
    }


def low_capture_mask(
    captured: np.ndarray,
    threshold: float,
    margin: Optional[float] = DEFAULT_CAPTURE_MARGIN,
    reference: Optional[float] = None,
) -> np.ndarray:
    """``True`` where too little of the state was captured to read its character.

    Low means below ``threshold`` (the atom-group map's
    ``min_projection_weight``), or more than ``margin`` below ``reference``,
    normally the campaign median capture.  Without a reference only the
    threshold applies: a median over a few frames of one window is not a
    campaign median.
    """
    captured = np.asarray(captured, dtype=float)
    low = captured < threshold
    if reference is not None and margin is not None:
        low = low | (captured < reference - margin)
    return low


def raw_weights(weights: np.ndarray, captured: np.ndarray) -> np.ndarray:
    """``W_ig = w_ig * C_i``: the PAW-sphere weight before normalization."""
    return np.asarray(weights, dtype=float) * np.asarray(captured, dtype=float)[..., None]


def character_labels(
    weights: np.ndarray,
    low_capture: np.ndarray,
    dominance_threshold: float,
) -> np.ndarray:
    """``dominant`` / ``mixed`` / ``undetermined`` for every sample.

    A sample whose largest normalized weight is below ``dominance_threshold``
    is ``mixed`` only when its capture is adequate; otherwise its mixing is a
    distribution of less than the state and is ``undetermined``.  Dominance is
    unaffected by normalization, so a dominant sample stays ``dominant`` at
    any capture.
    """
    confidence = np.max(np.asarray(weights, dtype=float), axis=-1)
    labels = np.full(confidence.shape, DOMINANT, dtype=object)
    weak = confidence < dominance_threshold
    labels[weak & ~low_capture] = MIXED
    labels[weak & low_capture] = UNDETERMINED
    return labels


def normalization_check(
    w_before: np.ndarray,
    w_after: np.ndarray,
    c_before: float,
    c_after: float,
    low_before: bool,
    low_after: bool,
) -> Dict[str, Any]:
    """Was a change of normalized character carried by the raw weights?

    ``w_after - w_before`` is split exactly, for every group, into
    ``(W_after - W_before) / C_after`` (raw weight moved) and
    ``W_before * (1/C_after - 1/C_before)`` (denominator moved).  The split is
    read on the group whose normalized weight changed most.
    """
    w_before = np.asarray(w_before, dtype=float)
    w_after = np.asarray(w_after, dtype=float)
    raw_before = w_before * c_before
    raw_after = w_after * c_after
    raw_term = (raw_after - raw_before) / c_after
    denominator_term = raw_before * (1.0 / c_after - 1.0 / c_before)
    g = int(np.argmax(np.abs(w_after - w_before)))
    moved = abs(raw_term[g]) + abs(denominator_term[g])
    share = float(abs(denominator_term[g]) / moved) if moved > 0.0 else 0.0
    if share >= DENOMINATOR_SHARE_LIMIT:
        status = SUSPECT
    elif low_before or low_after:
        status = LOW_CAPTURE
    else:
        status = RAW_CONFIRMED
    mean_capture = 0.5 * (c_before + c_after)
    return {
        "group_index": g,
        "normalized_change": float(w_after[g] - w_before[g]),
        "raw_change": float(raw_after[g] - raw_before[g]),
        "denominator_share": share,
        "captured_before": float(c_before),
        "captured_after": float(c_after),
        "capture_relative_change": float(abs(c_after - c_before) / mean_capture)
        if mean_capture > 0.0
        else float("nan"),
        "status": status,
    }


def worst_status(*statuses: Optional[str]) -> str:
    """The most cautious of several check outcomes."""
    present = [s for s in statuses if s is not None]
    for status in CHECK_ORDER:
        if status in present:
            return status
    return NOT_EVALUATED
