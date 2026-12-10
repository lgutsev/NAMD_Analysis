"""Audits of the inputs and outputs of a NAMD campaign.

Two families live here.

**NAMD-input audit** (:mod:`.nac`, formerly ``namd_analysis.audit``):
EIGTXT / NATXT dimension checks and pair-resolved coupling statistics, run by
``namd-analysis audit DIRECTORY``.  Its public names are re-exported below so
``from namd_analysis.audit import audit_run`` keeps working.

**Post-NAMD trajectory audits**, run after a campaign to decide what an
abrupt KS-energy excursion is before anything is concluded from it:

=====================================  ==========================================
:func:`audit_oszicar_convergence`      was every SCF converged? (fast path)
:func:`audit_outcar_convergence`       the same, from OUTCAR (deeper, slower)
:func:`analyze_band_switching`         index reordering, character exchange or
                                       collective motion at a kink?
:func:`analyze_fragment_level_shifts`  did a fragment manifold move rigidly?
:func:`analyze_crossing_window`        gaps, character exchange, convergence and
                                       NAC inside a named window
=====================================  ==========================================

The fragment definition is never built in: every audit that needs one takes
an :class:`~namd_analysis.character.AtomGroupMap` (the same ``atom_groups.json``
a character run uses) or reads a character run's own output.  See
``docs/post_namd_audit.md`` for what each result does and does not establish.

Figures are in :mod:`namd_analysis.audit.plotting`, imported on demand so that
the audits themselves do not load matplotlib.
"""

from .nac import (
    DEFAULT_WARNING_FRACTION,
    PAIR_HEADER,
    REPEATED_CEILING_MIN_SAMPLES,
    TIMESTEP_LIMIT_FRACTIONS,
    AuditError,
    AuditResult,
    PairStat,
    audit_run,
)
from .band_tracking import BandSwitchingResult, analyze_band_switching, detect_jumps, diagnose_step
from .common import (
    AuditEvent,
    AuditInputError,
    AuditProvenance,
    band_selection,
    discover_frame_dirs,
    load_events_file,
    resolve_events,
    select_frames,
)
from .convergence import (
    ConvergenceAudit,
    audit_oszicar_convergence,
    audit_outcar_convergence,
    parse_oszicar,
    parse_outcar,
    read_incar,
)
from .crossing_diagnostics import (
    CrossingAudit,
    EventDiagnosis,
    analyze_crossing_window,
    analyze_crossing_windows,
)
from .fragment_shifts import INTERPRETATION as FRAGMENT_SHIFT_INTERPRETATION
from .fragment_shifts import FragmentShiftResult, analyze_fragment_level_shifts
from .series import (
    FragmentSeries,
    load_fragment_series_from_character,
    load_fragment_series_from_frames,
    load_fragment_series_from_manifest,
    normalize_fragment_weights,
)

__all__ = [
    # NAMD-input (coupling) audit
    "DEFAULT_WARNING_FRACTION", "PAIR_HEADER", "REPEATED_CEILING_MIN_SAMPLES",
    "TIMESTEP_LIMIT_FRACTIONS", "AuditError", "AuditResult", "PairStat", "audit_run",
    # post-NAMD audits
    "AuditEvent", "AuditInputError", "AuditProvenance", "BandSwitchingResult",
    "ConvergenceAudit", "CrossingAudit", "EventDiagnosis", "FragmentSeries",
    "FragmentShiftResult", "FRAGMENT_SHIFT_INTERPRETATION",
    "analyze_band_switching", "analyze_crossing_window", "analyze_crossing_windows",
    "analyze_fragment_level_shifts", "audit_oszicar_convergence", "audit_outcar_convergence",
    "band_selection", "detect_jumps", "diagnose_step", "discover_frame_dirs",
    "load_events_file", "load_fragment_series_from_character",
    "load_fragment_series_from_frames", "load_fragment_series_from_manifest",
    "normalize_fragment_weights", "parse_oszicar", "parse_outcar", "read_incar",
    "resolve_events", "select_frames",
]
