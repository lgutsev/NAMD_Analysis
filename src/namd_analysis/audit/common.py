"""Frame discovery, frame/band selection, event windows and audit provenance.

Every post-NAMD audit needs the same four things before it looks at a single
number: which frame directories exist, which of them were asked for, which
bands, and -- for the event-based diagnostics -- which named windows.  They are
decided here once so the audits cannot disagree about them.

Frame labels are the **directory names**, read as integers.  They are never a
row position: a list of loaded frames that starts at ``0001`` or has a gap is
still addressed by the number on the directory, so frame 1574 means the
directory ``1574`` whatever else was or was not loaded.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..ensemble import EPISODE_ROLES, EnsembleError, parse_episode_window
from ..provenance import environment, fingerprint


class AuditInputError(ValueError):
    """Raised when an audit's inputs cannot be resolved without guessing."""


#: A frame directory is named by digits alone (``0001``, ``1574``, ``12``).
FRAME_DIR_PATTERN = re.compile(r"^\d+$")

#: Stated in every multi-event output, because the windows share one trajectory.
NOT_POOLED_NOTE = (
    "each named window is a distinct region of the SAME trajectory. The windows are "
    "NOT independent samples and NOT replicates of one another, so nothing here "
    "averages, pools or combines them: each is analyzed and reported on its own. A "
    "window whose role is 'control' is a labelled comparison window, not an avoided "
    "crossing"
)


# --------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------


def discover_frame_dirs(
    root, required_file: Optional[str] = None, pattern=FRAME_DIR_PATTERN
) -> Dict[int, Path]:
    """Numbered frame directories directly under *root*, keyed by their label.

    ``required_file`` keeps only directories that contain that file.  The
    convergence audit leaves it unset on purpose: a frame whose OSZICAR is
    missing is a finding, and dropping the directory would hide it.

    Two directories whose names parse to one label (``0012`` and ``12``) are
    refused rather than resolved by picking one.
    """
    root = Path(root)
    if not root.is_dir():
        raise AuditInputError(f"{root}: not a directory")
    found: Dict[int, Path] = {}
    for child in sorted(root.iterdir()):
        if not child.is_dir() or not pattern.match(child.name):
            continue
        if required_file is not None and not (child / required_file).is_file():
            continue
        label = int(child.name)
        if label in found:
            raise AuditInputError(
                f"{root}: directories {found[label].name!r} and {child.name!r} both "
                f"name frame {label}; rename one so each frame has one directory"
            )
        found[label] = child
    if not found:
        what = f" containing {required_file}" if required_file else ""
        raise AuditInputError(f"{root}: no numbered frame directories{what} were found")
    return dict(sorted(found.items()))


def select_frames(
    available: Iterable[int],
    frame_min: Optional[int] = None,
    frame_max: Optional[int] = None,
    frames: Optional[Sequence[int]] = None,
) -> List[int]:
    """The requested frames that exist, in ascending order.

    ``frames`` names frames explicitly; ``frame_min``/``frame_max`` bound the
    selection inclusively.  Both may be combined.  An explicit frame that does
    not exist is an error, because silently auditing fewer frames than were
    asked for reads as a clean result.
    """
    pool = sorted({int(frame) for frame in available})
    if frames:
        wanted = sorted({int(frame) for frame in frames})
        missing = sorted(set(wanted) - set(pool))
        if missing:
            raise AuditInputError(
                f"requested frame(s) {missing[:10]}{'...' if len(missing) > 10 else ''} "
                "do not exist in the input"
            )
        pool = wanted
    if frame_min is not None:
        pool = [frame for frame in pool if frame >= frame_min]
    if frame_max is not None:
        pool = [frame for frame in pool if frame <= frame_max]
    if not pool:
        raise AuditInputError(
            f"no frames remain after selection (frame_min={frame_min}, "
            f"frame_max={frame_max}, frames={list(frames) if frames else None})"
        )
    return pool


def band_selection(
    band_min: Optional[int] = None,
    band_max: Optional[int] = None,
    bands: Optional[Sequence[int]] = None,
) -> List[int]:
    """One-based VASP band numbers, from an explicit list or an inclusive range."""
    if bands:
        chosen = sorted({int(band) for band in bands})
    elif band_min is not None and band_max is not None:
        if band_max < band_min:
            raise AuditInputError(f"band_max {band_max} is below band_min {band_min}")
        chosen = list(range(int(band_min), int(band_max) + 1))
    else:
        raise AuditInputError(
            "a band window is required: pass bands, or both band_min and band_max. "
            "No default window is assumed, because the right one depends on the basis"
        )
    if chosen[0] < 1:
        raise AuditInputError("VASP band numbers are one-based positive integers")
    return chosen


def frame_range_record(frames: Sequence[int]) -> Dict[str, Any]:
    """What a frame selection covered, including the holes inside it."""
    frames = sorted(int(frame) for frame in frames)
    if not frames:
        return {"n_frames": 0, "first": None, "last": None, "missing_inside_range": []}
    inside = set(range(frames[0], frames[-1] + 1)) - set(frames)
    missing = sorted(inside)
    return {
        "n_frames": len(frames),
        "first": frames[0],
        "last": frames[-1],
        "n_missing_inside_range": len(missing),
        "missing_inside_range": missing[:50],
        "missing_list_truncated": len(missing) > 50,
    }


# --------------------------------------------------------------------------
# Event windows
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditEvent:
    """One named, inclusive window of MD frames.

    ``bands`` optionally names the bands the event is about (for B1, 978/979).
    ``role`` is ``crossing`` or ``control``: a control window is a comparison
    range and no output may describe it as a crossing.
    """

    name: str
    first: int
    last: int
    bands: Optional[tuple] = None
    role: str = "crossing"

    def frames(self, padding: int = 0) -> List[int]:
        return list(range(self.first - padding, self.last + padding + 1))

    def contains(self, frame: int) -> bool:
        return self.first <= int(frame) <= self.last

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "first": self.first,
            "last": self.last,
            "bands": list(self.bands) if self.bands else None,
            "role": self.role,
            "role_note": EPISODE_ROLES.get(self.role),
        }


def _event_from_record(name: str, record: Any, default_role: str) -> AuditEvent:
    """Accept ``[first, last]``, ``"first:last"`` or a mapping with ``frames``."""
    bands = None
    role = default_role
    if isinstance(record, Mapping):
        role = str(record.get("role", default_role))
        raw_bands = record.get("bands")
        if raw_bands is not None:
            if not isinstance(raw_bands, list) or not raw_bands:
                raise AuditInputError(f"event {name!r}: 'bands' must be a nonempty list")
            bands = tuple(int(band) for band in raw_bands)
        if "frames" in record:
            record = record["frames"]
        elif "first" in record and "last" in record:
            record = [record["first"], record["last"]]
        else:
            raise AuditInputError(
                f"event {name!r} needs 'frames': [FIRST, LAST] or 'first'/'last'"
            )
    if isinstance(record, str):
        spec = f"{name}={record}"
    elif isinstance(record, (list, tuple)) and len(record) == 2:
        spec = f"{name}={int(record[0])}:{int(record[1])}"
    else:
        raise AuditInputError(
            f"event {name!r}: expected [FIRST, LAST], 'FIRST:LAST' or an object, "
            f"got {record!r}"
        )
    try:
        window = parse_episode_window(spec, role=role)
    except EnsembleError as exc:
        raise AuditInputError(str(exc)) from exc
    return AuditEvent(window.name, window.first, window.last, bands=bands, role=window.role)


def load_events_file(path) -> List[AuditEvent]:
    """Read named windows from JSON.

    Two layouts are accepted.  A flat object of ``NAME: window`` pairs::

        {"B1": [1488, 1492], "B2": {"frames": [1687, 1696], "bands": [978, 979, 980]}}

    or the ``episodes`` / ``control_episodes`` blocks of a production profile
    configuration, whose windows are ``"FIRST:LAST"`` strings.
    """
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditInputError(f"{path}: events file could not be read ({exc})") from exc
    if not isinstance(payload, Mapping):
        raise AuditInputError(f"{path}: events file must hold a JSON object")
    events: List[AuditEvent] = []
    if "episodes" in payload or "control_episodes" in payload:
        for name, record in (payload.get("episodes") or {}).items():
            events.append(_event_from_record(str(name), record, "crossing"))
        for name, record in (payload.get("control_episodes") or {}).items():
            events.append(_event_from_record(str(name), record, "control"))
    else:
        for name, record in payload.items():
            if str(name).startswith("_"):
                continue  # "_comment" and similar annotations
            events.append(_event_from_record(str(name), record, "crossing"))
    return events


def parse_event_bands(specs: Sequence[str]) -> Dict[str, tuple]:
    """``NAME=B1,B2,...`` pairs from the command line."""
    out: Dict[str, tuple] = {}
    for spec in specs or ():
        name, sep, values = str(spec).partition("=")
        if not sep or not values.strip():
            raise AuditInputError(f"event bands {spec!r} must read NAME=BAND,BAND,...")
        try:
            out[name.strip()] = tuple(int(item) for item in values.split(",") if item.strip())
        except ValueError as exc:
            raise AuditInputError(f"event bands {spec!r}: non-integer band") from exc
    return out


def resolve_events(
    specs: Sequence[str] = (),
    events_file=None,
    control_specs: Sequence[str] = (),
    event_bands: Optional[Mapping[str, Sequence[int]]] = None,
) -> List[AuditEvent]:
    """Every named window of one audit run, in the order given.

    Names must be unique: the name is the only thing that tells B1 from B2 in
    an output.  Overlapping windows are allowed -- they are different
    questions about the same frames -- but they are still reported separately
    and never merged.
    """
    events: List[AuditEvent] = []
    if events_file:
        events.extend(load_events_file(events_file))
    for spec in specs or ():
        try:
            window = parse_episode_window(spec, default_name="event")
        except EnsembleError as exc:
            raise AuditInputError(str(exc)) from exc
        events.append(AuditEvent(window.name, window.first, window.last, role="crossing"))
    for spec in control_specs or ():
        try:
            window = parse_episode_window(spec, default_name="control", role="control")
        except EnsembleError as exc:
            raise AuditInputError(str(exc)) from exc
        events.append(AuditEvent(window.name, window.first, window.last, role="control"))
    names = [event.name for event in events]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise AuditInputError(
            f"event name(s) {duplicates} are used more than once; names must be distinct"
        )
    if event_bands:
        unknown = sorted(set(event_bands) - set(names))
        if unknown:
            raise AuditInputError(f"bands were given for unknown event(s) {unknown}")
        events = [
            AuditEvent(e.name, e.first, e.last, tuple(event_bands[e.name]), e.role)
            if e.name in event_bands
            else e
            for e in events
        ]
    return events


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


@dataclass
class AuditProvenance:
    """What is needed to reproduce one audit output.

    Built by each audit and written verbatim into its JSON.  ``environment``
    carries the package version and, from a checkout, the git commit and a
    dirty flag.
    """

    audit: str
    input_path: Optional[str] = None
    frames: Dict[str, Any] = field(default_factory=dict)
    bands: Optional[List[int]] = None
    group_definition: Optional[Dict[str, Any]] = None
    thresholds: Dict[str, Any] = field(default_factory=dict)
    events: Optional[List[Dict[str, Any]]] = None
    settings_sources: Dict[str, Any] = field(default_factory=dict)
    inputs: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self, argv: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        return {
            "audit": self.audit,
            "environment": environment(argv),
            "input_path": self.input_path,
            "frames": self.frames,
            "bands": self.bands,
            "group_definition": self.group_definition,
            "thresholds": self.thresholds,
            "events": self.events,
            "settings_sources": self.settings_sources,
            "inputs": self.inputs,
            **self.extra,
        }


def group_definition_record(atom_groups, source=None) -> Dict[str, Any]:
    """Name the file the fragment definition came from, and fingerprint it."""
    record: Dict[str, Any] = {
        "source": str(source) if source is not None else "in-memory AtomGroupMap",
        "groups": {name: len(atoms) for name, atoms in atom_groups.groups.items()},
        "complete_atoms": atom_groups.complete_atoms,
        "normalization": (
            "each band's weights are divided by the raw PROCAR projection captured "
            "inside the declared groups, so they sum to one over the declared groups"
        ),
    }
    if source is not None and Path(source).is_file():
        record["fingerprint"] = fingerprint([source])[0]
    return record
