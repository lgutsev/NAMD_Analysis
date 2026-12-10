"""Were the electronic-structure snapshots behind a NAMD campaign converged?

A NAMD trajectory is built on one static SCF per MD frame.  A frame whose SCF
stopped at ``NELM`` without meeting ``EDIFF`` has eigenvalues and projections
that are not the self-consistent ones, and a KS-energy excursion at that frame
may be nothing more than that.  This module answers the question per frame so
the question can be closed before any excursion is interpreted.

Two readers:

``audit_oszicar_convergence``  (preferred, fast)
    reads the last electronic step of the last SCF cycle from ``OSZICAR``.  An
    OSZICAR is a few kilobytes, so a 2000-frame campaign audits in seconds.

``audit_outcar_convergence``  (secondary, deeper)
    reads ``OUTCAR``: normal termination, the per-cycle electronic iteration
    counter, both energy-change criteria, and VASP's own convergence and
    non-convergence messages.  Several spellings are recognised because the
    OUTCAR layout differs between VASP releases; nothing is assumed about which
    one wrote the file.

Classification, per frame:

``PASS``  the final SCF cycle ended below ``NELM`` and ``|dE| <= EDIFF``.
``WARN``  the file is readable but a required datum could not be established
          (``NELM``/``EDIFF`` unknown, final ``dE`` unparsable).
``FAIL``  the file is missing or empty, the final cycle reached ``NELM``, or
          ``|dE| > EDIFF``.

What a PASS establishes: the SCF met its own stopping criterion.  It does not
establish that the chosen ``EDIFF`` was tight enough for the question being
asked, nor anything about the functional, basis or k-point sampling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .common import (
    AuditInputError,
    AuditProvenance,
    discover_frame_dirs,
    frame_range_record,
    select_frames,
)

STATUSES = ("PASS", "WARN", "FAIL")

#: VASP's documented defaults, used only when an INCAR was found and does not
#: set the tag -- in which case the default is what actually ran.
VASP_DEFAULT_NELM = 60
VASP_DEFAULT_EDIFF = 1.0e-4

_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?"

#: An electronic step: ``DAV:  12  -0.123E+04  -0.456E-05 ...``.  Any short
#: upper-case algorithm tag is accepted (DAV, RMM, CG, SDA, ...), because the
#: tag names the minimiser, and the audit does not depend on which one ran.
_ELECTRONIC = re.compile(
    rf"^\s*([A-Z]{{2,4}})\s*:\s*(\d+)\s+({_NUMBER})\s+({_NUMBER})"
)
#: The ionic-step summary that closes an SCF cycle.  Static runs print
#: ``1 F= ... E0= ... dE= ...``; MD runs print ``1 T= ... E= ... F= ...``.
_IONIC = re.compile(rf"^\s*\d+\s+.*?\bF=\s*({_NUMBER})")
#: A line that starts like an electronic step but whose numbers did not parse
#: (for example a Fortran overflow ``********``).
_ELECTRONIC_PREFIX = re.compile(r"^\s*([A-Z]{2,4})\s*:\s*\d+")

_INCAR_TAG = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def _float(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


# --------------------------------------------------------------------------
# INCAR and the NELM / EDIFF settings
# --------------------------------------------------------------------------


def read_incar(path) -> Dict[str, str]:
    """INCAR tags as upper-case keys and their first value token.

    Comments after ``#`` or ``!`` are dropped and ``;``-separated tags on one
    line are split.  A missing file returns an empty mapping.
    """
    path = Path(path)
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    with path.open("r", errors="replace") as handle:
        for raw in handle:
            line = re.split(r"[#!]", raw, maxsplit=1)[0]
            for chunk in line.split(";"):
                match = _INCAR_TAG.match(chunk)
                if not match or not match.group(2):
                    continue
                values[match.group(1).upper()] = match.group(2).split()[0]
    return values


@dataclass
class ScfSetting:
    """One SCF setting and where it came from."""

    value: Optional[float]
    source: str
    conflict: Optional[str] = None


class ScfSettingsResolver:
    """Resolve ``NELM`` and ``EDIFF`` for each frame, and say where each came from.

    Precedence: an explicit value > the frame's own INCAR > the campaign-root
    INCAR > the VASP default (only when an INCAR was found and omits the tag) >
    unknown.  A frame INCAR that disagrees with the root INCAR is recorded as a
    conflict; the frame's own file wins, because it is the one that ran.
    """

    def __init__(
        self,
        root=None,
        nelm: Optional[int] = None,
        ediff: Optional[float] = None,
        incar_name: str = "INCAR",
    ):
        self.explicit = {"NELM": nelm, "EDIFF": ediff}
        self.incar_name = incar_name
        self.root_incar = Path(root) / incar_name if root is not None else None
        self._root_values = read_incar(self.root_incar) if self.root_incar else {}
        self.root_incar_found = bool(self.root_incar and self.root_incar.is_file())

    def resolve(self, frame_dir, key: str, cast: Callable[[str], Any]) -> ScfSetting:
        explicit = self.explicit.get(key)
        if explicit is not None:
            return ScfSetting(float(explicit), "explicit")
        frame_incar = Path(frame_dir) / self.incar_name
        frame_values = read_incar(frame_incar)
        root_value = self._cast(self._root_values.get(key), cast)
        frame_value = self._cast(frame_values.get(key), cast)
        if frame_value is not None:
            conflict = None
            if root_value is not None and root_value != frame_value:
                conflict = f"root INCAR sets {key}={root_value:g}; frame INCAR {frame_value:g} used"
            return ScfSetting(float(frame_value), "frame INCAR", conflict)
        if root_value is not None:
            return ScfSetting(float(root_value), "root INCAR")
        if frame_incar.is_file() or self.root_incar_found:
            default = VASP_DEFAULT_NELM if key == "NELM" else VASP_DEFAULT_EDIFF
            return ScfSetting(float(default), "VASP default (INCAR found, tag absent)")
        return ScfSetting(None, "not found")

    @staticmethod
    def _cast(raw: Optional[str], cast):
        if raw is None:
            return None
        try:
            return cast(raw)
        except (TypeError, ValueError):
            return None


# --------------------------------------------------------------------------
# OSZICAR
# --------------------------------------------------------------------------


@dataclass
class OszicarRecord:
    """What the last SCF cycle of one OSZICAR says."""

    path: Path
    exists: bool = False
    size_bytes: int = 0
    n_scf_cycles: int = 0
    n_ionic_summaries: int = 0
    final_algorithm: Optional[str] = None
    final_iteration: Optional[int] = None
    final_energy: Optional[float] = None
    final_dE: Optional[float] = None
    final_ionic_energy: Optional[float] = None
    #: Electronic-step lines that looked like one but whose numbers did not parse.
    unparsed_step_lines: int = 0
    #: Iteration count of every SCF cycle, so an earlier ionic step that hit
    #: NELM is visible in a multi-step run.
    cycle_iterations: List[int] = field(default_factory=list)

    @property
    def parse_ok(self) -> bool:
        return self.final_iteration is not None and self.final_dE is not None

    @property
    def final_dE_abs(self) -> Optional[float]:
        return None if self.final_dE is None else abs(self.final_dE)


def parse_oszicar(path) -> OszicarRecord:
    """Read the SCF cycles of one OSZICAR.

    A cycle is closed by an ionic summary line; a trailing cycle without one
    (the normal case for a static run that was killed, and harmless for one
    that finished) is still counted, and it is the cycle that is audited.
    """
    path = Path(path)
    record = OszicarRecord(path=path)
    if not path.is_file():
        return record
    record.exists = True
    record.size_bytes = path.stat().st_size
    if record.size_bytes == 0:
        return record

    cycles: List[List[Tuple[str, int, float, float]]] = []
    current: List[Tuple[str, int, float, float]] = []
    with path.open("r", errors="replace") as handle:
        for line in handle:
            match = _ELECTRONIC.match(line)
            if match:
                try:
                    current.append(
                        (match.group(1), int(match.group(2)),
                         _float(match.group(3)), _float(match.group(4)))
                    )
                except ValueError:
                    record.unparsed_step_lines += 1
                continue
            if _ELECTRONIC_PREFIX.match(line):
                record.unparsed_step_lines += 1
                continue
            match = _IONIC.match(line)
            if match:
                if current:
                    cycles.append(current)
                    current = []
                record.n_ionic_summaries += 1
                try:
                    record.final_ionic_energy = _float(match.group(1))
                except ValueError:
                    pass
    if current:
        cycles.append(current)

    record.n_scf_cycles = len(cycles)
    record.cycle_iterations = [cycle[-1][1] for cycle in cycles]
    if cycles:
        algorithm, iteration, energy, d_e = cycles[-1][-1]
        record.final_algorithm = algorithm
        record.final_iteration = iteration
        record.final_energy = energy
        record.final_dE = d_e
    return record


def classify_scf(
    final_iteration: Optional[int],
    final_dE_abs: Optional[float],
    nelm: Optional[float],
    ediff: Optional[float],
) -> Tuple[str, List[str]]:
    """PASS / WARN / FAIL for one final SCF cycle, with every reason that applies.

    Reaching NELM is a FAIL even when the last ``|dE|`` happens to be below
    EDIFF: VASP stops at NELM whether or not it converged, and the OSZICAR
    ``dE`` is only one of the two quantities its criterion tests.
    """
    status = "PASS"
    reasons: List[str] = []

    def worsen(to: str) -> None:
        nonlocal status
        if STATUSES.index(to) > STATUSES.index(status):
            status = to

    if final_iteration is None:
        return "WARN", ["no parsable electronic step in the final SCF cycle"]
    if nelm is None:
        worsen("WARN")
        reasons.append("NELM unknown; iteration-limit check not performed")
    elif final_iteration >= nelm:
        worsen("FAIL")
        reasons.append(
            f"final SCF iteration {final_iteration} reached NELM={int(nelm)}"
        )
    if final_dE_abs is None:
        worsen("WARN")
        reasons.append("final dE could not be read")
    elif ediff is None:
        worsen("WARN")
        reasons.append("EDIFF unknown; energy-change check not performed")
    elif final_dE_abs > ediff:
        worsen("FAIL")
        reasons.append(f"|dE|={final_dE_abs:.4e} eV exceeds EDIFF={ediff:.4e} eV")
    if status == "PASS":
        reasons.append(
            f"converged: {final_iteration} < NELM={int(nelm)} and "
            f"|dE|={final_dE_abs:.4e} <= EDIFF={ediff:.4e} eV"
        )
    return status, reasons


# --------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------


@dataclass
class ConvergenceAudit:
    """Per-frame convergence rows plus a run-level summary."""

    source: str
    rows: List[Dict[str, Any]]
    header: List[str]
    provenance: AuditProvenance

    def status_of(self) -> Dict[int, str]:
        return {int(row["frame"]): row["status"] for row in self.rows}

    def summary(self) -> Dict[str, Any]:
        counts = {status: 0 for status in STATUSES}
        for row in self.rows:
            counts[row["status"]] += 1
        flagged = [row for row in self.rows if row["status"] != "PASS"]
        return {
            "source": self.source,
            "frames_audited": len(self.rows),
            "pass": counts["PASS"],
            "warn": counts["WARN"],
            "fail": counts["FAIL"],
            "failed_frames": [row["frame"] for row in self.rows if row["status"] == "FAIL"],
            "warned_frames": [row["frame"] for row in self.rows if row["status"] == "WARN"],
            "flagged": [
                {key: row.get(key) for key in (
                    "frame", "status", "final_algorithm", "final_iteration", "nelm",
                    "final_dE_abs", "ediff", "reason",
                )}
                for row in flagged
            ],
            "interpretation": (
                "PASS means the final SCF cycle met VASP's own stopping criterion "
                "(below NELM, |dE| <= EDIFF). It does not say EDIFF was tight enough "
                "for the question asked. WARN means a required datum could not be "
                "established; FAIL means a clear convergence failure was found."
            ),
        }

    def summary_text(self) -> str:
        summary = self.summary()
        lines = [
            f"{self.source} convergence audit",
            "=" * 72,
            f"Frames audited: {summary['frames_audited']}",
            f"PASS: {summary['pass']}   WARN: {summary['warn']}   FAIL: {summary['fail']}",
            "",
        ]
        sources = self.provenance.settings_sources
        for key in ("NELM", "EDIFF"):
            if key in sources:
                lines.append(f"{key} source(s): {', '.join(sources[key])}")
        lines.append("")
        if not summary["flagged"]:
            lines.append("Every audited snapshot passed.")
        else:
            lines.append("Flagged snapshots:")
            for row in summary["flagged"]:
                d_e = row["final_dE_abs"]
                lines.append(
                    f"  frame {row['frame']}  {row['status']}  "
                    f"alg={row['final_algorithm']}  iter={row['final_iteration']}  "
                    f"NELM={_fmt(row['nelm'])}  |dE|={_fmt(d_e, '.4e')}  "
                    f"EDIFF={_fmt(row['ediff'], '.1e')}"
                )
                lines.append(f"      {row['reason']}")
        lines.append("")
        lines.append(summary["interpretation"])
        return "\n".join(lines)


def _fmt(value, spec: str = "g") -> str:
    if value is None:
        return "n/a"
    if spec == "g" and float(value).is_integer():
        return str(int(value))
    return format(value, spec)


def _frame_dirs(root, frame_dirs, frame_min, frame_max, frames) -> Dict[int, Path]:
    if frame_dirs is None:
        if root is None:
            raise AuditInputError("pass a campaign root or an explicit frame_dirs mapping")
        frame_dirs = discover_frame_dirs(root)
    frame_dirs = {int(k): Path(v) for k, v in frame_dirs.items()}
    chosen = select_frames(frame_dirs, frame_min, frame_max, frames)
    return {frame: frame_dirs[frame] for frame in chosen}


OSZICAR_HEADER = [
    "frame", "directory", "status", "reason", "final_algorithm", "final_iteration",
    "nelm", "final_dE", "final_dE_abs", "ediff", "nelm_source", "ediff_source",
    "exists", "size_bytes", "n_scf_cycles", "n_ionic_summaries", "final_energy",
    "final_ionic_energy", "unparsed_step_lines", "settings_conflict",
]


def audit_oszicar_convergence(
    root=None,
    *,
    frame_dirs: Optional[Mapping[int, Any]] = None,
    frame_min: Optional[int] = None,
    frame_max: Optional[int] = None,
    frames: Optional[Sequence[int]] = None,
    nelm: Optional[int] = None,
    ediff: Optional[float] = None,
    oszicar_name: str = "OSZICAR",
    incar_name: str = "INCAR",
) -> ConvergenceAudit:
    """Audit the final SCF cycle of every selected frame from its OSZICAR.

    ``root`` holds numbered frame directories; ``frame_dirs`` may replace the
    discovery with an explicit ``{frame: directory}`` mapping.  ``nelm`` and
    ``ediff`` override what the INCARs say; every row records which source
    supplied the value it was judged against.
    """
    selected = _frame_dirs(root, frame_dirs, frame_min, frame_max, frames)
    resolver = ScfSettingsResolver(root, nelm=nelm, ediff=ediff, incar_name=incar_name)
    rows: List[Dict[str, Any]] = []
    for frame, directory in selected.items():
        nelm_setting = resolver.resolve(directory, "NELM", int)
        ediff_setting = resolver.resolve(directory, "EDIFF", _float)
        record = parse_oszicar(directory / oszicar_name)
        if not record.exists:
            status, reasons = "FAIL", [f"{oszicar_name} missing"]
        elif record.size_bytes == 0:
            status, reasons = "FAIL", [f"{oszicar_name} empty"]
        else:
            status, reasons = classify_scf(
                record.final_iteration, record.final_dE_abs,
                nelm_setting.value, ediff_setting.value,
            )
            if record.unparsed_step_lines:
                reasons.append(
                    f"{record.unparsed_step_lines} electronic-step line(s) could not be parsed"
                )
            if nelm_setting.value is not None and record.cycle_iterations[:-1]:
                earlier = [n for n in record.cycle_iterations[:-1] if n >= nelm_setting.value]
                if earlier:
                    reasons.append(
                        f"{len(earlier)} earlier SCF cycle(s) also reached NELM "
                        "(only the final cycle is classified)"
                    )
        conflicts = "; ".join(
            c for c in (nelm_setting.conflict, ediff_setting.conflict) if c
        )
        rows.append(
            {
                "frame": frame,
                "directory": str(directory),
                "status": status,
                "reason": "; ".join(reasons),
                "final_algorithm": record.final_algorithm,
                "final_iteration": record.final_iteration,
                "nelm": nelm_setting.value,
                "final_dE": record.final_dE,
                "final_dE_abs": record.final_dE_abs,
                "ediff": ediff_setting.value,
                "nelm_source": nelm_setting.source,
                "ediff_source": ediff_setting.source,
                "exists": record.exists,
                "size_bytes": record.size_bytes,
                "n_scf_cycles": record.n_scf_cycles,
                "n_ionic_summaries": record.n_ionic_summaries,
                "final_energy": record.final_energy,
                "final_ionic_energy": record.final_ionic_energy,
                "unparsed_step_lines": record.unparsed_step_lines,
                "settings_conflict": conflicts or None,
            }
        )
    provenance = AuditProvenance(
        audit="convergence-oszicar",
        input_path=str(root) if root is not None else None,
        frames=frame_range_record(list(selected)),
        thresholds={
            "nelm_explicit": nelm,
            "ediff_explicit": ediff,
            "pass_rule": "final iteration < NELM and |dE| <= EDIFF",
        },
        settings_sources=_sources(rows),
        extra={"oszicar_name": oszicar_name, "incar_name": incar_name},
    )
    return ConvergenceAudit("OSZICAR", rows, OSZICAR_HEADER, provenance)


def _sources(rows) -> Dict[str, List[str]]:
    return {
        "NELM": sorted({str(row["nelm_source"]) for row in rows}),
        "EDIFF": sorted({str(row["ediff_source"]) for row in rows}),
    }


# --------------------------------------------------------------------------
# OUTCAR
# --------------------------------------------------------------------------

#: ``----- Iteration    1(  12)  -----``; the spacing and field width vary.
_OUTCAR_ITERATION = re.compile(r"Iteration\s+(\d+)\s*\(\s*(\d+)\s*\)")
_OUTCAR_NELM = re.compile(r"\bNELM\s*=\s*(\d+)")
_OUTCAR_EDIFF = re.compile(rf"\bEDIFF\s*=\s*({_NUMBER})")
#: ``total energy-change (2. order) : 0.12E-05  (-0.34E-06)`` -- the first
#: number is the total-energy change, the second the band-structure change.
_OUTCAR_DE = re.compile(
    rf"energy-change\s*\(2\.\s*order\)\s*:\s*({_NUMBER})\s*\(\s*({_NUMBER})\s*\)"
)
_OUTCAR_DE_SINGLE = re.compile(rf"energy-change\s*\(2\.\s*order\)\s*:\s*({_NUMBER})")
_OUTCAR_TOTEN = re.compile(rf"free\s+energy\s+TOTEN\s*=\s*({_NUMBER})")
_OUTCAR_FERMI = re.compile(rf"E-fermi\s*:\s*({_NUMBER})")
_FOOTER = "general timing and accounting informations for this job"
_EDIFF_REACHED = "aborting loop because ediff is reached"
_EDIFF_NOT_REACHED = "ediff was not reached"


def parse_outcar(path) -> Dict[str, Any]:
    """Extract the convergence evidence one OUTCAR carries.

    The electronic iteration count is taken from the ``Iteration N(M)``
    counter, which every VASP release writes; ``DAV:``/``RMM:`` step lines are
    used as a fallback where a build echoes them.  The iteration count is the
    largest M seen for the last ionic step N.
    """
    path = Path(path)
    rec: Dict[str, Any] = {
        "exists": path.is_file(), "size_bytes": 0, "has_footer": False,
        "nelm": None, "ediff": None, "ionic_steps": 0,
        "iterations_last_ionic": None, "max_iterations_any_ionic": None,
        "last_dE": None, "last_dE_bandstructure": None,
        "ediff_reached_marker": False, "ediff_not_reached_marker": False,
        "final_toten": None, "final_efermi": None, "iteration_counter_format": None,
    }
    if not rec["exists"]:
        return rec
    rec["size_bytes"] = path.stat().st_size
    if rec["size_bytes"] == 0:
        return rec

    per_ionic: Dict[int, int] = {}
    fallback_steps: Dict[int, int] = {}
    current_ionic = 0
    with path.open("r", errors="replace") as handle:
        for line in handle:
            low = line.lower()
            if _FOOTER in low:
                rec["has_footer"] = True
            if _EDIFF_REACHED in low:
                rec["ediff_reached_marker"] = True
            if _EDIFF_NOT_REACHED in low:
                rec["ediff_not_reached_marker"] = True
            match = _OUTCAR_ITERATION.search(line)
            if match:
                current_ionic = int(match.group(1))
                per_ionic[current_ionic] = max(per_ionic.get(current_ionic, 0), int(match.group(2)))
                rec["iteration_counter_format"] = "Iteration N(M)"
                continue
            match = _ELECTRONIC.match(line)
            if match:
                key = current_ionic or 1
                fallback_steps[key] = max(fallback_steps.get(key, 0), int(match.group(2)))
                continue
            if rec["nelm"] is None:
                match = _OUTCAR_NELM.search(line)
                if match:
                    rec["nelm"] = int(match.group(1))
            if rec["ediff"] is None:
                match = _OUTCAR_EDIFF.search(line)
                if match:
                    rec["ediff"] = _float(match.group(1))
            match = _OUTCAR_DE.search(line)
            if match:
                rec["last_dE"] = _float(match.group(1))
                rec["last_dE_bandstructure"] = _float(match.group(2))
                continue
            match = _OUTCAR_DE_SINGLE.search(line)
            if match:
                rec["last_dE"] = _float(match.group(1))
                continue
            match = _OUTCAR_TOTEN.search(line)
            if match:
                rec["final_toten"] = _float(match.group(1))
                continue
            match = _OUTCAR_FERMI.search(line)
            if match:
                rec["final_efermi"] = _float(match.group(1))

    counts = per_ionic or fallback_steps
    if not per_ionic and fallback_steps:
        rec["iteration_counter_format"] = "electronic step lines"
    if counts:
        rec["ionic_steps"] = max(counts)
        rec["iterations_last_ionic"] = counts[max(counts)]
        rec["max_iterations_any_ionic"] = max(counts.values())
    return rec


OUTCAR_HEADER = [
    "frame", "directory", "status", "reason", "iterations_last_ionic", "nelm",
    "last_dE", "last_dE_bandstructure", "ediff", "nelm_source", "ediff_source",
    "has_footer", "ediff_reached_marker", "ediff_not_reached_marker",
    "max_iterations_any_ionic", "ionic_steps", "iteration_counter_format",
    "final_toten", "final_efermi", "exists", "size_bytes",
]


def classify_outcar(rec: Mapping[str, Any], nelm, ediff) -> Tuple[str, List[str]]:
    """PASS / WARN / FAIL from the OUTCAR evidence."""
    if not rec["exists"]:
        return "FAIL", ["OUTCAR missing"]
    if rec["size_bytes"] == 0:
        return "FAIL", ["OUTCAR empty"]
    d_e = rec["last_dE"]
    status, reasons = classify_scf(
        rec["iterations_last_ionic"], None if d_e is None else abs(d_e), nelm, ediff
    )
    if not rec["has_footer"]:
        status = "FAIL"
        reasons.insert(0, "timing footer absent: the run did not terminate normally")
    if rec["ediff_not_reached_marker"]:
        status = "FAIL"
        reasons.append("VASP reports that EDIFF was not reached")
    bs = rec["last_dE_bandstructure"]
    if bs is not None and ediff is not None and abs(bs) > ediff and status == "PASS":
        status = "WARN"
        reasons.append(f"band-structure energy change {abs(bs):.3e} exceeds EDIFF")
    if rec["ediff_reached_marker"]:
        reasons.append("VASP 'EDIFF is reached' marker present")
    return status, reasons


def audit_outcar_convergence(
    root=None,
    *,
    frame_dirs: Optional[Mapping[int, Any]] = None,
    frame_min: Optional[int] = None,
    frame_max: Optional[int] = None,
    frames: Optional[Sequence[int]] = None,
    nelm: Optional[int] = None,
    ediff: Optional[float] = None,
    outcar_name: str = "OUTCAR",
    incar_name: str = "INCAR",
) -> ConvergenceAudit:
    """Deeper, slower check from OUTCAR.

    NELM and EDIFF are taken, in order, from an explicit value, the value the
    OUTCAR itself echoes, and the INCARs.  The OUTCAR echo is preferred to an
    INCAR because it is what VASP actually parsed.
    """
    selected = _frame_dirs(root, frame_dirs, frame_min, frame_max, frames)
    resolver = ScfSettingsResolver(root, incar_name=incar_name)
    rows: List[Dict[str, Any]] = []
    for frame, directory in selected.items():
        rec = parse_outcar(directory / outcar_name)
        settings = {}
        for key, explicit, echoed, cast in (
            ("NELM", nelm, rec["nelm"], int),
            ("EDIFF", ediff, rec["ediff"], _float),
        ):
            if explicit is not None:
                settings[key] = ScfSetting(float(explicit), "explicit")
            elif echoed is not None:
                settings[key] = ScfSetting(float(echoed), "OUTCAR")
            else:
                settings[key] = resolver.resolve(directory, key, cast)
        status, reasons = classify_outcar(rec, settings["NELM"].value, settings["EDIFF"].value)
        rows.append(
            {
                "frame": frame,
                "directory": str(directory),
                "status": status,
                "reason": "; ".join(reasons),
                **{k: rec[k] for k in OUTCAR_HEADER if k in rec},
                "nelm": settings["NELM"].value,
                "ediff": settings["EDIFF"].value,
                "nelm_source": settings["NELM"].source,
                "ediff_source": settings["EDIFF"].source,
                # classify_scf names the counter "final iteration"; keep both views.
                "final_iteration": rec["iterations_last_ionic"],
                "final_algorithm": None,
                "final_dE_abs": None if rec["last_dE"] is None else abs(rec["last_dE"]),
            }
        )
    provenance = AuditProvenance(
        audit="convergence-outcar",
        input_path=str(root) if root is not None else None,
        frames=frame_range_record(list(selected)),
        thresholds={
            "nelm_explicit": nelm,
            "ediff_explicit": ediff,
            "pass_rule": (
                "normal termination, final iteration < NELM, |dE| <= EDIFF and no "
                "'EDIFF was not reached' message"
            ),
        },
        settings_sources=_sources(rows),
        extra={"outcar_name": outcar_name},
    )
    return ConvergenceAudit("OUTCAR", rows, OUTCAR_HEADER, provenance)


def read_outcar_scalars(path) -> Dict[str, Optional[float]]:
    """Final ``E-fermi`` and ``TOTEN`` of one OUTCAR, or ``None`` where absent."""
    rec = parse_outcar(path)
    return {"efermi": rec["final_efermi"], "toten": rec["final_toten"]}
