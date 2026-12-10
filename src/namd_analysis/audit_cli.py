"""CLI for the post-NAMD audits: ``namd-analysis audit <check> ...``.

::

    namd-analysis audit convergence     ROOT            [--outcar] [--nelm N --ediff X]
    namd-analysis audit band-switching  ROOT --atom-groups G.json --band-min A --band-max B
                                               [--frames F ... | --auto]
    namd-analysis audit fragment-shifts ROOT --atom-groups G.json --band-min A --band-max B
    namd-analysis audit crossings       ROOT --atom-groups G.json --band-min A --band-max B
                                               --event B1=1488:1492 ... | --events-file E.json

``ROOT`` holds numbered frame directories.  The fragment-resolved checks can
instead read a projection manifest (``--projection-manifest``) or the
``projection_character.csv`` a character run already wrote together with the
NAMD ``EIGTXT`` (``--projection-character ... --eigtxt ... --bmin ...``),
which opens no PROCAR at all.

Every check writes a CSV table and a JSON record carrying its provenance:
package version and git commit, input path, frames, bands, the fragment
definition's source, the source of NELM/EDIFF, every threshold and every
event window.  ``namd-analysis audit DIRECTORY`` (a directory rather than one
of the check names above) is still the EIGTXT/NATXT coupling audit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .audit.band_tracking import (
    DEFAULT_JUMP_THRESHOLD,
    JUMP_HEADER,
    STEP_HEADER as SWITCH_STEP_HEADER,
    analyze_band_switching,
)
from .audit.common import (
    AuditInputError,
    band_selection,
    discover_frame_dirs,
    group_definition_record,
    parse_event_bands,
    resolve_events,
    select_frames,
)
from .audit.convergence import audit_oszicar_convergence, audit_outcar_convergence
from .audit.crossing_diagnostics import (
    DEFAULT_GAP_THRESHOLD,
    PAIR_HEADER as CROSSING_PAIR_HEADER,
    analyze_crossing_windows,
)
from .audit.fragment_shifts import (
    DEFAULT_CHARACTER_MIN,
    DEFAULT_RIGIDITY_MAX,
    DEFAULT_SAME_SIGN_MIN,
    DEFAULT_SHIFT_THRESHOLD,
    STEP_HEADER as SHIFT_STEP_HEADER,
    analyze_fragment_level_shifts,
)
from .audit.series import (
    FragmentSeries,
    atom_groups_digest,
    load_fragment_series_from_character,
    load_fragment_series_from_frames,
    load_fragment_series_from_manifest,
)
from .character import AtomGroupMap, CharacterError
from .report import write_csv, write_json

CHECKS = ("convergence", "band-switching", "fragment-shifts", "crossings")


class OutputConflict(RuntimeError):
    """An output file already exists and --overwrite was not given."""


# --------------------------------------------------------------------------
# Shared argument groups
# --------------------------------------------------------------------------


def _frames_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("frame selection")
    group.add_argument("--frame-min", type=int, default=None, help="lowest frame label (inclusive)")
    group.add_argument("--frame-max", type=int, default=None, help="highest frame label (inclusive)")
    group.add_argument("--frames", type=int, nargs="+", default=None, help="explicit frame labels")


def _output_args(parser: argparse.ArgumentParser, stem: str, plot: bool = False) -> None:
    group = parser.add_argument_group("outputs")
    group.add_argument("--out", default=".", help="directory for outputs (default: current directory)")
    group.add_argument("--csv", default=None, help=f"main CSV table (default: {stem}.csv)")
    group.add_argument("--json", default=None, help=f"JSON summary + provenance (default: {stem}.json)")
    group.add_argument("--summary", default=None, help=f"plain-text summary (default: {stem}.txt)")
    if plot:
        group.add_argument("--plot", nargs="?", const=stem, default=None,
                           help="write a figure; optional stem (writes .png and .pdf)")
    group.add_argument("--overwrite", action="store_true", help="replace existing output files")


def _series_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("path", nargs="?", default=None,
                        help="campaign root holding numbered frame directories")
    group = parser.add_argument_group("fragment definition and band window")
    group.add_argument("--atom-groups", default=None,
                       help="atom_groups.json defining the fragments (one-based PROCAR ions)")
    group.add_argument("--projection-manifest", default=None,
                       help="projection manifest naming the PROCAR of each frame (instead of PATH)")
    group.add_argument("--projection-character", default=None,
                       help="projection_character.csv from a character run (no PROCAR is parsed)")
    group.add_argument("--eigtxt", default=None, help="NAMD EIGTXT (energies for --projection-character; "
                       "also required for --natxt)")
    group.add_argument("--bmin", type=int, default=None, help="VASP band of EIGTXT/NATXT column 0")
    group.add_argument("--eigtxt-first-frame", type=int, default=1,
                       help="MD frame of EIGTXT/NATXT row 1 (Hefei-NAMD convention: 1)")
    group.add_argument("--band-min", type=int, default=None)
    group.add_argument("--band-max", type=int, default=None)
    group.add_argument("--bands", type=int, nargs="+", default=None)
    group.add_argument("--procar-name", default="PROCAR")
    group.add_argument("--workers", type=int, default=1,
                       help="parallel PROCAR parsing (default 1: serial)")
    group.add_argument("--cache", default=None,
                       help="NPZ cache of the parsed series; reused only if it matches exactly")


def build_parser(prog: str = "namd-analysis audit") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Post-NAMD audits: SCF convergence, band switching, fragment-level "
        "shifts and named crossing windows.",
    )
    sub = parser.add_subparsers(dest="check", required=True)

    conv = sub.add_parser("convergence", help="per-frame SCF convergence from OSZICAR (or OUTCAR)")
    conv.add_argument("path", help="campaign root holding numbered frame directories")
    conv.add_argument("--outcar", action="store_true", help="audit OUTCAR instead of OSZICAR (slower)")
    conv.add_argument("--nelm", type=int, default=None, help="override NELM")
    conv.add_argument("--ediff", type=float, default=None, help="override EDIFF (eV)")
    conv.add_argument("--oszicar-name", default="OSZICAR")
    conv.add_argument("--outcar-name", default="OUTCAR")
    conv.add_argument("--strict", action="store_true", help="exit with status 1 if any frame FAILs")
    _frames_args(conv)
    _output_args(conv, "convergence_audit")

    switch = sub.add_parser("band-switching", help="classify one-frame KS-energy kinks")
    _series_args(switch)
    _frames_args(switch)
    switch.add_argument("--auto", action="store_true", help="also detect jumps automatically")
    switch.add_argument("--radius", type=int, default=2)
    switch.add_argument("--jump-threshold", type=float, default=DEFAULT_JUMP_THRESHOLD)
    switch.add_argument("--max-auto-centers", type=int, default=None)
    _output_args(switch, "band_switching")

    shifts = sub.add_parser("fragment-shifts", help="rigid fragment-manifold shift diagnostic")
    _series_args(shifts)
    _frames_args(shifts)
    shifts.add_argument("--groups", nargs="+", default=None, help="fragments to analyze (default: all)")
    shifts.add_argument("--character-min", type=float, default=DEFAULT_CHARACTER_MIN)
    shifts.add_argument("--shift-threshold", type=float, default=DEFAULT_SHIFT_THRESHOLD)
    shifts.add_argument("--rigidity-max", type=float, default=DEFAULT_RIGIDITY_MAX)
    shifts.add_argument("--same-sign-min", type=float, default=DEFAULT_SAME_SIGN_MIN)
    shifts.add_argument("--reference-group", default=None)
    shifts.add_argument("--reference-band", type=int, default=None)
    shifts.add_argument("--plot-group", default=None, help="fragment shown in the overview figure")
    _output_args(shifts, "fragment_shifts", plot=True)

    cross = sub.add_parser("crossings", help="named event windows: gaps, character, SCF, NAC")
    _series_args(cross)
    cross.add_argument("--event", action="append", default=[], metavar="NAME=FIRST:LAST")
    cross.add_argument("--control-event", action="append", default=[], metavar="NAME=FIRST:LAST")
    cross.add_argument("--events-file", default=None, help="JSON of named windows")
    cross.add_argument("--event-bands", action="append", default=[], metavar="NAME=B1,B2,...")
    cross.add_argument("--padding", type=int, default=20, help="context frames shown on each side")
    cross.add_argument("--gap-threshold", type=float, default=DEFAULT_GAP_THRESHOLD)
    cross.add_argument("--min-capture", type=float, default=0.5,
                       help="captured-projection floor for the per-window normalization check")
    cross.add_argument("--no-convergence", action="store_true",
                       help="skip the OSZICAR check of event frames")
    cross.add_argument("--nelm", type=int, default=None)
    cross.add_argument("--ediff", type=float, default=None)
    cross.add_argument("--natxt", default=None, help="NATXT for an optional |NAC| summary")
    cross.add_argument("--nac-unit", default="eV")
    cross.add_argument("--dt-fs", type=float, default=None)
    cross.add_argument("--no-context", action="store_true", help="omit faint context bands in the figure")
    cross.add_argument("--no-band-labels", action="store_true")
    cross.add_argument("--group-color", action="append", default=[], metavar="GROUP=COLOR")
    cross.add_argument("--title", default=None, help="optional figure title")
    _output_args(cross, "crossings", plot=True)
    return parser


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _path(args, value: Optional[str], default: str) -> Path:
    path = Path(value if value else default)
    if not path.is_absolute():
        path = Path(args.out) / path
    return path


def _claim(args, paths: Sequence[Path]) -> None:
    Path(args.out).mkdir(parents=True, exist_ok=True)
    existing = [str(p) for p in paths if p.exists()]
    if existing and not args.overwrite:
        raise OutputConflict(f"refusing to overwrite {existing}; pass --overwrite or choose --out")


def _rows(header: Sequence[str], rows: Sequence[Dict[str, Any]]):
    return [[row.get(key) for key in header] for row in rows]


def _atom_groups(args):
    if not args.atom_groups:
        return None, None
    try:
        return AtomGroupMap.from_json(args.atom_groups), args.atom_groups
    except CharacterError as exc:
        raise AuditInputError(str(exc)) from exc


def _load_series(args, frames=None, frame_min=None, frame_max=None,
                 drop_missing: bool = False) -> FragmentSeries:
    """Build the series from whichever input was named, honouring --cache.

    ``drop_missing`` is for neighbourhoods and padding: requested frames that
    do not exist are left out instead of being an error.  Explicitly requested
    frames (``--frames`` for fragment-shifts) keep the strict behaviour.
    """
    bands = band_selection(args.band_min, args.band_max, args.bands) if (
        args.bands or args.band_min is not None or args.band_max is not None
    ) else None
    atom_groups, _ = _atom_groups(args)
    wanted: Dict[str, Any] = {
        "bands": bands, "atom_groups_sha256": atom_groups_digest(atom_groups) if atom_groups else None,
    }
    if args.cache and Path(args.cache).is_file():
        cached = FragmentSeries.load_npz(args.cache)
        problems = []
        if bands and not set(bands) <= set(int(b) for b in cached.bands):
            problems.append("band window")
        if wanted["atom_groups_sha256"] and cached.source.get("atom_groups_sha256") != wanted["atom_groups_sha256"]:
            problems.append("atom-group definition")
        if problems:
            raise AuditInputError(
                f"{args.cache} does not match this run ({', '.join(problems)}); it is not "
                "reused. Delete it or choose another --cache path"
            )
        if frames and drop_missing:
            frames = [f for f in frames if f in set(int(x) for x in cached.frames)]
        pool = select_frames(cached.frames, frame_min, frame_max, frames)
        return cached.subset(frames=pool, bands=bands)

    if frames and drop_missing and not args.projection_character:
        available = set(_available_frames(args) or [])
        frames = [f for f in frames if f in available]

    if args.projection_character:
        if not args.eigtxt or args.bmin is None:
            raise AuditInputError("--projection-character needs --eigtxt and --bmin")
        if frames and drop_missing:
            # The table must be read to know its frames; load the span, keep what exists.
            span = load_fragment_series_from_character(
                args.projection_character, args.eigtxt, args.bmin, bands,
                frame_min=max(min(frames), frame_min or min(frames)),
                frame_max=min(max(frames), frame_max or max(frames)),
                eigtxt_first_frame=args.eigtxt_first_frame,
            )
            present = set(int(f) for f in span.frames)
            series = span.subset(frames=[f for f in frames if f in present])
        else:
            series = load_fragment_series_from_character(
                args.projection_character, args.eigtxt, args.bmin, bands, frames=frames,
                frame_min=frame_min, frame_max=frame_max,
                eigtxt_first_frame=args.eigtxt_first_frame,
            )
    else:
        if atom_groups is None:
            raise AuditInputError(
                "--atom-groups is required to define fragment character (or use "
                "--projection-character with a character run's output)"
            )
        if bands is None:
            raise AuditInputError("a band window is required: --band-min/--band-max or --bands")
        if args.projection_manifest:
            series = load_fragment_series_from_manifest(
                args.projection_manifest, atom_groups, bands, frames=frames,
                frame_min=frame_min, frame_max=frame_max, workers=args.workers,
            )
        elif args.path:
            series = load_fragment_series_from_frames(
                args.path, atom_groups, bands, frames=frames, frame_min=frame_min,
                frame_max=frame_max, procar_name=args.procar_name, workers=args.workers,
            )
        else:
            raise AuditInputError("name a campaign root PATH, --projection-manifest or --projection-character")
    series.source["atom_groups_file"] = args.atom_groups
    if args.cache:
        series.save_npz(args.cache)
    return series


def _group_record(args, series: FragmentSeries) -> Dict[str, Any]:
    atom_groups, source = _atom_groups(args)
    if atom_groups is not None:
        return group_definition_record(atom_groups, source)
    return {"source": series.source.get("projection_character"),
            "groups": list(series.group_names),
            "note": "fragment weights taken from a character run's projection_character.csv"}


def _available_frames(args) -> Optional[List[int]]:
    """Frame labels present in a PROCAR-based input, without parsing any projection."""
    if args.projection_manifest:
        from .character import _load_projection_manifest

        return [f for f, _ in _load_projection_manifest(args.projection_manifest).frames]
    if args.path:
        return list(discover_frame_dirs(args.path, required_file=args.procar_name))
    return None


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def cmd_convergence(args, argv) -> int:
    kwargs = dict(frame_min=args.frame_min, frame_max=args.frame_max, frames=args.frames,
                  nelm=args.nelm, ediff=args.ediff)
    if args.outcar:
        audit = audit_outcar_convergence(args.path, outcar_name=args.outcar_name, **kwargs)
        stem = "outcar_convergence_audit"
    else:
        audit = audit_oszicar_convergence(args.path, oszicar_name=args.oszicar_name, **kwargs)
        stem = "oszicar_convergence_audit"
    csv_path = _path(args, args.csv, f"{stem}.csv")
    json_path = _path(args, args.json, f"{stem}.json")
    txt_path = _path(args, args.summary, f"{stem}.txt")
    _claim(args, [csv_path, json_path, txt_path])
    write_csv(csv_path, audit.header, _rows(audit.header, audit.rows))
    write_json(json_path, {"provenance": audit.provenance.as_dict(argv), "summary": audit.summary()})
    text = audit.summary_text()
    txt_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nwrote {csv_path}, {json_path}, {txt_path}")
    return 1 if args.strict and audit.summary()["fail"] else 0


def cmd_band_switching(args, argv) -> int:
    if not args.frames and not args.auto:
        raise AuditInputError("select frames with --frames and/or --auto")
    if args.auto:
        series = _load_series(args, frame_min=args.frame_min, frame_max=args.frame_max)
    else:
        wanted = sorted({f for c in args.frames for f in range(c - args.radius, c + args.radius + 1)})
        series = _load_series(args, frames=wanted, frame_min=args.frame_min,
                              frame_max=args.frame_max, drop_missing=True)
        missing_centers = sorted(set(args.frames) - set(int(f) for f in series.frames))
        if missing_centers:
            raise AuditInputError(f"centre frame(s) {missing_centers} are not in the input")
    result = analyze_band_switching(
        series, args.frames, auto=args.auto, radius=args.radius,
        jump_threshold=args.jump_threshold, max_auto_centers=args.max_auto_centers,
    )
    result.provenance.group_definition = _group_record(args, series)
    csv_path = _path(args, args.csv, "band_switching.csv")
    steps_path = csv_path.with_name(csv_path.stem + "_steps.csv")
    jumps_path = csv_path.with_name(csv_path.stem + "_jumps.csv")
    json_path = _path(args, args.json, "band_switching.json")
    txt_path = _path(args, args.summary, "band_switching.txt")
    outputs = [csv_path, steps_path, json_path, txt_path] + ([jumps_path] if args.auto else [])
    _claim(args, outputs)
    write_csv(csv_path, result.record_header, _rows(result.record_header, result.records))
    write_csv(steps_path, SWITCH_STEP_HEADER, _rows(SWITCH_STEP_HEADER, result.step_rows()))
    if args.auto:
        write_csv(jumps_path, JUMP_HEADER, _rows(JUMP_HEADER, result.jumps))
    write_json(json_path, {
        "provenance": result.provenance.as_dict(argv), "summary": result.summary(),
        "steps": result.step_rows(),
    })
    text = result.report_text()
    txt_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nwrote {', '.join(str(p) for p in outputs)}")
    return 0


def _frame_scalars(root, frames) -> Dict[int, Dict[str, Any]]:
    from .audit.convergence import read_outcar_scalars

    dirs = discover_frame_dirs(root)
    return {f: read_outcar_scalars(dirs[f] / "OUTCAR") for f in frames if f in dirs}


def cmd_fragment_shifts(args, argv) -> int:
    series = _load_series(args, frames=args.frames, frame_min=args.frame_min, frame_max=args.frame_max)
    result = analyze_fragment_level_shifts(
        series, args.groups, character_min=args.character_min,
        shift_threshold=args.shift_threshold, rigidity_max=args.rigidity_max,
        same_sign_min=args.same_sign_min, reference_group=args.reference_group,
        reference_band=args.reference_band,
    )
    result.provenance.group_definition = _group_record(args, series)
    csv_path = _path(args, args.csv, "fragment_shifts.csv")
    steps_path = csv_path.with_name(csv_path.stem + "_steps.csv")
    events_path = csv_path.with_name(csv_path.stem + "_candidates.csv")
    json_path = _path(args, args.json, "fragment_shifts.json")
    txt_path = _path(args, args.summary, "fragment_shifts.txt")
    plot_stem = _path(args, args.plot, "fragment_shifts") if args.plot else None
    outputs = [csv_path, steps_path, events_path, json_path, txt_path]
    if plot_stem:
        outputs += [plot_stem.with_suffix(".png"), plot_stem.with_suffix(".pdf")]
    _claim(args, outputs)
    header = result.frame_header()
    write_csv(csv_path, header, _rows(header, result.frame_rows))
    write_csv(steps_path, SHIFT_STEP_HEADER, _rows(SHIFT_STEP_HEADER, result.step_rows))
    write_csv(events_path, SHIFT_STEP_HEADER, _rows(SHIFT_STEP_HEADER, result.candidates))
    summary = result.summary()
    write_json(json_path, {"provenance": result.provenance.as_dict(argv), "summary": summary,
                           "candidates": result.candidates})
    lines = [f"Analyzed {summary['frames']} frames."]
    for group, record in summary["per_group"].items():
        lines.append(
            f"{group}: {record['candidate_coherent_shifts']} candidate coherent shift(s)"
            + (f" at frames {record['candidate_frames']}, median R = "
               f"{record['median_rigidity_ratio_of_candidates']:.3f}" if record["candidate_frames"] else "")
        )
    for cand in result.candidates:
        lines.append(
            f"  {cand['group']:<10s} {cand['frame_before']:>5d} -> {cand['frame']:<5d} "
            f"d_mean={cand['d_mean']:+.4f} eV  d_std={cand['d_std']:+.4f}  "
            f"same-sign={cand['same_sign_fraction']:.2f}  R={cand['rigidity_ratio']:.3f}  "
            f"bands {cand['shared_bands']}"
        )
    lines += ["", summary["interpretation"]]
    text = "\n".join(lines)
    txt_path.write_text(text + "\n", encoding="utf-8")
    if plot_stem:
        from .audit.plotting import plot_fragment_shift_overview

        group = args.plot_group or result.groups[-1]
        plot_fragment_shift_overview(series, result, plot_stem, group=group,
                                     reference_group=args.reference_group)
    print(text)
    print(f"\nwrote {', '.join(str(p) for p in outputs)}")
    return 0


def _colors(specs) -> Dict[str, Any]:
    if not specs:
        return {}
    from matplotlib.colors import to_rgb

    out = {}
    for spec in specs:
        name, sep, value = spec.partition("=")
        if not sep:
            raise AuditInputError(f"--group-color {spec!r} must read GROUP=COLOR")
        out[name] = to_rgb(value)
    return out


def cmd_crossings(args, argv) -> int:
    events = resolve_events(args.event, args.events_file, args.control_event,
                            parse_event_bands(args.event_bands))
    if not events:
        raise AuditInputError("name at least one window: --event, --control-event or --events-file")
    wanted = sorted({f for e in events for f in e.frames(args.padding)})
    series = _load_series(args, frames=wanted, drop_missing=True)

    status = None
    convergence_source = None
    if args.path and not args.no_convergence:
        window_frames = sorted({f for e in events for f in e.frames(0)})
        dirs = discover_frame_dirs(args.path)
        present = [f for f in window_frames if f in dirs]
        if present:
            conv = audit_oszicar_convergence(args.path, frames=present, nelm=args.nelm, ediff=args.ediff)
            status = conv.status_of()
            convergence_source = {"audit": "OSZICAR", "settings_sources": conv.provenance.settings_sources}

    couplings = None
    if args.natxt:
        from .crossings import load_couplings

        if not args.eigtxt or args.bmin is None:
            raise AuditInputError("--natxt needs --eigtxt and --bmin to map bands onto NAMD states")
        from .io.hefei import read_eigtxt

        nrows = read_eigtxt(args.eigtxt).shape[0]
        couplings = load_couplings(
            args.eigtxt, args.natxt,
            frames=range(args.eigtxt_first_frame, args.eigtxt_first_frame + nrows),
            nac_unit=args.nac_unit, dt_fs=args.dt_fs,
        )

    audit = analyze_crossing_windows(
        series, events, padding=args.padding, gap_threshold=args.gap_threshold,
        convergence_status=status, couplings=couplings, nac_bmin=args.bmin,
        convergence_source=convergence_source, min_capture=args.min_capture,
    )
    audit.provenance.group_definition = _group_record(args, series)
    csv_path = _path(args, args.csv, "crossings.csv")
    trace_path = csv_path.with_name(csv_path.stem + "_traces.csv")
    json_path = _path(args, args.json, "crossings.json")
    txt_path = _path(args, args.summary, "crossings.txt")
    plot_stem = _path(args, args.plot, "crossings") if args.plot else None
    outputs = [csv_path, trace_path, json_path, txt_path]
    if plot_stem:
        outputs += [plot_stem.with_suffix(".png"), plot_stem.with_suffix(".pdf")]
    _claim(args, outputs)
    write_csv(csv_path, CROSSING_PAIR_HEADER, _rows(CROSSING_PAIR_HEADER, audit.pair_rows()))
    trace_rows = audit.trace_rows()
    trace_header = list(trace_rows[0]) if trace_rows else ["event", "frame", "band", "energy"]
    write_csv(trace_path, trace_header, _rows(trace_header, trace_rows))
    write_json(json_path, {"provenance": audit.provenance.as_dict(argv), "summary": audit.summary()})
    text = audit.summary_text()
    txt_path.write_text(text + "\n", encoding="utf-8")
    if plot_stem:
        from .audit.plotting import plot_crossing_panels

        plot_crossing_panels(
            series, events, plot_stem, padding=args.padding, show_context=not args.no_context,
            band_labels=not args.no_band_labels, colors=_colors(args.group_color),
            suptitle=args.title,
        )
    print(text)
    print(f"\nwrote {', '.join(str(p) for p in outputs)}")
    return 0


COMMANDS = {
    "convergence": cmd_convergence,
    "band-switching": cmd_band_switching,
    "fragment-shifts": cmd_fragment_shifts,
    "crossings": cmd_crossings,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    try:
        return COMMANDS[args.check](args, ["namd-analysis", "audit", *argv])
    except (AuditInputError, OutputConflict) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
