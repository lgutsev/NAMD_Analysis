#!/usr/bin/env python3
"""
plot_B_avoided_crossings_clean.py  --  thin wrapper, kept for the existing B workflow.

The figure and the diagnostics now come from the package::

    namd-analysis audit crossings ROOT --atom-groups atom_groups.json \
        --band-min 976 --band-max 981 --events-file B_events.json --plot

This script keeps the original flags, filenames and look: one compact panel per
B window (B1-B4), a shaded event window, markers coloured by instantaneous
PVSK/BCF/PCBM character, faint context bands, and NO diagnostic text on the
axes.  Gaps, character and the SCF status of every event frame go to the
summary text and to crossings JSON/CSV files beside the figure.

Run from the trajectory-B root::

    python plot_B_avoided_crossings_clean.py [--padding 20] [--no-context]
    python plot_B_avoided_crossings_clean.py --atom-groups NuTest/B/atom_groups.json

Fragment definition: ``--atom-groups`` uses the validated partition.  Without
it, the existing ``pvsk_bcf_pcbm_weights.npz`` cache is used if present (it
was built with the legacy carbon-count rule), otherwise the legacy rule is
rebuilt from POSCAR.  Only the frames the figure needs are parsed; there is
no multiprocessing unless ``--nproc`` > 1.

Frame axis: frames are the numbers on the frame directories.  The original
plotter used the *row position* in the sorted directory list instead, which
coincides with the directory number only when numbering starts at 0000 with
no gaps.  This script checks that for every event frame and warns if the two
disagree; ``--legacy-row-index`` reproduces the original convention exactly.

Wording: a panel shows a character-exchange region.  The summary labels a pair
"consistent with an avoided crossing" only when the pair exchanges character
across the window with an interior gap minimum where the states are most
mixed; a small gap alone is never labelled so.  B1-B4 are four regions of one
recycled trajectory and are never averaged.
"""

import argparse
import sys
from pathlib import Path

from bcf_pcbm_audit_config import (
    FRAGMENT_COLORS,
    LEGEND_LABELS,
    b_events,
    load_legacy_weight_cache,
    resolve_groups,
)

from namd_analysis.audit import (
    AuditEvent,
    analyze_crossing_windows,
    audit_oszicar_convergence,
    band_selection,
    load_fragment_series_from_frames,
)
from namd_analysis.audit.common import discover_frame_dirs, group_definition_record
from namd_analysis.audit.crossing_diagnostics import PAIR_HEADER
from namd_analysis.audit.plotting import plot_crossing_panels
from namd_analysis.report import write_csv, write_json


def to_labels(events, labels):
    """Reinterpret event windows as row positions (the legacy convention)."""
    out = []
    for e in events:
        if e.last >= len(labels):
            raise SystemExit(f"{e.name}: row {e.last} is past the {len(labels)} loaded frames")
        out.append(AuditEvent(e.name, int(labels[e.first]), int(labels[e.last]), e.bands, e.role))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Clean B crossing-window figure (wrapper).")
    ap.add_argument("--prefix", default=".")
    ap.add_argument("--cache", default="pvsk_bcf_pcbm_weights.npz",
                    help="legacy weight cache; used only without --atom-groups")
    ap.add_argument("--spin", type=int, default=0)
    ap.add_argument("--kpoint", type=int, default=0)
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--padding", type=int, default=20)
    ap.add_argument("--band-min", type=int, default=976)
    ap.add_argument("--band-max", type=int, default=981)
    ap.add_argument("--dot-size", type=float, default=18.0)
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--no-band-labels", action="store_true")
    ap.add_argument("--atom-groups", default=None, help="validated atom_groups.json (recommended)")
    ap.add_argument("--events-file", default=None, help="override B_events.json")
    ap.add_argument("--legacy-row-index", action="store_true",
                    help="treat event frames as row positions, as the original plotter did")
    ap.add_argument("--out", default="B_avoided_crossings_clean")
    ap.add_argument("--summary", default="B_avoided_crossings_clean_summary.txt")
    args = ap.parse_args(argv)
    if args.spin or args.kpoint:
        ap.error("the package reader accepts single-spin, single-k-point PROCARs only")

    root = Path(args.prefix)
    if args.events_file:
        from namd_analysis.audit import load_events_file

        events = load_events_file(args.events_file)
    else:
        events = b_events()
    dirs = discover_frame_dirs(root, required_file="PROCAR")
    labels = list(dirs)
    if args.legacy_row_index:
        events = to_labels(events, labels)
    else:
        row_of = {label: row for row, label in enumerate(labels)}
        offsets = {row_of[f] - f for e in events for f in e.frames(0) if f in row_of}
        if offsets != {0}:
            print(
                "WARNING: for the event frames, directory number and row position differ "
                f"(row - label = {sorted(offsets)}). This figure uses directory numbers; the "
                "original plotter used row positions. Use --legacy-row-index to reproduce it.",
                file=sys.stderr,
            )
        else:
            print("Directory numbers equal row positions for every event frame: the frame "
                  "axis matches the original plotter.")

    bands = band_selection(args.band_min, args.band_max)
    needed = sorted({f for e in events for f in e.frames(args.padding) if f in dirs})
    cache = root / args.cache
    if not args.atom_groups and cache.is_file():
        series = load_legacy_weight_cache(cache, labels, bands).subset(frames=needed)
        groups, source = None, f"legacy weight cache {cache} (legacy carbon-count rule)"
        print(f"Loaded cache: {cache}")
    else:
        if args.atom_groups and cache.is_file():
            print(f"Ignoring {cache}: it was built with the legacy partition.")
        groups, source = resolve_groups(args.atom_groups, root)
        series = load_fragment_series_from_frames(root, groups, bands, frames=needed,
                                                  workers=args.nproc)

    status = None
    try:
        window = sorted({f for e in events for f in e.frames(0) if f in dirs})
        status = audit_oszicar_convergence(root, frames=window).status_of()
    except Exception as exc:  # convergence is reported, never required for the figure
        print(f"SCF status of event frames not audited: {exc}", file=sys.stderr)

    audit = analyze_crossing_windows(series, events, padding=args.padding,
                                     convergence_status=status, convergence_source="OSZICAR")
    audit.provenance.group_definition = (
        group_definition_record(groups, args.atom_groups) if groups else {"source": source}
    )
    audit.provenance.group_definition["description"] = source
    audit.provenance.extra["frame_axis"] = "row positions (legacy)" if args.legacy_row_index else "directory numbers"

    written = plot_crossing_panels(
        series, events, args.out, padding=args.padding, show_context=not args.no_context,
        band_labels=not args.no_band_labels, dot_size=args.dot_size, colors=FRAGMENT_COLORS,
        legend_labels=LEGEND_LABELS, suptitle="Trajectory B: local BCF/PCBM character exchange",
    )
    text = audit.summary_text().replace("Event-window crossing diagnostics",
                                        "Trajectory B crossing-window summary")
    Path(args.summary).write_text(text + "\n")
    stem = Path(args.out)
    write_csv(stem.with_name(stem.name + "_pairs.csv"), PAIR_HEADER,
              [[r.get(k) for k in PAIR_HEADER] for r in audit.pair_rows()])
    write_json(stem.with_name(stem.name + ".json"),
               {"provenance": audit.provenance.as_dict(), "summary": audit.summary()})
    for path in [*written, args.summary, f"{stem}_pairs.csv", f"{stem}.json"]:
        print("Wrote:", path)
    print("\nOn-figure diagnostics are suppressed; gaps, character and SCF status are in the summary.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
