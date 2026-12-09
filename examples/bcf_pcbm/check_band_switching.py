#!/usr/bin/env python3
"""
check_band_switching.py  --  thin wrapper, kept for the existing B workflow.

The diagnostic now lives in the package::

    namd-analysis audit band-switching ROOT --atom-groups atom_groups.json \
        --band-min 976 --band-max 981 [--frames 1498 1510 ...] [--auto]

This script keeps the original flags and filenames.  Run from the trajectory
root holding the numbered frame folders::

    python check_band_switching.py --frames 1498 1510 1812 1849
    python check_band_switching.py --auto --jump-threshold 0.12
    python check_band_switching.py --auto --atom-groups NuTest/B/atom_groups.json

Without ``--atom-groups`` the LEGACY carbon-count partition is rebuilt from
POSCAR (see ``bcf_pcbm_audit_config.py``) so old numbers reproduce; it differs
from the validated partition by PCBM's 14 H atoms.  Pass ``--atom-groups`` for
new work.

Outputs: band_switching_diagnostic.csv (frame, band, energy, pvsk, bcf, pcbm,
dominant, dominant_weight), band_switching_diagnostic.txt,
band_switching_diagnostic_steps.csv (one classified row per frame step:
index_reordering / character_exchange / collective_shift / single_band_jump /
smooth), band_switching_diagnostic.json, and with --auto auto_jump_events.csv.
A small gap is never read as an avoided crossing here.
"""

import argparse
import sys
from pathlib import Path

from bcf_pcbm_audit_config import BAND_WINDOW, resolve_groups

from namd_analysis.audit import analyze_band_switching, band_selection, load_fragment_series_from_frames
from namd_analysis.audit.band_tracking import JUMP_HEADER, STEP_HEADER
from namd_analysis.audit.common import discover_frame_dirs, group_definition_record
from namd_analysis.report import write_csv, write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description="Classify fixed-band energy kinks (wrapper).")
    ap.add_argument("--frames", nargs="*", type=int, default=[])
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--jump-threshold", type=float, default=0.12)
    ap.add_argument("--band-min", type=int, default=BAND_WINDOW[0])
    ap.add_argument("--band-max", type=int, default=BAND_WINDOW[1])
    ap.add_argument("--spin", type=int, default=0, help="only 0: multi-spin PROCARs are refused")
    ap.add_argument("--kpoint", type=int, default=0, help="only 0: multi-k PROCARs are refused")
    ap.add_argument("--atom-groups", default=None, help="validated atom_groups.json (recommended)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--csv", default="band_switching_diagnostic.csv")
    ap.add_argument("--report", default="band_switching_diagnostic.txt")
    args = ap.parse_args(argv)
    if args.spin or args.kpoint:
        ap.error("the package reader accepts single-spin, single-k-point PROCARs only")
    if not args.frames and not args.auto:
        ap.error("No frames selected. Use --frames FRAME ... and/or --auto.")

    groups, source = resolve_groups(args.atom_groups)
    bands = band_selection(args.band_min, args.band_max)
    available = set(discover_frame_dirs(".", required_file="PROCAR"))
    if args.auto:
        frames = None
    else:
        frames = sorted(f for c in args.frames for f in range(c - args.radius, c + args.radius + 1)
                        if f in available)
    series = load_fragment_series_from_frames(".", groups, bands, frames=frames, workers=args.workers)
    result = analyze_band_switching(series, args.frames, auto=args.auto, radius=args.radius,
                                    jump_threshold=args.jump_threshold)
    result.provenance.group_definition = group_definition_record(groups, args.atom_groups)
    result.provenance.group_definition["description"] = source

    text = result.report_text()
    print(text)
    Path(args.report).write_text(text + "\n")
    write_csv(args.csv, result.record_header, [[r.get(k) for k in result.record_header] for r in result.records])
    steps = Path(args.csv).with_name(Path(args.csv).stem + "_steps.csv")
    write_csv(steps, STEP_HEADER, [[r.get(k) for k in STEP_HEADER] for r in result.step_rows()])
    sidecar = Path(args.csv).with_suffix(".json")
    write_json(sidecar, {"provenance": result.provenance.as_dict(), "summary": result.summary(),
                         "steps": result.step_rows()})
    written = [args.report, args.csv, str(steps), str(sidecar)]
    if args.auto:
        print(f"Detected {len(result.jumps)} band jumps >= {args.jump_threshold:.3f} eV.")
        write_csv("auto_jump_events.csv", JUMP_HEADER, [[j[k] for k in JUMP_HEADER] for j in result.jumps])
        written.append("auto_jump_events.csv")
    print("\nWrote:\n  " + "\n  ".join(written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
