#!/usr/bin/env python3
"""
check_fragment_level_shifts.py  --  thin wrapper, kept for the existing B workflow.

The diagnostic now lives in the package and works for any declared fragment::

    namd-analysis audit fragment-shifts ROOT --atom-groups atom_groups.json \
        --band-min 976 --band-max 981 --reference-group perovskite --plot

This script keeps the original PCBM-focused flags and filenames.  Run from
the trajectory root::

    python check_fragment_level_shifts.py [--frame-min 1450 --frame-max 1530]
    python check_fragment_level_shifts.py --atom-groups NuTest/B/atom_groups.json

Without ``--atom-groups`` the LEGACY carbon-count partition is rebuilt from
POSCAR so old numbers reproduce (see ``bcf_pcbm_audit_config.py``).

Rigidity ratio R = |d std| / |d mean| of the PCBM-localized states.  One
change from the standalone script: d mean and d std are now taken over the
bands that are PCBM-localized in BOTH frames, so a band joining or leaving the
manifold cannot pose as a shift.  The per-frame local-set difference of the
old script is still written as ``d_pcbm_local_mean``.  Column names are
prefixed by fragment (``pcbm_rigidity_ratio`` rather than ``rigidity_ratio``).

Interpretation: coherent level motion with preserved internal spacing is
consistent with transient relative level-alignment changes, but assigning the
microscopic origin specifically to electrostatic potential fluctuations would
require an independent potential-alignment analysis such as LOCPOT.
"""

import argparse
import sys
from pathlib import Path

from bcf_pcbm_audit_config import BAND_WINDOW, perovskite_group, resolve_groups

from namd_analysis.audit import analyze_fragment_level_shifts, band_selection, load_fragment_series_from_frames
from namd_analysis.audit.common import discover_frame_dirs, group_definition_record, select_frames
from namd_analysis.audit.convergence import read_outcar_scalars
from namd_analysis.audit.fragment_shifts import STEP_HEADER
from namd_analysis.audit.plotting import plot_fragment_shift_overview
from namd_analysis.report import write_csv, write_json


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rigid fragment-manifold shift diagnostic (wrapper).")
    ap.add_argument("--band-min", type=int, default=BAND_WINDOW[0])
    ap.add_argument("--band-max", type=int, default=BAND_WINDOW[1])
    ap.add_argument("--spin", type=int, default=0)
    ap.add_argument("--kpoint", type=int, default=0)
    ap.add_argument("--pvsk-reference-band", type=int, default=981)
    ap.add_argument("--pcbm-character-min", type=float, default=0.80)
    ap.add_argument("--shift-threshold", type=float, default=0.12)
    ap.add_argument("--rigidity-ratio-max", type=float, default=0.40)
    ap.add_argument("--same-sign-min", type=float, default=0.75)
    ap.add_argument("--frame-min", type=int, default=None)
    ap.add_argument("--frame-max", type=int, default=None)
    ap.add_argument("--atom-groups", default=None, help="validated atom_groups.json (recommended)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-outcar-scalars", action="store_true",
                    help="skip reading E-fermi/TOTEN from every OUTCAR (much faster)")
    ap.add_argument("--csv", default="fragment_level_shifts.csv")
    ap.add_argument("--events", default="fragment_level_shift_events.csv")
    ap.add_argument("--png", default="fragment_level_shifts.png")
    args = ap.parse_args(argv)
    if args.spin or args.kpoint:
        ap.error("the package reader accepts single-spin, single-k-point PROCARs only")

    groups, source = resolve_groups(args.atom_groups)
    reference = perovskite_group(groups.names)
    bands = band_selection(args.band_min, args.band_max)
    series = load_fragment_series_from_frames(".", groups, bands, frame_min=args.frame_min,
                                              frame_max=args.frame_max, workers=args.workers)
    scalars = None
    if not args.no_outcar_scalars:
        dirs = discover_frame_dirs(".")
        chosen = select_frames(series.frames)
        scalars = {f: read_outcar_scalars(dirs[f] / "OUTCAR") for f in chosen if f in dirs}
    result = analyze_fragment_level_shifts(
        series, character_min=args.pcbm_character_min, shift_threshold=args.shift_threshold,
        rigidity_max=args.rigidity_ratio_max, same_sign_min=args.same_sign_min,
        reference_group=reference, reference_band=args.pvsk_reference_band, frame_scalars=scalars,
    )
    result.provenance.group_definition = group_definition_record(groups, args.atom_groups)
    result.provenance.group_definition["description"] = source

    header = result.frame_header()
    write_csv(args.csv, header, [[r.get(k) for k in header] for r in result.frame_rows])
    pcbm = [c for c in result.candidates if c["group"] == "PCBM"]
    write_csv(args.events, STEP_HEADER, [[c.get(k) for k in STEP_HEADER] for c in pcbm])
    steps = Path(args.csv).with_name(Path(args.csv).stem + "_steps.csv")
    write_csv(steps, STEP_HEADER, [[r.get(k) for k in STEP_HEADER] for r in result.step_rows])
    sidecar = Path(args.csv).with_suffix(".json")
    write_json(sidecar, {"provenance": result.provenance.as_dict(), "summary": result.summary(),
                         "candidates": result.candidates})
    plot_fragment_shift_overview(series, result, Path(args.png).with_suffix(""), group="PCBM",
                                 reference_group=reference)

    print(f"Analyzed {len(result.frame_rows)} frames.")
    for path in (args.csv, args.events, steps, sidecar, args.png):
        print(f"Wrote: {path}")
    print()
    if pcbm:
        print("Candidate PCBM coherent shifts:")
        print(" frame_prev -> frame    d_mean/eV    d_std/eV    same-sign    rigidity    shared PCBM bands")
        for e in pcbm:
            print(f" {e['frame_before']:>4d} -> {e['frame']:<4d}    {e['d_mean']:>+9.4f}    "
                  f"{e['d_std']:>+8.4f}    {e['same_sign_fraction']:>8.3f}    "
                  f"{e['rigidity_ratio']:>8.3f}    {e['shared_bands']}")
    else:
        print("No candidate coherent shifts met the current thresholds. "
              "Try --shift-threshold 0.08 or inspect the full CSV.")
    print()
    print(result.summary()["interpretation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
