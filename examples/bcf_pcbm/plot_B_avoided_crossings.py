#!/usr/bin/env python3
"""
plot_B_avoided_crossings.py  --  DEPRECATED; forwards to the clean plotter.

The verbose version printed gap and character diagnostics in each panel title.
That text now goes to the summary file instead, and the figure is produced by
``plot_B_avoided_crossings_clean.py`` (itself a thin wrapper around
``namd-analysis audit crossings --plot``).  This entry point is kept so the
existing B workflow keeps running; it passes its flags through, keeps its
original output basename, and always shows the faint context bands, as the
verbose version did.

    python plot_B_avoided_crossings.py [--padding 20] [--out B_avoided_crossings_zoom]
"""

import argparse
import sys

import plot_B_avoided_crossings_clean as clean


def main(argv=None):
    ap = argparse.ArgumentParser(description="Deprecated: forwards to the clean B plotter.")
    ap.add_argument("--prefix", default=".")
    ap.add_argument("--cache", default="pvsk_bcf_pcbm_weights.npz")
    ap.add_argument("--spin", type=int, default=0)
    ap.add_argument("--kpoint", type=int, default=0)
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--padding", type=int, default=20)
    ap.add_argument("--band-min", type=int, default=976)
    ap.add_argument("--band-max", type=int, default=981)
    ap.add_argument("--dot-size", type=float, default=18.0)
    ap.add_argument("--atom-groups", default=None)
    ap.add_argument("--legacy-row-index", action="store_true")
    ap.add_argument("--out", default="B_avoided_crossings_zoom")
    args = ap.parse_args(argv)
    print("plot_B_avoided_crossings.py is deprecated; using plot_B_avoided_crossings_clean.py. "
          "Panel diagnostics are written to the summary file, not the axes.", file=sys.stderr)
    forwarded = [
        "--prefix", args.prefix, "--cache", args.cache, "--spin", str(args.spin),
        "--kpoint", str(args.kpoint), "--nproc", str(args.nproc), "--padding", str(args.padding),
        "--band-min", str(args.band_min), "--band-max", str(args.band_max),
        "--dot-size", str(args.dot_size), "--out", args.out,
        "--summary", f"{args.out}_summary.txt",
    ]
    if args.atom_groups:
        forwarded += ["--atom-groups", args.atom_groups]
    if args.legacy_row_index:
        forwarded.append("--legacy-row-index")
    return clean.main(forwarded)


if __name__ == "__main__":
    sys.exit(main())
