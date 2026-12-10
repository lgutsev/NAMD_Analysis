#!/usr/bin/env python3
"""
audit_oszicar_convergence.py  --  thin wrapper, kept for the existing B workflow.

The implementation now lives in the package::

    namd-analysis audit convergence ROOT [--nelm 120 --ediff 1e-6]

which this script calls with the original defaults and filenames.  Run it, as
before, from the ROOT directory holding the numbered frame folders::

    python audit_oszicar_convergence.py [--frame-min N] [--frame-max N]
                                        [--nelm 120] [--ediff 1e-6]

Outputs (same names as before, plus a JSON with provenance):
    oszicar_convergence_audit.csv
    oszicar_convergence_summary.txt
    oszicar_convergence_audit.json

Changes from the standalone version: the per-row explanation column is now
``reason`` (was ``notes``) and ``n_electronic_cycles`` is ``n_scf_cycles``.
NELM/EDIFF are taken from the frame's own INCAR before the root INCAR (the
frame INCAR is the one that ran); a disagreement is recorded per row.  An
INCAR that exists but omits a tag now resolves to the VASP default rather
than WARN.
"""

import argparse
import sys

from namd_analysis import audit_cli


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1].strip())
    ap.add_argument("--frame-min", type=int, default=None)
    ap.add_argument("--frame-max", type=int, default=None)
    ap.add_argument("--nelm", type=int, default=None)
    ap.add_argument("--ediff", type=float, default=None)
    ap.add_argument("--csv", default="oszicar_convergence_audit.csv")
    ap.add_argument("--summary", default="oszicar_convergence_summary.txt")
    ap.add_argument("--json", default="oszicar_convergence_audit.json")
    args = ap.parse_args(argv)
    forwarded = ["convergence", ".", "--csv", args.csv, "--summary", args.summary,
                 "--json", args.json, "--overwrite"]
    for flag in ("frame_min", "frame_max", "nelm", "ediff"):
        value = getattr(args, flag)
        if value is not None:
            forwarded += [f"--{flag.replace('_', '-')}", str(value)]
    return audit_cli.main(forwarded)


if __name__ == "__main__":
    sys.exit(main())
