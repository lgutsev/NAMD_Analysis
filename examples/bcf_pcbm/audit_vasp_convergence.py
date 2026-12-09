#!/usr/bin/env python3
"""
audit_vasp_convergence.py  --  thin wrapper, kept for the existing B workflow.

The OUTCAR audit now lives in the package::

    namd-analysis audit convergence ROOT --outcar

Run from the ROOT directory holding the numbered frame folders::

    python audit_vasp_convergence.py [--frame-min N] [--frame-max N]

Outputs:
    vasp_convergence_audit.csv
    vasp_convergence_summary.txt
    vasp_convergence_audit.json

Prefer ``audit_oszicar_convergence.py`` (or ``namd-analysis audit
convergence``) for a full trajectory: it is much faster and answers the same
question.

Fixed relative to the standalone version: the electronic iteration count is
now read from OUTCAR's ``Iteration N(M)`` counter.  The old parser looked for
``DAV:``/``RMM:`` lines, which OUTCAR normally does not contain, so it could
never see a NELM hit.  Both energy-change criteria and VASP's own
"EDIFF was not reached" message are now checked.
"""

import argparse
import sys

from namd_analysis import audit_cli


def main(argv=None):
    ap = argparse.ArgumentParser(description="OUTCAR convergence audit (wrapper).")
    ap.add_argument("--frame-min", type=int, default=None)
    ap.add_argument("--frame-max", type=int, default=None)
    ap.add_argument("--nelm", type=int, default=None)
    ap.add_argument("--ediff", type=float, default=None)
    ap.add_argument("--csv", default="vasp_convergence_audit.csv")
    ap.add_argument("--summary", default="vasp_convergence_summary.txt")
    ap.add_argument("--json", default="vasp_convergence_audit.json")
    args = ap.parse_args(argv)
    forwarded = ["convergence", ".", "--outcar", "--csv", args.csv, "--summary", args.summary,
                 "--json", args.json, "--overwrite"]
    for flag in ("frame_min", "frame_max", "nelm", "ediff"):
        value = getattr(args, flag)
        if value is not None:
            forwarded += [f"--{flag.replace('_', '-')}", str(value)]
    return audit_cli.main(forwarded)


if __name__ == "__main__":
    sys.exit(main())
