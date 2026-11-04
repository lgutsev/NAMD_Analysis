#!/usr/bin/env python3
"""Checks on the outputs of run_feasibility.py (python validate.py --out output).

1. raw spot-check: values in observables.csv vs an independent plain-text parse of EIGTXT
2. reproducibility: summary_stats.csv mean/SD recomputed from observables.csv
3. estimator check on SYNTHETIC AR(1) data with known tau (software validation only;
   never a physical result)
4. split integrity: no selected train/val/test frame lies within the guard of another split
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_feasibility import load_roots, resolve, tau_int_sokal  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "output"))
    ap.add_argument("--config", default=str(HERE / "config.json"))
    a = ap.parse_args()
    out = Path(a.out)
    cfg = json.loads(Path(a.config).read_text())
    root = Path(resolve(cfg["data_root"], load_roots(Path(a.config))))
    report = {}

    obs = defaultdict(list)
    for r in csv.DictReader((out / "observables.csv").open()):
        obs[(r["system"], r["observable"])].append((int(r["row"]), float(r["value_eV"])))

    # 1. raw spot-check (rows 0, 1000, last) for the primary observable
    spot = []
    rng = np.random.default_rng(1)
    for s in cfg["systems"]:
        lines = (root / s["dir"] / "EIGTXT").read_text().split("\n")
        lines = [l for l in lines if l.strip()]
        key = next(k for k in obs if k[0] == s["id"] and k[1] in ("gap", "window_sep"))
        vals = dict(obs[key])
        bmin = int([l for l in (root / s["dir"] / "inp").read_text().splitlines() if "BMIN" in l][0].split("=")[1])
        rows = [0, 1000, len(lines) - 1] + rng.integers(0, len(lines), 3).tolist()
        for row in rows:
            tok = [float(t) for t in lines[row].split()]
            if key[1] == "gap":
                nelect = sum(cfg["potcar_zval_assumed"][e] * c for e, c in s["composition"].items())
                h = nelect // 2 - bmin
                raw = tok[h + 1] - tok[h]
            else:
                raw = tok[-1] - tok[0]
            spot.append(abs(raw - vals[row]))
    report["raw_spot_check_max_abs_diff_eV"] = max(spot)
    report["raw_spot_check_n"] = len(spot)
    report["raw_spot_check_pass"] = max(spot) < 1e-6

    # 2. reproduce summary statistics from saved per-frame values
    diffs = []
    for r in csv.DictReader((out / "summary_stats.csv").open()):
        x = np.array([v for _, v in sorted(obs[(r["system"], r["observable"])])])
        diffs.append(abs(x.mean() - float(r["mean_eV"])))
        diffs.append(abs(x.std(ddof=1) - float(r["sd_eV"])))
    report["summary_reproduce_max_abs_diff_eV"] = max(diffs)
    report["summary_reproduce_pass"] = max(diffs) < 1e-4

    # 3. SYNTHETIC estimator check: AR(1), tau_true = (1+phi)/(2(1-phi))
    syn = []
    for phi in (0.5, 0.9, 0.97):
        tau_true = (1 + phi) / (2 * (1 - phi))
        est = []
        g = np.random.default_rng(42)
        for _ in range(50):
            n = 1999
            e = g.normal(size=n)
            x = np.empty(n)
            x[0] = e[0] / math.sqrt(1 - phi ** 2)
            for i in range(1, n):
                x[i] = phi * x[i - 1] + e[i]
            est.append(tau_int_sokal(x, 5.0)[0])
        syn.append({"phi": phi, "tau_true": round(tau_true, 2), "tau_est_median": round(float(np.median(est)), 2),
                    "tau_est_p10_p90": [round(float(np.quantile(est, 0.1)), 2), round(float(np.quantile(est, 0.9)), 2)]})
    report["SYNTHETIC_ar1_tau_check"] = syn

    # 4. split integrity on selected frames
    by = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader((out / "selected_snapshots.csv").open()):
        by[r["system"]][r["split"]].append(int(r["row"]))
    guards = {r["system"]: int(r["guard_frames"]) for r in csv.DictReader((out / "split_checks.csv").open())}
    viol = []
    for sid, d in by.items():
        for a_, b_ in (("train", "val"), ("val", "test"), ("train", "test")):
            if d.get(a_) and d.get(b_):
                m = min(abs(i - j) for i in d[a_] for j in d[b_])
                if m < guards[sid] - 1:
                    viol.append((sid, a_, b_, m))
    report["split_violations"] = viol
    report["split_pass"] = not viol

    (out / "validation.json").write_text(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps(report, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
