#!/usr/bin/env python3
"""Electronic-surrogate feasibility study on existing FAPI(001) CA-NAC outputs.

One entry point, no side effects outside ``--out``:

    python run_feasibility.py --config config.json --out output

Steps (all on existing files; nothing is computed with DFT and nothing is
trained beyond a mean predictor):

1. inventory + provenance (SHA-256 of every file actually read)
2. band assignment from NELECT = sum(ZVAL * count), checked against the
   NAMD band window, so that a column is never called "VBM"/"CBM" by index alone
3. extraction of within-snapshot energy differences (no vacuum alignment needed)
4. QC: row counts, ordering, duplicate rows, jumps, drift, archive duplicates
5. autocorrelation (Sokal-windowed integrated time), block SEM, N_eff
6. per-system distributions and treatment contrasts with uncertainty
7. snapshot selection with temporal-block splits and guard gaps
8. mean-predictor baseline on the temporal test block and label-budget arithmetic

Reuses ``namd_analysis.io`` readers from this repository.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from namd_analysis.io.namelist import read_namelist  # noqa: E402
from namd_analysis.io.tables import read_numeric_table  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ----------------------------------------------------------------------------- utils
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(path: Path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def load_roots(config_path: Path) -> dict:
    """Absolute data roots live in the gitignored paths.local.json beside the config,
    so committed files and outputs only ever carry ${ROOT} placeholders."""
    local = config_path.parent / "paths.local.json"
    if not local.exists():
        sys.exit(f"{local} missing; copy paths.local.example.json and fill in the roots")
    return json.loads(local.read_text())


def resolve(s: str, roots: dict) -> str:
    for k, v in roots.items():
        s = s.replace("${%s}" % k, v)
    if "${" in s:
        raise KeyError(f"unresolved placeholder in {s!r}")
    return s


def redact(s, roots: dict) -> str:
    s = str(s).replace("\\", "/")
    for k, v in sorted(roots.items(), key=lambda kv: -len(kv[1])):
        s = s.replace(v.replace("\\", "/"), "${%s}" % k)
    return s


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    return round(float(x), nd)


# ----------------------------------------------------------------------------- statistics
def acf(x: np.ndarray) -> np.ndarray:
    """Normalized autocorrelation by FFT, biased (1/N) estimator, rho(0)=1."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    c = np.fft.irfft(f * np.conj(f))[:n] / n
    return c / c[0]


def tau_int_sokal(x: np.ndarray, c: float = 5.0):
    """Integrated autocorrelation time, tau = 1/2 + sum_{t>=1} rho(t),
    summed up to the first window M with M >= c * tau(M) (Sokal).
    Returned in units of samples. N_eff = N / (2 tau)."""
    rho = acf(x)
    tau = 0.5
    m_used = len(rho) - 1
    for m in range(1, len(rho)):
        tau += rho[m]
        if m >= c * tau:
            m_used = m
            break
    return float(tau), int(m_used), rho


def block_sem(x: np.ndarray, block: int) -> float:
    """Standard error of the mean from non-overlapping blocks (tail discarded)."""
    nb = len(x) // block
    if nb < 4:
        return float("nan")
    means = x[: nb * block].reshape(nb, block).mean(axis=1)
    return float(means.std(ddof=1) / math.sqrt(nb))


def moving_block_bootstrap(x: np.ndarray, block: int, n_boot: int, rng, stat):
    n = len(x)
    nblocks = int(math.ceil(n / block))
    starts_max = n - block
    out = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, starts_max + 1, size=nblocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        out[b] = stat(x[idx])
    return out


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--out", default=str(HERE / "output"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text())
    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        sys.exit(f"{out} exists and is not empty; pass --overwrite")
    (out / "figures").mkdir(parents=True, exist_ok=True)

    roots = load_roots(Path(args.config))
    root = Path(resolve(cfg["data_root"], roots))
    zval = cfg["potcar_zval_assumed"]
    dt = float(cfg["dt_fs"])
    A = cfg["analysis"]
    rng = np.random.default_rng(A["seed"])

    inventory, provenance_files, qc_rows, obs_rows = [], [], [], []
    series = {}  # sid -> dict(obs_name -> np.ndarray)
    meta = {}

    # ---------------------------------------------------------------- 1-4 inventory, assignment, extraction, QC
    for s in cfg["systems"]:
        sid, d = s["id"], root / s["dir"]
        files = sorted(p.name for p in d.iterdir() if p.is_file())
        nac_name = next((f for f in files if f.startswith("NATXT")), None)
        caeig = next((f for f in files if f.startswith("CAeig_")), None)
        for name in ["EIGTXT", "inp", "input.py", "INICON", nac_name, caeig]:
            if name:
                p = d / name
                provenance_files.append({"system": sid, "path": redact(p, roots), "bytes": p.stat().st_size, "sha256": sha256(p)})

        nml = read_namelist(d / "inp")
        bmin, bmax = int(nml["BMIN"]), int(nml["BMAX"])
        ipy = (d / "input.py").read_text()
        t_start = int(re.search(r"^T_start\s*=\s*(\d+)", ipy, re.M).group(1))
        t_end = int(re.search(r"^T_end\s*=\s*(\d+)", ipy, re.M).group(1))
        ipy_bmin = int(re.search(r"^bmin\s*=\s*(\d+)", ipy, re.M).group(1))
        ipy_bmax = int(re.search(r"^bmax\s*=\s*(\d+)", ipy, re.M).group(1))
        gamma = "is_gamma_version  = True" in ipy

        E = read_numeric_table(d / "EIGTXT")
        n, nb = E.shape
        nelect = sum(zval[el] * c for el, c in s["composition"].items())
        odd = nelect % 2 == 1
        homo = int(math.ceil(nelect / 2))  # highest (partly) occupied band, ISPIN=1 assumed
        lumo = homo + (0 if False else 1)
        in_window = bmin <= homo <= bmax and lumo <= bmax

        # --- observables (within-snapshot differences only)
        obs = {}
        assign = ""
        if s["group"] == "defect_unassigned" or odd:
            obs["window_sep"] = E[:, -1] - E[:, 0]
            assign = (f"UNASSIGNED: inferred NELECT={nelect} is odd -> band {homo} half-filled if neutral and ISPIN=1; "
                      f"charge state unknown, so E{bmax}-E{bmin} is reported only as a band-window separation")
        elif in_window:
            ch, cl = homo - bmin, lumo - bmin
            obs["gap"] = E[:, cl] - E[:, ch]
            assign = f"HOMO={homo} (col {ch}), LUMO={lumo} (col {cl}) from NELECT={nelect}"
            if ch >= 1:
                obs["occ_split"] = E[:, ch] - E[:, ch - 1]
                assign += f"; occ_split = E{homo}-E{homo-1}"
        else:
            assign = f"HOMO {homo} outside window {bmin}-{bmax}; no observable extracted"
        series[sid] = obs

        # --- QC
        sorted_ok = bool(np.all(np.diff(E, axis=1) >= 0))
        dup_rows = int(np.sum(np.all(np.diff(E, axis=0) == 0, axis=1)))
        caeig_same = (sha256(d / caeig) == sha256(d / "EIGTXT")) if caeig else None
        for oname, x in obs.items():
            dx = np.diff(x)
            mad = np.median(np.abs(dx - np.median(dx))) * 1.4826
            jumps = np.where(np.abs(dx - np.median(dx)) > A["jump_robust_z"] * mad)[0]
            t = np.arange(n) * dt / 1000.0  # ps
            slope = np.polyfit(t, x, 1)[0]
            h = n // 2
            blk = int(A["primary_block_fs"] / dt)
            se_half = math.sqrt(block_sem(x[:h], blk // 2) ** 2 + block_sem(x[h:], blk // 2) ** 2)
            qc_rows.append({
                "system": sid, "observable": oname, "n_rows": n, "nsw_inp": nml.get("NSW"),
                "canac_dirs": f"{t_start:04d}..{t_end:04d}", "rows_expected": t_end - t_start,
                "rows_ok": n == t_end - t_start, "bands_sorted": sorted_ok, "dup_consecutive_rows": dup_rows,
                "CAeig_identical_to_EIGTXT": caeig_same,
                "jumps_gt_robust_z": len(jumps), "jump_frames": ";".join(str(j + 1) for j in jumps[:10]),
                "max_abs_step_eV": fmt(np.abs(dx).max()), "robust_sd_step_eV": fmt(mad),
                "drift_eV_per_ps": fmt(slope), "half2_minus_half1_eV": fmt(x[h:].mean() - x[:h].mean()),
                "half_diff_over_se": fmt((x[h:].mean() - x[:h].mean()) / se_half if se_half > 0 else float("nan"), 2),
            })
            for r in range(n):
                obs_rows.append({"system": sid, "observable": oname, "row": r, "canac_dir": f"{t_start + r:04d}",
                                 "time_fs": r * dt, "value_eV": f"{x[r]:.6f}"})

        meta[sid] = {"n": n, "bmin": bmin, "bmax": bmax, "nelect": nelect, "homo": homo, "odd": odd,
                     "assign": assign, "in_window": in_window}
        inventory.append({
            "system_id": sid, "source_dir": redact(d, roots), "trajectory_id": f"{s['dir']} (single CA-NAC segment)",
            "description": s["description"], "composition": " ".join(f"{k}{v}" for k, v in s["composition"].items()),
            "n_atoms": sum(s["composition"].values()), "composition_status": s["composition_status"],
            "composition_source": s["composition_source"],
            "surface_termination": "FAI-terminated (001), disordered FA (per directory name; not re-verified)",
            "defect": s["defect"], "defect_charge": s["defect_charge"], "passivant": s["passivant"],
            "cell_vacuum": "unknown for NAMD frames; MD family cell 47.41 x 19.52 x 18.83 A, slab normal along a",
            "temperature_K": nml.get("TEMP"), "timestep_fs": nml.get("POTIM"),
            "trajectory_length_fs": (n) * dt, "equilibration": "unknown (segment origin within MD not recorded locally)",
            "sampling": "CA-NAC static SCFs on consecutive 1 fs frames of one AIMD segment",
            "functional": "PBE (inferred: MD INCAR has no GGA/METAGGA tag)", "dispersion": "D3 zero (IVDW=11, from MD INCAR; NAMD SCF INCAR not local)",
            "soc": "none (vasp_gam per input.py)", "spin": "ISPIN=1 assumed (ispin=1 in input.py)",
            "kpoints": "Gamma only" if gamma else "unknown", "encut_eV": "400 in MD INCAR; NAMD SCF unknown",
            "dipole_correction": "unknown (not set in MD INCAR)", "nelect_inferred": nelect,
            "namd_window": f"{bmin}-{bmax}", "inputpy_window": f"{ipy_bmin}-{ipy_bmax}",
            "band_assignment": assign,
            "files": ";".join(files),
            "missing": "frame geometries; OUTCAR/INCAR of SCFs (NELECT, ENCUT, LDIPOL); PROCAR/projections; occupations",
        })

    # Archive duplicates (Feb6 zip vs Mar10 directory)
    dup_rows = []
    zpath = Path(resolve(cfg["duplicate_archive_zip"], roots))
    if zpath.exists():
        with zipfile.ZipFile(zpath) as z:
            for info in z.infolist():
                if info.filename.endswith("/EIGTXT"):
                    h = hashlib.sha256(z.read(info)).hexdigest()
                    match = [p["system"] for p in provenance_files
                             if Path(p["path"]).name == "EIGTXT" and p["sha256"] == h]
                    dup_rows.append({"zip_member": info.filename, "sha256": h,
                                     "matches": ";".join(match) or "none (different data)"})
    write_csv(out / "archive_duplicates.csv", dup_rows, ["zip_member", "sha256", "matches"])

    # Archive sensitivity set: byte-different files may still be numerically identical
    # (re-export) or genuinely different trajectories. Never merged into the primary set.
    arch_rows = []
    feb = cfg.get("archive_sensitivity", {})
    if zpath.exists() and feb:
        with zipfile.ZipFile(zpath) as z:
            for member, spec in feb["members"].items():
                Ez = np.loadtxt(io.StringIO(z.read(member).decode()))
                gz = Ez[:, 1] - Ez[:, 0]
                tau_z = tau_int_sokal(gz, A["sokal_c"])[0]
                row = {"zip_member": member, "assumed_system": spec["system"], "settings_status": spec["status"],
                       "n": len(gz), "gap_mean_eV": fmt(gz.mean()), "gap_sd_eV": fmt(gz.std(ddof=1)),
                       "tau_int_fs": fmt(tau_z * dt, 1), "n_eff": fmt(len(gz) / (2 * tau_z), 1),
                       "sem_eV": fmt(max(gz.std(ddof=1) / math.sqrt(len(gz) / (2 * tau_z)),
                                         block_sem(gz, int(A["primary_block_fs"] / dt))), 4)}
                ref = spec.get("compare_to")
                if ref and "gap" in series.get(ref, {}):
                    gm = series[ref]["gap"]
                    row.update({"compare_to": ref, "max_abs_diff_vs_ref_eV": fmt(np.abs(gz - gm).max(), 6),
                                "corr_lag0_vs_ref": fmt(np.corrcoef(gz, gm)[0, 1], 4),
                                "mean_minus_ref_eV": fmt(gz.mean() - gm.mean())})
                    dup = np.abs(gz - gm).max() < 1e-3 and np.corrcoef(gz, gm)[0, 1] > 0.9999
                    row["verdict"] = ("same frames as primary (sub-meV differences: re-export / precision); excluded"
                                      if dup else "different trajectory or different settings; NOT merged")
                arch_rows.append(row)
    write_csv(out / "archive_sensitivity.csv", arch_rows)

    # Assignment validation: pristine HOMO must equal NAMD BMIN under assumed ZVALs
    pv = meta["pristine"]
    zval_check = {"pristine_nelect": pv["nelect"], "pristine_homo": pv["homo"], "namd_bmin": pv["bmin"],
                  "pass": pv["homo"] == pv["bmin"] and pv["homo"] + 1 == pv["bmax"]}

    write_csv(out / "inventory.csv", inventory)
    write_csv(out / "qc.csv", qc_rows)
    write_csv(out / "observables.csv", obs_rows)

    # ---------------------------------------------------------------- 5-6 autocorrelation, blocks, distributions
    stats_rows, block_rows, acf_store = [], [], {}
    pblk = int(A["primary_block_fs"] / dt)
    for sid, obs in series.items():
        for oname, x in obs.items():
            tau, m, rho = tau_int_sokal(x, A["sokal_c"])
            acf_store[(sid, oname)] = rho
            n = len(x)
            neff = n / (2 * tau)
            for L in A["block_lengths_fs"]:
                b = int(L / dt)
                block_rows.append({"system": sid, "observable": oname, "block_fs": L, "n_blocks": n // b,
                                   "sem_eV": fmt(block_sem(x, b), 5)})
            first_zero = int(np.argmax(rho <= 0)) if np.any(rho <= 0) else None
            q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
            stats_rows.append({
                "system": sid, "observable": oname, "n": n, "mean_eV": fmt(x.mean()), "sd_eV": fmt(x.std(ddof=1)),
                "q05": fmt(q[0]), "q25": fmt(q[1]), "median": fmt(q[2]), "q75": fmt(q[3]), "q95": fmt(q[4]),
                "min": fmt(x.min()), "max": fmt(x.max()),
                "tau_int_fs": fmt(tau * dt, 1), "sokal_window_fs": m * dt,
                "acf_first_zero_fs": first_zero * dt if first_zero is not None else "",
                "n_eff": fmt(neff, 1), "sem_tau_eV": fmt(x.std(ddof=1) / math.sqrt(neff), 5),
                "sem_block_primary_eV": fmt(block_sem(x, pblk), 5),
                "sampled_time_ps": n * dt / 1000.0,
            })
    write_csv(out / "summary_stats.csv", stats_rows)
    write_csv(out / "block_sem.csv", block_rows)
    S = {(r["system"], r["observable"]): r for r in stats_rows}

    def sem_conservative(sid, oname):
        r = S[(sid, oname)]
        vals = [r["sem_tau_eV"], r["sem_block_primary_eV"]]
        vals = [v for v in vals if v != ""]
        return max(vals)

    contrast_rows = []
    for c in cfg["contrasts"]:
        t, k = c["treated"], c["control"]
        oname = "gap" if "gap" in series[t] and "gap" in series[k] else "window_sep"
        if oname not in series[t] or oname not in series[k]:
            continue
        xt, xk = series[t][oname], series[k][oname]
        d = xt.mean() - xk.mean()
        se = math.sqrt(sem_conservative(t, oname) ** 2 + sem_conservative(k, oname) ** 2)
        sens = []
        for L in A["block_lengths_fs"]:
            b = int(L / dt)
            s2 = block_sem(xt, b) ** 2 + block_sem(xk, b) ** 2
            sens.append(f"{L}fs:{math.sqrt(s2):.4f}")
        bt = moving_block_bootstrap(xt, pblk, A["bootstrap_n"], rng, lambda v: v.std(ddof=1))
        bk = moving_block_bootstrap(xk, pblk, A["bootstrap_n"], rng, lambda v: v.std(ddof=1))
        ratio = bt / bk
        q95t = moving_block_bootstrap(xt, pblk, A["bootstrap_n"], rng, lambda v: np.quantile(v, 0.05))
        q95k = moving_block_bootstrap(xk, pblk, A["bootstrap_n"], rng, lambda v: np.quantile(v, 0.05))
        dq05 = q95t - q95k
        contrast_rows.append({
            "treated": t, "control": k, "observable": oname, "label": c["label"],
            "delta_mean_eV": fmt(d), "se_eV": fmt(se), "z": fmt(d / se, 2),
            "ci95_low_eV": fmt(d - 1.96 * se), "ci95_high_eV": fmt(d + 1.96 * se),
            "se_by_block_length": " ".join(sens),
            "sd_treated_eV": fmt(xt.std(ddof=1)), "sd_control_eV": fmt(xk.std(ddof=1)),
            "sd_ratio": fmt(xt.std(ddof=1) / xk.std(ddof=1), 3),
            "sd_ratio_ci95": f"{np.quantile(ratio, 0.025):.3f}-{np.quantile(ratio, 0.975):.3f}",
            "delta_q05_eV": fmt(np.quantile(xt, 0.05) - np.quantile(xk, 0.05)),
            "delta_q05_ci95": f"{np.quantile(dq05, 0.025):.3f}-{np.quantile(dq05, 0.975):.3f}",
            "uncertainty_kind": "within-trajectory sampling only (one trajectory per system; not replicate reproducibility)",
        })
    write_csv(out / "contrasts.csv", contrast_rows)

    # ---------------------------------------------------------------- 7 snapshot selection with temporal splits
    sel_rows, split_checks = [], []
    fr = A["split_fractions"]
    for sid, obs in series.items():
        oname = next(iter(obs))
        x = obs[oname]
        n = len(x)
        tau = float(S[(sid, oname)]["tau_int_fs"]) / dt
        guard = int(max(math.ceil(3 * tau), 25))
        b1, b2 = int(fr[0] * n), int((fr[0] + fr[1]) * n)
        def split_of(r):
            if r < b1 - guard // 2:
                return "train"
            if b1 + guard // 2 <= r < b2 - guard // 2:
                return "val"
            if r >= b2 + guard // 2:
                return "test"
            return "excluded_guard"
        stride = n // A["n_select"]
        offset = int(rng.integers(0, stride))
        chosen = [offset + k * stride for k in range(A["n_select"]) if offset + k * stride < n]
        for r in chosen:
            sp = split_of(r)
            sel_rows.append({"system": sid, "trajectory": cfg_dir(cfg, sid), "row": r, "canac_dir": f"{r + 1:04d}",
                             "time_fs": r * dt, "observable": oname, "value_eV": fmt(x[r]),
                             "selection_role": "unbiased_stride", "split": sp,
                             "label_status": "label exists (EIGTXT); geometry NOT available locally",
                             "output_path": ""})
        order = np.argsort(x)
        taken = set(chosen)
        for role, idxs in (("extreme_low", order), ("extreme_high", order[::-1])):
            k = 0
            for r in idxs:
                r = int(r)
                if all(abs(r - c) > tau for c in taken):
                    sel_rows.append({"system": sid, "trajectory": cfg_dir(cfg, sid), "row": r, "canac_dir": f"{r + 1:04d}",
                                     "time_fs": r * dt, "observable": oname, "value_eV": fmt(x[r]),
                                     "selection_role": role + " (NOT part of unbiased ensemble)", "split": "rare_event_holdout",
                                     "label_status": "label exists (EIGTXT); geometry NOT available locally",
                                     "output_path": ""})
                    taken.add(r)
                    k += 1
                    if k == A["n_extreme_each_side"]:
                        break
        # verify split separation over all frames, not only selected ones
        lab = np.array([split_of(r) for r in range(n)])
        def min_sep(a, b):
            ia, ib = np.where(lab == a)[0], np.where(lab == b)[0]
            return int(np.min(np.abs(ia[:, None] - ib[None, :]))) if len(ia) and len(ib) else None
        split_checks.append({"system": sid, "tau_int_fs": fmt(tau * dt, 1), "guard_frames": guard, "stride_frames": stride,
                             "stride_over_2tau": fmt(stride / (2 * tau), 2),
                             "min_sep_train_val": min_sep("train", "val"), "min_sep_val_test": min_sep("val", "test"),
                             "min_sep_train_test": min_sep("train", "test"),
                             "pass": all(v is not None and v > guard - 1 for v in [min_sep("train", "val"), min_sep("val", "test")])})
    write_csv(out / "selected_snapshots.csv", sel_rows)
    write_csv(out / "split_checks.csv", split_checks)

    # ---------------------------------------------------------------- 8 mean-predictor baseline + label budget
    base_rows = []
    for sid, obs in series.items():
        oname = next(iter(obs))
        x = obs[oname]
        n = len(x)
        b1, b2 = int(fr[0] * n), int((fr[0] + fr[1]) * n)
        tau = float(S[(sid, oname)]["tau_int_fs"]) / dt
        guard = int(max(math.ceil(3 * tau), 25))
        train = x[: b1 - guard // 2]
        test = x[b2 + guard // 2:]
        err = train.mean() - test
        base_rows.append({"system": sid, "observable": oname, "n_train": len(train), "n_test": len(test),
                          "mean_predictor_MAE_eV": fmt(np.abs(err).mean()), "RMSE_eV": fmt(np.sqrt((err ** 2).mean())),
                          "bias_eV": fmt(err.mean()), "p95_abs_err_eV": fmt(np.quantile(np.abs(err), 0.95)),
                          "test_block_mean_error_eV": fmt(train.mean() - test.mean())})
    write_csv(out / "baseline_mean_predictor.csv", base_rows)

    budget_rows = []
    for row in contrast_rows:
        t, k, oname = row["treated"], row["control"], row["observable"]
        d = abs(float(row["delta_mean_eV"]))
        target = d / 3.0
        for sid in (t, k):
            r = S[(sid, oname)]
            sd = float(r["sd_eV"])
            # SE of the difference <= target with equal SE per arm -> each arm SE <= target/sqrt(2)
            n_ind = 2 * (sd / target) ** 2 if target > 0 else float("inf")
            budget_rows.append({"contrast": f"{t} vs {k}", "system": sid, "observable": oname,
                                "abs_delta_eV": fmt(d), "target_se_eV(|delta|/3)": fmt(target),
                                "sd_eV": fmt(sd), "independent_frames_needed": int(math.ceil(n_ind)),
                                "n_eff_available": r["n_eff"],
                                "tau_int_fs": r["tau_int_fs"],
                                "frame_spacing_for_independence_fs": fmt(2 * float(r["tau_int_fs"]), 1),
                                "surrogate_rmse_needed_for_frame_level_eV": fmt(target),
                                "mean_predictor_rmse_eV(=sd)": fmt(sd)})
    write_csv(out / "label_budget.csv", budget_rows)

    # Between-trajectory scenario. CONDITIONAL: only valid if the Feb-6 PEAI/EHACl runs used the
    # same settings as the Mar-10 runs (not verifiable locally). Two runs per system ->
    # sigma_between ~ |d|/sqrt(2); pooled over the systems that have a second run.
    rep_rows = []
    ds = [float(r["mean_minus_ref_eV"]) for r in arch_rows
          if r.get("verdict", "").startswith("different") and r["assumed_system"] != "pristine"]
    if ds:
        sigma_b = math.sqrt(np.mean(np.square(ds)) / 2.0)
        for row in contrast_rows:
            if row["observable"] != "gap":
                continue
            d = abs(float(row["delta_mean_eV"]))
            n_traj = 2 * (3 * sigma_b / d) ** 2
            rep_rows.append({"contrast": f"{row['treated']} vs {row['control']}", "abs_delta_eV": fmt(d),
                             "sigma_between_traj_eV(conditional)": fmt(sigma_b), "n_pairs_used": len(ds),
                             "independent_trajectories_per_system_for_se<=delta/3": int(math.ceil(n_traj)),
                             "trajectories_available": 1})
    write_csv(out / "replicate_scenario.csv", rep_rows)

    provenance = {
        "generated_by": "studies/electronic_surrogate_feasibility/run_feasibility.py",
        "config": cfg, "config_sha256": sha256(Path(args.config)),
        "zval_assignment_check": zval_check,
        "frame_mapping": "EIGTXT row r (0-based) <-> CA-NAC directory r+1 (input.py Dirs '%04d', T_start=1); time = r*POTIM. "
                         "CA-NAC writes nsw-1 rows; whether a row is the energy at step r+1 or an r/r+1 midpoint is a +/-0.5 fs ambiguity "
                         "that does not affect distributions.",
        "files_read": provenance_files,
        "exclusions": ["IInt and BCF-IInt: no HOMO/LUMO observable (charge state and NELECT unknown); window separation reported only",
                       "No descriptor regression or structural surrogate: frame geometries not available locally",
                       "No absolute band energies: no vacuum/electrostatic reference in the files"],
        "uncertainty_conventions": {
            "tau_int": "1/2 + sum_{t>=1} rho(t), Sokal window c=%s, biased ACF; N_eff = N/(2 tau)" % A["sokal_c"],
            "sem": "max(SD/sqrt(N_eff), non-overlapping block SEM at %s fs)" % A["primary_block_fs"],
            "bootstrap": "moving-block bootstrap, block %s fs, %s resamples" % (A["primary_block_fs"], A["bootstrap_n"]),
        },
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str))

    # ---------------------------------------------------------------- figures
    plot_all(series, acf_store, block_rows, out / "figures", dt)
    print(json.dumps({"zval_check": zval_check, "out": str(out)}, indent=2))


def cfg_dir(cfg, sid):
    return next(s["dir"] for s in cfg["systems"] if s["id"] == sid)


def plot_all(series, acf_store, block_rows, figdir: Path, dt):
    order = ["pristine", "PEAI", "EHACl", "PEAI-EHACl", "BCF", "IInt", "BCF-IInt"]
    colors = dict(zip(order, ["#3b6fb6", "#d1495b", "#edae49", "#00798c", "#6a4c93", "#7f7f7f", "#2a9d8f"]))

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for sid in order:
        for oname, x in series.get(sid, {}).items():
            if oname == "occ_split":
                continue
            ax = axes[0] if oname == "gap" else axes[1]
            t = np.arange(len(x)) * dt / 1000
            ax.plot(t, x, lw=0.7, color=colors[sid], label=f"{sid}")
    axes[0].set_ylabel("KS gap E(LUMO)-E(HOMO) / eV")
    axes[0].set_title("Closed-shell systems: occupation-defined global KS gap")
    axes[1].set_ylabel("E(BMAX)-E(BMIN) / eV")
    axes[1].set_title("I-interstitial systems: band-window separation (state identity UNASSIGNED)")
    axes[1].set_xlabel("time in CA-NAC segment / ps")
    for ax in axes:
        ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(figdir / "timeseries.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = np.linspace(0.1, 2.35, 120)
    for sid in order:
        x = series.get(sid, {}).get("gap")
        if x is not None:
            ax.hist(x, bins=bins, histtype="step", lw=1.4, density=True, color=colors[sid], label=sid)
    ax.set_xlabel("KS gap / eV")
    ax.set_ylabel("density")
    ax.set_title("Instantaneous gap distributions, 300 K, one 2 ps segment each")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "gap_histograms.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (sid, oname), rho in acf_store.items():
        if oname == "occ_split":
            continue
        ax.plot(np.arange(len(rho))[:600] * dt, rho[:600], color=colors[sid], lw=1, label=f"{sid} ({oname})")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("lag / fs")
    ax.set_ylabel("normalized ACF")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(figdir / "acf.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    by = {}
    for r in block_rows:
        if r["observable"] == "occ_split":
            continue
        by.setdefault((r["system"], r["observable"]), []).append((r["block_fs"], r["sem_eV"]))
    for (sid, oname), pts in by.items():
        pts = [(a, b) for a, b in pts if b != ""]
        ax.plot([p[0] for p in pts], [1000 * p[1] for p in pts], "o-", color=colors[sid], label=f"{sid}")
    ax.set_xscale("log")
    ax.set_xlabel("block length / fs")
    ax.set_ylabel("block SEM of the mean / meV")
    ax.set_title("Block-length sensitivity (few blocks at 400 fs: noisy)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "block_sem.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
