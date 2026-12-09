#!/usr/bin/env python3
"""
validate_B_provenance.py

Pre-commit provenance checks for trajectory B, run on the machine that holds
B's own files.  Nothing here is inferred from configuration A.

1. Atom partition, from B's actual POSCAR:
   species blocks in file order; the chemical formula of every declared
   fragment; the covalently bonded molecules found from the coordinates and
   whether each lies inside exactly one fragment; what ions 269-282 are and
   which fragment their bonded heavy atom belongs to; and where the legacy
   carbon-count rule differs from the validated atom_groups.json.

2. Legacy vs validated partition, on the frames that matter:
   B1-B4 pair classification, minimum gaps and fragment character;
   fragment centroids and coherent-shift candidates; the largest change of any
   fragment weight (delta), which bounds the change of every projected
   fragment population P_g = sum_i P_i w_ig by delta and of every per-pass net
   change by 2*delta; and, given an ensemble per_history.csv, how many
   histories sit close enough to the +/-SIGN_TOLERANCE boundary that a
   2*delta change could move them between gain / flat / loss.

3. Frame convention:
   first/last directory labels (0000-1999 or 0001-2000), the projection
   manifest's frame -> directory map, and which EIGTXT row holds which
   directory's energies -- tested directly against PROCAR eigenvalues at row
   offsets -3..+3 and for a midpoint (E_d + E_d+1)/2 convention; optionally
   the NATXT row offset from |NAC| vs gap.  Then B1-B4 are evaluated under the
   directory-number convention and under the legacy row-position convention.

Usage (from anywhere; paths are explicit):

    python validate_B_provenance.py \
        --root /ddnB/.../FAPI_001_BCF_PCBM_B \
        --atom-groups NuTest/B/atom_groups.json \
        --manifest NuTest/B/projection_manifest.json \
        --eigtxt /path/to/B/EIGTXT --bmin 976 \
        [--natxt /path/to/B/NATXT] \
        [--per-history analysis/ensemble_v0.7.2_<job>/per_history.csv] \
        --workers 8 --out B_provenance_validation

Writes ``validation_report.json`` and ``validation_report.md`` into --out.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bcf_pcbm_audit_config import (
    BAND_WINDOW,
    b_events,
    compare_partitions,
    legacy_carbon_rule_groups,
    perovskite_group,
)

from namd_analysis.audit import (
    AuditEvent,
    FragmentSeries,
    analyze_crossing_window,
    analyze_fragment_level_shifts,
    load_fragment_series_from_frames,
)
from namd_analysis.audit.common import discover_frame_dirs
from namd_analysis.character import AtomGroupMap, _load_projection_manifest
from namd_analysis.ensemble import SIGN_TOLERANCE
from namd_analysis.io.hefei import read_eigtxt, read_natxt
from namd_analysis.io.poscar import read_poscar_structure
from namd_analysis.provenance import environment, fingerprint
from namd_analysis.report import write_json

#: Covalent radii (Angstrom), Cordero et al. 2008; only the molecular elements.
COVALENT_RADII = {"H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57}
BOND_FACTOR = 1.2
PCBM_H_IONS = list(range(269, 283))


# --------------------------------------------------------------------------
# 1. Partition from the structure
# --------------------------------------------------------------------------


def species_blocks(symbols: Sequence[str]) -> List[Tuple[str, int, int]]:
    """``(symbol, first_ion, last_ion)`` runs in file order, one-based."""
    blocks: List[Tuple[str, int, int]] = []
    for i, sym in enumerate(symbols, start=1):
        if blocks and blocks[-1][0] == sym and blocks[-1][2] == i - 1:
            blocks[-1] = (sym, blocks[-1][1], i)
        else:
            blocks.append((sym, i, i))
    return blocks


def formula(symbols: Sequence[str], ions: Sequence[int]) -> str:
    counts = Counter(symbols[i - 1] for i in ions)
    order = [e for e in ("C", "H") if e in counts] + sorted(e for e in counts if e not in ("C", "H"))
    return "".join(f"{e}{counts[e] if counts[e] > 1 else ''}" for e in order)


def covalent_components(structure, factor: float = BOND_FACTOR) -> List[List[int]]:
    """Covalently bonded molecules among the molecular elements (one-based ions)."""
    idx = [i for i, s in enumerate(structure.symbols) if s in COVALENT_RADII]
    if not idx:
        return []
    radii = np.array([COVALENT_RADII[structure.symbols[i]] for i in idx])
    dist = structure.distances(idx)
    bonded = (dist < factor * (radii[:, None] + radii[None, :])) & (dist > 0.1)
    seen = np.zeros(len(idx), dtype=bool)
    components = []
    for start in range(len(idx)):
        if seen[start]:
            continue
        stack, members = [start], []
        seen[start] = True
        while stack:
            k = stack.pop()
            members.append(idx[k] + 1)
            for n in np.flatnonzero(bonded[k] & ~seen):
                seen[n] = True
                stack.append(int(n))
        components.append(sorted(members))
    return components


def owner_map(groups: AtomGroupMap) -> Dict[int, str]:
    return {atom: name for name, atoms in groups.groups.items() for atom in atoms}


def canon(name: str) -> str:
    """One name for the perovskite fragment, whichever map spelled it."""
    return "perovskite" if name in ("PVSK", "perovskite") else name


def partition_report(structure, validated: AtomGroupMap,
                     h_ions: Sequence[int] = PCBM_H_IONS) -> Dict[str, Any]:
    symbols = structure.symbols
    owner = owner_map(validated)
    components = covalent_components(structure)
    comp_rows = []
    for members in components:
        groups = sorted({owner.get(i, "unassigned") for i in members})
        comp_rows.append({"ions": [members[0], members[-1]], "n": len(members),
                          "formula": formula(symbols, members), "groups": groups,
                          "consistent": len(groups) == 1})
    by_formula = Counter((r["formula"], tuple(r["groups"])) for r in comp_rows)
    radii_idx = [i for i, s in enumerate(symbols) if s in COVALENT_RADII]
    dist = structure.distances(radii_idx) if radii_idx else None
    pos = {ion0: k for k, ion0 in enumerate(radii_idx)}
    h_rows = []
    for ion in h_ions:
        if ion > len(symbols):
            continue
        row = {"ion": ion, "symbol": symbols[ion - 1], "validated_group": owner.get(ion)}
        if symbols[ion - 1] in COVALENT_RADII and dist is not None:
            d = dist[pos[ion - 1]].copy()
            d[pos[ion - 1]] = np.inf
            heavy = [k for k, i0 in enumerate(radii_idx) if symbols[i0] != "H"]
            k = min(heavy, key=lambda k: d[k])
            partner = radii_idx[k] + 1
            row.update({"bonded_to": partner, "bonded_symbol": symbols[partner - 1],
                        "bond_length": float(d[k]), "bonded_group": owner.get(partner)})
            row["same_group_as_bonded_atom"] = row["bonded_group"] == row["validated_group"]
        h_rows.append(row)
    try:
        legacy = legacy_carbon_rule_groups(symbols)
        legacy_formulas = {g: formula(symbols, a) for g, a in legacy.groups.items()}
        legacy_diff = compare_partitions(legacy, validated)
    except ValueError as exc:  # the legacy rule needs >= 45 C; say so rather than guess
        legacy_formulas, legacy_diff = {}, {"not_applicable": str(exc)}
    return {
        "poscar": str(structure.path),
        "n_ions": len(symbols),
        "species_order": [b[0] for b in species_blocks(symbols)],
        "species_blocks": [{"symbol": s, "first": a, "last": b, "count": b - a + 1}
                           for s, a, b in species_blocks(symbols)],
        "validated_group_formulas": {g: formula(symbols, a) for g, a in validated.groups.items()},
        "legacy_group_formulas": legacy_formulas,
        "molecules": [{"formula": f, "groups": list(g), "count": n} for (f, g), n in sorted(by_formula.items())],
        "all_molecules_inside_one_group": all(r["consistent"] for r in comp_rows),
        "inconsistent_molecules": [r for r in comp_rows if not r["consistent"]],
        "ions_269_282": h_rows,
        "ions_269_282_all_H_bonded_within_PCBM": bool(h_rows) and all(
            r["symbol"] == "H" and r.get("validated_group") == "PCBM" and r.get("bonded_group") == "PCBM"
            for r in h_rows
        ),
        "legacy_vs_validated": legacy_diff,
    }


# --------------------------------------------------------------------------
# 3. Frame convention
# --------------------------------------------------------------------------


def directory_report(root, manifest_path=None) -> Dict[str, Any]:
    all_dirs = discover_frame_dirs(root)
    procar_dirs = [f for f, d in all_dirs.items() if (d / "PROCAR").is_file()]
    labels = sorted(all_dirs)
    first, last = labels[0], labels[-1]
    style = f"{first:04d}-{last:04d}"
    out: Dict[str, Any] = {
        "root": str(root),
        "n_directories": len(labels),
        "first_label": first,
        "last_label": last,
        "numbering": style,
        "contiguous": labels == list(range(first, last + 1)),
        "n_with_procar": len(procar_dirs),
        "labels_without_procar": sorted(set(labels) - set(procar_dirs))[:20],
        "row_position_equals_label": [f for f in labels] == list(range(len(labels))),
        "row_minus_label_offset": sorted({r - f for r, f in enumerate(sorted(procar_dirs))}),
    }
    if manifest_path:
        manifest = _load_projection_manifest(manifest_path)
        offsets = Counter()
        mapped = {}
        for frame, path in manifest.frames:
            try:
                label = int(Path(path).parent.name)
            except ValueError:
                label = None
            mapped[frame] = label
            offsets[None if label is None else label - frame] += 1
        out["manifest"] = {
            "path": str(manifest_path),
            "first_frame": manifest.frames[0][0],
            "last_frame": manifest.frames[-1][0],
            "n_frames": len(manifest.frames),
            "cycle_length": manifest.cycle_length,
            "directory_minus_frame": {str(k): v for k, v in offsets.items()},
            "identity_map": set(offsets) == {0},
            "first_entries": [[f, str(p)] for f, p in manifest.frames[:3]],
            "directories_not_in_manifest": sorted(set(labels) - {v for v in mapped.values() if v is not None}),
        }
    return out


def eigtxt_alignment(series: FragmentSeries, eigtxt: np.ndarray, bmin: int,
                     offsets: Sequence[int] = range(-3, 4)) -> Dict[str, Any]:
    """Which EIGTXT row holds which directory's eigenvalues.

    Hypothesis ``k``: EIGTXT row r (one-based) holds directory r + k.  Also the
    midpoint hypothesis: row r holds (E_{r+k} + E_{r+k+1}) / 2.  Energies are
    compared raw and as band-to-band gaps (immune to a constant reference
    shift).  PROCAR prints eight decimals, so a true match sits near 1e-6 eV.
    """
    cols = [int(b) - bmin for b in series.bands]
    if min(cols) < 0 or max(cols) >= eigtxt.shape[1]:
        raise ValueError(f"bands {list(series.bands)} not inside EIGTXT columns with BMIN={bmin}")
    eig = eigtxt[:, cols]
    frame_at = series.frame_index()
    results = []
    for mode in ("point", "midpoint"):
        for k in offsets:
            raw, gap = [], []
            for frame, fi in frame_at.items():
                row = frame - k  # one-based row
                if not 1 <= row <= eig.shape[0]:
                    continue
                if mode == "point":
                    e_p = series.energies[fi]
                else:
                    if frame + 1 not in frame_at:
                        continue
                    e_p = 0.5 * (series.energies[fi] + series.energies[frame_at[frame + 1]])
                e_t = eig[row - 1]
                raw.append(np.max(np.abs(e_t - e_p)))
                gap.append(np.max(np.abs(np.diff(e_t) - np.diff(e_p))))
            if raw:
                results.append({"mode": mode, "offset": k, "n": len(raw),
                                "median_max_abs_diff_eV": float(np.median(raw)),
                                "median_max_abs_gap_diff_eV": float(np.median(gap))})
    results.sort(key=lambda r: r["median_max_abs_gap_diff_eV"])
    best = results[0] if results else None
    second = results[1] if len(results) > 1 else None
    unambiguous = bool(best and second and best["median_max_abs_gap_diff_eV"] < 1e-4
                       and second["median_max_abs_gap_diff_eV"] > 10 * max(best["median_max_abs_gap_diff_eV"], 1e-7))
    return {
        "hypotheses": results,
        "best": best,
        "unambiguous": unambiguous,
        "constant_shift_eV": None if not best else float(best["median_max_abs_diff_eV"]),
        "reading": (
            None if not best else
            f"EIGTXT row r holds directory r{best['offset']:+d} ({best['mode']})"
        ),
    }


def natxt_alignment(eigtxt: np.ndarray, natxt: np.ndarray, pairs: Sequence[Tuple[int, int]],
                    offsets: Sequence[int] = range(-2, 3)) -> Dict[str, Any]:
    """Rank correlation of |NAC_ij(row r)| with 1/gap_ij(EIGTXT row r + k).

    Supportive only: a coupling between snapshots r and r+1 peaks where either
    snapshot's gap is smallest, so a half-step convention cannot be told apart
    from this alone.
    """
    def rank(x):
        order = np.argsort(x)
        r = np.empty(len(x))
        r[order] = np.arange(len(x))
        return r

    out = []
    n = min(natxt.shape[0], eigtxt.shape[0])
    for k in offsets:
        scores = []
        for i, j in pairs:
            rows = np.arange(max(0, -k), min(n, n - k))
            nac = np.abs(natxt[rows, i, j])
            gap = np.abs(eigtxt[rows + k, i] - eigtxt[rows + k, j])
            if len(rows) > 3:
                scores.append(float(np.corrcoef(rank(nac), rank(1.0 / np.maximum(gap, 1e-9)))[0, 1]))
        out.append({"offset": k, "spearman": float(np.mean(scores)) if scores else None})
    best = max(out, key=lambda r: -np.inf if r["spearman"] is None else r["spearman"])
    return {"scores": out, "best_offset": best["offset"],
            "note": "supportive only; NATXT row r is expected to couple snapshots r and r+1"}


# --------------------------------------------------------------------------
# 2. Legacy vs validated, on the loaded frames
# --------------------------------------------------------------------------


def refined_groups(validated: AtomGroupMap, legacy: AtomGroupMap) -> AtomGroupMap:
    """The common refinement of two complete partitions, so PROCARs are parsed once."""
    if not (validated.complete_atoms and legacy.complete_atoms):
        raise ValueError("both partitions must be complete to share one parse")
    ov, ol = owner_map(validated), owner_map(legacy)
    cells: Dict[str, List[int]] = {}
    for atom in sorted(ov):
        cells.setdefault(f"{ov[atom]}|{ol.get(atom)}", []).append(atom)
    return AtomGroupMap(groups=cells, complete_atoms=True)


def collapse(series: FragmentSeries, side: int) -> FragmentSeries:
    """Sum refined cells onto one side's groups (0 = validated, 1 = legacy)."""
    names: List[str] = []
    for cell in series.group_names:
        g = cell.split("|")[side]
        if g not in names:
            names.append(g)
    w = np.zeros(series.weights.shape[:2] + (len(names),))
    for ci, cell in enumerate(series.group_names):
        w[..., names.index(cell.split("|")[side])] += series.weights[..., ci]
    return FragmentSeries(series.frames, series.bands, names, series.energies, w,
                          captured=series.captured, source=dict(series.source, partition_side=side))


def aligned_names(validated: FragmentSeries, legacy: FragmentSeries) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Both weight arrays on one group order, perovskite/PVSK treated as one name."""
    names = [canon(n) for n in validated.group_names]
    lidx = [[canon(n) for n in legacy.group_names].index(n) for n in names]
    return validated.weights, legacy.weights[..., lidx], names


def per_event(series: FragmentSeries, events: Sequence[AuditEvent], padding: int) -> Dict[str, Any]:
    out = {}
    for e in events:
        d = analyze_crossing_window(series, e, padding=padding)
        out[e.name] = [
            {k: p.as_row()[k] for k in ("band_a", "band_b", "classification", "min_gap", "min_gap_frame",
                                        "exchanged", "dominant_a_first", "dominant_a_last",
                                        "dominant_b_first", "dominant_b_last", "min_contrast")}
            | {"weights_at_min_gap": p.weights_at_min_gap}
            for p in d.pairs
        ]
    return out


def shifted(events: Sequence[AuditEvent], by: int) -> List[AuditEvent]:
    return [AuditEvent(e.name, e.first + by, e.last + by, e.bands, e.role) for e in events]


def to_row_convention(events: Sequence[AuditEvent], labels: Sequence[int]) -> List[AuditEvent]:
    return [AuditEvent(e.name, int(labels[e.first]), int(labels[e.last]), e.bands, e.role)
            for e in events if e.last < len(labels)]


def shift_report(series: FragmentSeries, events, padding: int) -> Dict[str, Any]:
    out = {}
    for e in events:
        frames = [f for f in e.frames(padding) if f in series.frame_index()]
        if len(frames) < 2:
            continue
        sub = series.subset(frames=frames)
        ref = perovskite_group(sub.group_names)
        r = analyze_fragment_level_shifts(sub, reference_group=ref)
        out[e.name] = {
            "candidates": [(canon(c["group"]), c["frame"], round(c["d_mean"], 5), round(c["rigidity_ratio"], 4))
                           for c in r.candidates],
            "centroids": {row["frame"]: {k: v for k, v in row.items() if k.endswith("_centroid")}
                          for row in r.frame_rows},
        }
    return out


def centroid_difference(a: Dict[str, Any], b: Dict[str, Any]) -> Optional[float]:
    worst = 0.0
    for event, rec in a.items():
        for frame, cents in rec["centroids"].items():
            other = b.get(event, {}).get("centroids", {}).get(frame, {})
            for k, v in cents.items():
                k2 = k.replace("perovskite", "pvsk") if k not in other else k
                w = other.get(k2)
                if v is not None and w is not None:
                    worst = max(worst, abs(v - w))
    return worst


def history_sensitivity(per_history: Path, events, two_delta: float) -> Dict[str, Any]:
    with per_history.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    for e in events:
        cols = [c for c in (rows[0].keys() if rows else [])
                if c.endswith("_net_per_pass") and c.split("__")[0] in (e.name, f"crossing_{e.name}")]
        for col in cols:
            vals = np.array([float(r[col]) for r in rows if r.get(col) not in (None, "")])
            near = int(np.sum(np.abs(np.abs(vals) - SIGN_TOLERANCE) <= two_delta))
            out[col] = {
                "n_histories": int(vals.size),
                "n_gain": int(np.sum(vals > SIGN_TOLERANCE)),
                "n_loss": int(np.sum(vals < -SIGN_TOLERANCE)),
                "within_2delta_of_sign_tolerance": near,
            }
    return out


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------


def sampled_frames(labels: Sequence[int], events, padding: int, stride: int) -> List[int]:
    wanted = {f for e in events for f in e.frames(padding + 1)}
    wanted |= {f for f in labels[::stride]} | {f + 1 for f in labels[::stride]}
    return sorted(f for f in wanted if f in set(labels))


def verdicts(report: Dict[str, Any]) -> List[str]:
    lines = []
    p = report["partition"]
    lines.append(f"species order in B's POSCAR: {' '.join(p['species_order'])} ({p['n_ions']} ions)")
    lines.append(f"ions 269-282 are H bonded within PCBM: {p['ions_269_282_all_H_bonded_within_PCBM']}")
    lines.append(f"every covalent molecule lies inside one validated fragment: {p['all_molecules_inside_one_group']}")
    lines.append(f"legacy vs validated: {p['legacy_vs_validated'] or 'identical'}")
    d = report["directories"]
    lines.append(f"frame directories: {d['numbering']} ({d['n_directories']}), row - label = {d['row_minus_label_offset']}")
    if "manifest" in d:
        m = d["manifest"]
        lines.append(f"manifest frames {m['first_frame']}..{m['last_frame']}, directory - frame = {m['directory_minus_frame']}, "
                     f"directories outside the manifest: {m['directories_not_in_manifest']}")
    if report.get("eigtxt"):
        e = report["eigtxt"]
        lines.append(f"EIGTXT: {e['reading']} (unambiguous: {e['unambiguous']})")
    s = report["sensitivity"]
    lines.append(f"max |w_legacy - w_validated| over loaded frames: delta = {s['delta_all_frames']:.3g}; "
                 f"in B1-B4 windows: {s['delta_in_windows']:.3g}; 2*delta vs SIGN_TOLERANCE {SIGN_TOLERANCE:g}")
    lines.append(f"B1-B4 pair classifications identical across partitions: {s['classifications_identical']}")
    lines.append(f"minimum gaps identical across partitions: {s['min_gaps_identical']}")
    lines.append(f"coherent-shift candidates identical across partitions: {s['shift_candidates_identical']}; "
                 f"max centroid difference {s['max_centroid_difference_eV']:.3g} eV")
    c = report["convention"]
    lines.append(f"B1-B4 classifications unchanged by a one-frame shift: {c['robust_to_one_frame_shift']}")
    if c.get("row_convention_differs_from_label") is None:
        lines.append(f"legacy row convention: {c.get('row_convention_note')}")
    else:
        lines.append(f"legacy row convention names different frames than directory numbers: "
                     f"{c['row_convention_differs_from_label']}")
    if report.get("histories"):
        near = sum(v["within_2delta_of_sign_tolerance"] for v in report["histories"].values())
        lines.append(f"histories within 2*delta of the sign tolerance (could change direction class): {near}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Trajectory-B provenance validation (partition, frames, events).")
    ap.add_argument("--root", required=True, help="B campaign root holding numbered frame directories")
    ap.add_argument("--atom-groups", required=True, help="B's validated atom_groups.json")
    ap.add_argument("--poscar", default=None, help="B POSCAR (default: first frame's POSCAR/CONTCAR)")
    ap.add_argument("--manifest", default=None, help="B's projection_manifest.json")
    ap.add_argument("--eigtxt", default=None)
    ap.add_argument("--natxt", default=None)
    ap.add_argument("--bmin", type=int, default=BAND_WINDOW[0])
    ap.add_argument("--per-history", default=None, help="ensemble per_history.csv for the B1-B4 table")
    ap.add_argument("--padding", type=int, default=20)
    ap.add_argument("--stride", type=int, default=50, help="extra frames sampled for the EIGTXT check")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="B_provenance_validation")
    args = ap.parse_args(argv)

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = discover_frame_dirs(root)
    poscar = Path(args.poscar) if args.poscar else next(
        p for d in dirs.values() for p in (d / "POSCAR", d / "CONTCAR") if p.is_file())
    structure = read_poscar_structure(poscar)
    validated = AtomGroupMap.from_json(args.atom_groups)
    legacy = legacy_carbon_rule_groups(structure.symbols)
    events = b_events()
    bands = list(range(BAND_WINDOW[0], BAND_WINDOW[1] + 1))

    report: Dict[str, Any] = {
        "environment": environment(),
        "inputs": fingerprint([p for p in (poscar, args.atom_groups, args.manifest, args.eigtxt,
                                           args.natxt, args.per_history) if p]),
        "events": [e.as_dict() for e in events],
        "partition": partition_report(structure, validated),
        "directories": directory_report(root, args.manifest),
    }

    procar_labels = sorted(f for f, d in dirs.items() if (d / "PROCAR").is_file())
    frames = sampled_frames(procar_labels, events, args.padding, args.stride)
    refined = load_fragment_series_from_frames(root, refined_groups(validated, legacy), bands,
                                               frames=frames, workers=args.workers)
    val, leg = collapse(refined, 0), collapse(refined, 1)
    wv, wl, _ = aligned_names(val, leg)
    in_window = [val.frame_index()[f] for e in events for f in e.frames(1) if f in val.frame_index()]

    ev_val, ev_leg = per_event(val, events, args.padding), per_event(leg, events, args.padding)
    sh_val, sh_leg = shift_report(val, events, args.padding), shift_report(leg, events, args.padding)
    report["sensitivity"] = {
        "delta_all_frames": float(np.max(np.abs(wv - wl))),
        "delta_in_windows": float(np.max(np.abs(wv[in_window] - wl[in_window]))) if in_window else None,
        "two_delta": 2 * float(np.max(np.abs(wv[in_window] - wl[in_window]))) if in_window else None,
        "sign_tolerance": SIGN_TOLERANCE,
        "bound_note": (
            "P_g = sum_i P_i w_ig with sum_i P_i = 1, so changing the partition moves every "
            "projected fragment population by at most delta and every per-pass net change "
            "across a window by at most 2*delta. delta is taken over the six-state basis."
        ),
        "classifications_identical": all(
            [p["classification"] for p in ev_val[n]] == [p["classification"] for p in ev_leg[n]] for n in ev_val),
        "min_gaps_identical": all(
            [p["min_gap"] for p in ev_val[n]] == [p["min_gap"] for p in ev_leg[n]] for n in ev_val),
        "shift_candidates_identical": all(
            [c[:2] for c in sh_val.get(n, {}).get("candidates", [])]
            == [c[:2] for c in sh_leg.get(n, {}).get("candidates", [])] for n in sh_val),
        "max_centroid_difference_eV": centroid_difference(sh_val, sh_leg),
        "events_validated": ev_val,
        "events_legacy": ev_leg,
        "shifts_validated": {k: v["candidates"] for k, v in sh_val.items()},
        "shifts_legacy": {k: v["candidates"] for k, v in sh_leg.items()},
    }

    convention: Dict[str, Any] = {}
    for by in (-1, 1):
        moved = per_event(val, shifted(events, by), args.padding)
        convention[f"shift_{by:+d}"] = {n: [p["classification"] for p in v] for n, v in moved.items()}
    convention["robust_to_one_frame_shift"] = all(
        convention[f"shift_{by:+d}"][n] == [p["classification"] for p in ev_val[n]]
        for by in (-1, 1) for n in ev_val)
    rows = to_row_convention(events, procar_labels)
    convention["row_convention_windows"] = [e.as_dict() for e in rows]
    if len(rows) == len(events):
        convention["row_convention_differs_from_label"] = any(
            (r.first, r.last) != (e.first, e.last) for r, e in zip(rows, events))
        convention["row_convention_events"] = per_event(val, rows, args.padding)
    else:
        # Fewer directories than the window numbers: they cannot be row positions.
        convention["row_convention_differs_from_label"] = None
        convention["row_convention_note"] = (
            f"only {len(procar_labels)} PROCAR directories, so windows up to frame "
            f"{max(e.last for e in events)} cannot be read as row positions"
        )
    report["convention"] = convention

    if args.eigtxt:
        eig = read_eigtxt(args.eigtxt)
        report["eigtxt"] = {"rows": int(eig.shape[0]), "columns": int(eig.shape[1]),
                            **eigtxt_alignment(val, eig, args.bmin)}
        if args.natxt:
            nat = read_natxt(args.natxt, nstates=eig.shape[1])
            pairs = [(b - args.bmin, b + 1 - args.bmin) for b in bands[:-1]]
            report["natxt"] = {"rows": int(nat.shape[0]), **natxt_alignment(eig, nat, pairs)}
    if args.per_history and report["sensitivity"]["two_delta"] is not None:
        report["histories"] = history_sensitivity(Path(args.per_history), events,
                                                  report["sensitivity"]["two_delta"])

    report["verdicts"] = verdicts(report)
    write_json(out / "validation_report.json", report)
    (out / "validation_report.md").write_text(
        "# Trajectory B provenance validation\n\n" + "\n".join(f"- {v}" for v in report["verdicts"]) + "\n")
    print("\n".join(report["verdicts"]))
    print(f"\nwrote {out / 'validation_report.json'} and {out / 'validation_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
