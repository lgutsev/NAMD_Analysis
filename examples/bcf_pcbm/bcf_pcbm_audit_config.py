#!/usr/bin/env python3
"""
bcf_pcbm_audit_config.py

Study-specific configuration for running the post-NAMD audits on the
FAPI/BCF/PCBM trajectories.  Everything here is a property of THIS study and
is deliberately kept out of ``namd_analysis.audit``:

* the band window (976-981, the six-state NAMD basis),
* the trajectory-B event windows and their bands (``B_events.json``),
* fragment colours and legend labels,
* the LEGACY carbon-count partition rule the original diagnostic scripts used.

The legacy rule
---------------
The original scripts built fragments from POSCAR symbols::

    first 27 C -> PVSK,  next 18 C -> BCF,  remaining C -> PCBM,
    O -> PCBM,  B, F -> BCF,  everything else -> PVSK

That rule is NOT the validated partition.  With this structure's species order
(B, C, F, H, I, N, O, Pb) it sends PCBM's 14 H atoms (ions 269-282) to PVSK,
whereas the validated ``atom_groups.json`` (and the ``bcf_pcbm`` preset)
assigns them to PCBM.  It is kept only so the old outputs can be reproduced;
new work should pass ``--atom-groups atom_groups.json``.  Run this file on a
POSCAR to see the difference::

    python bcf_pcbm_audit_config.py POSCAR --compare NuTest/B/atom_groups.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from namd_analysis.audit import FragmentSeries, load_events_file, normalize_fragment_weights
from namd_analysis.character import AtomGroupMap
from namd_analysis.io.poscar import read_poscar_symbols

HERE = Path(__file__).resolve().parent

#: The six-state NAMD basis of this study (one-based VASP bands).
BAND_WINDOW = (976, 981)

#: Trajectory B's four character-exchange windows, with their bands.
B_EVENTS_FILE = HERE / "B_events.json"

#: Colours of the original clean plotter, for both spellings of the perovskite group.
FRAGMENT_COLORS = {
    "PVSK": (0.20, 0.35, 0.90),
    "perovskite": (0.20, 0.35, 0.90),
    "BCF": (0.10, 0.70, 0.30),
    "PCBM": (0.95, 0.55, 0.10),
}
LEGEND_LABELS = {
    "PVSK": "perovskite character",
    "perovskite": "perovskite character",
    "BCF": "BCF character",
    "PCBM": "PCBM character",
}
PEROVSKITE_NAMES = ("PVSK", "perovskite")


def b_events():
    return load_events_file(B_EVENTS_FILE)


def legacy_carbon_rule_groups(symbols: Sequence[str]) -> AtomGroupMap:
    """The original scripts' rule, reproduced exactly (one-based PROCAR ions)."""
    symbols = np.asarray(list(symbols))
    idx = np.arange(len(symbols))
    carbon = idx[symbols == "C"]
    if len(carbon) < 45:
        raise ValueError(f"the legacy rule needs at least 45 C atoms; found {len(carbon)}")
    pvsk = set(carbon[:27].tolist())
    bcf = set(carbon[27:45].tolist()) | set(idx[np.isin(symbols, ["B", "F"])].tolist())
    pcbm = set(carbon[45:].tolist()) | set(idx[symbols == "O"].tolist())
    assigned = pvsk | bcf | pcbm
    pvsk |= {i for i in idx.tolist() if i not in assigned}
    return AtomGroupMap(
        groups={
            "PVSK": sorted(i + 1 for i in pvsk),
            "BCF": sorted(i + 1 for i in bcf),
            "PCBM": sorted(i + 1 for i in pcbm),
        },
        complete_atoms=True,
    )


def find_poscar(root) -> Path:
    root = Path(root)
    for candidate in [root / "POSCAR", *sorted(root.glob("[0-9]*/POSCAR"))]:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no POSCAR in {root} or its frame directories")


def resolve_groups(atom_groups: Optional[str], root=".", quiet: bool = False):
    """``(AtomGroupMap, source description)``: the given JSON, else the legacy rule."""
    if atom_groups:
        return AtomGroupMap.from_json(atom_groups), str(atom_groups)
    poscar = find_poscar(root)
    groups = legacy_carbon_rule_groups(read_poscar_symbols(poscar))
    if not quiet:
        print(
            "WARNING: no --atom-groups given; using the LEGACY carbon-count rule on "
            f"{poscar}. It assigns every H atom (including PCBM's) to PVSK and differs "
            "from the validated atom_groups.json. Pass --atom-groups to use the "
            "validated partition.",
            file=sys.stderr,
        )
    return groups, f"legacy carbon-count rule applied to {poscar}"


def perovskite_group(names: Sequence[str]) -> Optional[str]:
    return next((n for n in names if n in PEROVSKITE_NAMES), None)


def compare_partitions(a: AtomGroupMap, b: AtomGroupMap) -> Dict[str, List[int]]:
    """Ions whose group differs between two maps, keyed ``'A-group -> B-group'``.

    Group names are compared after mapping PVSK and perovskite onto one name.
    """
    def owner(groups):
        out = {}
        for name, atoms in groups.groups.items():
            key = "perovskite" if name in PEROVSKITE_NAMES else name
            for atom in atoms:
                out[atom] = key
        return out

    oa, ob = owner(a), owner(b)
    diff: Dict[str, List[int]] = {}
    for atom in sorted(set(oa) | set(ob)):
        if oa.get(atom) != ob.get(atom):
            diff.setdefault(f"{oa.get(atom)} -> {ob.get(atom)}", []).append(atom)
    return diff


def load_legacy_weight_cache(npz, frame_labels: Sequence[int], bands: Sequence[int]) -> FragmentSeries:
    """Read the original plotters' ``pvsk_bcf_pcbm_weights.npz``.

    Its rows are the frame directories in sorted order and its columns are all
    bands; ``frame_labels`` gives the directory label of each row.  The weights
    in it were made with the legacy carbon-count rule.
    """
    with np.load(npz) as data:
        energies = data["Enr"]
        raw = np.stack([data["W_pvsk"], data["W_bcf"], data["W_pcbm"]], axis=-1)
    if energies.shape[0] != len(frame_labels):
        raise RuntimeError(
            f"{npz} has {energies.shape[0]} rows but {len(frame_labels)} frame directories "
            "were found; delete or rebuild the cache"
        )
    cols = [b - 1 for b in bands]
    return FragmentSeries(
        frames=list(frame_labels), bands=list(bands), group_names=["PVSK", "BCF", "PCBM"],
        energies=energies[:, cols], weights=normalize_fragment_weights(raw[:, cols, :]),
        source={"kind": "legacy_weight_cache", "cache": str(npz),
                "partition": "legacy carbon-count rule"},
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write or compare the legacy BCF/PCBM partition.")
    ap.add_argument("poscar")
    ap.add_argument("--write", default=None, help="write the legacy-rule partition as atom_groups JSON")
    ap.add_argument("--compare", default=None, help="validated atom_groups.json to compare against")
    args = ap.parse_args(argv)
    legacy = legacy_carbon_rule_groups(read_poscar_symbols(args.poscar))
    for name, atoms in legacy.groups.items():
        print(f"{name:5s} {len(atoms):4d} ions")
    if args.write:
        Path(args.write).write_text(json.dumps(
            {"groups": legacy.groups, "complete_atoms": True,
             "_comment": "LEGACY carbon-count rule; not the validated partition"}, indent=2) + "\n")
        print(f"wrote {args.write}")
    if args.compare:
        diff = compare_partitions(legacy, AtomGroupMap.from_json(args.compare))
        if not diff:
            print("the legacy rule and the validated partition agree on every ion")
        for change, atoms in diff.items():
            print(f"legacy {change} (validated): {len(atoms)} ions {atoms}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
