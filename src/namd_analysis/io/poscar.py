"""Per-ion chemical symbols from a VASP POSCAR/CONTCAR.

This reads *which element each ion is*, in PROCAR ion order.  It does not
decide which ions form a physical fragment: element blocks are not fragment
boundaries, and any rule that turns symbols into fragments is study-specific
and belongs with the study, not here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np


class PoscarFormatError(ValueError):
    """Raised when a POSCAR's species line cannot be read unambiguously."""


def _ints(fields: Sequence[str]) -> Optional[List[int]]:
    try:
        return [int(field) for field in fields]
    except ValueError:
        return None


def read_poscar_symbols(path, species: Optional[Sequence[str]] = None) -> List[str]:
    """Expanded symbol list, one entry per ion, in file order.

    VASP 5+ files carry a symbol line before the counts line.  VASP 4 files do
    not; for those the element names are taken from the comment line only if
    they match the number of count fields, or from ``species`` when given.
    """
    path = Path(path)
    lines = [line.strip() for line in path.read_text(errors="replace").splitlines()]
    lines = [line for line in lines if line]
    if len(lines) < 7:
        raise PoscarFormatError(f"{path}: too short to be a POSCAR")
    counts = _ints(lines[5].split())
    if counts is not None:
        symbols = list(species) if species else lines[0].split()
    else:
        symbols = list(species) if species else lines[5].split()
        counts = _ints(lines[6].split())
        if counts is None:
            raise PoscarFormatError(f"{path}: no ion-count line after the species line")
    if len(symbols) != len(counts):
        raise PoscarFormatError(
            f"{path}: {len(symbols)} species names {symbols} for {len(counts)} count fields "
            f"{counts}; pass species= explicitly"
        )
    expanded: List[str] = []
    for symbol, count in zip(symbols, counts):
        expanded.extend([symbol.split("/")[0].split("_")[0]] * count)
    return expanded


@dataclass
class PoscarStructure:
    """Symbols, fractional coordinates and lattice (rows are vectors, in Angstrom)."""

    path: Path
    symbols: List[str]
    fractional: np.ndarray  # (nions, 3)
    lattice: np.ndarray  # (3, 3)

    def distances(self, subset: Optional[Sequence[int]] = None) -> np.ndarray:
        """Minimum-image distance matrix (Angstrom) over zero-based *subset*."""
        idx = np.arange(len(self.symbols)) if subset is None else np.asarray(subset, dtype=int)
        frac = self.fractional[idx]
        delta = frac[:, None, :] - frac[None, :, :]
        delta -= np.round(delta)
        cart = delta @ self.lattice
        return np.sqrt(np.sum(cart * cart, axis=-1))


def read_poscar_structure(path, species: Optional[Sequence[str]] = None) -> PoscarStructure:
    """Read a POSCAR/CONTCAR including lattice and coordinates.

    Handles the scale line (a negative scale is a target volume), VASP 4 and 5
    species lines, ``Selective dynamics`` and Direct/Cartesian coordinates.
    """
    path = Path(path)
    symbols = read_poscar_symbols(path, species=species)
    lines = [line.strip() for line in path.read_text(errors="replace").splitlines()]
    lines = [line for line in lines if line]
    try:
        scale = float(lines[1].split()[0])
        lattice = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)])
    except (ValueError, IndexError) as exc:
        raise PoscarFormatError(f"{path}: unreadable scale or lattice lines") from exc
    # VASP applies one factor to the lattice and to Cartesian coordinates; a
    # negative scale is the target cell volume.
    factor = (abs(scale) / abs(np.linalg.det(lattice))) ** (1.0 / 3.0) if scale < 0 else scale
    lattice *= factor
    cursor = 6 if _ints(lines[5].split()) is not None else 7
    if lines[cursor][:1].lower() == "s":
        cursor += 1
    mode = lines[cursor][:1].lower()
    if mode not in ("d", "c", "k"):
        raise PoscarFormatError(f"{path}: expected Direct or Cartesian, found {lines[cursor]!r}")
    rows = lines[cursor + 1: cursor + 1 + len(symbols)]
    if len(rows) != len(symbols):
        raise PoscarFormatError(f"{path}: {len(rows)} coordinate rows for {len(symbols)} ions")
    coords = np.array([[float(x) for x in row.split()[:3]] for row in rows])
    fractional = coords if mode == "d" else (coords * factor) @ np.linalg.inv(lattice)
    return PoscarStructure(path=path, symbols=symbols, fractional=fractional, lattice=lattice)
