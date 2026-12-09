"""KS energies and fragment character for a band window over MD frames.

Every trajectory diagnostic in this package reads the same object: for each
frame and each selected VASP band, the eigenvalue and the fragment weights.
It is built in exactly one of three ways, and each records where it came from:

``load_fragment_series_from_frames``
    numbered frame directories, each with a PROCAR, plus an atom-group map.
``load_fragment_series_from_manifest``
    the projection manifest a character run already uses, plus the same map.
``load_fragment_series_from_character``
    the ``projection_character.csv`` a character run already wrote, with
    energies from the NAMD ``EIGTXT`` -- no PROCAR is opened again.

Fragment weights are always produced by
:func:`namd_analysis.character.group_band_weights`, the same routine the
population analysis uses, so an audit and a population can never disagree
about what "PCBM character" means.  Which atoms belong to which fragment is
never decided here: it is read from an :class:`~namd_analysis.character.AtomGroupMap`.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..character import (
    AtomGroupMap,
    CharacterError,
    _load_projection_manifest,
    check_atom_groups_fit,
    group_band_weights,
)
from ..io.procar import ProcarFormatError, read_procar_ion_totals
from .common import AuditInputError, discover_frame_dirs, select_frames


def normalize_fragment_weights(raw: np.ndarray) -> np.ndarray:
    """Divide raw fragment weights by their sum over fragments (last axis).

    A sample whose fragments capture no weight at all cannot be normalized and
    is refused; it is never set to an even split or to zero.
    """
    raw = np.asarray(raw, dtype=float)
    if np.any(raw < -1.0e-12):
        raise AuditInputError("fragment weights must be non-negative")
    total = raw.sum(axis=-1, keepdims=True)
    if np.any(total <= 1.0e-14):
        raise AuditInputError(
            "a (frame, band) sample captures zero weight in every fragment; its "
            "character is undefined and is not normalized"
        )
    return raw / total


@dataclass
class FragmentSeries:
    """Energies ``(nframe, nband)`` and normalized weights ``(nframe, nband, ngroup)``."""

    frames: np.ndarray
    bands: np.ndarray
    group_names: List[str]
    energies: np.ndarray
    weights: np.ndarray
    captured: Optional[np.ndarray] = None
    source: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.frames = np.asarray(self.frames, dtype=int)
        self.bands = np.asarray(self.bands, dtype=int)
        self.energies = np.asarray(self.energies, dtype=float)
        self.weights = np.asarray(self.weights, dtype=float)
        nf, nb, ng = len(self.frames), len(self.bands), len(self.group_names)
        if self.energies.shape != (nf, nb):
            raise AuditInputError(f"energies have shape {self.energies.shape}, expected {(nf, nb)}")
        if self.weights.shape != (nf, nb, ng):
            raise AuditInputError(f"weights have shape {self.weights.shape}, expected {(nf, nb, ng)}")
        if np.any(np.diff(self.frames) <= 0):
            raise AuditInputError("frames must be strictly increasing")
        if np.any(np.diff(self.bands) <= 0):
            raise AuditInputError("bands must be strictly increasing")
        sums = self.weights.sum(axis=-1)
        if not np.allclose(sums, 1.0, atol=1.0e-6):
            worst = float(np.max(np.abs(sums - 1.0)))
            raise AuditInputError(
                f"fragment weights must sum to one over the declared groups (worst "
                f"deviation {worst:.3g}); use normalize_fragment_weights on raw weights"
            )

    @classmethod
    def from_raw(cls, frames, bands, group_names, energies, raw_weights, source=None):
        raw = np.asarray(raw_weights, dtype=float)
        return cls(
            frames=frames, bands=bands, group_names=list(group_names),
            energies=energies, weights=normalize_fragment_weights(raw),
            captured=raw.sum(axis=-1), source=dict(source or {}),
        )

    # -- indexing -----------------------------------------------------------

    def frame_index(self) -> Dict[int, int]:
        return {int(f): i for i, f in enumerate(self.frames)}

    def band_index(self) -> Dict[int, int]:
        return {int(b): i for i, b in enumerate(self.bands)}

    def group_index(self, name: str) -> int:
        try:
            return self.group_names.index(name)
        except ValueError:
            raise AuditInputError(
                f"group {name!r} is not defined; the atom-group map declares {self.group_names}"
            ) from None

    def subset(self, frames: Optional[Sequence[int]] = None, bands: Optional[Sequence[int]] = None):
        """A new series restricted to the named frames/bands (all must exist)."""
        fi = self.frame_index()
        bi = self.band_index()
        f_sel = list(self.frames) if frames is None else sorted({int(f) for f in frames})
        b_sel = list(self.bands) if bands is None else sorted({int(b) for b in bands})
        missing_f = [f for f in f_sel if f not in fi]
        missing_b = [b for b in b_sel if b not in bi]
        if missing_f or missing_b:
            raise AuditInputError(
                f"subset asks for absent frames {missing_f[:10]} / bands {missing_b}"
            )
        rows = [fi[f] for f in f_sel]
        cols = [bi[b] for b in b_sel]
        return FragmentSeries(
            frames=f_sel, bands=b_sel, group_names=list(self.group_names),
            energies=self.energies[np.ix_(rows, cols)],
            weights=self.weights[np.ix_(rows, cols)],
            captured=None if self.captured is None else self.captured[np.ix_(rows, cols)],
            source=dict(self.source),
        )

    def dominant(self) -> Tuple[np.ndarray, np.ndarray]:
        """Index of the dominant group and its weight, each ``(nframe, nband)``."""
        return np.argmax(self.weights, axis=-1), np.max(self.weights, axis=-1)

    def dominant_names(self) -> np.ndarray:
        index, _ = self.dominant()
        return np.asarray(self.group_names, dtype=object)[index]

    def steps(self) -> List[Tuple[int, int, int]]:
        """``(before_index, after_index, frame_gap)`` for each consecutive pair loaded."""
        return [
            (i - 1, i, int(self.frames[i] - self.frames[i - 1]))
            for i in range(1, len(self.frames))
        ]

    # -- persistence ----------------------------------------------------------

    def save_npz(self, path) -> Path:
        path = Path(path)
        np.savez_compressed(
            path, frames=self.frames, bands=self.bands, energies=self.energies,
            weights=self.weights,
            captured=self.captured if self.captured is not None else np.empty(0),
            group_names=np.asarray(self.group_names),
            source=np.asarray(json.dumps(self.source, default=str)),
        )
        return path

    @classmethod
    def load_npz(cls, path) -> "FragmentSeries":
        with np.load(path, allow_pickle=False) as data:
            captured = data["captured"]
            return cls(
                frames=data["frames"], bands=data["bands"],
                group_names=[str(g) for g in data["group_names"]],
                energies=data["energies"], weights=data["weights"],
                captured=captured if captured.size else None,
                source=json.loads(str(data["source"])),
            )


# --------------------------------------------------------------------------
# Loading from PROCAR
# --------------------------------------------------------------------------


def _read_one(args) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, int]:
    """Worker body; module-level so a process pool can pickle it."""
    path, bands, groups_payload = args
    atom_groups = AtomGroupMap(**groups_payload)
    try:
        projection = read_procar_ion_totals(path, bands=bands)
    except ProcarFormatError as exc:
        raise AuditInputError(str(exc)) from exc
    if projection.energies is None:
        raise AuditInputError(
            f"{path}: at least one requested band line carries no readable energy, "
            "so KS energies cannot be taken from this PROCAR"
        )
    order = [projection.band_index()[b] for b in bands]
    try:
        # Checked per frame, before any ion index is used.
        check_atom_groups_fit(atom_groups, projection.nions, path)
        weights, captured, _total = group_band_weights(projection, atom_groups, bands)
    except CharacterError as exc:
        raise AuditInputError(str(exc)) from exc
    return projection.nions, projection.energies[order], weights, captured, len(order)


def _groups_payload(atom_groups: AtomGroupMap) -> Dict[str, Any]:
    return {
        "groups": {k: list(v) for k, v in atom_groups.groups.items()},
        "complete_atoms": atom_groups.complete_atoms,
        "min_projection_weight": atom_groups.min_projection_weight,
    }


def atom_groups_digest(atom_groups: AtomGroupMap) -> str:
    text = json.dumps(_groups_payload(atom_groups), sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_from_paths(
    entries: Sequence[Tuple[int, Path]],
    atom_groups: AtomGroupMap,
    bands: Sequence[int],
    workers: int,
    source: Dict[str, Any],
) -> FragmentSeries:
    bands = [int(b) for b in bands]
    if not entries:
        raise AuditInputError("no frames to load")
    payload = _groups_payload(atom_groups)
    jobs = [(path, bands, payload) for _, path in entries]
    if workers and workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_read_one, jobs, chunksize=4))
    else:
        results = [_read_one(job) for job in jobs]
    nions = results[0][0]
    for (_frame, path), result in zip(entries, results):
        if result[0] != nions:
            raise AuditInputError(
                f"{path}: {result[0]} ions, but {entries[0][1]} has {nions}; every "
                "frame must describe the same structure"
            )
    source = {
        **source,
        "bands": bands,
        "n_ions": nions,
        "atom_groups_sha256": atom_groups_digest(atom_groups),
        "energy_source": "PROCAR band lines",
    }
    return FragmentSeries(
        frames=[frame for frame, _ in entries],
        bands=bands,
        group_names=atom_groups.names,
        energies=np.stack([r[1] for r in results]),
        weights=np.stack([r[2] for r in results]),
        captured=np.stack([r[3] for r in results]),
        source=source,
    )


def load_fragment_series_from_frames(
    root=None,
    atom_groups: AtomGroupMap = None,
    bands: Sequence[int] = (),
    *,
    frame_dirs: Optional[Mapping[int, Any]] = None,
    frames: Optional[Sequence[int]] = None,
    frame_min: Optional[int] = None,
    frame_max: Optional[int] = None,
    procar_name: str = "PROCAR",
    workers: int = 1,
) -> FragmentSeries:
    """Parse the PROCAR in each selected numbered frame directory.

    ``workers > 1`` parses frames in a process pool; the default is serial,
    which is enough for event windows and neighbourhoods of a few frames.
    """
    if atom_groups is None:
        raise AuditInputError("an atom-group map is required to define fragment character")
    if frame_dirs is None:
        frame_dirs = discover_frame_dirs(root, required_file=procar_name)
    frame_dirs = {int(k): Path(v) for k, v in frame_dirs.items()}
    chosen = select_frames(frame_dirs, frame_min, frame_max, frames)
    entries = [(frame, frame_dirs[frame] / procar_name) for frame in chosen]
    return _load_from_paths(
        entries, atom_groups, bands, workers,
        {"kind": "frame_directories", "root": str(root) if root else None,
         "procar_name": procar_name},
    )


def load_fragment_series_from_manifest(
    manifest_path,
    atom_groups: AtomGroupMap,
    bands: Sequence[int],
    *,
    frames: Optional[Sequence[int]] = None,
    frame_min: Optional[int] = None,
    frame_max: Optional[int] = None,
    workers: int = 1,
) -> FragmentSeries:
    """Parse the PROCARs a projection manifest names, for the selected frames."""
    try:
        manifest = _load_projection_manifest(manifest_path)
    except CharacterError as exc:
        raise AuditInputError(str(exc)) from exc
    lookup = dict(manifest.frames)
    chosen = select_frames(lookup, frame_min, frame_max, frames)
    entries = [(frame, lookup[frame]) for frame in chosen]
    return _load_from_paths(
        entries, atom_groups, bands, workers,
        {"kind": "projection_manifest", "manifest": str(manifest_path)},
    )


def load_fragment_series_from_character(
    projection_character,
    eigtxt,
    bmin: int,
    bands: Optional[Sequence[int]] = None,
    *,
    frames: Optional[Sequence[int]] = None,
    frame_min: Optional[int] = None,
    frame_max: Optional[int] = None,
    eigtxt_first_frame: int = 1,
) -> FragmentSeries:
    """Reuse a character run's ``projection_character.csv`` and the NAMD EIGTXT.

    EIGTXT column ``k`` is VASP band ``bmin + k`` and row ``r`` (zero-based) is
    MD frame ``eigtxt_first_frame + r``; both are stated in the source record
    because neither can be read back from the file.
    """
    from ..crossings import CrossingError, read_projection_character
    from ..io.hefei import read_eigtxt

    try:
        character = read_projection_character(projection_character)
    except CrossingError as exc:
        raise AuditInputError(str(exc)) from exc
    energies_all = read_eigtxt(eigtxt)
    eig_frames = np.arange(eigtxt_first_frame, eigtxt_first_frame + energies_all.shape[0])
    eig_bands = np.arange(bmin, bmin + energies_all.shape[1])
    wanted_bands = [int(b) for b in (bands if bands else character.bands)]
    missing = sorted(set(wanted_bands) - set(int(b) for b in character.bands))
    missing_e = sorted(set(wanted_bands) - set(int(b) for b in eig_bands))
    if missing or missing_e:
        raise AuditInputError(
            f"bands {missing} are absent from {projection_character} and/or bands "
            f"{missing_e} from {eigtxt} (EIGTXT covers {eig_bands[0]}..{eig_bands[-1]} "
            f"with BMIN={bmin})"
        )
    common = sorted(set(int(f) for f in character.frames) & set(int(f) for f in eig_frames))
    chosen = select_frames(common, frame_min, frame_max, frames)
    c_frame = character.frame_index()
    c_band = character.band_index()
    rows = [c_frame[f] for f in chosen]
    weights = character.weights[np.ix_(rows, [c_band[b] for b in wanted_bands])]
    energies = energies_all[np.ix_(
        [int(f - eigtxt_first_frame) for f in chosen], [int(b - bmin) for b in wanted_bands]
    )]
    captured = None
    if character.captured is not None:
        captured = character.captured[np.ix_(rows, [c_band[b] for b in wanted_bands])]
    return FragmentSeries(
        frames=chosen, bands=wanted_bands, group_names=list(character.groups),
        energies=energies, weights=normalize_fragment_weights(weights), captured=captured,
        source={
            "kind": "projection_character",
            "projection_character": str(projection_character),
            "eigtxt": str(eigtxt),
            "bmin": int(bmin),
            "eigtxt_first_frame": int(eigtxt_first_frame),
            "energy_source": "EIGTXT (NAMD basis energies)",
            "frame_convention": (
                f"EIGTXT row r is MD frame {eigtxt_first_frame} + r; column k is VASP "
                f"band {bmin} + k. Both are declared, not read from the file"
            ),
        },
    )
