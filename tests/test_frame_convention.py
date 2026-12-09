"""The frame / row / interval mapping, pinned so it cannot drift silently.

Conventions this package commits to, each tested here:

* A frame is the number on its directory (``1574/`` is frame 1574), never a
  row position in a list of directories -- whether numbering starts at 0000
  or 0001, and whatever gaps there are.
* A projection manifest uses positive frame numbers only, so a ``0000``
  directory can never enter a character analysis as frame 0 by accident.
* EIGTXT row r (one-based) is MD frame ``eigtxt_first_frame + r - 1``
  (Hefei-NAMD: frame r).  The audit loader and ``crossings.load_couplings``
  must agree on this.
* The dish-cyclic time-to-frame map with period 1999 only ever yields frames
  1..1999.
* The B1-B4 windows are one fixed list, identical in ``B_events.json`` and the
  production profile, and the validation script's EIGTXT test recovers a
  planted row offset (including +/-1) and a midpoint convention.
"""

import bootstrap  # noqa: F401

import json
import sys
import unittest
from pathlib import Path

import numpy as np

import test_post_namd_audit as fx
from character_fixtures import write_procar
from namd_analysis.audit import load_fragment_series_from_character, load_fragment_series_from_frames
from namd_analysis.character import CharacterError, _load_projection_manifest, aligned_frames
from namd_analysis.crossings import load_couplings

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "bcf_pcbm"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

import validate_B_provenance as vb  # noqa: E402


class DirectoryNumbers(fx.TmpDirCase):
    def test_zero_based_and_one_based_trees_keep_their_numbers(self):
        for first in (0, 1):
            root = self.root / f"from{first}"
            for label in range(first, first + 5):
                fx.write_frame(root, label, energies={978: 0.8 + 0.01 * label})
            series = load_fragment_series_from_frames(root, fx.atom_groups(), fx.BANDS)
            self.assertEqual(list(series.frames), list(range(first, first + 5)))
            # The energy written into directory d is read back as frame d.
            for fi, frame in enumerate(series.frames):
                self.assertAlmostEqual(series.energies[fi, series.band_index()[978]], 0.8 + 0.01 * frame)
            report = vb.directory_report(root)
            self.assertEqual(report["numbering"], f"{first:04d}-{first + 4:04d}")
            self.assertEqual(report["row_minus_label_offset"], [-first])
            self.assertEqual(report["row_position_equals_label"], first == 0)

    def test_manifest_refuses_frame_zero(self):
        fx.write_frame(self.root, 0)
        manifest = self.root / "m.json"
        manifest.write_text(json.dumps({"frames": [{"frame": 0, "procar": "0000/PROCAR"}]}))
        with self.assertRaises(CharacterError):
            _load_projection_manifest(manifest)

    def test_manifest_directory_offset_is_reported(self):
        for label in range(0, 4):
            fx.write_frame(self.root, label)
        shifted = self.root / "shifted.json"  # frame f -> directory f-1
        shifted.write_text(json.dumps({"frames": [
            {"frame": f, "procar": f"{f - 1:04d}/PROCAR"} for f in (1, 2, 3)]}))
        report = vb.directory_report(self.root, shifted)
        self.assertEqual(report["manifest"]["directory_minus_frame"], {"-1": 3})
        self.assertFalse(report["manifest"]["identity_map"])
        self.assertEqual(report["manifest"]["directories_not_in_manifest"], [3])
        identity = self.root / "identity.json"
        identity.write_text(json.dumps({"procar_pattern": "{frame:04d}/PROCAR",
                                        "first_frame": 1, "last_frame": 3}))
        self.assertTrue(vb.directory_report(self.root, identity)["manifest"]["identity_map"])


class EigtxtRows(fx.TmpDirCase):
    def test_audit_loader_and_load_couplings_agree_on_row_one(self):
        rng = np.random.default_rng(3)
        eig = np.sort(rng.normal(size=(6, 6)), axis=1)
        path = self.root / "EIGTXT"
        np.savetxt(path, eig)
        couplings = load_couplings(path)
        self.assertEqual(list(couplings.frames), [1, 2, 3, 4, 5, 6])
        table = self.root / "pc.csv"
        with table.open("w") as handle:
            handle.write("frame,band,group,normalized_weight\n")
            for frame in range(1, 7):
                for band in fx.BANDS:
                    for g, w in zip(("PVSK", "BCF", "PCBM"), (0.2, 0.3, 0.5)):
                        handle.write(f"{frame},{band},{g},{w}\n")
        series = load_fragment_series_from_character(table, path, bmin=976)
        for frame in range(1, 7):
            np.testing.assert_allclose(series.energies[series.frame_index()[frame]],
                                       couplings.energies[list(couplings.frames).index(frame)])
        shifted = load_fragment_series_from_character(table, path, bmin=976, eigtxt_first_frame=0,
                                                      frames=[1, 2])
        np.testing.assert_allclose(shifted.energies[0], eig[1])

    def test_validation_recovers_planted_row_offsets(self):
        rng = np.random.default_rng(11)
        energies = {f: np.sort(rng.normal(size=6)) * 0.3 + 1.0 for f in range(0, 30)}
        root = self.root / "frames"
        for f, e in energies.items():
            fx.write_frame(root, f, energies=dict(zip(fx.BANDS, e)))
        series = load_fragment_series_from_frames(root, fx.atom_groups(), fx.BANDS)
        for k in (-1, 0, 1):
            # EIGTXT row r (one-based) holds directory r + k.
            eig = np.zeros((25, 6))
            for r in range(1, 26):
                eig[r - 1] = energies[r + k]
            result = vb.eigtxt_alignment(series, eig, bmin=976)
            self.assertEqual((result["best"]["mode"], result["best"]["offset"]), ("point", k))
            self.assertTrue(result["unambiguous"])
        mid = np.array([0.5 * (energies[r] + energies[r + 1]) for r in range(1, 26)])
        result = vb.eigtxt_alignment(series, mid, bmin=976)
        self.assertEqual((result["best"]["mode"], result["best"]["offset"]), ("midpoint", 0))


class CyclicFrames(unittest.TestCase):
    def test_period_1999_yields_frames_1_to_1999(self):
        frames = aligned_frames({"NAMDTINI": 1, "NSW": 2000}, 5000, "dish-cyclic", Path("x"))
        self.assertEqual((int(frames.min()), int(frames.max())), (1, 1999))
        self.assertEqual(list(frames[:3]), [1, 2, 3])
        self.assertEqual(int(frames[1998]), 1999)
        self.assertEqual(int(frames[1999]), 1)
        start = aligned_frames({"NAMDTINI": 1488, "NSW": 2000}, 5, "dish-cyclic", Path("x"))
        self.assertEqual(list(start), [1488, 1489, 1490, 1491, 1492])


class BWindows(unittest.TestCase):
    def test_windows_are_pinned(self):
        import bcf_pcbm_audit_config as config

        self.assertEqual(
            [(e.name, e.first, e.last, e.bands) for e in config.b_events()],
            [("B1", 1488, 1492, (978, 979)), ("B2", 1687, 1696, (978, 979, 980)),
             ("B3", 1801, 1811, (978, 980)), ("B4", 1846, 1855, (978, 979))],
        )

    def test_row_convention_translation(self):
        labels = list(range(1, 2001))  # a 0001-2000 tree
        events = vb.to_row_convention(vb.b_events(), labels)
        self.assertEqual([(e.first, e.last) for e in events],
                         [(1489, 1493), (1688, 1697), (1802, 1812), (1847, 1856)])
        zero = vb.to_row_convention(vb.b_events(), list(range(0, 2000)))  # 0000-1999
        self.assertEqual([(e.first, e.last) for e in zero],
                         [(1488, 1492), (1687, 1696), (1801, 1811), (1846, 1855)])


def b_like_poscar(path, spacing=3.0):
    """446 ions in B's species order on a cubic grid, PCBM H 269-282 bonded to C 47-60.

    Entirely synthetic: the coordinates only exist to exercise the bonding
    check; nothing about B's real geometry is assumed.
    """
    species = [("B", 1), ("C", 117), ("F", 15), ("H", 149), ("I", 81), ("N", 54), ("O", 2), ("Pb", 27)]
    n = sum(c for _, c in species)
    side = int(np.ceil(n ** (1 / 3)))
    box = side * spacing
    grid = np.array([(i, j, k) for i in range(side) for j in range(side) for k in range(side)][:n], float)
    cart = grid * spacing + 0.5
    for h, c in zip(range(269, 283), range(47, 61)):
        cart[h - 1] = cart[c - 1] + np.array([1.09, 0.0, 0.0])
    lines = ["B-like synthetic", "1.0", f"{box} 0 0", f"0 {box} 0", f"0 0 {box}",
             " ".join(s for s, _ in species), " ".join(str(c) for _, c in species), "Cartesian"]
    lines += [f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in cart]
    Path(path).write_text("\n".join(lines) + "\n")
    return path


class ValidationScriptEndToEnd(fx.TmpDirCase):
    def test_partition_and_full_run_on_synthetic_b_like_campaign(self):
        from namd_analysis.character import AtomGroupMap, _expand_atom_spec
        from namd_analysis.io.poscar import read_poscar_structure
        from namd_analysis.presets import PRESETS

        groups = PRESETS["bcf_pcbm"]["A"].atom_groups
        validated = AtomGroupMap(groups={k: _expand_atom_spec(v) for k, v in groups.items()})
        poscar = b_like_poscar(self.root / "POSCAR")
        report = vb.partition_report(read_poscar_structure(poscar), validated)
        self.assertEqual(report["species_order"], ["B", "C", "F", "H", "I", "N", "O", "Pb"])
        self.assertTrue(report["ions_269_282_all_H_bonded_within_PCBM"])
        self.assertTrue(report["all_molecules_inside_one_group"])
        self.assertEqual(report["validated_group_formulas"]["PCBM"], "C72H14O2")
        self.assertEqual(report["validated_group_formulas"]["BCF"], "C18BF15")
        self.assertEqual(report["legacy_vs_validated"], {"perovskite -> PCBM": list(range(269, 283))})

        # A small campaign: frames 1480..1500, every PROCAR with 446 ions.
        root = self.root / "B"
        owner = vb.owner_map(validated)
        rng = np.random.default_rng(5)
        for label in range(1480, 1501):
            d = root / f"{label:04d}"
            totals = {}
            for band in fx.BANDS:
                frac = {"perovskite": 0.1, "BCF": 0.1, "PCBM": 0.8} if band in (978, 979) else \
                       {"perovskite": 0.9, "BCF": 0.05, "PCBM": 0.05}
                sizes = {g: len(a) for g, a in validated.groups.items()}
                totals[band] = [frac[owner[i]] / sizes[owner[i]] for i in range(1, 447)]
            energies = {b: 0.8 + 0.05 * (b - 976) + 0.001 * rng.normal() for b in fx.BANDS}
            write_procar(d / "PROCAR", totals, band_energies=energies)
            (d / "OSZICAR").write_text(fx.OSZICAR_CONVERGED)
        (root / "INCAR").write_text("NELM = 120\nEDIFF = 1E-6\n")
        ag = self.root / "atom_groups.json"
        ag.write_text(json.dumps({"groups": groups, "complete_atoms": True}))
        per_history = self.root / "per_history.csv"
        per_history.write_text("history,crossing_B1__PCBM_net_per_pass\nh1,0.0011\nh2,0.5\nh3,-0.2\nh4,0.0\n")
        out = self.root / "out"
        code = vb.main(["--root", str(root), "--atom-groups", str(ag), "--poscar", str(poscar),
                        "--padding", "3", "--per-history", str(per_history), "--out", str(out)])
        self.assertEqual(code, 0)
        result = json.loads((out / "validation_report.json").read_text())
        self.assertEqual(result["directories"]["numbering"], "1480-1500")
        s = result["sensitivity"]
        self.assertTrue(s["min_gaps_identical"])
        # PCBM H carries weight in this fixture, so the partitions differ measurably.
        self.assertGreater(s["delta_all_frames"], 0.0)
        self.assertIn("version", result["environment"])
        self.assertTrue((out / "validation_report.md").is_file())
        hist = result["histories"]["crossing_B1__PCBM_net_per_pass"]
        self.assertEqual((hist["n_histories"], hist["n_gain"], hist["n_loss"]), (4, 2, 1))


if __name__ == "__main__":
    unittest.main()
