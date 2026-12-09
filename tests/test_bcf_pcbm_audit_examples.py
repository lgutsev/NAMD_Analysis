"""The BCF/PCBM example wrappers still run, and the study-specific pieces stay there.

The wrappers are run in a temporary campaign built from the synthetic fixtures
of ``test_post_namd_audit``; the legacy partition helper is checked against the
registered ``bcf_pcbm`` preset.
"""

import bootstrap  # noqa: F401

import contextlib
import io
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

import test_post_namd_audit as fx
from namd_analysis.audit import FragmentSeries, load_fragment_series_from_manifest
from namd_analysis.character import AtomGroupMap, _expand_atom_spec
from namd_analysis.presets import PRESETS

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "bcf_pcbm"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

import bcf_pcbm_audit_config as config  # noqa: E402


@contextlib.contextmanager
def working_directory(path):
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def quiet(func, *args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = func(*args)
    return code, out.getvalue(), err.getvalue()


class LegacyPartition(unittest.TestCase):
    #: Species order read off the validated A/B partition ranges (446 ions).
    #: This is an inference from atom_groups.json, recorded as such.
    SPECIES = ["B"] * 1 + ["C"] * 117 + ["F"] * 15 + ["H"] * 149 + ["I"] * 81 + ["N"] * 54 + ["O"] * 2 + ["Pb"] * 27

    def test_legacy_rule_differs_from_validated_partition_only_at_pcbm_hydrogens(self):
        legacy = config.legacy_carbon_rule_groups(self.SPECIES)
        validated = AtomGroupMap(groups={
            name: _expand_atom_spec(spec) for name, spec in PRESETS["bcf_pcbm"]["A"].atom_groups.items()
        })
        diff = config.compare_partitions(legacy, validated)
        self.assertEqual(diff, {"perovskite -> PCBM": list(range(269, 283))})
        self.assertEqual({k: len(v) for k, v in legacy.groups.items()}, {"PVSK": 338, "BCF": 34, "PCBM": 74})

    def test_library_has_no_hardcoded_fragment_rule(self):
        package = Path(__file__).resolve().parents[1] / "src" / "namd_analysis" / "audit"
        text = "".join(p.read_text() for p in package.glob("*.py"))
        for needle in ("[:27]", "27:45", "PCBM\"]", "\"PVSK\""):
            self.assertNotIn(needle, text)

    def test_b_events_file_matches_production_profile(self):
        profile = json.loads((EXAMPLES / "production_profile.json").read_text())
        episodes = profile["configurations"]["B"]["episodes"]
        events = {f"crossing_{e.name}": f"{e.first}:{e.last}" for e in config.b_events()}
        self.assertEqual(events, episodes)


class CacheAndManifest(fx.TmpDirCase):
    def test_series_npz_round_trip(self):
        series = fx.crossing_series()
        path = series.save_npz(self.root / "s.npz")
        again = FragmentSeries.load_npz(path)
        np.testing.assert_array_equal(again.frames, series.frames)
        np.testing.assert_allclose(again.weights, series.weights)
        self.assertEqual(again.group_names, series.group_names)

    def test_projection_manifest_input(self):
        for label in (1, 2, 3):
            fx.write_frame(self.root / "frames", label)
        manifest = self.root / "projection_manifest.json"
        manifest.write_text(json.dumps({"procar_pattern": "frames/{frame:04d}/PROCAR",
                                        "first_frame": 1, "last_frame": 3}))
        series = load_fragment_series_from_manifest(manifest, fx.atom_groups(), fx.BANDS, frames=[2, 3])
        self.assertEqual(list(series.frames), [2, 3])
        self.assertEqual(series.source["kind"], "projection_manifest")

    def test_cli_cache_is_refused_when_partition_differs(self):
        from namd_analysis import dispatch

        campaign = self.root / "c"
        for label in (1, 2, 3):
            fx.write_frame(campaign, label)
        groups = self.root / "g.json"
        groups.write_text(json.dumps({"groups": fx.GROUPS}))
        other = self.root / "g2.json"
        other.write_text(json.dumps({"groups": {"PVSK": ["1-3"], "BCF": [4], "PCBM": ["5-6"]}}))
        cache = self.root / "series.npz"
        base = ["audit", "fragment-shifts", str(campaign), "--band-min", "976", "--band-max", "981",
                "--cache", str(cache), "--out", str(self.root / "o"), "--overwrite"]
        self.assertEqual(quiet(dispatch.main, [*base, "--atom-groups", str(groups)])[0], 0)
        self.assertTrue(cache.is_file())
        code, _, err = quiet(dispatch.main, [*base, "--atom-groups", str(other)])
        self.assertEqual(code, 2)
        self.assertIn("atom-group definition", err)


class Wrappers(fx.TmpDirCase):
    def setUp(self):
        super().setUp()
        series = fx.crossing_series()
        for fi, frame in enumerate(series.frames):
            energies = {b: float(series.energies[fi, bi]) for bi, b in enumerate(fx.BANDS)}
            characters = {b: tuple(series.weights[fi, bi]) for bi, b in enumerate(fx.BANDS)}
            fx.write_frame(self.root, int(frame) + 1477, energies, characters)
        (self.root / "INCAR").write_text("NELM = 120\nEDIFF = 1E-6\n")
        (self.root / "atom_groups.json").write_text(json.dumps({"groups": fx.GROUPS}))
        (self.root / "ev.json").write_text(json.dumps({"B1": {"frames": [1487, 1493], "bands": [978, 979]}}))

    def run_script(self, name, *args):
        module = __import__(name)
        with working_directory(self.root):
            return quiet(module.main, list(args))

    def test_convergence_wrappers_keep_their_filenames(self):
        code, out, _ = self.run_script("audit_oszicar_convergence", "--frame-min", "1480", "--frame-max", "1490")
        self.assertEqual(code, 0)
        self.assertIn("Frames audited: 11", out)
        for name in ("oszicar_convergence_audit.csv", "oszicar_convergence_summary.txt",
                     "oszicar_convergence_audit.json"):
            self.assertTrue((self.root / name).is_file(), name)
        code, _, _ = self.run_script("audit_vasp_convergence", "--frame-min", "1480", "--frame-max", "1481")
        self.assertEqual(code, 0)
        self.assertTrue((self.root / "vasp_convergence_summary.txt").is_file())

    def test_band_switching_wrapper(self):
        code, out, _ = self.run_script("check_band_switching", "--frames", "1490", "--radius", "1",
                                       "--atom-groups", "atom_groups.json")
        self.assertEqual(code, 0)
        self.assertIn("Center frame 1490", out)
        self.assertTrue((self.root / "band_switching_diagnostic_steps.csv").is_file())

    def test_fragment_shift_wrapper(self):
        code, out, _ = self.run_script("check_fragment_level_shifts", "--atom-groups", "atom_groups.json",
                                       "--no-outcar-scalars")
        self.assertEqual(code, 0)
        self.assertIn("LOCPOT", out)
        for name in ("fragment_level_shifts.csv", "fragment_level_shift_events.csv", "fragment_level_shifts.png"):
            self.assertTrue((self.root / name).is_file(), name)

    def test_clean_plotter_frame_axis_check_and_outputs(self):
        code, out, err = self.run_script("plot_B_avoided_crossings_clean", "--atom-groups", "atom_groups.json",
                                         "--events-file", "ev.json", "--padding", "4")
        self.assertEqual(code, 0)
        self.assertIn("row - label", err)  # directories start at 1478, not 0000
        summary = (self.root / "B_avoided_crossings_clean_summary.txt").read_text()
        self.assertIn("consistent with an avoided crossing", summary)
        self.assertIn("SCF: 7/7 PASS", summary)
        for name in ("B_avoided_crossings_clean.png", "B_avoided_crossings_clean.pdf",
                     "B_avoided_crossings_clean.json"):
            self.assertTrue((self.root / name).is_file(), name)

    def test_clean_plotter_legacy_row_index(self):
        # Rows 10..16 of the sorted directory list are frames 1488..1494.
        (self.root / "rows.json").write_text(json.dumps({"B1": {"frames": [10, 16], "bands": [978, 979]}}))
        code, _, _ = self.run_script("plot_B_avoided_crossings_clean", "--atom-groups", "atom_groups.json",
                                     "--events-file", "rows.json", "--legacy-row-index", "--padding", "2")
        self.assertEqual(code, 0)
        payload = json.loads((self.root / "B_avoided_crossings_clean.json").read_text())
        event = payload["summary"]["events"][0]["event"]
        self.assertEqual((event["first"], event["last"]), (1488, 1494))
        self.assertEqual(payload["provenance"]["frame_axis"], "row positions (legacy)")

    def test_deprecated_plotter_forwards(self):
        code, _, err = self.run_script("plot_B_avoided_crossings", "--atom-groups", "atom_groups.json",
                                       "--padding", "3")
        self.assertEqual(code, 0)
        self.assertIn("deprecated", err)
        self.assertTrue((self.root / "B_avoided_crossings_zoom.png").is_file())


if __name__ == "__main__":
    unittest.main()
