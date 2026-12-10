"""Post-NAMD audit package: convergence, band switching, fragment shifts, crossings.

Every fixture is synthetic and small.  The trajectory-B-like system has six
bands (976-981) and three fragments (PVSK, BCF, PCBM) on six ions, so that each
behaviour the audits must distinguish can be written down exactly.
"""

import bootstrap  # noqa: F401

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from character_fixtures import write_procar
from namd_analysis import dispatch
from namd_analysis.audit import (
    AuditEvent,
    AuditInputError,
    FragmentSeries,
    analyze_band_switching,
    analyze_crossing_window,
    analyze_crossing_windows,
    analyze_fragment_level_shifts,
    audit_oszicar_convergence,
    audit_outcar_convergence,
    audit_run,  # re-exported from the moved NAC audit
    load_fragment_series_from_character,
    load_fragment_series_from_frames,
    normalize_fragment_weights,
    parse_oszicar,
    resolve_events,
)
from namd_analysis.audit.common import discover_frame_dirs, load_events_file
from namd_analysis.character import AtomGroupMap
from namd_analysis.io.procar import read_procar_ion_totals

GROUPS = {"PVSK": ["1-2"], "BCF": ["3-4"], "PCBM": ["5-6"]}
BANDS = [976, 977, 978, 979, 980, 981]
#: Baseline energies and characters, loosely shaped like trajectory B.
BASE_E = {976: -1.00, 977: 0.50, 978: 0.80, 979: 0.92, 980: 1.05, 981: 1.40}
BASE_C = {
    976: (1.0, 0.0, 0.0),
    977: (0.0, 1.0, 0.0),
    978: (0.0, 0.05, 0.95),
    979: (0.0, 0.0, 1.0),
    980: (0.02, 0.0, 0.98),
    981: (1.0, 0.0, 0.0),
}


def atom_groups() -> AtomGroupMap:
    return AtomGroupMap(groups={name: _expand(spec) for name, spec in GROUPS.items()})


def _expand(spec):
    out = []
    for item in spec:
        lo, hi = (int(x) for x in item.split("-"))
        out.extend(range(lo, hi + 1))
    return out


def ion_totals(character, scale=0.9):
    """Six ions: two per fragment, the fragment weight split evenly, then scaled."""
    p, b, c = character
    return [scale * p / 2, scale * p / 2, scale * b / 2, scale * b / 2, scale * c / 2, scale * c / 2]


OSZICAR_CONVERGED = (
    "       N       E                     dE             d eps       ncg     rms          rms(c)\n"
    "DAV:   1    -0.123456789012E+04   -0.12346E+04   -0.40000E+03  1200   0.300E+02\n"
    "DAV:   2    -0.123500000000E+04   -0.43210E+00   -0.20000E+00  1300   0.100E+01\n"
    "RMM:   3    -0.123500010000E+04   -0.10000E-06   -0.30000E-07   900   0.100E-02    0.300E-03\n"
    "   1 F= -.12350001E+04 E0= -.12350001E+04  d E =-.123500E+04\n"
)


def oszicar_text(algorithm="RMM", iteration=3, d_e=-1.0e-7, md=False):
    lines = ["       N       E                     dE             d eps       ncg     rms\n"]
    for n in range(1, iteration + 1):
        de = -1.0 if n < iteration else d_e
        lines.append(f"{algorithm}: {n:3d}    -0.123500000000E+04   {de: .5E}   -0.1E-01   900   0.1E-01\n")
    if md:
        lines.append("   1 T=   300. E= -.12340000E+04 F= -.12350000E+04 E0= -.12350000E+04  EK= 0.1E+01\n")
    else:
        lines.append("   1 F= -.12350000E+04 E0= -.12350000E+04  d E =-.123500E+04\n")
    return "".join(lines)


def write_frame(root, label, energies=None, characters=None, oszicar=OSZICAR_CONVERGED,
                incar=None, width=4, scale=0.9):
    directory = Path(root) / f"{label:0{width}d}"
    directory.mkdir(parents=True, exist_ok=True)
    energies = {**BASE_E, **(energies or {})}
    characters = {**BASE_C, **(characters or {})}
    write_procar(
        directory / "PROCAR",
        {band: ion_totals(characters[band], scale) for band in BANDS},
        band_energies=energies,
    )
    if oszicar is not None:
        (directory / "OSZICAR").write_text(oszicar)
    if incar is not None:
        (directory / "INCAR").write_text(incar)
    return directory


def series_from(frames_energies, frames_characters=None, first_frame=1):
    """In-memory series: a list of per-frame energy overrides (and character overrides)."""
    n = len(frames_energies)
    frames_characters = frames_characters or [{}] * n
    energies = np.array([[{**BASE_E, **e}[b] for b in BANDS] for e in frames_energies])
    raw = np.array([[{**BASE_C, **c}[b] for b in BANDS] for c in frames_characters], dtype=float)
    return FragmentSeries.from_raw(
        frames=list(range(first_frame, first_frame + n)), bands=BANDS,
        group_names=["PVSK", "BCF", "PCBM"], energies=energies, raw_weights=raw,
        source={"kind": "synthetic"},
    )


class TmpDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


# --------------------------------------------------------------------------
# 1-4: OSZICAR convergence
# --------------------------------------------------------------------------


class OszicarConvergence(TmpDirCase):
    def test_pass_case(self):
        write_frame(self.root, 1, incar="NELM = 120\nEDIFF = 1E-6\n")
        audit = audit_oszicar_convergence(self.root)
        row = audit.rows[0]
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(row["final_algorithm"], "RMM")
        self.assertEqual(row["final_iteration"], 3)
        self.assertEqual(row["nelm"], 120)
        self.assertAlmostEqual(row["final_dE_abs"], 1.0e-7)
        self.assertEqual(row["ediff"], 1.0e-6)
        self.assertEqual(row["nelm_source"], "frame INCAR")
        self.assertIn("converged", row["reason"])

    def test_nelm_hit_fails_even_when_dE_is_small(self):
        write_frame(self.root, 1, oszicar=oszicar_text("DAV", 60, -1.0e-8))
        audit = audit_oszicar_convergence(self.root, nelm=60, ediff=1.0e-6)
        row = audit.rows[0]
        self.assertEqual(row["status"], "FAIL")
        self.assertIn("reached NELM=60", row["reason"])
        self.assertNotIn("exceeds EDIFF", row["reason"])

    def test_dE_above_ediff_fails(self):
        write_frame(self.root, 1, oszicar=oszicar_text("DAV", 40, 5.0e-6))
        audit = audit_oszicar_convergence(self.root, nelm=120, ediff=1.0e-6)
        row = audit.rows[0]
        self.assertEqual(row["status"], "FAIL")
        self.assertIn("exceeds EDIFF", row["reason"])
        self.assertNotIn("NELM", row["reason"])

    def test_missing_oszicar_fails_and_is_not_dropped(self):
        write_frame(self.root, 1)
        write_frame(self.root, 2, oszicar=None)
        (self.root / "0003").mkdir()
        (self.root / "0003" / "OSZICAR").write_text("")
        audit = audit_oszicar_convergence(self.root, nelm=120, ediff=1e-6)
        status = audit.status_of()
        self.assertEqual(status, {1: "PASS", 2: "FAIL", 3: "FAIL"})
        self.assertIn("missing", audit.rows[1]["reason"])
        self.assertIn("empty", audit.rows[2]["reason"])
        summary = audit.summary()
        self.assertEqual((summary["frames_audited"], summary["pass"], summary["fail"]), (3, 1, 2))
        self.assertEqual(summary["failed_frames"], [2, 3])

    def test_trajectory_b_frame_1574_regression_shape(self):
        # The one known B failure: final DAV iteration 120 = NELM, |dE| 1.9342e-6 > 1e-6.
        write_frame(self.root, 1573)
        write_frame(self.root, 1574, oszicar=oszicar_text("DAV", 120, -1.9342e-6))
        write_frame(self.root, 1575)
        (self.root / "INCAR").write_text("NELM = 120 ; EDIFF = 1E-06  # production\n")
        audit = audit_oszicar_convergence(self.root)
        summary = audit.summary()
        self.assertEqual(summary["failed_frames"], [1574])
        self.assertEqual((summary["pass"], summary["warn"], summary["fail"]), (2, 0, 1))
        bad = summary["flagged"][0]
        self.assertEqual((bad["final_algorithm"], bad["final_iteration"], bad["nelm"]), ("DAV", 120, 120))
        self.assertAlmostEqual(bad["final_dE_abs"], 1.9342e-6)
        self.assertEqual(bad["ediff"], 1.0e-6)
        self.assertIn("reached NELM=120", bad["reason"])
        self.assertIn("exceeds EDIFF", bad["reason"])
        self.assertEqual(audit.provenance.settings_sources["NELM"], ["root INCAR"])

    def test_settings_sources(self):
        write_frame(self.root, 1, incar="ISMEAR = 0\n")  # INCAR present, NELM/EDIFF absent
        write_frame(self.root, 2)
        audit = audit_oszicar_convergence(self.root)
        by = {row["frame"]: row for row in audit.rows}
        self.assertEqual(by[1]["nelm"], 60)
        self.assertTrue(by[1]["nelm_source"].startswith("VASP default"))
        self.assertEqual(by[2]["status"], "WARN")  # nothing says what NELM was
        self.assertEqual(by[2]["nelm_source"], "not found")

    def test_md_ionic_lines_close_cycles(self):
        text = oszicar_text("DAV", 60, -1.0, md=True) + oszicar_text("RMM", 5, -1e-8, md=True)
        path = self.root / "OSZICAR"
        path.write_text(text)
        record = parse_oszicar(path)
        self.assertEqual(record.n_scf_cycles, 2)
        self.assertEqual(record.cycle_iterations, [60, 5])
        self.assertEqual(record.final_iteration, 5)

    def test_frame_selection(self):
        for label in (1, 2, 3, 4):
            write_frame(self.root, label)
        audit = audit_oszicar_convergence(self.root, frame_min=2, frame_max=3, nelm=60, ediff=1e-4)
        self.assertEqual([r["frame"] for r in audit.rows], [2, 3])
        with self.assertRaises(AuditInputError):
            audit_oszicar_convergence(self.root, frames=[9])


class OutcarConvergence(TmpDirCase):
    OUTCAR = (
        "   NELM   =    120;   NELMIN=  2; NELMDL= -5     # of ELM steps\n"
        "   EDIFF  = 0.1E-05   stopping-criterion for ELM\n"
        "   EDIFFG = -.1E-01   stopping-criterion for IOM\n"
        "{iterations}"
        "  total energy-change (2. order) :{de}  (-0.1234567E-07)\n"
        "  free  energy   TOTEN  =     -1235.00001234 eV\n"
        " E-fermi :   1.2345     XC(G=0):  -1.0\n"
        "{footer}"
    )

    def write(self, label, n_iter, de, footer=True):
        its = "".join(
            f"----------------------------------------- Iteration    1({n:4d})  ------\n"
            for n in range(1, n_iter + 1)
        )
        text = self.OUTCAR.format(
            iterations=its, de=de,
            footer=" General timing and accounting informations for this job:\n" if footer else "",
        )
        d = self.root / f"{label:04d}"
        d.mkdir()
        (d / "OUTCAR").write_text(text)

    def test_iteration_counter_nelm_and_footer(self):
        self.write(1, 12, "0.1000000E-06")
        self.write(2, 120, "0.1000000E-06")
        self.write(3, 12, "0.1000000E-06", footer=False)
        audit = audit_outcar_convergence(self.root)
        status = audit.status_of()
        self.assertEqual(status, {1: "PASS", 2: "FAIL", 3: "FAIL"})
        row = audit.rows[0]
        self.assertEqual(row["iterations_last_ionic"], 12)
        self.assertEqual(row["nelm_source"], "OUTCAR")
        self.assertEqual(row["ediff"], 1.0e-6)  # EDIFFG not mistaken for EDIFF
        self.assertIn("reached NELM=120", audit.rows[1]["reason"])
        self.assertIn("footer", audit.rows[2]["reason"])


# --------------------------------------------------------------------------
# PROCAR energies and fragment-weight normalization (9)
# --------------------------------------------------------------------------


class SeriesLoading(TmpDirCase):
    def test_procar_reader_keeps_band_energies(self):
        write_frame(self.root, 1)
        projection = read_procar_ion_totals(self.root / "0001" / "PROCAR", bands=[978, 979])
        np.testing.assert_allclose(projection.energies, [0.80, 0.92])

    def test_weights_normalize_over_declared_groups(self):
        write_frame(self.root, 1, scale=0.9)
        write_frame(self.root, 2, scale=0.6)
        series = load_fragment_series_from_frames(self.root, atom_groups(), BANDS)
        np.testing.assert_allclose(series.weights.sum(axis=-1), 1.0, atol=1e-12)
        bi = series.band_index()[978]
        np.testing.assert_allclose(series.weights[0, bi], [0.0, 0.05, 0.95], atol=1e-6)
        # Normalization removes the PAW capture scale; the raw capture is kept.
        np.testing.assert_allclose(series.weights[0], series.weights[1], atol=1e-6)
        np.testing.assert_allclose(series.captured[1], 0.6, atol=1e-6)
        np.testing.assert_allclose(series.energies[0], [BASE_E[b] for b in BANDS])

    def test_normalize_refuses_zero_capture(self):
        np.testing.assert_allclose(normalize_fragment_weights([[2.0, 1.0, 1.0]]), [[0.5, 0.25, 0.25]])
        with self.assertRaises(AuditInputError):
            normalize_fragment_weights([[0.0, 0.0, 0.0]])
        with self.assertRaises(AuditInputError):
            FragmentSeries(frames=[1], bands=[1], group_names=["a", "b"],
                           energies=[[0.0]], weights=[[[0.7, 0.7]]])

    def test_frame_labels_are_directory_names_not_positions(self):
        write_frame(self.root, 0)
        write_frame(self.root, 7)
        dirs = discover_frame_dirs(self.root, required_file="PROCAR")
        self.assertEqual(list(dirs), [0, 7])
        series = load_fragment_series_from_frames(self.root, atom_groups(), BANDS, frames=[7])
        self.assertEqual(list(series.frames), [7])

    def test_character_csv_and_eigtxt_path_matches_procar_path(self):
        for label in (1, 2, 3):
            write_frame(self.root / "frames", label, energies={978: 0.8 + 0.01 * label})
        procar = load_fragment_series_from_frames(self.root / "frames", atom_groups(), BANDS)
        table = self.root / "projection_character.csv"
        with table.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frame", "band", "group", "normalized_weight"])
            for fi, frame in enumerate(procar.frames):
                for bi, band in enumerate(procar.bands):
                    for gi, group in enumerate(procar.group_names):
                        writer.writerow([frame, band, group, repr(float(procar.weights[fi, bi, gi]))])
        eig = self.root / "EIGTXT"
        np.savetxt(eig, procar.energies)
        reused = load_fragment_series_from_character(table, eig, bmin=976)
        np.testing.assert_allclose(reused.energies, procar.energies)
        np.testing.assert_allclose(reused.weights, procar.weights, atol=1e-12)

    def test_atom_groups_must_fit_structure(self):
        write_frame(self.root, 1)
        too_big = AtomGroupMap(groups={"A": [1, 2, 3], "B": [4, 5, 6, 7]})
        with self.assertRaises(AuditInputError):
            load_fragment_series_from_frames(self.root, too_big, BANDS)


# --------------------------------------------------------------------------
# 5-7: band switching and fragment shifts
# --------------------------------------------------------------------------


class BandSwitching(unittest.TestCase):
    def test_clean_fixed_band_swap_is_index_reordering(self):
        # A BCF state and a PCBM state cross between two frames: each keeps its
        # composition, and indices 978/979 trade them.
        before = ({978: 0.84, 979: 0.88}, {978: (0, 1, 0), 979: (0, 0, 1)})
        after = ({978: 0.85, 979: 0.87}, {978: (0, 0, 1), 979: (0, 1, 0)})
        series = series_from([before[0], after[0]], [before[1], after[1]])
        step = analyze_band_switching(series, frames=[2], radius=1).steps[0]
        self.assertEqual(step.classification, "index_reordering")
        self.assertFalse(step.permutation_is_identity)
        self.assertEqual({c["band"] for c in step.dominant_changes}, {978, 979})
        self.assertGreater(step.min_match_overlap, 0.99)
        row = step.as_row(BANDS)
        self.assertEqual(row["character_follows"], "978->979;979->978")

    def test_gradual_fixed_band_character_change_is_character_exchange(self):
        # 978 and 979 go from mostly-BCF/mostly-PCBM to nearly even mixtures:
        # the composition itself changes; no relabelling restores it.
        before = {978: (0.0, 0.9, 0.1), 979: (0.0, 0.1, 0.9)}
        after = {978: (0.0, 0.45, 0.55), 979: (0.0, 0.55, 0.45)}
        series = series_from([{}, {}], [before, after])
        step = analyze_band_switching(series, frames=[2], radius=1).steps[0]
        self.assertEqual(step.classification, "character_exchange")
        self.assertEqual({c["band"] for c in step.dominant_changes}, {978, 979})
        self.assertLess(step.min_match_overlap, 0.8)

    def test_marginal_dominance_flip_is_not_an_exchange(self):
        before = {978: (0.0, 0.51, 0.49)}
        after = {978: (0.0, 0.49, 0.51)}
        step = analyze_band_switching(series_from([{}, {}], [before, after]), frames=[2], radius=1).steps[0]
        self.assertEqual(step.classification, "smooth")
        self.assertIn("not counted", step.note)

    def test_collective_shift_keeps_identity(self):
        shifted = {b: BASE_E[b] + 0.15 for b in (978, 979, 980)}
        series = series_from([{}, shifted])
        step = analyze_band_switching(series, frames=[2], radius=1).steps[0]
        self.assertEqual(step.classification, "collective_shift")
        self.assertTrue(step.permutation_is_identity)
        self.assertEqual(step.bands_over_threshold, [978, 979, 980])

    def test_auto_detection_uses_only_consecutive_frames(self):
        series = series_from([{}, {}, {978: 1.5}], first_frame=10)
        gapped = series.subset(frames=[10, 12])
        result = analyze_band_switching(gapped, auto=True, radius=0, frames=[10])
        self.assertEqual(result.jumps, [])
        result = analyze_band_switching(series, auto=True, radius=0)
        self.assertEqual([(j["frame"], j["band"]) for j in result.jumps], [(12, 978)])


class FragmentShifts(unittest.TestCase):
    def test_rigid_multistate_shift_is_candidate_with_low_ratio(self):
        shifted = {b: BASE_E[b] + 0.15 for b in (978, 979, 980)}
        series = series_from([{}, shifted, shifted])
        result = analyze_fragment_level_shifts(series, ["PCBM"], reference_group="PVSK")
        step = next(s for s in result.step_rows if s["frame"] == 2)
        self.assertTrue(step["candidate_coherent_shift"])
        self.assertAlmostEqual(step["d_mean"], 0.15, places=9)
        self.assertAlmostEqual(step["rigidity_ratio"], 0.0, places=9)
        self.assertAlmostEqual(step["deformation"], 0.0, places=9)
        self.assertEqual(step["same_sign_fraction"], 1.0)
        self.assertEqual(step["shared_bands"], "978;979;980")
        # Weighted centroids: 978 is 5% BCF and 980 2% PVSK, so not exactly 0.15.
        self.assertAlmostEqual(step["d_relative_to_reference"], 0.15, delta=0.005)
        self.assertEqual([c["frame"] for c in result.candidates], [2])

    def test_nonrigid_deformation_is_not_a_candidate(self):
        # Same mean shift (+0.15) but the internal spacing is torn apart.
        deformed = {978: BASE_E[978] + 0.00, 979: BASE_E[979] + 0.10, 980: BASE_E[980] + 0.35}
        series = series_from([{}, deformed])
        step = analyze_fragment_level_shifts(series, ["PCBM"]).step_rows[0]
        self.assertAlmostEqual(step["d_mean"], 0.15, places=9)
        self.assertFalse(step["candidate_coherent_shift"])
        self.assertGreater(step["rigidity_ratio"], 0.40)
        self.assertGreater(step["deformation_ratio"], 1.0)
        self.assertIn("rigidity ratio", step["reason"])

    def test_membership_change_does_not_masquerade_as_shift(self):
        # 980 stops being PCBM-like; the shared set is 978/979, which did not move.
        series = series_from([{}, {980: 2.0}], [{}, {980: (1.0, 0.0, 0.0)}])
        step = analyze_fragment_level_shifts(series, ["PCBM"]).step_rows[0]
        self.assertTrue(step["membership_changed"])
        self.assertEqual(step["shared_bands"], "978;979")
        self.assertAlmostEqual(step["d_mean"], 0.0, places=12)
        self.assertFalse(step["candidate_coherent_shift"])

    def test_interpretation_does_not_claim_electrostatics(self):
        series = series_from([{}, {}])
        summary = analyze_fragment_level_shifts(series).summary()
        self.assertIn("LOCPOT", summary["interpretation"])
        self.assertIn("not a proof", summary["interpretation"])


class TrajectoryBRegression(unittest.TestCase):
    """Qualitative B result: coherent PCBM shifts give low rigidity ratios."""

    def test_coherent_pcbm_excursion_low_rigidity(self):
        rng = np.random.default_rng(7)
        frames = []
        for k in range(40):
            e = {b: BASE_E[b] + 0.005 * rng.standard_normal() for b in BANDS}
            if 20 <= k < 24:  # a four-frame PCBM excursion, internal spacing kept
                for b in (978, 979, 980):
                    e[b] += 0.18
            frames.append(e)
        series = series_from(frames, first_frame=1480)
        result = analyze_fragment_level_shifts(series, ["PCBM", "PVSK"], reference_group="PVSK")
        pcbm = [c for c in result.candidates if c["group"] == "PCBM"]
        self.assertEqual([c["frame"] for c in pcbm], [1500, 1504])
        self.assertTrue(all(c["rigidity_ratio"] < 0.1 for c in pcbm))
        self.assertEqual([c["d_mean"] > 0 for c in pcbm], [True, False])
        self.assertFalse([c for c in result.candidates if c["group"] == "PVSK"])
        # The band-switching view of the same step: collective motion, not relabelling.
        steps = analyze_band_switching(series, frames=[1500, 1504], radius=0).steps
        by_frame = {s.frame: s.classification for s in steps}
        self.assertEqual(by_frame, {1500: "collective_shift", 1504: "collective_shift"})


# --------------------------------------------------------------------------
# 8, 10: event windows
# --------------------------------------------------------------------------


def crossing_series():
    """Frames 1..40.  Event A (10..16): 978/979 exchange with a 20 meV minimum at 13.
    Event B (30..34): 979/980 come within 10 meV but keep their character."""
    energies, characters = [], []
    for f in range(1, 41):
        e, c = {}, {}
        if 10 <= f <= 16:
            x = (f - 13) / 3.0
            mid = 0.86
            half = np.sqrt((0.06 * x) ** 2 + 0.01 ** 2)
            e[978], e[979] = mid - half, mid + half
            # BCF weight of 978 sweeps 0.95 -> 0.05 through an even mixture at 13.
            a = 0.05 + 0.9 * 0.5 * (1.0 - np.tanh(3.0 * x))
            c[978] = (0.0, a, 1.0 - a)
            c[979] = (0.0, 1.0 - a, a)
        elif f > 16:
            c[978] = (0.0, 0.05, 0.95)
            c[979] = (0.0, 0.95, 0.05)
            e[978], e[979] = 0.80, 0.92
        else:
            c[978] = (0.0, 0.95, 0.05)
            c[979] = (0.0, 0.05, 0.95)
            e[978], e[979] = 0.80, 0.92
        if 30 <= f <= 34:
            e[980] = e.get(979, 0.92) + 0.01 + 0.004 * abs(f - 32)
        energies.append(e)
        characters.append(c)
    return series_from(energies, characters)


class EventWindows(TmpDirCase):
    def test_event_file_layouts_and_names(self):
        flat = self.root / "events.json"
        flat.write_text(json.dumps({
            "B1": [1488, 1492],
            "B2": {"frames": [1687, 1696], "bands": [978, 979, 980]},
            "_comment": "ignored",
        }))
        events = load_events_file(flat)
        self.assertEqual([(e.name, e.first, e.last) for e in events], [("B1", 1488, 1492), ("B2", 1687, 1696)])
        self.assertEqual(events[1].bands, (978, 979, 980))
        profile = self.root / "profile.json"
        profile.write_text(json.dumps({"episodes": {"crossing_B1": "1488:1492"},
                                       "control_episodes": {"closest_approach_C": "1628:1632"}}))
        roles = {e.name: e.role for e in load_events_file(profile)}
        self.assertEqual(roles, {"crossing_B1": "crossing", "closest_approach_C": "control"})
        with self.assertRaises(AuditInputError):
            resolve_events(["B1=1:5"], events_file=flat)  # duplicate name
        with self.assertRaises(AuditInputError):
            resolve_events(["B9=9:5"])  # reversed window

    def test_window_extraction_uses_only_window_frames(self):
        series = crossing_series()
        event = AuditEvent("A", 10, 16, bands=(978, 979))
        diagnosis = analyze_crossing_window(series, event, padding=2)
        frames_in_trace = sorted({row["frame"] for row in diagnosis.trace_rows})
        self.assertEqual(frames_in_trace, list(range(8, 19)))
        self.assertEqual(diagnosis.frames_available, list(range(10, 17)))
        in_window = {row["frame"] for row in diagnosis.trace_rows if row["in_window"]}
        self.assertEqual(in_window, set(range(10, 17)))
        pair = diagnosis.pairs[0]
        self.assertEqual(pair.min_gap_frame, 13)
        self.assertAlmostEqual(pair.min_gap, 0.02, places=6)
        self.assertTrue(pair.exchanged)
        self.assertTrue(pair.interior_minimum)
        self.assertEqual(pair.classification, "avoided_crossing_like")
        self.assertIn("consistent with an avoided crossing", pair.label)

    def test_small_gap_alone_is_not_an_avoided_crossing(self):
        series = crossing_series()
        pair = analyze_crossing_window(series, AuditEvent("B", 30, 34, bands=(979, 980))).pairs[0]
        self.assertLess(pair.min_gap, 0.05)
        self.assertFalse(pair.exchanged)
        self.assertEqual(pair.classification, "small_gap_without_exchange")

    def test_control_window_never_gets_a_crossing_label(self):
        series = crossing_series()
        pair = analyze_crossing_window(series, AuditEvent("C", 10, 16, (978, 979), role="control")).pairs[0]
        self.assertEqual(pair.classification, "control")

    def test_missing_frames_and_convergence_are_reported(self):
        series = crossing_series().subset(frames=[f for f in range(1, 41) if f != 12])
        status = {f: "PASS" for f in range(1, 41)}
        status[14] = "FAIL"
        d = analyze_crossing_window(series, AuditEvent("A", 10, 16, (978, 979)), convergence_status=status)
        self.assertEqual(d.frames_missing, [12])
        self.assertEqual(d.convergence["fail"], [14])
        self.assertFalse(d.convergence["all_pass"])

    def test_multiple_windows_are_never_averaged(self):
        series = crossing_series()
        events = [AuditEvent("A", 10, 16, (978, 979)), AuditEvent("B", 30, 34, (979, 980))]
        audit = analyze_crossing_windows(series, events)
        alone = [analyze_crossing_window(series, e) for e in events]
        for together, single in zip(audit.events, alone):
            self.assertEqual(together.pairs[0].min_gap, single.pairs[0].min_gap)
            self.assertEqual(together.pairs[0].min_gap_frame, single.pairs[0].min_gap_frame)
        # Perturbing B's frames cannot move A's numbers.
        perturbed = series_from(
            [{**{b: float(series.energies[i, j]) for j, b in enumerate(BANDS)},
              **({980: 5.0} if 30 <= series.frames[i] <= 34 else {})}
             for i in range(len(series.frames))],
            [{b: tuple(series.weights[i, j]) for j, b in enumerate(BANDS)} for i in range(len(series.frames))],
        )
        again = analyze_crossing_windows(perturbed, events)
        self.assertEqual(again.events[0].pairs[0].min_gap, audit.events[0].pairs[0].min_gap)
        summary = audit.summary()
        self.assertFalse(summary["pooled"])
        self.assertEqual(len(summary["events"]), 2)
        self.assertEqual(
            set(summary),
            {"events", "pooled", "not_pooled_note", "labels", "normalization_check_note", "language"},
        )


# --------------------------------------------------------------------------
# CLI and dispatch
# --------------------------------------------------------------------------


class AuditCli(TmpDirCase):
    def build_campaign(self):
        campaign = self.root / "campaign"
        series = crossing_series()
        for fi, frame in enumerate(series.frames):
            energies = {b: float(series.energies[fi, bi]) for bi, b in enumerate(BANDS)}
            characters = {b: tuple(series.weights[fi, bi]) for bi, b in enumerate(BANDS)}
            oszicar = oszicar_text("DAV", 120, -2e-6) if frame == 13 else OSZICAR_CONVERGED
            write_frame(campaign, int(frame), energies, characters, oszicar=oszicar)
        (campaign / "INCAR").write_text("NELM = 120\nEDIFF = 1E-6\n")
        groups = self.root / "atom_groups.json"
        groups.write_text(json.dumps({"groups": GROUPS, "complete_atoms": True}))
        return campaign, groups

    def test_convergence_command(self):
        campaign, _ = self.build_campaign()
        out = self.root / "conv"
        code = dispatch.main(["audit", "convergence", str(campaign), "--out", str(out)])
        self.assertEqual(code, 0)
        payload = json.loads((out / "oszicar_convergence_audit.json").read_text())
        self.assertEqual(payload["summary"]["failed_frames"], [13])
        prov = payload["provenance"]
        self.assertEqual(prov["settings_sources"]["NELM"], ["root INCAR"])
        self.assertIn("version", prov["environment"])
        self.assertIn("code", prov["environment"])
        self.assertEqual(dispatch.main(["audit", "convergence", str(campaign), "--out", str(out),
                                        "--strict", "--overwrite"]), 1)
        # Refuses to overwrite by default.
        self.assertEqual(dispatch.main(["audit", "convergence", str(campaign), "--out", str(out)]), 2)

    def test_crossings_command_with_plot(self):
        campaign, groups = self.build_campaign()
        out = self.root / "cross"
        code = dispatch.main([
            "audit", "crossings", str(campaign), "--atom-groups", str(groups),
            "--band-min", "976", "--band-max", "981",
            "--event", "A=10:16", "--event", "B=30:34",
            "--event-bands", "A=978,979", "--event-bands", "B=979,980",
            "--padding", "3", "--plot", "--out", str(out),
        ])
        self.assertEqual(code, 0)
        payload = json.loads((out / "crossings.json").read_text())
        events = {e["event"]["name"]: e for e in payload["summary"]["events"]}
        self.assertEqual(events["A"]["pairs"][0]["classification"], "avoided_crossing_like")
        self.assertEqual(events["A"]["convergence"]["fail"], [13])
        self.assertFalse(payload["summary"]["pooled"])
        self.assertEqual(payload["provenance"]["group_definition"]["source"], str(groups))
        self.assertEqual(payload["provenance"]["bands"], BANDS)
        self.assertTrue((out / "crossings.png").is_file())
        self.assertTrue((out / "crossings.pdf").is_file())
        with (out / "crossings.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([r["event"] for r in rows], ["A", "B"])

    def test_band_switching_and_fragment_shift_commands(self):
        campaign, groups = self.build_campaign()
        out = self.root / "bs"
        common = ["--atom-groups", str(groups), "--band-min", "976", "--band-max", "981", "--out", str(out)]
        self.assertEqual(dispatch.main(["audit", "band-switching", str(campaign), "--frames", "13",
                                        "--radius", "3", *common]), 0)
        with (out / "band_switching.csv").open() as handle:
            header = next(csv.reader(handle))
        self.assertEqual(header[:7], ["frame", "band", "energy", "pvsk", "bcf", "pcbm", "dominant"])
        self.assertEqual(dispatch.main(["audit", "fragment-shifts", str(campaign), "--groups", "PCBM",
                                        "--reference-group", "PVSK", "--plot", *common]), 0)
        self.assertTrue((out / "fragment_shifts.png").is_file())

    def test_bare_audit_directory_is_still_the_coupling_audit(self):
        self.assertTrue(callable(audit_run))
        with self.assertRaises(SystemExit):
            dispatch.main(["audit", "--help"])


if __name__ == "__main__":
    unittest.main()
