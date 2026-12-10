"""Capture gating and the raw-weight normalization check (issue #6).

All fixtures are synthetic.  The 977/978 numbers mirror the campaign A raw
check in ``examples/bcf_pcbm/FAPI_001_A/raw_weight_check.json``; the
low-capture sample mirrors the mean band-981 character of issue #4.
"""

import bootstrap  # noqa: F401

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from namd_analysis import capture as cap
from namd_analysis.audit import AuditEvent, FragmentSeries, analyze_crossing_window
from namd_analysis.character import (
    PROJECTION_TABLE_HEADER,
    SWAP_HEADER,
    ProjectionSeries,
    character_swap_rows,
    projection_table_rows,
)
from namd_analysis.crossings import (
    NO_CHARACTER_CHANGE,
    CharacterSeries,
    _capture_fields,
    detect_events,
    read_projection_character,
)

GROUPS = ["perovskite", "BCF", "PCBM"]


def normalized(raw):
    raw = np.asarray(raw, dtype=float)
    return raw / raw.sum(axis=-1, keepdims=True)


class NormalizationInvariance(unittest.TestCase):
    def test_normalization_cannot_change_dominance_or_ratios(self):
        raw = np.array([0.40, 0.03, 0.02])
        for scale in (1.0, 0.5, 0.2):
            w = normalized(raw * scale)
            self.assertEqual(int(np.argmax(w)), 0)
            self.assertAlmostEqual(w[1] / w[2], 1.5)


class LowCaptureMask(unittest.TestCase):
    def test_threshold_and_margin(self):
        captured = np.array([0.40, 0.47, 0.52, 0.55])
        only_floor = cap.low_capture_mask(captured, 0.5)
        np.testing.assert_array_equal(only_floor, [True, True, False, False])
        with_reference = cap.low_capture_mask(captured, 0.3, margin=0.05, reference=0.55)
        np.testing.assert_array_equal(with_reference, [True, True, False, False])
        no_margin = cap.low_capture_mask(captured, 0.3, margin=None, reference=0.55)
        np.testing.assert_array_equal(no_margin, [False, False, False, False])


class CharacterLabels(unittest.TestCase):
    def test_low_capture_mixing_is_undetermined_not_mixed(self):
        weights = np.array([
            [0.55, 0.25, 0.20],  # weak dominance, adequate capture -> mixed
            [0.55, 0.25, 0.20],  # weak dominance, low capture -> undetermined
            [0.782, 0.102, 0.116],  # band-981-like mean: dominant at any capture
        ])
        low = np.array([False, True, True])
        labels = cap.character_labels(weights, low, 0.6)
        self.assertEqual(list(labels), [cap.MIXED, cap.UNDETERMINED, cap.DOMINANT])


class NormalizationCheck(unittest.TestCase):
    def test_campaign_a_977_exchange_is_raw_confirmed(self):
        # Band 977 over frames 1315-1335: BCF 0.524 -> 0.008, PCBM 0.0 -> 0.498,
        # captured 0.527 -> 0.506 (relative range under 5%).
        before = np.array([0.003, 0.524, 0.000])
        after = np.array([0.000, 0.008, 0.498])
        check = cap.normalization_check(
            normalized(before), normalized(after), before.sum(), after.sum(), False, False
        )
        self.assertEqual(check["status"], cap.RAW_CONFIRMED)
        self.assertLess(check["denominator_share"], 0.1)
        self.assertLess(check["capture_relative_change"], 0.05)

    def test_share_moved_only_by_the_denominator_is_suspect(self):
        # Perovskite raw weight is unchanged; the other groups' weight left the
        # spheres, so the perovskite share rises from 0.6 to 1.0 by division.
        before = np.array([0.30, 0.10, 0.10])
        after = np.array([0.30, 0.00, 0.00]) + 1.0e-9
        check = cap.normalization_check(
            normalized(before), normalized(after), before.sum(), after.sum(), False, False
        )
        self.assertEqual(GROUPS[check["group_index"]], "perovskite")
        self.assertEqual(check["status"], cap.SUSPECT)
        self.assertGreater(check["denominator_share"], 0.9)

    def test_raw_change_at_low_capture_is_flagged(self):
        before = np.array([0.40, 0.04, 0.00])
        after = np.array([0.10, 0.04, 0.30])
        check = cap.normalization_check(
            normalized(before), normalized(after), before.sum(), after.sum(), True, False
        )
        self.assertEqual(check["status"], cap.LOW_CAPTURE)

    def test_split_is_exact(self):
        before = np.array([0.31, 0.12, 0.05])
        after = np.array([0.22, 0.09, 0.21])
        cb, ca = before.sum(), after.sum()
        raw_term = (after - before) / ca
        denominator_term = before * (1.0 / ca - 1.0 / cb)
        np.testing.assert_allclose(raw_term + denominator_term, after / ca - before / cb)

    def test_worst_status(self):
        self.assertEqual(cap.worst_status(cap.RAW_CONFIRMED, cap.SUSPECT), cap.SUSPECT)
        self.assertEqual(cap.worst_status(cap.RAW_CONFIRMED, cap.LOW_CAPTURE), cap.LOW_CAPTURE)
        self.assertEqual(cap.worst_status(None, cap.RAW_CONFIRMED), cap.RAW_CONFIRMED)
        self.assertEqual(cap.worst_status(None), cap.NOT_EVALUATED)


def projection_series(raw, threshold=0.5):
    """``raw`` is (nframe, nband, ngroup) PAW-sphere weight."""
    raw = np.asarray(raw, dtype=float)
    captured = raw.sum(axis=-1)
    nframes = raw.shape[0]
    return ProjectionSeries(
        frames=np.arange(1, nframes + 1),
        bands=np.array([977, 981]),
        group_names=list(GROUPS),
        weights=raw / captured[..., None],
        captured_projection=captured,
        total_projection=captured.copy(),
        source_paths=[Path(f"PROCAR.{i}") for i in range(1, nframes + 1)],
        quality_threshold=threshold,
    )


def two_band_raw():
    # Band 977 exchanges BCF -> PCBM between frames 2 and 3 with steady capture.
    # Band 981 is perovskite-dominated with low capture, weakly mixed at frame 2.
    return [
        [[0.003, 0.524, 0.0], [0.348, 0.045, 0.052]],
        [[0.003, 0.520, 0.0], [0.240, 0.110, 0.090]],
        [[0.000, 0.008, 0.498], [0.350, 0.045, 0.050]],
    ]


class ProjectionSeriesGating(unittest.TestCase):
    def test_dominance_summary_separates_mixed_from_undetermined(self):
        projection = projection_series(two_band_raw())
        dominance = projection.dominance_summary(0.6)
        band_981 = next(b for b in dominance["per_band"] if b["band"] == 981)
        self.assertEqual(band_981["mixed_samples"], 0)
        self.assertEqual(band_981["undetermined_samples"], 1)
        self.assertEqual(band_981["low_capture_samples"], 3)
        self.assertIn("definition", dominance["capture_rule"])

    def test_swap_rows_carry_the_check(self):
        projection = projection_series(two_band_raw())
        rows, summary = character_swap_rows(projection, 0.6)
        self.assertEqual(len(rows), 1)
        row = dict(zip(SWAP_HEADER, rows[0]))
        self.assertEqual(row["band"], 977)
        self.assertEqual(row["normalization_check"], cap.RAW_CONFIRMED)
        self.assertEqual(summary["swaps_by_normalization_check"][cap.RAW_CONFIRMED], 1)
        self.assertEqual(summary["undetermined_frame_band_samples"], 1)
        self.assertEqual(summary["mixed_frame_band_samples"], 0)

    def test_quality_summary_reports_raw_beside_normalized(self):
        projection = projection_series(two_band_raw())
        quality = projection.quality_summary()
        band_981 = next(b for b in quality["per_band"] if b["band"] == 981)
        self.assertGreater(
            band_981["mean_normalized_weight"]["BCF"], band_981["mean_raw_weight"]["BCF"]
        )
        self.assertEqual(quality["low_capture_samples"], 3)

    def test_table_rows_match_header_and_carry_raw_weight(self):
        projection = projection_series(two_band_raw())
        rows = list(projection_table_rows(projection))
        self.assertTrue(all(len(r) == len(PROJECTION_TABLE_HEADER) for r in rows))
        record = dict(zip(PROJECTION_TABLE_HEADER, rows[0]))
        self.assertAlmostEqual(
            record["raw_weight"], record["normalized_weight"] * record["captured_projection"]
        )


class CrossingEventsCheck(unittest.TestCase):
    def character(self, with_captured=True):
        raw = np.asarray(two_band_raw(), dtype=float)
        captured = raw.sum(axis=-1)
        return CharacterSeries(
            frames=np.array([1, 2, 3]),
            bands=np.array([977, 981]),
            groups=list(GROUPS),
            weights=raw / captured[..., None],
            captured=captured if with_captured else None,
        )

    def test_events_carry_normalization_check(self):
        events = detect_events(self.character(), None, [(977, 981)])
        by_frame = {e.frame: e for e in events}
        # Frame 3: 977 exchanged with steady capture, but 981 sits at low capture.
        self.assertEqual(by_frame[3].normalization_check, cap.LOW_CAPTURE)
        self.assertIsNotNone(by_frame[3].denominator_share_i)
        self.assertLess(by_frame[3].min_captured, 0.5)

    def test_without_captured_weight_the_check_is_not_evaluated(self):
        events = detect_events(self.character(with_captured=False), None, [(977, 981)])
        self.assertTrue(events)
        self.assertTrue(all(e.normalization_check == cap.NOT_EVALUATED for e in events))

    def test_event_without_character_change_is_not_checked(self):
        # A gap- or NAC-only event: neither band changed character.
        character = self.character()
        fields = _capture_fields(character, character.capture_mask(), 0, 1, (0, 1), False)
        self.assertEqual(fields, {"normalization_check": NO_CHARACTER_CHANGE})

    def test_reader_takes_the_low_capture_column(self):
        projection = projection_series(two_band_raw())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "projection_character.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(PROJECTION_TABLE_HEADER)
                writer.writerows(projection_table_rows(projection))
            character = read_projection_character(path)
        np.testing.assert_array_equal(character.low_capture, projection.low_capture())
        self.assertIn("character run", character.capture_rule()["definition"])


class AuditWindowCheck(unittest.TestCase):
    def test_window_check_on_named_event(self):
        raw = np.asarray(two_band_raw(), dtype=float)
        series = FragmentSeries.from_raw(
            [1, 2, 3], [977, 981], GROUPS, np.array([[0.5, 1.4], [0.6, 1.4], [0.7, 1.4]]), raw
        )
        diagnosis = analyze_crossing_window(series, AuditEvent("X", 1, 3, (977, 981)))
        pair = diagnosis.pairs[0]
        self.assertEqual(pair.normalization_check, cap.LOW_CAPTURE)
        self.assertLess(pair.capture_relative_range_a, 0.05)
        self.assertIn("normalization_check", pair.as_row())


if __name__ == "__main__":
    unittest.main()
