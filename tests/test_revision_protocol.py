"""Synthetic checks of the included reference rules; no empirical study results."""

from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smat.revision_protocol import (
    ConfidenceObservation,
    TaskIdentity,
    largest_remainder_quotas,
    latest_valid_confidence,
    operational_y,
    select_acquisition_tasks,
    weighted_pav_confidence_map,
)


class ReferenceTests(unittest.TestCase):
    def test_largest_remainder_conserves_count_and_ties(self) -> None:
        self.assertEqual(
            largest_remainder_quotas({"b": 3, "a": 3, "c": 1}, 3), {"a": 1, "b": 1, "c": 1}
        )
        self.assertEqual(largest_remainder_quotas({"b": 1, "a": 1}, 1), {"a": 1, "b": 0})

    def test_acquisition_is_order_invariant_and_rejects_duplicate_ids(self) -> None:
        tasks = [TaskIdentity(str(i), "a" if i < 120 else "b") for i in range(200)]
        selected = select_acquisition_tasks("MATH-500", tasks)
        self.assertEqual(len(selected), 100)
        self.assertEqual(selected, select_acquisition_tasks("MATH-500", list(reversed(tasks))))
        with self.assertRaises(ValueError):
            select_acquisition_tasks("MATH-500", tasks[:-1] + [tasks[0]])

    def test_pav_pools_decreasing_supported_grades(self) -> None:
        fitted = weighted_pav_confidence_map([2, 2, 0, 2, 2], [2, 0, 0, 1, 2])
        self.assertEqual(fitted[:4], (Fraction(1, 2),) * 4)
        self.assertEqual(fitted[-1], Fraction(99, 100))

    def test_pav_rejects_absent_support(self) -> None:
        with self.assertRaises(ValueError):
            weighted_pav_confidence_map([0] * 5, [0] * 5)

    def test_filter_does_not_backfill_the_window(self) -> None:
        records = [
            ConfidenceObservation(5, 1),
            ConfidenceObservation(4, 0),
            ConfidenceObservation(None, 1),
        ]
        self.assertEqual(latest_valid_confidence(records, 2), (records[1],))
        self.assertEqual(operational_y(False, True), 0)

    def test_invalid_confidence_keeps_outcome_separate(self) -> None:
        self.assertEqual(latest_valid_confidence([ConfidenceObservation(True, 1)], 1), ())
        self.assertEqual(operational_y(True, True), 1)
        with self.assertRaises(ValueError):
            operational_y(2, 1)
