#!/usr/bin/env python3
"""Regression fixtures for numerical-zero and neighbor-boundary validation."""
import unittest

import numpy as np

from check_correctness import compare, distance_errors, validate_ids


class CorrectnessPolicyTests(unittest.TestCase):
    def test_duplicate_vectors_at_zero_are_legitimate_ties(self):
        base = np.array([[0.0], [0.0], [0.0]])
        result = compare(base, np.array([[0.0]]), np.array([[0, 1]]), np.array([[1, 2]]), 2)
        self.assertEqual(result[:3], (0, 1, 0))

    def test_distinct_near_zero_vector_is_not_a_zero_boundary_tie(self):
        base = np.array([[0.0], [0.0], [0.0001]])
        result = compare(base, np.array([[0.0]]), np.array([[0]]), np.array([[2]]), 1)
        self.assertEqual(result[:3], (0, 0, 1))

    def test_positive_distance_boundary_tie(self):
        base = np.array([[0.0], [1.0], [-1.0]])
        result = compare(base, np.array([[0.0]]), np.array([[0, 1]]), np.array([[0, 2]]), 2)
        self.assertEqual(result[:3], (0, 1, 0))

    def test_missing_interior_neighbor_cannot_hide_behind_same_boundary(self):
        base = np.array([[0.0], [1.0], [-1.0]])
        result = compare(base, np.array([[0.0]]), np.array([[0, 1]]), np.array([[1, 2]]), 2)
        self.assertEqual(result[:3], (0, 0, 1))

    def test_fp32_cancellation_at_zero_has_absolute_error_check(self):
        good, _, _ = distance_errors(np.array([5.96e-7, 2e-6]), np.array([0.0, 0.0]))
        self.assertEqual(good.tolist(), [True, False])

    def test_positive_distance_retains_relative_requirement(self):
        good, _, _ = distance_errors(np.array([10.0005, 10.002]), np.array([10.0, 10.0]))
        self.assertEqual(good.tolist(), [True, False])

    def test_nonfinite_and_invalid_ids_fail(self):
        good, _, _ = distance_errors(np.array([np.nan]), np.array([1.0]))
        self.assertFalse(good[0])
        for ids in [np.array([[-1]]), np.array([[3]]), np.array([[1, 1]])]:
            with self.assertRaises(ValueError):
                validate_ids(ids, 3, "fixture")


if __name__ == "__main__":
    unittest.main()
