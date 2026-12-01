#!/usr/bin/env python3
"""Small independent reference cases for the CPU traffic reconstruction."""
import unittest
import numpy as np
from audit_probe_traffic import reconstruct


class ProbeTraffic(unittest.TestCase):
    def setUp(self):
        self.centroids = np.array([[0.0], [10.0], [20.0], [30.0]])
        self.offsets = np.array([0, 1, 3, 6, 10])

    def test_uneven_lists_have_known_nonuniform_traffic(self):
        q = np.array([[0.0], [30.0], [30.0]])
        rows = reconstruct(self.centroids, self.offsets, q, [1, 2], 2)
        self.assertEqual(rows[0]['total_visited_vectors'], 1+4+4)
        self.assertAlmostEqual(rows[0]['visited_to_uniform_ratio'], 9/7.5)
        self.assertEqual(rows[1]['total_visited_vectors'], 3+7+7)
        self.assertAlmostEqual(rows[1]['visited_to_uniform_ratio'], 17/15)
        self.assertEqual(rows, reconstruct(self.centroids, self.offsets, q, [1, 2], 1))

    def test_boundary_tie_is_reported_and_cpu_tie_break_is_stable(self):
        row = reconstruct(self.centroids, self.offsets, np.array([[15.0]]), [1], 1)[0]
        self.assertEqual(row['total_visited_vectors'], 2)
        self.assertEqual(row['exact_boundary_tie_queries'], 1)
        self.assertEqual(row['small_boundary_gap_queries'], 1)

    def test_invalid_probe_or_nonfinite_query_is_rejected(self):
        for probes, q in [([4], [[0.0]]), ([1], [[float('nan')]])]:
            with self.assertRaises(ValueError):
                reconstruct(self.centroids, self.offsets, np.asarray(q), probes, 1)


if __name__ == '__main__':
    unittest.main()
