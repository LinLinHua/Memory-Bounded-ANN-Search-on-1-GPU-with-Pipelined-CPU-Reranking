#!/usr/bin/env python3
"""Regression checks for the measurement-boundary bugs found in the HS audit."""
import csv
from pathlib import Path
import tempfile
import unittest

from budget_fit import analyze, load
from bandwidth_model import model_rows


class MeasurementBoundaries(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.final = self.root / "audit_final" / "compare_deep10m"
        self.final.mkdir(parents=True)
        self.row = dict(bits=4, topc="fused", nq=10000, batch=128, nprobe=64, C=100,
                        qps=50000, scan_ms=200, recall10_rerank=0.98, gpu_peak_mb=518,
                        index_mb=100, work_mb=1, cpu_rerank_ms=10, scan_kernel_ms=180)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, path, row):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)

    def test_curated_inputs_exclude_faster_legacy_rows(self):
        self.write(self.final / "ours_b128.csv", self.row)
        legacy = {**self.row, "qps": 1000000, "scan_ms": 10, "gpu_peak_mb": 1}
        self.write(self.root / "fix_deep10m_fused.csv", legacy)
        rows = load(self.root, "deep10m")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["qps"], 50000)
        # 1/8 budget is 457.8 MiB: codes/allocation sum fits, sampled peak does not.
        filtered = [r for r in analyze(rows, "deep10m") if r["budget"] == "1/8"
                    and r["library"] == "ours"]
        self.assertTrue(all(r["status"] == "no_feasible_tested_configuration" for r in filtered))

    def test_missing_memory_cannot_become_zero_memory(self):
        bad = self.row.copy()
        del bad["gpu_peak_mb"]
        self.write(self.final / "ours_b128.csv", bad)
        with self.assertRaisesRegex(ValueError, "gpu_peak_mb"):
            load(self.root, "deep10m")

    def test_absent_audited_final_cannot_fall_back_to_old_comparison(self):
        self.final.rmdir()
        self.final.parent.rmdir()
        legacy = self.root / "compare_deep10m"
        legacy.mkdir()
        self.write(legacy / "ours_b128.csv", self.row)
        with self.assertRaisesRegex(ValueError, "no curated comparison directory"):
            load(self.root, "deep10m")
        with self.assertWarnsRegex(UserWarning, "legacy comparison"):
            rows = load(self.root, "deep10m", comparison_dir=legacy)
        self.assertEqual(rows[0]["input_scope"], "explicit_legacy_comparison_directory")

    def test_device_only_or_rerank_timing_cannot_enter_comparison(self):
        for change in ({"transfer": 0}, {"rerank_timed": 1}):
            self.write(self.final / "ours_b128.csv", {**self.row, **change})
            with self.assertRaises(ValueError):
                load(self.root, "deep10m")

    def test_batch_zero_and_query_count_mean_same_all_query_batch(self):
        row = {**self.row, "algo": "gpu_ivf_sq4", "batch": 0, "search_ms": 200}
        self.write(self.final / "faiss_b0.csv", row)
        self.write(self.final / "ours_b10000.csv", {**self.row, "batch": 10000})
        rows = load(self.root, "deep10m", "all")
        self.assertEqual({r["batch"] for r in rows}, {10000})
        self.assertEqual(len(rows), 2)

    def test_component_sum_and_overlap_are_estimates_with_correct_units(self):
        self.write(self.final / "ours_b128.csv", self.row)
        row = model_rows(load(self.root, "deep10m"), "deep10m", 500, 20)[0]
        self.assertAlmostEqual(row["component_sum_qps_estimate"], 10000/0.210)
        self.assertAlmostEqual(row["ideal_overlap_qps_estimate"], 50000)
        self.assertAlmostEqual(row["ideal_overlap_speedup_bound"], 1.05)
        self.assertFalse(row["end_to_end_measured"])
        self.assertLessEqual(row["ideal_overlap_speedup_bound"], 2)


if __name__ == "__main__":
    unittest.main()
