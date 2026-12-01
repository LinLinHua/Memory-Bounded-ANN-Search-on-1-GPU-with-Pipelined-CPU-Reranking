#!/usr/bin/env python3
"""Data-audit regression fixtures; no downloaded datasets required."""
from pathlib import Path
import struct
import tempfile
import unittest

from audit_data import check_vecs, validate_deep_manifest


def manifest():
    return {'files': [dict(file=name, rows=rows, dimensions=96,
                           bytes=8 + rows * 96 * 4, dtype='little-endian float32',
                           all_finite=True, sha256='a' * 64)
                      for name, rows in [('base.10M.fbin', 10000000),
                                         ('query.public.10K.fbin', 10000)]]}


class DataAuditTests(unittest.TestCase):
    def test_expected_manifest(self):
        self.assertEqual(len(validate_deep_manifest(manifest())), 2)

    def test_finite_certificate_and_schema_are_required(self):
        for field, value in [('all_finite', False), ('all_finite', None),
                             ('rows', 1000000000), ('dtype', 'float16'),
                             ('bytes', 42), ('sha256', 'invalid')]:
            bad = manifest()
            bad['files'][0][field] = value
            with self.assertRaises(ValueError, msg=field):
                validate_deep_manifest(bad)

    def test_missing_or_repeated_manifest_file_fails(self):
        for files in [manifest()['files'][:1], [manifest()['files'][0]] * 2]:
            with self.assertRaises(ValueError):
                validate_deep_manifest({'files': files})

    def test_vecs_structure_finite_values_and_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'fixture.fvecs'
            p.write_bytes(struct.pack('<iff', 2, 0.5, 1.5))
            self.assertEqual(check_vecs(p, 1, 2)['status'], 'passed')
            p.write_bytes(struct.pack('<iff', 2, 0.5, float('nan')))
            with self.assertRaises(ValueError):
                check_vecs(p, 1, 2)
            p.write_bytes(struct.pack('<iff', 3, 0.5, 1.5))
            with self.assertRaises(ValueError):
                check_vecs(p, 1, 2)
            p.write_bytes(struct.pack('<iii', 2, 0, 0))
            with self.assertRaises(ValueError):
                check_vecs(p, 1, 2, integer=True, max_id=3)
            p.write_bytes(struct.pack('<iii', 2, 0, 3))
            with self.assertRaises(ValueError):
                check_vecs(p, 1, 2, integer=True, max_id=3)


if __name__ == '__main__':
    unittest.main()
