#!/usr/bin/env python3
"""Read-only data audit: compare DEEP digests to the existing manifest and
validate SIFT row headers, finite FP32 values, and ground-truth IDs.
Run on a CPU compute node; does not download or rewrite data/manifests.
"""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import struct
import sys


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_vecs(path, rows, dims, integer=False, max_id=None):
    size = rows * (dims + 1) * 4
    if path.stat().st_size != size:
        raise ValueError(f'{path}: size mismatch')
    h = hashlib.sha256()
    with path.open('rb') as f:
        for start in range(0, rows, 4096):
            count = min(4096, rows - start)
            chunk = f.read(count * (dims + 1) * 4)
            h.update(chunk)
            values = array.array('i' if integer else 'f')
            values.frombytes(chunk)
            if sys.byteorder != 'little':
                values.byteswap()
            for row in range(count):
                off = row * (dims + 1)
                if struct.unpack_from('<i', chunk, off * 4)[0] != dims:
                    raise ValueError(f'{path}: invalid dimension at row {start + row}')
                v = values[off + 1:off + dims + 1]
                if integer:
                    if not all(0 <= x < max_id for x in v) or len(set(v)) != dims:
                        raise ValueError(f'{path}: invalid/duplicate IDs at row {start + row}')
                elif not all(map(math.isfinite, v)):
                    raise ValueError(f'{path}: nonfinite vector at row {start + row}')
    return dict(file=str(path), rows=rows, dimensions=dims, bytes=size,
                sha256=h.hexdigest(), status='passed')



DEEP_FILES = {
    'base.10M.fbin': (10000000, 96),
    'query.public.10K.fbin': (10000, 96),
}


def validate_deep_manifest(manifest):
    """A matching digest inherits a finite check only from a valid finite record."""
    items = manifest.get('files', [])
    names = [item.get('file') for item in items]
    if len(items) != len(DEEP_FILES) or set(names) != set(DEEP_FILES):
        raise ValueError('DEEP manifest must contain exactly the 10M base and public 10K query files')
    for item in items:
        rows, dims = DEEP_FILES[item['file']]
        if ((item.get('rows'), item.get('dimensions')) != (rows, dims)
                or item.get('bytes') != 8 + rows * dims * 4
                or item.get('dtype') != 'little-endian float32'):
            raise ValueError(f"{item['file']}: manifest does not describe the expected DEEP payload")
        if item.get('all_finite') is not True:
            raise ValueError(f"{item['file']}: manifest does not certify an earlier finite-value check")
        sha = item.get('sha256', '')
        if len(sha) != 64 or any(ch not in '0123456789abcdef' for ch in sha):
            raise ValueError(f"{item['file']}: manifest SHA-256 is malformed")
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--json', type=Path, required=True)
    a = p.parse_args()
    manifest_path = a.data / 'deep10m/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    out = dict(manifest_sha256=digest(manifest_path), files=[],
               scope='Local integrity/structure; source authenticity is not independently reverified.')
    for item in validate_deep_manifest(manifest):
        path = a.data / 'deep10m' / item['file']
        with path.open('rb') as f:
            shape = struct.unpack('<ii', f.read(8))
        if shape != (item['rows'], item['dimensions']) or path.stat().st_size != item['bytes']:
            raise ValueError(f'{path}: header/size mismatch')
        sha = digest(path)
        if sha != item['sha256']:
            raise ValueError(f'{path}: differs from preserved manifest SHA-256')
        # The identical digest establishes identity to the already finite-checked file.
        out['files'].append(dict(file=str(path), rows=shape[0], dimensions=shape[1],
                                 bytes=path.stat().st_size, sha256=sha,
                                 status='passed: identical to original finite-checked manifest'))
    for name, rows, dims, integer, limit in [
        ('sift_base.fvecs', 1000000, 128, False, None),
        ('sift_query.fvecs', 10000, 128, False, None),
        ('sift_groundtruth.ivecs', 10000, 100, True, 1000000),
    ]:
        out['files'].append(check_vecs(a.data / 'sift' / name, rows, dims, integer, limit))
    out['files'].append(check_vecs(a.data / 'deep10m/deep10m_groundtruth.ivecs',
                                   10000, 100, True, 10000000))
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))
    print('DATA AUDIT: ALL PASSED')


if __name__ == '__main__':
    main()
