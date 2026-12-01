#!/usr/bin/env python3
"""Fault-injection checks for publication of the complete 216-row audit grid."""
import contextlib
import hashlib
import os
import csv
import io
import json
import shutil
from pathlib import Path
import tempfile
import unittest

from curate_hs_audit import BASELINE_SOURCES, curate

NP = ('16', '32', '64', '128')
COUNTS = ('100', '1000')
FAISS = ('gpu_ivf_sq8', 'gpu_ivf_sq4', 'gpu_ivf_pq', 'gpu_ivf_pq_d4',
         'gpu_ivf_pq_d8', 'gpu_ivf_flat')
CUVS = ('ivf_pq', 'ivf_pq_d4', 'ivf_pq_d8', 'ivf_flat')


def row(ds, n, c, algo='', bits='', topc=''):
    return dict(nq='10000', batch='128', nlist='1024' if ds == 'sift' else '4096',
                nprobe=n, C=c, algo=algo, bits=bits, topc=topc,
                scan_ms='1000', search_ms='1000', qps='10000',
                recall10_rerank='0.98', recall10_no_rerank='0.8', cand_recall='0.99',
                gpu_peak_mb='100', gpu_index_mb='90', index_mb='80', work_mb='10',
                check_queries='200', max_rel_err='1e-6', scan_mismatch='0', rerank_mismatch='0',
                cpu_rerank_ms='5', coarse_ms='10', scan_kernel_ms='980', select_ms='10',
                transfer='1', timing_version='host_to_host_v2', memory_version='context_cublas_v2',
                rerank_timed='0', warmup='0')


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=list(data[0]))
        out.writeheader(); out.writerows(data)


def fixture(root):
    main, isolated = root/'main', root/'isolated'
    main.mkdir(); isolated.mkdir()
    provenance = 'NVIDIA A40, test-uuid, test-driver, 46068 MiB\n' + ''.join('a'*64 + '  ' + name + '\n' for name in
                         BASELINE_SOURCES + ('src/bench_scan.cu', 'scripts/audit_benchmarks_a40.sbatch'))
    (main/'provenance.txt').write_text(provenance)
    (isolated/'provenance_cuvs_123.txt').write_text('isolate_configs=1\n' + provenance)
    for ds in ('sift', 'deep10m'):
        write(main/f'compare_{ds}/ours_b128.csv',
              [row(ds,n,c,bits=b,topc=t) for b in ('8','4','1')
               for t in (('fused','select') if b=='1' else ('fused',)) for n in NP for c in COUNTS])
        write(main/f'compare_{ds}/faiss_b128.csv',
              [row(ds,n,'100',algo=algo) for algo in FAISS for n in NP])
        write(isolated/f'compare_{ds}/faiss_pq_C1000_b128.csv',
              [row(ds,n,'1000',algo=algo) for algo in FAISS[2:5] for n in NP])
        for algo in CUVS:
            for n in NP:
                for c in COUNTS:
                    write(isolated/f'compare_{ds}/cuvs_{algo}_np{n}_C{c}_b128.csv',
                          [row(ds,n,c,algo=algo)])
        for n in NP:
            for c in COUNTS:
                write(isolated/f'compare_{ds}/rabitq_np{n}_C{c}_b128.csv',
                      [row(ds,n,c,algo='ivf_rabitq_b1')])
    return main, isolated, root/'published'



def dataset_fixture(root):
    main, strict, output = fixture(root)
    runs = {}
    for ds, uuid, job in [('sift', 'gpu-sift', '1001'), ('deep10m', 'gpu-deep', '1002')]:
        run = root/f'run_{ds}'
        run.mkdir()
        target = run/f'compare_{ds}'
        shutil.copytree(main/f'compare_{ds}', target)
        for csvfile in (strict/f'compare_{ds}').glob('*.csv'):
            shutil.copyfile(csvfile, target/csvfile.name)
        for path in [main/'provenance.txt', strict/'provenance_cuvs_123.txt']:
            text = path.read_text().replace('test-uuid', uuid)
            text += (f'SLURM_JOB_ID={job}\nSLURM_CPUS_PER_TASK=12\nOMP_NUM_THREADS=12\n'
                     f'CUDA_VISIBLE_DEVICES=0\nSLURM_JOB_NODELIST=node-{ds}\n'
                     f'CUDA_MODULE_LOADING=EAGER\nDATASETS={ds}\n')
            (run/path.name).write_text(text)
        runs[ds] = run
    return runs, output


def edit(path, key, value):
    with path.open(newline='') as stream:
        data = list(csv.DictReader(stream))
    data[0][key] = value
    write(path, data)


class CurationTests(unittest.TestCase):
    def test_complete_grid_and_existing_result_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            main, strict, out = fixture(Path(tmp))
            with contextlib.redirect_stdout(io.StringIO()):
                result = curate(main, strict, out)
            self.assertEqual(result['rows'], 216)
            self.assertEqual(sum(f['rows'] for f in result['files']), 216)
            self.assertEqual(json.loads((out/'manifest.json').read_text())['rows'], 216)
            with self.assertRaises(ValueError):
                curate(main, strict, out)

    def test_two_complete_dataset_jobs_allow_different_a40_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs, out = dataset_fixture(Path(tmp))
            note = 'Timestamped activation-only hotfix; source kernels unchanged.\n'
            (runs['deep10m']/'selection_note.txt').write_text(note)
            with contextlib.redirect_stdout(io.StringIO()):
                result = curate(None, None, out, dataset_runs=runs)
            self.assertEqual((out/'provenance/deep10m/selection_note.txt').read_text(), note)
            self.assertEqual(result['rows'], 216)
            self.assertEqual(result['input_mode'], 'per_dataset_allocation')
            self.assertIn('gpu-sift', result['dataset_runs']['sift']['gpu_inventory'][0])
            self.assertIn('gpu-deep', result['dataset_runs']['deep10m']['gpu_inventory'][0])
            self.assertEqual(result['dataset_runs']['sift']['allocation']['SLURM_JOB_ID'], '1001')
            self.assertEqual(result['dataset_runs']['deep10m']['allocation']['SLURM_JOB_ID'], '1002')
            self.assertEqual(result['dataset_runs']['sift']['allocation']['OMP_NUM_THREADS'], '12')
            self.assertTrue((out/'provenance/sift/main_provenance.txt').exists())
            self.assertTrue((out/'provenance/deep10m/main_provenance.txt').exists())

    def test_future_positive_cpu_allocation_is_not_hardcoded_to_twelve(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs, out = dataset_fixture(Path(tmp))
            for path in [runs['sift']/'provenance.txt', runs['sift']/'provenance_cuvs_123.txt']:
                path.write_text(path.read_text().replace('CPUS_PER_TASK=12', 'CPUS_PER_TASK=16')
                                .replace('OMP_NUM_THREADS=12', 'OMP_NUM_THREADS=16'))
            with contextlib.redirect_stdout(io.StringIO()):
                result = curate(None, None, out, dataset_runs=runs)
            self.assertEqual(result['dataset_runs']['sift']['allocation']['OMP_NUM_THREADS'], '16')
            self.assertEqual(result['dataset_runs']['deep10m']['allocation']['OMP_NUM_THREADS'], '12')

    def test_complete_evidence_bytes_and_hashes_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs, out = dataset_fixture(Path(tmp))
            run = runs['deep10m']
            evidence = {
                'activation_hotfix/activation.patch': b'--- old\n+++ new\n',
                'activation_hotfix/nested/proof.log': b'REAL IMPORT PASS\n',
                'faiss_environment_1002.lock.txt': b'@EXPLICIT\npackage-record\n',
                'cuvs_environment_1002.lock.txt': b'@EXPLICIT\ncuvs-record\n',
                'source_supplement.txt': b'Explicit post-run source/binary hash supplement\n',
            }
            for name, content in evidence.items():
                path = run/name; path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            with contextlib.redirect_stdout(io.StringIO()):
                manifest = curate(None, None, out, dataset_runs=runs)
            entries = {e['destination']:e for e in manifest['provenance']}
            for name, content in evidence.items():
                destination = 'provenance/deep10m/' + name
                self.assertEqual((out/destination).read_bytes(), content)
                self.assertEqual(entries[destination]['sha256'], hashlib.sha256(content).hexdigest())

    def test_unsafe_evidence_sources_are_rejected_without_publication(self):
        for kind in ('file_link', 'directory_link', 'lock_link', 'note_link', 'supplement_link', 'fifo'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); runs, out = dataset_fixture(root)
                run = runs['deep10m']; outside = root/'outside'; outside.mkdir()
                (outside/'secret').write_bytes(b'not an evidence source')
                if kind == 'directory_link':
                    (run/'activation_hotfix').symlink_to(outside, target_is_directory=True)
                elif kind in ('lock_link', 'note_link', 'supplement_link'):
                    name = {'lock_link':'faiss_environment_1002.lock.txt',
                            'note_link':'selection_note.txt', 'supplement_link':'source_supplement.txt'}[kind]
                    (run/name).symlink_to(outside/'secret')
                else:
                    (run/'activation_hotfix').mkdir()
                    path = run/'activation_hotfix/proof.log'
                    if kind == 'file_link': path.symlink_to(outside/'secret')
                    else: os.mkfifo(path)
                with self.assertRaises(ValueError):
                    curate(None, None, out, dataset_runs=runs)
                self.assertFalse(out.exists())

    def test_dataset_mode_requires_same_allocation_and_valid_thread_contract(self):
        changes = [
            ('SLURM_JOB_ID=1002', 'SLURM_JOB_ID=9999'),
            ('SLURM_JOB_ID=1002', 'OTHER_JOB=1002'),
            ('SLURM_CPUS_PER_TASK=12', 'SLURM_CPUS_PER_TASK=0'),
            ('OMP_NUM_THREADS=12', 'OMP_NUM_THREADS=6'),
            ('CUDA_VISIBLE_DEVICES=0', 'CUDA_VISIBLE_DEVICES=1'),
            ('SLURM_JOB_NODELIST=node-deep10m', 'SLURM_JOB_NODELIST=other-node'),
            ('CUDA_MODULE_LOADING=EAGER', 'CUDA_MODULE_LOADING=LAZY'),
            ('DATASETS=deep10m', 'DATASETS=sift'),
        ]
        for old, new in changes:
            with self.subTest(old=old), tempfile.TemporaryDirectory() as tmp:
                runs, out = dataset_fixture(Path(tmp))
                path = runs['deep10m']/'provenance_cuvs_123.txt'
                path.write_text(path.read_text().replace(old, new))
                with self.assertRaises(ValueError):
                    curate(None, None, out, dataset_runs=runs)
                self.assertFalse(out.exists())

    def test_dataset_jobs_reject_different_sources_or_mixed_hardware(self):
        for failure in ('source', 'hardware', 'incomplete'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                runs, out = dataset_fixture(Path(tmp))
                run = runs['deep10m']
                if failure == 'source':
                    path = run/'provenance.txt'
                    path.write_text(path.read_text().replace('a'*64, 'b'*64))
                    path = run/'provenance_cuvs_123.txt'
                    path.write_text(path.read_text().replace('a'*64, 'b'*64))
                elif failure == 'hardware':
                    path = run/'provenance_cuvs_123.txt'
                    path.write_text(path.read_text().replace('gpu-deep', 'gpu-other'))
                else:
                    (run/'compare_deep10m/faiss_pq_C1000_b128.csv').unlink()
                with self.assertRaises((ValueError, OSError)):
                    curate(None, None, out, dataset_runs=runs)
                self.assertFalse(out.exists())

    def test_missing_and_duplicate_grid_rows_cannot_publish(self):
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate), tempfile.TemporaryDirectory() as tmp:
                main, strict, out = fixture(Path(tmp))
                path = main/'compare_sift/ours_b128.csv'
                with path.open(newline='') as stream:
                    data = list(csv.DictReader(stream))
                data = data + [data[0]] if duplicate else data[1:]
                write(path, data)
                with self.assertRaises(ValueError):
                    curate(main, strict, out)
                self.assertFalse(out.exists())

    def test_metric_metadata_and_validation_corruption_fail_closed(self):
        cases = [
            ('ours', 'scan_mismatch', '1'), ('ours', 'rerank_mismatch', '1'),
            ('ours', 'check_queries', '0'), ('ours', 'max_rel_err', '0.01'),
            ('ours', 'gpu_peak_mb', 'nan'), ('ours', 'qps', 'inf'),
            ('ours', 'qps', '100000'), ('ours', 'recall10_rerank', '1.1'),
            ('ours', 'gpu_index_mb', '1000'), ('ours', 'batch', '256'),
            ('faiss', 'nlist', '4096'), ('faiss', 'timing_version', 'device_only'),
            ('faiss', 'memory_version', 'old'), ('faiss', 'rerank_timed', '1'),
        ]
        for kind, key, value in cases:
            with self.subTest(kind=kind,key=key), tempfile.TemporaryDirectory() as tmp:
                main, strict, out = fixture(Path(tmp))
                edit(main/f'compare_sift/{kind}_b128.csv', key, value)
                with self.assertRaises(ValueError):
                    curate(main, strict, out)
                self.assertFalse(out.exists())

    def test_warmup_and_provenance_fail_closed(self):
        for failure in ('warmup', 'hash', 'grouped', 'missing'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                main, strict, out = fixture(Path(tmp))
                provenance = strict/'provenance_cuvs_123.txt'
                if failure == 'warmup':
                    edit(strict/'compare_sift/rabitq_np16_C100_b128.csv', 'warmup', '1')
                elif failure == 'hash':
                    provenance.write_text(provenance.read_text().replace('a'*64, 'b'*64, 1))
                elif failure == 'grouped':
                    provenance.write_text(provenance.read_text().replace('isolate_configs=1', 'isolate_configs=0'))
                else:
                    provenance.unlink()
                with self.assertRaises(ValueError):
                    curate(main, strict, out)
                self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
