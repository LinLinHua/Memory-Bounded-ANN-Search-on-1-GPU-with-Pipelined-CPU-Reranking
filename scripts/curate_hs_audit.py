#!/usr/bin/env python3
"""Verify the 216-row audit grid and publish only comparable measurements.

Grouped cuVS runs are diagnostic only. Final cuVS/RaBitQ rows must come from
fresh processes per parameter pair, with matching source provenance. Outputs
are assembled from the exact validated input bytes; prior results are never
replaced. The own-method CSV has no invented version/nlist fields: its source
and audited dataset runner hashes are retained as its measurement provenance.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import tempfile

BASELINE_SOURCES = ('src/faiss_baseline.py', 'src/cuvs_baseline.py',
                    'src/cuvs_rabitq_bench.cu')


def require(actual, expected, label):
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError(f'{label}: incomplete or duplicate grid; expected {len(expected)}, got {len(actual)}')


def number(row, key, label, minimum=None, maximum=None):
    try:
        value = float(row[key])
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f'{label}: missing/invalid {key}') from error
    if (not math.isfinite(value) or (minimum is not None and value < minimum)
            or (maximum is not None and value > maximum)):
        raise ValueError(f'{label}: invalid {key}={value}')
    return value


def source_hashes(text, label):
    output = {}
    for line in text.splitlines():
        match = re.match(r'^([0-9a-f]{64})\s+\*?(.+)$', line)
        if match:
            digest, path = match.groups()
            if path in output and output[path] != digest:
                raise ValueError(f'{label}: conflicting source hashes for {path}')
            output[path] = digest
    return output



def allocation_fields(text, label, dataset):
    """Require a reproducible same-allocation contract in dataset-run mode."""
    fields = {}
    for line in text.splitlines():
        match = re.match(r'^([A-Z_]+)=(.*)$', line)
        if match:
            key, value = match.groups()
            if key in fields and fields[key] != value:
                raise ValueError(f'{label}: conflicting allocation field {key}')
            fields[key] = value
    needed = ('SLURM_JOB_ID', 'SLURM_CPUS_PER_TASK', 'OMP_NUM_THREADS',
              'CUDA_VISIBLE_DEVICES', 'SLURM_JOB_NODELIST', 'CUDA_MODULE_LOADING', 'DATASETS')
    if any(key not in fields or not fields[key] for key in needed):
        raise ValueError(f'{label}: missing allocation metadata')
    for key in ('SLURM_JOB_ID', 'SLURM_CPUS_PER_TASK', 'OMP_NUM_THREADS'):
        if not fields[key].isdigit() or int(fields[key]) <= 0:
            raise ValueError(f'{label}: {key} must be a positive integer')
    if fields['SLURM_CPUS_PER_TASK'] != fields['OMP_NUM_THREADS']:
        raise ValueError(f'{label}: OpenMP threads differ from allocated CPUs')
    if fields['SLURM_JOB_NODELIST'] == 'unset':
        raise ValueError(f'{label}: allocated node is not recorded')
    if fields['CUDA_MODULE_LOADING'] != 'EAGER':
        raise ValueError(f'{label}: EAGER CUDA module loading is required')
    if dataset not in fields['DATASETS'].split():
        raise ValueError(f'{label}: dataset not included in the recorded job')
    return {key: fields[key] for key in needed}


def validate_metrics(row, ds, own):
    label = f"{ds} {row.get('algo', row.get('bits', '?'))} np={row.get('nprobe')} C={row.get('C')}"
    if row.get('nq') != '10000' or row.get('batch') != '128':
        raise ValueError(f'{label}: query count/batch differs')
    if not own and row.get('nlist') != ('1024' if ds == 'sift' else '4096'):
        raise ValueError(f'{label}: nlist differs from the dataset contract')
    elapsed = number(row, 'scan_ms' if own else 'search_ms', label, minimum=1e-12)
    qps = number(row, 'qps', label, minimum=1e-12)
    if abs(qps / (10000 * 1000 / elapsed) - 1) > 0.005:
        raise ValueError(f'{label}: QPS disagrees with measured time')
    for key in ('recall10_rerank', 'recall10_no_rerank'):
        number(row, key, label, minimum=0, maximum=1)
    peak = number(row, 'gpu_peak_mb', label, minimum=1e-12)
    index = number(row, 'gpu_index_mb', label, minimum=0)
    if peak + 0.11 < index:
        raise ValueError(f'{label}: peak memory is less than resident index memory')
    if own:
        if (number(row, 'scan_mismatch', label, minimum=0) != 0
                or number(row, 'rerank_mismatch', label, minimum=0) != 0):
            raise ValueError(f'{label}: own-method validation failed')
        checked = number(row, 'check_queries', label, minimum=200, maximum=10000)
        if checked != int(checked):
            raise ValueError(f'{label}: check_queries is not an integer')
        number(row, 'max_rel_err', label, minimum=0, maximum=1e-4)
        number(row, 'cpu_rerank_ms', label, minimum=1e-12)
        for key in ('coarse_ms', 'scan_kernel_ms', 'select_ms', 'index_mb', 'work_mb'):
            number(row, key, label, minimum=0)
        if number(row, 'scan_kernel_ms', label) <= 0:
            raise ValueError(f'{label}: scan kernel time must be positive')
        cand_recall = number(row, 'cand_recall', label, minimum=0, maximum=1)
        if cand_recall + 1e-5 < float(row['recall10_rerank']):
            raise ValueError(f'{label}: rerank recall exceeds candidate recall')
    elif (row.get('transfer') != '1' or row.get('timing_version') != 'host_to_host_v2'
          or row.get('memory_version') != 'context_cublas_v2'
          or row.get('rerank_timed') != '0'):
        raise ValueError(f'{label}: incompatible measurement contract')


def curate(main, isolated, output, dataset_runs=None):
    output = Path(output)
    if dataset_runs is None:
        main, isolated = map(Path, (main, isolated))
        run_map = {ds: (main, isolated) for ds in ('sift', 'deep10m')}
    else:
        if set(dataset_runs) != {'sift', 'deep10m'}:
            raise ValueError('dataset-run mode requires exactly sift and deep10m runs')
        run_map = {ds: (Path(run), Path(run)) for ds, run in dataset_runs.items()}
    if output.exists():
        raise ValueError(f'refusing existing output: {output}')
    # Keep the exact bytes that were validated even if a producer later appends.
    snapshots = {}
    def data(path):
        if path not in snapshots:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'{path}: source must be a regular file, not a symlink')
            snapshots[path] = path.read_bytes()
        return snapshots[path]
    def rows(path):
        reader = csv.DictReader(io.StringIO(data(path).decode('utf-8-sig')))
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f'{path}: missing or duplicate CSV columns')
        result = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in result):
            raise ValueError(f'{path}: malformed/truncated CSV row')
        return result

    provenance_by_dataset = {}
    shared_sources = None
    for ds, (main, isolated) in run_map.items():
        main_provenance = main / 'provenance.txt'
        main_text = data(main_provenance).decode()
        main_gpu = [line.strip() for line in main_text.splitlines() if line.startswith('NVIDIA A40,')]
        if not main_gpu:
            raise ValueError(f'{main_provenance}: expected A40 hardware not established')
        allocation = (allocation_fields(main_text, main_provenance, ds)
                      if dataset_runs is not None else None)
        main_hashes = source_hashes(main_text, main_provenance)
        for path in BASELINE_SOURCES + ('src/bench_scan.cu', 'scripts/audit_benchmarks_a40.sbatch'):
            if path not in main_hashes:
                raise ValueError(f'{main_provenance}: missing reviewed source hash for {path}')
        src = {path: digest for path, digest in main_hashes.items() if path.startswith('src/')}
        if shared_sources is not None and src != shared_sources:
            raise ValueError(f'{ds}: benchmark source hashes differ between dataset runs')
        shared_sources = src
        strict_provenance = sorted(isolated.glob('provenance_cuvs_*.txt'))
        if not strict_provenance:
            raise ValueError(f'{ds}: missing isolated-run provenance')
        for provenance in strict_provenance:
            text = data(provenance).decode()
            gpu = [line.strip() for line in text.splitlines() if line.startswith('NVIDIA A40,')]
            if not gpu:
                raise ValueError(f'{provenance}: expected A40 hardware not established')
            if dataset_runs is not None:
                if gpu != main_gpu:
                    raise ValueError(f'{ds}: main and strict runs do not show the same GPU inventory')
                strict_allocation = allocation_fields(text, provenance, ds)
                if strict_allocation != allocation:
                    raise ValueError(f'{ds}: main and strict allocation metadata differ')
            if 'isolate_configs=1' not in text.splitlines():
                raise ValueError(f'{provenance}: per-parameter process isolation not established')
            hashes = source_hashes(text, provenance)
            for path in BASELINE_SOURCES:
                if hashes.get(path) != main_hashes[path]:
                    raise ValueError(f'{provenance}: source hash differs/missing for {path}')
            for path, digest in hashes.items():
                if path.startswith('src/') and path in main_hashes and digest != main_hashes[path]:
                    raise ValueError(f'{provenance}: shared source hash differs for {path}')
        provenance_by_dataset[ds] = dict(
            main=main_provenance, strict=strict_provenance, main_source=str(main),
            isolated_source=str(isolated), gpu_inventory=main_gpu,
            own_source_sha256=main_hashes['src/bench_scan.cu'],
            main_runner_sha256=main_hashes['scripts/audit_benchmarks_a40.sbatch'],
            allocation=allocation)

    selected = []
    np_values, counts = ('16', '32', '64', '128'), ('100', '1000')
    total = 0
    for ds in ('sift', 'deep10m'):
        main, isolated = run_map[ds]
        own_file = main / f'compare_{ds}/ours_b128.csv'
        own = rows(own_file)
        require([(r['bits'], r['topc'], r['nprobe'], r['C']) for r in own],
                [(b,t,n,c) for b in ('8','4','1') for t in (('fused','select') if b=='1' else ('fused',))
                 for n in np_values for c in counts], ds+' ours')
        faiss_file = main / f'compare_{ds}/faiss_b128.csv'
        supplement = isolated / f'compare_{ds}/faiss_pq_C1000_b128.csv'
        faiss = rows(faiss_file) + rows(supplement)
        require([(r['algo'],r['nprobe'],r['C']) for r in faiss],
                [(algo,n,'100') for algo in ('gpu_ivf_sq8','gpu_ivf_sq4','gpu_ivf_pq',
                                             'gpu_ivf_pq_d4','gpu_ivf_pq_d8','gpu_ivf_flat')
                 for n in np_values] +
                [(algo,n,'1000') for algo in ('gpu_ivf_pq','gpu_ivf_pq_d4','gpu_ivf_pq_d8')
                 for n in np_values], ds+' Faiss')
        candidates = [own_file, faiss_file, supplement]
        cuvs, rabitq = [], []
        for path in sorted((isolated / f'compare_{ds}').glob('*.csv')):
            if path.name.startswith('cuvs_') and '_np' in path.name:
                one = rows(path)
                if len(one) != 1:
                    raise ValueError(f'{path}: expected isolated single row')
                cuvs.extend(one); candidates.append(path)
            elif path.name.startswith('rabitq_np'):
                one = rows(path)
                if len(one) != 1:
                    raise ValueError(f'{path}: expected isolated single row')
                rabitq.extend(one); candidates.append(path)
        require([(r['algo'],r['nprobe'],r['C']) for r in cuvs],
                [(algo,n,c) for algo in ('ivf_pq','ivf_pq_d4','ivf_pq_d8','ivf_flat')
                 for n in np_values for c in counts], ds+' cuVS')
        require([(r['algo'],r['nprobe'],r['C']) for r in rabitq],
                [('ivf_rabitq_b1',n,c) for n in np_values for c in counts], ds+' RaBitQ')
        for row in own:
            validate_metrics(row, ds, True)
        for row in faiss+cuvs+rabitq:
            validate_metrics(row, ds, False)
            allocation = provenance_by_dataset[ds]['allocation']
            if dataset_runs is not None and 'threads' in row:
                if number(row, 'threads', ds, minimum=1) != int(allocation['OMP_NUM_THREADS']):
                    raise ValueError(f'{ds}: baseline thread count differs from recorded allocation')
        if any(row.get('warmup') != '0' for row in rabitq):
            raise ValueError(f'{ds}: RaBitQ warm-up index hides workspace')
        total += len(own)+len(faiss)+len(cuvs)+len(rabitq)
        for path in candidates:
            selected.append(dict(source=str(path), destination=f'compare_{ds}/{path.name}',
                                 sha256=hashlib.sha256(data(path)).hexdigest(), rows=len(rows(path))))
    if total != 216:
        raise ValueError(f'expected 216 tested configurations, got {total}')
    provenance_entries = []
    copied_provenance = set()
    copied_destinations = {}
    for ds, record in provenance_by_dataset.items():
        main_provenance = record['main']
        prefix = f'provenance/{ds}/' if dataset_runs is not None else 'provenance/'
        provenance_inputs = [(main_provenance, prefix + 'main_' + main_provenance.name)]
        provenance_inputs.extend((path, prefix + path.name) for path in record['strict'])
        roots = list(dict.fromkeys(run_map[ds]))
        for root in roots:
            # In legacy split mode identical basenames from two input directories
            # are kept distinct. In dataset mode both roles use the same run root.
            role = 'main_' if dataset_runs is None and root == run_map[ds][0] else ''
            for name in ('selection_note.txt', 'source_supplement.txt'):
                path = root / name
                if path.exists() or path.is_symlink():
                    note_role = role
                    if dataset_runs is None and name == 'selection_note.txt':
                        note_role = '' if root == run_map[ds][0] else 'isolated_'
                    provenance_inputs.append((path, prefix + note_role + name))
            for path in sorted(root.glob('*_environment_*.lock.txt')):
                provenance_inputs.append((path, prefix + role + path.name))
            hotfix = root / 'activation_hotfix'
            if hotfix.exists() or hotfix.is_symlink():
                if hotfix.is_symlink() or not hotfix.is_dir():
                    raise ValueError(f'{hotfix}: evidence directory must not be a symlink/non-directory')
                for path in sorted(hotfix.rglob('*')):
                    if path.is_symlink():
                        raise ValueError(f'{path}: evidence must not contain symlinks')
                    if path.is_dir():
                        continue
                    provenance_inputs.append((path, prefix + role + str(path.relative_to(root))))
        for path, destination in provenance_inputs:
            if dataset_runs is None and path in copied_provenance:
                continue
            copied_provenance.add(path)
            digest = hashlib.sha256(data(path)).hexdigest()
            if destination in copied_destinations:
                if copied_destinations[destination] != digest:
                    raise ValueError(f'conflicting provenance destination: {destination}')
                continue
            copied_destinations[destination] = digest
            provenance_entries.append(dict(source=str(path), destination=destination, sha256=digest))
    metadata = {ds: {key: value for key, value in record.items() if key not in ('main', 'strict')}
                for ds, record in provenance_by_dataset.items()}
    manifest = dict(scope='216 tested GPU candidate-search configurations; not measured end-to-end QPS',
                    rows=total, input_mode='per_dataset_allocation' if dataset_runs is not None else 'legacy_split',
                    dataset_runs=metadata, isolated_per_parameter_pair=True, files=selected,
                    provenance=provenance_entries, benchmark_source_hashes=shared_sources,
                    reviewed_own_source_sha256=shared_sources['src/bench_scan.cu'])
    if dataset_runs is None:
        manifest.update(main_source=str(main), isolated_source=str(isolated),
                        reviewed_main_runner_sha256=provenance_by_dataset['sift']['main_runner_sha256'])
    output.parent.mkdir(parents=True, exist_ok=True)
    # A copy failure cannot expose a partial directory as a final curated result.
    with tempfile.TemporaryDirectory(prefix='.curate_hs_', dir=output.parent) as tmp:
        stage = Path(tmp) / 'result'
        stage.mkdir()
        for entry in selected + provenance_entries:
            path = stage / entry['destination']
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(snapshots[Path(entry['source'])])
        (stage/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        if output.exists():
            raise ValueError(f'refusing existing output: {output}')
        stage.rename(output)
    print(f'CURATION: {total} complete, validated measurement rows -> {output}')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main', type=Path)
    parser.add_argument('--isolated', type=Path)
    parser.add_argument('--sift-run', type=Path, help='complete same-allocation SIFT job output')
    parser.add_argument('--deep10m-run', type=Path, help='complete same-allocation DEEP job output')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    per_dataset = args.sift_run is not None or args.deep10m_run is not None
    if per_dataset:
        if args.main or args.isolated or not args.sift_run or not args.deep10m_run:
            parser.error('use both --sift-run and --deep10m-run, without --main/--isolated')
        dataset_runs = dict(sift=args.sift_run, deep10m=args.deep10m_run)
    else:
        if not args.main or not args.isolated:
            parser.error('use --main plus --isolated, or both dataset-run options')
        dataset_runs = None
    try:
        curate(args.main, args.isolated, args.output, dataset_runs=dataset_runs)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
