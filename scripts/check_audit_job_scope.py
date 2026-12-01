#!/usr/bin/env python3
"""Exercise the complete main+isolated-helper shell flow without a GPU.

Checks singular/plural dataset selection, uniform CPU settings, fresh output
protection and fail-closed behavior. All commands/results use temporary stubs.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

SCRIPTS = Path(__file__).resolve().parent


def executable(path, text):
    path.write_text('#!/bin/bash\n' + text)
    path.chmod(0o755)


def check(selection_key, dataset, fail_method=''):
    with tempfile.TemporaryDirectory(prefix='ee451-audit-scope-') as tmp:
        root = Path(tmp)
        (root/'scripts').mkdir()
        (root/'bin').mkdir()
        (root/'ORIGINAL_COMMIT').write_text('fixture\n')
        (root/'scripts/env.sh').write_text(':\n')
        (root/'scripts/baseline_env.sh').write_text(':\n')
        shutil.copy(SCRIPTS/'audit_cuvs_isolated_a40.sbatch', root/'scripts')
        common = '''[[ "$1" == -c ]] && { echo stub; exit 0; }
printf '%s\\n' "$METHOD|$OMP_NUM_THREADS|$*" >> "$TRACE"
[[ "$FAIL_METHOD" != "$METHOD" ]] || exit 9
while [[ $# -gt 0 ]]; do
    if [[ "$1" == --csv ]]; then printf 'row\\n' >> "$2"; shift; fi
    shift
done
'''
        executable(root/'bin/python', '''case "$*" in *src/faiss_baseline.py*) METHOD=faiss ;; *) METHOD=cuvs ;; esac
''' + common)
        executable(root/'bin/make', '''mkdir -p build/testjob_audit
cat > build/testjob_audit/bench_scan <<'SH'
#!/bin/bash
METHOD=ours
''' + common + '''SH
chmod +x build/testjob_audit/bench_scan
''')
        executable(root/'scripts/build_cuvs_rabitq.sh', '''mkdir -p "$(dirname "$1")"
cat > "$1" <<'SH'
#!/bin/bash
METHOD=rabitq
''' + common + '''SH
chmod +x "$1"
''')
        for name in ['nvidia-smi', 'sha256sum', 'conda']:
            executable(root/'bin'/name, 'exit 0\n')
        env = dict(os.environ, SLURM_SUBMIT_DIR=tmp, SLURM_JOB_ID='testjob',
                   SLURM_CPUS_PER_TASK='12', TRACE=str(root/'trace'),
                   FAIL_METHOD=fail_method, RUN_DIR=str(root/'output'),
                   PATH=str(root/'bin')+':'+os.environ['PATH'])
        for key in ['DATASETS', 'DATASET', 'RESULT_DIR', 'ALGOS', 'SKIP_FAISS', 'ISOLATE_CONFIGS']:
            env.pop(key, None)
        env[selection_key] = dataset
        cmd = ['bash', str(SCRIPTS/'audit_benchmarks_a40.sbatch')]
        result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        trace = (root/'trace').read_text().splitlines()
        assert all('|'+'12'+'|' in line for line in trace), trace
        assert all(('data/sift/' if dataset=='sift' else 'data/deep10m/') in line for line in trace), trace
        if fail_method:
            assert result.returncode != 0, result.stdout
            assert 'BENCHMARK AUDIT: ALL PASSED' not in result.stdout
        else:
            assert result.returncode == 0, result.stdout
            for provenance in [root/'output/provenance.txt', root/'output/provenance_cuvs_testjob.txt']:
                meta = dict(line.split('=', 1) for line in provenance.read_text().splitlines() if '=' in line)
                assert meta['SLURM_JOB_ID'] == 'testjob', meta
                assert meta['DATASETS'] == dataset, meta
                assert meta['OMP_NUM_THREADS'] == meta['SLURM_CPUS_PER_TASK'] == '12', meta
                assert meta['CUDA_MODULE_LOADING'] == 'EAGER', meta
            counts = {m:sum(line.startswith(m+'|') for line in trace)
                      for m in ['ours', 'faiss', 'cuvs', 'rabitq']}
            assert counts == {'ours':32, 'faiss':9, 'cuvs':32, 'rabitq':8}, counts
            assert {p.name for p in (root/'output').glob('compare_*')} == {'compare_'+dataset}
            repeat = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            assert repeat.returncode != 0 and 'refusing existing run' in repeat.stdout
        print(f'PASS audit job scope: {selection_key}={dataset}, failure={fail_method or "none"}')


if __name__ == '__main__':
    check('DATASETS', 'sift')
    check('DATASET', 'deep10m')
    for method in ['ours', 'faiss', 'cuvs', 'rabitq']:
        check('DATASETS', 'sift', method)
