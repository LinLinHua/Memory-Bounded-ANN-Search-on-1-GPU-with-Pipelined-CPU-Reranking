#!/usr/bin/env python3
"""Run LL's comparison shell script with command stubs to test failure propagation.

No Slurm, GPU, datasets or network required. All output/removal occurs in a new
TemporaryDirectory. A failed method must make the job fail while later methods
still run, and a failed Faiss algorithm must not suppress its siblings.
"""
import os
from pathlib import Path
import subprocess
import tempfile

RUNNER = Path(__file__).resolve().with_name('ll_compare_a40.sbatch')


def executable(path, text):
    path.write_text('#!/bin/bash\n' + text)
    path.chmod(0o755)


def check(failure, override=''):
    with tempfile.TemporaryDirectory(prefix='ee451-shell-check-') as tmp:
        root = Path(tmp)
        (root/'scripts').mkdir()
        (root/'bin').mkdir()
        (root/'scripts/env.sh').write_text(':\n')
        (root/'scripts/baseline_env.sh').write_text(':\n')
        common = '''echo "$METHOD $*" >> "$TRACE"
[[ "$FAILURE" != "$METHOD" ]]
'''
        executable(root/'bin/make', '''mkdir -p build/testjob
cat > build/testjob/bench_scan <<'SH'
#!/bin/bash
METHOD=ours
''' + common + '''SH
chmod +x build/testjob/bench_scan
''')
        executable(root/'bin/nvidia-smi', 'exit 0\n')
        executable(root/'bin/python', '''case "$*" in
  *src/faiss_baseline.py*) METHOD=faiss ;;
  *) METHOD=cuvs ;;
esac
for ((i=1;i<=$#;++i)); do
  if [[ "${!i}" == --csv ]]; then j=$((i+1)); printf 'stub row\\n' >> "${!j}"; fi
done
''' + common)
        executable(root/'scripts/build_cuvs_rabitq.sh', '''mkdir -p "$(dirname "$1")"
cat > "$1" <<'SH'
#!/bin/bash
METHOD=rq
''' + common + '''SH
chmod +x "$1"
echo built
''')
        env = dict(os.environ, SLURM_SUBMIT_DIR=tmp, SLURM_JOB_ID='testjob',
                   SLURM_CPUS_PER_TASK='1', DATASET='sift', FAILURE=failure,
                   TRACE=str(root/'trace'), PATH=str(root/'bin') + ':' + os.environ['PATH'])
        for key in ['RUN_DIR', 'RESULT_DIR']:
            env.pop(key, None)
        run = root/'results/ll_compare_testjob'
        if override:
            run = root/'explicit-output'
            env[override] = str(run)
        result = subprocess.run(['bash', str(RUNNER)], env=env, cwd=tmp,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        expected = 0 if not failure else 1
        assert result.returncode == expected, (failure, result.returncode, result.stdout)
        trace = (root/'trace').read_text()
        assert all(method + ' ' in trace for method in ['ours', 'cuvs', 'rq', 'faiss']), trace
        if failure == 'faiss':
            assert '--algo gpu_ivf_sq4' in trace and '--algo gpu_ivf_flat' in trace, trace
        outputs = list((run/'compare_sift').glob('*.csv'))
        assert outputs, (run, result.stdout)
        original = {p: p.read_bytes() for p in outputs}
        repeat = subprocess.run(['bash', str(RUNNER)], env=env, cwd=tmp,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert repeat.returncode != 0 and 'refusing existing comparison CSVs' in repeat.stdout
        assert all(p.read_bytes() == data for p, data in original.items())
        print(f'PASS comparison runner: {failure or "success"} {override or "job output"}')


if __name__ == '__main__':
    for failure in ['', 'ours', 'cuvs', 'rq', 'faiss']:
        check(failure)
    check('', 'RUN_DIR')
    check('', 'RESULT_DIR')
