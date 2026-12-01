#!/usr/bin/env python3
"""Check strict cuVS/RaBitQ process isolation with shell-command stubs (CPU only)."""
import os
from pathlib import Path
import subprocess
import tempfile

RUNNER = Path(__file__).resolve().with_name('audit_cuvs_isolated_a40.sbatch')


def executable(path, text):
    path.write_text('#!/bin/bash\n' + text)
    path.chmod(0o755)


def main():
    with tempfile.TemporaryDirectory(prefix='ee451-cuvs-isolation-') as tmp:
        root = Path(tmp)
        (root/'scripts').mkdir()
        (root/'bin').mkdir()
        (root/'ORIGINAL_COMMIT').write_text('test fixture\n')
        for name in ['env.sh', 'baseline_env.sh']:
            (root/'scripts'/name).write_text(':\n')
        writer = '''[[ "$1" == -c ]] && { echo 'stub versions'; exit 0; }
printf '%s\\n' "$METHOD $*" >> "$TRACE"
while [[ $# -gt 0 ]]; do
    if [[ "$1" == --csv ]]; then out="$2"; printf 'row\\n' > "$out"; shift; fi
    shift
done
'''
        executable(root/'bin/python', 'METHOD=python\n' + writer)
        executable(root/'bin/conda', "echo '@EXPLICIT'\n")
        executable(root/'bin/nvidia-smi', 'exit 0\n')
        executable(root/'bin/sha256sum', 'exit 0\n')
        executable(root/'scripts/build_cuvs_rabitq.sh', '''mkdir -p "$(dirname "$1")"
cat > "$1" <<'SH'
#!/bin/bash
METHOD=rabitq
''' + writer + '''SH
chmod +x "$1"
''')
        env = dict(os.environ, SLURM_SUBMIT_DIR=tmp, SLURM_JOB_ID='testjob',
                   SLURM_CPUS_PER_TASK='16', DATASETS='sift', ALGOS='ivf_pq ivf_flat',
                   TRACE=str(root/'trace'), RUN_DIR=str(root/'output'),
                   ISOLATE_CONFIGS='1', PATH=str(root/'bin')+':'+os.environ['PATH'])
        result = subprocess.run(['bash', str(RUNNER)], env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert result.returncode == 0, result.stdout
        trace = (root/'trace').read_text().splitlines()
        assert len(trace) == 27, trace  # 16 cuVS + 8 RaBitQ + 3 Faiss PQ processes.
        faiss = [line for line in trace if 'src/faiss_baseline.py' in line]
        strict = [line for line in trace if 'src/faiss_baseline.py' not in line]
        assert len(faiss) == 3 and all('--C 1000' in line for line in faiss), faiss
        assert sum(line.startswith('python ') for line in strict) == 16
        assert sum(line.startswith('rabitq ') for line in strict) == 8
        assert all('--nprobe 16,32' not in line and '--C 100,1000' not in line for line in strict)
        csvs = list((root/'output/compare_sift').glob('*.csv'))
        assert len(csvs) == 25, csvs
        assert 'CUVS ISOLATED AUDIT: ALL PASSED' in result.stdout
        print('PASS isolated runner: 24 strict cuVS/RaBitQ processes plus 3 Faiss PQ C1000 processes')


if __name__ == '__main__':
    main()
