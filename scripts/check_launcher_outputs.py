#!/usr/bin/env python3
"""Check standalone baseline launchers' environment guards and output isolation.

Uses the actual launchers with temporary command stubs. No datasets/GPU/Slurm.
"""
import os
from pathlib import Path
import subprocess
import tempfile

SCRIPTS = Path(__file__).resolve().parent


def executable(path, text):
    path.write_text('#!/bin/bash\n' + text)
    path.chmod(0o755)


def check(name, kind, override=''):
    with tempfile.TemporaryDirectory(prefix='ee451-launcher-check-') as tmp:
        root = Path(tmp)
        (root/'scripts').mkdir()
        (root/'bin').mkdir()
        init = '''[[ "${ENV_FAIL:-0}" != 1 ]] || return 7
module() { return 0; }
'''
        (root/'scripts/module_init.sh').write_text(init)
        (root/'scripts/baseline_env.sh').write_text(init)
        writer = '''csv=""
while [[ $# -gt 0 ]]; do
  if [[ "$1" == --csv ]]; then csv="$2"; shift; fi
  shift
done
[[ -n "$csv" ]] || exit 8
printf "stub row\\n" >> "$csv"
'''
        executable(root/'bin/nvidia-smi', 'exit 0\n')
        executable(root/'bin/python', writer)
        executable(root/'scripts/build_cuvs_rabitq.sh', '''mkdir -p "$(dirname "$1")"
cat > "$1" <<'SH'
#!/bin/bash
''' + writer + '''SH
chmod +x "$1"
echo built
''')
        env = dict(os.environ, SLURM_SUBMIT_DIR=tmp, SLURM_JOB_ID='testjob',
                   SLURM_CPUS_PER_TASK='1', DATASETS='sift', BATCHES='128',
                   ALGOS='gpu_ivf_sq4' if kind == 'faiss' else 'ivf_flat',
                   PATH=str(root/'bin') + ':' + os.environ['PATH'])
        for key in ['RUN_DIR', 'RESULT_DIR', 'ENV_FAIL']:
            env.pop(key, None)
        run = root/f'results/hs_{kind}_testjob'
        if override:
            run = root/'explicit-output'
            env[override] = str(run)
        # Environment failure must stop before a baseline produces output.
        failed = subprocess.run(['bash', str(SCRIPTS/name)], env=dict(env, ENV_FAIL='1'),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert failed.returncode != 0 and not list(root.rglob('*.csv')), failed.stdout
        result = subprocess.run(['bash', str(SCRIPTS/name)], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert result.returncode == 0, result.stdout
        outputs = list(run.glob('*.csv'))
        assert outputs, (name, run, result.stdout)
        original = {p: p.read_bytes() for p in outputs}
        repeat = subprocess.run(['bash', str(SCRIPTS/name)], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert repeat.returncode != 0, repeat.stdout
        assert all(p.read_bytes() == content for p, content in original.items())
        print(f'PASS {name}: env failure, {override or "job output"}, existing-output refusal')


if __name__ == '__main__':
    for name, kind in [('faiss_baseline_a40.sbatch', 'faiss'),
                       ('cuvs_baseline_a40.sbatch', 'cuvs'),
                       ('cuvs_rabitq_a40.sbatch', 'rabitq')]:
        for override in ['', 'RUN_DIR', 'RESULT_DIR']:
            check(name, kind, override)
