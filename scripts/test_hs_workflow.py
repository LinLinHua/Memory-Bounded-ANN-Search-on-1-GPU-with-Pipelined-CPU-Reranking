#!/usr/bin/env python3
"""Exercise real audit submission/postprocessing scripts with local command stubs."""
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parent


def executable(path, text):
    path.write_text('#!' + sys.executable + '\n' + text)
    path.chmod(0o755)


class WorkflowTests(unittest.TestCase):
    def test_submission_dependencies_and_failures(self):
        for failure in range(7):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); (root/'bin').mkdir()
                executable(root/'bin/sbatch', '''import json,os,sys
from pathlib import Path
p=Path(os.environ['TRACE'])
lines=p.read_text().splitlines() if p.exists() else []
i=len(lines)+1
with p.open('a') as f: f.write(json.dumps(dict(args=sys.argv[1:], inherited={k:os.environ.get(k) for k in ['RUN_DIR','RESULT_DIR','DATASET','DATASETS','SIFT_RUN','DEEP_RUN','OUTPUT']}))+'\\n')
if str(i)==os.environ['FAIL_SUBMIT']: sys.exit(7)
print(str(1000+i)+';testcluster')
''')
                env = dict(os.environ, PATH=str(root/'bin')+':'+os.environ['PATH'],
                           TRACE=str(root/'trace'), FAIL_SUBMIT=str(failure),
                           RUN_DIR='dangerous_shared', RESULT_DIR='also_shared', DATASETS='other')
                result = subprocess.run(['bash',str(SCRIPTS/'reproduce_hs_audit.sh')],cwd=root,env=env,
                                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=10)
                trace = [json.loads(s) for s in (root/'trace').read_text().splitlines()]
                if failure:
                    self.assertNotEqual(result.returncode,0,result.stdout)
                    self.assertEqual(len(trace),failure)
                else:
                    self.assertEqual(result.returncode,0,result.stdout)
                    self.assertEqual(len(trace),6)
                    self.assertIn('--dependency=afterok:1001:1002',trace[2]['args'])
                    for item, dataset in zip(trace[3:5],['sift','deep10m']):
                        self.assertIn('--dependency=afterok:1003',item['args'])
                        self.assertIn('--export=ALL,DATASETS='+dataset,item['args'])
                        self.assertTrue(all(item['inherited'][key] is None for key in ['RUN_DIR','RESULT_DIR','DATASET','DATASETS']))
                    self.assertIn('--dependency=afterok:1004:1005',trace[5]['args'])
                    self.assertIn('scripts/audit_postprocess.sbatch',trace[5]['args'])
                    self.assertEqual(trace[5]['inherited']['SIFT_RUN'],'results/audit_bench_1004')
                    self.assertEqual(trace[5]['inherited']['DEEP_RUN'],'results/audit_bench_1005')
                    self.assertEqual(trace[5]['inherited']['OUTPUT'],'results/audit_final_1004_1005')
                    self.assertIn('--sift-run results/audit_bench_1004',result.stdout)
                    self.assertIn('--deep10m-run results/audit_bench_1005',result.stdout)

    def test_summary_new_legacy_and_failure_paths(self):
        for mode in ('curated','split','legacy','fail'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); (root/'bin').mkdir()
                executable(root/'bin/python3', '''import json,os,sys
from pathlib import Path
with Path(os.environ['TRACE']).open('a') as f: f.write(json.dumps(sys.argv[1:])+'\\n')
if os.environ.get('FAIL_SUMMARY')=='1' and 'budget_fit.py' in sys.argv[1]: sys.exit(8)
''')
                env=dict(os.environ,PATH=str(root/'bin')+':'+os.environ['PATH'],TRACE=str(root/'trace'))
                run=root/'final'; run.mkdir()
                (run/'manifest.json').write_text('{}')
                if mode=='split':
                    args=['--sift-run','sift_job','--deep10m-run','deep_job','--output',str(run),'--plots']
                elif mode=='legacy':
                    args=[str(root/'old_combined')]
                else:
                    args=[str(run),'--plots']
                    if mode=='fail': env['FAIL_SUMMARY']='1'
                result=subprocess.run(['bash',str(SCRIPTS/'summarize_hs_audit.sh')]+args,cwd=root,env=env,
                                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=10)
                trace=[json.loads(s) for s in (root/'trace').read_text().splitlines()]
                if mode=='fail':
                    self.assertNotEqual(result.returncode,0)
                    self.assertEqual(len(trace),1)
                    continue
                self.assertEqual(result.returncode,0,result.stdout)
                if mode in ('split','legacy'):
                    self.assertEqual(trace[0][0],'scripts/curate_hs_audit.py')
                    self.assertIn('--sift-run' if mode=='split' else '--main',trace[0])
                methods=[args[0] for args in trace]
                self.assertEqual(methods.count('scripts/budget_fit.py'),2)
                self.assertEqual(methods.count('scripts/bandwidth_model.py'),2)
                self.assertEqual(methods.count('scripts/report_audit_results.py'),1)
                self.assertEqual(methods.count('scripts/plot_audit_analysis.py'),0 if mode=='legacy' else 1)

    def test_cpu_postprocessing_guards_failures_and_optional_plots(self):
        for failure in ('', 'noplots', 'missing', 'existing', 'environment', 'curate', 'summary'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                (root/'bin').mkdir(); (root/'scripts').mkdir()
                for name in ['audit_postprocess.sbatch','curate_hs_audit.py','summarize_hs_audit.sh',
                             'budget_fit.py','bandwidth_model.py','report_audit_results.py','plot_audit_analysis.py']:
                    shutil.copyfile(SCRIPTS/name, root/'scripts'/name)
                (root/'docs/audit_calibration').mkdir(parents=True)
                (root/'docs/audit_calibration/calibration.csv').write_text('fixture\n')
                (root/'scripts/baseline_env.sh').write_text('[[ "${FAIL_POST:-}" != environment ]] || return 7\n')
                (root/'scripts/summarize_hs_audit.sh').write_text(
                    'echo "summary $*" >> "$TRACE"\n[[ "${FAIL_POST:-}" != summary ]] || exit 8\n')
                executable(root/'bin/python3', '''import os,sys
from pathlib import Path
args=sys.argv[1:]
with Path(os.environ['TRACE']).open('a') as f: f.write('python '+' '.join(args)+'\\n')
if args[0]=='-c':
    if 'matplotlib' in args[1] and os.environ.get('FAIL_POST')=='noplots': sys.exit(1)
    print('stub Python/Matplotlib version')
else:
    if os.environ.get('FAIL_POST')=='curate': sys.exit(9)
    output=Path(args[args.index('--output')+1]); output.mkdir()
    (output/'manifest.json').write_text('{}')
''')
                (root/'sift').mkdir(); (root/'deep').mkdir()
                env=dict(os.environ,PATH=str(root/'bin')+':'+os.environ['PATH'],TRACE=str(root/'trace'),
                         SIFT_RUN=str(root/'sift'),DEEP_RUN=str(root/'deep'),OUTPUT=str(root/'final'),
                         SLURM_SUBMIT_DIR=tmp,SLURM_JOB_ID='12345',SLURM_CPUS_PER_TASK='1',FAIL_POST=failure)
                if failure=='missing': env.pop('SIFT_RUN')
                if failure=='existing':
                    (root/'final').mkdir(); (root/'final/keep').write_text('untouched')
                result=subprocess.run(['bash',str(SCRIPTS/'audit_postprocess.sbatch')],cwd=root,env=env,
                                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=10)
                trace=(root/'trace').read_text() if (root/'trace').exists() else ''
                if failure in ('missing','existing'):
                    self.assertNotEqual(result.returncode,0,result.stdout)
                    self.assertFalse(trace)
                    if failure=='existing': self.assertEqual((root/'final/keep').read_text(),'untouched')
                elif failure in ('environment','curate','summary'):
                    self.assertNotEqual(result.returncode,0,result.stdout)
                    self.assertNotIn('POSTPROCESS: ALL PASSED',result.stdout)
                    if failure!='summary': self.assertNotIn('summary ',trace)
                    provenance=(root/'results/audit/postprocess_12345.txt').read_text()
                    self.assertNotIn('exit_status=0',provenance)
                    if failure=='summary':
                        self.assertTrue((root/'final/postprocess_provenance_12345.txt').exists())
                else:
                    self.assertEqual(result.returncode,0,result.stdout)
                    self.assertTrue((root/'final/postprocess_provenance_12345.txt').exists())
                    if failure=='noplots':
                        self.assertIn('PLOTS SKIPPED',result.stdout)
                        self.assertNotIn('summary '+str(root/'final')+' --plots',trace)
                    else:
                        self.assertIn('POSTPROCESS: ALL PASSED',result.stdout)
                        self.assertIn('summary '+str(root/'final')+' --plots',trace)

    def test_incomplete_summary_arguments_fail_before_any_commands(self):
        for args in [[],['--sift-run'],['--sift-run','one'],['--plots'],['one','--unknown']]:
            result=subprocess.run(['bash',str(SCRIPTS/'summarize_hs_audit.sh')]+args,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=10)
            self.assertEqual(result.returncode,2,result.stdout)


if __name__=='__main__':
    unittest.main()
