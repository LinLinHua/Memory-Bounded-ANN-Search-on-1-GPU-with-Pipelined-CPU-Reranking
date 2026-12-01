from pathlib import Path
import csv,json,html,hashlib,sys
ROOT=Path('results/audit_final')
read=lambda name:list(csv.DictReader((ROOT/name).open()))
fixed=[r for r in read('fixed_parameter_comparison.csv') if r['dataset']=='sift']
winners=[r for r in read('global_budget_winners.csv') if r['dataset']=='sift']
models=read('bandwidth_model.csv')
manifest=json.loads((ROOT/'manifest.json').read_text())
assert manifest['rows']==216 and manifest['input_mode']=='per_dataset_allocation'
P='font-family:Arial,sans-serif;font-size:11pt;line-height:1.15;margin:0 0 8pt;'
H='font-family:Arial,sans-serif;font-size:12pt;font-weight:bold;margin:12pt 0 6pt;'
CELL='font-family:Arial,sans-serif;font-size:9pt;border:1px solid #777;padding:4pt;vertical-align:top;'
def p(text):return '<p style="'+P+'">'+html.escape(text)+'</p>'
def h(text):return '<h3 style="'+H+'">'+html.escape(text)+'</h3>'
def table(headers,rows):
 out=['<table style="border-collapse:collapse;width:100%;font-family:Arial,sans-serif;font-size:9pt;"><thead><tr>']
 out+=['<th style="'+CELL+'background-color:#eeeeee;font-weight:bold;">'+html.escape(str(v))+'</th>' for v in headers]
 out+=['</tr></thead><tbody>']
 for row in rows:out+=['<tr>']+['<td style="'+CELL+'">'+html.escape(str(v))+'</td>' for v in row]+['</tr>']
 return ''.join(out+['</tbody></table>'])
def document(title,parts):return '<!doctype html><html><head><meta charset="utf-8"><title>'+html.escape(title)+'</title></head><body>\n'+'\n'.join(parts)+'\n</body></html>'
def num(r,key):return float(r[key])
def q(value):return f'{float(value):,.0f}'
def rc(value):return f'{float(value):.5f}'
def mem(value):return f'{float(value):.1f}'
def win(t,b):return next(r for r in winners if float(r['recall_target'])==t and r['budget']==b)
def same(a,b):return all(a[k]==b[k] for k in ('status','library','config','nprobe','C','qps','recall','gpu_peak_mib'))
fixed_table=[]
for bits in ('8','4','1'):
 group=[r for r in fixed if r['bits']==bits]
 for r in group:
  fixed_table.append(dict(method=f"Ours {bits}-bit {r['topc']}",C=int(r['C']),qps=num(r,'ours_qps'),recall=num(r,'ours_recall'),peak_mib=num(r,'ours_peak_mib'),source=r['ours_source']))
 r=group[0]
 fixed_table.append(dict(method='cuVS IVF-RaBitQ (1-bit quant4)' if bits=='1' else f'Faiss GPU IVF-SQ{bits}',C=int(r['C']),qps=num(r,'baseline_qps'),recall=num(r,'baseline_recall'),peak_mib=num(r,'baseline_peak_mib'),source=r['baseline_source']))
assert len(fixed_table)==7
budget_table=[]
for t,bs in [(None,['1/16']),(.9,['1/8']),(.9,['1/4','1/2']),(.95,['1/8']),(.95,['1/4','1/2']),(.99,['1/8']),(.99,['1/4']),(.99,['1/2'])]:
 if t is None:
  assert all(win(t1,'1/16')['status']=='no_feasible_tested_configuration' for t1 in (.9,.95,.99))
  r=win(.95,'1/16');targets=[.9,.95,.99]
 else:
  r=win(t,bs[0]);targets=[t]
  assert all(same(r,win(t,b)) for b in bs)
 budget_table.append({**r,'recall_targets':targets,'budgets':bs})
budget_render=[]
for r in budget_table:
 target='/'.join(f'{t:.2f}' for t in r['recall_targets']);bs=', '.join(r['budgets'])
 if r['status']!='feasible':budget_render.append([target,bs,'No tested fit','—','—','—'])
 else:budget_render.append([target,bs,f"Ours {r['config']}; nprobe {r['nprobe']}, C = {r['C']}",q(r['qps']),rc(r['recall']),mem(r['gpu_peak_mib'])])
stages=[]
for bits,topc,C in [('4','fused','100'),('1','fused','1000'),('1','select','1000')]:
 r=next(r for r in models if r['dataset']=='sift' and r['bits']==bits and r['topc']==topc and r['C']==C and r['nprobe']=='64')
 stages.append(r)
errors=[next(r for r in models if r['dataset']=='sift' and r['bits']==b and r['topc']=='fused' and r['C']==c and r['nprobe']=='64') for b,c in [('8','100'),('4','100'),('1','1000')]]
parts=[h('Completed SIFT1M replay (job 15006097)'),
p('The SIFT replay completed successfully (12:36) with 108 configurations on b11-09, one NVIDIA A40 and 12 CPU threads. All 10,000 queries used batch 128. Its job and the completed DEEP job now supply the validated 216-row combined curation. Candidate throughput includes host query upload and host candidate-ID/approximate-score download; exact FP32 CPU rerank is excluded from that timer. Candidate QPS is the median of five runs after warm-up. Memory is sampled incremental search peak in MiB.'),
h('SIFT fixed nprobe 64 comparison'),
p('Actual recalls are listed; equal nprobe and C do not guarantee exactly identical recall across independently trained indexes.'),
table(['Method','C','Candidate QPS','Actual Recall@10','Peak MiB'],[[r['method'],r['C'],q(r['qps']),rc(r['recall']),mem(r['peak_mib'])] for r in fixed_table]),
p('Candidate-stage speed ratios against the displayed baselines are '+', '.join(f"{r['bits']}-bit {r['topc']}: {num(r,'candidate_speed_ratio'):.3f}×" for r in fixed)+'. The best 1-bit top-C implementation is dataset-dependent: SIFT favors select, while the completed DEEP grid favors fused. These ratios do not establish superiority over every ANN method.'),
h('SIFT budget results across all tested SQ/PQ/Flat/RaBitQ/own configurations'),
p('Budget fractions 1/16, 1/8, 1/4 and 1/2 correspond to '+', '.join(mem(win(.95,b)['budget_mib']) for b in ('1/16','1/8','1/4','1/2'))+' MiB. These are post-hoc sampled-peak filters on the finite nprobe 16/32/64/128 and C = 100/1000 grid, where supported. The absence of a tested fit does not prove global infeasibility.'),
table(['Recall target ≥','Budget / raw','Best tested candidate configuration','QPS','Actual R@10','Peak MiB'],budget_render),
p('At the primary target 0.95, the candidate-stage winner changes from 1-bit fused under the 1/8 budget to 4-bit fused once the 1/4 budget is available. At target 0.90, 1-bit select is best once its workspace fits; at target 0.99, its larger C = 1000 workspace needs the 1/2 budget. Thus the best bit count, selection method and C depend jointly on budget and quality.'),
h('SIFT rerank and model limits'),
p('The following totals at nprobe = 64 cover all 10,000 queries. CPU times use the existing component timer’s median of three calls. Stage sums and ideal overlaps are estimates from separately timed components, not measured sequential end-to-end or pipeline throughput.'),
table(['Ours bits / top-C / C','Candidate ms','CPU rerank ms','Stage-sum estimate QPS','Ideal-overlap estimate QPS'],[[f"{r['bits']} / {r['topc']} / {r['C']}",f"{num(r,'candidate_ms_measured'):.3f}",f"{num(r,'rerank_ms_measured_separately'):.3f}",q(r['component_sum_qps_estimate']),q(r['ideal_overlap_qps_estimate'])] for r in stages]),
p('For example, at target 0.99 and the 1/2 budget, 1-bit select has the highest own candidate median, but 4-bit is favored by both the stage-sum estimate and the ideal-overlap estimate once its much cheaper C = 100 rerank is included. This is a modeling observation, not a measured pipeline comparison.'),
p('At nprobe 64, the CPU-reconstructed list traffic is '+f"{num(errors[0],'cpu_probe_proxy_to_uniform_ratio'):.5f}×"+' uniform. The 8/4/1-bit fused scan-kernel times exceed the uniform streaming model by '+', '.join(f"{num(r,'kernel_time_over_uniform_model'):.3f}×" for r in errors)+', and still exceed the proxy-adjusted model by '+', '.join(f"{num(r,'kernel_time_over_cpu_probe_proxy_model'):.3f}×" for r in errors)+'. List imbalance explains only a small part; metadata, selection, load efficiency and caching remain unseparated. CPU reconstruction is not GPU DRAM counters. The simple model incorrectly favors 1-bit over measured 4-bit candidate stages at roomier SIFT target 0.95 budgets.'),
p('Sources: results/audit_final/manifest.json, fixed_parameter_comparison.csv, global_budget_winners.csv and bandwidth_model.csv; raw selected CSVs are in compare_sift/. Figures and their exact point/summary CSVs are in results/audit_final/figures/. Pipeline correctness, measured end-to-end QPS, P50/P99 latency and full CPU-thread scaling remain outside this completed candidate-search audit.')]
(ROOT/'google_sift_section.html').write_text(document('Completed SIFT1M candidate-search replay',parts))
manifest_sha=hashlib.sha256((ROOT/'manifest.json').read_bytes()).hexdigest()
alloc=manifest['dataset_runs']
job_table=[]
for ds,label,elapsed in [('sift','SIFT1M','12:36'),('deep10m','DEEP10M','26:43')]:
 a=alloc[ds]['allocation'];job_table.append(dict(dataset=label,job_id=int(a['SLURM_JOB_ID']),rows=sum(int(r['rows']) for r in manifest['files'] if r['destination'].startswith(f'compare_{ds}/')),node=a['SLURM_JOB_NODELIST'],cpus=int(a['SLURM_CPUS_PER_TASK']),elapsed=elapsed,gpu_inventory=alloc[ds]['gpu_inventory']))
status=[h('Final audited candidate-search grid completed (216 configurations)'),
p('SIFT job 15006097 and DEEP job 14998177 both completed with exit 0. Dependent CPU postprocessing job 15006098 completed with exit 0 in 3 seconds, validated the full grid and passed numerical analysis. The published curation is results/audit_final/, with manifest input_mode=per_dataset_allocation and 216 rows (108 per dataset). This completion status supersedes earlier queued/running and “final curation pending” checkpoint notes; the previously reported DEEP numerical values are unchanged.'),
table(['Dataset','Completed job','Configuration rows','Node / CPU threads','Elapsed'],[[r['dataset'],r['job_id'],r['rows'],f"{r['node']} / {r['cpus']}",r['elapsed']] for r in job_table]),
p('Within each dataset all methods used the same allocated A40 and 12 CPU threads. Both jobs ran on b11-09, but their physical A40 UUIDs differ and are retained in the manifest; this is not a same-physical-GPU claim across datasets. Failed SIFT job 14998176 and cancelled postprocessing job 14998787 remain excluded historical evidence. The DEEP activation repair is preserved with its unmodified main provenance and before/after proof.'),
p('The server postprocessor explicitly recorded PLOTS SKIPPED because Matplotlib was absent. The three PNG/PDF figures were subsequently generated locally from the curated CSVs: recall_qps, budget_qps and stage_estimates. The figure manifest records the plot-script hash, Matplotlib version and source/output hashes. Candidate QPS is measured; stage-sum and ideal-overlap curves are separately labeled estimates, and each such curve selects its own best tested configuration at each budget/target.'),
p('The completed grid does not mean every original project deliverable is finished. Integrated pipeline correctness, measured end-to-end overlap throughput, batch 1/16 P50/P99 latency, full OpenMP scaling, and unimplemented ANN families remain outstanding. Budget results use sampled search peaks, common minimum recall targets and the finite tested grid. Source manifest SHA-256: '+manifest_sha+'.')]
(ROOT/'google_combined_completion.html').write_text(document('Completed 216-configuration audit status',status))
payload=dict(scope='Final curated216 candidate-search configurations',manifest_sha256=manifest_sha,
 fixed_sift_table=fixed_table,fixed_speed_ratio_rows=fixed,budget_sift_table=budget_table,stage_sift_table=stages,
 model_sift_rows=errors,completion_jobs=job_table,postprocess_job=15006098,postprocess_state='COMPLETED',
 sources=[dict(path=str(ROOT/n),sha256=hashlib.sha256((ROOT/n).read_bytes()).hexdigest()) for n in ('manifest.json','fixed_parameter_comparison.csv','global_budget_winners.csv','bandwidth_model.csv')])
(ROOT/'google_final_table_data.json').write_text(json.dumps(payload,indent=2)+'\n')
print('Generated SIFT7rowfixed/8rowbudget/3rowstage HTML and combinedcompletion HTML+JSON')
