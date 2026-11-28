#!/usr/bin/env python3
"""Recompute/verify the exploratory stationary training x transform seed 2x2."""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/'results/research_recovery/calibration_diagnostics'
CELLS=[
 (9706,109706,'stationary_cross_global9706_stream9706'),
 (9706,109707,'stationary_global9706_train9706_transform109707'),
 (9707,109706,'stationary_global9706_train9707_transform109706'),
 (9707,109707,'stationary_global9706_train9707_transform109707_factorial20261124'),
]
def main():
 rows=[]
 for train,transform,name in CELLS:
  run=RUNS/name; trace=run/'prequential.jsonl'; failure=run/'failure.json'
  if not trace.is_file(): raise SystemExit(f'missing trace: {trace}')
  records=[json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
  failed=failure.is_file(); fail=json.loads(failure.read_text()) if failed else {}
  rows.append({'global_seed':9706,'training_seed':train,'transformation_seed':transform,
   'state':'failed' if failed else 'completed_validated',
   'last_step':fail.get('completed_steps',records[-1]['step'] if records else None),
   'trace_records':len(records),'failure_type':fail.get('type'),'error':fail.get('error'),
   'final_posterior_kl':float(records[-1]['posterior_kl']) if records else None,
   'mean_prequential_nll':sum(float(r['prequential_nll']) for r in records)/len(records) if records else None,
   'trace_sha256':hashlib.sha256(trace.read_bytes()).hexdigest(),
   'run_dir':str(run.relative_to(ROOT))})
 by_train={}
 for row in rows: by_train.setdefault(row['training_seed'],set()).add(row['trace_sha256'])
 result={'schema':'drift-aware-bgd-calibration-stream-factorial-results-v1',
  'classification':'exploratory diagnostic only; cannot pass official calibration',
  'manifest':'results/research_recovery/calibration_stream_factorial_completion_manifest_20261124.json',
  'fixed':{'global_seed':9706,'mean_eta':1.0,'std_init':0.06,'batch_size':128,'mc_samples':10,
           'detector_enabled':False,'diffusion':'none','stream':'stationary TaskFreeStream'},
  'design':{'training_seed_levels':[9706,9707],'transformation_seed_levels':[109706,109707],'cells':4},
  'results':rows,'trace_identity_by_training_seed':{str(k):len(v)==1 for k,v in by_train.items()},
  'interpretation_limit':'One global seed and one 1000-step stationary audit. Transformation seed has no observed effect on exact trace within either training-seed level; both train=9707 cells fail and both train=9706 cells pass. This associates the observed outcome with training-seed-controlled stream order under these conditions but does not identify general failure probability or decompose every RNG source.'}
 out=ROOT/'results/research_recovery/calibration_stream_factorial_results_20261124.json'
 stored=json.loads(out.read_text())
 if result != stored:
  def diff(a,b,path=''):
   if isinstance(a,dict) and isinstance(b,dict):
    for k in sorted(set(a)|set(b)):
     if k not in a or k not in b: print('DIFF',path+'/'+k,'missing'); continue
     diff(a[k],b[k],path+'/'+k)
   elif isinstance(a,list) and isinstance(b,list):
    if len(a)!=len(b): print('DIFF',path,'length',len(a),len(b))
    for i,(x,y) in enumerate(zip(a,b)): diff(x,y,path+f'/{i}')
   elif a != b: print('DIFF',path,repr(a),repr(b))
  diff(result,stored)
  raise SystemExit('stored JSON differs from recomputed evidence')
 csv_path=out.with_suffix('.csv')
 with csv_path.open(newline='') as f: saved=list(csv.DictReader(f))
 if len(saved)!=4: raise SystemExit('stored CSV does not contain four cells')
 for expected,actual in zip(rows,saved):
  for key in expected:
   if ('' if expected[key] is None else str(expected[key]))!=str(actual.get(key,'')): raise SystemExit(f'CSV mismatch {key}: {expected[key]} != {actual.get(key)}')
 print(f'verified {len(rows)} factorial cells; traces identical by training seed: {result["trace_identity_by_training_seed"]}')
 print(out); print(csv_path)
if __name__=='__main__': main()
