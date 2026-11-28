#!/usr/bin/env python3
"""Recompute and verify the saved initialization x posterior-RNG factorial."""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'results/research_recovery/calibration_rng_component_factorial_manifest_20261124_v2.json'
STATUS=ROOT/'results/research_recovery/calibration_diagnostics/rng_component_factorial_status_v2_20261124.csv'
def main():
 manifest=json.loads(MANIFEST.read_text())
 runner=ROOT/manifest['runner']
 assert hashlib.sha256(runner.read_bytes()).hexdigest()==manifest['runner_sha256']
 rows=[]
 status=list(csv.DictReader(STATUS.open()))
 if len(status)!=4: raise SystemExit('expected four terminal rows')
 for s,c in zip(status,manifest['cells']):
  cfg=ROOT/c['config']; assert hashlib.sha256(cfg.read_bytes()).hexdigest()==c['config_sha256']
  run=ROOT/c['output_dir']; trace=run/'prequential.jsonl'; failure=run/'failure.json'
  records=[json.loads(line) for line in trace.read_text().splitlines() if line.strip()] if trace.exists() else []
  failed=failure.exists(); info=json.loads(failure.read_text()) if failed else {}
  rows.append({'initialization_seed':int(s['initialization_seed']),'posterior_rng_seed':int(s['posterior_rng_seed']),'state':s['state'],'run_exit':s['run_exit'],'validation_exit':s['validation_exit'],'completed_steps':info.get('completed_steps',len(records)),'failure_type':info.get('type'),'error':info.get('error') or s['error'] or None,'mean_prequential_nll':sum(float(r['prequential_nll']) for r in records)/len(records) if records else None,'last_prequential_nll':float(records[-1]['prequential_nll']) if records else None,'last_posterior_kl':float(records[-1]['posterior_kl']) if records else None,'trace_records':len(records),'trace_sha256':hashlib.sha256(trace.read_bytes()).hexdigest() if trace.exists() else None,'run_dir':str(run.relative_to(ROOT))})
 result={'schema':'drift-aware-bgd-calibration-rng-component-factorial-results-v1','classification':'exploratory instrumented diagnostic; cannot pass registered calibration','manifest':'results/research_recovery/calibration_rng_component_factorial_manifest_20261124_v2.json','fixed':manifest['fixed'],'design':manifest['factors'],'results':rows,'interpretation':'Under fixed stream seed 9706, initialization 9707 with posterior RNG 9706 passed, and initialization 9706 with posterior RNG 9707 passed; only the 9707/9707 combination failed. This indicates an interaction in this tested 2x2. It does not establish a general failure probability or pass official calibration. Runtime RNG overrides are fully described and hashed in the manifest.'}
 saved=json.loads((ROOT/'results/research_recovery/calibration_rng_component_factorial_results_20261124.json').read_text())
 if result!=saved: raise SystemExit('saved JSON differs from recomputed evidence')
 csv_rows=list(csv.DictReader((ROOT/'results/research_recovery/calibration_rng_component_factorial_results_20261124.csv').open()))
 if len(csv_rows)!=4: raise SystemExit('expected four CSV rows')
 for e,a in zip(rows,csv_rows):
  for k,v in e.items():
   if ('' if v is None else str(v))!=a.get(k,''): raise SystemExit(f'CSV mismatch {k}')
 print('verified 4 cells; states:',', '.join(r['state'] for r in rows))
 print('results/research_recovery/calibration_rng_component_factorial_results_20261124.json')
 print('results/research_recovery/calibration_rng_component_factorial_results_20261124.csv')
if __name__=='__main__': main()
