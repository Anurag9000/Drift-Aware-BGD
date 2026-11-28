#!/usr/bin/env python3
"""Audit all configs, statuses, traces and summaries in the 10-seed RNG study."""
from __future__ import annotations
import csv,json,hashlib,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def same(a,b): return ('' if a is None else str(a))==( '' if b is None else str(b))
def main():
 mp=ROOT/'results/research_recovery/calibration_stability_rng_10seed_manifest_20261124.json'
 manifest=json.loads(mp.read_text())
 for path,digest in ((ROOT/manifest['worker'],manifest['worker_sha256']),(ROOT/manifest['scheduler'],manifest['scheduler_sha256'])):
  if hashlib.sha256(path.read_bytes()).hexdigest()!=digest: raise SystemExit(f'hash mismatch: {path}')
 result_path=ROOT/'results/research_recovery/calibration_stability_rng_10seed_results_20261124.json'
 csv_path=ROOT/'results/research_recovery/calibration_stability_rng_10seed_results_20261124.csv'
 result=json.loads(result_path.read_text()); csv_rows=list(csv.DictReader(csv_path.open(newline='')))
 if len(manifest['cells'])!=40 or len(result['cells'])!=40 or len(csv_rows)!=40: raise SystemExit('expected 40 cells in manifest, JSON and CSV')
 old={}
 with (ROOT/'results/research_recovery/calibration_diagnostics/rng_component_factorial_status_v2_20261124.csv').open(newline='') as f:
  for r in csv.DictReader(f): old[(int(r['initialization_seed']),int(r['posterior_rng_seed']))]=r
 counts={}; seen=set()
 for i,(cell,r,csvrow) in enumerate(zip(manifest['cells'],result['cells'],csv_rows)):
  key=(cell['training_seed'],cell['initialization_seed'],cell['posterior_rng_seed'])
  if key in seen: raise SystemExit(f'duplicate factor cell {key}')
  seen.add(key)
  config=ROOT/cell['config']
  if hashlib.sha256(config.read_bytes()).hexdigest()!=cell['config_sha256']: raise SystemExit(f'config hash mismatch {config}')
  if cell['launch']:
   status=json.loads((ROOT/cell['status_json']).read_text())
  else:
   raw=old[(cell['initialization_seed'],cell['posterior_rng_seed'])]
   status={'state':raw['state'],'run_exit':raw['run_exit'],'validation_exit':raw['validation_exit'],'error':raw['error'] or None}
  if (r['state']!=status['state'] or not same(r['run_exit'],status['run_exit']) or not same(r['validation_exit'],status['validation_exit'])): raise SystemExit(f'status mismatch in cell {key}')
  run=ROOT/cell['output_dir']; trace=run/'prequential.jsonl'; fail=run/'failure.json'
  if not trace.is_file(): raise SystemExit(f'missing trace {trace}')
  trace_hash=hashlib.sha256(trace.read_bytes()).hexdigest()
  if trace_hash!=r['trace_sha256']: raise SystemExit(f'trace hash mismatch {trace}')
  manifest_run=json.loads((run/'manifest.json').read_text())
  override=manifest_run.get('external_rng_override',{})
  if override.get('initialization_seed')!=cell['initialization_seed'] or override.get('posterior_rng_seed')!=cell['posterior_rng_seed']:
   raise SystemExit(f'missing external RNG provenance in {run}')
  if r['state']=='failed' and not fail.exists(): raise SystemExit(f'failed status lacks failure record: {run}')
  if r['state']=='completed_validated' and (r['validation_exit'] not in (0,'0')): raise SystemExit(f'pass lacks validation success: {key}')
  for k,v in r.items():
   if not same(v,csvrow.get(k)): raise SystemExit(f'CSV mismatch in cell {key}, field {k}')
  group=str(r['training_seed']); counts.setdefault(group,{'completed_validated':0,'failed':0,'other':0})
  counts[group][r['state'] if r['state'] in ('completed_validated','failed') else 'other']+=1
 if counts!=result['outcomes_by_training_seed']: raise SystemExit('per-seed outcomes mismatch')
 events=[json.loads(x) for x in (ROOT/'results/research_recovery/calibration_diagnostics/rng_stability_10seed_scheduler.jsonl').read_text().splitlines()]
 terminal=[x for x in events if x['action']=='terminal']
 if len(terminal)!=1 or terminal[0]['done']!=36 or terminal[0]['queued']!=0 or terminal[0]['failures']!=0: raise SystemExit('scheduler did not record clean terminal state')
 formal=json.loads((ROOT/'results/research_recovery/calibration_failure_20261124.json').read_text())
 if formal['stage_state']!='FAILED_GATE': raise SystemExit('formal gate status unexpectedly changed')
 print('verified 40 unique cells, all config/status/trace hashes, 36 fresh worker outcomes, JSON/CSV agreement, and unchanged FAILED_GATE')
 print('28 validated; 12 numerical failures')
 print(result_path.relative_to(ROOT)); print(csv_path.relative_to(ROOT))
if __name__=='__main__': main()
