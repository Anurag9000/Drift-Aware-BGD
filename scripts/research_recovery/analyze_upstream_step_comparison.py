#!/usr/bin/env python3
"""Verify pinned-upstream versus algebraically stable BGD step comparison."""
from __future__ import annotations
import json,csv,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 mp=ROOT/'results/research_recovery/calibration_upstream_step_comparison_manifest_20261124.json';m=json.loads(mp.read_text())
 if sha(ROOT/m['worker'])!=m['worker_sha256'] or sha(ROOT/m['shell_runner'])!=m['shell_runner_sha256']: raise SystemExit('runner hash mismatch')
 d=json.loads((ROOT/m['results_json']).read_text()); rows=d['results']; csvrows=list(csv.DictReader((ROOT/m['results_csv']).open(newline='')))
 if len(rows)!=2 or len(csvrows)!=2: raise SystemExit('expected 2 cells')
 for c,r,a in zip(m['cells'],rows,csvrows):
  cp=ROOT/c['config']
  if sha(cp)!=c['config_sha256']: raise SystemExit('config hash mismatch')
  run=ROOT/c['output_dir']; status=json.loads((ROOT/c['status_json']).read_text()); md=json.loads((run/'manifest.json').read_text())
  if status['state']!=r['state']: raise SystemExit('status mismatch')
  ov=md.get('optimizer_step_override',{})
  if ov.get('worker_sha256')!=m['worker_sha256']: raise SystemExit('missing optimizer override provenance')
  if sha(run/'prequential.jsonl')!=r['trace_sha256']: raise SystemExit('trace hash mismatch')
  if sha(run/'environment_truth.jsonl')!=r['truth_sha256']: raise SystemExit('truth hash mismatch')
  if not r['environment_truth_identical']: raise SystemExit('different input source order')
  for k,v in r.items():
   if ('' if v is None else str(v))!=a.get(k,''): raise SystemExit(f'CSV mismatch {k}')
 print('verified both configs, statuses, hashes and equal source streams')
 print(m['results_json']);print(m['results_csv'])
if __name__=='__main__':main()
