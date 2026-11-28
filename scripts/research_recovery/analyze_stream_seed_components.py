#!/usr/bin/env python3
"""Verify the four queue-order by within-batch-mix diagnostic cells."""
from __future__ import annotations
import json,csv,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
 m=json.loads((ROOT/'results/research_recovery/calibration_stream_seed_components_manifest_20261124.json').read_text())
 if hashlib.sha256((ROOT/m['worker']).read_bytes()).hexdigest()!=m['worker_sha256']: raise SystemExit('worker hash mismatch')
 if hashlib.sha256((ROOT/m['scheduler']).read_bytes()).hexdigest()!=m['scheduler_sha256']: raise SystemExit('scheduler hash mismatch')
 result=json.loads((ROOT/m['results_json']).read_text()); rows=result['results']
 csvrows=list(csv.DictReader((ROOT/m['results_csv']).open(newline='')))
 if len(rows)!=4 or len(csvrows)!=4: raise SystemExit('expected four cells')
 for c,r,a in zip(m['cells'],rows,csvrows):
  cp=ROOT/c['config']
  if hashlib.sha256(cp.read_bytes()).hexdigest()!=c['config_sha256']: raise SystemExit('config hash mismatch')
  run=ROOT/c['output_dir']; trace=run/'prequential.jsonl'; status=json.loads((ROOT/c['status_json']).read_text())
  md=json.loads((run/'manifest.json').read_text()); override=md.get('external_stream_override',{})
  if override.get('worker_sha256')!=m['worker_sha256']: raise SystemExit('missing stream override provenance')
  if hashlib.sha256(trace.read_bytes()).hexdigest()!=r['trace_sha256']: raise SystemExit('trace hash mismatch')
  if status['state']!=r['state']: raise SystemExit('state mismatch')
  for k,v in r.items():
   if ('' if v is None else str(v))!=a.get(k,''): raise SystemExit(f'CSV mismatch {k}')
 scheduler=[json.loads(x) for x in (ROOT/m['scheduler_log']).read_text().splitlines()]
 terminal=[x for x in scheduler if x['action']=='terminal']
 if len(terminal)!=1 or terminal[0]['done']!=4 or terminal[0]['failures']!=0: raise SystemExit('scheduler terminal mismatch')
 print('verified four cells, config/status/trace hashes, validation states, scheduler receipt')
 print(m['results_json']); print(m['results_csv'])
if __name__=='__main__': main()
