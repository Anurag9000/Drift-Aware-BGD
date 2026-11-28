#!/usr/bin/env python3
"""Verify exact replay and saved gradient/posterior forensic traces."""
from __future__ import annotations
import json,hashlib,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 m=json.loads((ROOT/'results/research_recovery/calibration_bgd_step_forensic_manifest_20261124.json').read_text())
 if sha(ROOT/m['worker'])!=m['worker_sha256']: raise SystemExit('worker hash mismatch')
 if sha(ROOT/m['shell_runner'])!=m['shell_runner_sha256']: raise SystemExit('shell runner hash mismatch')
 d=json.loads((ROOT/m['results_json']).read_text()); steps=list(csv.DictReader((ROOT/m['steps_csv']).open(newline='')))
 if len(d['cells'])!=2 or not steps: raise SystemExit('forensic result rows missing')
 for c,status in zip(m['cells'],d['cells']):
  cp=ROOT/c['config']
  if sha(cp)!=c['config_sha256']: raise SystemExit('config hash mismatch')
  run=ROOT/c['output_dir']; side=run/'bgd_step_forensics.jsonl'; trace=run/'prequential.jsonl'
  if sha(side)!=status['step_forensics_sha256'] or sha(trace)!=status['trace_sha256']: raise SystemExit('trace hash mismatch')
  state=json.loads((ROOT/c['status_json']).read_text())
  if state['state']!=status['state']: raise SystemExit('status mismatch')
 for cmp in d['trace_comparisons']:
  if not all(cmp['byte_identical'].values()): raise SystemExit('instrumented replay is not byte-identical')
 formal=json.loads((ROOT/'results/research_recovery/calibration_failure_20261124.json').read_text())
 if formal['stage_state']!='FAILED_GATE': raise SystemExit('formal calibration state changed')
 print('verified forensic sidecars, run statuses, exact trace replay and unchanged FAILED_GATE')
 print(m['results_json']);print(m['steps_csv'])
if __name__=='__main__':main()
