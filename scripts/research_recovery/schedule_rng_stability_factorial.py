#!/usr/bin/env python3
"""VRAM-admit queued stability cells, refilling slots as workers finish."""
from __future__ import annotations
import json,subprocess,sys,time,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'results/research_recovery/calibration_stability_rng_10seed_manifest_20261124.json'
LOG=ROOT/'results/research_recovery/calibration_diagnostics/rng_stability_10seed_scheduler.jsonl'
PY=ROOT/'.venv/bin/python'
WORKER=ROOT/'scripts/research_recovery/run_rng_component_worker.py'
def free_mib():
 out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()
 if len(out)!=1: raise RuntimeError('expected exactly one GPU memory reading')
 return int(out[0])
def event(**kw):
 with LOG.open('a') as f: f.write(json.dumps({'time':time.time(),**kw})+'\n'); f.flush()
def main():
 m=json.loads(MANIFEST.read_text())
 if hashlib_sha(WORKER)!=m['worker_sha256']: raise RuntimeError('worker code hash changed')
 if LOG.exists(): raise SystemExit('refusing overwrite scheduler log')
 per=int(m['resource_admission']['per_job_admission_estimate_mib']); reserve=int(m['resource_admission']['reserved_free_headroom_mib'])
 queue=[i for i,c in enumerate(m['cells']) if c['launch']]
 running={}; done=[]
 event(action='start',queued=len(queue),free_mib=free_mib(),per_job_estimate_mib=per,reserved_headroom_mib=reserve)
 while queue or running:
  launched=False
  while queue:
   free=free_mib()
   if free < per+reserve: break
   i=queue.pop(0); cell=m['cells'][i]
   cmd=[str(PY),str(WORKER),str(MANIFEST.relative_to(ROOT)),str(i)]
   log_path=ROOT/'results/research_recovery/calibration_diagnostics'/f'rng10seed_cell_{i:02d}.log'
   with log_path.open('w') as log: proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
   running[proc.pid]=(proc,i,log_path); event(action='launch',index=i,pid=proc.pid,training_seed=cell['training_seed'],init_seed=cell['initialization_seed'],posterior_seed=cell['posterior_rng_seed'],free_before_mib=free,free_after_start_mib=None)
   time.sleep(3); after=free_mib(); event(action='admission_snapshot',index=i,pid=proc.pid,free_mib=after); launched=True
  for pid,(proc,i,log_path) in list(running.items()):
   rc=proc.poll()
   if rc is not None:
    running.pop(pid); done.append((i,rc)); event(action='finish',index=i,pid=pid,exit_code=rc,free_mib=free_mib())
  if running and not launched: time.sleep(2)
  elif not running and queue: time.sleep(2)
 event(action='terminal',done=len(done),queued=len(queue),failures=sum(rc!=0 for _,rc in done),free_mib=free_mib())
 print(json.dumps({'done':len(done),'failures':sum(rc!=0 for _,rc in done),'free_mib':free_mib()}))
def hashlib_sha(path):
 import hashlib
 return hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=='__main__': main()
