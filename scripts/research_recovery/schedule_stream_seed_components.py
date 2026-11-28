#!/usr/bin/env python3
from __future__ import annotations
import json,subprocess,time,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
M=ROOT/'results/research_recovery/calibration_stream_seed_components_manifest_20261124.json'
L=ROOT/'results/research_recovery/calibration_diagnostics/stream_seed_components_scheduler.jsonl'
PY=ROOT/'.venv/bin/python'
def free(): return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
def log(**x):
 with L.open('a') as f: f.write(json.dumps({'time':time.time(),**x})+'\n'); f.flush()
def main():
 m=json.loads(M.read_text()); w=ROOT/m['worker']
 if hashlib.sha256(w.read_bytes()).hexdigest()!=m['worker_sha256']: raise RuntimeError('worker hash mismatch')
 if L.exists(): raise SystemExit('refusing overwrite '+str(L))
 per=m['resource_admission']['per_job_estimate_mib']; reserve=m['resource_admission']['reserved_free_headroom_mib']; q=list(range(len(m['cells']))); running={}; done=[]
 log(action='start',queued=len(q),free_mib=free())
 while q or running:
  admitted=False
  while q and free()>=per+reserve:
   i=q.pop(0); c=m['cells'][i]; lp=ROOT/'results/research_recovery/calibration_diagnostics'/f'streamcomp_cell_{i:02d}.log'
   f=lp.open('w'); proc=subprocess.Popen([str(PY),str(w),str(M.relative_to(ROOT)),str(i)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
   running[proc.pid]=(proc,i,f); log(action='launch',index=i,pid=proc.pid,free_before_mib=free())
   time.sleep(3); log(action='memory_sample',index=i,pid=proc.pid,free_mib=free()); admitted=True
  for pid,(proc,i,f) in list(running.items()):
   rc=proc.poll()
   if rc is not None: f.close(); running.pop(pid); done.append((i,rc)); log(action='finish',index=i,pid=pid,exit_code=rc,free_mib=free())
  if running and not admitted: time.sleep(2)
 log(action='terminal',done=len(done),queued=len(q),failures=sum(rc!=0 for _,rc in done),free_mib=free())
 print(json.dumps({'done':len(done),'failures':sum(rc!=0 for _,rc in done),'free_mib':free()}))
if __name__=='__main__': main()
