#!/usr/bin/env python3
"""Instrument BGD step inputs/outputs for the exact queue-order replay."""
from __future__ import annotations
import json,sys,hashlib,traceback,os,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd import training
from drift_aware_bgd.data import DomainQueue
from drift_aware_bgd.upstream_adapter import OriginalBGDAdapter
from drift_aware_bgd.experiments import validate_run

def atomic(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True); fd,tmp=tempfile.mkstemp(dir=str(path.parent),prefix=path.name+'.')
 with os.fdopen(fd,'w') as f: json.dump(obj,f,indent=2); f.write('\n')
 os.replace(tmp,path)
def stats(t):
 x=t.detach()
 return {'finite':bool(torch.isfinite(x).all().item()),'nonfinite_count':int((~torch.isfinite(x)).sum().item()),'rms':float(x.double().square().mean().sqrt().item()),'max_abs':float(x.abs().max().item()),'min':float(x.min().item()),'max':float(x.max().item())}
def main():
 mp=ROOT/sys.argv[1]; idx=int(sys.argv[2]); m=json.loads(mp.read_text()); c=m['cells'][idx]
 if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=m['worker_sha256']: raise SystemExit('worker hash mismatch')
 cp=ROOT/c['config']
 if hashlib.sha256(cp.read_bytes()).hexdigest()!=c['config_sha256']: raise SystemExit('config hash mismatch')
 sp=ROOT/c['status_json']
 if sp.exists(): raise SystemExit('refusing overwrite '+str(sp))
 cfg=RunConfig.load(cp); orig_stream=training.TaskFreeStream; orig_step=OriginalBGDAdapter.step
 q=int(c['queue_order_seed']); mix=int(c['within_batch_mix_seed']); forensic_path=ROOT/c['output_dir']/'bgd_step_forensics.jsonl'
 class SeparatedStream(orig_stream):
  def __init__(self,stream_cfg,images,labels):
   super().__init__(stream_cfg,images,labels)
   self.queues=[DomainQueue(len(labels),q+7919*d) for d in range(stream_cfg.num_domains)]
   self.mix_generator=torch.Generator().manual_seed(mix+34871)
 @torch.no_grad()
 def forensic_step(self):
  mc=max(1,int(self.mc_taken)); before={n:{'mean':v.detach().clone(),'std':self.std[n].detach().clone()} for n,v in self.mean.items()}
  grad={n:stats(v/mc) for n,v in self.acc_g.items()}; grad_eps={n:stats(v/mc) for n,v in self.acc_h.items()}
  record={'step':len(self._forensic_records)+1,'mc_taken':self.mc_taken,'mean_gradient':grad,'epsilon_gradient':grad_eps,'posterior_before':{n:{'mean':stats(v['mean']),'std':stats(v['std'])} for n,v in before.items()}}
  try:
   result=orig_step(self)
   record['step_ok']=True
  except Exception as e:
   record['step_ok']=False; record['step_error']=f'{type(e).__name__}: {e}'
   record['posterior_after']={n:{'mean':stats(self.mean[n]),'std':stats(self.std[n])} for n in self.mean}
   with forensic_path.open('a') as f: f.write(json.dumps(record)+'\n'); f.flush()
   self._forensic_records.append(record)
   raise
  record['posterior_after']={n:{'mean':stats(self.mean[n]),'std':stats(self.std[n])} for n in self.mean}
  record['mean_delta']={n:stats(self.mean[n]-before[n]['mean']) for n in self.mean}
  with forensic_path.open('a') as f: f.write(json.dumps(record)+'\n'); f.flush()
  self._forensic_records.append(record)
  return result
 OriginalBGDAdapter._forensic_records=[]
 training.TaskFreeStream=SeparatedStream; OriginalBGDAdapter.step=forensic_step
 run_exit='NA'; validation_exit='NA'; state='failed'; error=''
 try:
  training.train_run(cfg,data_root='data',download=False,eval_split='validation'); run_exit=0
  run=ROOT/c['output_dir']; p=run/'manifest.json'; md=json.loads(p.read_text())
  md['step_forensic_instrumentation']={'worker':'scripts/research_recovery/run_bgd_step_forensic_cell.py','worker_sha256':m['worker_sha256'],'queue_order_seed':q,'within_batch_mix_seed':mix,'classification':'read-only diagnostics around optimizer step; cannot pass calibration'}
  p.write_text(json.dumps(md,indent=2)+'\n')
  v=validate_run(run); validation_exit=0 if v.get('valid') and v.get('source_code_matches_current') else 1
  state='completed_validated' if validation_exit==0 else 'validation_failed'
  if validation_exit: error=json.dumps(v.get('problems',[]))
 except Exception as e:
  error=f'{type(e).__name__}: {e}'; traceback.print_exc()
  if run_exit=='NA': run_exit=1
  if validation_exit=='NA' and run_exit==0: validation_exit=1
 finally:
  training.TaskFreeStream=orig_stream; OriginalBGDAdapter.step=orig_step
  OriginalBGDAdapter._forensic_records=[]
 atomic(sp,{'queue_order_seed':q,'within_batch_mix_seed':mix,'run_dir':c['output_dir'],'run_exit':run_exit,'validation_exit':validation_exit,'state':state,'error':error or None})
 print(json.dumps({'state':state,'run_exit':run_exit,'validation_exit':validation_exit,'forensics':str(forensic_path.relative_to(ROOT))}),flush=True)
if __name__=='__main__': main()
