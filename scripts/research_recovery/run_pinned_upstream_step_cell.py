#!/usr/bin/env python3
"""Run one stream with the pinned upstream BGD step method."""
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
 fd,tmp=tempfile.mkstemp(dir=str(path.parent),prefix=path.name+'.')
 with os.fdopen(fd,'w') as f: json.dump(obj,f,indent=2); f.write('\n')
 os.replace(tmp,path)
def main():
 mp=ROOT/sys.argv[1]; i=int(sys.argv[2]); m=json.loads(mp.read_text()); c=m['cells'][i]
 if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=m['worker_sha256']: raise SystemExit('worker hash mismatch')
 cp=ROOT/c['config']
 if hashlib.sha256(cp.read_bytes()).hexdigest()!=c['config_sha256']: raise SystemExit('config hash mismatch')
 sp=ROOT/c['status_json']
 if sp.exists(): raise SystemExit('refusing overwrite '+str(sp))
 cfg=RunConfig.load(cp); orig_stream=training.TaskFreeStream; orig_step=OriginalBGDAdapter.step
 q=int(c['queue_order_seed']); mix=int(c['within_batch_mix_seed'])
 class SeparatedStream(orig_stream):
  def __init__(self,stream_cfg,images,labels):
   super().__init__(stream_cfg,images,labels)
   self.queues=[DomainQueue(len(labels),q+7919*d) for d in range(stream_cfg.num_domains)]
   self.mix_generator=torch.Generator().manual_seed(mix+34871)
 @torch.no_grad()
 def pinned_step(self):
  if self.mc_taken!=self.cfg.mc_samples: raise RuntimeError('wrong MC count')
  for name,_ in self.parameters: self.last_g[name].copy_(self.acc_g[name]/self.mc_taken)
  self._upstream.step()
  for (name,_),group in zip(self.parameters,self._upstream.param_groups):
   self.acc_g[name]=group['grad_sum']; self.acc_h[name]=group['grad_mul_eps_sum']
  self.mc_taken=0; self._bind_storage(); self.assert_finite(); self.set_to_mean()
  return None
 training.TaskFreeStream=SeparatedStream; OriginalBGDAdapter.step=pinned_step
 run_exit='NA'; val_exit='NA'; state='failed'; error=''
 try:
  training.train_run(cfg,data_root='data',download=False,eval_split='validation'); run_exit=0
  run=ROOT/c['output_dir']; p=run/'manifest.json'; md=json.loads(p.read_text())
  md['optimizer_step_override']={'implementation':'pinned upstream BGD.step','upstream_commit':m['upstream_commit'],'source_sha1':'35c83810d6a29abd9cf987e387ead5920981ef98','queue_order_seed':q,'within_batch_mix_seed':mix,'worker':'scripts/research_recovery/run_pinned_upstream_step_cell.py','worker_sha256':m['worker_sha256'],'classification':'exploratory numeric implementation comparison; not the registered adapter path'}
  p.write_text(json.dumps(md,indent=2)+'\n')
  v=validate_run(run); val_exit=0 if v.get('valid') and v.get('source_code_matches_current') else 1
  state='completed_validated' if val_exit==0 else 'validation_failed'
  if val_exit: error=json.dumps(v.get('problems',[]))
 except Exception as e:
  error=f'{type(e).__name__}: {e}'; traceback.print_exc()
  if run_exit=='NA': run_exit=1
  if val_exit=='NA' and run_exit==0: val_exit=1
 finally: training.TaskFreeStream=orig_stream; OriginalBGDAdapter.step=orig_step
 atomic(sp,{'queue_order_seed':q,'within_batch_mix_seed':mix,'run_dir':c['output_dir'],'run_exit':run_exit,'validation_exit':val_exit,'state':state,'error':error or None})
 print(json.dumps({'queue':q,'state':state,'run_exit':run_exit,'validation_exit':val_exit}),flush=True)
if __name__=='__main__': main()
