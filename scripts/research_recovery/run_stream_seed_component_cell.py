#!/usr/bin/env python3
"""One queue-order x within-batch-mix diagnostic cell."""
from __future__ import annotations
import hashlib,json,sys,traceback,tempfile,os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd import training
from drift_aware_bgd.data import DomainQueue
from drift_aware_bgd.experiments import validate_run

def atomic_json(path,payload):
 path.parent.mkdir(parents=True,exist_ok=True); fd,tmp=tempfile.mkstemp(dir=str(path.parent),prefix=path.name+'.')
 with os.fdopen(fd,'w') as f: json.dump(payload,f,indent=2); f.write('\n')
 os.replace(tmp,path)
def main():
 manifest_path=ROOT/sys.argv[1]; idx=int(sys.argv[2]); m=json.loads(manifest_path.read_text()); c=m['cells'][idx]
 if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=m['worker_sha256']: raise SystemExit('worker hash mismatch')
 cp=ROOT/c['config']
 if hashlib.sha256(cp.read_bytes()).hexdigest()!=c['config_sha256']: raise SystemExit('config hash mismatch')
 status=ROOT/c['status_json']
 if status.exists(): raise SystemExit(f'refusing overwrite {status}')
 cfg=RunConfig.load(cp); orig=training.TaskFreeStream
 queue_seed=int(c['queue_order_seed']); mix_seed=int(c['within_batch_mix_seed'])
 class StreamWithSeparatedSeeds(orig):
  def __init__(self,stream_cfg,images,labels):
   super().__init__(stream_cfg,images,labels)
   self.queues=[DomainQueue(len(labels),queue_seed+7919*d) for d in range(stream_cfg.num_domains)]
   self.mix_generator=torch.Generator().manual_seed(mix_seed+34871)
 training.TaskFreeStream=StreamWithSeparatedSeeds
 run_exit='NA'; validation_exit='NA'; state='failed'; error=''
 try:
  training.train_run(cfg,data_root='data',download=False,eval_split='validation')
  run_exit=0; run=ROOT/c['output_dir']; mp=run/'manifest.json'; md=json.loads(mp.read_text())
  md['external_stream_override']={'queue_order_seed':queue_seed,'within_batch_mix_seed':mix_seed,'worker':'scripts/research_recovery/run_stream_seed_component_cell.py','worker_sha256':m['worker_sha256'],'classification':'exploratory runtime stream-seed separation; not a registered calibration condition'}
  mp.write_text(json.dumps(md,indent=2)+'\n')
  v=validate_run(run); validation_exit=0 if v.get('valid') and v.get('source_code_matches_current') else 1
  state='completed_validated' if validation_exit==0 else 'validation_failed'
  if validation_exit: error=json.dumps(v.get('problems',[]))
 except Exception as e:
  error=f'{type(e).__name__}: {e}'; traceback.print_exc()
  if run_exit=='NA': run_exit=1
  if validation_exit=='NA' and run_exit==0: validation_exit=1
 finally: training.TaskFreeStream=orig
 result={'queue_order_seed':queue_seed,'within_batch_mix_seed':mix_seed,'run_dir':c['output_dir'],'run_exit':run_exit,'validation_exit':validation_exit,'state':state,'error':error or None}
 atomic_json(status,result); print(json.dumps(result),flush=True)
if __name__=='__main__': main()
