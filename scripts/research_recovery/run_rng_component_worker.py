#!/usr/bin/env python3
"""One isolated cell for the exploratory training/init/posterior-RNG factorial."""
from __future__ import annotations
import hashlib,json,sys,traceback,os,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd import training
from drift_aware_bgd.experiments import validate_run

def atomic_json(path,payload):
 path.parent.mkdir(parents=True,exist_ok=True)
 fd,tmp=tempfile.mkstemp(prefix=path.name+'.',dir=str(path.parent))
 with os.fdopen(fd,'w') as f: json.dump(payload,f,indent=2); f.write('\n')
 os.replace(tmp,path)
def main():
 manifest_path=ROOT/sys.argv[1]; index=int(sys.argv[2])
 manifest=json.loads(manifest_path.read_text()); cell=manifest['cells'][index]
 status_path=ROOT/cell['status_json']
 if status_path.exists(): raise SystemExit(f'refusing overwrite {status_path}')
 config_path=ROOT/cell['config']
 if hashlib.sha256(config_path.read_bytes()).hexdigest()!=cell['config_sha256']:
  raise SystemExit(f'config hash mismatch {config_path}')
 if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=manifest['worker_sha256']:
  raise SystemExit('worker hash mismatch')
 cfg=RunConfig.load(config_path)
 init_seed=int(cell['initialization_seed']); posterior_seed=int(cell['posterior_rng_seed'])
 original_construct=training.construct_reference_mlp; original_generator=training._make_generator
 def construct_override(model_config):
  torch.manual_seed(init_seed)
  if torch.cuda.is_available(): torch.cuda.manual_seed_all(init_seed)
  model=original_construct(model_config)
  torch.manual_seed(int(cfg.seed))
  if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(cfg.seed))
  return model
 def generator_override(device,seed):
  return original_generator(device,posterior_seed+(int(seed)-int(cfg.seed)))
 training.construct_reference_mlp=construct_override; training._make_generator=generator_override
 run_exit='NA'; validation_exit='NA'; state='failed'; error=''
 try:
  training.train_run(cfg,data_root='data',download=False,eval_split='validation')
  run_exit=0
  run=ROOT/cell['output_dir']; mpath=run/'manifest.json'
  md=json.loads(mpath.read_text())
  md['external_rng_override']={'initialization_seed':init_seed,'posterior_rng_seed':posterior_seed,'worker':'scripts/research_recovery/run_rng_component_worker.py','worker_sha256':manifest['worker_sha256'],'classification':'exploratory only; runtime override is not in RunConfig and cannot pass registered calibration'}
  mpath.write_text(json.dumps(md,indent=2)+'\n')
  verdict=validate_run(run)
  validation_exit=0 if verdict.get('valid') and verdict.get('source_code_matches_current') else 1
  state='completed_validated' if validation_exit==0 else 'validation_failed'
  if validation_exit: error=json.dumps(verdict.get('problems',[]))
 except Exception as exc:
  error=f'{type(exc).__name__}: {exc}'; traceback.print_exc()
  if run_exit=='NA': run_exit=1
  if validation_exit=='NA' and run_exit==0: validation_exit=1
 finally:
  training.construct_reference_mlp=original_construct; training._make_generator=original_generator
 payload={'initialization_seed':init_seed,'posterior_rng_seed':posterior_seed,'training_seed':cell['training_seed'],'transformation_seed':cell['transformation_seed'],'run_dir':cell['output_dir'],'run_exit':run_exit,'validation_exit':validation_exit,'state':state,'error':error or None}
 atomic_json(status_path,payload)
 print(json.dumps(payload),flush=True)
if __name__=='__main__': main()
