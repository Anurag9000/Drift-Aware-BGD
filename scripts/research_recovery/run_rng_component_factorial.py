#!/usr/bin/env python3
"""Run an exploratory init-seed x posterior-MC-RNG factorial, preserving source defaults."""
from __future__ import annotations
import csv, hashlib, json, traceback
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'results/research_recovery/calibration_rng_component_factorial_manifest_20261124_v2.json'
STATUS=ROOT/'results/research_recovery/calibration_diagnostics/rng_component_factorial_status_v2_20261124.csv'
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd import training
from drift_aware_bgd.experiments import validate_run

def main():
 manifest=json.loads(MANIFEST.read_text())
 if STATUS.exists(): raise SystemExit(f'refusing overwrite {STATUS}')
 with STATUS.open('w',newline='') as f:
  w=csv.writer(f); w.writerow(['initialization_seed','posterior_rng_seed','run_dir','run_exit','validation_exit','state','error'])
 for cell in manifest['cells']:
  config_path=ROOT/cell['config']
  if hashlib.sha256(config_path.read_bytes()).hexdigest()!=cell['config_sha256']:
   raise SystemExit(f'config hash mismatch: {config_path}')
  cfg=RunConfig.load(config_path)
  init_seed=int(cell['initialization_seed']); posterior_seed=int(cell['posterior_rng_seed'])
  original_construct=training.construct_reference_mlp
  original_generator=training._make_generator
  def construct_override(model_config):
   # The configured global seed still initializes data and Python/NumPy state;
   # reseed Torch immediately before constructing the original model.
   torch.manual_seed(init_seed)
   if torch.cuda.is_available(): torch.cuda.manual_seed_all(init_seed)
   model=original_construct(model_config)
   # Restore one shared non-initialization global RNG state for all cells.
   torch.manual_seed(int(cfg.seed))
   if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(cfg.seed))
   return model
  def generator_override(device, seed):
   offset=int(seed)-int(cfg.seed)
   return original_generator(device,posterior_seed+offset)
  training.construct_reference_mlp=construct_override
  training._make_generator=generator_override
  run_exit=validation_exit='NA'; state='failed'; error=''
  try:
   result=training.train_run(cfg,data_root='data',download=False,eval_split='validation')
   run_exit=0
   run=ROOT/cell['output_dir']
   mpath=run/'manifest.json'
   md=json.loads(mpath.read_text())
   md['external_rng_override']={'initialization_seed':init_seed,'posterior_rng_seed':posterior_seed,'runner':str(Path(__file__).resolve().relative_to(ROOT)),'runner_sha256':manifest['runner_sha256'],'classification':'exploratory diagnostic; override is outside RunConfig and does not pass calibration'}
   mpath.write_text(json.dumps(md,indent=2)+'\n')
   verdict=validate_run(run)
   validation_exit=0 if verdict.get('valid') and verdict.get('source_code_matches_current') else 1
   state='completed_validated' if validation_exit==0 else 'validation_failed'
   if validation_exit: error=json.dumps(verdict.get('problems',[]))
  except Exception as exc:
   error=f'{type(exc).__name__}: {exc}'
   traceback.print_exc()
   if run_exit=='NA': run_exit=1
   if validation_exit=='NA' and run_exit==0: validation_exit=1
  finally:
   training.construct_reference_mlp=original_construct
   training._make_generator=original_generator
  with STATUS.open('a',newline='') as f:
   csv.writer(f).writerow([init_seed,posterior_seed,cell['output_dir'],run_exit,validation_exit,state,error])
  print(f'init={init_seed} posterior_rng={posterior_seed} state={state} run_exit={run_exit} validation_exit={validation_exit}',flush=True)
if __name__=='__main__': main()
