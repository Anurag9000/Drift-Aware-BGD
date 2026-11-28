#!/usr/bin/env python3
"""Run one upstream-step cell paired with the 10-stream adapter factorial."""
from __future__ import annotations
import hashlib,json,os,sys,tempfile,traceback
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
from drift_aware_bgd.config import RunConfig
from drift_aware_bgd import training
from drift_aware_bgd.upstream_adapter import OriginalBGDAdapter
from drift_aware_bgd.experiments import validate_run

def atomic(path,payload):
 path.parent.mkdir(parents=True,exist_ok=True)
 fd,tmp=tempfile.mkstemp(prefix=path.name+".",dir=str(path.parent))
 with os.fdopen(fd,"w") as f: json.dump(payload,f,indent=2);f.write("\n")
 os.replace(tmp,path)
def main():
 mp=ROOT/sys.argv[1];idx=int(sys.argv[2]);m=json.loads(mp.read_text());c=m["cells"][idx]
 if hashlib.sha256(Path(__file__).read_bytes()).hexdigest()!=m["worker_sha256"]:raise SystemExit("worker hash mismatch")
 cp=ROOT/c["config"]
 if hashlib.sha256(cp.read_bytes()).hexdigest()!=c["config_sha256"]:raise SystemExit("config hash mismatch")
 sp=ROOT/c["status_json"]
 if sp.exists():raise SystemExit("refusing overwrite "+str(sp))
 cfg=RunConfig.load(cp);init_seed=int(c["initialization_seed"]);posterior_seed=int(c["posterior_rng_seed"])
 old_construct=training.construct_reference_mlp;old_generator=training._make_generator;old_step=OriginalBGDAdapter.step
 def construct_override(model_config):
  torch.manual_seed(init_seed)
  if torch.cuda.is_available():torch.cuda.manual_seed_all(init_seed)
  model=old_construct(model_config)
  torch.manual_seed(int(cfg.seed))
  if torch.cuda.is_available():torch.cuda.manual_seed_all(int(cfg.seed))
  return model
 def generator_override(device,seed):
  return old_generator(device,posterior_seed+(int(seed)-int(cfg.seed)))
 @torch.no_grad()
 def pinned_step(self):
  if self.mc_taken!=self.cfg.mc_samples:raise RuntimeError("wrong MC count")
  for name,_ in self.parameters:self.last_g[name].copy_(self.acc_g[name]/self.mc_taken)
  self._upstream.step()
  for (name,_),group in zip(self.parameters,self._upstream.param_groups):
   self.acc_g[name]=group["grad_sum"];self.acc_h[name]=group["grad_mul_eps_sum"]
  self.mc_taken=0;self._bind_storage();self.assert_finite();self.set_to_mean()
  return None
 training.construct_reference_mlp=construct_override;training._make_generator=generator_override;OriginalBGDAdapter.step=pinned_step
 run_exit="NA";validation_exit="NA";state="failed";error=""
 try:
  training.train_run(cfg,data_root="data",download=False,eval_split="validation");run_exit=0
  run=ROOT/c["output_dir"];mpath=run/"manifest.json";md=json.loads(mpath.read_text())
  md["optimizer_step_override"]={"implementation":"pinned upstream BGD.step","upstream_commit":m["upstream_commit"],"source_sha1":m["upstream_source_sha1"],"worker":"scripts/research_recovery/run_pinned_upstream_rng_cell.py","worker_sha256":m["worker_sha256"],"classification":"exploratory matched numerical implementation comparison; not registered calibration"}
  md["external_rng_override"]={"initialization_seed":init_seed,"posterior_rng_seed":posterior_seed,"worker":"scripts/research_recovery/run_pinned_upstream_rng_cell.py","worker_sha256":m["worker_sha256"],"classification":"matched to existing adapter factorial cell"}
  mpath.write_text(json.dumps(md,indent=2)+"\n")
  v=validate_run(run);validation_exit=0 if v.get("valid") and v.get("source_code_matches_current") else 1
  state="completed_validated" if validation_exit==0 else "validation_failed"
  if validation_exit:error=json.dumps(v.get("problems",[]))
 except Exception as e:
  error=f"{type(e).__name__}: {e}";traceback.print_exc()
  if run_exit=="NA":run_exit=1
  if validation_exit=="NA" and run_exit==0:validation_exit=1
 finally:
  training.construct_reference_mlp=old_construct;training._make_generator=old_generator;OriginalBGDAdapter.step=old_step
 atomic(sp,{"training_seed":c["training_seed"],"initialization_seed":init_seed,"posterior_rng_seed":posterior_seed,"run_dir":c["output_dir"],"run_exit":run_exit,"validation_exit":validation_exit,"state":state,"error":error or None})
 print(json.dumps({"training_seed":c["training_seed"],"state":state,"run_exit":run_exit,"validation_exit":validation_exit}),flush=True)
if __name__=="__main__":main()
