"""Capture pinned original BGD adapter curvature and posterior scale growth."""
import json,os
from pathlib import Path
import torch
from drift_aware_bgd.upstream_adapter import OriginalBGDAdapter
_LOG=Path(os.environ["BGD_CURVATURE_DIAGNOSTIC_LOG"])
_ORIGINAL=OriginalBGDAdapter.step
def _stats(x):
 x=x.detach();f=torch.isfinite(x);s=torch.nan_to_num(x.float(),nan=0.,posinf=0.,neginf=0.)
 return {"finite":int(f.sum().item()),"n":x.numel(),"nan":int(torch.isnan(x).sum().item()),
  "inf":int(torch.isinf(x).sum().item()),"min_finite":float(s.min().item()) if x.numel() else 0.,
  "max_finite":float(s.max().item()) if x.numel() else 0.,"max_abs_finite":float(s.abs().max().item()) if x.numel() else 0.}
def _step(self):
 count=max(1,int(self.mc_taken));layers={};before={}
 for name,_ in self.parameters:
  h=self.acc_h[name]/count;z=self.std[name]*h/2;log_gain=-torch.asinh(z)
  before[name]=self.std[name].clone()
  layers[name]={"h":_stats(h),"z":_stats(z),"log_std_gain":_stats(log_gain),
   "negative_h":int((h<0).sum().item()),"negative_z":int((z<0).sum().item()),
   "std_before":_stats(before[name])}
 error=None
 try:result=_ORIGINAL(self)
 except Exception as exc:error=type(exc).__name__+": "+str(exc);result=None
 for name,_ in self.parameters:
  layers[name]["std_after"]=_stats(self.std[name]);layers[name]["mean_after"]=_stats(self.mean[name])
  layers[name]["std_growth_fraction"]=float((self.std[name]>before[name]).float().mean().item())
 record={"mc_taken_before":count,"layers":layers,"exception":error}
 _LOG.parent.mkdir(parents=True,exist_ok=True)
 with _LOG.open("a") as f:f.write(json.dumps(record,sort_keys=True)+"\n");f.flush();os.fsync(f.fileno())
 if error:raise FloatingPointError(error)
 return result
OriginalBGDAdapter.step=_step
