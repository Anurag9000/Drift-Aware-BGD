"""Tiny deterministic CPU FOO-VB training+checkpoint smoke; never a scientific run."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from drift_aware_bgd.foo_vb_matrix import MatrixFOOVB
from drift_aware_bgd.provenance import source_fingerprint


def _model() -> torch.nn.Module:
    return torch.nn.Sequential(
        torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="results/foo_vb_matrix_smoke")
    parser.add_argument("--steps",type=int,default=4)
    args=parser.parse_args(argv)
    if args.steps < 2:
        raise ValueError("At least two steps required for checkpoint replay")
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    fingerprint=source_fingerprint()
    report_path=out/"report.json"
    if report_path.exists():
        previous=json.loads(report_path.read_text())
        if previous.get("source_fingerprint") != fingerprint:
            raise RuntimeError("FOO-VB smoke directory belongs to another code revision")
        raise FileExistsError("FOO-VB smoke report already exists; use a new directory")

    torch.manual_seed(451)
    model=_model()
    opt=MatrixFOOVB(model, mc_samples=2,alpha=0.5,eta=1.0)
    generator=torch.Generator().manual_seed(452)
    x=0.3*torch.randn(8,3,generator=torch.Generator().manual_seed(453))
    y=torch.randint(0,2,(8,),generator=torch.Generator().manual_seed(454))
    def step(m, o, gen):
        for _ in range(o.mc_samples):
            eps=o.sample_into_model(gen)
            m.zero_grad(set_to_none=True)
            loss=F.cross_entropy(m(x),y,reduction="mean")
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite FOO-VB smoke loss")
            loss.backward()
            o.accumulate(eps,len(y))
        o.step()
        return float(loss.detach())

    losses=[]
    checkpoint=None
    for i in range(args.steps):
        losses.append(step(model,opt,generator))
        if i==0:
            checkpoint={
                "model":copy.deepcopy(model.state_dict()),
                "optimizer":copy.deepcopy(opt.state_dict()),
                "rng_state":generator.get_state().clone(),
            }
    original=opt.copy_posterior()
    replay_model=_model()
    replay=MatrixFOOVB(replay_model,mc_samples=2,alpha=0.5,eta=1.0)
    replay_model.load_state_dict(checkpoint["model"])
    replay.load_state_dict(checkpoint["optimizer"])
    replay_rng=torch.Generator().manual_seed(0)
    replay_rng.set_state(checkpoint["rng_state"])
    replay_losses=[]
    for i in range(1,args.steps):
        replay_losses.append(step(replay_model,replay,replay_rng))
    for name, layer in original.items():
        for key in ("mean","a","b"):
            torch.testing.assert_close(
                layer[key],replay.copy_posterior()[name][key],atol=0,rtol=0)
    result={
        "status":"passed",
        "scope":"synthetic CPU matrix FOO-VB smoke; NOT scientific baseline",
        "steps":args.steps,"mc_samples":2,
        "losses":losses,"resume_losses":replay_losses,
        "source_fingerprint":fingerprint,
        "posterior":opt.posterior_summary(),
        "resume_exact":True,
    }
    report_path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    main()
