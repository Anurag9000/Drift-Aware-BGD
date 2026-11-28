"""Update-scale diagnostics for an isolated seed-9707 reproduction; no algorithm edits."""
import os,json,math
from pathlib import Path
import torch
import drift_aware_bgd.training as _training

_LOG=Path(os.environ["BGD_UPDATE_DIAGNOSTIC_LOG"])
_ORIGINAL_STEP=_training.bgd_train_step
_CALL=0

def _tstats(t):
    t=t.detach()
    finite=torch.isfinite(t)
    safe=torch.nan_to_num(t.float(),nan=0.,posinf=0.,neginf=0.)
    return {"max_abs_finite":float(safe.abs().max().item()) if t.numel() else 0.,
            "finite":int(finite.sum().item()),"total":t.numel(),
            "nan":int(torch.isnan(t).sum().item()),"inf":int(torch.isinf(t).sum().item())}

def _groupstats(group):
    return {n:_tstats(v) for n,v in group.items()}

def _step(model,optimizer,x,labels,rng):
    pre={"mean":_groupstats(optimizer.mean),"std":_groupstats(optimizer.std)}
    _ORIGINAL_STEP(model,optimizer,x,labels,rng)
    record={"prediction_call":_CALL,"batch_x":_tstats(x),
            "mean_before":pre["mean"],"std_before":pre["std"],
            "mean_after":_groupstats(optimizer.mean),
            "std_after":_groupstats(optimizer.std),
            "last_gradient":_groupstats(optimizer.last_g)}
    _LOG.parent.mkdir(parents=True,exist_ok=True)
    with _LOG.open("a") as f:
        f.write(json.dumps(record,sort_keys=True)+"\n")
        f.flush()
        os.fsync(f.fileno())

_ORIGINAL_PREDICT=_training.posterior_predict
_ORIGINAL_METRICS=_training.prequential_metrics
_CAPTURE=None

def _predict(model,optimizer,x,rng,samples):
    global _CALL,_CAPTURE
    _CALL+=1
    before=rng.get_state().clone()
    probs=_ORIGINAL_PREDICT(model,optimizer,x,rng,samples)
    after=rng.get_state().clone()
    if not bool(torch.isfinite(probs).all().item()):
        model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        optimizer_state={k:{a:b.detach().cpu().clone() for a,b in v.items()}
                         if isinstance(v,dict) else v for k,v in optimizer.state_dict().items()}
        rng.set_state(before); passes=[]
        try:
            with torch.no_grad():
                for _ in range(samples):
                    eps=optimizer.sample_into_model(rng)
                    logits=model(x)
                    passes.append({"eps":{k:v.detach().cpu().clone() for k,v in eps.items()},
                                   "logits":logits.detach().cpu().clone(),
                                   "probs":torch.softmax(logits,dim=1).detach().cpu().clone()})
        finally:
            optimizer.set_to_mean(); rng.set_state(after)
        _CAPTURE={"call":_CALL,"x":x.detach().cpu().clone(),"p":probs.detach().cpu().clone(),
                  "model":model_state,"optimizer":optimizer_state,"rng_before":before.cpu(),
                  "rng_after":after.cpu(),"passes":passes}
        path=Path(os.environ["BGD_DIAGNOSTIC_FILE"]);path.parent.mkdir(parents=True,exist_ok=True)
        torch.save(_CAPTURE,path)
        print("BGD_DIAGNOSTIC_NONFINITE_PREDICTION",_CALL,flush=True)
    return probs

def _metrics(probs,labels):
    if not bool(torch.isfinite(probs).all().item()) and _CAPTURE is not None:
        _CAPTURE["labels"]=labels.detach().cpu().clone()
        torch.save(_CAPTURE,Path(os.environ["BGD_DIAGNOSTIC_FILE"]))
    return _ORIGINAL_METRICS(probs,labels)

_training.posterior_predict=_predict
_training.prequential_metrics=_metrics
_training.bgd_train_step=_step
