"""Diagnostic-only hook to capture the first non-finite posterior prediction.
Replays prediction samples after saving RNG state, then restores the generator.
"""
import os
from pathlib import Path
import torch
import drift_aware_bgd.training as _training

_TARGET = Path(os.environ["BGD_DIAGNOSTIC_FILE"])
_ORIGINAL_PREDICT = _training.posterior_predict
_ORIGINAL_METRICS = _training.prequential_metrics
_CALL = 0
_CAPTURE = None

def _cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu(v) for v in obj)
    return obj

def _stats(value):
    t = value.detach()
    finite = torch.isfinite(t)
    safe = torch.nan_to_num(t.float(), nan=0.0, posinf=0.0, neginf=0.0)
    return {"shape": list(t.shape), "finite": int(finite.sum().item()),
            "total": t.numel(), "nan": int(torch.isnan(t).sum().item()),
            "posinf": int(torch.isposinf(t).sum().item()),
            "neginf": int(torch.isneginf(t).sum().item()),
            "finite_absmax": float(safe.abs().max().item()) if t.numel() else 0.0}

def _predict(model, optimizer, x, rng, samples):
    global _CALL, _CAPTURE
    _CALL += 1
    rng_before = rng.get_state().clone()
    probs = _ORIGINAL_PREDICT(model, optimizer, x, rng, samples)
    rng_after = rng.get_state().clone()
    if not bool(torch.isfinite(probs).all().item()):
        model_state = _cpu(model.state_dict())
        optimizer_state = _cpu(optimizer.state_dict())
        rng.set_state(rng_before)
        sampled = []
        try:
            with torch.no_grad():
                for _ in range(samples):
                    eps = optimizer.sample_into_model(rng)
                    logits = model(x)
                    sampled.append({"eps": _cpu(eps), "logits": _cpu(logits),
                                    "probabilities": _cpu(torch.softmax(logits, dim=1))})
        finally:
            optimizer.set_to_mean()
            rng.set_state(rng_after)
        _CAPTURE = {"call": _CALL, "input": _cpu(x),
                    "probability_mean": _cpu(probs),
                    "probability_stats": _stats(probs), "input_stats": _stats(x),
                    "model_state_at_mean": model_state,
                    "optimizer_state": optimizer_state,
                    "prediction_rng_before": _cpu(rng_before),
                    "prediction_rng_after": _cpu(rng_after),
                    "sampled_forward_passes": sampled}
        _TARGET.parent.mkdir(parents=True, exist_ok=True)
        torch.save(_CAPTURE, _TARGET)
        print("BGD_DIAGNOSTIC_NONFINITE_PREDICTION", _CALL,
              _CAPTURE["probability_stats"], flush=True)
    return probs

def _metrics(probs, labels):
    if not bool(torch.isfinite(probs).all().item()) and _CAPTURE is not None:
        _CAPTURE["labels"] = _cpu(labels)
        _CAPTURE["labels_stats"] = _stats(labels)
        torch.save(_CAPTURE, _TARGET)
    return _ORIGINAL_METRICS(probs, labels)

_training.posterior_predict = _predict
_training.prequential_metrics = _metrics
