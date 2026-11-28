"""Training-only instrumentation; no evaluator truth or heldout data."""
import math
import torch

@torch.no_grad()
def snapshot(model):
    return {n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}

@torch.no_grad()
def update_statistics(model,opt,before,batch_size):
    delta2=sum(float((p.detach().double()-before[n].double()).square().sum())
               for n,p in model.named_parameters() if n in before)
    grad2=sum(float(g.detach().double().square().sum()) for g in opt.last_g.values())
    # PointOptimizer uses mean CE gradients. BGD's last_g is summed when configured.
    scale=batch_size if opt.cfg.optimizer=="bgd" and opt.cfg.gradient_reduction=="sum" else 1
    delta, grad=math.sqrt(delta2),math.sqrt(grad2)/scale
    if not math.isfinite(delta+grad):
        raise FloatingPointError("Nonfinite Track B update statistic")
    return {"track_b_update_l2":delta,"track_b_mean_gradient_l2":grad,
            "track_b_sgd_lr_proxy":delta/grad if grad>0 else None}
