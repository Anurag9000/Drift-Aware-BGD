"""Experimental neural Variational Beam Search for an online supervised stream.

Source-aligned VBS *hypothesis architecture*: each parent independently
spawns stay and jump variational posteriors; child ELBO differences define
conditional change probabilities; parent probabilities accumulate; pruning
preserves parent diversity and evaluation mixes the selected predictions.

This is a **PyTorch adaptation to minibatch-level online data**, NOT a
reproduction of the authors' TF1 convolutional/VCL benchmark. The original
trains each candidate on a task chunk for multiple epochs; here a task-free
minibatch is the unit of update. See docs/VBS_REFERENCE_AUDIT.md.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call

from .vbs_beam import (
    branch_log_scores, diverse_beam_indices, normalized_beam_weights,
)


@dataclass
class NeuralHypothesis:
    mean: dict[str, torch.Tensor]
    log_std: dict[str, torch.Tensor]
    log_score: float
    decisions: tuple[int,...]


class NeuralVBS:
    """Single shared-architecture, bounded-beam mean-field neural VBS.

    The fixed global classifier sees input x and supervised label y only.
    No source-domain, task identifier, transition or future sample enters the
    learner. It uses separate explicit torch.Generators for training and
    prediction, including state_dict checkpoint replay.
    """

    def __init__(
        self, model: nn.Module, *, beam_size: int=2,
        broaden_factor: float=2.0, jump_bias: float=0.0,
        prior_std: float=1.0, initial_std: float=0.05,
        learning_rate: float=1e-3, beta: float=1.0,
        train_steps: int=1, train_mc: int=1, predict_mc: int=2,
        evidence_mc: int=1, seed: int=1234,
        discard_fraction: float=1.0/3.0,
        decision_history_limit: int=2000,
    ):
        if (not isinstance(beam_size,int) or isinstance(beam_size,bool)
                or not 1<=beam_size<=8):
            raise ValueError("Neural VBS beam_size must be in [1,8]")
        for key,val in {
            "broaden_factor":broaden_factor,"jump_bias":jump_bias,
            "prior_std":prior_std,"initial_std":initial_std,
            "learning_rate":learning_rate,"beta":beta,
        }.items():
            if isinstance(val,bool) or not isinstance(val,(int,float)) or not math.isfinite(val):
                raise ValueError(f"Invalid neural VBS {key}")
        if (broaden_factor<1 or prior_std<=0 or initial_std<=0 or
                learning_rate<=0 or beta<0):
            raise ValueError("Invalid neural VBS prior or optimization scale")
        for key,val in {
            "train_steps":train_steps,"train_mc":train_mc,
            "predict_mc":predict_mc,"evidence_mc":evidence_mc,"seed":seed,
        }.items():
            if isinstance(val,bool) or not isinstance(val,int) or val < (0 if key=="seed" else 1):
                raise ValueError(f"Invalid neural VBS integer {key}")
        if (isinstance(decision_history_limit,bool) or
                not isinstance(decision_history_limit,int) or
                decision_history_limit<1):
            raise ValueError("VBS decision history limit must be positive")
        if not 0 < discard_fraction < 0.5:
            raise ValueError("Invalid VBS diversity discard fraction")
        if any(isinstance(layer,(nn.Dropout,nn.modules.batchnorm._BatchNorm))
               for layer in model.modules()):
            raise ValueError("Neural VBS requires a deterministic shared classifier")
        if list(model.named_buffers()):
            raise ValueError("Neural VBS currently supports buffer-free networks")
        self.model=model
        self.model.eval()
        self.names=tuple(name for name,p in model.named_parameters() if p.requires_grad)
        if not self.names or len(self.names)!=len(list(model.named_parameters())):
            raise ValueError("Neural VBS needs nonempty all-trainable model parameters")
        self.shapes={name:tuple(p.shape) for name,p in model.named_parameters()}
        self.device=next(model.parameters()).device
        self.beam_size=beam_size
        self.broaden_factor=float(broaden_factor)
        self.jump_bias=float(jump_bias)
        self.prior_std=float(prior_std)
        self.initial_std=float(initial_std)
        self.learning_rate=float(learning_rate)
        self.beta=float(beta)
        self.train_steps=train_steps
        self.train_mc=train_mc
        self.predict_mc=predict_mc
        self.evidence_mc=evidence_mc
        self.discard_fraction=float(discard_fraction)
        self.decision_history_limit=decision_history_limit
        self._initial={n:p.detach().clone() for n,p in model.named_parameters()}
        self.hypotheses: list[NeuralHypothesis]=[]
        self.steps=0
        self.training_backwards=0
        self.training_forwards=0
        self.evidence_forwards=0
        self.prediction_forwards=0
        self.online_prediction_forwards=0
        self.evaluation_forwards=0
        self.train_rng=torch.Generator(device=self.device).manual_seed(seed+11003)
        self.pred_rng=torch.Generator(device=self.device).manual_seed(seed+22009)
        self.eval_rng=torch.Generator(device=self.device).manual_seed(seed+33013)

    def _noise(self, param, rng):
        return torch.randn(
            param.shape, generator=rng, device=param.device,
            dtype=param.dtype)

    def _sample(self, means, log_stds, rng):
        return {n: means[n]+log_stds[n].exp()*self._noise(means[n],rng)
                for n in self.names}

    def _kl(self, means, log_stds, prior_mean, prior_log_std):
        total=None
        for n in self.names:
            d=means[n]-prior_mean[n]
            var_ratio=(2*(log_stds[n]-prior_log_std[n])).exp()
            term=(var_ratio+d.square()*(-2*prior_log_std[n]).exp()
                  -1+2*(prior_log_std[n]-log_stds[n]))*0.5
            total=term.sum() if total is None else total+term.sum()
        return total

    def _candidate(self, parent, jump, x, y):
        # First step: separate broad Gaussian prior centered at zero and
        # a random initialized approximate posterior. Thereafter prior is
        # the parent's *learned* posterior, broadened only for jumps.
        if parent is None:
            prior_mean={n:torch.zeros_like(p) for n,p in self._initial.items()}
            prior_log_std={n:torch.full_like(p,math.log(self.prior_std))
                           for n,p in self._initial.items()}
            init_mean=self._initial
            init_log_std={n:torch.full_like(p,math.log(self.initial_std))
                          for n,p in self._initial.items()}
            decisions=(0,)
        else:
            prior_mean=parent.mean
            scale=math.log(self.broaden_factor) if jump else 0.0
            prior_log_std={n:v+scale for n,v in parent.log_std.items()}
            init_mean=parent.mean
            init_log_std=parent.log_std
            decisions=(parent.decisions+(int(jump),))[-self.decision_history_limit:]
        mean={n:nn.Parameter(v.detach().clone()) for n,v in init_mean.items()}
        log_std={n:nn.Parameter(v.detach().clone()) for n,v in init_log_std.items()}
        optimizer=torch.optim.Adam(
            list(mean.values())+list(log_std.values()), lr=self.learning_rate)
        for _ in range(self.train_steps):
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            for _ in range(self.train_mc):
                weights=self._sample(mean,log_std,self.train_rng)
                logits=functional_call(self.model,weights,(x,))
                ce=F.cross_entropy(logits,y)
                losses.append(ce)
                self.training_forwards+=1
            kl=self._kl(mean,log_std,prior_mean,prior_log_std)
            loss=torch.stack(losses).mean()+self.beta*kl/len(y)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite VBS variational training objective")
            loss.backward()
            optimizer.step()
            # One backward through the average of train_mc sampled forwards.
            # Count ACTUAL backward calls, not forward graph samples.
            self.training_backwards+=1
            with torch.no_grad():
                for v in log_std.values():
                    v.clamp_(min=-12.,max=3.)
        # Source uses the trained candidate's ELBO to compare stay vs jump.
        # Evaluate AFTER adaptation, using a separate recorded evidence budget.
        with torch.no_grad():
            ce=0.0
            for _ in range(self.evidence_mc):
                logits=functional_call(
                    self.model,self._sample(mean,log_std,self.train_rng),(x,))
                ce+=float(F.cross_entropy(logits,y))
                self.evidence_forwards+=1
            kl=float(self._kl(mean,log_std,prior_mean,prior_log_std))
            evidence=-(ce/self.evidence_mc+self.beta*kl/len(y))
        if not math.isfinite(evidence):
            raise FloatingPointError("Nonfinite VBS posterior ELBO evidence")
        hypothesis=NeuralHypothesis(
            {n:v.detach().clone() for n,v in mean.items()},
            {n:v.detach().clone() for n,v in log_std.items()},
            0.0, decisions)
        return hypothesis,evidence

    @torch.no_grad()
    def predict_probs(self,x:torch.Tensor, *, evaluation: bool=False) -> torch.Tensor:
        if x.device!=self.device:
            raise ValueError("VBS input and model device mismatch")
        if x.ndim<2 or x.shape[0]==0:
            raise ValueError("Expected nonempty VBS minibatch")
        if self.hypotheses:
            members=self.hypotheses
            weights=normalized_beam_weights(
                [h.log_score for h in members])
        else:
            initial_log_std={n:torch.full_like(p,math.log(self.initial_std))
                             for n,p in self._initial.items()}
            members=[NeuralHypothesis(self._initial,initial_log_std,0.,())]
            weights=[1.]
        output=None
        rng=self.eval_rng if evaluation else self.pred_rng
        for h,w in zip(members,weights):
            for _ in range(self.predict_mc):
                logits=functional_call(
                    self.model,self._sample(h.mean,h.log_std,rng),(x,))
                probs=F.softmax(logits,dim=-1)
                output=(probs*(w/self.predict_mc) if output is None
                        else output+probs*(w/self.predict_mc))
                self.prediction_forwards+=1
                if evaluation:
                    self.evaluation_forwards+=1
                else:
                    self.online_prediction_forwards+=1
        return output

    def observe(self,x:torch.Tensor,y:torch.Tensor) -> dict:
        if x.device!=self.device or y.device!=self.device:
            raise ValueError("VBS data tensors must match the model device")
        if y.ndim!=1 or len(y)!=len(x) or len(y)==0:
            raise ValueError("VBS requires supervised batch of matching length")
        with torch.no_grad():
            probs=self.predict_probs(x)
            nll=float(-probs.gather(1,y[:,None]).clamp_min(1e-12).log().mean())
            accuracy=float((probs.argmax(1)==y).float().mean())
        parent_scores=[h.log_score for h in self.hypotheses]
        if not self.hypotheses:
            first, evidence = self._candidate(None,0,x,y)
            elbos=[evidence]
            cumulative=[0.0]
            keep=[0]
            self.hypotheses=[first]
        elif self.broaden_factor == 1.0:
            # Authors' neural VBS: diffusion==1 is the VCL-style
            # no-branching control. A jump with identical prior is not
            # an independent change hypothesis and must not be scored.
            updates=[]
            elbos=[]
            for parent in self.hypotheses:
                child,evidence=self._candidate(parent,0,x,y)
                child.log_score=parent.log_score
                elbos.append(evidence)
                updates.append(child)
            cumulative=parent_scores[:]
            keep=list(range(len(updates)))
            self.hypotheses=updates
        else:
            candidates=[]
            elbos=[]
            for parent in self.hypotheses:
                for changed in (0,1):  # source neural: stay BEFORE jump
                    child,evidence=self._candidate(parent,changed,x,y)
                    candidates.append(child)
                    elbos.append(evidence)
            cumulative=branch_log_scores(
                parent_scores,elbos,jump_bias=self.jump_bias)
            keep=diverse_beam_indices(
                cumulative,beam_size=self.beam_size,
                discard_fraction=self.discard_fraction)
            for child,score in zip(candidates,cumulative):
                child.log_score=score
            self.hypotheses=[candidates[i] for i in keep]
        self.steps+=1
        weights=normalized_beam_weights(
            [h.log_score for h in self.hypotheses])
        change_p=sum(w for w,h in zip(weights,self.hypotheses)
                     if h.decisions[-1]==1)
        return {
            "step":self.steps,"prequential_nll":nll,
            "prequential_accuracy":accuracy,
            "beam_size":len(self.hypotheses),
            "change_probability":change_p,
            "top_decisions":list(self.hypotheses[0].decisions),
            "parent_log_scores":parent_scores,
            "candidate_elbos":elbos,
            "candidate_log_scores":cumulative,
            "selected_candidate_indices":keep,
            "beam_log_scores":[h.log_score for h in self.hypotheses],
            "beam_last_jump":[int(h.decisions[-1]) for h in self.hypotheses],
            "candidate_training_backwards":self.training_backwards,
            "candidate_training_forwards":self.training_forwards,
            "candidate_evidence_forwards":self.evidence_forwards,
            "predictive_forwards":self.prediction_forwards,
        }

    def state_dict(self) -> dict:
        return {
            "schema":1,"steps":self.steps,
            "parameters":{
                "beam_size":self.beam_size,"broaden_factor":self.broaden_factor,
                "jump_bias":self.jump_bias,"prior_std":self.prior_std,
                "initial_std":self.initial_std,
                "learning_rate":self.learning_rate,"beta":self.beta,
                "train_steps":self.train_steps,"train_mc":self.train_mc,
                "predict_mc":self.predict_mc,"evidence_mc":self.evidence_mc,
                "discard_fraction":self.discard_fraction,
                "decision_history_limit":self.decision_history_limit,
            },
            "shapes":dict(self.shapes),
            "initial":{n:p.clone() for n,p in self._initial.items()},
            "hypotheses":[{
                "mean":{n:v.clone() for n,v in h.mean.items()},
                "log_std":{n:v.clone() for n,v in h.log_std.items()},
                "log_score":h.log_score,
                "decisions":list(h.decisions),
            } for h in self.hypotheses],
            "rng_train":self.train_rng.get_state(),
            "rng_predict":self.pred_rng.get_state(),
            "rng_eval":self.eval_rng.get_state(),
            "compute":{
                "training_backwards":self.training_backwards,
                "training_forwards":self.training_forwards,
                "evidence_forwards":self.evidence_forwards,
                "prediction_forwards":self.prediction_forwards,
                "online_prediction_forwards":self.online_prediction_forwards,
                "evaluation_forwards":self.evaluation_forwards,
            },
        }

    @torch.no_grad()
    def load_state_dict(self,state:dict) -> None:
        if state.get("schema")!=1 or state.get("parameters")!=self.state_dict()["parameters"]:
            raise ValueError("Neural VBS checkpoint protocol mismatch")
        if state.get("shapes")!=self.shapes:
            raise ValueError("Neural VBS checkpoint architecture mismatch")
        if (not isinstance(state.get("steps"),int) or state["steps"]<0 or
                not isinstance(state.get("hypotheses"),list)):
            raise ValueError("Neural VBS checkpoint invalid steps or hypotheses")
        count=len(state["hypotheses"])
        if (count>self.beam_size or
                (count==0)!=(state["steps"]==0)):
            raise ValueError("Neural VBS checkpoint beam count mismatch")
        def verify_tensors(data):
            if set(data)!=set(self.names):
                raise ValueError("Neural VBS checkpoint parameter keys mismatch")
            result={}
            for n,v in data.items():
                if not isinstance(v,torch.Tensor) or tuple(v.shape)!=self.shapes[n]:
                    raise ValueError("Neural VBS checkpoint tensor shape mismatch")
                if not bool(torch.isfinite(v).all()):
                    raise ValueError("Neural VBS checkpoint nonfinite tensor")
                if v.dtype!=self._initial[n].dtype:
                    raise ValueError("Neural VBS checkpoint tensor dtype mismatch")
                result[n]=v.detach().clone().to(self.device)
            return result
        initial=verify_tensors(state["initial"])
        restored=[]
        for row in state["hypotheses"]:
            mu=verify_tensors(row["mean"])
            log_std=verify_tensors(row["log_std"])
            score=float(row["log_score"])
            decisions=tuple(row["decisions"])
            if (not math.isfinite(score) or
                    len(decisions)!=min(state["steps"],self.decision_history_limit) or
                    any(i not in (0,1) for i in decisions)):
                raise ValueError("Neural VBS checkpoint invalid evidence/decisions")
            restored.append(NeuralHypothesis(mu,log_std,score,decisions))
        compute=state["compute"]
        for key in ("training_backwards","training_forwards",
                    "evidence_forwards","prediction_forwards",
                    "online_prediction_forwards","evaluation_forwards"):
            if not isinstance(compute.get(key),int) or compute[key]<0:
                raise ValueError("Neural VBS checkpoint invalid compute accounting")
        if (compute["prediction_forwards"] !=
                compute["online_prediction_forwards"]+compute["evaluation_forwards"]):
            raise ValueError("Neural VBS checkpoint prediction-cost split mismatch")
        if (compute["training_forwards"] !=
                compute["training_backwards"]*self.train_mc):
            raise ValueError("Neural VBS checkpoint training MC/backward mismatch")
        train_rng=self.train_rng.get_state()
        pred_rng=self.pred_rng.get_state()
        eval_rng=self.eval_rng.get_state()
        # Validate RNG state BEFORE mutating live training state.
        try:
            self.train_rng.set_state(state["rng_train"])
            self.pred_rng.set_state(state["rng_predict"])
            self.eval_rng.set_state(state["rng_eval"])
        except Exception:
            self.train_rng.set_state(train_rng)
            self.pred_rng.set_state(pred_rng)
            self.eval_rng.set_state(eval_rng)
            raise
        self._initial=initial
        self.hypotheses=restored
        self.steps=state["steps"]
        self.training_backwards=compute["training_backwards"]
        self.training_forwards=compute["training_forwards"]
        self.evidence_forwards=compute["evidence_forwards"]
        self.prediction_forwards=compute["prediction_forwards"]
        self.online_prediction_forwards=compute["online_prediction_forwards"]
        self.evaluation_forwards=compute["evaluation_forwards"]
