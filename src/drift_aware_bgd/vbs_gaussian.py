"""Source-matched conjugate scalar-Gaussian Variational Beam Search.

The authors' toy experiment has exact conjugate updates and beam-based
change/no-change model selection. This module preserves those equations, with
stable log-sigmoid math and a checkpointable independent hypothesis beam.
It is NOT a port of the authors' neural TensorFlow VBS baseline.
"""
from __future__ import annotations
from dataclasses import dataclass
import math


def _finite(value, name):
    if (not isinstance(value,(float,int)) or isinstance(value,bool) or
            not math.isfinite(value)):
        raise ValueError(f"Nonfinite/non-numeric {name}")
    return float(value)


def _log_sigmoid(x: float) -> float:
    return -math.log1p(math.exp(-x)) if x >= 0 else x-math.log1p(math.exp(x))


def _logsumexp(values):
    m=max(values)
    return m+math.log(sum(math.exp(v-m) for v in values))


@dataclass(frozen=True)
class GaussianHypothesis:
    mean: float
    variance: float
    log_score: float
    decisions: tuple[int,...]


class GaussianVBS:
    """One-dimensional original Gaussian toy VBS with exact beam updates.

    Candidate ordering matches the authors: jump children of all parents
    precede stay children. The authors preallocate dummy beam slots with
    sentinel log score 100; we retain only valid hypotheses and use zero as
    their arbitrary initial common score (no change to relative log scores).
    """

    def __init__(self, *, beam_size: int, noise_std: float, broadening: float,
                 prior_variance: float=9999.0, bias: float=0.0):
        if (isinstance(beam_size,bool) or not isinstance(beam_size,int) or
                beam_size<1):
            raise ValueError("beam_size must be a positive integer")
        self.beam_size=beam_size
        self.noise_std=_finite(noise_std,"noise_std")
        self.broadening=_finite(broadening,"broadening")
        self.prior_variance=_finite(prior_variance,"prior_variance")
        self.bias=_finite(bias,"bias")
        if (self.noise_std<=0 or self.broadening<0 or
                self.prior_variance<=0):
            raise ValueError(
                "Invalid Gaussian VBS noise, broadening or prior variance")
        self.hypotheses: list[GaussianHypothesis]=[]
        self.steps=0

    @property
    def likelihood_variance(self):
        return self.noise_std*self.noise_std

    def _update(self,x,mu_prior,var_prior):
        likelihood=self.likelihood_variance
        mu=(var_prior*x+likelihood*mu_prior)/(var_prior+likelihood)
        var=(var_prior*likelihood)/(var_prior+likelihood)
        elbo=(
            -(var+(mu-x)**2)/(2*likelihood)
            -(var+(mu-mu_prior)**2)/(2*var_prior)
            +(math.log(var)-math.log(likelihood)-math.log(var_prior))/2
        )
        return mu,var,elbo

    def observe(self, observation: float) -> tuple[GaussianHypothesis,...]:
        x=_finite(observation,"observation")
        if self.steps==0:
            mu,var,_=self._update(x,0.0,self.prior_variance)
            self.hypotheses=[GaussianHypothesis(mu,var,0.0,(1,))]
        else:
            jumps=[]
            stays=[]
            for parent in self.hypotheses:
                broadened=parent.variance+self.broadening
                jump_mu=(self.prior_variance*parent.mean/
                         (self.prior_variance+broadened))
                jump_var=1/(1/broadened+1/self.prior_variance)
                mu_jump,var_jump,elbo_jump=self._update(x,jump_mu,jump_var)
                mu_stay,var_stay,elbo_stay=self._update(
                    x,parent.mean,parent.variance)
                log_odds=elbo_jump-elbo_stay+self.bias
                jumps.append(GaussianHypothesis(
                    mu_jump,var_jump,
                    parent.log_score+_log_sigmoid(log_odds),
                    parent.decisions+(1,)))
                stays.append(GaussianHypothesis(
                    mu_stay,var_stay,
                    parent.log_score+_log_sigmoid(-log_odds),
                    parent.decisions+(0,)))
            self.hypotheses=sorted(
                jumps+stays,key=lambda h:-h.log_score)[:self.beam_size]
        self.steps+=1
        return tuple(self.hypotheses)

    def change_probability(self) -> float:
        if not self.hypotheses:
            raise RuntimeError("No VBS observation processed")
        z=_logsumexp([h.log_score for h in self.hypotheses])
        return sum(
            math.exp(h.log_score-z) for h in self.hypotheses
            if h.decisions[-1]==1)

    def posterior_predictive_log_prob(self, observation: float) -> float:
        x=_finite(observation,"observation")
        if not self.hypotheses:
            var=self.prior_variance+self.likelihood_variance
            return (-0.5*math.log(2*math.pi*var)-x*x/(2*var))
        z=_logsumexp([h.log_score for h in self.hypotheses])
        components=[]
        for h in self.hypotheses:
            var=h.variance+self.likelihood_variance
            components.append(
                h.log_score-z-0.5*math.log(2*math.pi*var)
                -(x-h.mean)**2/(2*var))
        return _logsumexp(components)

    def state_dict(self) -> dict:
        return {
            "schema":1,"steps":self.steps,"beam_size":self.beam_size,
            "noise_std":self.noise_std,"broadening":self.broadening,
            "prior_variance":self.prior_variance,"bias":self.bias,
            "hypotheses":[
                {"mean":h.mean,"variance":h.variance,
                 "log_score":h.log_score,"decisions":list(h.decisions)}
                for h in self.hypotheses],
        }

    def load_state_dict(self, state: dict) -> None:
        for field in (
                "beam_size","noise_std","broadening","prior_variance","bias"):
            if state.get(field)!=getattr(self,field):
                raise ValueError(f"VBS checkpoint {field} mismatch")
        if (state.get("schema")!=1 or
                not isinstance(state.get("steps"),int) or
                state["steps"]<0 or
                not isinstance(state.get("hypotheses"),list)):
            raise ValueError("Invalid VBS checkpoint schema/state")
        steps=state["steps"]
        incoming=[]
        for row in state["hypotheses"]:
            mu=_finite(row["mean"],"mean")
            var=_finite(row["variance"],"variance")
            score=_finite(row["log_score"],"log_score")
            decisions=tuple(row["decisions"])
            if (var<=0 or len(decisions)!=steps or
                    any(d not in (0,1) for d in decisions)):
                raise ValueError("Malformed VBS posterior/decision history")
            incoming.append(GaussianHypothesis(mu,var,score,decisions))
        if len(incoming)>self.beam_size or bool(incoming)!=(steps>0):
            raise ValueError("Invalid VBS checkpoint active beam")
        self.hypotheses=incoming
        self.steps=steps
