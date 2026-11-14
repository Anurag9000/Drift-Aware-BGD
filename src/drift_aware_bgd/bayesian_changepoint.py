"""Bayesian run-length change detector for passive prequential-NLL replay.

This is a clearly named predictive-reset Bayesian mixture detector, not
a claim of exact reproduction of an external BOCPD implementation.
Unlike a constant-hazard update that uses identical predictive density
for both reset and growth (yielding trivial instant reset mass), the
reset branch scores the observation under a frozen prior predictive.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class NormalInverseGamma:
    mean: float
    kappa: float
    alpha: float
    beta: float

    def predictive_logpdf(self, x: float) -> float:
        nu=2.*self.alpha
        scale2=self.beta*(self.kappa+1.)/(self.alpha*self.kappa)
        if not 0<scale2<math.inf:
            raise FloatingPointError("Invalid Student-t predictive scale")
        z2=(x-self.mean)**2/scale2
        return (math.lgamma((nu+1.)/2.)-math.lgamma(nu/2.)
                -.5*math.log(nu*math.pi*scale2)
                -(nu+1.)/2.*math.log1p(z2/nu))

    def updated(self,x: float) -> "NormalInverseGamma":
        new_kappa=self.kappa+1.
        return NormalInverseGamma(
            mean=(self.kappa*self.mean+x)/new_kappa,
            kappa=new_kappa,
            alpha=self.alpha+.5,
            beta=self.beta+.5*self.kappa/new_kappa*(x-self.mean)**2)


@dataclass(frozen=True)
class RunHypothesis:
    length: int
    probability: float
    posterior: NormalInverseGamma


class BayesianPredictiveReset:
    """Constant-hazard change posterior with bounded run-length hypotheses.

    Every value must be an already committed *pre-update* surprise; hidden
    source IDs, task-change labels and future observations are never inputs.
    """

    def __init__(self, *, hazard: float=.01, threshold: float=.5,
                 prior_mean: float=1.0, prior_kappa: float=1.,
                 prior_alpha: float=2., prior_beta: float=1.,
                 max_hypotheses: int=256, cooldown: int=30):
        values=(hazard,threshold,prior_mean,prior_kappa,prior_alpha,prior_beta)
        if any(isinstance(x,bool) or not isinstance(x,(int,float)) or
               not math.isfinite(x) for x in values):
            raise ValueError("Bayesian change-detector parameters must be finite")
        if not (0<hazard<1 and 0<threshold<1 and
                prior_kappa>0 and prior_alpha>0 and prior_beta>0):
            raise ValueError("Invalid predictive-reset Bayesian prior or thresholds")
        if (isinstance(max_hypotheses,bool) or not isinstance(max_hypotheses,int)
                or max_hypotheses<2 or
                isinstance(cooldown,bool) or not isinstance(cooldown,int)
                or cooldown<0):
            raise ValueError("Invalid hypothesis bound or cooldown")
        self.hazard=float(hazard)
        self.threshold=float(threshold)
        self.prior=NormalInverseGamma(
            float(prior_mean),float(prior_kappa),
            float(prior_alpha),float(prior_beta))
        self.max_hypotheses=max_hypotheses
        self.cooldown=cooldown
        self.count=0
        self.last_alarm=-10**12
        self.active=False
        self.change_probability=0.
        self.hypotheses=[RunHypothesis(0,1.,self.prior)]

    def _policy(self):
        return (self.hazard,self.threshold,
                self.prior.mean,self.prior.kappa,
                self.prior.alpha,self.prior.beta,
                self.max_hypotheses,self.cooldown)

    def update(self, value: float) -> bool:
        if (isinstance(value,bool) or
                not isinstance(value,(int,float)) or
                not math.isfinite(value)):
            raise ValueError("Nonfinite Bayesian prequential surprise")
        x=float(value)
        self.count+=1
        prior_logpdf=self.prior.predictive_logpdf(x)
        if not math.isfinite(prior_logpdf):
            raise FloatingPointError("Nonfinite Bayesian reset predictive density")
        # Latent switch variable: prior predictive for a brand-new regime;
        # continuation predictive under each previous regime hypothesis.
        cp_log=math.log(self.hazard)+prior_logpdf
        old=[math.log(max(h.probability,1e-300)) +
             math.log1p(-self.hazard)+
             h.posterior.predictive_logpdf(x)
             for h in self.hypotheses]
        if any(not math.isfinite(y) for y in old):
            raise FloatingPointError("Nonfinite Bayesian continuation density")
        denominator=max(cp_log,*old)
        normalizer=denominator+math.log(
            math.exp(cp_log-denominator)+
            sum(math.exp(y-denominator) for y in old))
        cp_prob=math.exp(cp_log-normalizer)
        children=[RunHypothesis(0,cp_prob,self.prior.updated(x))]
        for hypothesis,logw in zip(self.hypotheses,old):
            children.append(RunHypothesis(
                hypothesis.length+1,math.exp(logw-normalizer),
                hypothesis.posterior.updated(x)))
        # Always retain the reset branch and prune only continuation tails.
        # Renormalization makes this an explicit bounded approximation.
        if len(children)>self.max_hypotheses:
            growth=sorted(children[1:],
                          key=lambda p:(-p.probability,p.length))
            children=[children[0]]+growth[:self.max_hypotheses-1]
        total=sum(h.probability for h in children)
        if not math.isfinite(total) or total<=0:
            raise FloatingPointError("Degenerate Bayesian run-length weights")
        self.hypotheses=[
            RunHypothesis(h.length,h.probability/total,h.posterior)
            for h in sorted(children,key=lambda h:h.length)]
        self.change_probability=self.hypotheses[0].probability
        now=self.change_probability>=self.threshold
        alarm=now and not self.active and self.count-self.last_alarm>self.cooldown
        self.active=now
        if alarm:
            self.last_alarm=self.count
        return alarm

    def state_dict(self) -> dict:
        return {
            "policy":self._policy(),
            "count":self.count,
            "last_alarm":self.last_alarm,
            "active":self.active,
            "change_probability":self.change_probability,
            "hypotheses":[
                {"length":h.length,"probability":h.probability,
                 "posterior":vars(h.posterior)}
                for h in self.hypotheses],
        }

    def load_state_dict(self,state: dict) -> None:
        if tuple(state["policy"])!=self._policy():
            raise ValueError("Bayesian change-point checkpoint policy mismatch")
        rebuilt=[]
        for entry in state["hypotheses"]:
            posterior=NormalInverseGamma(**entry["posterior"])
            if (any(not math.isfinite(v) for v in vars(posterior).values()) or
                    posterior.kappa<=0 or posterior.alpha<=0 or
                    posterior.beta<=0):
                raise ValueError("Invalid saved Bayesian posterior parameters")
            prob=float(entry["probability"])
            length=entry["length"]
            if (isinstance(length,bool) or not isinstance(length,int) or
                    length<0 or not math.isfinite(prob) or prob<0):
                raise ValueError("Invalid Bayesian checkpoint hypothesis")
            rebuilt.append(RunHypothesis(length,prob,posterior))
        total=sum(h.probability for h in rebuilt)
        if (not rebuilt or len(rebuilt)>self.max_hypotheses or
                len({h.length for h in rebuilt})!=len(rebuilt) or
                abs(total-1.)>1e-6):
            raise ValueError("Invalid normalized Bayesian run-length posterior")
        self.hypotheses=sorted(rebuilt,key=lambda h:h.length)
        self.count=int(state["count"])
        self.last_alarm=int(state["last_alarm"])
        self.active=bool(state["active"])
        self.change_probability=float(state["change_probability"])
