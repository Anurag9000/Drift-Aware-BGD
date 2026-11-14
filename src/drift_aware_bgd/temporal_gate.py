"""Causal temporal control of WHEN existing BGD process variance is injected.

This is a scalar time-filter on the DETECTOR's already observed volatility,
not a change to BGD, posterior gate geometry or hidden environment
semantics. Every state transition is checkpointed for deterministic replay.
"""
from __future__ import annotations

import math

from .config import DiffusionConfig


class TemporalVolatilityGate:
    MODES={"identity","ema","delay","hysteresis","burst"}

    def __init__(self,cfg:DiffusionConfig):
        cfg.validate()
        self.cfg=cfg
        self.steps=0
        self.ema=0.
        self.delay_queue: list[float]=[]
        self.active=False
        self.armed=True
        self.burst_remaining=0
        self.last_output=0.

    def observe(self,volatility:float)->float:
        """Only V_t and state from t-1 or earlier can influence Q_t."""
        if (isinstance(volatility,bool) or
                not isinstance(volatility,(int,float)) or
                not math.isfinite(volatility) or
                not 0<=volatility<=1):
            raise ValueError("Temporal gate requires causal bounded volatility")
        v=float(volatility)
        self.steps+=1
        mode=self.cfg.temporal_gate
        if mode=="identity":
            out=v
        elif mode=="ema":
            decay=self.cfg.temporal_ema_decay
            self.ema=decay*self.ema+(1-decay)*v
            out=self.ema
        elif mode=="delay":
            self.delay_queue.append(v)
            # An exact D-batch lag: input at step t is applied at t+D;
            # first D online updates receive zero temporal volatility.
            if len(self.delay_queue)>self.cfg.temporal_delay_steps:
                out=self.delay_queue.pop(0)
            else:
                out=0.
        elif mode=="hysteresis":
            if not self.active and v>=self.cfg.temporal_on_threshold:
                self.active=True
            elif self.active and v<=self.cfg.temporal_off_threshold:
                self.active=False
            out=float(self.active)
        elif mode=="burst":
            if v<=self.cfg.temporal_off_threshold:
                self.armed=True
            if self.burst_remaining==0 and self.armed and (
                    v>=self.cfg.temporal_on_threshold):
                self.burst_remaining=self.cfg.temporal_burst_steps
                self.armed=False
            out=float(self.burst_remaining>0)
            if self.burst_remaining:
                self.burst_remaining-=1
        else:
            raise AssertionError("Unexpected validated temporal-gate mode")
        self.last_output=min(1.,max(0.,float(out)))
        return self.last_output

    def state_dict(self)->dict:
        return {
            "schema":"drift-bgd-temporal-volatility-v1",
            "mode":self.cfg.temporal_gate,
            "steps":self.steps,
            "ema":self.ema,
            "delay_queue":list(self.delay_queue),
            "active":self.active,
            "armed":self.armed,
            "burst_remaining":self.burst_remaining,
            "last_output":self.last_output,
        }

    def load_state_dict(self,state:dict)->None:
        """Validate the entire checkpoint before changing any gate state."""
        expected=set(self.state_dict())
        if not isinstance(state,dict) or set(state)!=expected:
            raise ValueError("Incomplete temporal-gate checkpoint")
        if (state["schema"]!="drift-bgd-temporal-volatility-v1" or
                state["mode"]!=self.cfg.temporal_gate):
            raise ValueError("Temporal-gate checkpoint protocol mismatch")
        steps=state["steps"]
        if type(steps) is not int or steps<0:
            raise ValueError("Invalid temporal gate step counter")
        queue=state["delay_queue"]
        if (not isinstance(queue,list) or
                len(queue)>self.cfg.temporal_delay_steps or
                any(isinstance(x,bool) or not isinstance(x,(int,float))
                    or not math.isfinite(x) or not 0<=x<=1 for x in queue)):
            raise ValueError("Invalid temporal gate delay queue")
        if self.cfg.temporal_gate=="delay" and len(queue)!=min(
                steps,self.cfg.temporal_delay_steps):
            raise ValueError("Temporal delay state differs from completed update count")
        for key in ("ema","last_output"):
            value=state[key]
            if (isinstance(value,bool) or not isinstance(value,(int,float))
                    or not math.isfinite(value) or not 0<=value<=1):
                raise ValueError(f"Invalid temporal gate {key}")
        if type(state["active"]) is not bool or type(state["armed"]) is not bool:
            raise ValueError("Invalid temporal binary state")
        remaining=state["burst_remaining"]
        if (type(remaining) is not int or
                not 0<=remaining<=self.cfg.temporal_burst_steps):
            raise ValueError("Invalid temporal burst duration state")
        self.steps=steps
        self.ema=float(state["ema"])
        self.delay_queue=[float(x) for x in queue]
        self.active=state["active"]
        self.armed=state["armed"]
        self.burst_remaining=remaining
        self.last_output=float(state["last_output"])
