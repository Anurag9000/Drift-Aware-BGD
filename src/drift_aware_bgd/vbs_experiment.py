"""Isolated task-free neural VBS pilot runner; never BGD confirmatory jobs.

Science boundary: an online *minibatch* is one VBS hypothesis decision.
The original VBS paper uses task-sized chunks and TF1 CNNs; therefore this
runner is a controlled PyTorch adaptation, not a paper reproduction.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import hashlib
import json
import math
import os
import random
import time
import numpy as np
import torch

from .config import ModelConfig, StreamConfig
from .data import TaskFreeStream, build_eval_sets, load_mnist, make_synthetic
from .models import MNISTMLP
from .provenance import source_fingerprint
from .training import (
    resolve_device, seed_everything, _atomic_json,
    _atomic_torch_save, _read_jsonl,
)
from .vbs_neural import NeuralVBS
from .vbs_beam import (
    branch_log_scores, diverse_beam_indices, normalized_beam_weights,
)


@dataclass(frozen=True)
class VBSParameters:
    beam_size: int=2
    broaden_factor: float=2.0
    jump_bias: float=0.0
    prior_std: float=1.0
    initial_std: float=0.05
    learning_rate: float=1e-3
    beta: float=1.0
    train_steps: int=1
    train_mc: int=1
    predict_mc: int=2
    evidence_mc: int=1
    decision_history_limit: int=2000

    def validate(self) -> None:
        for name in ("beam_size","train_steps","train_mc","predict_mc",
                     "evidence_mc","decision_history_limit"):
            x=getattr(self,name)
            if isinstance(x,bool) or not isinstance(x,int) or x<1:
                raise ValueError(f"Invalid neural VBS integer: {name}")
        if self.beam_size>8:
            raise ValueError("Neural VBS beam exceeds source-checked diversity limit")
        for name in ("broaden_factor","jump_bias","prior_std","initial_std",
                     "learning_rate","beta"):
            x=getattr(self,name)
            if not isinstance(x,(int,float)) or isinstance(x,bool) or not math.isfinite(x):
                raise ValueError(f"Invalid neural VBS scalar: {name}")
        if (self.broaden_factor<1 or self.prior_std<=0 or self.initial_std<=0
                or self.learning_rate<=0 or self.beta<0):
            raise ValueError("Invalid VBS prior broadening or KL/training strength")


@dataclass(frozen=True)
class VBSRunConfig:
    model: ModelConfig=field(default_factory=lambda: ModelConfig(hidden_dim=16))
    stream: StreamConfig=field(default_factory=lambda: StreamConfig(
        name="synthetic",scenario="balanced",num_domains=2,total_steps=8,
        batch_size=8,transition_steps=2,validation_size=0,
        max_eval_examples=16))
    vbs: VBSParameters=field(default_factory=VBSParameters)
    seed: int=9801
    device: str="cpu"
    output_dir: str="results/vbs_neural_synthetic"
    checkpoint_interval: int=4

    def validate(self):
        self.model.validate()
        self.stream.validate()
        self.vbs.validate()
        if (self.model.input_dim!=1024 or self.model.num_classes!=10):
            raise ValueError("Current neural VBS shared classifier requires 1024 inputs/10 classes")
        if (self.model.source_architecture!="modern" or
                self.model.initialization!="pytorch_default"):
            raise ValueError(
                "Neural VBS runner actually implements only modern MNISTMLP "
                "with PyTorch default initialization; original-BGD model "
                "identity is not supported")
        if self.stream.scenario=="paper_profile":
            raise ValueError("BGD original-paper sampler is not a VBS neural benchmark")
        if self.device not in {"auto","cpu","cuda"}:
            raise ValueError("Invalid VBS requested device")
        for key in ("seed","checkpoint_interval"):
            x=getattr(self,key)
            if isinstance(x,bool) or not isinstance(x,int) or x < (0 if key=="seed" else 1):
                raise ValueError(f"Invalid VBS {key}")
        if not isinstance(self.output_dir,str) or not self.output_dir.strip():
            raise ValueError("Neural VBS output directory must be nonempty")

    def as_dict(self):
        return asdict(self)

    def digest(self):
        s=json.dumps(self.as_dict(),sort_keys=True,separators=(",",":"))
        return hashlib.sha256(s.encode()).hexdigest()

    @classmethod
    def from_dict(cls,record):
        if not isinstance(record,dict) or set(record)-{
            "model","stream","vbs","seed","device","output_dir",
            "checkpoint_interval"}:
            raise ValueError("Unknown neural VBS config keys")
        obj=dict(record)
        for key,ctor in (
                ("model",ModelConfig),("stream",StreamConfig),
                ("vbs",VBSParameters)):
            if key in obj:
                obj[key]=ctor(**obj[key])
        value=cls(**obj)
        value.validate()
        return value

    @classmethod
    def load(cls,path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self,path):
        self.validate()
        file=Path(path)
        file.parent.mkdir(parents=True,exist_ok=True)
        file.write_text(json.dumps(self.as_dict(),sort_keys=True,indent=2)+"\n")


def checkpointed_trace_prefix(path: Path, committed: int) -> bytes:
    """Validate 1..N complete JSONL rows and return the original byte prefix.

    A crash-created suffix newer than N may be discarded only AFTER the
    checkpoint-attested prefix matches. Never silently repair old rows.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpointed VBS trace: {path}")
    lines=path.read_bytes().splitlines(keepends=True)
    if len(lines)<committed:
        raise ValueError(f"VBS checkpoint claims more trace rows than exist: {path}")
    selected=lines[:committed]
    for i,line in enumerate(selected,1):
        if not line.endswith(b"\n"):
            raise ValueError("VBS checkpoint trace contains incomplete JSONL row")
        try:
            row=json.loads(line)
        except (UnicodeDecodeError,json.JSONDecodeError) as exc:
            raise ValueError("VBS checkpoint trace has corrupt JSONL prefix") from exc
        if not isinstance(row,dict) or row.get("step")!=i:
            raise ValueError("VBS checkpoint trace prefix has missing/duplicate step")
    return b"".join(selected)


def restore_attested_vbs_trace_prefix(path: Path, prefix: bytes) -> None:
    """Discard uncheckpointed crash bytes without parsing their contents."""
    if path.read_bytes()==prefix:
        return
    temporary=path.with_suffix(path.suffix+".recovery.tmp")
    with temporary.open("wb") as out:
        out.write(prefix)
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary,path)


def dataset_content_fingerprint(train, validation, test) -> str:
    """Bind experiments to exact base image/label data, not filenames or URLs.

    Includes split names, tensor shapes, dtypes, and raw byte order. Hashing
    changes neither PyTorch RNG state nor any sample/order in the data stream.
    """
    digest=hashlib.sha256()
    for split,dataset in (("train",train),("validation",validation),("test",test)):
        if not isinstance(dataset,(tuple,list)) or len(dataset)!=2:
            raise ValueError("VBS dataset must provide an image/label pair per split")
        digest.update(split.encode("utf-8")+b"\x00")
        for field,tensor in zip(("images","labels"),dataset):
            if not isinstance(tensor,torch.Tensor):
                raise ValueError("VBS dataset content hashing requires torch tensors")
            raw=tensor.detach().cpu().contiguous().numpy()
            meta=json.dumps({
                "field":field,"shape":list(raw.shape),"dtype":str(raw.dtype),
            },sort_keys=True).encode("utf-8")
            digest.update(len(meta).to_bytes(8,"little"))
            digest.update(meta)
            view=memoryview(raw).cast("B")
            digest.update(len(view).to_bytes(8,"little"))
            digest.update(view)
    return digest.hexdigest()


@torch.no_grad()
def evaluate_vbs(model:NeuralVBS,sets:list,device:torch.device):
    outcomes=[]
    for domain,(images,labels) in enumerate(sets):
        count=0
        correct=0
        nll=0.0
        for start in range(0,len(labels),128):
            x=images[start:start+128].to(device)
            y=labels[start:start+128].to(device)
            probabilities=model.predict_probs(x,evaluation=True)
            count+=len(y)
            correct+=int((probabilities.argmax(1)==y).sum())
            nll+=float(-probabilities.gather(
                1,y[:,None]).clamp_min(1e-12).log().sum())
        if not count:
            raise ValueError("VBS evaluation domain is empty")
        outcomes.append({"domain":domain,"accuracy":correct/count,
                         "nll":nll/count,"examples":count})
    return outcomes


def run_vbs_experiment(cfg:VBSRunConfig, *, data_root="data", download=True,
                       eval_split="validation", resume=False, stop_after=None):
    cfg.validate()
    if eval_split not in {"validation","test"}:
        raise ValueError("Neural VBS evaluation split must be validation/test")
    if stop_after is not None and (
            isinstance(stop_after,bool) or not isinstance(stop_after,int)
            or stop_after<1):
        raise ValueError("stop_after must be a positive step limit")
    device=resolve_device(cfg.device)
    output=Path(cfg.output_dir)
    output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/"vbs_checkpoint.pt"
    manifest=output/"vbs_manifest.json"
    summary=output/"vbs_summary.json"
    trace=output/"vbs_prequential.jsonl"
    evaluator=output/"vbs_environment_truth.jsonl"
    source=source_fingerprint()
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if (old.get("config_digest")!=cfg.digest() or
                old.get("code_fingerprint")!=source or
                old.get("eval_split")!=eval_split):
            raise ValueError("Neural VBS run manifest/config/source mismatch")
        if not resume:
            raise FileExistsError("Neural VBS run exists: use --resume after partial work")
        if summary.exists() and json.loads(summary.read_text()).get("status")=="completed":
            raise ValueError("Completed neural VBS results are immutable")
    elif resume:
        raise FileNotFoundError("Cannot resume neural VBS without manifest")
    elif any(p.exists() for p in (checkpoint,trace,evaluator,summary)):
        raise FileExistsError("Neural VBS output has traces without manifest")
    seed_everything(cfg.seed)
    dataset=(make_synthetic(cfg.stream) if cfg.stream.name in {
                "synthetic","synthetic_rotation"}
             else load_mnist(cfg.stream,data_root,download=download))
    train,val,test=dataset
    dataset_sha256=dataset_content_fingerprint(train,val,test)
    if manifest.exists():
        if old.get("dataset_sha256")!=dataset_sha256:
            raise ValueError(
                "Neural VBS dataset bytes changed under the same run identity")
    else:
        _atomic_json(manifest,{
            "schema":2,"method":"vbs_neural_experimental",
            "config":cfg.as_dict(),"config_digest":cfg.digest(),
            "code_fingerprint":source,"eval_split":eval_split,
            "dataset_sha256":dataset_sha256})
    stream=TaskFreeStream(cfg.stream,*train)
    eval_data=build_eval_sets(cfg.stream, val if eval_split=="validation" else test)
    classifier=MNISTMLP(cfg.model).to(device)
    learner=NeuralVBS(classifier,seed=cfg.seed,**asdict(cfg.vbs))
    if resume:
        if not checkpoint.is_file():
            raise FileNotFoundError("Neural VBS partial run has no complete checkpoint")
        payload=torch.load(checkpoint,map_location=device,weights_only=False)
        if (payload.get("config_digest")!=cfg.digest() or
                payload.get("code_fingerprint")!=source or
                payload.get("eval_split")!=eval_split or
                payload.get("dataset_sha256")!=dataset_sha256 or
                payload.get("schema")!=2):
            raise ValueError("Neural VBS checkpoint provenance mismatch")
        committed=payload.get("stream",{}).get("cursor")
        if (not isinstance(committed,int) or isinstance(committed,bool)
                or committed<1):
            raise ValueError("Neural VBS checkpoint has invalid committed cursor")
        verified_prefixes={}
        for file,key in ((trace,"trace_prefix_sha256"),
                         (evaluator,"truth_prefix_sha256")):
            prefix=checkpointed_trace_prefix(file,committed)
            if hashlib.sha256(prefix).hexdigest()!=payload.get(key):
                raise ValueError(
                    f"Neural VBS committed trace prefix integrity mismatch: {file}")
            verified_prefixes[file]=prefix
        stream.load_state_dict(payload["stream"])
        learner.load_state_dict(payload["neural_vbs"])
        if learner.steps!=stream.cursor:
            raise ValueError("Neural VBS checkpoint cursor/learner step mismatch")
        torch.set_rng_state(payload["torch_cpu_rng"])
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state_all(payload["torch_cuda_rng"])
        for file,prefix in verified_prefixes.items():
            restore_attested_vbs_trace_prefix(file,prefix)
    max_step=len(stream.schedule) if stop_after is None else min(
        stop_after,len(stream.schedule))
    if max_step<stream.cursor:
        raise ValueError("Neural VBS resume limit precedes checkpoint cursor")

    start=time.monotonic()
    with trace.open("a") as tfile,evaluator.open("a") as efile:
        def save():
            tfile.flush()
            efile.flush()
            os.fsync(tfile.fileno())
            os.fsync(efile.fileno())
            _atomic_torch_save(checkpoint,{
                "trace_prefix_sha256":hashlib.sha256(
                    checkpointed_trace_prefix(trace,stream.cursor)).hexdigest(),
                "truth_prefix_sha256":hashlib.sha256(
                    checkpointed_trace_prefix(evaluator,stream.cursor)).hexdigest(),
                "schema":2,"config_digest":cfg.digest(),
                "code_fingerprint":source,"eval_split":eval_split,
                "dataset_sha256":dataset_sha256,
                "neural_vbs":learner.state_dict(),
                "stream":stream.state_dict(),
                "torch_cpu_rng":torch.get_rng_state(),
                "torch_cuda_rng":(torch.cuda.get_rng_state_all()
                                  if device.type=="cuda" else None),
                "python_rng":random.getstate(),
                "numpy_rng":np.random.get_state()})
        try:
            while stream.cursor < max_step:
                env=stream.next_batch()
                x=env.learner.inputs.to(device)
                y=env.learner.labels.to(device)
                # Hidden environment metadata is NEVER an argument to the
                # learner, a feature transform, or an update selector.
                record=learner.observe(x,y)
                tfile.write(json.dumps(record,allow_nan=False)+"\n")
                histogram=torch.bincount(
                    env.truth.source_domains[env.truth.source_domains>=0],
                    minlength=cfg.stream.num_domains).tolist()
                efile.write(json.dumps({
                    "step":stream.cursor,"source_domain_counts":histogram,
                    "phase":env.truth.phase,
                    "mixture_weight":env.truth.mixture_weight,
                },allow_nan=False)+"\n")
                if stream.cursor % cfg.checkpoint_interval==0:
                    save()
            save()
        except BaseException as error:
            _atomic_json(output/"vbs_failure.json",{
                "type":type(error).__name__,"error":str(error),
                "cursor":stream.cursor})
            raise
    complete=(stream.cursor==len(stream.schedule))
    heldout=evaluate_vbs(learner,eval_data,device) if complete else None
    if complete:
        # Evaluation has its OWN generator; persist it as well.
        _atomic_torch_save(checkpoint,{
            "trace_prefix_sha256":hashlib.sha256(
                checkpointed_trace_prefix(trace,stream.cursor)).hexdigest(),
            "truth_prefix_sha256":hashlib.sha256(
                checkpointed_trace_prefix(evaluator,stream.cursor)).hexdigest(),
            "schema":2,"config_digest":cfg.digest(),
            "code_fingerprint":source,"eval_split":eval_split,
            "dataset_sha256":dataset_sha256,
            "neural_vbs":learner.state_dict(),"stream":stream.state_dict(),
            "torch_cpu_rng":torch.get_rng_state(),
            "torch_cuda_rng":(torch.cuda.get_rng_state_all()
                              if device.type=="cuda" else None),
            "python_rng":random.getstate(),
            "numpy_rng":np.random.get_state()})
    entries=_read_jsonl(trace)
    file_hashes=({
        "vbs_prequential_sha256":hashlib.sha256(trace.read_bytes()).hexdigest(),
        "vbs_environment_sha256":hashlib.sha256(evaluator.read_bytes()).hexdigest(),
        "vbs_checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    } if complete else {})
    report={
        **file_hashes,
        "status":"completed" if complete else "partial",
        "method":"vbs_neural_experimental",
        "code_fingerprint":source,"config_digest":cfg.digest(),
        "dataset_sha256":dataset_sha256,
        "completed_steps":stream.cursor,"total_steps":len(stream.schedule),
        "num_hypotheses":len(learner.hypotheses),
        "training_backwards":learner.training_backwards,
        "training_forwards":learner.training_forwards,
        "evidence_forwards":learner.evidence_forwards,
        "prediction_forwards":learner.prediction_forwards,
        "online_prediction_forwards":learner.online_prediction_forwards,
        "evaluation_forwards":learner.evaluation_forwards,
        "mean_prequential_nll":(
            sum(row["prequential_nll"] for row in entries)/len(entries)
            if entries else None),
        "heldout":heldout,
        "wall_seconds_this_invocation":time.monotonic()-start,
        "source_author_neural_reproduction":False,
        "known_task_oracle":False,
    }
    _atomic_json(summary,report)
    return report


def validate_vbs_experiment(path: str|Path) -> dict:
    root=Path(path)
    problems=[]
    try:
        manifest=json.loads((root/"vbs_manifest.json").read_text())
        summary=json.loads((root/"vbs_summary.json").read_text())
        cfg=VBSRunConfig.from_dict(manifest["config"])
        if manifest.get("schema")!=2 or manifest.get("config_digest")!=cfg.digest():
            problems.append("VBS schema/config SHA mismatch")
        if (not isinstance(manifest.get("dataset_sha256"),str) or
                len(manifest.get("dataset_sha256"))!=64 or
                summary.get("dataset_sha256")!=manifest.get("dataset_sha256")):
            problems.append("VBS train/validation/test dataset fingerprint mismatch")
        source=source_fingerprint()
        if manifest.get("code_fingerprint")!=source or summary.get("code_fingerprint")!=source:
            problems.append("VBS source fingerprint mismatch")
        if summary.get("status")!="completed" or summary.get("source_author_neural_reproduction") is not False:
            problems.append("VBS study incomplete or falsely labeled as author reproduction")
        if (summary.get("method")!="vbs_neural_experimental" or
                manifest.get("method")!="vbs_neural_experimental"):
            problems.append("Wrong VBS experimental method identity")
        rows=_read_jsonl(root/"vbs_prequential.jsonl")
        truth=_read_jsonl(root/"vbs_environment_truth.jsonl")
        expected=list(range(1,cfg.stream.total_steps+1))
        if [r.get("step") for r in rows]!=expected or [e.get("step") for e in truth]!=expected:
            problems.append("VBS prequential/evaluator trace length or sequence mismatch")
        if len(rows)==len(expected):
            previous_scores=[]
            previous_decisions=[]
            expected_backwards=0
            expected_training_forwards=0
            expected_evidence_forwards=0
            expected_online_predictions=0
            def matching_numbers(actual,reference):
                return (isinstance(actual,list) and len(actual)==len(reference)
                        and all(isinstance(x,(int,float)) and
                            math.isfinite(x) and math.isclose(
                            x,y,rel_tol=1e-9,abs_tol=1e-10)
                            for x,y in zip(actual,reference)))
            for step,row in enumerate(rows,1):
                try:
                    prior_count=1 if step==1 else len(previous_scores)
                    candidate_count=(1 if step==1 else
                        prior_count*(1 if cfg.vbs.broaden_factor==1 else 2))
                    expected_backwards+=candidate_count*cfg.vbs.train_steps
                    expected_training_forwards+=(
                        candidate_count*cfg.vbs.train_steps*cfg.vbs.train_mc)
                    expected_evidence_forwards+=candidate_count*cfg.vbs.evidence_mc
                    expected_online_predictions+=prior_count*cfg.vbs.predict_mc
                    if (row.get("candidate_training_backwards")!=expected_backwards
                            or row.get("candidate_training_forwards")!=
                                expected_training_forwards
                            or row.get("candidate_evidence_forwards")!=
                                expected_evidence_forwards
                            or row.get("predictive_forwards")!=
                                expected_online_predictions):
                        raise ValueError("VBS stagewise candidate/MC compute audit mismatch")
                    elbos=row["candidate_elbos"]
                    prior=row["parent_log_scores"]
                    if not (isinstance(elbos,list) and
                            all(isinstance(x,(int,float)) and
                                math.isfinite(x) for x in elbos)):
                        raise ValueError("Invalid neural VBS candidate ELBO array")
                    if not matching_numbers(prior,previous_scores):
                        raise ValueError("VBS parent posterior hypothesis scores changed")
                    if step==1:
                        if len(elbos)!=1:
                            raise ValueError("Initial VBS needs one candidate")
                        scores=[0.0]
                        indices=[0]
                        candidate_decisions=[(0,)]
                    elif cfg.vbs.broaden_factor==1.0:
                        if len(elbos)!=len(previous_scores):
                            raise ValueError("VCL no-branch candidate count mismatch")
                        scores=previous_scores[:]
                        indices=list(range(len(scores)))
                        candidate_decisions=[
                            (history+(0,))[-cfg.vbs.decision_history_limit:]
                            for history in previous_decisions]
                    else:
                        if len(elbos)!=2*len(previous_scores):
                            raise ValueError("Neural VBS change/stay candidate count mismatch")
                        scores=branch_log_scores(
                            previous_scores,elbos,jump_bias=cfg.vbs.jump_bias)
                        indices=diverse_beam_indices(
                            scores,beam_size=cfg.vbs.beam_size)
                        candidate_decisions=[
                            (previous_decisions[i//2]+(i%2,))[
                                -cfg.vbs.decision_history_limit:]
                            for i in range(len(scores))]
                    if (not matching_numbers(row.get("candidate_log_scores"),scores) or
                            row.get("selected_candidate_indices")!=indices):
                        raise ValueError("Neural VBS source beam scoring/pruning replay mismatch")
                    selected_scores=[scores[i] for i in indices]
                    selected_decisions=[candidate_decisions[i] for i in indices]
                    if (not matching_numbers(row.get("beam_log_scores"),selected_scores)
                            or row.get("beam_last_jump")!=
                                [path[-1] for path in selected_decisions]
                            or row.get("top_decisions")!=
                                list(selected_decisions[0])
                            or row.get("beam_size")!=len(indices)):
                        raise ValueError("Neural VBS selected posterior trace mismatch")
                    weights=normalized_beam_weights(selected_scores)
                    change=sum(
                        w for w,path in zip(weights,selected_decisions)
                        if path[-1]==1)
                    if not math.isclose(row.get("change_probability",float("nan")),
                                        change,rel_tol=1e-8,abs_tol=1e-10):
                        raise ValueError("Neural VBS change probability replay mismatch")
                    previous_scores=selected_scores
                    previous_decisions=selected_decisions
                except (ValueError,KeyError,TypeError,IndexError) as exc:
                    problems.append(f"Neural VBS causal beam replay failure at step {step}: {exc}")
                    break
                if (row.get("beam_size",0)<1 or
                        row.get("beam_size",0)>cfg.vbs.beam_size or
                        len(row.get("top_decisions",[]))!=
                            min(step,cfg.vbs.decision_history_limit) or
                        not 0<=row.get("prequential_accuracy",-1)<=1 or
                        not math.isfinite(row.get("prequential_nll",float("nan"))) or
                        not 0<=row.get("change_probability",-1)<=1):
                    problems.append(f"VBS invalid prequential row at step {step}")
                    break
                if any(k in row for k in (
                        "task_id","source_domain","true_rate","mixture_weight")):
                    problems.append("VBS learner trace contains hidden environment truth")
                    break
        if (summary.get("completed_steps")!=cfg.stream.total_steps or
                len(summary.get("heldout") or [])!=cfg.stream.num_domains):
            problems.append("VBS missing completed domain evaluation")
        for key,name in (
                ("vbs_prequential_sha256","vbs_prequential.jsonl"),
                ("vbs_environment_sha256","vbs_environment_truth.jsonl"),
                ("vbs_checkpoint_sha256","vbs_checkpoint.pt")):
            file=root/name
            actual=hashlib.sha256(file.read_bytes()).hexdigest()
            if summary.get(key)!=actual:
                problems.append(f"Frozen VBS artifact SHA256 mismatch: {name}")
        ckpt=torch.load(root/"vbs_checkpoint.pt",
                        map_location="cpu",weights_only=False)
        if (ckpt.get("code_fingerprint")!=source or
                ckpt.get("config_digest")!=cfg.digest() or
                ckpt.get("dataset_sha256")!=manifest.get("dataset_sha256") or
                ckpt.get("schema")!=2 or
                ckpt.get("neural_vbs",{}).get("steps")!=cfg.stream.total_steps):
            problems.append("VBS saved posterior checkpoint mismatch")
        if (ckpt.get("trace_prefix_sha256") !=
                hashlib.sha256(
                    checkpointed_trace_prefix(
                        root/"vbs_prequential.jsonl",
                        cfg.stream.total_steps)).hexdigest() or
                ckpt.get("truth_prefix_sha256") !=
                hashlib.sha256(
                    checkpointed_trace_prefix(
                        root/"vbs_environment_truth.jsonl",
                        cfg.stream.total_steps)).hexdigest()):
            problems.append("VBS checkpoint committed trace prefix SHA256 mismatch")
        counts=ckpt.get("neural_vbs",{}).get("compute",{})
        for label,key in [
            ("training_backwards","training_backwards"),
            ("training_forwards","training_forwards"),
            ("evidence_forwards","evidence_forwards"),
            ("prediction_forwards","prediction_forwards"),
            ("online_prediction_forwards","online_prediction_forwards"),
            ("evaluation_forwards","evaluation_forwards")]:
            if summary.get(label)!=counts.get(key):
                problems.append(f"VBS computation count differs from checkpoint: {label}")
        if len(rows)==len(expected) and not any(
                "causal beam replay failure" in p for p in problems):
            if (summary.get("training_backwards")!=expected_backwards or
                    summary.get("training_forwards")!=expected_training_forwards or
                    summary.get("evidence_forwards")!=expected_evidence_forwards or
                    summary.get("online_prediction_forwards")!=expected_online_predictions):
                problems.append("VBS final compute totals conflict with stagewise replay")
        if (summary.get("prediction_forwards") !=
                summary.get("online_prediction_forwards",0)+
                summary.get("evaluation_forwards",0)):
            problems.append("VBS predictive versus heldout computation accounting mismatch")
        if summary.get("training_backwards",0)<cfg.stream.total_steps*cfg.vbs.train_steps:
            problems.append("VBS backward count below one-candidate minimum")
        if (summary.get("training_forwards",0) !=
                summary.get("training_backwards",0)*cfg.vbs.train_mc):
            problems.append("VBS Monte Carlo forward/backward accounting mismatch")
        return {"valid":not problems,"problems":problems,
                "config_digest":cfg.digest(),"completed_steps":summary["completed_steps"]}
    except Exception as exc:
        return {"valid":False,"problems":[f"{type(exc).__name__}: {exc}"]}
