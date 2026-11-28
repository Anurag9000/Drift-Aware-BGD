#!/usr/bin/env python3
"""Matched stationary sampler diagnostic: finite queue vs source resampling."""
from __future__ import annotations
import copy, csv, hashlib, json, os, subprocess, sys, tempfile, time, traceback
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
SCRIPT=Path(__file__).resolve()
MANIFEST=ROOT/"results/research_recovery/stationary_sampler_comparison_rng9706_manifest_20261124.json"
OLD_MANIFEST=ROOT/"results/research_recovery/calibration_stability_rng_10seed_manifest_20261124.json"
OLD_RESULTS=ROOT/"results/research_recovery/calibration_stability_rng_10seed_results_20261124.json"
TEMPLATE=ROOT/"configs/proposal_stationary_audit_9707.json"
OUT_BASE=Path("results/research_recovery/calibration_diagnostics/stationary_sampler_comparison_rng9706_20261124")
INIT_SEED=9706
POSTERIOR_SEED=9706
TRAIN_SEEDS=list(range(9706,9731))
PER_JOB_MIB=1250
RESERVE_MIB=1500

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+".",dir=str(path.parent))
    with os.fdopen(fd,"w") as f: json.dump(payload,f,indent=2);f.write("\n")
    os.replace(tmp,path)

def adapter_control_refs():
    oldm=json.loads(OLD_MANIFEST.read_text())
    oldr=json.loads(OLD_RESULTS.read_text())
    out={}
    for seed in TRAIN_SEEDS:
        if seed>9715: continue
        p=next(x for x in oldm["cells"] if x["training_seed"]==seed and
               x["initialization_seed"]==INIT_SEED and
               x["posterior_rng_seed"]==POSTERIOR_SEED)
        r=next(x for x in oldr["cells"] if x["training_seed"]==seed and
               x["initialization_seed"]==INIT_SEED and
               x["posterior_rng_seed"]==POSTERIOR_SEED)
        if p["output_dir"]!=r["run_dir"] or sha(ROOT/p["config"])!=p["config_sha256"]:
            raise RuntimeError("reused queue-control identity/config mismatch")
        out[seed]={"source":"reused_validated_factorial_cell",
                   "manifest":str(OLD_MANIFEST.relative_to(ROOT)),
                   "results":str(OLD_RESULTS.relative_to(ROOT)),
                   "config":p["config"],"config_sha256":p["config_sha256"],
                   "output_dir":p["output_dir"],"status":r}
    return out

def prepare():
    if MANIFEST.exists(): raise SystemExit("refusing overwrite existing manifest")
    template=json.loads(TEMPLATE.read_text())
    reused=adapter_control_refs()
    cells=[];pairs={}
    for seed in TRAIN_SEEDS:
        queue_ref=reused.get(seed)
        pair={"training_seed":seed,"initialization_seed":INIT_SEED,
              "posterior_rng_seed":POSTERIOR_SEED,"queue_control":queue_ref}
        for variant in (["replacement"] if queue_ref else ["queue","replacement"]):
            cfg=copy.deepcopy(template)
            cfg["seed"]=seed
            cfg["device"]="cuda"
            cfg["output_dir"]=str(OUT_BASE/("queue" if variant=="queue" else "replacement")/str(seed))
            st=cfg["stream"];st["training_seed"]=seed;st["transformation_seed"]=100000+seed
            st["total_steps"]=1000;st["batch_size"]=128;st["scenario"]="stationary";st["stationary_domain"]=0
            cp=Path("configs/research_recovery")/f"stationary_sampler_rng9706_{variant}_seed{seed}_20261124.json"
            if (ROOT/cp).exists(): raise RuntimeError("refusing overwrite config "+str(cp))
            atomic_json(ROOT/cp,cfg)
            idx=len(cells)
            cell={"index":idx,"variant":variant,"training_seed":seed,
                  "initialization_seed":INIT_SEED,"posterior_rng_seed":POSTERIOR_SEED,
                  "config":str(cp),"config_sha256":sha(ROOT/cp),
                  "output_dir":cfg["output_dir"],
                  "status_json":str((OUT_BASE/"status"/f"{variant}_{seed}.json"))}
            cells.append(cell)
            if variant=="queue": pair["queue_cell_index"]=idx
            else: pair["replacement_cell_index"]=idx
        pairs[str(seed)]=pair
    manifest={"schema":"drift-aware-bgd-stationary-sampler-comparison-v1",
      "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
      "classification":"exploratory root-cause diagnostic; cannot pass registered calibration",
      "source_head":"6779b37","worker_script":str(SCRIPT.relative_to(ROOT)),
      "worker_sha256":sha(SCRIPT),"template_config":str(TEMPLATE.relative_to(ROOT)),
      "template_config_sha256":sha(TEMPLATE),
      "hypothesis":"The seed-9707 numerical runaway is sensitive to the finite no-replacement DomainQueue. Replacing it with the original source sampler's fresh per-minibatch permutation may change stability under otherwise matched B128 stationary runs.",
      "fixed":{"batch_size":128,"steps":1000,"mean_eta":1.0,"std_init":0.06,
        "mc_samples":10,"diffusion":"none","detector_enabled":False,
        "initialization_seed":INIT_SEED,"posterior_rng_seed":POSTERIOR_SEED,
        "stationary_domain":0,"transformation_seed_rule":"training_seed+100000"},
      "samplers":{"queue":"current TaskFreeStream DomainQueue, a seeded finite permutation traversed without replacement across minibatches",
        "replacement":"per-minibatch fresh NumPy RandomState(training_seed).permutation(N)[:B], matching OriginalPaperStream's within-source per-minibatch sampling for a single stationary source; sampling is without replacement within a batch and may repeat across batches"},
      "control_reuse":{"results":str(OLD_RESULTS.relative_to(ROOT)),
        "reuse_training_seeds":sorted(reused),
        "new_queue_training_seeds":[s for s in TRAIN_SEEDS if s not in reused]},
      "pairs":pairs,"cells":cells,
      "resource_admission":{"policy":"dynamic VRAM-only admission with refill",
        "per_job_estimate_mib":PER_JOB_MIB,"reserved_free_headroom_mib":RESERVE_MIB},
      "interpretation_limits":["one initialization/posterior-RNG pairing","exploratory sampler intervention, not registered calibration","no pilot or primary gate effect","no population stability claim"]}
    atomic_json(MANIFEST,manifest)
    print(json.dumps({"manifest":str(MANIFEST.relative_to(ROOT)),"new_jobs":len(cells),
      "reused_queue_controls":len(reused),"seeds":len(TRAIN_SEEDS),
      "worker_sha256":manifest["worker_sha256"]},indent=2))

class StationaryReplacementStream:
    """Diagnostic stream matching original fresh-per-minibatch source resampling."""
    def __init__(self,cfg,images,labels):
        from drift_aware_bgd.data import DomainTransformer
        from drift_aware_bgd.schedule import make_schedule
        self.cfg=cfg;self.images=images;self.labels=labels
        self.schedule=make_schedule(cfg);self.transforms=DomainTransformer(cfg)
        self.cursor=0;self.rng=np.random.RandomState(cfg.training_seed)
        if cfg.scenario!="stationary": raise ValueError("requires stationary scenario")
    def next_batch(self):
        from drift_aware_bgd.data import LearnerBatch,EnvironmentTruth,StreamEnvelope
        if self.cursor>=len(self.schedule): raise StopIteration
        plan=self.schedule[self.cursor]
        if plan.to_count or plan.from_domain!=self.cfg.stationary_domain:
            raise RuntimeError("diagnostic sampler only permits one stationary source")
        idx=self.rng.permutation(len(self.labels))[:plan.from_count]
        idx=torch.as_tensor(idx.copy(),dtype=torch.long)
        x=self.transforms(self.images[idx],plan.from_domain)
        y=self.labels[idx]
        truth=EnvironmentTruth(torch.full((len(idx),),plan.from_domain,dtype=torch.long),
            idx.clone(),plan.phase,plan.transition_index,plan.weight)
        self.cursor+=1
        return StreamEnvelope(LearnerBatch(x,y),truth)
    def state_dict(self):
        return {"cursor":self.cursor,"numpy_rng_state":self.rng.get_state()}
    def load_state_dict(self,state):
        if set(state)!={"cursor","numpy_rng_state"} or not 0<=state["cursor"]<=len(self.schedule):
            raise ValueError("invalid replacement-sampler checkpoint")
        self.cursor=int(state["cursor"]);self.rng.set_state(state["numpy_rng_state"])

def worker(index):
    from drift_aware_bgd.config import RunConfig
    from drift_aware_bgd import training
    from drift_aware_bgd.data import TaskFreeStream
    from drift_aware_bgd.experiments import validate_run
    m=json.loads(MANIFEST.read_text());cell=m["cells"][int(index)]
    if sha(SCRIPT)!=m["worker_sha256"]: raise SystemExit("worker script hash mismatch")
    cp=ROOT/cell["config"];sp=ROOT/cell["status_json"];out=ROOT/cell["output_dir"]
    if sha(cp)!=cell["config_sha256"]: raise SystemExit("config hash mismatch")
    if sp.exists() or out.exists(): raise SystemExit("refusing to overwrite existing output")
    cfg=RunConfig.load(cp);init_seed=cell["initialization_seed"];posterior_seed=cell["posterior_rng_seed"]
    old_construct=training.construct_reference_mlp;old_generator=training._make_generator;old_stream=training.TaskFreeStream
    def construct_override(model_config):
        torch.manual_seed(init_seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(init_seed)
        model=old_construct(model_config)
        torch.manual_seed(int(cfg.seed))
        if torch.cuda.is_available():torch.cuda.manual_seed_all(int(cfg.seed))
        return model
    def generator_override(device,seed):
        return old_generator(device,posterior_seed+(int(seed)-int(cfg.seed)))
    training.construct_reference_mlp=construct_override
    training._make_generator=generator_override
    if cell["variant"]=="replacement": training.TaskFreeStream=StationaryReplacementStream
    run_exit="NA";validation_exit="NA";state="failed";error=None
    try:
        training.train_run(cfg,data_root="data",download=False,eval_split="validation")
        run_exit=0
        run=ROOT/cell["output_dir"];mpath=run/"manifest.json"
        md=json.loads(mpath.read_text())
        md["external_rng_override"]={"initialization_seed":init_seed,"posterior_rng_seed":posterior_seed,
            "worker":str(SCRIPT.relative_to(ROOT)),"worker_sha256":m["worker_sha256"],
            "classification":"exploratory matched sampler diagnostic; external seeds are not in RunConfig"}
        if cell["variant"]=="replacement":
            md["external_stream_override"]={"sampler":"fresh per-minibatch NumPy permutation without replacement within each batch",
              "rng_seed":cfg.stream.training_seed,"worker":str(SCRIPT.relative_to(ROOT)),
              "worker_sha256":m["worker_sha256"],
              "classification":"diagnostic-only reproduction of original per-source sampling cadence on a stationary single-source stream"}
        mpath.write_text(json.dumps(md,indent=2)+"\n")
        v=validate_run(run);validation_exit=0 if v.get("valid") and v.get("source_code_matches_current") else 1
        state="completed_validated" if validation_exit==0 else "validation_failed"
        if validation_exit:error=json.dumps(v.get("problems",[]))
    except Exception as e:
        error=f"{type(e).__name__}: {e}";traceback.print_exc()
        if run_exit=="NA":run_exit=1
        if validation_exit=="NA" and run_exit==0:validation_exit=1
    finally:
        training.construct_reference_mlp=old_construct;training._make_generator=old_generator;training.TaskFreeStream=old_stream
    trace=ROOT/cell["output_dir"]/"prequential.jsonl"
    nll=[];accuracy=[]
    if trace.exists():
        for line in trace.read_text().splitlines():
            row=json.loads(line)
            if row.get("prequential_nll") is not None:nll.append(float(row["prequential_nll"]))
            if row.get("prequential_accuracy") is not None:accuracy.append(float(row["prequential_accuracy"]))
    payload={"variant":cell["variant"],"training_seed":cell["training_seed"],
      "initialization_seed":init_seed,"posterior_rng_seed":posterior_seed,
      "run_dir":cell["output_dir"],"run_exit":run_exit,"validation_exit":validation_exit,
      "state":state,"completed_steps":len(nll),"trace_records":len(nll),
      "mean_prequential_nll":sum(nll)/len(nll) if nll else None,
      "error":error}
    atomic_json(sp,payload);print(json.dumps(payload),flush=True)

def free_mib():
    rows=subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip().splitlines()
    if len(rows)!=1:raise RuntimeError("expected exactly one CUDA GPU")
    return int(rows[0])
def schedule():
    m=json.loads(MANIFEST.read_text())
    if sha(SCRIPT)!=m["worker_sha256"]:raise RuntimeError("worker script hash mismatch")
    log=ROOT/"results/research_recovery/calibration_diagnostics/stationary_sampler_rng9706_scheduler_20261124.jsonl"
    if log.exists():raise SystemExit("refusing overwrite scheduler log")
    for c in m["cells"]:
        if (ROOT/c["status_json"]).exists() or (ROOT/c["output_dir"]).exists():
            raise RuntimeError("refusing overwrite: "+c["output_dir"])
    queue=list(range(len(m["cells"])));running={};done=[]
    per=m["resource_admission"]["per_job_estimate_mib"];reserve=m["resource_admission"]["reserved_free_headroom_mib"]
    def event(**x):
        with log.open("a") as f:f.write(json.dumps({"time":time.time(),**x})+"\n");f.flush()
    event(action="start",queued=len(queue),free_mib=free_mib(),per_job_estimate_mib=per,reserved_headroom_mib=reserve,admission="VRAM only")
    while queue or running:
        launched=False
        while queue:
            free=free_mib()
            if free<per+reserve:break
            i=queue.pop(0);c=m["cells"][i]
            celllog=ROOT/"results/research_recovery/calibration_diagnostics"/f"stationary_sampler_rng9706_{c['variant']}_{c['training_seed']}.log"
            with celllog.open("w") as f:p=subprocess.Popen([str(ROOT/".venv/bin/python"),str(SCRIPT.relative_to(ROOT)),"worker",str(i)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
            running[p.pid]=(p,i);event(action="launch",index=i,pid=p.pid,variant=c["variant"],training_seed=c["training_seed"],free_before_mib=free,log=str(celllog.relative_to(ROOT)))
            time.sleep(2);event(action="admission_snapshot",index=i,pid=p.pid,free_mib=free_mib());launched=True
        for pid,(p,i) in list(running.items()):
            rc=p.poll()
            if rc is not None:
                del running[pid];done.append((i,rc));event(action="finish",index=i,pid=pid,exit_code=rc,free_mib=free_mib())
        if running and not launched:time.sleep(2)
        elif queue and not running:time.sleep(2)
    event(action="terminal",done=len(done),queue_left=len(queue),launcher_errors=sum(rc!=0 for _,rc in done),free_mib=free_mib())
    print(json.dumps({"done":len(done),"launcher_errors":sum(rc!=0 for _,rc in done),"free_mib":free_mib()}))

def analyze():
    m=json.loads(MANIFEST.read_text())
    if sha(SCRIPT)!=m["worker_sha256"]:raise RuntimeError("analysis script hash differs from frozen worker")
    oldr=json.loads(OLD_RESULTS.read_text());oldm=json.loads(OLD_MANIFEST.read_text())
    rows=[];index={(c["variant"],c["training_seed"]):c for c in m["cells"]}
    def load_new(c):
        sp=ROOT/c["status_json"]
        if not sp.is_file():raise SystemExit("missing cell status "+str(sp))
        st=json.loads(sp.read_text())
        if st["training_seed"]!=c["training_seed"] or st["variant"]!=c["variant"]:raise SystemExit("status identity mismatch")
        if st["initialization_seed"]!=INIT_SEED or st["posterior_rng_seed"]!=POSTERIOR_SEED:raise SystemExit("RNG identity mismatch")
        cfg=json.loads((ROOT/c["config"]).read_text())
        if sha(ROOT/c["config"])!=c["config_sha256"]:raise SystemExit("config hash mismatch")
        if cfg["seed"]!=c["training_seed"] or cfg["stream"]["training_seed"]!=c["training_seed"]:raise SystemExit("paired stream seed mismatch")
        run=ROOT/c["output_dir"]
        if not (run/"environment_truth.jsonl").is_file():raise SystemExit("missing truth trace "+str(run))
        truths=[json.loads(x) for x in (run/"environment_truth.jsonl").read_text().splitlines()]
        for truth in truths:
            if truth["phase"]!="hold" or any(int(domain)!=0 for domain in truth["source_domains"]):
                raise SystemExit("environment changed in stationary diagnostic")
        return st,truths
    for seed in TRAIN_SEEDS:
        pair=m["pairs"][str(seed)]
        repl=index[("replacement",seed)];rs,rt=load_new(repl)
        if pair["queue_control"]["source"]=="reused_validated_factorial_cell":
            qref=pair["queue_control"];qsum=qref["status"]
            if qsum["run_dir"]!=qref["output_dir"]:raise SystemExit("reused queue run identity mismatch")
            qconfig=json.loads((ROOT/qref["config"]).read_text())
            if sha(ROOT/qref["config"])!=qref["config_sha256"]:raise SystemExit("reused queue config hash mismatch")
            if qconfig["stream"]["training_seed"]!=seed:raise SystemExit("reused queue seed mismatch")
            qstate=qsum["state"];qsteps=qsum["completed_steps"];qtrace=qsum["trace_records"];qnll=qsum["mean_prequential_nll"]
            qrun=ROOT/qref["output_dir"]
            qt=[json.loads(x) for x in (qrun/"environment_truth.jsonl").read_text().splitlines()]
        else:
            qc=index[("queue",seed)];qs,qt=load_new(qc)
            qstate=qs["state"];qsteps=qs["completed_steps"];qtrace=qs["trace_records"];qnll=qs["mean_prequential_nll"]
        if len(rt)!=rs["trace_records"] or (pair["queue_control"]["source"]!="reused_validated_factorial_cell" and len(qt)!=qtrace):
            raise SystemExit("truth/trace length mismatch")
        if rs["state"] not in {"completed_validated","failed"} or qstate not in {"completed_validated","failed"}:raise SystemExit("unexpected scientific state")
        rows.append({"training_seed":seed,"queue_state":qstate,"queue_steps":qsteps,"queue_trace_records":qtrace,
          "queue_mean_prequential_nll":qnll,"replacement_state":rs["state"],"replacement_steps":rs["completed_steps"],
          "replacement_trace_records":rs["trace_records"],"replacement_mean_prequential_nll":rs["mean_prequential_nll"],
          "queue_failure":None if qstate=="completed_validated" else (qsum.get("error") if "qsum" in locals() and pair["queue_control"]["source"]=="reused_validated_factorial_cell" else qs.get("error")),
          "replacement_failure":rs.get("error"),
          "stationary_environment_verified":True,"sampler_trace_indices_identical":len(qt)==len(rt) and all(a.get("source_indices")==b.get("source_indices") for a,b in zip(qt,rt))})
    counts={}
    for r in rows:
        k=r["queue_state"]+"__"+r["replacement_state"];counts[k]=counts.get(k,0)+1
    result={"schema":"drift-aware-bgd-stationary-sampler-comparison-results-v1",
      "classification":"exploratory root-cause diagnostic; cannot pass calibration",
      "manifest":str(MANIFEST.relative_to(ROOT)),"manifest_sha256":sha(MANIFEST),
      "worker_sha256":m["worker_sha256"],"seed_count":len(rows),
      "paired_outcome_counts":counts,"queue_completed":sum(r["queue_state"]=="completed_validated" for r in rows),
      "replacement_completed":sum(r["replacement_state"]=="completed_validated" for r in rows),
      "interpretation":"Matched sampler intervention under stationary domain-0 exposure. The ten queue controls from the frozen prior factorial are reused; remaining queue controls and all replacement cells are fresh. Descriptive only; one fixed init/posterior RNG pairing, no registered gate effect.",
      "results":rows}
    jp=ROOT/"results/research_recovery/calibration_stationary_sampler_comparison_rng9706_results_20261124.json"
    cp=ROOT/"results/research_recovery/calibration_stationary_sampler_comparison_rng9706_results_20261124.csv"
    atomic_json(jp,result)
    with cp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({"results":str(jp.relative_to(ROOT)),"seed_count":len(rows),"paired_outcome_counts":counts},indent=2))

def selftest():
    from drift_aware_bgd.config import StreamConfig
    from drift_aware_bgd.data import TaskFreeStream
    cfg=StreamConfig(name="synthetic",num_domains=2,total_steps=4,batch_size=3,
      training_seed=42,transformation_seed=7,scenario="stationary",stationary_domain=0)
    imgs=torch.arange(12*28*28,dtype=torch.float32).reshape(12,28,28)
    labels=torch.arange(12)%10
    a=StationaryReplacementStream(cfg,imgs,labels)
    x=a.next_batch();state=a.state_dict();y=a.next_batch()
    b=StationaryReplacementStream(cfg,imgs,labels);b.next_batch();b.load_state_dict(state);y2=b.next_batch()
    assert torch.equal(y.learner.labels,y2.learner.labels)
    assert torch.equal(y.truth.source_indices,y2.truth.source_indices)
    assert len(x.learner.labels)==cfg.batch_size and (x.truth.source_domains==0).all()
    base=TaskFreeStream(cfg,imgs,labels)
    q=base.next_batch()
    assert q.truth.phase=="hold" and (q.truth.source_domains==0).all()
    print("stationary replacement stream selftest passed")

if __name__=="__main__":
    if len(sys.argv)<2:raise SystemExit("usage: script {selftest|prepare|worker INDEX|schedule|analyze}")
    mode=sys.argv[1]
    if mode=="selftest":selftest()
    elif mode=="prepare":prepare()
    elif mode=="worker":worker(int(sys.argv[2]))
    elif mode=="schedule":schedule()
    elif mode=="analyze":analyze()
    else:raise SystemExit("unknown command")
