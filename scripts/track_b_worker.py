#!/usr/bin/env python3
"""Remote, persistent Track B worker. Standard-library control plane.

No passwords or GPU-utilization queries. One attempt has one immutable request,
one output directory, one supervisor and one terminal receipt. A controller
disconnect does not terminate a detached attempt.
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"src"
# A host may have another checkout installed in its virtualenv (Mtech does).
# Pin both this worker and all child Python processes to this exact checkout.
sys.path.insert(0,str(SOURCE))
existing_pythonpath=os.environ.get("PYTHONPATH","")
os.environ["PYTHONPATH"]=(str(SOURCE)+os.pathsep+existing_pythonpath
                          if existing_pythonpath else str(SOURCE))
LEDGER=ROOT/"configs/track_b/jobs.jsonl"
MANIFEST=ROOT/"configs/track_b/manifest.json"
TERMINAL={"VERIFIED_COMPLETE","SCIENTIFIC_FAILURE","RESOURCE_FAILURE",
          "EXECUTION_FAILURE","INVALID_RESULT","PROFILE_COMPLETE","PROFILE_FAILURE"}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()


def atomic(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp."+str(os.getpid()))
    with tmp.open("w") as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n"); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)


def read(path):
    return json.loads(Path(path).read_text())


def canonical_json_value(value):
    """Normalize JSON-compatible values before comparing serialized configs.

    RunConfig can represent sequence-valued fields as tuples in memory, while
    the manifest round trip through JSON turns those same fields into lists.
    Canonical JSON normalization makes that representation difference
    irrelevant while retaining exact value and key checks.
    """
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def runtime_config_matches(expected, actual, run_dir):
    """Compare scientific config while binding output_dir to this attempt."""
    expected = dict(expected)
    actual = dict(actual)
    actual_output = actual.pop("output_dir", None)
    expected.pop("output_dir", None)
    if actual_output is not None and Path(actual_output).resolve() != Path(run_dir).resolve():
        return False
    return canonical_json_value(actual) == canonical_json_value(expected)


def command(argv,**kw):
    return subprocess.run(argv,cwd=ROOT,text=True,check=True,**kw)


def git_head():
    return command(["git","rev-parse","HEAD"],capture_output=True).stdout.strip()


def code_identity():
    from drift_aware_bgd.provenance import source_fingerprint
    return {"commit":git_head(),"package":source_fingerprint(),"ledger":sha(LEDGER),
            "worker":sha(__file__)}


def own_attempt(path,request):
    if path.exists():
        if not (path/"request.json").is_file() or read(path/"request.json")!=request:
            raise ValueError("Attempt identity conflict; never overwrite")
        return False
    path.mkdir(parents=True,exist_ok=False)
    atomic(path/"request.json",request)
    return True


def safe_component(value):
    if not isinstance(value,str) or not value or value in {".",".."} or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._" for c in value):
        raise ValueError("Unsafe attempt/job identity")
    return value


def attempt_path(state_root,job_id,attempt_id):
    return Path(state_root).resolve()/"attempts"/safe_component(job_id)/safe_component(attempt_id)


def event(state_root,body):
    f=Path(state_root)/"events.jsonl";f.parent.mkdir(parents=True,exist_ok=True)
    with f.open("a") as out:
        fcntl.flock(out,fcntl.LOCK_EX)
        out.write(json.dumps({"time":time.time(),**body},sort_keys=True,allow_nan=False)+"\n")
        out.flush();os.fsync(out.fileno())


def gpu_inventory():
    data=command(["nvidia-smi","--query-gpu=index,uuid,memory.total,memory.used,memory.free",
                  "--format=csv,noheader,nounits"],capture_output=True).stdout
    devices=[]
    for row in csv.reader(data.splitlines()):
        idx,uuid,total,used,free=(x.strip() for x in row)
        devices.append({"index":int(idx),"uuid":uuid,"total_mib":int(total),
                        "used_mib":int(used),"free_mib":int(free)})
    if not devices:
        raise RuntimeError("No NVIDIA GPU available")
    result=command(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory",
                    "--format=csv,noheader,nounits"],capture_output=True).stdout
    apps=[]
    for row in csv.reader(result.splitlines()):
        if not row:
            continue
        if len(row)!=3:
            raise RuntimeError("Unusable GPU process memory telemetry")
        uuid,pid,used=(x.strip() for x in row)
        apps.append({"uuid":uuid,"pid":int(pid),"used_mib":int(used)})
    return devices,apps


def probe(root):
    devices,apps=gpu_inventory()
    mem={}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if ":" in line:
            k,v=line.split(":",1)
            if k in {"MemTotal","MemAvailable"}:
                mem[k]=int(v.split()[0])//1024
    return {"identity":code_identity(),"gpus":devices,"apps":apps,
            "ram":mem,"disk_free_mib":shutil.disk_usage(root).free//2**20,
            "time":time.time()}


def alive(pid):
    try:
        # Dead/zombie process must not be treated as running.
        st=Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")",1)[1].split()[0]
        return st!="Z"
    except (OSError,ValueError,TypeError,IndexError):
        return False


def status(path):
    path=Path(path)
    if not (path/"request.json").exists():
        return {"state":"MISSING"}
    if not (path/"state.json").exists():
        launch=path/"launch.json"
        if launch.exists():
            p=read(launch).get("supervisor_pid")
            if alive(p):
                return {"state":"STARTING","supervisor_pid":p}
        if time.time()-(path/"request.json").stat().st_mtime<120:
            return {"state":"CLAIMED","reason":"Launch receipt not yet published"}
        return {"state":"NEEDS_AUDIT","reason":"Stale request without live supervisor; inspect attempt"}
    s=read(path/"state.json")
    if s.get("state") not in TERMINAL and not alive(s.get("supervisor_pid")):
        s={**s,"state":"NEEDS_AUDIT","reason":"Supervisor no longer alive; inspect child and artifacts"}
    return s


def inventory(state_root):
    root=Path(state_root)/"attempts"
    out=[]
    for request in sorted(root.glob("*/*/request.json")) if root.exists() else ():
        try:
            req=read(request);s=status(request.parent)
            out.append({"job_id":req["job"]["job_id"],"attempt_id":req["attempt_id"],
                        "request":req,"status":s})
        except (ValueError,OSError,KeyError) as e:
            out.append({"path":str(request),"status":{"state":"NEEDS_AUDIT","reason":str(e)}})
    return out


def legacy_processes():
    """Only identify same-user, same-checkout active legacy train commands.
    Never signal or terminate processes. Refuse possible duplicate launches.
    """
    hits=[]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid!=os.getuid():
                continue
            cwd=(p/"cwd").resolve()
            if cwd!=ROOT:
                continue
            argv=(p/"cmdline").read_bytes().split(b"\0")
            cmd=" ".join(x.decode(errors="replace") for x in argv)
            if ("drift_aware_bgd" in cmd and (" run " in cmd or "ensure-run" in cmd or
                    "vbs-neural" in cmd)):
                # Avoid returning command lines (they can contain private paths).
                hits.append(int(p.name))
        except (OSError,PermissionError):
            continue
    return hits


def prepare(root,data_root,download=False):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
    from drift_aware_bgd.track_b_plan import audit_ledger,read_ledger
    from drift_aware_bgd.config import RunConfig
    from drift_aware_bgd.data import load_mnist,load_cifar10
    from drift_aware_bgd.gaussian_benchmark import load_gaussian
    from drift_aware_bgd.provenance import source_fingerprint
    from drift_aware_bgd.training import train_run
    from drift_aware_bgd.experiments import validate_run
    import torch
    if command(["git","rev-parse","--abbrev-ref","HEAD"],capture_output=True).stdout.strip()!="main":
        raise ValueError("Production checkout must be on main")
    command(["git","diff","--quiet","HEAD","--","src","upstream","scripts","configs/track_b","tests"])
    result=audit_ledger(LEDGER,MANIFEST)
    log=root/"prepare.log"
    commands=[[sys.executable,"scripts/verify_upstream_integrity.py"],
              [sys.executable,"scripts/verify_foo_vb_integrity.py"],
              [sys.executable,"scripts/verify_vbs_integrity.py"],
              [sys.executable,"-m","compileall","-q","src","tests","scripts"],
              [sys.executable,"-m","pytest","-q"]]
    with log.open("w") as f:
        for argv in commands:
            subprocess.run(argv,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    # Verify datasets without mutating them unless the operator permits download.
    rows=read_ledger(LEDGER)
    prepared={}
    for name,loader in (("permuted",load_mnist),("cifar10",load_cifar10),("gaussian",load_gaussian)):
        row=next(r for r in rows if r["runner"]=="bgd" and r["config"]["stream"]["name"]==name)
        c=RunConfig.from_dict(row["config"])
        data=loader(c.stream) if name=="gaussian" else loader(c.stream,data_root,download=download)
        prepared[name]=[len(x[1]) for x in data]
        del data
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available on execution host")
    receipts=[]
    for idx in range(torch.cuda.device_count()):
        with torch.cuda.device(idx):
            x=torch.ones(32,device=f"cuda:{idx}");torch.cuda.synchronize(idx)
            if float(x.sum())!=32.0:
                raise RuntimeError("CUDA arithmetic smoke failure")
            receipts.append({"torch_index":idx,"name":torch.cuda.get_device_name(idx)})
    out={"state":"VERIFIED_PREPARATION","identity":code_identity(),"data_root":str(Path(data_root).resolve()),
         "data_lengths":prepared,"ledger_preflight":result,"cuda_smoke":receipts,
         "test_log_sha256":sha(log),"time":time.time()}
    atomic(root/"prepare.json",out);return out


def verify_preparation(root,data_root):
    p=Path(root)/"prepare.json"
    r=read(p)
    if (r.get("state")!="VERIFIED_PREPARATION" or r["identity"]!=code_identity() or
            r["data_root"]!=str(Path(data_root).resolve())):
        raise ValueError("Missing/stale host preparation receipt")
    return r


def validate_output(job,run_dir,data_root):
    from drift_aware_bgd.track_b_plan import digest
    from drift_aware_bgd.provenance import source_fingerprint
    run_dir=Path(run_dir)
    if job["runner"]=="bgd":
        from drift_aware_bgd.experiments import validate_run
        from drift_aware_bgd.config import RunConfig
        audit=validate_run(run_dir)
        manifest=read(run_dir/"manifest.json")
        expected=RunConfig.from_dict(job["config"]).as_dict()
        actual=RunConfig.from_dict(manifest["config"]).as_dict()
        if (not runtime_config_matches(expected, actual, run_dir) or
                manifest.get("evaluation_split")!=job["eval_split"]):
            raise ValueError("Output manifest does not match requested config/split")
        if not audit.get("valid") or not audit.get("source_code_matches_current"):
            raise ValueError("Independent run validation failed: "+str(audit.get("problems")))
        summary=read(run_dir/"summary.json")
        retention=summary.get("retention",{})
        info={"audit":audit,"summary_sha256":sha(run_dir/"summary.json"),
              "final_seen_accuracy":retention.get("final_mean_accuracy_seen"),
              "nll":summary.get("mean_prequential_nll"),
              "retention_auc":retention.get("mean_retention_auc")}
        if job["job_id"].startswith("B15-"):
            rows=[json.loads(s) for s in (run_dir/"prequential.jsonl").read_text().splitlines()]
            vals=[r["track_b_sgd_lr_proxy"] for r in rows if r["step"]>200
                  and r.get("track_b_sgd_lr_proxy") is not None
                  and math.isfinite(r["track_b_sgd_lr_proxy"]) and r["track_b_sgd_lr_proxy"]>0]
            if not vals:
                raise ValueError("Missing training-only LR calibration observations")
            info["sgd_binding"]={"point_lr":statistics.median(vals),"n":len(vals),
                                 "trace_sha256":sha(run_dir/"prequential.jsonl"),
                                 "warmup_steps":200,"source_job":job["job_id"]}
        return info
    from drift_aware_bgd.vbs_experiment import validate_vbs_experiment,VBSRunConfig
    audit=validate_vbs_experiment(run_dir,replay_heldout=True,data_root=data_root)
    manifest=read(run_dir/"vbs_manifest.json")
    if (not runtime_config_matches(VBSRunConfig.from_dict(job["config"]).as_dict(),
                                   VBSRunConfig.from_dict(manifest["config"]).as_dict(),
                                   run_dir) or
            manifest.get("eval_split")!=job["eval_split"] or
            manifest.get("code_fingerprint")!=source_fingerprint() or not audit.get("valid")):
        raise ValueError("VBS-specific validation failed: "+str(audit))
    return {"audit":audit,"summary_sha256":sha(run_dir/"vbs_summary.json")}


def classify_failure(run_dir,log):
    fail=Path(run_dir)/"failure.json"
    record=read(fail) if fail.exists() else {}
    # Read only bounded tail; do not load enormous logs.
    with Path(log).open("rb") as f:
        f.seek(max(0,f.seek(0,2)-65536));tail=f.read().decode(errors="replace").lower()
    if "cuda out of memory" in tail or "outofmemoryerror" in tail:
        return "RESOURCE_FAILURE",record
    # Exception type alone cannot establish a scientific failure. Preserve
    # the failure record for review; only a validated diagnosis may promote
    # an attempt to SCIENTIFIC_FAILURE.
    return "EXECUTION_FAILURE",record


def execute(request_path):
    request_path=Path(request_path)
    request=read(request_path); job=request["job"]; path=request_path.parent
    root=Path(request["state_root"]); gpu=request["gpu_uuid"]
    run_dir=path/"run";job=dict(job); cfg=dict(job["config"]);cfg.update(output_dir=str(run_dir),device="cuda")
    job["config"]=cfg
    config_file=path/"config.json";atomic(config_file,cfg)
    state={"job_id":job["job_id"],"attempt_id":request["attempt_id"],
           "state":"STARTING","supervisor_pid":os.getpid(),"gpu_uuid":gpu,
           "profile":job["profile"],"run_dir":str(run_dir),"started":time.time(),
           "identity":code_identity(),"mode":request["mode"],"config_sha256":sha(config_file)}
    atomic(path/"state.json",state)
    log=path/"train.log";peak=0;profile=request["mode"]=="profile"
    try:
        verify_preparation(root,request["data_root"])
        if state["identity"]!=request["identity"]:
            raise ValueError("Source/ledger identity changed before launch")
        args=[sys.executable,"-m","drift_aware_bgd","run" if job["runner"]=="bgd" else "vbs-neural",
              "--config",str(config_file),"--device","cuda","--data-root",request["data_root"],
              "--no-download","--eval-split",job["eval_split"]]
        if profile:
            # Initial held-out evaluation and partial final checkpoint execute;
            # a short partial pilot is not scientific evidence.
            args+=["--stop-after",str(min(cfg["stream"]["total_steps"],5 if job["profile"]=="diagonal_fp64" else 20))]
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        with log.open("w") as f:
            proc=subprocess.Popen(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            state.update(state="RUNNING",child_pid=proc.pid);atomic(path/"state.json",state)
            if profile:
                # Active resource measurement, not passive fleet health polling.
                while proc.poll() is None:
                    try:
                        _,apps=gpu_inventory()
                        peak=max(peak,sum(a["used_mib"] for a in apps
                            if a["uuid"]==gpu and a["pid"]==proc.pid))
                    except (ValueError,RuntimeError,subprocess.SubprocessError):
                        pass
                    time.sleep(1)
                rc=proc.wait()
            else:
                rc=proc.wait()
        state.update(returncode=rc,finished=time.time(),profile_peak_mib=peak)
        if profile:
            if rc==0 and peak>0:
                receipt={"identity":state["identity"],"gpu_uuid":gpu,"profile":job["profile"],
                         "representative_job":job["job_id"],"peak_mib":peak,
                         "reserve_mib":max(peak+512,math.ceil(peak*1.25)),
                         "profile_attempt":request["attempt_id"],"log_sha256":sha(log),
                         "status":"MEASURED_PARTIAL_PROFILE"}
                atomic(root/"profiles"/safe_component(gpu)/(safe_component(job["profile"])+".json"),receipt)
                state.update(state="PROFILE_COMPLETE",profile_receipt=receipt)
            else:
                state.update(state="PROFILE_FAILURE",reason="Partial profile failed or no process memory observed")
        elif rc==0:
            try:
                state.update(state="VERIFIED_COMPLETE",**validate_output(job,run_dir,request["data_root"]))
            except Exception as e:
                state.update(state="INVALID_RESULT",reason=str(e))
        else:
            kind,evidence=classify_failure(run_dir,log)
            state.update(state=kind,failure=evidence)
    except Exception as e:
        state.update(state="PROFILE_FAILURE" if profile else "EXECUTION_FAILURE",
                     reason=f"{type(e).__name__}: {e}",finished=time.time())
    atomic(path/"state.json",state)
    event(root,{"event":"terminal","job_id":job["job_id"],"attempt_id":request["attempt_id"],
                "state":state["state"],"gpu_uuid":gpu,"mode":request["mode"]})
    return state


def start(request):
    root=Path(request["state_root"]).resolve()
    path=attempt_path(root,request["job"]["job_id"],request["attempt_id"])
    verify_preparation(root,request["data_root"])
    if request["identity"]!=code_identity():
        raise ValueError("Controller source identity mismatch")
    # Host preparation already validated the immutable full ledger and hash.
    roster={r["job_id"]:r for r in (json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip())}
    original=roster[request["job"]["job_id"]]
    expected=dict(original);requested=request["job"]
    if original.get("binding"):
        expected=json.loads(json.dumps(original))
        binding=request.get("binding_receipt")
        if not binding or binding["source_job"]!=original["binding"]["source_job"]:
            raise ValueError("Missing or wrong frozen learning-rate binding")
        expected["config"]["bgd"]["point_lr"]=binding["point_lr"]
    if expected!=requested:
        raise ValueError("Request differs from immutable ledger")
    with (root/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():
            if not (path/"request.json").is_file() or read(path/"request.json")!=request:
                raise ValueError("Attempt identity conflict")
            return status(path)
        attempts=inventory(root)
        for r in attempts:
            if (r.get("job_id")==requested["job_id"] and
                    r.get("attempt_id")!=request["attempt_id"] and
                    r.get("request",{}).get("mode")=="production" and
                    r["status"].get("state") not in TERMINAL):
                raise RuntimeError("Existing live or unaudited same-job attempt")
        # Recheck actual free memory inside the host launch lock, including
        # delayed allocations from other Track B attempts on the same GPU.
        p=probe(root)
        gpu=next((d for d in p["gpus"] if d["uuid"]==request["gpu_uuid"]),None)
        if gpu is None:raise ValueError("Requested GPU no longer present")
        reserve=request["reserve_mib"]
        if not isinstance(reserve,int) or isinstance(reserve,bool) or reserve<1:
            raise ValueError("Invalid memory reservation")
        margin=max(512,math.ceil(.02*gpu["total_mib"]),request.get("headroom_mib",512))
        growth=0
        for r in attempts:
            q=r.get("request",{});s=r["status"]
            if q.get("gpu_uuid")!=gpu["uuid"] or s["state"] in TERMINAL:continue
            used=sum(a["used_mib"] for a in p["apps"] if a["uuid"]==gpu["uuid"] and a["pid"]==s.get("child_pid"))
            growth+=max(0,q.get("reserve_mib",0)-used)
        if (gpu["free_mib"]-margin-growth<reserve or
            p["ram"].get("MemAvailable",0)<request.get("minimum_available_ram_mib",2048) or
            p["disk_free_mib"]<request.get("minimum_free_disk_mib",20480)):
            return {"state":"NOT_ADMITTED","reason":"Host memory, disk or GPU reservation no longer fits"}
        own_attempt(path,request)
        with (path/"supervisor.log").open("a") as f:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"execute",
                                   "--request",str(path/"request.json")],
                                  cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,
                                  start_new_session=True,close_fds=True)
        atomic(path/"launch.json",{"supervisor_pid":proc.pid,"time":time.time()})
        # Do not overwrite a faster child's STARTING/RUNNING state.
        return {"state":"STARTING","supervisor_pid":proc.pid,"gpu_uuid":request["gpu_uuid"],
                "job_id":requested["job_id"],"attempt_id":request["attempt_id"]}


def historical(job,data_root):
    """Read-only evidence reconciliation; no mutation or scientific retries."""
    from drift_aware_bgd.config import RunConfig
    from drift_aware_bgd.experiments import validate_run
    h=job["historical"];run_dir=(ROOT/h["output_dir"]).resolve()
    if ROOT not in run_dir.parents:
        raise ValueError("Historical path outside checkout")
    if not (run_dir/"manifest.json").exists():
        return {"state":"MISSING"}
    m=read(run_dir/"manifest.json")
    def norm(c):
        v=RunConfig.from_dict(c).as_dict()
        for k in ("device","output_dir"):
            v.pop(k,None)
        return v
    if norm(m["config"])!=norm(job["config"]) or m.get("code_fingerprint")!=h["source_fingerprint"]:
        return {"state":"NEEDS_AUDIT","reason":"Historical config/source mismatch"}
    if m.get("status")=="completed":
        audit=validate_run(run_dir)
        if audit.get("valid"):
            summary=read(run_dir/"summary.json")
            return {"state":"VERIFIED_COMPLETE","historical":True,"run_dir":str(run_dir),
                    "audit":audit,"summary_sha256":sha(run_dir/"summary.json"),
                    "nll":summary.get("mean_prequential_nll"),
                    "retention_auc":summary.get("retention",{}).get("mean_retention_auc")}
        return {"state":"NEEDS_AUDIT","reason":audit.get("problems")}
    if h["status"]=="historical_scientific_failure" and (run_dir/"failure.json").exists():
        f=read(run_dir/"failure.json")
        if f.get("type")=="FloatingPointError":
            return {"state":"SCIENTIFIC_FAILURE","historical":True,"failure":f,"run_dir":str(run_dir)}
    return {"state":"INTERRUPTED","run_dir":str(run_dir),
            "checkpoint_present":(run_dir/"training_checkpoint.pt").is_file(),
            "reason":"Do not resume using a changed source fingerprint"}


def wait_terminal(path):
    """Linux inotify completion notification; fallback health check >=600 s."""
    import ctypes
    import select
    path=Path(path)
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_CLOEXEC)
    if fd<0:
        raise OSError(ctypes.get_errno(),"inotify unavailable")
    try:
        if libc.inotify_add_watch(fd,os.fsencode(path),0x00000008|0x00000080|0x00000100)<0:
            raise OSError(ctypes.get_errno(),"inotify watch unavailable")
        while True:
            s=status(path)
            if s["state"] in TERMINAL or s["state"] in {"MISSING","NEEDS_AUDIT"}:
                return s
            ready,_,_=select.select([fd],[],[],600)
            if ready:
                os.read(fd,65536)
    finally:
        os.close(fd)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("prepare","probe","inventory","start","status","execute","historical","historicals","profiles","legacy","events","wait","collect","checkpoint-probe","paper-inference"))
    p.add_argument("--state-root",default="results/track_b_runtime")
    p.add_argument("--data-root",default="data")
    p.add_argument("--download",action="store_true")
    p.add_argument("--request");p.add_argument("--job-id");p.add_argument("--attempt-id")
    a=p.parse_args(); root=Path(a.state_root).resolve();root.mkdir(parents=True,exist_ok=True)
    if a.action=="events":
        events=root/"events.jsonl";events.touch(exist_ok=True)
        # An event channel, not repeated device status queries.
        os.execvp("tail",["tail","-n","0","-F",str(events)])
    elif a.action=="prepare": out=prepare(root,a.data_root,a.download)
    elif a.action=="probe":out=probe(root)
    elif a.action=="inventory":out=inventory(root)
    elif a.action=="start":out=start(json.load(sys.stdin))
    elif a.action=="execute":out=execute(a.request)
    elif a.action=="status":out=status(attempt_path(root,a.job_id,a.attempt_id))
    elif a.action=="wait":out=wait_terminal(attempt_path(root,a.job_id,a.attempt_id))
    elif a.action=="historical":out=historical(json.load(sys.stdin),a.data_root)
    elif a.action=="historicals":
        out={}
        for job in json.load(sys.stdin):
            try:out[job["job_id"]]=historical(job,a.data_root)
            except Exception as e:out[job["job_id"]]={"state":"NEEDS_AUDIT","reason":str(e)}
    elif a.action in {"collect","checkpoint-probe","paper-inference"}:
        from drift_aware_bgd.track_b_evidence import collect_run,checkpoint_probe
        req=json.load(sys.stdin);run=Path(req["run_dir"]).resolve()
        allowed=[ROOT/"results",root]
        if not any(run==p.resolve() or p.resolve() in run.parents for p in allowed):
            raise ValueError("Evidence path escapes authorized results roots")
        if a.action=="collect":
            out=collect_run(req["job"],run)
        elif a.action=="checkpoint-probe":
            out=checkpoint_probe(run,data_root=a.data_root)
        else:
            from drift_aware_bgd.historical_inference import audit_completed_original_inference
            target=root/"auxiliary"/(safe_component(req["job"]["job_id"])+"-inference.json")
            target.parent.mkdir(parents=True,exist_ok=True)
            out=audit_completed_original_inference(run,data_root=a.data_root,output=target,device="cpu")
    elif a.action=="profiles":
        out=[read(x) for x in sorted((root/"profiles").glob("*/*.json"))] if (root/"profiles").exists() else []
    else:out=legacy_processes()
    print(json.dumps(out,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
