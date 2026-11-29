#!/usr/bin/env python3
"""Single-coordinator, five-GPU Track B dispatch, with an immutable roster.

This script is intentionally stdlib-only apart from local plan validation.
SSH host aliases and paths are local operator inputs; secrets never enter
the ledger. Worker supervisors live on the execution hosts.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import shlex
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
LEDGER=ROOT/"configs/track_b/jobs.jsonl"
MANIFEST=ROOT/"configs/track_b/manifest.json"
POLL_SECONDS=600
ACTIVE={"CLAIMED","STARTING","RUNNING"}
POSSIBLY_LIVE=ACTIVE|{"NEEDS_AUDIT"}
SCIENTIFIC_TERMINAL={"VERIFIED_COMPLETE","SCIENTIFIC_FAILURE"}
BAD_TERMINAL={"INVALID_RESULT","EXECUTION_FAILURE","RESOURCE_FAILURE",
              "NEEDS_AUDIT","BLOCKED_DEPENDENCY","BLOCKED_GATE","BLOCKED_PROFILE",
              "BLOCKED_CAPACITY","HISTORICAL_NEEDS_AUDIT"}
REMOTE_TERMINAL=SCIENTIFIC_TERMINAL|{"INVALID_RESULT","EXECUTION_FAILURE","RESOURCE_FAILURE"}
READY={"PENDING","RETRY_READY"}


def atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w") as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_fleet(path):
    data=json.loads(Path(path).read_text())
    hosts=data["hosts"]
    if len(hosts)!=4 or sum(len(h["gpu_indices"]) for h in hosts)!=5:
        raise ValueError("Track B requires four execution hosts and five explicitly authorized GPUs")
    if len({h["name"] for h in hosts})!=4 or len({h["ssh"] for h in hosts})!=4:
        raise ValueError("Duplicate fleet host identity")
    required={"name","ssh","repo","python","data_root","state_root","gpu_indices"}
    for h in hosts:
        if not required<=set(h):
            raise ValueError("Incomplete host configuration")
        if not h["ssh"] or h["ssh"].startswith("-") or any(c.isspace() for c in h["ssh"]):
            raise ValueError("Use a verified local SSH alias")
        if any(not Path(h[k]).is_absolute() for k in ("repo","python","data_root","state_root")):
            raise ValueError("Use discovered absolute execution paths")
        if len(set(h["gpu_indices"]))!=len(h["gpu_indices"]):
            raise ValueError("Duplicate GPU index")
        if any(not isinstance(i,int) or isinstance(i,bool) or i<0 for i in h["gpu_indices"]):
            raise ValueError("Invalid GPU index")
    if sorted(len(h["gpu_indices"]) for h in hosts)!=[1,1,1,2]:
        raise ValueError("Expected three single-GPU hosts and one two-GPU host")
    return data


def ssh_argv(h,action,*extra):
    cmd="cd "+shlex.quote(h["repo"])+" && "+shlex.join([
        h["python"],"scripts/track_b_worker.py",action,"--state-root",h["state_root"],
        "--data-root",h["data_root"],*extra])
    return ["ssh","-o","BatchMode=yes","-o","ConnectTimeout=15",h["ssh"],cmd]


def remote(h,action,*extra,payload=None,timeout=180):
    p=subprocess.run(ssh_argv(h,action,*extra),input=None if payload is None else json.dumps(payload),
        text=True,capture_output=True,timeout=timeout,check=False)
    if p.returncode:
        raise RuntimeError(f"{h['name']} {action} failed (exit {p.returncode}); "+p.stderr[-2000:])
    try:
        return json.loads(p.stdout)
    except ValueError as e:
        raise RuntimeError(f"{h['name']} {action}: invalid worker JSON") from e


def read_jobs():
    from drift_aware_bgd.track_b_plan import audit_ledger,read_ledger
    audit_ledger(LEDGER,MANIFEST)
    return {r["job_id"]:r for r in read_ledger(LEDGER)}


def fresh_state(jobs):
    return {"schema":"track-b-fleet-state-v1","ledger_sha256":sha(LEDGER),
        "jobs":{k:{"state":"PENDING","attempts":[]} for k in jobs},
        "last_passive_poll":0.0,"reserve_overrides":{},"events":[]}


def reserve_key(host,gpu,profile):
    return "|".join((host,gpu,profile))


def profile_identity_matches(profile_identity,current_identity):
    """Keep measured VRAM profiles when only coordinator code changed."""
    return all(profile_identity.get(k)==current_identity.get(k)
               for k in ("ledger","package","worker"))


def available_mib(device,apps,active,profiles,headroom_mib):
    """Memory not yet allocated by active/starting attempts is still reserved."""
    growth=0
    for record in active:
        if record.get("gpu_uuid")!=device["uuid"]:
            continue
        used=sum(a["used_mib"] for a in apps if
                 a["uuid"]==device["uuid"] and a["pid"]==record.get("child_pid"))
        growth+=max(0,record["reserve_mib"]-used)
    return max(0,device["free_mib"]-headroom_mib-growth)


def check_gate(job,states):
    deps=job.get("depends_on",[])
    if any(states[d]["state"] in BAD_TERMINAL or states[d]["state"]=="SCIENTIFIC_FAILURE" for d in deps):
        return "BLOCKED_DEPENDENCY","Prerequisite has no verified successful result"
    if not all(states[d]["state"]=="VERIFIED_COMPLETE" for d in deps):
        return "WAIT",None
    gate=job.get("gate")
    if gate:
        if gate["kind"]!="cifar_competence":
            return "BLOCKED_GATE","Unknown gate"
        vals=[states[d].get("result",{}).get("final_seen_accuracy") for d in deps]
        if (not vals or any(not isinstance(x,(int,float)) or not math.isfinite(x) for x in vals)
                or min(vals)<gate["minimum_individual_accuracy"]
                or sum(vals)/len(vals)<gate["minimum_mean_accuracy"]):
            return "BLOCKED_GATE","Stationary CIFAR competence requirement not met"
    return "READY",None


def resolve_binding(job,states):
    q=copy.deepcopy(job)
    if not q.get("binding"):
        return q,None
    source=q["binding"]["source_job"]
    receipt=states[source].get("result",{}).get("sgd_binding")
    if (not receipt or receipt.get("source_job")!=source or
            not isinstance(receipt.get("point_lr"),(int,float)) or
            not math.isfinite(receipt["point_lr"]) or receipt["point_lr"]<=0 or
            receipt.get("warmup_steps")!=q["binding"]["warmup_steps"]):
        raise ValueError("Missing valid training-only SGD LR calibration receipt")
    q["config"]["bgd"]["point_lr"]=receipt["point_lr"]
    return q,receipt


class Controller:
    def __init__(self,fleet,jobs,path):
        self.fleet=fleet;self.hosts={h["name"]:h for h in fleet["hosts"]};self.jobs=jobs
        self.path=Path(path).resolve();self.path.parent.mkdir(parents=True,exist_ok=True)
        self.lock=self.path.with_suffix(".lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.state=json.loads(self.path.read_text()) if self.path.exists() else fresh_state(jobs)
        if self.state["ledger_sha256"]!=sha(LEDGER) or set(self.state["jobs"])!=set(jobs):
            raise ValueError("Immutable ledger changed; explicit campaign migration required")
        self.states=self.state["jobs"]
        self.inventory={};self.probes={};self.profiles={}
        self.errors={};self.selector=selectors.DefaultSelector();self.watchers={};self.buffers={}
        self.save()

    def save(self):
        atomic(self.path,self.state)

    def note(self,kind,**kw):
        e={"time":time.time(),"event":kind,**kw}
        self.state["events"].append(e)
        with self.path.with_suffix(".jsonl").open("a") as f:
            f.write(json.dumps(e,sort_keys=True,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
        self.save()

    def all_remote(self,action,**kw):
        out={}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.hosts)) as pool:
            fs={pool.submit(remote,h,action,**kw):name for name,h in self.hosts.items()}
            for f in concurrent.futures.as_completed(fs):
                name=fs[f]
                try:
                    out[name]=f.result();self.errors.pop(name+":"+action,None)
                except Exception as e:
                    self.errors[name+":"+action]=str(e)
        return out

    def reconcile_inventory(self,only=None):
        names=list(self.hosts) if only is None else list(only)
        for name in names:
            try:
                self.inventory[name]=remote(self.hosts[name],"inventory")
            except Exception as e:
                self.errors[name+":inventory"]=str(e)
                self.inventory.pop(name,None)
        seen={}
        for host,attempts in self.inventory.items():
            for a in attempts:
                req=a.get("request",{})
                if req.get("mode")!="production" or a.get("job_id") not in self.jobs:
                    continue
                if req.get("identity",{}).get("ledger")!=self.state["ledger_sha256"]:
                    continue
                seen.setdefault(a["job_id"],[]).append((host,a))
        for job,attempts in seen.items():
            record=self.states[job]
            active=[(h,a) for h,a in attempts if a["status"]["state"] in ACTIVE|{"NEEDS_AUDIT"}]
            if len(active)>1:
                record.update(state="NEEDS_AUDIT",reason="Multiple possible live attempts; do not relaunch")
                continue
            # Never overwrite a newer durable claim with an older terminal attempt.
            if record["state"] in ACTIVE and record.get("attempt_id"):
                exact=[x for x in attempts if x[1]["attempt_id"]==record["attempt_id"]]
                if not exact:
                    continue
                chosen=exact[0]
            else:
                chosen=active[0] if active else max(attempts,key=lambda x:x[1]["attempt_id"])
            host,a=chosen
            if record.get("attempt_id") and record.get("host") not in self.inventory:
                # An unreachable assigned host may still own the logical run.
                continue
            if record.get("historical_reused"):
                record.update(state="NEEDS_AUDIT",reason="Historical reuse and production attempt coexist")
                continue
            req=a["request"];rs=a["status"];aid=a["attempt_id"]
            if not any(x["attempt_id"]==aid for x in record["attempts"]):
                record["attempts"].append({"attempt_id":aid,"host":host,"gpu_uuid":req["gpu_uuid"],
                    "reserve_mib":req.get("reserve_mib",0),"identity":req["identity"]})
            # A terminal attempt has already been reviewed and queued for retry.
            # Never roll a deliberate retry-ready state back to the same terminal attempt.
            if record["state"]=="RETRY_READY" and record.get("reviewed_attempt")==aid:
                continue
            # Preserve a reviewed scientific failure when the same immutable
            # terminal attempt is rediscovered during later fleet polls.
            if record["state"]=="SCIENTIFIC_FAILURE" and record.get("reviewed_attempt")==aid:
                continue
            record.update(host=host,attempt_id=aid,gpu_uuid=req["gpu_uuid"],
                profile=req["job"]["profile"],reserve_mib=req.get("reserve_mib",0),
                child_pid=rs.get("child_pid"),state=rs["state"],result=rs)
            if rs["state"]=="RESOURCE_FAILURE" and record.get("reviewed_attempt")!=aid:
                record["reviewed_attempt"]=aid
                if len(record["attempts"])<3:
                    key=reserve_key(host,req["gpu_uuid"],req["job"]["profile"])
                    self.state["reserve_overrides"][key]=max(req.get("reserve_mib",0)+512,
                            math.ceil(req.get("reserve_mib",0)*1.35))
                    record.update(state="RETRY_READY",reason="OOM: raised VRAM reserve; unchanged science")
            elif rs["state"] in REMOTE_TERMINAL:
                record["reviewed_attempt"]=aid
        self.save()

    def refresh_probes(self):
        self.probes=self.all_remote("probe")
        for name,p in self.probes.items():
            if p["identity"]["ledger"]!=self.state["ledger_sha256"]:
                raise ValueError("Host ledger mismatch: "+name)
        local_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        identities=[p["identity"] for p in self.probes.values()]
        if any(i["commit"]!=local_head for i in identities):
            raise ValueError("Remote commit differs from coordinator checkout")
        if identities and any(i!=identities[0] for i in identities):
            raise ValueError("Fleet source/worker identity mismatch")
        return self.probes

    def refresh_profiles(self):
        raw=self.all_remote("profiles")
        self.profiles={}
        for host,profiles in raw.items():
            if host not in self.probes:continue
            for p in profiles:
                if (profile_identity_matches(p.get("identity",{}),self.probes[host]["identity"])
                        and p.get("status")=="MEASURED_PARTIAL_PROFILE"):
                    self.profiles[reserve_key(host,p["gpu_uuid"],p["profile"])]=p
        return self.profiles

    def reconcile_history(self):
        # Batch requests to avoid hundreds of SSH sessions and Python imports.
        selected=[j for j in self.jobs.values() if j.get("historical") and
                  self.states[j["job_id"]]["state"] in {"PENDING","HISTORICAL_NEEDS_AUDIT"}]
        if not selected:
            return
        replies=self.all_remote("historicals",payload=selected,timeout=None)
        for job in selected:
            jid=job["job_id"]
            matches=[(name,answer[jid]) for name,answer in replies.items()
                     if jid in answer and answer[jid]["state"]!="MISSING"]
            terminal=[(h,v) for h,v in matches if v["state"] in SCIENTIFIC_TERMINAL]
            if terminal:
                # If multiple copies disagree, require audit instead of choosing a winner.
                if len({(v["state"],v.get("summary_sha256"),json.dumps(v.get("failure"),sort_keys=True)) for _,v in terminal})>1:
                    self.states[jid].update(state="HISTORICAL_NEEDS_AUDIT",reason="Conflicting historical outcomes")
                else:
                    h,v=terminal[0]
                    self.states[jid].update(state=v["state"],historical_reused=True,host=h,result=v)
            elif job["historical"]["status"] in {"historical_success","historical_scientific_failure"}:
                self.states[jid].update(state="HISTORICAL_NEEDS_AUDIT",reason="Archived terminal evidence needs live validation",candidates=matches)
            elif any(v["state"]=="NEEDS_AUDIT" for _,v in matches):
                self.states[jid].update(state="HISTORICAL_NEEDS_AUDIT",reason="Historical identity/artifact conflict",candidates=matches)
            elif len(replies)!=4:
                self.states[jid].update(state="HISTORICAL_NEEDS_AUDIT",reason="Incomplete historical fleet scan",candidates=matches)
            else:
                self.states[jid]["historical_candidates"]=matches
        self.save()

    def check_legacy(self):
        found=self.all_remote("legacy")
        if len(found)!=4:
            raise RuntimeError("Cannot establish fleet-wide duplicate-run safety")
        for host,pids in found.items():
            known={a["status"].get("child_pid") for a in self.inventory.get(host,[])}
            extra=set(pids)-known
            if extra:
                raise RuntimeError(f"{host}: active legacy research processes {sorted(extra)}; reconcile/adopt before launching")
        return found

    def open_events(self):
        for name,h in self.hosts.items():
            if name in self.watchers:continue
            proc=subprocess.Popen(ssh_argv(h,"events"),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,bufsize=0)
            self.watchers[name]=proc;self.buffers[name]=b""
            self.selector.register(proc.stdout,selectors.EVENT_READ,name)

    def await_event(self,seconds):
        events=[]
        if not self.watchers:
            time.sleep(max(0,seconds));return events
        # One monotonic timeout, not repeated passive status queries.
        deadline=time.monotonic()+max(0,seconds)
        while time.monotonic()<deadline:
            ready=self.selector.select(max(0,deadline-time.monotonic()))
            if not ready:break
            for key,_ in ready:
                name=key.data;data=os.read(key.fileobj.fileno(),65536)
                if not data:
                    self.selector.unregister(key.fileobj)
                    self.watchers.pop(name,None);self.buffers.pop(name,None)
                    continue
                self.buffers[name]+=data
                lines=self.buffers[name].split(b"\n");self.buffers[name]=lines.pop()
                for line in lines:
                    try:
                        e=json.loads(line)
                        if e.get("event")=="terminal":events.append((name,e))
                    except ValueError:pass
            if events:break
        return events

    def ready_jobs(self):
        result=[]
        for jid,job in self.jobs.items():
            if self.states[jid]["state"] not in READY:continue
            gate,reason=check_gate(job,self.states)
            if gate.startswith("BLOCKED"):
                self.states[jid].update(state=gate,reason=reason)
            elif gate=="READY":
                result.append(job)
        # Corrected retries first; then independently frozen priority, shortest jobs first.
        return sorted(result,key=lambda j:(self.states[j["job_id"]]["state"]!="RETRY_READY",
                    j["priority"],j["config"]["stream"]["total_steps"],j["job_id"]))

    def placement(self,job):
        candidates=[]
        for name,h in self.hosts.items():
            if name not in self.probes or name not in self.inventory:continue
            p=self.probes[name]
            if (p["ram"].get("MemAvailable",0)<self.fleet.get("minimum_available_ram_mib",2048)
                    or p["disk_free_mib"]<self.fleet.get("minimum_free_disk_mib",20480)):
                continue
            active=[r for r in self.states.values() if r.get("host")==name and r["state"] in POSSIBLY_LIVE]
            for d in p["gpus"]:
                if d["index"] not in h["gpu_indices"]:continue
                exclusion=self.fleet.get("gpu_training_seed_exclusions",{}).get(d["uuid"],{})
                excluded_seeds=(exclusion if isinstance(exclusion,list) else
                                exclusion.get("training_seeds",[]))
                cfg=job.get("config",{});stream=cfg.get("stream",{})
                training_seed=stream.get("training_seed",cfg.get("seed"))
                if training_seed in excluded_seeds:continue
                key=reserve_key(name,d["uuid"],job["profile"]);profile=self.profiles.get(key)
                if not profile:continue
                reserve=max(profile["reserve_mib"],self.state["reserve_overrides"].get(key,0))
                margin=max(self.fleet.get("minimum_gpu_headroom_mib",512),math.ceil(d["total_mib"]*.02))
                available=available_mib(d,p["apps"],active,self.profiles,margin)
                if reserve<=available:
                    # Spread starts across the five devices before stacking
                    # attempts on a GPU. Among equally loaded devices, prefer
                    # the one with more post-admission headroom. This raises
                    # fleet throughput while retaining strict VRAM admission.
                    gpu_active=[r for r in active if r.get("gpu_uuid")==d["uuid"]]
                    campaign_fraction=sum(r.get("reserve_mib",0) for r in gpu_active)/d["total_mib"]
                    candidates.append(((campaign_fraction,-(available-reserve)),
                                       name,d["uuid"],reserve))
        return min(candidates) if candidates else None

    def launch(self,job,placement):
        _,host,gpu,reserve=placement;jid=job["job_id"];record=self.states[jid]
        q,binding=resolve_binding(job,self.states)
        aid=f"a{len(record['attempts'])+1:04d}-{uuid.uuid4().hex[:10]}"
        request={"job":q,"attempt_id":aid,"gpu_uuid":gpu,"reserve_mib":reserve,
                 "state_root":self.hosts[host]["state_root"],"data_root":self.hosts[host]["data_root"],
                 "identity":self.probes[host]["identity"],"mode":"production",
                 "headroom_mib":self.fleet.get("minimum_gpu_headroom_mib",512),
                 "minimum_available_ram_mib":self.fleet.get("minimum_available_ram_mib",2048),
                 "minimum_free_disk_mib":self.fleet.get("minimum_free_disk_mib",20480)}
        if binding:request["binding_receipt"]=binding
        # Claim must be durable before the remote side-effect.
        record["attempts"].append({"attempt_id":aid,"host":host,"gpu_uuid":gpu,
            "reserve_mib":reserve,"identity":request["identity"]})
        record.update(state="CLAIMED",attempt_id=aid,host=host,gpu_uuid=gpu,profile=job["profile"],
                      reserve_mib=reserve,child_pid=None,request=request)
        self.note("claim",job_id=jid,attempt_id=aid,host=host,gpu_uuid=gpu,reserve_mib=reserve)
        try:
            result=remote(self.hosts[host],"start",payload=request)
            if result["state"]=="NOT_ADMITTED":
                # No remote attempt exists. Admission refusal is not a training attempt.
                record["attempts"].pop();record.update(state="PENDING",reason=result["reason"])
                record.pop("attempt_id",None);record.pop("request",None)
                self.note("admission_refused",job_id=jid,host=host,reason=result["reason"])
                return False
            record.update(state=result["state"],child_pid=result.get("child_pid"),result=result)
            self.note("launch",job_id=jid,attempt_id=aid,host=host,state=result["state"])
        except Exception as e:
            # Unknown launch outcome: keep claimed. Never retry on another host
            # until authoritative reconciliation proves the attempt absent.
            record["reason"]=str(e);self.note("launch_uncertain",job_id=jid,attempt_id=aid,host=host)
        return True

    def reconcile_claims(self):
        for jid,r in self.states.items():
            if r["state"] not in ACTIVE:continue
            host=r["host"]
            if host not in self.inventory:continue
            exists=any(x.get("attempt_id")==r.get("attempt_id") and x.get("job_id")==jid
                       for x in self.inventory[host])
            if not exists:
                # A claimed request could have been interrupted before SSH delivery.
                # Only retry identical attempt ID on the SAME host, idempotently.
                if r["state"]=="CLAIMED" and r.get("request"):
                    try:
                        s=remote(self.hosts[host],"start",payload=r["request"])
                        if s["state"]=="NOT_ADMITTED":
                            r["attempts"]=[x for x in r["attempts"] if x["attempt_id"]!=r["attempt_id"]]
                            r.update(state="PENDING",reason=s["reason"]);r.pop("attempt_id",None);r.pop("request",None)
                        else:r.update(state=s["state"],result=s)
                    except Exception as e:r["reason"]=str(e)
                else:r.update(state="NEEDS_AUDIT",reason="Previously running attempt missing on host")
        self.save()

    def summary(self):
        counts={}
        for r in self.states.values():counts[r["state"]]=counts.get(r["state"],0)+1
        return {"logical_jobs":len(self.states),"states":counts,
                "attempts":sum(len(x["attempts"]) for x in self.states.values()),
                "errors":self.errors,"state_path":str(self.path)}

    def run(self):
        # Initial reconciliation is active preparation, not passive monitoring.
        self.reconcile_inventory()
        if len(self.inventory)!=4:
            raise RuntimeError("Initial four-host inventory incomplete; no duplicate-safe launch possible")
        self.check_legacy();self.reconcile_history();self.refresh_probes();self.refresh_profiles()
        if len(self.probes)!=4:
            raise RuntimeError("Initial four-host probe incomplete")
        for name,h in self.hosts.items():
            if not set(h["gpu_indices"])<={d["index"] for d in self.probes[name]["gpus"]}:
                raise ValueError("Authorized GPU unavailable: "+name)
        self.reconcile_claims();self.open_events()
        while True:
            dispatched=False
            for job in self.ready_jobs():
                place=self.placement(job)
                if place is None:continue
                dispatched=self.launch(job,place)
                # Reconcile and refresh after actual launch; this is active admission.
                self.reconcile_inventory([place[1]])
                self.refresh_probes()
                break
            if dispatched:continue
            active=any(r["state"] in ACTIVE for r in self.states.values())
            pending=self.ready_jobs()
            if not active and not pending:
                self.save();return self.summary()
            # If a family has no measured profile on any of the five GPUs, fail
            # closed for that block rather than stall the rest of the campaign.
            for job in pending:
                keys=[k for k in self.profiles if k.endswith("|"+job["profile"])]
                if not keys:
                    self.states[job["job_id"]].update(state="BLOCKED_PROFILE",
                        reason="No valid measured profile for this family")
                elif len(self.probes)==4:
                    fits=False
                    for name,p in self.probes.items():
                        for d in p["gpus"]:
                            if d["index"] not in self.hosts[name]["gpu_indices"]:continue
                            k=reserve_key(name,d["uuid"],job["profile"])
                            if k not in self.profiles:continue
                            margin=max(self.fleet.get("minimum_gpu_headroom_mib",512),math.ceil(d["total_mib"]*.02))
                            fits |= max(self.profiles[k]["reserve_mib"],self.state["reserve_overrides"].get(k,0))<=d["total_mib"]-margin
                    if not fits:self.states[job["job_id"]].update(state="BLOCKED_CAPACITY",reason="Measured reservation cannot fit any authorized GPU even when empty")
            self.save()
            if not active and not self.ready_jobs():
                return self.summary()
            # Capacity exhausted. Honor the >=600 s passive-poll rule across
            # the entire fleet; genuine terminal events trigger immediate refill.
            wait=max(0,POLL_SECONDS-(time.time()-self.state["last_passive_poll"]))
            if wait==0:
                self.state["last_passive_poll"]=time.time();self.save()
                self.reconcile_inventory();self.reconcile_claims();self.refresh_probes();self.refresh_profiles()
                self.note("passive_fleet_poll",summary=self.summary())
                self.open_events();continue
            events=self.await_event(wait)
            if events:
                names={h for h,_ in events}
                self.note("completion_event",events=[e for _,e in events])
                self.reconcile_inventory(names);self.refresh_probes();self.refresh_profiles()
                self.reconcile_claims()
            # No event: only when the full passive interval expires will the
            # next iteration execute another fleet-wide polling round.


def profile(fleet,jobs,output):
    hosts=fleet["hosts"];families=sorted({r["profile"] for r in jobs.values()})
    # Profile a calibrated candidate rather than the known divergent seed 9707.
    def rank(r):
        if r["profile"]=="diagonal_mlp" and r.get("calibrated_candidate"):
            preferred=3
        elif r["profile"]=="diagonal_gaussian" and r["block"]=="B02":
            preferred=3
        elif r["profile"]=="diagonal_cifar_cnn" and r["config"]["stream"]["scenario"]=="stationary":
            preferred=3
        else:
            preferred=0 if r.get("development_only") else 1
        return (preferred,r["config"]["stream"]["batch_size"],r["config"]["stream"]["max_eval_examples"])
    profile_rows={f:max((r for r in jobs.values() if r["profile"]==f and not r.get("binding")),key=rank)
                  for f in families}
    work=[]
    for h in hosts:
        p=remote(h,"probe")
        for d in p["gpus"]:
            if d["index"] in h["gpu_indices"]:work.append((h,d))
    if len(work)!=5:raise ValueError("Five authorized GPU devices not found")
    def one(pair):
        h,d=pair;receipts=[]
        existing={p["profile"]:p for p in remote(h,"profiles") if p["gpu_uuid"]==d["uuid"]}
        for family in families:
            live=remote(h,"probe");identity=live["identity"]
            if family in existing and existing[family].get("identity")==identity:
                receipts.append(existing[family]);continue
            actual=next(x for x in live["gpus"] if x["uuid"]==d["uuid"])
            # Unknown-family pilot admission requires deliberately conservative free memory.
            # Configure these provisional values locally after reviewing workload and hardware.
            provisional=fleet["provisional_profile_mib"].get(family)
            if not isinstance(provisional,int) or provisional<1:
                receipts.append({"profile":family,"state":"BLOCKED","reason":"No provisional pilot reservation"});continue
            margin=max(fleet.get("minimum_gpu_headroom_mib",512),math.ceil(actual["total_mib"]*.02))
            if (actual["free_mib"]<provisional+margin or
                    live["ram"].get("MemAvailable",0)<fleet.get("minimum_available_ram_mib",2048) or
                    live["disk_free_mib"]<fleet.get("minimum_free_disk_mib",20480)):
                receipts.append({"profile":family,"state":"BLOCKED","reason":"Insufficient pilot resource budget"});continue
            job=profile_rows[family];aid="profile-"+uuid.uuid4().hex[:12]
            req={"job":job,"attempt_id":aid,"gpu_uuid":d["uuid"],"reserve_mib":provisional,
                 "state_root":h["state_root"],"data_root":h["data_root"],"identity":identity,"mode":"profile"}
            try:
                existing_attempts=[r for r in remote(h,"inventory") if r.get("request",{}).get("gpu_uuid")==d["uuid"] and r["status"]["state"] in POSSIBLY_LIVE]
                running_profile=next((r for r in existing_attempts if r["request"].get("mode")=="profile" and r["request"].get("job",{}).get("profile")==family and r["request"].get("identity")==identity),None)
                if running_profile:
                    if running_profile["status"]["state"]=="NEEDS_AUDIT":raise RuntimeError("Existing profile needs manual audit")
                    s=remote(h,"wait","--job-id",running_profile["job_id"],"--attempt-id",running_profile["attempt_id"],timeout=None)
                elif existing_attempts:
                    s={"profile":family,"state":"BLOCKED","reason":"Existing live or unaudited attempt on GPU; profile later"}
                else:
                    started=remote(h,"start",payload=req)
                    s=started if started["state"]=="NOT_ADMITTED" else remote(h,"wait","--job-id",job["job_id"],"--attempt-id",aid,timeout=None)
                receipts.append(s)
            except Exception as e:receipts.append({"profile":family,"state":"PROFILE_FAILURE","reason":str(e)})
        return {"host":h["name"],"gpu_uuid":d["uuid"],"receipts":receipts}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(one,work))
    atomic(output,results);return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("audit","prepare","profile","run","status","retry"))
    p.add_argument("--fleet",required=True)
    p.add_argument("--state",default="results/track_b_controller/state.json")
    p.add_argument("--download",action="store_true")
    p.add_argument("--job-id");p.add_argument("--reason")
    a=p.parse_args();fleet=load_fleet(a.fleet);jobs=read_jobs()
    if a.action=="audit":
        from drift_aware_bgd.track_b_plan import audit_ledger
        print(json.dumps(audit_ledger(LEDGER,MANIFEST),indent=2));return
    if a.action=="status":
        # Read the atomically published snapshot without taking the exclusive
        # scheduler lock; status never triggers an SSH or GPU query.
        path=Path(a.state)
        state=json.loads(path.read_text()) if path.exists() else fresh_state(jobs)
        if state["ledger_sha256"]!=sha(LEDGER) or set(state["jobs"])!=set(jobs):
            raise ValueError("Ledger identity mismatch")
        counts={}
        for rec in state["jobs"].values():counts[rec["state"]]=counts.get(rec["state"],0)+1
        print(json.dumps({"logical_jobs":len(jobs),"states":counts,"attempts":sum(len(r["attempts"]) for r in state["jobs"].values()),
                          "last_event":state.get("events",[])[-1] if state.get("events") else None,"snapshot_only":True},indent=2))
        return
    c=Controller(fleet,jobs,a.state)
    if a.action=="prepare":
        out={}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            fs={pool.submit(remote,h,"prepare",*(["--download"] if a.download else []),timeout=None):h["name"]
                for h in fleet["hosts"]}
            for f in concurrent.futures.as_completed(fs):
                out[fs[f]]=f.result()
        c.note("host_preparation",receipts=out)
        print(json.dumps(out,indent=2))
    elif a.action=="profile":
        result=profile(fleet,jobs,c.path.with_name("profile_receipts.json"))
        print(json.dumps(result,indent=2))
    elif a.action=="retry":
        if not a.job_id or not a.reason:
            raise ValueError("A verified infrastructure correction and exact reason are required")
        r=c.states[a.job_id]
        if r["state"] not in {"EXECUTION_FAILURE","RESOURCE_FAILURE","INVALID_RESULT","BLOCKED_PROFILE","BLOCKED_CAPACITY"}:
            raise ValueError("Never retry scientific failures or unresolved live attempts")
        r.update(state="RETRY_READY",reviewed_attempt=r.get("attempt_id"),reason=a.reason)
        c.note("corrected_retry",job_id=a.job_id,reason=a.reason)
    else:
        result=c.run();print(json.dumps(result,indent=2))
        if any(k not in SCIENTIFIC_TERMINAL for k in result["states"]):
            sys.exit(2)


if __name__=="__main__":
    main()
