#!/usr/bin/env python3
"""Archive all terminally failed Track A queue outputs before any new replay."""
from __future__ import annotations
import hashlib, json, os, pathlib, runpy, shutil, socket
ROOT=pathlib.Path("/home/anurag24092/Projects/Drift-Aware-BGD")
BASE=ROOT/"results/research_recovery"
QUEUE=BASE/"track_a_threadcap_handoff_scheduler_20261126_v2.jsonl"
ARCHIVE=BASE/"track_a_terminal_failures_preserved_20261127_v1"
MANIFEST=BASE/"track_a_terminal_failures_preserved_20261127_v1_manifest.json"
CONTROLLER=ROOT/"scripts/research_recovery/resume_track_a_threadcap_handoff_20261126_v2.py"
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()
def main():
    if socket.gethostname()!="MtechDEServer1":
        raise RuntimeError("Refusing to archive outside MtechDEServer1")
    if ARCHIVE.exists() or MANIFEST.exists():
        raise FileExistsError("Archive target already exists; preserve and inspect it")
    os.chdir(ROOT)
    inv=runpy.run_path(str(CONTROLLER))["inventory"]()
    meta,tasks,old,v1,success,fail,active,todo=inv
    if active or len(todo)!=55 or len(success)!=215 or len(tasks)!=270:
        raise RuntimeError(f"Unexpected queue state: active={len(active)} waiting={len(todo)} success={len(success)}")
    events=[json.loads(x) for x in QUEUE.read_text().splitlines() if x.strip()]
    terminal=[r for r in events if r.get("action")=="terminal"]
    if len(terminal)!=1 or terminal[0].get("queue_left")!=0:
        raise RuntimeError("Frozen queue lacks one terminal event with queue_left=0")
    last={}
    for r in events:
        if r.get("action")=="finish": last[int(r["task"])]=r
    failed={i:r for i,r in last.items() if r.get("classification")!="success"}
    if len(failed)!=55: raise RuntimeError(f"Expected 55 failed tasks, found {len(failed)}")
    ARCHIVE.mkdir(parents=True); files=[]; tasks_meta=[]; total=0
    for ti,event in sorted(failed.items()):
        row=tasks[ti]; original=ROOT/row["output_dir"]; target=ARCHIVE/f"task_{ti:04d}"; target.mkdir()
        copied=[]
        if original.exists():
            if not original.resolve().is_relative_to(ROOT): raise RuntimeError(f"Output outside repository: {original}")
            for source in sorted(original.rglob("*")):
                if source.is_symlink(): raise RuntimeError(f"Unexpected symlink in output tree: {source}")
                if not source.is_file(): continue
                dest=target/"output"/source.relative_to(original);dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,dest); digest=sha(dest); size=dest.stat().st_size; total+=size
                record={"archive":str(dest.relative_to(ROOT)),"source":str(source.relative_to(ROOT)),"bytes":size,"sha256":digest}
                files.append(record);copied.append(record)
        logrel=event.get("log")
        if logrel:
            source=ROOT/logrel
            if source.is_file():
                dest=target/"final_scheduler_attempt.log";shutil.copy2(source,dest);digest=sha(dest);size=dest.stat().st_size;total+=size
                record={"archive":str(dest.relative_to(ROOT)),"source":str(source.relative_to(ROOT)),"bytes":size,"sha256":digest}
                files.append(record);copied.append(record)
        tasks_meta.append({"task":ti,"job_id":row["job_id"],"source_plan":row["source_plan"],
            "source_index":row["source_index"],"output_dir":row["output_dir"],
            "classification":event.get("classification"),"log":logrel,"final_event_utc":event.get("utc"),
            "copied_file_count":len(copied),"attempt_log_tail":(ROOT/logrel).read_text(errors="replace").splitlines()[-1:]
            if logrel and (ROOT/logrel).is_file() else []})
    manifest={"host":socket.gethostname(),"frozen_queue_sha256":meta["task_plan_sha256"],
        "scheduler_sha256":sha(QUEUE),"terminal_event":terminal[0],"queue_successes":len(success),
        "queue_terminal_failures":len(failed),"archive_root":str(ARCHIVE.relative_to(ROOT)),
        "copied_files":len(files),"copied_bytes":total,"tasks":tasks_meta,"files":files}
    MANIFEST.write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"archive":str(ARCHIVE),"manifest":str(MANIFEST),"tasks":len(tasks_meta),
        "files":len(files),"bytes":total,"manifest_sha256":sha(MANIFEST)},indent=2))
if __name__=="__main__": main()
