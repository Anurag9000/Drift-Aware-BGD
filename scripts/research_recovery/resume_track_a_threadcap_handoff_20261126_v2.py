#!/usr/bin/env python3
"""Reconcile Track A handoff state and continue VRAM-admitted jobs with capped CPU pools."""
import argparse, collections, hashlib, json, os, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/research_recovery'
TASKS=BASE/'track_a_resume_queue_plan_20261126_v1.jsonl'
MANIFEST=BASE/'track_a_resume_queue_manifest_20261126_v1.json'
OLD=BASE/'track_a_resume_queue_scheduler_20261126_v1.jsonl'
V1=BASE/'track_a_threadcap_handoff_scheduler_20261126_v1.jsonl'
EVENTS=BASE/'track_a_threadcap_handoff_scheduler_20261126_v2.jsonl'
LOGDIR=BASE/'track_a_threadcap_handoff_logs_20261126_v2'
CAPDIR=ROOT/'scripts/research_recovery/threadcap_runtime_20261126_v1'
PER_JOB,RESERVE,INIT_MIN,INIT_TIMEOUT,POLL=1000,500,700,600,2

def readrows(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def append(**d):
    with EVENTS.open('a') as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),time=time.time(),**d),sort_keys=True)+'\n')
        f.flush(); os.fsync(f.fileno())
def free_mib():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
def proc_vram(pid):
    out=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    for l in out.splitlines():
        p,m=[x.strip() for x in l.split(',',1)]
        if p.isdigit() and int(p)==pid:return int(m)
    return 0
def argv(pid):
    try:return Path('/proc/%d/cmdline'%pid).read_bytes().decode(errors='replace').split('\0')
    except OSError:return []
def matches(pid,t):
    a=argv(pid)
    try:return 'run-plan' in a and a[a.index('--plan-path')+1]==t['source_plan'] and a[a.index('--job-index')+1]==str(t['source_index'])
    except (ValueError,IndexError):return False
def classify(log):
    s=Path(log).read_text(errors='replace').lower() if Path(log).exists() else ''
    if any(x in s for x in ('out of memory','cublas_status_alloc_failed','cublas_status_not_initialized')):return 'resource_failure'
    if any(x in s for x in ('floatingpointerror','non-finite predictive surprise','invalid bgd posterior')):return 'scientific_numerical_failure'
    return 'other_failure'
def inventory():
    meta=json.loads(MANIFEST.read_text()); tasks=readrows(TASKS)
    if digest(TASKS)!=meta['task_plan_sha256']:raise RuntimeError('Frozen task-plan hash mismatch')
    for n,h in meta['source_hashes'].items():
        if digest(ROOT/n)!=h:raise RuntimeError('Frozen source/ledger hash mismatch: '+n)
    old=readrows(OLD); v1=readrows(V1)
    successes=set(); failures=collections.Counter(); known={}
    for r in old:
        if r.get('action')=='finish':
            ti=r['task']; out=ROOT/tasks[ti]['output_dir']/'summary.json'
            if r.get('returncode')==0 and out.is_file():successes.add(ti)
            elif r.get('returncode') not in (None,0):failures[ti]+=1
    events_by_pid={}
    for r in v1:
        act=r.get('action'); ti=r.get('task')
        if act in ('adopt','launch'):events_by_pid[r['pid']]=r
        elif act=='finish':
            ti=int(ti); out=ROOT/tasks[ti]['output_dir']/'summary.json'
            if r.get('classification')=='success' and out.is_file():successes.add(ti)
            else:failures[ti]+=1
            events_by_pid.pop(r['pid'],None)
    for r in (readrows(EVENTS) if EVENTS.is_file() else []):
        act=r.get("action"); ti=r.get("task")
        if act in ("adopt","launch"): events_by_pid[r["pid"]]=r
        elif act=="finish":
            ti=int(ti); out=ROOT/tasks[ti]["output_dir"]/"summary.json"
            if r.get("classification")=="success" and out.is_file(): successes.add(ti)
            else: failures[ti]+=1
            events_by_pid.pop(r["pid"],None)
    active={}
    for pid,r in events_by_pid.items():
        ti=r['task']
        if matches(pid,tasks[ti]):active[pid]={'task':ti,'log':r.get('log',''),'adopted':True}
        else:
            out=ROOT/tasks[ti]['output_dir']/'summary.json'
            if out.is_file() and json.loads(out.read_text()).get('status')=='completed':successes.add(ti)
            else:failures[ti]+=1
    # Reject unledgered run-plan processes from this exact frozen task plan.
    plans={x['source_plan'] for x in tasks}; observed=set()
    for e in Path('/proc').iterdir():
        if e.name.isdigit():
            a=argv(int(e.name))
            try:
                if 'run-plan' in a and a[a.index('--plan-path')+1] in plans:observed.add(int(e.name))
            except (ValueError,IndexError):pass
    if observed!=set(active):raise RuntimeError('PID reconciliation mismatch: observed=%s ledger=%s'%(sorted(observed),sorted(active)))
    failed={i for i,n in failures.items() if i not in successes}
    occupied=successes|failed|{v['task'] for v in active.values()}
    fresh=[i for i in range(len(tasks)) if i not in occupied]
    # Reattempt recorded failures only after every never-attempted frozen job is queued.
    todo=fresh+sorted(failed)
    if len(tasks)!=270:raise RuntimeError('Frozen queue length changed')
    return meta,tasks,old,v1,successes,failures,active,todo

def env_for_run():
    e=os.environ.copy(); e.update(CUDA_VISIBLE_DEVICES='0',PYTHONPATH=str(CAPDIR)+(os.pathsep+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''),OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',BGD_THREADCAP_RUNTIME='one_thread_intra_inter_20261126_v1'); return e
def run():
    meta,tasks,old,v1,success,failures,active,todo=inventory()
    if EVENTS.exists() or LOGDIR.exists():raise RuntimeError('v2 artifacts already exist; refusing duplicate controller')
    LOGDIR.mkdir(parents=True,exist_ok=False); fd=os.open(EVENTS,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644);os.close(fd)
    append(action='handoff_start',adopted_workers=len(active),already_successful=len(success),waiting=len(todo),free_mib=free_mib(),source_plan_sha256=meta['task_plan_sha256'],failure_attempt_counts=dict(failures))
    running={}
    for pid,v in active.items():
        running[pid]={'task':v['task'],'proc':None,'log':v['log'],'adopted':True}
        append(action='adopt',task=v['task'],pid=pid,log=v['log'])
    q=collections.deque(todo); attempts=collections.Counter(failures); env=env_for_run(); retry_limit=2
    while q or running:
        for pid,item in list(running.items()):
            proc=item['proc']; alive=(proc.poll() is None) if proc is not None else matches(pid,tasks[item['task']])
            if alive:continue
            del running[pid]; ti=item['task']; task=tasks[ti]; summary=ROOT/task['output_dir']/'summary.json'
            completed=summary.is_file() and json.loads(summary.read_text()).get('status')=='completed'
            kind='success' if ((proc is not None and proc.returncode==0) or (proc is None and completed)) and completed else classify(item['log'])
            append(action='finish',task=ti,source_plan=task['source_plan'],source_index=task['source_index'],pid=pid,returncode=(proc.returncode if proc else None),adopted=item['adopted'],classification=kind,summary_exists=summary.is_file(),free_mib=free_mib(),log=item['log'])
            if kind=='success':success.add(ti)
            else:
                attempts[ti]+=1
                if attempts[ti]<retry_limit and ti not in q:
                    q.append(ti);append(action='retry_queued',task=ti,attempt=attempts[ti]+1,reason=kind)
                else:append(action='retry_exhausted',task=ti,attempts=attempts[ti],reason=kind)
        while q and free_mib()>=PER_JOB+RESERVE:
            ti=q.popleft();task=tasks[ti];log=LOGDIR/('task_%04d_attempt_%02d.log'%(ti,attempts[ti]+1))
            cmd=[str(ROOT/'.venv/bin/python'),'-u','-m','drift_aware_bgd','run-plan','--plan-path',task['source_plan'],'--job-index',str(task['source_index']),'--data-root','data','--no-download','--eval-split','validation']
            with log.open('x') as f:proc=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=f,stderr=subprocess.STDOUT)
            running[proc.pid]={'task':ti,'proc':proc,'log':str(log),'adopted':False}
            append(action='launch',task=ti,source_plan=task['source_plan'],source_index=task['source_index'],output_dir=task['output_dir'],pid=proc.pid,attempt=attempts[ti]+1,free_before_mib=free_mib(),log=str(log.relative_to(ROOT)),thread_runtime='one_thread_intra_inter_20261126_v1')
            deadline=time.monotonic()+INIT_TIMEOUT
            while time.monotonic()<deadline:
                rc=proc.poll()
                if rc is not None:break
                used=proc_vram(proc.pid)
                if used>=INIT_MIN:
                    append(action='process_vram_initialized',task=ti,pid=proc.pid,process_vram_mib=used,free_mib=free_mib());break
                time.sleep(5)
            else:
                append(action='initialization_wait_exceeded',task=ti,pid=proc.pid,process_vram_mib=proc_vram(proc.pid),free_mib=free_mib())
                break
        if running:time.sleep(POLL)
        elif q:time.sleep(POLL)
    append(action='terminal',successful=len(success),queue_left=len(q),failures={str(k):v for k,v in failures.items() if k not in success},free_mib=free_mib())
    print(json.dumps({'successful':len(success),'queue_left':len(q),'free_mib':free_mib()},indent=2))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('audit','run'));a=ap.parse_args()
    meta,tasks,old,v1,success,failures,active,todo=inventory()
    report={'plan_sha256':meta['task_plan_sha256'],'tasks':len(tasks),'successful':len(success),'active':len(active),'waiting_including_retries':len(todo),'failed_tasks':dict(failures),'active_pids':sorted(active),'free_mib':free_mib(),'v1_finish_events':sum(r.get('action')=='finish' for r in v1)}
    if a.mode=='audit':print(json.dumps(report,indent=2));return
    run()
if __name__=='__main__':main()
