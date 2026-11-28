#!/usr/bin/env python3
"""Run the 12 frozen Q-fit/audit jobs in resource-bounded rate lanes."""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bc_rerun import Campaign, RATES

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/bc_fresh_b512_original_sum_v5_stable_mean'
MAX_WORKERS=3
VRAM_RESERVE_MIB=2048
VRAM_PER_JOB_ESTIMATE_MIB=1536
RAM_RESERVE_MIB=8192
RAM_PER_JOB_ESTIMATE_MIB=4096

def choose_worker_count(job_count: int, free_vram_mib: int, available_ram_mib: int,
                        *, max_workers: int=MAX_WORKERS) -> int:
    if job_count < 1:
        raise RuntimeError('Insufficient jobs for Q launch')
    if (free_vram_mib < VRAM_RESERVE_MIB+VRAM_PER_JOB_ESTIMATE_MIB or
            available_ram_mib < RAM_RESERVE_MIB+RAM_PER_JOB_ESTIMATE_MIB):
        raise RuntimeError('Free VRAM/RAM cannot admit even one Q job while preserving reserves')
    by_vram=(free_vram_mib-VRAM_RESERVE_MIB)//VRAM_PER_JOB_ESTIMATE_MIB
    by_ram=(available_ram_mib-RAM_RESERVE_MIB)//RAM_PER_JOB_ESTIMATE_MIB
    return min(job_count,max_workers,by_vram,by_ram)

def memory_snapshot():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    free_vram=int(raw.splitlines()[0].strip())
    available_kb=None
    for line in Path('/proc/meminfo').read_text().splitlines():
        key,rest=line.split(':',1)
        if key=='MemAvailable': available_kb=int(rest.strip().split()[0]); break
    if available_kb is None: raise RuntimeError('MemAvailable is missing')
    return free_vram,available_kb//1024

def actual_q(path):
    summary=json.loads((path/'summary.json').read_text())
    if summary.get('status')!='completed': raise RuntimeError(f'Incomplete Q source: {path}')
    return float(summary['posterior']['cumulative_diffusion'])

def write_once(path,obj):
    value=json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if path.exists() and path.read_text()!=value: raise RuntimeError(f'Q proof differs from existing artifact: {path}')
    if not path.exists(): path.write_text(value)

def one_rate(item):
    ix,rate=item
    fit=c.run(f'q_fit_R{rate}',9840+ix,rate=rate,active=True,method='proposal_selective')
    budget=RESULTS/'evidence'/f'constant_R{rate}.json'
    c.call('calibrate-proposal-constant','--run-dir',fit,'--min-steps',20000,
           '--output',budget,'--reuse-if-valid')
    ref=c.run(f'q_audit_selective_R{rate}',9850+ix,rate=rate,active=True,method='proposal_selective')
    const=c.run(f'q_audit_constant_R{rate}',9850+ix,rate=rate,active=True,
                method='proposal_constant',constant_budget=budget)
    qref=actual_q(ref); qconst=actual_q(const)
    if qref<=0: raise RuntimeError(f'R={rate}: selective process Q is zero')
    gap=abs(qconst/qref-1.)
    proof={'schema':'bc-q-independent-audit-v1','rate':rate,'validation_only':True,
       'source_fingerprint':c.fingerprint,'selective_q':qref,'constant_q':qconst,
       'relative_gap':gap,'required_relative_gap':.1,'passed':gap<=.1,
       'budget_sha256':hashlib.sha256(budget.read_bytes()).hexdigest()}
    write_once(RESULTS/'evidence'/f'constant_R{rate}_audit.json',proof)
    if not proof['passed']: raise RuntimeError(f'R={rate} constant-Q gap {gap:.1%} exceeds 10%')
    global_fit=RESULTS/'evidence'/f'global_R{rate}.json'
    subprocess.run([sys.executable,str(ROOT/'scripts/fit_global_q.py'),'--reference',str(fit),
                    '--rate',str(rate),'--output',str(global_fit)],cwd=ROOT,check=True)
    strength=json.loads(global_fit.read_text())['selected_strength']
    glob=c.run(f'q_audit_global_R{rate}',9850+ix,rate=rate,active=True,
               method='proposal_global',diffusion_strength=strength)
    qglob=actual_q(glob); ggap=abs(qglob/qref-1.)
    gproof={'schema':'bc-independent-global-Q-audit-v1','rate':rate,
       'source_fingerprint':c.fingerprint,'global_strength':strength,
       'selective_q':qref,'global_q':qglob,'relative_gap':ggap,
       'required_relative_gap':.1,'passed':ggap<=.1,
       'fit_sha256':hashlib.sha256(global_fit.read_bytes()).hexdigest()}
    write_once(RESULTS/'evidence'/f'global_R{rate}_audit.json',gproof)
    if not gproof['passed']: raise RuntimeError(f'R={rate} global-Q gap {ggap:.1%} exceeds 10%')
    return {'rate':rate,'passed':True,'constant_gap':gap,'global_gap':ggap}

def main():
    global c
    c=Campaign(RESULTS,'cuda')
    c.freeze_plan(); c._require_proofs()
    free_vram,available_ram=memory_snapshot()
    workers=choose_worker_count(3,free_vram,available_ram)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    receipt={'schema':'bc-q-resource-admission-v1','timestamp_utc':datetime.now(timezone.utc).isoformat(),
       'plan_q_jobs':12,'batch_size':512,'gradient_reduction':'sum','backend':'original',
       'free_vram_mib':free_vram,'available_ram_mib':available_ram,
       'vram_reserve_mib':VRAM_RESERVE_MIB,'vram_per_job_estimate_mib':VRAM_PER_JOB_ESTIMATE_MIB,
       'ram_reserve_mib':RAM_RESERVE_MIB,'ram_per_job_estimate_mib':RAM_PER_JOB_ESTIMATE_MIB,
       'max_workers_cap':MAX_WORKERS,'selected_workers':workers,
       'selection_basis':'free VRAM and available RAM only'}
    (RESULTS/'evidence'/f'q_parallel_admission_{stamp}.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print('Q_ADMISSION',json.dumps(receipt,sort_keys=True),flush=True)
    results=[]; errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(one_rate,(ix,rate)):rate for ix,rate in enumerate(RATES)}
        for future in concurrent.futures.as_completed(futures):
            rate=futures[future]
            try:
                value=future.result(); results.append(value); print('Q_LANE_PASS',json.dumps(value),flush=True)
            except Exception as exc:
                errors.append((rate,repr(exc))); print('Q_LANE_FAIL',rate,repr(exc),flush=True)
    result={'passed':not errors,'results':results,'errors':errors}
    print('Q_BATCH_SUMMARY',json.dumps(result),flush=True)
    if errors: raise SystemExit(1)
    print('ALL_12_Q_JOBS_AND_GATES_PASSED',flush=True)

if __name__=='__main__': main()
