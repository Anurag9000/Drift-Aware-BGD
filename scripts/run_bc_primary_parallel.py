#!/usr/bin/env python3
"""Run the frozen 12 primary B/C comparisons within RAM/VRAM limits."""
from __future__ import annotations
import concurrent.futures
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bc_rerun import Campaign, METHODS, RATES, RESEARCH_SEED

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'results/bc_fresh_b512_original_sum_v5_stable_mean'
MAX_WORKERS=4
VRAM_RESERVE_MIB=2048
VRAM_PER_JOB_ESTIMATE_MIB=1536
RAM_RESERVE_MIB=8192
RAM_PER_JOB_ESTIMATE_MIB=4096

def choose_worker_count(job_count: int, free_vram_mib: int, available_ram_mib: int,
                        *, max_workers: int=MAX_WORKERS) -> int:
    if job_count < 1:
        raise RuntimeError('Insufficient jobs for primary launch')
    if (free_vram_mib < VRAM_RESERVE_MIB+VRAM_PER_JOB_ESTIMATE_MIB or
            available_ram_mib < RAM_RESERVE_MIB+RAM_PER_JOB_ESTIMATE_MIB):
        raise RuntimeError('Free VRAM/RAM cannot admit even one primary job while preserving reserves')
    by_vram=(free_vram_mib-VRAM_RESERVE_MIB)//VRAM_PER_JOB_ESTIMATE_MIB
    by_ram=(available_ram_mib-RAM_RESERVE_MIB)//RAM_PER_JOB_ESTIMATE_MIB
    return min(job_count,max_workers,by_vram,by_ram)

def memory_snapshot():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    free_vram=int(raw.splitlines()[0].strip())
    values={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key,rest=line.split(':',1)
        if key=='MemAvailable': values[key]=int(rest.strip().split()[0])
    return free_vram,values['MemAvailable']//1024

def actual_q(root: Path) -> float:
    data=json.loads((root/'summary.json').read_text())
    if data.get('status')!='completed': raise RuntimeError(f'Incomplete Q audit at {root}')
    return float(data['posterior']['cumulative_diffusion'])

def main():
    c=Campaign(RESULTS,'cuda')
    c.freeze_plan()
    c._require_proofs()
    specs=[]
    for rate in RATES:
        const=json.loads((RESULTS/'evidence'/f'constant_R{rate}_audit.json').read_text())
        glob=json.loads((RESULTS/'evidence'/f'global_R{rate}_audit.json').read_text())
        if const.get('passed') is not True or glob.get('passed') is not True:
            raise RuntimeError(f'R={rate} requires passed constant and global Q audits')
        for method in METHODS:
            name=f'primary_R{rate}_{method}'
            active=method!='none'
            cfg=c.build(name,RESEARCH_SEED,rate=rate,
                        detector='proposal_cusum' if active else 'off')
            if (cfg['stream']['batch_size']!=512 or cfg['bgd']['gradient_reduction']!='sum' or
                    cfg['bgd']['backend']!='original'):
                raise RuntimeError(f'Primary config violates frozen B512 source-sum protocol: {name}')
            if (RESULTS/'runs'/name/'summary.json').exists():
                raise RuntimeError(f'Primary output already exists; refusing implicit overwrite: {name}')
            specs.append((name,rate,method))
    free_vram,available_ram=memory_snapshot()
    workers=choose_worker_count(len(specs),free_vram,available_ram)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    receipt={
      'schema':'bc-primary-resource-admission-v1','timestamp_utc':datetime.now(timezone.utc).isoformat(),
      'plan_jobs':len(specs),'batch_size':512,'gradient_reduction':'sum','backend':'original',
      'free_vram_mib':free_vram,'available_ram_mib':available_ram,
      'vram_reserve_mib':VRAM_RESERVE_MIB,'vram_per_job_estimate_mib':VRAM_PER_JOB_ESTIMATE_MIB,
      'ram_reserve_mib':RAM_RESERVE_MIB,'ram_per_job_estimate_mib':RAM_PER_JOB_ESTIMATE_MIB,
      'max_workers_cap':MAX_WORKERS,'selected_workers':workers,
      'selection_basis':'free VRAM and available RAM only','jobs':[x[0] for x in specs]}
    out=RESULTS/'evidence'/f'primary_parallel_admission_{stamp}.json'
    out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print('PRIMARY_ADMISSION',json.dumps(receipt,sort_keys=True),flush=True)
    def run(spec):
        name,rate,method=spec
        active=method!='none'
        c.run(name,RESEARCH_SEED,rate=rate,method=method,
              detector='proposal_cusum' if active else 'off',active=active,
              constant_budget=(RESULTS/'evidence'/f'constant_R{rate}.json'
                               if method=='proposal_constant' else None),
              diffusion_strength=(json.loads((RESULTS/'evidence'/f'global_R{rate}_audit.json').read_text())['global_strength']
                                  if method=='proposal_global' else None))
        return {'name':name,'rate':rate,'method':method,'q':actual_q(RESULTS/'runs'/name)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run,spec) for spec in specs]
        for future in concurrent.futures.as_completed(futures):
            value=future.result(); print('PRIMARY_RUN_COMPLETE',json.dumps(value),flush=True)
    print('PRIMARY_12_COMPLETE',flush=True)

if __name__=='__main__': main()
