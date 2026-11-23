import subprocess, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT=Path('/home/anurag24092/Projects/Drift-Aware-BGD')
RESULTS=ROOT/'results/bc_fresh_b512_original_sum_v5_stable_mean'
names=('s_audit_stable_v3_9746','s_audit_stable_v3_9747','s_audit_stable_v3_9748')
def run(name):
    cfg=RESULTS/'configs'/f'{name}.json'
    run_dir=RESULTS/'runs'/name
    for cmd in ([sys.executable,'-m','drift_aware_bgd','ensure-run','--config',str(cfg),'--device','cuda','--eval-split','validation'],
                [sys.executable,'-m','drift_aware_bgd','validate',str(run_dir)]):
        print('EXEC',name,' '.join(map(str,cmd)),flush=True)
        subprocess.run(cmd,cwd=ROOT,check=True)
    print('AUDIT_RUN_COMPLETE',name,flush=True)
with ThreadPoolExecutor(max_workers=3) as pool:
    futures=[pool.submit(run,n) for n in names]
    for f in as_completed(futures): f.result()
print('ALL_STATIONARY_AUDIT_RUNS_COMPLETE',flush=True)
