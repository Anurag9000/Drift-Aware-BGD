import json, subprocess, sys, hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
ROOT=Path('/home/anurag24092/Projects/Drift-Aware-BGD')
RESULTS=ROOT/'results/bc_fresh_b512_original_sum_v5_stable_mean'
E=RESULTS/'evidence'
names=('s_closed_stable_v2_9744','s_closed_stable_v2_9745')
def run(name):
    cfg=RESULTS/'configs'/f'{name}.json'; out=RESULTS/'runs'/name
    subprocess.run([sys.executable,'-m','drift_aware_bgd','ensure-run','--config',str(cfg),
       '--device','cuda','--eval-split','validation','--cusum-calibration',str(E/'rate_cusum.json'),
       '--cusum-audit',str(E/'stationary_audit.json'),'--method','proposal_selective'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-m','drift_aware_bgd','validate',str(out)],cwd=ROOT,check=True)
    return name
with ThreadPoolExecutor(max_workers=2) as pool:
    futures=[pool.submit(run,n) for n in names]
    for f in as_completed(futures): print('CLOSED_LOOP_RUN_COMPLETE',f.result(),flush=True)
name=E/'closed_loop_stable_v2_20261120.json'
subprocess.run([sys.executable,'-m','drift_aware_bgd','audit-closed-loop',
 '--calibration',str(E/'rate_cusum.json'),'--passive-audit',str(E/'stationary_audit.json'),
 '--run-dir',str(RESULTS/'runs'/names[0]),'--run-dir',str(RESULTS/'runs'/names[1]),
 '--min-runs','2','--min-steps','2000','--max-normalized-q','0.05','--output',str(name)],cwd=ROOT,check=True)
audit=json.loads(name.read_text())
if audit.get('passed') is not True: raise RuntimeError('Closed-loop audit gate failed')
canonical=E/'closed_loop.json'
shutil=None
import shutil
shutil.copy2(name,canonical)
sys.path.insert(0,str(ROOT/'scripts'))
from bc_rerun import Campaign
Campaign(RESULTS,'cuda')._require_proofs()
receipt={'schema':'bc-closed-loop-ready-v2','source_fingerprint':audit['code_fingerprint'],
 'calibration_sha256':audit['frozen_calibration_sha256'],'stationary_audit_sha256':audit['passive_audit_sha256'],
 'closed_loop_audit_sha256':hashlib.sha256(canonical.read_bytes()).hexdigest(),
 'passed':audit['passed'],'audited_run_count':audit['audited_run_count'],
 'total_steps':audit['total_steps'],'eligible_steps':audit['eligible_steps'],
 'closed_loop_runs':[str(RESULTS/'runs'/n) for n in names],
 'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(E/'closed_loop_ready_v2_20261120.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
print('CLOSED_LOOP_READY',json.dumps(receipt,sort_keys=True),flush=True)
