"""Archive Q artifacts produced before final detector promotion; never delete."""
import hashlib,json,os,subprocess
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/home/anurag24092/Projects/Drift-Aware-BGD')
R=ROOT/'results/bc_fresh_b512_original_sum_v5_stable_mean'
E=R/'evidence'
ARCH=E/'superseded_q_pre_final_detector_20261120'
RATES=(0,200,3200)
RUNS=[f'q_fit_R{x}' for x in RATES]+[f'q_audit_{role}_R{x}' for x in RATES for role in ('selective','constant','global')]
EVIDENCE=[f'{kind}_R{x}{suffix}.json' for x in RATES for kind in ('constant','global') for suffix in ('','_audit')]
CONFIGS=[n+'.json' for n in RUNS]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def describe(path):
    return {'relative_path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,
            'sha256':digest(path) if path.is_file() else None}

def main():
    proc=subprocess.check_output(['ps','-eo','args'],text=True)
    live=[line for line in proc.splitlines() if 'drift_aware_bgd ensure-run' in line and '/configs/q_' in line]
    if live: raise RuntimeError('Q ensure-run is still active; refusing archive')
    if ARCH.exists(): raise RuntimeError(f'archive already exists: {ARCH}')
    moved=[]
    for kind,names,base in (('runs',RUNS,R/'runs'),('configs',CONFIGS,R/'configs'),('evidence',EVIDENCE,E)):
        for name in names:
            src=base/name
            if not src.exists(): continue
            dest=ARCH/kind/name
            if dest.exists(): raise RuntimeError(f'archive path exists: {dest}')
            if src.is_dir():
                files=sorted(p for p in src.rglob('*') if p.is_file())
                records=[describe(p) for p in files]
                size=sum(x['bytes'] for x in records)
            else:
                records=[describe(src)]; size=src.stat().st_size
            dest.parent.mkdir(parents=True,exist_ok=True)
            os.rename(src,dest)
            moved.append({'kind':kind,'name':name,'source':str(src),'archived':str(dest),
                          'file_count':len(records),'bytes':size,'files':records})
    receipt={'schema':'bc-pre-final-detector-q-archive-v1','timestamp_utc':datetime.now(timezone.utc).isoformat(),
             'reason':'Earlier Q fit/audit traces used superseded detector proofs and cannot validate the promoted calibration.',
             'no_deletion':True,'moved_artifacts':moved}
    ARCH.mkdir(parents=True,exist_ok=True)
    (ARCH/'manifest.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print('ARCHIVED_Q_ARTIFACTS',len(moved),'items',sum(x['file_count'] for x in moved),'files',sum(x['bytes'] for x in moved),'bytes')
if __name__=='__main__': main()
