#!/usr/bin/env python3
import csv, hashlib, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO=Path("/home/anurag24092/Projects/Drift-Aware-BGD")
RESULT=REPO/"results/research_recovery/calibration_scale_replication_results_20261124.json"
OUT=REPO/"results/research_recovery/calibration_scale_replication_figures_20261124"
if OUT.exists(): raise SystemExit(f"refusing to overwrite {OUT}")
d=json.loads(RESULT.read_text())
pairs=d["paired_seeds"]
OUT.mkdir(parents=True)
seeds=[r["seed"] for r in pairs]
nll06=[float(r["std_0p06_nll"]) for r in pairs]
nll015=[float(r["std_0p015_nll"]) for r in pairs]
fig,ax=plt.subplots(figsize=(8,5))
x=np.arange(len(seeds))
for i,(a,b) in enumerate(zip(nll06,nll015)):
    ax.plot([0,1],[a,b],color="#999999",lw=1.1,zorder=1)
ax.scatter(np.zeros(len(x)),nll06,color="#1f77b4",s=55,label="sigma_init=0.06",zorder=2)
ax.scatter(np.ones(len(x)),nll015,color="#ff7f0e",s=55,label="sigma_init=0.015",zorder=2)
for i,seed in enumerate(seeds):
    ax.annotate(str(seed),(0,nll06[i]),xytext=(-2,-13),textcoords="offset points",ha="center",fontsize=8)
    ax.annotate(str(seed),(1,nll015[i]),xytext=(2,5),textcoords="offset points",ha="center",fontsize=8)
ax.set_xticks([0,1],["0.06","0.015"])
ax.set_xlabel("Initial posterior standard deviation")
ax.set_ylabel("Mean prequential NLL (lower is better)")
ax.set_title("Five-seed paired stationary diagnostic\nB128, eta=1; diagnostic only, not calibration evidence")
ax.grid(axis="y",alpha=.25);ax.legend()
path=OUT/"paired_prequential_nll.png"
fig.tight_layout();fig.savefig(path,dpi=170);plt.close(fig)
status=REPO/"results/research_recovery/calibration_diagnostics/scale_replication_status_20261124.csv"
manifest={"schema":"drift-aware-bgd-scale-replication-figure-v1","classification":"descriptive diagnostic; five paired seeds; not a calibration pass","source_revision":"6779b37","results_json":str(RESULT.relative_to(REPO)),"results_sha256":hashlib.sha256(RESULT.read_bytes()).hexdigest(),"status_csv":str(status.relative_to(REPO)),"status_sha256":hashlib.sha256(status.read_bytes()).hexdigest(),"figure":str(path.relative_to(REPO)),"interpretation":"All five pairs completed at both scales. sigma_init 0.06 had lower NLL in every pair; the exact seed-9707 failure at sigma_init 0.06 remains a seed-specific blocker and is not represented as a successful NLL point."}
(OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps(manifest,indent=2))

