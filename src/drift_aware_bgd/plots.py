"""Design-stratified reproducible plots with an explicit figure manifest.

Never silently pool distinct datasets, recurrence modes, batches, or MC
sampling budgets. Each figure is constructed from one comparable stratum.
"""
from __future__ import annotations
from pathlib import Path
import csv
import hashlib
import json
from .analysis import DESIGN_KEYS, DEFAULTS


def create_plots(aggregated_csv: str | Path, output_dir: str | Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with Path(aggregated_csv).open(newline="") as f:
        rows=list(csv.DictReader(f))
    if not rows:
        raise ValueError("No validated jobs to plot")
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    grouped={}
    for row in rows:
        key=tuple(str(row.get(k,DEFAULTS[k])) for k in DESIGN_KEYS)
        grouped.setdefault(key,[]).append(row)

    metrics = (
        ("prequential_nll","Prequential negative log likelihood"),
        ("prequential_brier","Prequential Brier score"),
        ("latent_rate_average_precision","Rare drift-rate average precision"),
        ("gaussian_population_rate_average_precision",
         "Population Gaussian drift-rate average precision"),
        ("final_mean_brier","Final seen-domain Brier score"),
        ("final_forgetting","Final forgetting (fraction)"),
        ("retention_auc","Old-domain retention AUC"),
    )
    saved=[]
    figure_index=[]
    for design,records in sorted(grouped.items()):
        descriptors=dict(zip(DESIGN_KEYS,design))
        design_hash=hashlib.sha256(json.dumps(descriptors,sort_keys=True).encode()).hexdigest()[:10]
        for field,title in metrics:
            series={}
            for row in records:
                raw=row.get(field)
                if raw in ("","None",None):
                    continue
                rate=int(row["R"])
                series.setdefault((row["method"],rate),[]).append(float(raw))
            if not series:
                continue
            fig,ax=plt.subplots(figsize=(8,5))
            for method in sorted({m for m,_ in series}):
                points=sorted((rate,sum(values)/len(values))
                              for (m,rate),values in series.items() if m==method)
                ax.plot([x for x,y in points],[y for x,y in points],
                        marker="o",label=method)
            ax.set_xlabel("Transition duration in optimizer updates (R)")
            ax.set_ylabel(title)
            ax.set_title(f"{title} | {descriptors['scenario']} | "
                         f"{descriptors['severity']} | B={descriptors['batch_size']}, "
                         f"K={descriptors['mc_samples']}")
            ax.legend()
            fig.tight_layout()
            filename=f"{descriptors['scenario']}_{descriptors['severity']}_{design_hash}_{field}.png"
            path=out/filename
            fig.savefig(path,dpi=180)
            plt.close(fig)
            saved.append(str(path))
            figure_index.append({"filename":filename,"design":descriptors,
                                 "metric":field,
                                 "number_of_runs":len(records)})
    (out/"figure_index.json").write_text(json.dumps(figure_index,indent=2)+"\n")
    return saved
