"""Reproducible summary figures; matplotlib is an optional runtime dependency."""
from __future__ import annotations
from pathlib import Path
import csv


def create_plots(aggregated_csv: str | Path, output_dir: str | Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with Path(aggregated_csv).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No validated jobs to plot")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    metrics = (("prequential_nll", "Prequential negative log likelihood"),
               ("final_forgetting", "Final forgetting (fraction)"),
               ("retention_auc", "Old-domain retention AUC"))
    for field, title in metrics:
        fig, ax = plt.subplots(figsize=(8, 5))
        groups = {}
        for row in rows:
            if row["severity"] != "strong" or row[field] in ("", "None"):
                continue
            groups.setdefault((row["method"], row["R"]), []).append(float(row[field]))
        for method in sorted(set(m for m, _ in groups)):
            xy = sorted((int(rate), sum(vals)/len(vals))
                        for (m, rate), vals in groups.items() if m == method)
            if xy:
                ax.plot([x for x, y in xy], [y for x, y in xy],
                        marker="o", label=method)
        ax.set_xlabel("Transition duration (minibatch calls)")
        ax.set_ylabel(title)
        ax.set_title(title + " versus drift transition duration")
        ax.legend()
        fig.tight_layout()
        path = out / (field+".png")
        fig.savefig(path, dpi=180)
        plt.close(fig)
        saved.append(str(path))
    return saved
