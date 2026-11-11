"""Frozen robust CUSUM normalizers from independent stationary validation traces."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import math
import statistics


def fit_cusum_calibration(run_dirs: list[str], output: str,
                          *, min_observations: int = 500) -> dict:
    if min_observations < 10 or not run_dirs:
        raise ValueError("Need run directories and >=10 observations")
    values = {"surprise": [], "kl": [], "conflict": []}
    sources = []
    for directory in run_dirs:
        run = Path(directory)
        manifest = json.loads((run / "manifest.json").read_text())
        cfg = manifest["config"]
        if manifest.get("status") != "completed":
            raise ValueError("Refusing incomplete stationary calibration source")
        summary = json.loads((run / "summary.json").read_text())
        if (summary.get("status") != "completed" or
                summary.get("completed_steps") != cfg["stream"]["total_steps"]):
            raise ValueError("Stationary calibration reference must be complete")
        if cfg["stream"]["scenario"] not in {"stationary", "stationary_chunks"}:
            raise ValueError("CUSUM calibration requires stationary reference")
        if manifest["evaluation_split"] != "validation":
            raise ValueError("CUSUM calibration requires validation reference")
        if cfg["diffusion"]["mode"] != "none":
            raise ValueError("CUSUM calibration must not be adaptive")
        detector = cfg["detector"]
        if detector.get("mode") != "proposal_cusum" or detector["enabled"]:
            raise ValueError("Expected disabled proposal_cusum diagnostics")
        if cfg["bgd"].get("backend") != "original":
            raise ValueError("Expected original-source BGD reference")
        path = run/"prequential.jsonl"
        if not path.is_file():
            raise FileNotFoundError(path)
        n = 0
        rows = [line for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != cfg["stream"]["total_steps"]:
            raise ValueError("Stationary reference trace is incomplete")
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            observed = (row.get("prequential_nll"), row.get("lagged_posterior_kl"),
                        row.get("lagged_gradient_conflict"))
            if any(x is None for x in observed):
                continue
            if any(not math.isfinite(float(x)) for x in observed):
                raise ValueError("Nonfinite calibration evidence")
            for key, value in zip(values, observed):
                values[key].append(float(value))
            n += 1
        sources.append({"run_dir": str(run), "usable_steps": n,
                        "config_digest": manifest["config_digest"],
                        "code_fingerprint": manifest.get("code_fingerprint"),
                        "trace_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    n = len(values["surprise"])
    if n < min_observations:
        raise ValueError(f"Insufficient observations: {n}; need {min_observations}")
    reference = {}
    for key, data in values.items():
        center = statistics.median(data)
        mad = statistics.median(abs(x-center) for x in data)
        reference[key] = {"median": center, "mad": mad,
                          "scale_floor": max(1e-6, abs(center)*1e-3)}
    result = {"method": "proposal_cusum", "calibration": reference,
              "n_observations": n, "sources": sources}
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        raise FileExistsError(f"Frozen calibration exists: {dest}")
    dest.write_text(json.dumps(result, sort_keys=True, indent=2,
                               allow_nan=False)+"\n")
    return result
