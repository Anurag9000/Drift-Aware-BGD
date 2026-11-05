"""Validation-only calibration: never derive adaptive controls from test traces."""
from pathlib import Path
import json

def freeze_constant_level_from_validation(run_directory, output_path):
    root = Path(run_directory)
    manifest = json.loads((root/"manifest.json").read_text())
    if manifest["evaluation_split"] != "validation":
        raise ValueError("Calibration requires validation (not test) split")
    if manifest["status"] != "completed":
        raise ValueError("Calibration requires completed validation results")
    if manifest["config"]["bgd"]["optimizer"] != "bgd":
        raise ValueError("Only Bayesian optimizer calibrations are meaningful")
    rows = [json.loads(x) for x in (root/"prequential.jsonl").read_text().splitlines()
            if x.strip()]
    if not rows:
        raise ValueError("Empty validation trace")
    level = sum(float(row["volatility"]) for row in rows)/len(rows)
    obj = {"constant_level": level, "source_split": "validation",
           "source_config_digest": manifest["config_digest"],
           "source_steps": len(rows),
           "meaning": "Matched mean VOLATILITY, not exact parameter-wise diffusion"}
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(obj, indent=2)+"\n")
    return obj
