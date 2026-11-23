import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RESULTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bc_rerun import Campaign
from drift_aware_bgd.config import RunConfig
c = Campaign(RESULTS, "cuda")
cal = json.loads((RESULTS / "evidence/rate_cusum_stable_v2_20261120.json").read_text())
policy = cal["signal_policy"]
for name, seed in (("s_audit_stable_v2_9741", 9741),
                   ("s_audit_stable_v2_9742", 9742),
                   ("s_audit_stable_v2_9743", 9743)):
    data = c.build(name, seed, scenario="stationary", steps=20000)
    data["detector"].update({k: v for k, v in policy.items() if v is not None})
    data["detector"].update(mode="proposal_cusum", enabled=False)
    cfg = RunConfig.from_dict(data)
    path = c.freeze_config(name, data)
    assert cfg.stream.batch_size == 512 and cfg.stream.total_steps == 20000
    assert cfg.bgd.gradient_reduction == "sum" and cfg.bgd.backend == "original"
    assert all(getattr(cfg.detector, k) == v for k, v in policy.items() if v is not None)
    print(name, "seed", seed, "config", path, "batch", cfg.stream.batch_size,
          "steps", cfg.stream.total_steps, "warmup", cfg.detector.warmup_steps)
