"""Independent stationary-domain reference targets for censored adaptation time.

This is an EXTERNAL EVALUATOR operation, not part of a task-agnostic learner.
It trains one fresh source-only model per generating domain, and freezes
validation-derived performance targets before test-time evaluation.
"""
from __future__ import annotations
from dataclasses import replace, asdict
import hashlib
from pathlib import Path
import json
from .config import RunConfig
from .training import train_run
from .experiments import validate_run
from .provenance import source_fingerprint
from .frozen_artifacts import write_or_revalidate


def protocol_keys(cfg: RunConfig) -> dict:
    stream = cfg.stream
    return {
        "data_name": stream.name,
        "num_domains": stream.num_domains,
        "batch_size": stream.batch_size,
        "severity": stream.severity,
        # Determines the MNIST train/validation split and its sampling RNG.
        "training_seed": stream.training_seed,
        "transformation_seed": stream.transformation_seed,
        "paper_sampler_backend": stream.paper_sampler_backend,
        "validation_size": stream.validation_size,
        "max_eval_examples": stream.max_eval_examples,
        "architecture": cfg.model.__dict__,
    }


def run_stationary_targets(base: RunConfig, *,
                           output: str | Path,
                           reference_steps: int = 4000,
                           data_root: str = "data",
                           evaluation_split: str = "validation") -> dict:
    base.validate()
    if evaluation_split != "validation":
        raise ValueError("Stationary target calibration MUST use validation, not test")
    if reference_steps < 1:
        raise ValueError("reference_steps must be positive")
    root = Path(output)
    root.parent.mkdir(parents=True, exist_ok=True)
    targets = {}
    references = []
    for domain in range(base.stream.num_domains):
        stream_cfg = replace(
            base.stream, scenario="stationary", total_steps=reference_steps,
            transition_steps=0, stationary_domain=domain)
        diffusion_cfg = replace(base.diffusion, mode="none")
        run_cfg = replace(
            base, stream=stream_cfg, diffusion=diffusion_cfg,
            output_dir=str(root.parent/(root.stem+"_reference_runs")/f"domain_{domain}"),
        )
        run_cfg.validate()
        job_dir = Path(run_cfg.output_dir)
        if job_dir.exists() and (job_dir/"manifest.json").exists():
            manifest=json.loads((job_dir/"manifest.json").read_text())
            if (manifest.get("config_digest") != run_cfg.digest() or
                    manifest.get("evaluation_split") != "validation" or
                    manifest.get("code_fingerprint") != source_fingerprint()):
                raise ValueError(
                    f"Reference run {job_dir} has incompatible protocol or source revision")
            valid = validate_run(job_dir)
            if not valid["valid"]:
                if manifest.get("status") == "completed":
                    raise RuntimeError(
                        f"Completed reference {job_dir} failed scientific validation: {valid}")
                if not (job_dir/"training_checkpoint.pt").exists():
                    raise RuntimeError(f"Incomplete reference without checkpoint: {job_dir}")
                train_run(run_cfg, data_root=data_root, eval_split="validation",
                          resume=True)
        elif job_dir.exists() and any(job_dir.iterdir()):
            raise FileExistsError(
                f"Existing reference directory lacks a usable manifest: {job_dir}")
        else:
            train_run(run_cfg, data_root=data_root, eval_split="validation")
        valid = validate_run(job_dir)
        if not valid["valid"]:
            raise RuntimeError(f"Stationary reference domain {domain} failed: {valid}")
        rows = [json.loads(s) for s in (job_dir/"evaluations.jsonl").read_text().splitlines()
                if s.strip()]
        if rows[-1]["step"] != reference_steps:
            raise RuntimeError("Reference stopped before target evaluation")
        targets[str(domain)] = float(rows[-1]["accuracies"][domain])
        references.append({
            "domain": domain, "config_digest": run_cfg.digest(),
            "run_directory": str(job_dir),
            "code_fingerprint": source_fingerprint(),
            "reference_manifest_sha256": hashlib.sha256(
                (job_dir/"manifest.json").read_bytes()).hexdigest(),
            "reference_evaluations_sha256": hashlib.sha256(
                (job_dir/"evaluations.jsonl").read_bytes()).hexdigest(),
            "validation_accuracy": targets[str(domain)],
        })
    report = {
        "target_type":"independent_stationary_reference",
        "split":"validation",
        "code_fingerprint":source_fingerprint(),
        "reference_optimizer":base.bgd.optimizer,
        "reference_optimizer_config":asdict(base.bgd),
        "reference_model_config":asdict(base.model),
        "reference_steps":reference_steps,
        "protocol":protocol_keys(base),
        "targets":targets,
        "references":references,
        "warning":"Evaluator-only threshold; never supplied to online adaptation",
    }
    encoded=json.dumps(report,indent=2,sort_keys=True)+"\n"
    def publish_reference_targets(candidate: str):
        Path(candidate).write_text(encoded)
        return report
    # The existing shared artifact utility atomically publishes a new
    # document without clobbering another writer, and byte-revalidates any
    # previously frozen report against the exact current reference runs.
    write_or_revalidate(publish_reference_targets,str(root),reuse_if_valid=True)
    return report


def _document_for(path: str | Path, cfg: RunConfig) -> Path:
    """Targets are per stream seed: a directory holds one document for each."""
    path = Path(path)
    if not path.is_dir():
        return path
    matches = []
    for candidate in sorted(path.glob("*.json")):
        document = json.loads(candidate.read_text())
        if (document.get("target_type") == "independent_stationary_reference"
                and document.get("protocol") == protocol_keys(cfg)):
            matches.append(candidate)
    if len(matches) != 1:
        raise ValueError(
            f"Target directory needs exactly one document for this stream "
            f"protocol (training_seed={cfg.stream.training_seed}); "
            f"found {len(matches)}")
    return matches[0]


def load_adaptation_targets(path: str | Path, cfg: RunConfig) -> dict[int,float]:
    report = json.loads(_document_for(path, cfg).read_text())
    if report.get("target_type") != "independent_stationary_reference":
        raise ValueError("Adaptation thresholds must originate from independent references")
    if report.get("split") != "validation":
        raise ValueError("Only validation-derived adaptation thresholds may be loaded")
    if report.get("code_fingerprint") != source_fingerprint():
        raise ValueError("Adaptation targets were created by a different code revision")
    if report.get("reference_optimizer") not in ("bgd","foo_vb","sgd","adam"):
        raise ValueError("Missing independent reference optimizer identity")
    if not isinstance(report.get("reference_optimizer_config"),dict):
        raise ValueError("Missing frozen reference learner hyperparameters")
    if not isinstance(report.get("reference_model_config"),dict):
        raise ValueError("Missing frozen reference architecture")
    if not isinstance(report.get("reference_steps"),int) or report["reference_steps"]<1:
        raise ValueError("Invalid reference training exposure")
    if report.get("protocol") != protocol_keys(cfg):
        raise ValueError("Domain or transform protocol mismatch in adaptation targets")
    targets = {int(k):float(v) for k,v in report["targets"].items()}
    if set(targets) != set(range(cfg.stream.num_domains)):
        raise ValueError("Missing/extra target domain")
    if any(not 0 <= v <= 1 for v in targets.values()):
        raise ValueError("Invalid reference accuracy")
    references=report.get("references")
    if not isinstance(references,list) or len(references)!=cfg.stream.num_domains:
        raise ValueError("Incomplete independent reference provenance")
    if {int(r["domain"]) for r in references}!=set(targets):
        raise ValueError("Reference provenance domain mismatch")
    if any(r.get("code_fingerprint")!=report["code_fingerprint"]
           for r in references):
        raise ValueError("Reference run code-fingerprint mismatch")
    for entry in references:
        if not isinstance(entry.get("config_digest"),str) or len(entry["config_digest"])!=64:
            raise ValueError("Missing reference run configuration digest")
        for field in ("reference_manifest_sha256","reference_evaluations_sha256"):
            digest=entry.get(field)
            if not isinstance(digest,str) or len(digest)!=64 or any(
                    ch not in "0123456789abcdef" for ch in digest):
                raise ValueError(f"Missing or malformed reference hash: {field}")
        idx=int(entry["domain"])
        accuracy=entry.get("validation_accuracy")
        if (not isinstance(accuracy,(int,float)) or
                abs(float(accuracy)-targets[idx])>1e-12):
            raise ValueError("Reference target differs from its run record")
        # If the reference run exists on this machine, detect tampering
        # rather than trusting a plausible-looking frozen JSON report.
        run_directory=entry.get("run_directory")
        run_path=Path(run_directory) if run_directory else None
        if run_path is not None and run_path.exists():
            for filename,field in (
                ("manifest.json","reference_manifest_sha256"),
                ("evaluations.jsonl","reference_evaluations_sha256")):
                if not (run_path/filename).is_file() or hashlib.sha256(
                        (run_path/filename).read_bytes()).hexdigest()!=entry[field]:
                    raise ValueError(f"Reference run artifact checksum mismatch: {filename}")
    return targets
