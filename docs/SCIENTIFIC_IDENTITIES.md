# Three levels of experiment identity

The existing RunConfig.digest() is the legacy checkpoint identity and MUST NOT
be rewritten in place. scientific_identity.py introduces complementary,
versioned scientific identities:

1. scientific_condition_id: model, algorithm, detector, diffusion, stream and
   evaluation policy; excludes stochastic seeds, output folder, execution
   device, deterministic runtime flag and checkpoint frequency. Retains all
   calibration and process-noise budget artifact hashes.
2. stochastic_run_id: scientific condition plus model, training-stream and
   transformation seeds. Two treatments consuming the same environment can
   have different optimizer seeds while their environments remain paired.
3. execution_artifact_id: stochastic run plus source and exact dataset-content
   fingerprints, evaluation split, resolved device and deterministic settings.
   Relocating results alone does not change their identity.

The trainer records all three identities in the manifest, checkpoint and
summary, refuses to resume when the execution identity differs, and the
validator recomputes them. Legacy checkpoints, manifests and frozen calibration
files are not migrated: an old result without these fields is never treated as
having them.

Scientific condition identity does not prove equality of generated training
examples; dataset-content and schedule attestation are independent obligations.
Neither independent RNG seeds nor different output folders imply independent
benchmark examples.
