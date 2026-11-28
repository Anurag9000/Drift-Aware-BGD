# System inventory and execution graph

Snapshot date: 2026-11-24. Host: MtechDEServer1. Checkout: /home/anurag24092/Projects/Drift-Aware-BGD. Branch main, HEAD 6779b3770b7862b04933f7d94aa6a43e1db014a9.

## Repository layout

The current tracked inventory contains 410 files: 94 Python modules in src/drift_aware_bgd, 21 scripts, 158 tracked test files, 63 Markdown documents including README and upstream documentation, 20 JSON configurations, and two research JSON files. One untracked CUDA checkpoint-resume test is also present. The source-first verify stage passed 950 tests after this review added one test to an existing test file.

The main implementation is organized around configuration and scientific identities; source-pinned learners; data and stream generation; causal prediction and detector updates; process-variance allocation; BGD updates; checkpoint and trace commits; evaluator-only metrics; validation; complete plans; statistical inference; and stage receipts. The dependency graph is:

Dataset and split -> stream sampler -> hidden environment scheduler -> learner-facing inputs and labels -> pre-update prediction -> committed prequential trace -> lawful labels -> surprise and lagged detector evidence -> volatility -> Q allocation -> predictive prior -> BGD update -> checkpoint and RNG state -> evaluator-only held-out metrics -> integrity validation -> frozen plan audit -> aggregation -> paired or hierarchical inference -> report.

The environment truth and evaluator targets are separate from the learner-facing batch. Dataset, source, plan, checkpoint, and trace identities are checked at run and suite boundaries. Current implementation details are in the package modules; the main sources inspected for this inventory include config.py, data.py, schedule.py, drift_truth.py, training.py, optim.py, detector.py, proposal_detector.py, prior_dynamics.py, experiments.py, metrics.py, analysis.py, research_pipeline.py, and cli.py.

## Research tracks

Track A is the controlled characterization of original BGD under unknown drift: rate, transition duration, severity, dwell, frequency, recurrence, transient events, posterior contraction, calibration, adaptation latency, retention, interference, and compute. It is mandatory regardless of VG-BGD outcome.

Track B tests whether causal uncertainty-guided adaptation can beat original BGD and matched diffusion controls. It is conditional on root-cause evidence and prior-art review. New mechanisms must remain distinct from original VG-BGD and have explicit equations, controls, ablations, costs, and stop rules.

The proposal setting is supervised task-free continual learning with one shared classifier and output head, no task/source IDs, no hidden boundaries or future schedule, no replay in main methods, and no held-out labels in adaptation.

## Separate execution programs

The proposal main design is B128, five domains, 20,000 minibatch calls, 4,000 batch-equivalents per domain, K=10 planning convention, and a 300-cell factorial: 4 methods x 5 rates x 3 severities x 5 seeds. Its source-first pipeline stages are verify, calibrate, pilot, primary, diagnose, aggregate, analyze.

The historical B/C repair is a distinct B512, 20,000-step, one-seed, 38-job gated campaign with 12 primary comparisons. It is not the 300-job design and does not replace B128 results. The essential_67 catalog is another historical suite and is not authorized for rerun under prior user instruction.

## Current evidence limits

No original proposal PDF matching the authoritative title was found on the server. The attached directive is truncated at the end of Stage 8D. Its reproduced specifications are temporary authority and the missing remainder is not inferred here.

The configured GitHub SSH key cannot read codex/mtech-verification-fixes. Existing traces remain available, but current run validation reports missing final checkpoints. Source hashes and trace metrics can still be audited, but exact posterior/checkpoint replay cannot.

The source-first verify receipt passed after a versioned smoke-output namespace repair. The receipt currently attests no output artifacts; separate test and smoke evidence is being retained under results/research_recovery and results/source_first_smoke.

## Current-state correction (2026-11-26)

This original inventory is a 2026-11-24 snapshot and its source-first receipt paragraph is superseded. Current checkout at the time of this refresh is branch `main`, HEAD `730e496ba547e7f2004269d24038173b1d995a01`, with 411 tracked files and 76 modified/untracked status entries. The receipt at `results/source_first_smoke` is not currently a valid receipt for this runtime contract: the recorded source fingerprint matches current (`6d400e17…`), but the receipt pins Git HEAD `6779b377…`. No verify or downstream pipeline stage was relaunched while the Track A CUDA campaign occupied the device. The live Track A queue last verified at 15:30 IST had 31 active and 235 waiting jobs among 270 resumed attempts; 90 prior terminal attempts plus four successful resumed attempts make 94/360 terminal and 266 remaining. The analyzer work and current active-run details are appended in `CURRENT_RESEARCH_STATUS.md`. This correction preserves the historical Nov 24 snapshot rather than silently rewriting it.
