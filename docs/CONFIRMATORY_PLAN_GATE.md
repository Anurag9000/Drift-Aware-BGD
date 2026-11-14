# Confirmatory paired statistical inference — complete-plan gate

## Why an apparently valid CSV is insufficient

Pairing every existing row in an aggregate is not sufficient to claim
confirmatory evidence. If an entire severity/rate stratum is missing,
or if both treatment and control silently fail on seed 45, a
within-CSV pairing procedure can still return a seemingly convincing
difference. A manually edited aggregate can also conceal the omission.

The confirmatory pathway must therefore prove that every frozen
planned job is represented by an independently audited completed run,
not merely that the surviving CSV happens to have matched pairs.

## Frozen-protocol acceptance gate

The command \`analyze-paired-multitest\` supports an optional
\`--confirmatory-plan\`. Supplying it activates strict pre-inference
checks. It requires **explicit** \`--expected-jobs\` and
\`--expected-strata\` and the \`--required-methods\` of the declared plan.

The gate verifies, in order:

1. \`audit.json\` exists alongside \`all_validated_runs.csv\`.
2. The CSV SHA-256 equals the digest recorded when aggregation
   finished. Any changed outcome byte invalidates the evidence.
3. The plan SHA-256 equals the plan used to generate the aggregate.
4. The recorded planned job count and valid CSV-row count are exact,
   with no incomplete/failed jobs.
5. Every planned config digest maps to **exactly one** CSV row. Foreign,
   duplicate and missing jobs are rejected.
6. Every row has the explicitly held-out \`test\` evaluator split.
7. \`audit_suite(..., check_results=True)\` independently revalidates all
   underlying job artifacts and the required seed/method/condition grid.
8. The paired inference itself rejects absent method cells, missing
   metrics, mismatched RNG streams/datasets and duplicate seed identities.

No \`--allow-incomplete-pairs\` override is permitted when
\`--confirmatory-plan\` is active. One cannot transform incomplete
evidence into confirmatory evidence by acknowledging its omissions.

## Commands

Exploratory CSV-only inference (reports explicit exploratory status):

\`\`\`bash
python -m drift_aware_bgd analyze-paired-multitest \
  --csv results/aggregated/all_validated_runs.csv \
  --output results/analysis/exploratory_paired.json \
  --control none --treatment proposal_selective
\`\`\`

Complete frozen primary proposal analysis, once the actual 300 jobs
have finished and passed all validations:

\`\`\`bash
python -m drift_aware_bgd analyze-paired-multitest \
  --csv results/aggregated/all_validated_runs.csv \
  --output results/analysis/confirmatory_paired.json \
  --confirmatory-plan results/plans/proposal.jsonl \
  --expected-jobs 300 \
  --expected-strata 75 \
  --required-methods none,proposal_constant,proposal_global,proposal_selective \
  --control none --treatment proposal_selective \
  --metrics prequential_nll,final_mean_accuracy
\`\`\`

The primary proposal is four diffusion conditions times five independent
seeds times three shift severities times five transition rates (300 jobs,
75 matched four-method strata). For a different predeclared study, pass
its true expected count/strata and method list. Neither the code nor
the examples claim that these 300 jobs have been executed.

To reproduce fail-closed checks after installing the project:

\`\`\`bash
python -m pytest -q tests/test_analysis_plan_gate.py
python -m pytest -q tests/test_paired_multitest.py
python -m pytest -q tests/test_suite_audit.py
\`\`\`

## What this gate does not prove

A source/file hash is tamper evidence within the declared provenance
workflow, not a cryptographic signature issued by an independent
replication authority. A complete result suite is necessary but does
not prove that a method is novel, accurately reproduced, free from
data leakage, statistically powerful, or better than a baseline.

Statistical claims still require frozen hypotheses, seed-clustered
uncertainty, multiplicity correction, correct task-free information
access, prior validation-only tuning and a clear separation of
exploratory from final-test results.

**Status:** Code and tests committed; full-repository integration
tests and the actual confirmatory job matrix remain unverified.
