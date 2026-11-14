# 181-step ordered implementation tracker

This is a machine-readable transcription of the 15 phases and 181 steps in
the conversation's implementation roadmap. View with:

```bash
python scripts/roadmap_status.py
python scripts/roadmap_status.py --phase 2
python scripts/roadmap_status.py --status coded_unverified --json
```

Statuses are deliberately conservative:

- needs_audit: the named step still requires source-level inspection and may be
  partially completed already; it is not proof that the feature is missing.
- coded_unverified: at least a substantial implementation was committed, but
  the complete checkout/test/hardware gates have NOT passed.
- full_checkout_verified: complete source checkout integration tests passed.
- reference_parity_verified: upstream source/numerical parity was established.
- hardware_verified: actual experiment hardware executed and verified.
- not_applicable: an explicitly deferred optional activity.

Every nontrivial status transition should add or update an exact 40-hex commit
reference and test evidence, keeping the ledger accurate across future turns.
This registry is not a science result or a claim of publication readiness.

## Requirement-to-source/test/document traceability

Every one of the **181 roadmap requirement IDs** is represented in
`research/requirement_traceability.json`. The source-backed entries
were seeded by reading the exact `files[]` changed in the recorded
GitHub commit for that task, with manually reviewed companion files
for historical inference, multi-pulse recovery, temporal gating,
causal-isolation tests and the coverage auditor.

That commit diff is a **candidate evidence list**, not proof that
the commit fully implements a research requirement. A requirement
without a source/test/document link remains visibly unmapped.
An unverifiable commit reference was discovered for stationary
negative controls (task 33) and corrected to the real source commit
`3903d0e71accbaba49017f2abda593702f6e58e9`.

Run the repository-local audit (no GPU/data downloads):

```bash
python -m drift_aware_bgd audit-requirements \
  --root . \
  --output results/requirement_audit/source_ledger.json \
  --reuse-if-valid
```

The resulting JSON validates:
- The exact ID domain 1..181, uniqueness, title and phase identity.
- Status/40-digit source-commit consistency against the canonical tracker.
- All mapped source, test and documentation paths and path traversal safety.
- Requirements without source mappings, tests, or documentation.
- Phase-by-phase coverage counts and exact remaining mapping gaps.

`--strict` additionally requires no unresolved implementation statuses
or coverage gaps. It is intentionally expected to FAIL until actual
completion and independently validated evidence have been recorded.
A structural pass means only that the candidate source/test/document
ledger is internally consistent. It is not a claim of test execution.

The ordinary source-first `verify` stage now invokes the non-strict
structural audit after pytest, saving a source-fingerprint-keyed receipt.
The report is create-only; `--reuse-if-valid` permits only an
identical, byte-equivalent result. Modification of old evidence is
not silently accepted.

No mapping status promotes a task automatically to hardware-tested
or original-author-parity-verified.
