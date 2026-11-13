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
