# Dataset fingerprints for ordinary BGD/FOO-VB/point experiments

Every ordinary training run now hashes exact ordered train, validation and test
tensor contents (including dtype, shape, split name and labels). The three
SHA256s are stored in manifest, saved checkpoint and summary. The experiment
validator confirms they agree and recomputes the three-level scientific IDs.

On resume, the loaded dataset is rehashed before the saved model or optimizer
is mutated. A different split or different dataset bytes is rejected.

The normal check is **not** an independent replay of held-out predictions; it
cross-checks the stored provenance fields. `validate --replay-heldout` reloads
the original content and recomputes the predictions (see
[held-out replay](FINAL_HELDOUT_REPLAY.md)). The source fingerprint changes when code is extended, so frozen
calibration from old revisions must be refitted rather than silently reused.
