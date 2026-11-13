# Checkpoint-committed evidence and crash recovery

The normal BGD/FOO-VB/point trainer records the exact SHA256 and byte length
of the JSONL prefix committed at every checkpoint:

- prequential.jsonl: steps 1..cursor
- environment_truth.jsonl: steps 1..cursor
- evaluations.jsonl: all required evaluation checkpoints <= cursor (including 0)

On resume, the saved committed prefix is parsed and attested independently for
all three traces BEFORE loading the checkpoint model/optimizer state. Only after
all traces pass can uncheckpointed suffix bytes be discarded by atomic
replacement. Partial/truncated trailing writes are recoverable, but tampering
with any committed record fails closed.

This is not a substitute for independent held-out prediction replay. Current
result validation has additional structural checks but complete trained-model
replay and hardware integration remain future verification stages.
