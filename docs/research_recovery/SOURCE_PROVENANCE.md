# Source and execution provenance

## Repository identity

Live MtechDEServer checkout: /home/anurag24092/Projects/Drift-Aware-BGD. Branch main tracks origin/main at 6779b3770b7862b04933f7d94aa6a43e1db014a9. Current package source fingerprint at the time of verification: 6d400e171e38841e92aef4caa8fa0291009f36862cf2058a0ae0f3f0c1a95afa.

The checkout had 35 dirty paths before this continuation. Existing changes were inspected and retained. This continuation modified the already-dirty source-first shell script and added a test in test_source_pipeline_configs.py. It created new research-recovery outputs and documentation. Recheck git status before any commit; never commit the pre-existing work as if authored here.

## Pinned external sources

- Original BGD: https://github.com/igolan/bgd, commit 275cab5dfd653d45863ba86fd547dec8d3e4f272. Local verifier matched all 23 declared nonmetadata Git blob hashes.
- FOO-VB: https://github.com/chenzeno/FOO-VB, commit 5aa9aaa4ce10705b0ef40a8e52076486c33df854. Local verifier matched 5/5 declared blobs.
- Variational Beam Search: https://github.com/mandt-lab/variational-beam-search, commit e48456d852b51594a053ae5d7ed59684cb0f8eaf. Local verifier matched 17/17 selected blobs.

These checks establish local vendored-byte identity, not full paper reproduction. The configured GitHub SSH key cannot access the remote codex/mtech-verification-fixes branch; no local branch or remote ref for that historical branch is available in the checked refs. The original proposal PDF was not found on the server.

## Historical execution identity

The v5 campaign plan fingerprint matches the current package source fingerprint. All 12 primary manifests match that same fingerprint. Their completed trace hashes and all integrity checks except final checkpoint file presence pass. The checkpoint attestations remain in manifests, but corresponding training_checkpoint.pt files are absent. No matching checkpoint was found in searched server home, data, scratch, or mount paths. Therefore posterior-state replay and exact resume verification are unavailable for those runs.


## Original BGD paper configuration context

The primary BGD paper’s Appendix D specifies the continuous permuted-MNIST experiment with a 2×200 fully connected network, 32×32 zero-padded MNIST inputs, B=128 sampled with replacement, σ_init=0.06, η=1, and three seeds (2019–2021). See [arXiv HTML Appendix D](https://arxiv.org/html/1803.10123#appendix.D). The seed-9707 stationary detector audit reuses several of these optimizer/model values but is not itself that published continual-learning experiment. It is a stationary calibration control, and its failure must not be projected onto the paper’s reported results.
