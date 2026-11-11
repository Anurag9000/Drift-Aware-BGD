# Upstream BGD migration, reference fidelity and verification

## Immutable upstream source

- Original repository: https://github.com/igolan/bgd
- Pinned source revision: 275cab5dfd653d45863ba86fd547dec8d3e4f272
- Vendor directory: upstream/bgd_original/
- MIT license and author attribution preserved.
- Full source integrity: all 23 non-DS_Store upstream tracked blobs, including the binary figure, match their original Git blob SHA exactly. The upstream file contents have not been altered.
- Four original macOS .DS_Store files are intentionally not vendored.

## Distinct optimizer implementations

| Reference | Definition | Status |
|---|---|---|
| BGD-Legacy | Unmodified original authors' source and historical dependency metadata | Source preserved; historical runtime not executed |
| BGD-Modern-Original | Original authors' aggregate_grads and step through OriginalBGDAdapter | Coded, parity tests added; no executed passing suite yet |
| BGD-Independent | Previous DiagonalBGD implementation with stable sigma update | Retained as numerical control |
| VG-BGD-Proposal | Proposal-exact injected process variance, original-source posterior update when backend=original | Coded, real-data verification pending |
| VG-BGD-Existing | Previous independent gate/exponent and total predictive-variance cap | Retained as separate experimental mechanism |

Use bgd.backend=original for the source-authoritative BGD update. Default independent maintains compatibility with previous configurations. Every experiment's full configuration is hashed, so backend choice is part of its provenance.

Important compatibility distinction: the original adapter uses the new framework's separate torch.Generator for posterior-weight sampling, but calls the upstream optimizer's unchanged gradient aggregation and posterior update. This is not bitwise reproduction of the 2019 full training executable.

## Original source defects to preserve only in upstream snapshot

- Original NNTrainer uses type(self.optimizer) == BGD, which bypasses native sampling for optimizer subclasses.
- ContinuousMultinomialSampler.__len__ incorrectly takes len() of the integer samples_in_batch.
- Original PyTorch and torchvision pins are obsolete for this research installation.
- Original ProbeManager uses deprecated pandas DataFrame.append.
- Original sigma recursion is susceptible to numerical cancellation for extreme inputs; existing independent backend uses the stable algebraically equivalent form.
- Legacy BGD step consumes redundant global RNG draws during mean-weight restoration; the original adapter preserves this step and uses separate RNGs for training and evaluation perturbations.

## Verification gates

1. Run python -m pytest tests/test_upstream_parity.py tests/test_proposal_diffusion.py tests/test_proposal_detector.py tests/test_proposal_calibration.py -q.
2. Run python -m pytest -q and python -m compileall -q src tests scripts.
3. Run python scripts/smoke_suite.py --output results/integration_smoke.
4. Run an independent paired synthetic stream with original vs independent backend under identical seeds, and compare posterior and prequential traces.
5. Run source-original continuous Permuted-MNIST reproduction using its historical sampler and exact original preprocessing; this is a separate run from the controlled five-domain experiment.
6. Confirm true GPU results and compute matching before claiming any VG-BGD benefit.

GitHub Actions in this environment has reported infrastructure-level failures without accessible executed test steps. It cannot currently be treated as evidence of passing or failing pytest.

## Exact proposal distinction

proposal_selective uses G_i=clip(sigma_i^2/(sigma_0i^2+eps),g_min,1), Q_i=sigma_0i^2 * min(q_max, alpha*V*G_i).
proposal_global replaces the gate with one; proposal_constant uses a frozen constant V. Each method caps the *added variance* Q_i, and does not cap or decrease existing posterior variance.

proposal_cusum combines current pre-update predictive NLL with lagged posterior KL and lagged short/long gradient EMA conflict. Its median/MAD reference must be frozen from independent stationary training traces, never chosen using final experimental test results.
