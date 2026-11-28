# Prior art and novelty boundary

## What is already established

- Online variational Bayesian continual learning and posterior carryover are established in BGD and VCL.
- Using posterior uncertainty to modulate parameter learning rates in continual learning predates this repository’s repair campaign (UCB/BCL). MESU (2025) is particularly close: it combines uncertainty-scaled learning/forgetting with a task-boundary-free Bayesian continual learning rule.
- Sequential change detection and adaptive windows, including detector calibration and error monitoring, predate this project (ADWIN and related drift detectors). Online BNN state-space approaches already use parameter random-walk process noise and adaptive drift coefficients (Chang et al., 2022; Titsias et al., 2024). Parameter-space diffusion also appears in domain-incremental future generalization (Xie et al., NeurIPS 2024), though with a different meaning and access pattern.
- Continual learning under changing streams, adaptation/retention tradeoffs, and drift-type-aware methods are broad established fields.

## Candidate contribution requiring evidence

A narrower candidate is a strictly task-free mechanism that combines a validated drift detector with uncertainty-conditioned diffusion of an online Bayesian posterior, under a cumulative injection budget, with controls that separately identify constant diffusion, globally gated diffusion, surprise-only gating, detector-only gating, and original BGD. Required conditions: same data exposure, global model/head, no hidden task/source identity or boundaries, no future schedule, no replay in the proposed primary method, and no test-label adaptation. The candidate remains provisional until prior-art coverage and exact proposal traceability are complete. It must distinguish its Q injection from existing state-space process noise, adaptive forgetting, MESU uncertainty-driven updates, and generative weight diffusion. MESU must be treated as a close comparator; the difference cannot be reduced to “uncertainty-guided” or “task-free.”

## Evidence needed before novelty or efficacy claims

1. Recover the exact proposal, equations, terminology, planned baselines, and cited works.
2. Audit historical code and source identity; do not equate B512 repaired B/C campaigns with the proposal’s B128 protocol.
3. Diagnose a failure with interventions before adding mechanisms.
4. Freeze validation-selected configurations and evaluate independent seeds/conditions with checkpoints and trace provenance.
5. Report adaptation, retention, uncertainty calibration, compute and negative controls; do not infer causality from correlations.
6. Complete a current literature search across uncertainty-based continual learning, online Bayesian learning, drift-aware plasticity, adaptive diffusion/noise, and task-free continual learning.

The present evidence does not establish that VG-BGD improves on original BGD. It also does not identify why the observed retention loss occurs. No mechanism should be described as novel or effective on the basis of the current one-seed trace result.


## New close prior art found on 2026-11-24

The ICML 2026 BiMU paper materially narrows the uncertainty-guided, task-free Bayesian-learning claim. BiMU explicitly uses uncertainty-gated relaxation toward a prior with a bounded metaplastic step size, requires neither task IDs nor boundaries, and reports long-horizon results. Its binary Bernoulli posterior and bounded-memory objective differ from Gaussian BGD plus detector-conditioned additive Q, but the proposed work must compare the exact update semantics and cannot claim uncertainty-controlled task-free Bayesian adaptation as a broad novelty.

The NeurIPS 2026 STABLE paper is close prior art for adaptive drift budgets and time-dependent stability/plasticity control. Its controller constrains parameter distance from task-boundary anchors, with an explicit task sequence and pretrained PEFT models. This is outside the present no-boundary learner contract, but makes "adaptive budget controller" alone non-distinct. Any new Q-budget variant requires a sharper mathematical separation and matched ablations.

A 2026 Springer conference chapter also couples MC-dropout predictive uncertainty thresholds to drift-triggered recent-batch retraining. It is an adjacent uncertainty-driven detector/adaptation precedent; its described optimizer and adaptation protocol differ from Gaussian BGD and process-Q injection.

Updated provisional classification: **uncertainty-guided forgetting — KNOWN_MECHANISM; task-free Bayesian adaptation — KNOWN_MECHANISM; adaptive drift budgeting — KNOWN_MECHANISM in task-aware settings; detector-triggered diagonal Q injection into source-original Gaussian BGD with independent global Q-matched controls — NOVELTY_UNRESOLVED.** No efficacy claim follows from this classification.



## FOO-VB identity clarification (2026-11-24)

The 2021 FOO-VB paper's diagonal Gaussian Algorithm 4 is the same fixed-point update as source-original diagonal BGD when eta=1 and the loss-gradient reduction is matched: mu <- mu - sigma^2 E[g], sigma <- sigma(sqrt(1+z^2)-z), z=sigma E[g epsilon]/2. Its authors' pinned README explicitly says the diagonal implementation is in their earlier BGD repository. Therefore diagonal FOO-VB is not an independent algorithmic baseline against BGD; it is a later derivation and naming lineage for the same update. The full/matrix-variate FOO-VB posterior is distinct and potentially useful as a richer Bayesian comparator, but its Kronecker covariance, SVD/GSVD work, 2,500-MC training convention, and paper protocols require matched resource and stream controls. The official matrix code is preserved under upstream/foo_vb_original; the repository's foo_vb_matrix path has prior smoke/pilot evidence, not a matched B128 proposal comparison. This narrows the novelty boundary: neither online-VB fixed-point updates nor diagonal Gaussian uncertainty-scaled BGD are new contributions here.


## BiMU implementation-to-paper qualification (2026-11-26)

BiMU remains close prior art for the mathematical concept and paper-reported research setting, regardless of reproducibility caveats. A server-side review of the final PMLR proceedings PDF and the linked public implementation history found discrepancies in the public source's variation-ratio consensus calculation and Reverse Binary Gate thresholds relative to the paper equations; the result notebooks also use more than one formula under the MMRR label, with the 2000-unit caption not matching its notebook formula. These findings strengthen the requirement to compare exact update semantics and avoid treating paper metrics as direct validation of this repository. They do not erase the conceptual prior art or prove published results invalid: the result-generating revision and quantitative effects remain unverified. Detailed evidence and hashes are in docs/research_recovery/LITERATURE_EVIDENCE_MATRIX.md.


## Causal detection and Fisher-weighted retention precedents (2026-11-26)

The full primary-source texts for BOCPD (Adams and MacKay, arXiv:0710.3742) and EWC (Kirkpatrick et al., PNAS 2017, arXiv:1612.00796) were read from server-local copies. BOCPD already provides causal predictive filtering over run length under an explicit changepoint hazard; EWC already provides Fisher-weighted parameter protection through a sequential-task posterior approximation. These establish the detector and importance-weighted retention ingredients as prior art. BOCPD models segment changes rather than neural-weight diffusion, while EWC uses task/subtask optima and quadratic pullback rather than a task-free detector and additive process Q. They are conceptual comparators and do not establish efficacy or novelty for the current method. Full verified scope and protocol limits are recorded in `LITERATURE_EVIDENCE_MATRIX.md`.


## Li et al. VBS direct-overlap update (2026-11-27)

The NeurIPS 2021 paper *Detecting and Adapting to Irregular Distribution Shifts in Bayesian Online Learning* is a close direct comparator. VBS infers a latent batch-level change variable from model evidence / conditional ELBO and, in the same Bayesian update, carries forward or broadens the Gaussian parameter posterior. Its change variable is not an independently calibrated external detector, and its implementation uses variational CNN inference plus beam search rather than source-original diagonal BGD. Still, the paper establishes joint online change inference and posterior broadening as known mechanisms. It also explicitly reports additive posterior broadening as harmful to its learning signal relative to multiplicative tempering. That finding makes additive-Q behavior a central falsifiable question for this project, not an assumed advantage. The inspected BGD implementation adds parameterwise q_i,t = sigma0_i^2 times a capped applied detector/temporal signal and posterior gate to the current variance; the VBS appendix instead describes constant isotropic additive noise Sigma + sigma_n^2 I. This is a mathematical difference in Q allocation, not a reason to dismiss the conceptual overlap or transfer VBS results as a head-to-head test.

The authors' official code was fetched and inspected on Mtech at e48456d852b51594a053ae5d7ed59684cb0f8eaf. The image experiments use variance factor 1.5 and multiply posterior standard deviation by its square root, consistent with the paper's beta=2/3 covariance expansion. This avoids a false code-paper mismatch. The official public source has no tags and core Bayesian CNN files first appear in a 2022 commit; the exact result-generating source revision is not established. No direct VBS experiment has been run here. Classification: Bayesian online shift inference and posterior broadening are KNOWN_MECHANISM; the specific externally calibrated detector plus globally Q-matched source-original BGD combination remains INSUFFICIENTLY_DISTINGUISHED / NOVELTY_UNRESOLVED until a direct mathematical and empirical comparison is completed. No efficacy claim follows.



## ICLR 2024 adaptive Kalman dynamics: claim boundary update (2026-11-27)

Titsias et al., *Kalman Filter for Online Classification of Non-Stationary Data*, is direct prior art for online predictive-loss-driven Bayesian parameter dynamics. It learns gamma=exp(-delta/2) after seeing each label and uses that coefficient in both mean contraction and isotropic covariance injection, A^- = gamma^2 A + (1-gamma^2) sigma_w^2 I. The mechanism is closer than fixed diffusion or ordinary Bayesian forgetting: adaptive process noise is already present. Their Bayesian linear readout, shared isotropic covariance, approximate Gaussian classification update, and task-agnostic but chunked CIFAR/CLOC protocols differ from source-original diagonal BGD with an external calibrated detector, per-parameter additive Q, and explicit realized-Q-matched controls. They focus on online accuracy and do not establish historical-retention gains. This makes “surprise-driven adaptive Bayesian diffusion” and “task-free adaptive process noise” untenable as broad novelty claims. The remaining candidate is the exact detector/BGD/Q-allocation/control combination, still **NOVELTY_UNRESOLVED** and not an efficacy result. Full source scope, numerical results, equations, implementation caveat, and comparison limits are in LITERATURE_EVIDENCE_MATRIX.md.

## W-Diff official-code boundary update (2026-11-27)

The linked W-Diff implementation was inspected at commit 1e6c0d7. Its code confirms a bounded historical-head queue, per-domain current classifier optimization, softmax-weighted feature prototypes, a conditional DDPM trained on classifier residuals, and averaging of generated residual-adjusted heads conditioned on unlabeled target prototypes. This makes broad “weight diffusion for evolving environments” or “generate future classifiers” novelty claims untenable. It remains mechanistically distinct from source-original BGD's single posterior with detector-controlled additive diagonal Q. Therefore W-Diff further narrows the adjacent-literature boundary but does not settle novelty of the exact detector/Q-allocation/matched-control combination, which remains NOVELTY_UNRESOLVED. Source inspection was focused, not a complete code audit or reproduction; see the evidence matrix for paths and settings.

## Neural Network Diffusion / p-diff boundary update (2026-11-27)

Wang et al. (arXiv:2402.13144v3) establishes prior art for learning a latent diffusion model over high-performing neural-network parameter subsets collected from task-trained checkpoints and decoding new parameter subsets. Its reported 200-sample generation, best/average accuracy distinction, and explicit memory scaling limits are relevant to broad weight-space-diffusion and parameter-generation claims. The method is offline distribution learning from trained checkpoints, not causal online posterior adaptation or process-noise injection into BGD. Thus broad neural-weight diffusion novelty is untenable; the detector-triggered per-parameter Q mechanism with matched controls remains **NOVELTY_UNRESOLVED**. The paper's reported best-of-200 score is candidate-selected, and the reviewed text does not disclose seed-level uncertainty. Full source scope and limitations are in the evidence matrix.

## p-diff implementation/provenance qualification (2026-11-27)

A focused inspection of the official p-diff repository at commit 0ecca89 finds a potentially consequential evaluation split issue: the CIFAR-100 code uses the test split during checkpoint selection, repeated fine-tuning checkpoint metrics, and final comparisons, while the paper labels its reported metric as validation accuracy. The same code snapshot configures 200 generated samples, whereas its tracked log reports 201; the log's mean accuracies also differ from the paper's best values, and its run provenance is not pinned. Since the paper's result-generating revision is unknown, these are reproducibility/code-paper alignment concerns, not grounds to invalidate its claims. p-diff remains prior art for offline weight-space generation; its code does not implement online Bayesian process noise. The exact VG-BGD novelty boundary remains **NOVELTY_UNRESOLVED**.
