# Gaussian population drift: exact joint-distribution truth

## Motivation

A learning model should never receive environment transition labels or
drift magnitude. The evaluator may possess those labels to score how well
a *task-agnostic* detector tracks change.

For ordinary image-domain mixtures, the existing
\`true_drift_rate_proxy\` is total variation over hidden **source IDs**,
NOT total variation over observed image distributions.

The Gaussian benchmark adds a separate, exact population **joint
\`(X,Y)\`** total-variation rate. This is important for RQ1 because a
source mixture can change rapidly while its generating distributions are
very similar; conversely, a small change in mixture weight can correspond
to a large actual distributional change.

## Exact model and derivation

The source domain \`d\` has uniform class prior and Gaussian conditional
density:

\`\`\`text
Y ~ Uniform({0,1,...,9})
X | Y=y, domain=d ~ Normal(m_y + delta_d, sigma^2 I)
\`\`\`

All source domains share the same covariance and class means \`m_y\`,
but have different domain offsets \`delta_d\`. Thus for any pair of
domains A,B, the exact *population joint* total variation is:

\`\`\`text
TV(P_A(X,Y), P_B(X,Y))
   = erf(||delta_B - delta_A||_2 / (2 sqrt(2) sigma))
\`\`\`

This is the class-prior-weighted Gaussian TV; because every class has
the same offset difference and variance, it is identical for every y.

When consecutive source mixtures have support in A and B only:

\`\`\`text
P_t = (1 - w_t) P_A + w_t P_B
P_(t-1) = (1 - w_(t-1)) P_A + w_(t-1) P_B

TV(P_t,P_(t-1))
    = |w_t - w_(t-1)| * TV(P_A,P_B).
\`\`\`

This equality is exact for those *population* mixtures, including
abrupt transitions (w changes from 0 to 1). A stationary mixture has
zero population drift even when it contains three or more components.

For transitions whose union of active supports contains **more than
two distinct domains**, the implementation reports
\`population_joint_tv = null\` and a specific unavailable measure.
A pairwise TV cannot in general be substituted for the TV of a
multi-component Gaussian mixture. It must not be silently imputed.

## Implementation and nonleakage

\`drift_truth.py\` precomputes Gaussian pair TVs once and produces
\`population_joint_tv\` and \`population_truth_measure\` as evaluator-only
fields. The training environment trace records:

- \`true_drift_rate_proxy\`: hidden-source-ID total variation;
- \`gaussian_population_joint_tv_rate\`: exact joint \`(X,Y)\` TV;
- \`gaussian_population_truth_measure\`: definition or unavailable reason.

The learner's inputs, model, detector and BGD optimizer never receive
these oracle quantities. \`experiments.validate_run\` reconstructs both
kinds of truth independently from the public environment generator
configuration, and recomputes the reported Gaussian population rate
correlation. Aggregation preserves both the ordinary latent-source
and Gaussian population correlation summaries.

**Do not call this image-marginal \`P(X)\` TV**: the exact derivation
covers \`P(X,Y)\`, which is not generally equal to marginal \`P(X)\` TV.

## Verification status

Mathematical identity was independently checked with high-resolution
one-dimensional numerical integration for standardized shifts
0.2, 1, 2, and 5, at two different mixture weights. The exact expression
and numerical TV agreed to order \`1e-11\` absolute. This verifies the
Gaussian two-mixture identity, not actual model effectiveness.

Repository regression tests now specify exact pairing, no-shift
behavior, unsupported three-domain changes, and immutable evaluator
annotations. The complete GitHub checkout, end-to-end Gaussian
training, CUDA execution, and multi-seed scientific outcomes remain
**unverified** in this tool environment because a working repository
checkout and GitHub Actions test logs are not available.

## Next experimental step

Execute the registered \`gaussian_magnitude\` RQ1 plan with independently
seeded methods. Compare estimated rates against **both** hidden-source
and observable population TV, then condition accuracy and forgetting
on separately manipulated mixture-duration and mean-shift magnitude.
Pre-register a confirmatory endpoint; never tune on final test outcomes.
