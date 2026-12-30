# Mathematical specification

The original diagonal Gaussian BGD posterior is q(theta) = product_i Normal(mu_i, sigma_i^2).

For a minibatch B of size b, draw K weights theta(k) = mu + sigma * epsilon(k).
Let L(theta) be summed negative log likelihood, not mean loss.
g_i = mean_k partial L(theta(k))/partial theta_i.
h_i = mean_k [partial L(theta(k))/partial theta_i * epsilon_i(k)].

Reference update:
mu_i(new) = mu_i - eta * sigma_i^2 * g_i.
z_i = sigma_i * h_i / 2.
sigma_i(new) = sigma_i * exp(-asinh(z_i)).

The stable exp/asinh form is algebraically equal to the original
sigma * (sqrt(1 + z^2) - z), avoiding positive-z cancellation.

## Proposal VG-BGD process noise

This is the studied method (`proposal_selective`, `proposal_global`,
`proposal_constant`; `prior_dynamics.py`). It is applied before the BGD
Monte Carlo sampling of the same update.

V = causal volatility in [0,1] from the three-signal CUSUM below.
v0_i = initial posterior variance of parameter i.
r_i = clip(sigma_i^2 / v0_i, 0, 1).
G_i = clip(r_i, g_min, 1).
Q_i = v0_i * min(q_max, strength * V * G_i).
sigma_minus_i^2 = sigma_i^2 + Q_i.

`proposal_global` uses G_i = 1. `proposal_constant` uses G_i = 1 and replaces V
with the frozen `constant_level`. q_max is `max_added_variance_ratio`; it limits
only the added variance, never the existing posterior variance. Further limits
(precision discount, prior variance ratio, lifetime budget) apply only when set.

## Proposal three-signal CUSUM

Implemented in `proposal_detector.py`. The three signals are the current
pre-update predictive NLL, the posterior KL of the previous update and the
gradient conflict of the previous update. Conflict is 1 minus the cosine between
a short and a long exponential average of the mean MC gradient, clipped to [0,2].

Each signal s is normalized with its frozen stationary median and MAD:
z_s = clip((s - median) / max(1.4826 * MAD, scale_floor), -z_clip, z_clip).
A signal that does not exist yet contributes 0.

e_t = w_surprise * z_surprise + w_kl * z_kl + w_conflict * z_conflict.
C_t = min(limit, max(0, leak * C_(t-1) + e_t - kappa)).
V_t = clip((C_t - low) / (high - low), 0, 1).

limit is `cusum_max`, or `cusum_high` when `cusum_anti_windup` is set; the
defaults are leak = 1 and no anti-windup. The instantaneous ablation replaces
leak * C_(t-1) with 0. An alarm is raised on each step where V_t >= 0.5 becomes
true after being false. V_t = 0 and C_t is not accumulated for the first `warmup_steps` updates.

## Exploratory diffusion laws

The method names `uniform`, `selective`, `rate_selective`, `constant` and
`oracle` are a separate, earlier family (`optim.py`), not the proposal:

r_i = clip(sigma_i^2 / v0_i, 0, 1).
G_i = g_min + (1-g_min) * r_i^gamma for `selective` and `rate_selective`, else 1.
Q_i = strength * V * v0_i * G_i.
sigma_minus_i^2 = max(sigma_i^2, min(sigma_i^2+Q_i, multiplier^2 * v0_i)).

`constant` replaces V with a fixed value. `none` has Q_i=0, preserving the
original BGD equations. `oracle` uses hidden transition truth and is NOT a
task-free method.

## EMA detector (exploratory)

Predictive surprise:
p_t(y|x) = mean_k softmax(f_theta(k)(x))[y].
S_t = mean_i -log(max(p_t(y_i|x_i), epsilon)).
z_t = clipped standardized excess surprise against causally estimated reference.
u_t = max(0,z_t-z_threshold).
F_t = fast_decay*F_(t-1)+(1-fast_decay)*u_t.
P_t = slow_decay*P_(t-1)+(1-slow_decay)*u_t.
V_t = clamp((F_t-fl)/(fh-fl),0,1)*clamp((P_t-pl)/(ph-pl),0,1).

## Streams, retention and caps

In controlled mixture P_t = (1-w_t)P_A+w_t P_B.
The population total variation change is
TV(P_t,P_(t+1))=abs(w_(t+1)-w_t)*TV(P_A,P_B).
The learner does not observe the true TV distance.

For symmetric finite ramps, each domain receives exactly BR/2 appearances
inside each adjacent transition. First/last hold = L-R/2, middle = L-R,
where L=total_steps/num_domains.

Retention reference is accuracy after each domain's first pure hold.
Forgetting (`mean_final_forgetting`, Eq. 20) is positive peak-after-acquisition
minus final accuracy on earlier domains; reference-minus-final is reported
separately as `mean_reference_to_final_forgetting`,
and backward transfer preserves its sign. Retention AUC uses trapezoidal
integration across fixed checkpoints.

Posterior process-noise capping controls the injected prior diffusion.
It does not clamp the original BGD posterior recursion, because doing so
would change the no-diffusion baseline.

## Detection metrics across batch sizes

The matching tolerance (100), detection delay and false-alarm rate are expressed in online updates. They are not comparable between runs with different batch sizes, because one update then covers a different number of examples.

## Detector sensitivity under gradual drift

In the recorded Gaussian runs with the EMA detector enabled (balanced stream,
strong severity, R=3200, no diffusion; 29 runs) the detector raised no alarm. A
method gated on it would therefore behave as stable BGD in that setting. Report
detection recall beside any gated result for gradual drift.
