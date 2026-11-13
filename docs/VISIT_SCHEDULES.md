# Fixed-H and explicit visit/recurrence schedules

Both new scheduling protocols deliberately differ from the exactly
exposure-balanced primary experiment. They must be analyzed separately.

- fixed_hold: domains 0..J-1 each receive H pure updates. Required total
  steps = J*H + (J-1)*R. Increasing transition duration R changes total
  training exposure and optimizers updates.
- custom_visits: explicit visit_domains and visit_holds (for example
  0,1,0 and 3,4,3) with required horizon sum(holds)+(visits-1)*R.
  Revisits are allowed; consecutive identical visits are not.

Use the existing symmetric ramps. Source metadata remains in evaluator-only
environment truth; non-oracle learners see only examples and labels. Neither
protocol claims balanced per-domain exposure.
