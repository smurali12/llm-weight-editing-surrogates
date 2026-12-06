Rules
- Work only inside this directory. Do not read or search anywhere else.
- You may run Python (numpy only) to inspect the weights and to evaluate the
  network with net.py (predict, rollout) on any inputs you construct, including
  checking candidate edits against measurements.csv. There is no simulator here
  and no other data from the changed system.
- You may NOT fit the weights with gradient descent, any optimizer, autodiff,
  or an automated search loop over weights (random search, evolutionary
  search, coordinate sweeps). Edits must come from your reasoning about what
  the weights compute. Small closed-form or least-squares solves to set a
  handful of coefficients you have identified are allowed; state them in
  rationale.
- Keep the architecture fixed. Write out/theta1.npz (same keys and shapes as
  theta0.npz) and out/report.json following report_schema.json. In
  inferred_change give your estimate of each changed parameter's new value in
  the units of theory.md. Set n_evaluations to the number of times you
  evaluated the network against the measurements. Keep rationale under 300
  words: what you found, what you changed, why.
