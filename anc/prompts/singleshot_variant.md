A neural network (arch.json, theta0.npz, net.py) was trained as a surrogate of
the system in theory.md at the base parameter values given there. The real
system has changed in a way you are not told. measurements.csv holds {N}
measured transitions (state at time t, time step dt, state at t+dt) from the
changed system, with small measurement noise. One or more of the named
parameters in theory.md may have changed; the functional form is believed to
be the same.

Diagnose what changed, then edit the weights so the network approximates the
changed system over the whole domain in theory.md, including initial conditions
not covered by the measurements. Change as little as necessary.

Write your edit in a single pass. Do not evaluate candidate edits against the
measurements; n_evaluations must be 0.
