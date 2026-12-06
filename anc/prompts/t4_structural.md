A neural network (arch.json, theta0.npz, net.py) was trained as a surrogate of
the system in theory.md at the base parameter values given there. The real
system has changed in a way you are not told. measurements.csv holds {N}
measured transitions (state at time t, time step dt, state at t+dt) from the
changed system, with small measurement noise. The change may be in the named
parameters of theory.md, or in the mechanism itself: a process that theory.md
does not list may now be present.

Diagnose what changed, then edit the weights so the network approximates the
changed system over the whole domain in theory.md, including initial conditions
not covered by the measurements. Change as little as necessary.

If you conclude that the mechanism itself changed, describe the new process in
structural_change in out/report.json (see report_schema.json): what it is, its
contribution to each rate of change, and your estimate of any new rate
constant. In inferred_change list only named parameters of theory.md that you
believe changed.
