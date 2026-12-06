A neural network (arch.json, theta0.npz, net.py) was trained as a surrogate of
the system in theory.md at the base parameter values given there. The real
system has changed: {PARAM_DESCRIPTION}; its new value is unknown.
measurements.csv holds {N} measured transitions (state at time t, time step dt,
state at t+dt) from the changed system, with small measurement noise.

Estimate the new value, then edit the weights so the network approximates the
changed system over the whole domain in theory.md, including initial conditions
not covered by the measurements. Change as little as necessary.
