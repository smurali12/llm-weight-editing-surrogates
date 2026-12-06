"""Numpy MLP surrogate: the single source of truth for forward and rollout.

A parameter set `theta` is a dict of arrays with keys
W0, b0, W1, b1, ... where W{i} has shape (fan_in, fan_out) and b{i} shape
(fan_out,). Hidden layers use tanh; the output layer is linear.

Two spaces:

    raw          physical state / derivative units (what systems.f_true returns)
    normalized   states affinely mapped from the frozen state domain to [-1, 1];
                 derivatives standardized by the base system's derivative mean/std

`predict` goes raw state -> raw derivative. `rollout` integrates `predict` with
RK4. Both are frozen across changes: a parameter change must alter what the
surrogate outputs, never its normalizer.

Signature note: `rollout(theta, c0, dt, n_steps)` takes `n_steps` RK4 steps of
size `dt` -- so rolling a transition of length 0.1 with 10 sub-steps is
`rollout(theta, c_t, 0.01, 10)`.
"""

from __future__ import annotations

import json

import numpy as np


# --------------------------------------------------------------------------- #
# architecture description (what lands in the sandbox as arch.json)
# --------------------------------------------------------------------------- #

def make_arch(sysid: str, sizes, activation: str, stats: dict, state_names) -> dict:
    return {
        "system": sysid,
        "state_names": list(state_names),
        "layer_sizes": [int(s) for s in sizes],
        "activation": activation,
        "input_lo": list(map(float, stats["state_lo"])),
        "input_hi": list(map(float, stats["state_hi"])),
        "output_mean": list(map(float, stats["deriv_mean"])),
        "output_std": list(map(float, stats["deriv_std"])),
        "input_scaling": "cn = 2*(c - input_lo)/(input_hi - input_lo) - 1",
        "output_scaling": "dcdt = yn * output_std + output_mean",
    }


def layer_sizes(sysid: str, nets_cfg: dict, d: int) -> list[int]:
    return [d] + list(nets_cfg["nets"][sysid]["hidden"]) + [d]


def param_count(sizes) -> int:
    return sum(sizes[i] * sizes[i + 1] + sizes[i + 1] for i in range(len(sizes) - 1))


def n_layers(theta: dict) -> int:
    return sum(1 for k in theta if k.startswith("W"))


# --------------------------------------------------------------------------- #
# init / (de)serialize
# --------------------------------------------------------------------------- #

def init_params(sizes, rng: np.random.Generator) -> dict:
    theta = {}
    for i in range(len(sizes) - 1):
        lim = 1.0 / np.sqrt(sizes[i])
        theta[f"W{i}"] = rng.uniform(-lim, lim, size=(sizes[i], sizes[i + 1]))
        theta[f"b{i}"] = rng.uniform(-lim, lim, size=(sizes[i + 1],))
    return theta


def save_npz(path: str, theta: dict) -> None:
    np.savez(path, **{k: np.asarray(v, dtype=float) for k, v in theta.items()})


def load_npz(path: str) -> dict:
    with np.load(path) as z:
        return {k: np.array(z[k], dtype=float) for k in z.files}


def theta_to_json(path: str, theta: dict, sigdigits: int = 6) -> None:
    """Weights as JSON with `sigdigits` significant digits, for in-context reading
    by the editor (sandbox file theta0.json)."""
    def rnd(a):
        a = np.asarray(a, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            mag = np.floor(np.log10(np.abs(a)))
        mag = np.where(np.isfinite(mag), mag, 0.0)
        dec = (sigdigits - 1 - mag).astype(int)
        return [float(np.round(v, int(d))) for v, d in zip(a.ravel(), dec.ravel())]

    out = {k: {"shape": list(np.shape(v)), "values": rnd(v)} for k, v in theta.items()}
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)


def keys_in_order(theta: dict) -> list[str]:
    return sorted(theta, key=lambda k: (int(k[1:]), k[0]))


def flatten(theta: dict) -> tuple[np.ndarray, list]:
    keys = keys_in_order(theta)
    return (
        np.concatenate([np.asarray(theta[k]).ravel() for k in keys]),
        [(k, np.shape(theta[k])) for k in keys],
    )


def unflatten(vec: np.ndarray, layout: list) -> dict:
    out, i = {}, 0
    for k, shp in layout:
        size = int(np.prod(shp)) if shp else 1
        out[k] = np.asarray(vec[i : i + size]).reshape(shp)
        i += size
    return out


def copy_theta(theta: dict) -> dict:
    return {k: np.array(v, dtype=float, copy=True) for k, v in theta.items()}


def shapes_match(theta: dict, sizes) -> tuple[bool, str]:
    exp = {}
    for i in range(len(sizes) - 1):
        exp[f"W{i}"] = (sizes[i], sizes[i + 1])
        exp[f"b{i}"] = (sizes[i + 1],)
    if set(theta) != set(exp):
        return False, f"keys {sorted(theta)} != {sorted(exp)}"
    for k, s in exp.items():
        if tuple(np.shape(theta[k])) != s:
            return False, f"{k} has shape {np.shape(theta[k])}, expected {s}"
    if not all(np.all(np.isfinite(v)) for v in theta.values()):
        return False, "non-finite values present"
    return True, ""


def permute_hidden(theta: dict, perms: list[np.ndarray]) -> dict:
    """Function-preserving permutation of hidden units.

    For hidden layer i, permute the columns of W{i} and entries of b{i} and the
    rows of W{i+1} by the same permutation. The network computes exactly the same
    function; only the weight arrays the editor sees change.
    """
    out = copy_theta(theta)
    L = n_layers(theta)
    assert len(perms) == L - 1, f"need {L-1} permutations, got {len(perms)}"
    for i, pi in enumerate(perms):
        pi = np.asarray(pi, dtype=int)
        out[f"W{i}"] = out[f"W{i}"][:, pi]
        out[f"b{i}"] = out[f"b{i}"][pi]
        out[f"W{i+1}"] = out[f"W{i+1}"][pi, :]
    return out


# --------------------------------------------------------------------------- #
# scaling
# --------------------------------------------------------------------------- #

def scale_inputs(C: np.ndarray, arch: dict) -> np.ndarray:
    lo = np.asarray(arch["input_lo"], dtype=float)
    hi = np.asarray(arch["input_hi"], dtype=float)
    return 2.0 * (np.asarray(C, dtype=float) - lo) / (hi - lo) - 1.0


def unscale_outputs(Yn: np.ndarray, arch: dict) -> np.ndarray:
    m = np.asarray(arch["output_mean"], dtype=float)
    s = np.asarray(arch["output_std"], dtype=float)
    return Yn * s + m


def scale_outputs(Y: np.ndarray, arch: dict) -> np.ndarray:
    m = np.asarray(arch["output_mean"], dtype=float)
    s = np.asarray(arch["output_std"], dtype=float)
    return (np.asarray(Y, dtype=float) - m) / s


# --------------------------------------------------------------------------- #
# forward / rollout
# --------------------------------------------------------------------------- #

def forward_norm(theta: dict, Cn: np.ndarray, cache: bool = False):
    """Normalized state -> normalized derivative. tanh hidden, linear output."""
    L = n_layers(theta)
    h = np.asarray(Cn, dtype=float)
    acts = [h]
    for i in range(L):
        z = h @ theta[f"W{i}"] + theta[f"b{i}"]
        h = np.tanh(z) if i < L - 1 else z
        acts.append(h)
    return (h, acts) if cache else h


def predict(theta: dict, C: np.ndarray, arch: dict) -> np.ndarray:
    """Raw state -> raw derivative."""
    return unscale_outputs(forward_norm(theta, scale_inputs(C, arch)), arch)


def rollout(
    theta: dict,
    c0: np.ndarray,
    dt: float,
    n_steps: int,
    arch: dict,
    save_every: int = 1,
    wrap=None,
    clip: np.ndarray | None = None,
):
    """RK4 integration of the surrogate: `n_steps` steps of size `dt`.

    Returns (states, blown) where states has shape (n_ic, n_saved, d) and excludes
    t=0. `wrap` is a dict {state_index: period}. `clip` bounds a diverging
    surrogate so that inf/nan cannot poison the error statistics; `blown` says
    which trajectories hit it.
    """
    c = np.array(np.atleast_2d(c0), dtype=float)
    out = []
    blown = np.zeros(c.shape[0], dtype=bool)
    rhs = lambda C: predict(theta, C, arch)  # noqa: E731
    for step in range(1, int(n_steps) + 1):
        k1 = rhs(c)
        k2 = rhs(c + 0.5 * dt * k1)
        k3 = rhs(c + 0.5 * dt * k2)
        k4 = rhs(c + dt * k3)
        c = c + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if wrap:
            for i, period in wrap.items():
                c[:, i] = (c[:, i] + period / 2.0) % period - period / 2.0
        bad = ~np.isfinite(c)
        if bad.any():
            blown |= np.any(bad, axis=-1)
            c = np.where(bad, 0.0, c)
        if clip is not None:
            hit = np.any((c < clip[:, 0]) | (c > clip[:, 1]), axis=-1)
            blown |= hit
            if hit.any():
                c = np.clip(c, clip[:, 0], clip[:, 1])
        if step % save_every == 0:
            out.append(c.copy())
    return np.stack(out, axis=1), blown
