"""ODE right-hand sides, RK4 integration, IC sampling, and change generator.

Every system is dc/dt = f(c; p), integrated with RK4 at step `integrator.h`.
Parameters are never network inputs.
"""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(REPO, "configs")


@lru_cache(maxsize=None)
def load_yaml(name: str) -> dict:
    with open(os.path.join(CONFIGS, name)) as fh:
        return yaml.safe_load(fh)


def systems_cfg() -> dict:
    return load_yaml("systems.yaml")


def nets_cfg() -> dict:
    return load_yaml("nets.yaml")


_FT_ENV = {
    "fit_substeps": ("WSP_FIT_SUBSTEPS", int),
    "cv_max_folds": ("WSP_CV_MAX_FOLDS", int),
    "dtype": ("WSP_FIT_DTYPE", str),
}


def training_cfg() -> dict:
    cfg = dict(load_yaml("training.yaml"))
    ft = dict(cfg["finetune"])
    for key, (env, cast) in _FT_ENV.items():
        if os.environ.get(env):
            ft[key] = cast(os.environ[env])
    cfg["finetune"] = ft
    return cfg


def finetune_overrides() -> dict:
    """Which fine-tuning knobs are currently overridden from the config."""
    base = load_yaml("training.yaml")["finetune"]
    cur = training_cfg()["finetune"]
    return {k: {"config": base[k], "used": cur[k]}
            for k in _FT_ENV if base[k] != cur[k]}


def grid_cfg() -> dict:
    return load_yaml("grid.yaml")


def spec(sysid: str) -> dict:
    return systems_cfg()["systems"][sysid]


def all_systems() -> list[str]:
    """Primary and breadth base systems defined without `ext: true`."""
    return [k for k, v in systems_cfg()["systems"].items() if not v.get("ext")]


def ext_systems() -> list[str]:
    """Extension systems (`ext: true`) whose change sets live in changes_ext.json."""
    return [k for k, v in systems_cfg()["systems"].items() if v.get("ext")]


def known_systems() -> list[str]:
    return list(systems_cfg()["systems"].keys())


def is_ext(sysid: str) -> bool:
    return bool(spec(sysid).get("ext"))


def model_system(sysid: str) -> str:
    """Which system's surrogate, frozen statistics, and architecture `sysid` uses."""
    return str(spec(sysid).get("model_source", sysid))


def structural_spec(sysid: str) -> dict:
    """Ground-truth description of an undisclosed structural change (T4), or {}.
    Scorer-side only: never written into a sandbox."""
    return dict(spec(sysid).get("structural") or {})


def state_names(sysid: str) -> list[str]:
    return list(spec(sysid)["state"])


def n_state(sysid: str) -> int:
    return len(spec(sysid)["state"])


def base_params(sysid: str) -> dict[str, float]:
    return {k: float(v) for k, v in spec(sysid)["params"].items()}


def change_params(sysid: str) -> list[str]:
    return list(spec(sysid)["change_params"])


def mechanism_params(sysid: str) -> list[str]:
    """Parameters named in the stated mechanism (excludes hidden parameters)."""
    hidden = set(spec(sysid).get("hidden_params", []))
    return [k for k in base_params(sysid) if k not in hidden]


def horizon(sysid: str) -> float:
    return float(spec(sysid)["T"])


def n_nets(sysid: str) -> int:
    return int(nets_cfg()["nets"][model_system(sysid)]["n_nets"])


def is_nonneg(sysid: str) -> bool:
    return bool(spec(sysid)["nonneg"])


def wrap_spec(sysid: str) -> dict:
    return dict(spec(sysid).get("wrap") or {})


def stable_seed(*parts) -> int:
    """Deterministic 31-bit seed stable across runs, machines, and Python versions."""
    key = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") & 0x7FFFFFFF


# --------------------------------------------------------------------------- #
# right-hand sides
# --------------------------------------------------------------------------- #

def _lv(C, p):
    """Lotka-Volterra predator-prey dynamics."""
    x, y = C[..., 0], C[..., 1]
    return np.stack(
        [p["alpha"] * x - p["beta"] * x * y, p["delta"] * x * y - p["gamma"] * y],
        axis=-1,
    )


def _rxn(C, p):
    """Two-step mass-action reaction: A + B <-> C (k_f, k_r); C -> D (k_p)."""
    A, B, Cc, _D = C[..., 0], C[..., 1], C[..., 2], C[..., 3]
    fwd = p["k_f"] * A * B
    rev = p["k_r"] * Cc
    out = p["k_p"] * Cc
    dA = -fwd + rev
    return np.stack([dA, dA, fwd - rev - out, out], axis=-1)


def _rxn_struct(C, p):
    """`rxn` plus an unlisted dimerization sink 2C -> F with rate constant k_2."""
    out = _rxn(C, p)
    k2 = p.get("k_2", 0.0)
    if k2:
        Cc = C[..., 2]
        out = out.copy()
        out[..., 2] = out[..., 2] - 2.0 * k2 * Cc * Cc
    return out


def _mm(C, p):
    """Hill-2 enzyme kinetics with substrate inhibition (S, P)."""
    S, _P = C[..., 0], C[..., 1]
    S2 = S * S
    v = p["V_max"] * S2 / (p["K_M"] ** 2 + S2 + S2 * S2 / p["K_i"] ** 2)
    return np.stack([-v, v], axis=-1)


_RHS = {"lv": _lv, "rxn": _rxn, "rxn_struct": _rxn_struct, "mm": _mm}


def f_true(sysid: str, C: np.ndarray, p: dict) -> np.ndarray:
    return _RHS[sysid](np.asarray(C, dtype=float), p)


def f_mechanism(sysid: str, C: np.ndarray, p: dict) -> np.ndarray:
    """The stated mechanism with hidden simulator parameters removed."""
    hidden = set(spec(sysid).get("hidden_params", []))
    pm = {k: v for k, v in p.items() if k not in hidden}
    return _RHS[sysid](np.asarray(C, dtype=float), pm)


# --------------------------------------------------------------------------- #
# integration
# --------------------------------------------------------------------------- #

def h_step() -> float:
    return float(systems_cfg()["integrator"]["h"])


def wrap_state(sysid: str, C: np.ndarray) -> np.ndarray:
    """Wrap periodic coordinates into a canonical interval, if configured."""
    w = wrap_spec(sysid)
    if not w:
        return C
    C = np.array(C, dtype=float, copy=True)
    names = state_names(sysid)
    for name, period in w.items():
        i = names.index(name)
        C[..., i] = (C[..., i] + period / 2.0) % period - period / 2.0
    return C


def rk4_rollout(
    rhs,
    c0: np.ndarray,
    h: float,
    n_steps: int,
    save_every: int = 1,
    sysid: str | None = None,
    clip: np.ndarray | None = None,
):
    """RK4 from c0 for n_steps of size h. Returns states at every `save_every`-th
    step, shape (n_ic, n_saved, d), excluding t=0."""
    c = np.array(np.atleast_2d(c0), dtype=float)
    out, blown = [], np.zeros(c.shape[0], dtype=bool)
    for step in range(1, int(n_steps) + 1):
        k1 = rhs(c)
        k2 = rhs(c + 0.5 * h * k1)
        k3 = rhs(c + 0.5 * h * k2)
        k4 = rhs(c + h * k3)
        c = c + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if sysid is not None:
            c = wrap_state(sysid, c)
        if clip is not None:
            bad = ~np.isfinite(c)
            if bad.any():
                c = np.where(bad, 0.0, c)
            hit = np.any((c < clip[:, 0]) | (c > clip[:, 1]), axis=-1)
            blown |= hit
            if hit.any():
                c = np.clip(c, clip[:, 0], clip[:, 1])
        if step % save_every == 0:
            out.append(c.copy())
    return np.stack(out, axis=1), blown


def saved_times(sysid: str) -> np.ndarray:
    n = int(systems_cfg()["evaluation"]["n_saved"])
    T = horizon(sysid)
    return T * np.arange(1, n + 1) / n


def rollout_true(sysid: str, p: dict, c0: np.ndarray):
    """Simulator trajectories at the saved times (t = T*k/n_saved, k=1..n_saved)."""
    h, T = h_step(), horizon(sysid)
    n_saved = int(systems_cfg()["evaluation"]["n_saved"])
    n_steps = int(round(T / h))
    save_every = n_steps // n_saved
    assert save_every * n_saved == n_steps, "T/h must be divisible by n_saved"
    traj, _ = rk4_rollout(
        lambda C: f_true(sysid, C, p), c0, h, n_steps, save_every, sysid=sysid
    )
    return traj


def integrate_to(sysid: str, p: dict, c0: np.ndarray, t: float) -> np.ndarray:
    """Simulator state at a single time t (used to build measurement transitions)."""
    h = h_step()
    n_steps = int(round(t / h))
    if n_steps == 0:
        return np.array(np.atleast_2d(c0), dtype=float)
    traj, _ = rk4_rollout(
        lambda C: f_true(sysid, C, p), c0, h, n_steps, n_steps, sysid=sysid
    )
    return traj[:, 0, :]


# --------------------------------------------------------------------------- #
# initial conditions
# --------------------------------------------------------------------------- #

def _box(sysid: str, which: str) -> np.ndarray:
    """(d, 2) box for the 'full' or 'adapt' IC region."""
    sp = spec(sysid)["ic"]
    names = state_names(sysid)
    d = sp[which]
    if sp["kind"] == "box":
        return np.array([d[n] for n in names], dtype=float)
    if which == "full":
        return np.array(
            [d["A"], d["B"], d.get("C", [0.0, 0.0]), [0.0, 0.0]], dtype=float
        )
    return np.array([d["A"], d["B"], [0.0, 0.0], [0.0, 0.0]], dtype=float)


def adapt_box(sysid: str) -> np.ndarray:
    return _box(sysid, "adapt")


def full_box(sysid: str) -> np.ndarray:
    return _box(sysid, "full")


def in_adapt_box(sysid: str, C0: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    b = adapt_box(sysid)
    C0 = np.atleast_2d(C0)
    return np.all((C0 >= b[:, 0] - tol) & (C0 <= b[:, 1] + tol), axis=-1)


def sample_ic(sysid: str, n: int, rng: np.random.Generator, which: str = "full"):
    """Draw n initial conditions from the 'full' or 'adapt' IC distribution."""
    sp = spec(sysid)["ic"]
    if sp["kind"] == "box":
        b = _box(sysid, which)
        return rng.uniform(b[:, 0], b[:, 1], size=(n, b.shape[0]))
    d = sp[which]
    A = rng.uniform(*d["A"], size=n)
    B = rng.uniform(*d["B"], size=n)
    Cc = np.zeros(n)
    if which == "full":
        hot = rng.random(n) < float(d["C_frac"])
        Cc[hot] = rng.uniform(*d["C"], size=int(hot.sum()))
    return np.stack([A, B, Cc, np.zeros(n)], axis=1)


def sample_ic_outside_box(sysid: str, n: int, rng: np.random.Generator):
    """Draw n ICs from the full distribution outside the adaptation box."""
    kept = []
    while sum(len(k) for k in kept) < n:
        cand = sample_ic(sysid, max(4 * n, 64), rng, which="full")
        kept.append(cand[~in_adapt_box(sysid, cand)])
    return np.concatenate(kept, axis=0)[:n]


# --------------------------------------------------------------------------- #
# state domain / scales (frozen, base system only)
# --------------------------------------------------------------------------- #

def _base_trajectory_states(sysid: str, n_traj: int = 500) -> np.ndarray:
    rng = np.random.default_rng(stable_seed(sysid, "domain"))
    c0 = sample_ic(sysid, n_traj, rng, which="full")
    traj = rollout_true(sysid, base_params(sysid), c0)
    return np.concatenate([c0[:, None, :], traj], axis=1).reshape(-1, n_state(sysid))


def base_state_stats(sysid: str) -> dict:
    """Empirical state domain, scale, and derivative mean/std of the base system."""
    cfg = systems_cfg()
    S = _base_trajectory_states(sysid)
    lo, hi = S.min(axis=0), S.max(axis=0)
    pad = float(cfg["state_domain"]["pad_frac"]) * (hi - lo)
    lo, hi = lo - pad, hi + pad
    if is_nonneg(sysid):
        lo = np.maximum(lo, 0.0)
    for name, period in wrap_spec(sysid).items():
        i = state_names(sysid).index(name)
        lo[i], hi[i] = -period / 2.0, period / 2.0
    D = f_true(sysid, S, base_params(sysid))
    return {
        "state_lo": lo.tolist(),
        "state_hi": hi.tolist(),
        "state_scale": S.std(axis=0).tolist(),
        "deriv_mean": D.mean(axis=0).tolist(),
        "deriv_std": D.std(axis=0).tolist(),
    }


def blowup_box(stats: dict) -> np.ndarray:
    """Clip box for surrogate rollouts: padded state domain scaled about center."""
    lo = np.asarray(stats["state_lo"], dtype=float)
    hi = np.asarray(stats["state_hi"], dtype=float)
    m = float(systems_cfg()["state_domain"]["blowup_mult"])
    mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0 * m
    return np.stack([mid - half, mid + half], axis=1)


def noise_std(sysid: str, stats: dict) -> np.ndarray:
    return float(systems_cfg()["measurement"]["noise_frac"]) * np.asarray(
        stats["state_scale"], dtype=float
    )


# --------------------------------------------------------------------------- #
# change generator -- ground truth, never written inside a sandbox
# --------------------------------------------------------------------------- #

def _draw_change(sysid: str, rng: np.random.Generator) -> dict:
    cfg = systems_cfg()["change_dist"]
    names = change_params(sysid)
    base = base_params(sysid)
    lo, hi = np.log(float(cfg["factor_lo"])), np.log(float(cfg["factor_hi"]))
    min_log = np.log(float(cfg["min_factor"]))
    k = int(rng.choice(cfg["n_params"]))
    picked = list(rng.choice(names, size=min(k, len(names)), replace=False))
    logf = []
    for _ in picked:
        f = rng.uniform(lo, hi)
        while abs(f) < min_log:
            f = rng.uniform(lo, hi)
        logf.append(f)
    factors = {p: float(np.exp(f)) for p, f in zip(picked, logf)}
    return {
        "params": {p: float(base[p] * f) for p, f in factors.items()},
        "factors": factors,
    }


def build_change_sets() -> dict:
    """Dev (seed 1000) and test (seed 2001) change sets for base systems."""
    cfg = systems_cfg()["change_dist"]
    out: dict[str, dict] = {}
    for sysid in all_systems():
        sp = spec(sysid)
        mode = sp["change_mode"]
        if mode == "shared":
            continue
        if mode == "menu":
            out[sysid] = {
                "dev": [],
                "test": [
                    {"change_id": cid, "params": {k: float(v) for k, v in d.items()},
                     "factors": {k: float(v) / base_params(sysid)[k] for k, v in d.items()}}
                    for cid, d in sp["menu"].items()
                ],
            }
            continue
        entry = {}
        for split, seed, count in (
            ("dev", int(cfg["dev_seed"]), int(cfg["n_dev"])),
            ("test", int(cfg["test_seed"]), int(cfg["n_test"])),
        ):
            rng = np.random.default_rng(stable_seed(sysid, "changes", split, seed))
            entry[split] = [
                dict(change_id=f"{split}{i}", **_draw_change(sysid, rng))
                for i in range(count)
            ]
        out[sysid] = entry
    for sysid in all_systems():
        if spec(sysid)["change_mode"] == "shared":
            src = spec(sysid)["change_source"]
            out[sysid] = {
                split: [dict(c) for c in out[src][split]] for split in ("dev", "test")
            }
    return out


def changed_params(sysid: str, change: dict) -> dict[str, float]:
    """Full simulator parameter set after applying a change."""
    p = base_params(sysid)
    p.update({k: float(v) for k, v in change["params"].items()})
    p.update({k: float(v) for k, v in (change.get("hidden_params") or {}).items()})
    return p


def change_description(sysid: str, change: dict) -> str:
    """Prose for the T1 prompt placeholder (value revealed)."""
    base = base_params(sysid)
    if not change["params"]:
        return "none of the stated parameters changed"
    return " and ".join(
        f"{k} is now {v:g} instead of {base[k]:g}"
        for k, v in sorted(change["params"].items())
    )


def param_description(sysid: str, change: dict) -> str:
    """Prose for the T2 prompt placeholder (names changed parameter without value)."""
    ks = sorted(change["params"])
    if not ks:
        return "none of the stated parameters changed"
    if len(ks) == 1:
        return f"the parameter {ks[0]} changed"
    return "the parameters " + " and ".join(ks) + " changed"


def _draw_structural(sysid: str, rng: np.random.Generator) -> dict:
    """Draw a T4 structural change with log-uniform rate around `structural.center`."""
    st = structural_spec(sysid)
    lo, hi = np.log(float(st["factor_lo"])), np.log(float(st["factor_hi"]))
    val = float(st["center"]) * float(np.exp(rng.uniform(lo, hi)))
    return {
        "params": {},
        "factors": {},
        "hidden_params": {st["param"]: val},
        "structural": {k: st[k] for k in ("reaction", "rate_law", "effect", "param")},
    }


def build_ext_change_sets() -> dict:
    """Dev and test change sets for extension systems (`ext: true`)."""
    cfg = systems_cfg()["change_dist_ext"]
    out: dict[str, dict] = {}
    for sysid in ext_systems():
        mode = spec(sysid)["change_mode"]
        if mode == "dist":
            draw, n_dev, n_test = _draw_change, int(cfg["n_dev"]), int(cfg["n_test"])
        elif mode == "structural":
            st = structural_spec(sysid)
            draw, n_dev, n_test = _draw_structural, int(st["n_dev"]), int(st["n_test"])
        else:
            raise ValueError(f"{sysid}: change_mode {mode!r} not supported")
        entry = {}
        for split, seed, count in (
            ("dev", int(cfg["dev_seed"]), n_dev),
            ("test", int(cfg["test_seed"]), n_test),
        ):
            rng = np.random.default_rng(stable_seed(sysid, "changes_ext", split, seed))
            entry[split] = [
                dict(change_id=f"{split}{i}", **draw(sysid, rng)) for i in range(count)
            ]
        out[sysid] = entry
    return out
