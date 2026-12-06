"""Base training sets, measurement sets and test trajectory sets.

Three kinds of data, deliberately very different:

  base training   abundant and clean. 500 trajectories of the BASE system, 40
                  states each at random times in [0, T], paired with the exact
                  derivative. The "trained from a high-fidelity simulator" story.
  adaptation      scarce, noisy, experiment-like. n measured transitions
                  (c_t, dt, c_{t+dt}) of the CHANGED system, spread over n/4
                  initial conditions drawn from the adaptation box, 1% state
                  noise on both ends, clipped to the physical domain. The same
                  measurement set goes to every method.
  evaluation      whole trajectories from held-out initial conditions, never split
                  within a trajectory. `test_in` from the adaptation box,
                  `test_out` from the full IC distribution outside that box.

Everything here is ground truth and lives outside any sandbox.
"""

from __future__ import annotations

import json
import os

import numpy as np

from . import nets, systems

REPO = systems.REPO
#: Models root. `WSP_MODELS_ROOT` overrides it ONLY for smoke tests and dry-run
#: sandboxes (e.g. /tmp smoke-trained nets for a system not yet trained); the
#: default is the repo's models/. src.train refuses --smoke into the default.
MODELS = os.environ.get("WSP_MODELS_ROOT") or os.path.join(REPO, "models")
TRUTH = os.path.join(REPO, "truth")
#: Cache of held-out test trajectories. `WSP_TESTSETS_ROOT` redirects it for
#: smoke tests so they leave no file under truth/. Contents are deterministic.
TESTSETS = os.environ.get("WSP_TESTSETS_ROOT") or os.path.join(TRUTH, "testsets")

_STATS: dict[str, dict] = {}
_CHANGES: dict | None = None


def write_atomic_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def save_atomic_npz(path: str, **arrays) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + "_tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# frozen per-system statistics and architecture
# --------------------------------------------------------------------------- #

def stats(sysid: str) -> dict:
    """Frozen base-system statistics (state domain, state scale, derivative
    mean/std). Computed once and cached on disk: the measurement noise level and
    the network normalizer both depend on it, so it must never drift."""
    if sysid in _STATS:
        return _STATS[sysid]
    # rxn_struct uses rxn's frozen statistics (systems.model_system).
    ms = systems.model_system(sysid)
    if ms != sysid:
        _STATS[sysid] = stats(ms)
        return _STATS[sysid]
    path = os.path.join(MODELS, sysid, "sysstats.json")
    if os.path.exists(path):
        with open(path) as fh:
            s = json.load(fh)
    else:
        s = systems.base_state_stats(sysid)
        write_atomic_json(path, s)
    _STATS[sysid] = s
    return s


def arch(sysid: str) -> dict:
    sysid = systems.model_system(sysid)     # rxn_struct -> rxn's architecture
    d = systems.n_state(sysid)
    sizes = nets.layer_sizes(sysid, systems.nets_cfg(), d)
    return nets.make_arch(
        sysid,
        sizes,
        systems.nets_cfg()["nets"][sysid]["activation"],
        stats(sysid),
        systems.state_names(sysid),
    )


def wrap_indices(sysid: str) -> dict:
    names = systems.state_names(sysid)
    return {names.index(k): float(v) for k, v in systems.wrap_spec(sysid).items()}


def clip_box(sysid: str) -> np.ndarray:
    return systems.blowup_box(stats(sysid))


# --------------------------------------------------------------------------- #
# change sets
# --------------------------------------------------------------------------- #

def changes() -> dict:
    """truth/changes.json. Built on first use from the §5.1(c) generator.

    Group-2 extension systems' change sets live in truth/changes_ext.json
    (systems.build_ext_change_sets, new seeds) and are merged in here. The merge
    never overrides a key from changes.json, so core truth is untouched.
    """
    global _CHANGES
    if _CHANGES is None:
        path = os.path.join(TRUTH, "changes.json")
        if not os.path.exists(path):
            write_atomic_json(path, systems.build_change_sets())
        with open(path) as fh:
            merged = json.load(fh)
        ext = systems.ext_systems()
        if ext:
            epath = os.path.join(TRUTH, "changes_ext.json")
            if not os.path.exists(epath):
                write_atomic_json(epath, systems.build_ext_change_sets())
            with open(epath) as fh:
                for k, v in json.load(fh).items():
                    merged.setdefault(k, v)
        _CHANGES = merged
    return _CHANGES


def change(sysid: str, change_id: str) -> dict:
    for split in ("dev", "test"):
        for c in changes()[sysid][split]:
            if c["change_id"] == change_id:
                return dict(c, split=split)
    raise KeyError(f"no change {change_id!r} for {sysid}")


def change_ids(sysid: str, split: str) -> list[str]:
    return [c["change_id"] for c in changes()[sysid][split]]


def change_kind(sysid: str, change_id: str) -> str:
    return change(sysid, change_id)["split"]


# --------------------------------------------------------------------------- #
# base training data
# --------------------------------------------------------------------------- #

def _full_trajectories(sysid: str, params: dict, c0: np.ndarray) -> np.ndarray:
    """States at every integrator step, including t=0: (n_ic, n_steps+1, d)."""
    h, T = systems.h_step(), systems.horizon(sysid)
    n_steps = int(round(T / h))
    traj, _ = systems.rk4_rollout(
        lambda C: systems.f_true(sysid, C, params), c0, h, n_steps, 1, sysid=sysid
    )
    return np.concatenate([np.atleast_2d(c0)[:, None, :], traj], axis=1)


def derivative_pairs(sysid: str, params: dict, n_traj: int, per_traj: int, seed_tag):
    """(state, exact derivative) pairs from `n_traj` trajectories, `per_traj`
    states each at random times in [0, T]."""
    rng = np.random.default_rng(systems.stable_seed(sysid, "pairs", *seed_tag))
    c0 = systems.sample_ic(sysid, n_traj, rng, which="full")
    traj = _full_trajectories(sysid, params, c0)
    idx = rng.integers(0, traj.shape[1], size=(n_traj, per_traj))
    S = np.take_along_axis(traj, idx[:, :, None], axis=1).reshape(-1, traj.shape[2])
    return S, systems.f_true(sysid, S, params)


def base_training_set(sysid: str, params: dict, tag: str):
    cfg = systems.training_cfg()["base_training"]
    Str, Dtr = derivative_pairs(
        sysid, params, int(cfg["n_traj"]), int(cfg["states_per_traj"]), (tag, "train")
    )
    Sva, Dva = derivative_pairs(
        sysid, params, int(cfg["n_val_traj"]), int(cfg["states_per_traj"]), (tag, "val")
    )
    return Str, Dtr, Sva, Dva


# --------------------------------------------------------------------------- #
# measurements (adaptation data)
# --------------------------------------------------------------------------- #

def measurements(sysid: str, change_id: str, n: int, rep: int) -> dict:
    """n measured transitions of the changed system.

    Seed is a stable hash of (system, change_id, n, rep) -- deliberately NOT of
    the starting-network index, so every net and every method is compared on
    identical measurements.
    """
    mcfg = systems.systems_cfg()["measurement"]
    per_ic = int(mcfg["per_ic"])
    dt = float(mcfg["dt"])
    h, T = systems.h_step(), systems.horizon(sysid)
    assert n % per_ic == 0, f"budget {n} must be a multiple of {per_ic}"
    n_ic = n // per_ic

    p = systems.changed_params(sysid, change(sysid, change_id))
    rng = np.random.default_rng(
        systems.stable_seed(sysid, change_id, n, rep, "measure")
    )
    c0 = systems.sample_ic(sysid, n_ic, rng, which="adapt")
    traj = _full_trajectories(sysid, p, c0)            # (n_ic, n_steps+1, d)

    step_dt = int(round(dt / h))
    max_start = int(round(float(mcfg["t_window_frac"]) * T / h))
    starts = np.stack(
        [rng.choice(max_start + 1, size=per_ic, replace=False) for _ in range(n_ic)]
    )

    ic_index = np.repeat(np.arange(n_ic), per_ic)
    s = starts.reshape(-1)
    Ct = traj[ic_index, s, :]
    Cn = traj[ic_index, s + step_dt, :]

    sd = systems.noise_std(sysid, stats(sysid))
    Ct_obs = Ct + rng.normal(0.0, sd, size=Ct.shape)
    Cn_obs = Cn + rng.normal(0.0, sd, size=Cn.shape)
    if systems.is_nonneg(sysid):
        Ct_obs = np.maximum(Ct_obs, 0.0)
        Cn_obs = np.maximum(Cn_obs, 0.0)

    return {
        "c_t": Ct_obs,
        "c_next": Cn_obs,
        "dt": dt,
        "substeps": int(step_dt),
        "t_start": s * h,
        "ic_index": ic_index,
        "c_t_clean": Ct,
        "c_next_clean": Cn,
    }


def measurements_csv(sysid: str, m: dict) -> str:
    """The sandbox's measurements.csv: rows `c_t..., dt, c_next...`. Clean values
    and start times are ground truth and are NOT included."""
    names = systems.state_names(sysid)
    head = (
        [f"{x}_t" for x in names] + ["dt"] + [f"{x}_next" for x in names]
    )
    rows = [",".join(head)]
    for ct, cn in zip(m["c_t"], m["c_next"]):
        vals = list(ct) + [m["dt"]] + list(cn)
        rows.append(",".join(f"{v:.6g}" for v in vals))
    return "\n".join(rows) + "\n"


# --------------------------------------------------------------------------- #
# evaluation sets
# --------------------------------------------------------------------------- #

def test_ics(sysid: str) -> tuple[np.ndarray, np.ndarray]:
    """Held-out initial conditions, fixed per system across all changes."""
    n = int(systems.systems_cfg()["evaluation"]["n_test_ic"])
    rin = np.random.default_rng(systems.stable_seed(sysid, "test_in"))
    rout = np.random.default_rng(systems.stable_seed(sysid, "test_out"))
    return (
        systems.sample_ic(sysid, n, rin, which="adapt"),
        systems.sample_ic_outside_box(sysid, n, rout),
    )


def test_trajectories(sysid: str, change_id: str | None) -> dict:
    """True trajectories of the changed system (or the base system when
    `change_id` is None) from both held-out IC sets, cached under truth/testsets/.
    """
    tag = change_id if change_id is not None else "base"
    path = os.path.join(TESTSETS, f"{sysid}__{tag}.npz")
    if os.path.exists(path):
        with np.load(path) as z:
            return {k: np.array(z[k]) for k in z.files}
    p = (
        systems.base_params(sysid)
        if change_id is None
        else systems.changed_params(sysid, change(sysid, change_id))
    )
    ic_in, ic_out = test_ics(sysid)
    out = {
        "ic_in": ic_in,
        "ic_out": ic_out,
        "traj_in": systems.rollout_true(sysid, p, ic_in),
        "traj_out": systems.rollout_true(sysid, p, ic_out),
        "times": systems.saved_times(sysid),
    }
    save_atomic_npz(path, **out)
    return out
