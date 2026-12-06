"""Trajectory and parameter recovery metrics evaluated on rolled-out trajectories.

Normalization convention
------------------------
Every `*_nmse` is the mean over state dimensions of (MSE in that dimension /
variance of the true trajectories in that dimension). Per-dimension
normalization keeps dimensions of different magnitude comparable; an aggregate
ratio would report only the largest one.

The variance denominator is a single pooled figure, taken over the full saved
horizon of `test_in` and `test_out` together, so every nmse in a row is
comparable: in-box vs out-of-box (C2) and short vs long horizon. nmse = 1.0
means "as good as predicting the true trajectories' pooled mean".

Every method is scored the same way: through a right-hand side
`rhs(C) -> dC/dt` in raw units, rolled out with RK4 from the held-out initial
conditions. Weight-space methods pass `nets.predict(theta, ., arch)`; B3 passes
the fitted mechanism. Nothing else differs.
"""

from __future__ import annotations

import numpy as np

from . import data, nets, systems


def _nmse(pred: np.ndarray, true: np.ndarray, var: np.ndarray) -> float:
    d = np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)
    if d.size == 0:
        return float("nan")
    return float(np.mean(np.mean(d.reshape(-1, d.shape[-1]) ** 2, axis=0) / var))


def _var(traj: np.ndarray) -> np.ndarray:
    v = np.var(traj.reshape(-1, traj.shape[-1]), axis=0)
    return np.where(v > 0, v, 1.0)


def edit_metrics(theta0: dict, theta1: dict, tol: float = 1e-8) -> dict:
    v0, _ = nets.flatten(theta0)
    v1, _ = nets.flatten(theta1)
    d = v1 - v0
    n0 = float(np.linalg.norm(v0))
    return {
        "frac_changed": float(np.mean(np.abs(d) > tol)),
        "edit_norm_rel": float(np.linalg.norm(d) / n0) if n0 > 0 else None,
    }


def param_errors(sysid: str, change: dict, estimate: dict | None,
                 tol: float = 1e-6) -> dict:
    """Relative error of a method's parameter estimate, per changed parameter.

    A parameter the method does not mention is scored at its BASE value, not
    skipped. The method was given the base values, so omitting a parameter is a
    positive claim that it did not change. Skipping it instead would quietly drop
    exactly the runs that named the wrong parameter, which is the failure mode
    C4 is meant to detect, and would bias the reported error downward.

    `param_rel_err`     mean over the parameters the change actually moved.
    `param_rel_err_all` mean over every parameter the stated mechanism names;
                        catches a method that lands the changed parameter but
                        drags the others along with it.
    `param_identified`  did the method name exactly the right set of changed
                        parameters? The direct C4 measurable.
    All are None only for methods that produce no estimate at all (B0/B1/B2, or
    an editor run whose report.json omits `inferred_change`).
    """
    none = {"param_rel_err": None, "param_rel_err_all": None,
            "param_rel_err_by": None, "param_est": None,
            "param_identified": None, "param_n_claimed": None}
    if not estimate:
        return dict(none)
    base = systems.base_params(sysid)
    truth = systems.changed_params(sysid, change)
    moved = sorted(change["params"])
    named = systems.mechanism_params(sysid)

    filled, by, claimed = {}, {}, []
    for k in named:
        v = estimate.get(k)
        v = base[k] if v is None else float(v)
        filled[k] = v
        t = truth[k]
        by[k] = abs(v - t) / (abs(t) if t != 0 else 1.0)
        if abs(v - base[k]) > tol * max(abs(base[k]), 1.0):
            claimed.append(k)
    mean = lambda keys: float(np.mean([by[k] for k in keys])) if keys else None  # noqa: E731
    return {
        "param_rel_err": mean(moved),
        "param_rel_err_all": mean(named),
        "param_rel_err_by": by,
        "param_est": filled,
        "param_identified": sorted(claimed) == sorted(moved),
        "param_n_claimed": len(claimed),
    }


class Evaluator:
    """Scores any candidate for one (system, change) pair.

    Holds the held-out trajectories, variance denominators, clip box and
    architecture so that a whole baseline sweep over nets, budgets and reps reuses
    one set of test rollouts.
    """

    def __init__(self, sysid: str, change_id: str | None):
        self.sysid = sysid
        self.change_id = change_id
        self.change = (
            None if change_id is None else data.change(sysid, change_id)
        )
        self.params = (
            systems.base_params(sysid)
            if change_id is None
            else systems.changed_params(sysid, self.change)
        )
        self.arch = data.arch(sysid)
        self.clip = data.clip_box(sysid)
        self.wrap = data.wrap_indices(sysid)
        ts = data.test_trajectories(sysid, change_id)
        self.ic = {"in": ts["ic_in"], "out": ts["ic_out"]}
        self.true = {"in": ts["traj_in"], "out": ts["traj_out"]}
        # ONE variance denominator, from both held-out sets pooled, so that
        # traj_nmse_in and traj_nmse_out are directly comparable. Normalizing each
        # set by its own variance made the wider test_out set look *better* than
        # test_in purely because its denominator was larger, which would invert
        # the C2 extrapolation reading.
        pooled = _var(np.concatenate([ts["traj_in"], ts["traj_out"]], axis=0))
        self.var = {"in": pooled, "out": pooled}
        self.times = ts["times"]
        ecfg = systems.systems_cfg()["evaluation"]
        self.n_short = max(
            1, int(round(float(ecfg["short_frac"]) * len(self.times)))
        )
        self.h = systems.h_step()
        self.n_steps = int(round(systems.horizon(sysid) / self.h))
        self.save_every = self.n_steps // len(self.times)
        self.names = systems.state_names(sysid)
        self.nonneg = systems.is_nonneg(sysid)
        self.conserved = [
            [self.names.index(x) for x in grp]
            for grp in (systems.spec(sysid).get("conserved") or [])
        ]
        self.k_s = systems.base_params(sysid).get("k_s")

    # ----------------------------------------------------------------- #

    def roll(self, rhs, which: str):
        traj, blown = systems.rk4_rollout(
            rhs,
            self.ic[which],
            self.h,
            self.n_steps,
            self.save_every,
            sysid=self.sysid,
            clip=self.clip,
        )
        return traj, blown

    def _traj_metrics(self, rhs) -> dict:
        out = {}
        for which in ("in", "out"):
            traj, blown = self.roll(rhs, which)
            t, v = self.true[which], self.var[which]
            k = self.n_short
            out[f"traj_nmse_{which}"] = _nmse(traj, t, v)
            out[f"traj_nmse_short_{which}"] = _nmse(traj[:, :k], t[:, :k], v)
            out[f"blowup_rate_{which}"] = float(np.mean(blown))
            out[f"neg_rate_{which}"] = (
                float(np.mean(np.any(traj < 0.0, axis=-1))) if self.nonneg else None
            )
            out[f"cons_drift_{which}"] = self._cons_drift(self.ic[which], traj)
        # `traj_nmse_short` / `traj_nmse_long` default to the test_out set;
        # in-box variants are stored alongside.
        out["traj_nmse_short"] = out["traj_nmse_short_out"]
        out["traj_nmse_long"] = out["traj_nmse_out"]
        out["neg_rate"] = out["neg_rate_out"]
        out["cons_drift"] = out["cons_drift_out"]
        out["blowup_rate"] = out["blowup_rate_out"]
        return out

    def _cons_drift(self, c0: np.ndarray, traj: np.ndarray):
        """max over t of |sum(group)(t) - sum(group)(0)|, averaged over test ICs,
        then averaged over conserved groups. When an undisclosed sink breaks mass conservation, `reference_metrics`
        reports the true drift alongside candidate drift."""
        if not self.conserved:
            return None
        vals = []
        for grp in self.conserved:
            s0 = c0[:, grp].sum(axis=1)
            st = traj[:, :, grp].sum(axis=2)
            vals.append(float(np.mean(np.max(np.abs(st - s0[:, None]), axis=1))))
        return float(np.mean(vals))

    def leak_preservation(self, rhs) -> float | None:
        """Preservation metric for systems with an undisclosed linear leak (k_s),
        returning None otherwise."""
        if self.k_s is None or self.change_id is None:
            return None
        S = self.true["out"].reshape(-1, len(self.names))
        ci = self.names.index("C")
        mech = systems.f_mechanism(self.sysid, S, self.params)
        resid = np.asarray(rhs(S), dtype=float)[:, ci] - mech[:, ci]
        target = -self.k_s * S[:, ci]
        var = float(np.var(target))
        return float(np.mean((resid - target) ** 2) / (var if var > 0 else 1.0))

    # ----------------------------------------------------------------- #

    def score(
        self,
        rhs,
        theta0: dict | None = None,
        theta1: dict | None = None,
        estimate: dict | None = None,
    ) -> dict:
        out = self._traj_metrics(rhs)
        out["leak_preservation"] = self.leak_preservation(rhs)
        if theta0 is not None and theta1 is not None:
            out.update(edit_metrics(theta0, theta1))
        else:
            out.update({"frac_changed": None, "edit_norm_rel": None})
        out.update(
            param_errors(self.sysid, self.change, estimate)
            if self.change is not None
            else {"param_rel_err": None, "param_rel_err_all": None,
                  "param_rel_err_by": None, "param_est": None,
                  "param_identified": None, "param_n_claimed": None}
        )
        return out

    def score_theta(self, theta: dict, theta0: dict | None = None, **kw) -> dict:
        rhs = lambda C: nets.predict(theta, C, self.arch)  # noqa: E731
        return self.score(rhs, theta0=theta0, theta1=theta, **kw)

    def score_mechanism(self, params: dict, **kw) -> dict:
        """B3: the fitted mechanism itself is the predictor."""
        rhs = lambda C: systems.f_mechanism(self.sysid, C, params)  # noqa: E731
        return self.score(rhs, estimate=params, **kw)

    def reference_metrics(self) -> dict:
        """Metrics of the simulator itself -- the attainable floor. `neg_rate` and
        `cons_drift` are not zero by construction (due to RK4 integration error or an active physical sink), so a candidate's values are only
        meaningful next to these."""
        out = {}
        for which in ("in", "out"):
            t = self.true[which]
            out[f"neg_rate_{which}_ref"] = (
                float(np.mean(np.any(t < 0.0, axis=-1))) if self.nonneg else None
            )
            out[f"cons_drift_{which}_ref"] = self._cons_drift(self.ic[which], t)
        out["cons_drift_ref"] = out["cons_drift_out_ref"]
        out["neg_rate_ref"] = out["neg_rate_out_ref"]
        return out
