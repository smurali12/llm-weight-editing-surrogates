"""Sparse mechanistic least-squares, grey-box, folded, and output-affine baselines.

`src/baselines.py` is not modified and `results/baselines.jsonl` is never
written here: every record goes to a NEW file, `results/baselines_ext.jsonl`
(configs/baselines_ext.yaml -> output). Fitting helpers that the existing
baselines use (`BatchedFit`, `_cv_folds`, the RK4 transition rollout, the
`system_id` multistart / bounds / max_nfev settings) are reused, not copied, so
the new methods are protocol-identical to the old ones wherever they overlap.

Methods (all see exactly the same n noisy transitions as every other method):

  B3_dense          the existing `fit_b3` dense fit of every stated parameter,
                    re-recorded with complete C4 fields (param_claimed,
                    param_identified) -- the old B3 rows predate those fields.
  B3_thr            dense B3, then a post-hoc relative threshold: a parameter
                    is claimed iff |ln(p/p0)| > ln(1 + thr); unclaimed ones
                    are reset to p0 and the result is rolled out (select=relX).
  B3_bic / B3_aic   subset selection over the 2^p subsets of the stated
                    parameters; parameters outside the subset are PINNED at
                    p0; each subset is fit exactly like `fit_b3`.
  B3_grey           grey-box residual: f(c) = f_theta0(c) + f_mech(c; p)
                    - f_mech(c; p0), p fit by least squares through the same
                    RK4 rollout. Keeps everything the surrogate learned
                    (e.g. an unmodeled residual) and shifts only the
                    stated mechanism.
  B3_grey_bic/_aic  the same with subset selection.
  B3_grey_fold,     the B3_grey / B3_grey_bic correction folded into the
  B3_grey_bic_fold  output layer as a drop-in theta1 of the same architecture,
                    scored with exactly the editor-checkpoint scorer
                    (`Evaluator.score_theta(theta1, theta0=theta0, estimate=p)`).
                    `fold_rel_resid` says how well the fold represents the
                    correction (exact up to surrogate error on rxn;
                    not representable when a parameter sits inside a
                    nonlinearity, e.g. Hill-2 K_M).
  B2_reg            last-layer fine-tune with an L2 anchor to (W_last0,
                    b_last0); fair (LOO-CV) / oracle selection as B1_reg.
  B2_affine(_r1/_r2) output calibration y = f_theta0(c) @ (I + D) + a, with D
                    full d x d (d^2 + d params) or rank 1 / 2, fit through the
                    rollout, ridge strength selected fair/oracle. This is the
                    non-LLM analogue of what the editor actually does (an exact
                    d x d remix of the output layer); exported folded.

Generic over the system interface (no system-specific code):
`systems.mechanism_params / base_params / f_mechanism / spec`, `data.change /
change_ids / measurements`, `metrics.Evaluator`, `train.load_base`.

    python3 -m src.baselines_ext --dry-run                      # list work, run nothing
    python3 -m src.baselines_ext --probe rxn dev0 0 8 0 --out /tmp/x.jsonl
    ./scripts/run_baselines.sh --ext --new-systems             # run extension baselines
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from . import baselines, data, metrics, nets, systems, train  # noqa: E402

REPO = systems.REPO
VERSION = "group1-v1"


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #

def ext_cfg() -> dict:
    return systems.load_yaml("baselines_ext.yaml")


def _abs(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(REPO, path)


def default_out() -> str:
    return _abs(ext_cfg()["output"])


#: existing methods that the new-systems mode runs through the UNCHANGED
#: `baselines.run_cell` (so mm / lv / rxn_struct get B0/B5 and the old
#: fine-tuners without touching results/baselines.jsonl).
LEGACY = ("B0", "B1", "B1_reg", "B2", "B2_lora", "B3", "B5")
LEGACY_FT = ("B1", "B1_reg", "B2", "B2_lora")


def required_selects(method: str) -> set[str]:
    """The `select` values a method must have recorded for its cell to count
    as done (resumability is per (cell, method))."""
    if method == "B3_thr":
        return {_thr_name(t) for t in ext_cfg()["thresholds"]}
    if method.startswith("B2_") or method in LEGACY_FT:
        return {"fair", "oracle"}
    return {"none"}


def known_methods() -> list[str]:
    cfg = ext_cfg()
    out = list(cfg["methods"])
    for mth in cfg["new_systems"].get("methods", []):
        if mth not in out:
            out.append(mth)
    return out


def _thr_name(t: float) -> str:
    return f"rel{float(t):g}"


# --------------------------------------------------------------------------- #
# C4 fields, generic and robust
# --------------------------------------------------------------------------- #

def c4_fields(sysid: str, change: dict, estimate: dict | None) -> dict:
    """`metrics.param_errors` plus the claimed set, for any system.

    When the change moves only parameters the stated mechanism does not name
    (rxn_struct's hidden pathway), `param_errors` cannot score it; the C4
    reading there is "identified iff nothing stated was claimed to change".
    """
    named = systems.mechanism_params(sysid)
    base = systems.base_params(sysid)
    claimed = []
    if estimate:
        for k in named:
            v = estimate.get(k)
            v = base[k] if v is None else float(v)
            if abs(v - base[k]) > 1e-6 * max(abs(base[k]), 1.0):
                claimed.append(k)
    moved = sorted(change["params"])
    if set(moved) <= set(named):
        out = metrics.param_errors(sysid, change, estimate)
    else:
        out = {"param_rel_err": None, "param_rel_err_all": None,
               "param_rel_err_by": None,
               "param_est": ({k: float(estimate.get(k, base[k])) for k in named}
                             if estimate else None),
               "param_identified": (not claimed) if estimate else None,
               "param_n_claimed": len(claimed) if estimate else None}
    out["param_claimed"] = sorted(claimed) if estimate else None
    return out


# --------------------------------------------------------------------------- #
# mechanism / grey-box parameter fits through the integrator
# --------------------------------------------------------------------------- #

def _bounds(sysid: str) -> tuple[float, float]:
    b = systems.spec(sysid).get("param_bounds") or \
        systems.training_cfg()["system_id"]["bounds"]
    return float(b["lo"]), float(b["hi"])


def mech_rhs(sysid: str, p: dict):
    return lambda C: systems.f_mechanism(sysid, C, p)


def grey_rhs(sysid: str, theta0: dict, arch: dict, p: dict, p0: dict | None = None):
    """f_theta0(c) + f_mech(c; p) - f_mech(c; p0). At p = p0 it IS theta0."""
    p0 = systems.base_params(sysid) if p0 is None else p0
    return lambda C: (nets.predict(theta0, C, arch)
                      + (systems.f_mechanism(sysid, C, p)
                         - systems.f_mechanism(sysid, C, p0)))


def _transition(rhs, sysid, Ct, dt, substeps):
    """Same RK4 transition rollout as baselines._mech_rollout, any rhs."""
    h = dt / substeps
    traj, _ = systems.rk4_rollout(rhs, Ct, h, substeps, substeps, sysid=sysid)
    return traj[:, 0, :]


def fit_subset(sysid: str, m: dict, names, model: str = "mech",
               theta0: dict | None = None, arch: dict | None = None) -> dict:
    """Least squares over `names` only; every other parameter pinned at its
    base value. Multistarts, bounds, max_nfev and sub-steps are exactly those
    of `baselines.fit_b3`, so `model='mech'` over all stated parameters
    reproduces `fit_b3` (checked by scripts/selfcheck_group1.py)."""
    t0 = time.time()
    row = _fit_subset(sysid, m, names, model, theta0, arch)
    row["seconds"] = time.time() - t0
    return row


def _fit_subset(sysid, m, names, model, theta0, arch) -> dict:
    cfg = systems.training_cfg()["system_id"]
    base = systems.base_params(sysid)
    substeps = int(systems.training_cfg()["finetune"]["fit_substeps"])
    Ct, Cn, dt = m["c_t"], m["c_next"], float(m["dt"])
    names = list(names)

    def make_rhs(p):
        if model == "mech":
            return mech_rhs(sysid, p)
        return grey_rhs(sysid, theta0, arch, p, base)

    def resid_p(p):
        r = (_transition(make_rhs(p), sysid, Ct, dt, substeps) - Cn).ravel()
        # Only ever replaces non-finite entries, so finite fits are untouched.
        return np.where(np.isfinite(r), r, 1e3)

    if not names:
        r = resid_p(dict(base))
        return {"p": dict(base), "rss": float(r @ r), "N": int(r.size),
                "subset": [], "converged": True}

    def resid(x):
        p = dict(base)
        p.update({k: v for k, v in zip(names, x)})
        return resid_p(p)

    lo, hi = _bounds(sysid)
    best = None
    for fac in cfg["multistart_factors"]:
        x0 = np.clip([base[k] * float(fac) for k in names], lo, hi)
        try:
            r = least_squares(resid, x0, bounds=(lo, hi),
                              max_nfev=int(cfg["max_nfev"]))
        except Exception:  # noqa: BLE001  (fit_b3 does the same)
            continue
        if best is None or r.cost < best.cost:
            best = r
    p = dict(base)
    if best is None:
        r = resid_p(p)
        return {"p": p, "rss": float(r @ r), "N": int(r.size),
                "subset": names, "converged": False}
    p.update({k: float(v) for k, v in zip(names, best.x)})
    return {"p": p, "rss": float(2.0 * best.cost), "N": int(best.fun.size),
            "subset": names, "converged": bool(best.success)}


def info_criterion(rss: float, N: int, k: int, kind: str) -> float:
    s2 = max(rss / max(N, 1), 1e-300)
    if kind == "bic":
        return N * math.log(s2) + k * math.log(N)
    if kind == "aic":
        return N * math.log(s2) + 2.0 * k
    raise ValueError(kind)


def subset_table(sysid: str, m: dict, model: str = "mech", theta0=None,
                 arch=None, max_k: int | None = None) -> list[dict]:
    """Fit every subset of the stated parameters (smallest first)."""
    names = systems.mechanism_params(sysid)
    max_k = len(names) if max_k is None else min(int(max_k), len(names))
    rows = []
    for k in range(0, max_k + 1):
        for sub in itertools.combinations(names, k):
            rows.append(fit_subset(sysid, m, sub, model, theta0, arch))
    return rows


def select_subset(rows: list[dict], kind: str) -> dict:
    """argmin of the criterion; ties go to the smaller (earlier) subset."""
    best, best_v = None, float("inf")
    for r in rows:
        v = info_criterion(r["rss"], r["N"], len(r["subset"]), kind)
        if v < best_v - 1e-12:
            best, best_v = r, v
    return dict(best, criterion=kind, criterion_value=best_v)


def threshold_estimate(sysid: str, p: dict, thr: float) -> dict:
    base = systems.base_params(sysid)
    out = dict(p)
    for k in systems.mechanism_params(sysid):
        if not abs(math.log(max(p[k], 1e-300) / base[k])) > math.log1p(thr):
            out[k] = base[k]
    return out


# --------------------------------------------------------------------------- #
# output-layer fold (grey-box correction -> drop-in checkpoint)
# --------------------------------------------------------------------------- #

def fold_states(sysid: str, theta0: dict, arch: dict, n_ic: int) -> np.ndarray:
    """States the SURROGATE visits from ICs of the theory's stated IC
    distribution. Uses theta0 only: no simulator, no measurements."""
    rng = np.random.default_rng(systems.stable_seed(sysid, "group1", "fold"))
    c0 = systems.sample_ic(sysid, n_ic, rng, which="full")
    h, T = systems.h_step(), systems.horizon(sysid)
    n_steps = int(round(T / h))
    n_saved = int(systems.systems_cfg()["evaluation"]["n_saved"])
    traj, blown = nets.rollout(theta0, c0, h, n_steps, arch,
                               save_every=max(1, n_steps // n_saved),
                               wrap=data.wrap_indices(sysid),
                               clip=data.clip_box(sysid))
    keep = ~blown
    S = np.concatenate([c0[keep][:, None, :], traj[keep]], axis=1)
    return S.reshape(-1, S.shape[-1])


def fold_affine(theta0: dict, arch: dict, T: np.ndarray, a: np.ndarray) -> dict:
    """theta1 whose physical output is y' = y @ T + a, y = theta0's output.

    yn = h W + b, y = yn*s + mu  =>  W' = (W*s) T / s,
    b' = ((b*s) T + mu T + a - mu) / s. Only the last layer changes.
    """
    th = nets.copy_theta(theta0)
    L = nets.n_layers(theta0)
    s = np.asarray(arch["output_std"], float)
    mu = np.asarray(arch["output_mean"], float)
    W, b = theta0[f"W{L-1}"], theta0[f"b{L-1}"]
    th[f"W{L-1}"] = ((W * s) @ T) / s
    th[f"b{L-1}"] = ((b * s) @ T + mu @ T + a - mu) / s
    return th


def fold_correction(theta0: dict, arch: dict, delta_fn, states: np.ndarray):
    """Least-squares (A, a) with delta_fn(c) ~= f_theta0(c) @ A + a on
    `states`; returns (theta1, diagnostics)."""
    Y = nets.predict(theta0, states, arch)
    D = np.asarray(delta_fn(states), float)
    X = np.hstack([Y, np.ones((Y.shape[0], 1))])
    coef, *_ = np.linalg.lstsq(X, D, rcond=None)
    d = Y.shape[1]
    A, a = coef[:d], coef[d]
    R = D - X @ coef
    dn = float(np.linalg.norm(D))
    rel = float(np.linalg.norm(R) / dn) if dn > 0 else 0.0
    theta1 = fold_affine(theta0, arch, np.eye(d) + A, a)
    return theta1, {"fold_rel_resid": rel,
                    "fold_max_abs_resid": float(np.max(np.abs(R))) if R.size else 0.0,
                    "fold_n_states": int(states.shape[0])}


# --------------------------------------------------------------------------- #
# batched fine-tuners: B2_reg and B2_affine (reuse baselines.BatchedFit)
# --------------------------------------------------------------------------- #

class AnchoredLastFit(baselines.BatchedFit):
    """B2_reg: output layer trainable, penalty lambda * mean over the
    TRAINABLE (last-layer) parameters of (theta - theta0)^2."""

    def __init__(self, theta0, arch, F, lrs, lams, dtype=torch.float64):
        super().__init__(theta0, arch, "last", F, lrs, lams, dtype=dtype)

    def losses(self, Ct, Cn, dt, substeps, regularize):
        th = self.theta()
        pred = self.rollout(th, Ct, dt, substeps)
        loss = ((pred - Cn) ** 2).mean(dim=(1, 2))
        if regularize:
            num = sum(((self.trainable[k] - self.base[k]) ** 2).sum(dim=(1, 2))
                      for k in self.trainable)
            den = sum(int(np.prod(self.base[k].shape[1:])) for k in self.trainable)
            loss = loss + self.lam.reshape(-1) * (num / den)
        return loss


class AffineOutFit(baselines.BatchedFit):
    """B2_affine: y' = y @ (I + D) + a on the physical output, D full or
    rank-r (D = U V, U ~ N(0, std), V = 0), folded differentiably into the
    last layer so the rollout, the CV and the exported checkpoint all use the
    exact same parameterisation."""

    def __init__(self, theta0, arch, F, lrs, lams, rank=None,
                 init_std=0.01, dtype=torch.float64):
        super().__init__(theta0, arch, "last", F, lrs, lams, dtype=dtype)
        self.kind = "affine"
        d = int(self.ostd.shape[0])
        self.d, self.rank = d, rank
        self.trainable = {}
        if rank is None:
            self.trainable["D"] = torch.zeros(F, d, d, dtype=dtype)
        else:
            g = torch.Generator().manual_seed(54321)
            self.trainable["U"] = torch.randn(F, d, int(rank), generator=g,
                                              dtype=dtype) * float(init_std)
            self.trainable["V"] = torch.zeros(F, int(rank), d, dtype=dtype)
        self.trainable["a"] = torch.zeros(F, 1, d, dtype=dtype)
        for v in self.trainable.values():
            v.requires_grad_(True)
        self.m = {k: torch.zeros_like(v) for k, v in self.trainable.items()}
        self.v = {k: torch.zeros_like(v) for k, v in self.trainable.items()}
        self.step_i = 0
        self._eye = torch.eye(d, dtype=dtype)

    def delta(self):
        if "D" in self.trainable:
            return self.trainable["D"]
        return self.trainable["U"] @ self.trainable["V"]

    def theta(self) -> dict:
        L = self.L
        out = {k: self.base[k].expand(self.F, *self.base[k].shape[1:])
               for k in self.keys}
        s, mu = self.ostd, self.omean.reshape(1, 1, -1)
        T = self._eye + self.delta()                       # (F, d, d)
        W, b = self.base[f"W{L-1}"], self.base[f"b{L-1}"]  # (1,h,d), (1,1,d)
        out[f"W{L-1}"] = ((W * s) @ T) / s
        out[f"b{L-1}"] = ((b * s) @ T + mu @ T + self.trainable["a"] - mu) / s
        return out

    def losses(self, Ct, Cn, dt, substeps, regularize):
        th = self.theta()
        pred = self.rollout(th, Ct, dt, substeps)
        loss = ((pred - Cn) ** 2).mean(dim=(1, 2))
        if regularize:
            pen = (self.delta() ** 2).mean(dim=(1, 2)) + \
                  ((self.trainable["a"] / self.ostd) ** 2).mean(dim=(1, 2))
            loss = loss + self.lam.reshape(-1) * pen
        return loss

    def numpy_affine(self):
        with torch.no_grad():
            T = (self._eye + self.delta()).numpy().copy()
            a = self.trainable["a"].squeeze(1).numpy().copy()
        return T, a


def _run_fit_ext(make_fit, Ct, Cn, train_idx, lrs, lams, dt, substeps,
                 steps_max, snapshots, val_idx, dtype):
    """`baselines._run_fit` with a pluggable fit class (that function hard-
    codes BatchedFit). Logic is line-for-line the same."""
    F = train_idx.shape[0]
    fit = make_fit(F, lrs, lams)
    tt = lambda a: torch.as_tensor(np.asarray(a, dtype=float), dtype=dtype)  # noqa: E731
    Ct_tr, Cn_tr = tt(Ct[train_idx]), tt(Cn[train_idx])
    if val_idx is not None:
        Ct_va, Cn_va = tt(Ct[val_idx]), tt(Cn[val_idx])
    regularize = bool(np.any(np.asarray(lams) > 0))
    want = set(int(s) for s in snapshots)
    val_hist, weights = {}, {}

    def record(step):
        if val_idx is None:
            weights[step] = fit.numpy_theta()
            if hasattr(fit, "numpy_affine"):
                weights[step]["__affine__"] = fit.numpy_affine()
        else:
            with torch.no_grad():
                pred = fit.rollout(fit.theta(), Ct_va, dt, substeps)
                val_hist[step] = ((pred - Cn_va) ** 2).mean(dim=(1, 2)).numpy().copy()

    if 0 in want:
        record(0)
    for _ in range(int(steps_max)):
        fit.adam_step(fit.losses(Ct_tr, Cn_tr, dt, substeps, regularize).sum())
        if fit.step_i in want:
            record(fit.step_i)
    return val_hist, weights


def finetune_candidates_ext(theta0, arch, make_fit, m, lrs, lams, seed_tag,
                            dtype=torch.float64):
    """`baselines.finetune_candidates` with a pluggable fit class: the same
    steps grid, sub-steps, CV folds (same seed rule) and full-data pass."""
    cfg = systems.training_cfg()["finetune"]
    steps_grid = tuple(int(s) for s in cfg["steps"])
    substeps = int(cfg["fit_substeps"])
    dt = float(m["dt"])
    Ct, Cn = m["c_t"], m["c_next"]
    n = Ct.shape[0]
    lrs, lams = np.asarray(lrs, float), np.asarray(lams, float)
    n_cfg = len(lrs)

    rng = np.random.default_rng(systems.stable_seed(*seed_tag, "cv"))
    folds, loo_exact = baselines._cv_folds(n, int(cfg["cv_max_folds"]), rng)
    K = len(folds)
    tr, va = [], []
    for f in folds:
        mask = np.ones(n, dtype=bool)
        mask[f] = False
        rest = np.flatnonzero(mask)
        for _ in range(n_cfg):
            tr.append(rest)
            va.append(f)
    val_hist, _ = _run_fit_ext(make_fit, Ct, Cn, np.array(tr),
                               np.tile(lrs, K), np.tile(lams, K), dt, substeps,
                               max(steps_grid), steps_grid, np.array(va), dtype)
    cv_table = {(ci, s): float(np.mean(val_hist[s].reshape(K, n_cfg)[:, ci]))
                for s in steps_grid for ci in range(n_cfg)}
    _, weights = _run_fit_ext(make_fit, Ct, Cn, np.tile(np.arange(n), (n_cfg, 1)),
                              lrs, lams, dt, substeps, max(steps_grid),
                              steps_grid, None, dtype)
    keys = nets.keys_in_order(theta0)
    cands, affine = {}, {}
    for s in steps_grid:
        for ci in range(n_cfg):
            cands[(ci, s)] = {k: weights[s][k][ci] for k in keys}
            if "__affine__" in weights[s]:
                T, a = weights[s]["__affine__"]
                affine[(ci, s)] = (T[ci], a[ci])
    return cands, cv_table, loo_exact, {"n_folds": K}, affine


# --------------------------------------------------------------------------- #
# one cell
# --------------------------------------------------------------------------- #

def _base_record(sysid, change_id, net, n, rep, method, select, fit_s):
    return {
        "method": method, "select": select,
        "system": sysid, "change_id": change_id,
        "change_kind": data.change_kind(sysid, change_id),
        "net": int(net), "n": int(n), "rep": int(rep),
        "status": "done", "fit_seconds": float(fit_s),
        "ext_version": VERSION,
        "fit_substeps": int(systems.training_cfg()["finetune"]["fit_substeps"]),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _metrics_record(sysid, change, mt, estimate):
    rec = {k: mt.get(k) for k in baselines.METRIC_KEYS}
    rec.update(c4_fields(sysid, change, estimate))
    return rec


def _save_ckpt(ckpt_dir, sysid, change_id, net, n, rep, method, select, theta):
    if not ckpt_dir:
        return None
    os.makedirs(ckpt_dir, exist_ok=True)
    name = f"{sysid}__{change_id}__net{net}__n{n}__r{rep}__{method}__{select}.npz"
    path = os.path.join(ckpt_dir, name)
    tmp = path[:-4] + "_tmp.npz"
    nets.save_npz(tmp, theta)
    os.replace(tmp, path)
    return os.path.relpath(path, REPO) if path.startswith(REPO) else path


def _subset_info(row):
    return {"selected_subset": list(row["subset"]),
            "criterion": row.get("criterion"),
            "criterion_value": row.get("criterion_value"),
            "fit_converged": row.get("converged")}


def run_cell_ext(sysid: str, change_id: str, net: int, n: int, rep: int,
                 methods=None, ckpt_dir: str | None = None,
                 dtype_name: str | None = None) -> list[dict]:
    """Every requested Group-1 method for one (system, change, net, n, rep)."""
    cfg = ext_cfg()
    methods = list(methods or cfg["methods"])
    ft = systems.training_cfg()["finetune"]
    dtype = getattr(torch, dtype_name or ft["dtype"])
    torch.set_num_threads(1)

    theta0, arch = train.load_base(sysid, net)
    ev = metrics.Evaluator(sysid, change_id)
    change = data.change(sysid, change_id)
    m = data.measurements(sysid, change_id, n, rep)
    ref = ev.reference_metrics()
    base = systems.base_params(sysid)
    max_k = cfg["subset_selection"].get("max_subset_size")
    out: list[dict] = []

    # -- existing methods, through the UNCHANGED baselines.run_cell ---------
    legacy = [x for x in methods if x in LEGACY]
    if legacy:
        for rec in baselines.run_cell(sysid, change_id, net, n, rep,
                                      methods=legacy, dtype_name=dtype_name):
            est = rec.get("param_est") if rec["method"] == "B3" else None
            rec.update(c4_fields(sysid, change, est))
            rec.update({"ext_version": VERSION,
                        "legacy_impl": "src.baselines.run_cell",
                        "fit_substeps": int(ft["fit_substeps"])})
            out.append(rec)

    def emit(method, select, fit_s, rhs=None, theta1=None, estimate=None,
             extra=None):
        if theta1 is not None:
            mt = ev.score_theta(theta1, theta0=theta0)
        else:
            mt = ev.score(rhs)
        rec = _base_record(sysid, change_id, net, n, rep, method, select, fit_s)
        rec.update(_metrics_record(sysid, change, mt, estimate))
        rec.update(ref)
        if extra:
            rec.update(extra)
        out.append(rec)

    # -- B3 family on the stated mechanism ---------------------------------
    if {"B3_dense", "B3_thr", "B3_bic", "B3_aic"} & set(methods):
        if {"B3_bic", "B3_aic"} & set(methods):
            rows = subset_table(sysid, m, "mech", max_k=max_k)
        else:
            rows = [fit_subset(sysid, m, systems.mechanism_params(sysid), "mech")]
        all_s = sum(r["seconds"] for r in rows)   # every 2^p subset fit
        dense = next(r for r in rows
                     if len(r["subset"]) == len(systems.mechanism_params(sysid)))
        if "B3_dense" in methods:
            emit("B3_dense", "none", dense["seconds"], rhs=mech_rhs(sysid, dense["p"]),
                 estimate=dense["p"], extra=_subset_info(dense))
        if "B3_thr" in methods:
            for t in cfg["thresholds"]:
                p = threshold_estimate(sysid, dense["p"], float(t))
                emit("B3_thr", _thr_name(t), dense["seconds"], rhs=mech_rhs(sysid, p),
                     estimate=p, extra={"threshold_rel": float(t)})
        for kind in ("bic", "aic"):
            name = f"B3_{kind}"
            if name in methods:
                sel = select_subset(rows, kind)
                emit(name, "none", all_s, rhs=mech_rhs(sysid, sel["p"]),
                     estimate=sel["p"],
                     extra={**_subset_info(sel), "n_subsets": len(rows)})

    # -- grey-box residual family ------------------------------------------
    grey_methods = {"B3_grey", "B3_grey_bic", "B3_grey_aic", "B3_grey_fold",
                    "B3_grey_bic_fold"}
    if grey_methods & set(methods):
        if {"B3_grey_bic", "B3_grey_aic", "B3_grey_bic_fold"} & set(methods):
            rows = subset_table(sysid, m, "grey", theta0, arch, max_k=max_k)
        else:
            rows = [fit_subset(sysid, m, systems.mechanism_params(sysid), "grey",
                               theta0, arch)]
        all_s = sum(r["seconds"] for r in rows)
        dense = next(r for r in rows
                     if len(r["subset"]) == len(systems.mechanism_params(sysid)))
        chosen = {"B3_grey": dense}
        cost = {"B3_grey": dense["seconds"]}
        for kind in ("bic", "aic"):
            if any(x.startswith(f"B3_grey_{kind}") for x in methods):
                chosen[f"B3_grey_{kind}"] = select_subset(rows, kind)
                cost[f"B3_grey_{kind}"] = all_s
        for name in ("B3_grey", "B3_grey_bic", "B3_grey_aic"):
            if name in methods:
                r = chosen[name]
                emit(name, "none", cost[name],
                     rhs=grey_rhs(sysid, theta0, arch, r["p"], base),
                     estimate=r["p"], extra=_subset_info(r))
        fold_names = [x for x in ("B3_grey_fold", "B3_grey_bic_fold") if x in methods]
        if fold_names:
            t1 = time.time()
            S = fold_states(sysid, theta0, arch, int(cfg["grey_fold"]["n_ic"]))
            fold_s = time.time() - t1
            for name in fold_names:
                r = chosen[name[:-len("_fold")]]
                p = r["p"]
                th1, diag = fold_correction(
                    theta0, arch,
                    lambda C, p=p: systems.f_mechanism(sysid, C, p)
                    - systems.f_mechanism(sysid, C, base), S)
                diag["fold_ok"] = bool(diag["fold_rel_resid"]
                                       <= float(cfg["grey_fold"]["ok_rel_resid"]))
                path = _save_ckpt(ckpt_dir, sysid, change_id, net, n, rep,
                                  name, "none", th1)
                rec_extra = {**_subset_info(r), **diag, "checkpoint": path}
                emit(name, "none", cost[name[:-len("_fold")]] + fold_s, theta1=th1,
                     estimate=p, extra=rec_extra)

    # -- batched fine-tuners -----------------------------------------------
    ft_specs = {}
    if "B2_reg" in methods:
        c = cfg["b2_reg"]
        combos = list(itertools.product(c["lrs"], c["lambdas"]))
        ft_specs["B2_reg"] = (
            [x[0] for x in combos], [x[1] for x in combos],
            lambda F, lrs, lams: AnchoredLastFit(theta0, arch, F, lrs, lams,
                                                 dtype=dtype))
    ca = cfg["b2_affine"]
    for name, rank in (ca.get("ranks") or {}).items():
        if name not in methods:
            continue
        combos = list(itertools.product(ca["lrs"], ca["lambdas"]))
        ft_specs[name] = (
            [x[0] for x in combos], [x[1] for x in combos],
            lambda F, lrs, lams, rank=rank: AffineOutFit(
                theta0, arch, F, lrs, lams, rank=rank,
                init_std=float(ca["lowrank_init_std"]), dtype=dtype))
    for name, (lrs, lams, make_fit) in ft_specs.items():
        t0 = time.time()
        cands, cv_table, loo_exact, finfo, affine = finetune_candidates_ext(
            theta0, arch, make_fit, m, lrs, lams,
            (sysid, change_id, net, n, rep, name), dtype=dtype)
        fit_s = time.time() - t0
        scored = {key: ev.score_theta(th, theta0=theta0) for key, th in cands.items()}
        fair_key = min(cv_table, key=cv_table.get)
        oracle_key = min(scored, key=lambda k: scored[k]["traj_nmse_out"])
        for select, key in (("fair", fair_key), ("oracle", oracle_key)):
            rec = _base_record(sysid, change_id, net, n, rep, name, select, fit_s)
            rec.update(_metrics_record(sysid, change, scored[key], None))
            rec.update(ref)
            rec.update({"sel_lr": float(lrs[key[0]]), "sel_steps": int(key[1]),
                        "sel_lambda": float(lams[key[0]]),
                        "cv_loss": cv_table[key], "cv_loo_exact": bool(loo_exact),
                        "cv_folds": finfo["n_folds"], "n_configs": len(lrs)})
            if key in affine:
                T, a = affine[key]
                rec["affine_T"] = np.asarray(T).tolist()
                rec["affine_a"] = np.asarray(a).tolist()
                rec["checkpoint"] = _save_ckpt(ckpt_dir, sysid, change_id, net,
                                               n, rep, name, select, cands[key])
            out.append(rec)
    return out


# --------------------------------------------------------------------------- #
# cells, resumability, driver
# --------------------------------------------------------------------------- #

def _model_system(sysid: str) -> str:
    fn = getattr(systems, "model_system", None)
    return fn(sysid) if fn else sysid


def has_models(sysid: str, net: int = 0) -> bool:
    try:
        train.load_base(sysid, net)
        return True
    except Exception:  # noqa: BLE001
        return False


def paired_cells(systems_filter=None) -> list[tuple]:
    """Exactly the (system, change_id, net, n, rep) cells already present in
    the configured sources, restricted to configured systems/splits/budgets."""
    pc = ext_cfg()["paired"]
    want_sys = set(systems_filter or pc["systems"])
    splits, budgets = set(pc["splits"]), set(int(b) for b in pc["budgets"])
    cells = set()
    for src in pc["sources"]:
        path = _abs(src)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("system") not in want_sys or int(r.get("n") or 0) not in budgets:
                    continue
                if "method" not in r and r.get("status") != "done":
                    continue   # editor attempts that never produced a result
                cid = r.get("change_id")
                try:
                    if data.change_kind(r["system"], cid) not in splits:
                        continue
                except KeyError:
                    continue
                cells.add((r["system"], cid, int(r["net"]), int(r["n"]),
                           int(r["rep"])))
    return sorted(cells)


def manifest_cells(paths) -> list[tuple]:
    """(system, change_id, net, n, rep) of every run_id with n > 0 in editor
    manifests, ignoring tier/variant/cohort -- the cells an editor condition
    used, so the baselines are paired with them exactly."""
    from .harness.make_sandbox import parse_run_id   # read-only use
    cells = set()
    for path in paths:
        with open(_abs(path)) as fh:
            for rid in fh.read().split():
                spec = parse_run_id(rid)
                if spec["n"]:
                    cells.add((spec["system"], spec["change_id"], int(spec["net"]),
                               int(spec["n"]), int(spec["rep"])))
    return sorted(cells)


def new_system_cells(systems_filter=None) -> list[tuple]:
    """Cells of the editor manifests listed in new_systems.manifests when they
    exist (exact pairing with @editor-tiers' Group 2/3 phases); otherwise the
    configured grid. Systems without a trained surrogate are skipped."""
    nc = ext_cfg()["new_systems"]
    want = list(systems_filter or nc["systems"])
    ok = []
    for sysid in want:
        try:
            systems.spec(sysid)
        except KeyError:
            print(f"  skip {sysid}: not defined in configs/systems.yaml yet", flush=True)
            continue
        if not has_models(sysid, 0):
            print(f"  skip {sysid}: no trained surrogate (models/"
                  f"{_model_system(sysid)}/net0); train it first", flush=True)
            continue
        ok.append(sysid)
    mans = [p for p in nc.get("manifests", []) if os.path.exists(_abs(p))]
    if mans:
        print(f"  new-system cells from manifests: {mans}", flush=True)
        return [c for c in manifest_cells(mans) if c[0] in ok]
    print("  no Group-2/3 manifest found; using the configured grid", flush=True)
    out = []
    for sysid in ok:
        nn = systems.n_nets(_model_system(sysid))
        net_list = range(nn) if nc["nets"] == "all" else nc["nets"]
        for split in nc["splits"]:
            for cid in data.change_ids(sysid, split):
                for net in net_list:
                    for n in nc["budgets"]:
                        for rep in nc["reps"]:
                            out.append((sysid, cid, int(net), int(n), int(rep)))
    return out


def editor_cells() -> set[tuple]:
    """Cells with a `done` editor record in the configured editor sources."""
    pc = ext_cfg()["paired"]
    out = set()
    for src in pc.get("editor_sources", []):
        path = _abs(src)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("status") == "done" and r.get("n"):
                    out.add((r["system"], r["change_id"], int(r["net"]),
                             int(r["n"]), int(r["rep"])))
    return out


def done_methods(path: str) -> dict[str, set]:
    seen: dict[str, set] = {}
    sel: dict[tuple, set] = {}
    if not os.path.exists(path):
        return seen
    with open(path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") != "done":
                continue
            k = baselines.cell_key((r["system"], r["change_id"], r["net"], r["n"], r["rep"]))
            sel.setdefault((k, r["method"]), set()).add(r.get("select", "none"))
    for (k, method), s in sel.items():
        if required_selects(method) <= s:
            seen.setdefault(k, set()).add(method)
    return seen


def _worker(job):
    c, methods, ckpt_dir = job
    try:
        return c, run_cell_ext(*c, methods=methods, ckpt_dir=ckpt_dir), None
    except Exception as exc:  # noqa: BLE001
        import traceback
        return c, [], traceback.format_exc(limit=4) or str(exc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="paired cells from config")
    ap.add_argument("--new-systems", action="store_true",
                    help="the new-systems cells (Group-2/3 manifests, else grid)")
    ap.add_argument("--paired-manifests", nargs="+", default=None,
                    help="restrict to the cells of these editor manifests")
    ap.add_argument("--systems", default=None, help="comma-separated filter")
    ap.add_argument("--methods", default=None, help="comma-separated subset")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--net", type=int, default=None)
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--out", default=None, help="output jsonl (default: config; "
                    "a fresh temp dir for --probe)")
    ap.add_argument("--ckpt-dir", default=None,
                    help="folded checkpoints (default: config, or the --probe temp "
                    "dir; 'none' disables)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="list work, run nothing")
    ap.add_argument("--finetune-scope", choices=("editor_paired", "all"), default=None,
                    help="override paired.finetune_scope for the B2_* methods")
    ap.add_argument("--probe", nargs=5, metavar=("SYS", "CHANGE", "NET", "N", "REP"),
                    help="run one cell and print a summary; never writes into results/")
    a = ap.parse_args()

    cfg = ext_cfg()
    if a.probe:
        # A probe is a smoke test: like `src.baselines --probe` it must never
        # touch results/, so both outputs default to a fresh temp dir.
        import tempfile
        tmp = tempfile.mkdtemp(prefix="g1_probe_")
        out_path = a.out or os.path.join(tmp, "probe.jsonl")
        ckpt_dir = None if (a.ckpt_dir or "").lower() == "none" else \
            (a.ckpt_dir or os.path.join(tmp, "ckpt"))
        results_dir = os.path.join(REPO, "results") + os.sep
        if os.path.abspath(out_path).startswith(results_dir) or \
                (ckpt_dir and os.path.abspath(ckpt_dir).startswith(results_dir)):
            raise SystemExit("--probe may not write into results/")
    else:
        out_path = a.out or default_out()
        ckpt_dir = None if (a.ckpt_dir or "").lower() == "none" else \
            _abs(a.ckpt_dir or cfg["checkpoint_dir"])
    default = cfg["new_systems"]["methods"] if a.new_systems else cfg["methods"]
    want = a.methods.split(",") if a.methods else list(default)
    unknown = set(want) - set(known_methods())
    if unknown:
        raise SystemExit(f"unknown methods {sorted(unknown)}")
    print(f"settings: fit_substeps={systems.training_cfg()['finetune']['fit_substeps']} "
          f"overrides={systems.finetune_overrides()} out={out_path}", flush=True)

    if a.probe:
        s, cid, net, n, rep = a.probe
        t0 = time.time()
        recs = run_cell_ext(s, cid, int(net), int(n), int(rep), methods=want,
                            ckpt_dir=ckpt_dir)
        baselines.append_atomic(recs, out_path)
        print(f"cell took {time.time()-t0:.1f}s, {len(recs)} records -> {out_path}")
        for r in recs:
            print(f"  {r['method']:17s} {r['select']:8s} out={r['traj_nmse_out']:.3e} "
                  f"in={r['traj_nmse_in']:.3e} identified={r.get('param_identified')} "
                  f"claimed={r.get('param_claimed')} fit={r['fit_seconds']:.1f}s")
        return

    sys_filter = a.systems.split(",") if a.systems else None
    if a.paired_manifests:
        todo = manifest_cells(a.paired_manifests)
        if sys_filter:
            todo = [c for c in todo if c[0] in sys_filter]
    elif a.new_systems:
        todo = new_system_cells(sys_filter)
    else:
        todo = paired_cells(sys_filter)
    for idx, val in ((3, a.n), (2, a.net), (4, a.rep)):
        if val is not None:
            todo = [c for c in todo if c[idx] == val]
    have = done_methods(out_path)
    scope = a.finetune_scope or cfg["paired"].get("finetune_scope", "editor_paired")
    ed_cells = editor_cells() if (scope == "editor_paired" and not a.new_systems
                                  and not a.paired_manifests) else None
    jobs = []
    for c in todo:
        missing = [mm for mm in want if mm not in have.get(baselines.cell_key(c), set())]
        if ed_cells is not None and c not in ed_cells:
            missing = [mm for mm in missing if not mm.startswith("B2_")]
        if missing:
            jobs.append((c, missing, ckpt_dir))
    print(f"{len(todo)} cells, {len(jobs)} with missing methods "
          f"({len(todo) - len(jobs)} complete; B2_* scope={scope}) -> {out_path}",
          flush=True)
    if a.dry_run:
        from collections import Counter
        by = Counter((c[0], c[3]) for c, _, _ in jobs)
        ft = Counter((c[0], c[3]) for c, ms, _ in jobs if any(x.startswith("B2_") for x in ms))
        for k in sorted(by):
            print(f"  {k[0]:10s} n={k[1]:3d}: {by[k]} cells ({ft.get(k, 0)} with B2_* fine-tuners)")
        return
    if not (a.all or a.new_systems or a.paired_manifests):
        raise SystemExit("pass --all, --new-systems, --paired-manifests, --probe or --dry-run")
    if not jobs:
        return
    jobs.sort(key=lambda j: (j[0][3], j[0][0], j[0][1], j[0][2], j[0][4]))
    t0, n_done, failures = time.time(), 0, []
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for c, recs, err in pool.imap_unordered(_worker, jobs, chunksize=1):
            n_done += 1
            if err:
                failures.append((c, err))
                print(f"FAIL {baselines.cell_key(c)}: {err.splitlines()[-1]}", flush=True)
                continue
            baselines.append_atomic(recs, out_path)
            el = time.time() - t0
            print(f"[{n_done}/{len(jobs)}] {baselines.cell_key(c)} {el:.0f}s elapsed, "
                  f"eta {el/n_done*(len(jobs)-n_done)/60:.0f}min", flush=True)
    print(f"done, {len(failures)} failures")
    for c, err in failures:
        print(baselines.cell_key(c), err)


if __name__ == "__main__":
    main()
