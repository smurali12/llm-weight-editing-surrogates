"""Baselines B0, B1, B1_reg, B2, B2_lora, B3, and B5.

Every fine-tuning baseline fits measured transitions *through the integrator*:

    loss(theta) = mean_i || rollout(theta, c_t^i, dt) - c_next^i ||^2

with RK4 over `fit_substeps` sub-steps, differentiated in torch. This is the
honest competitor: like the editor, it only ever sees (c_t, dt, c_next) triples,
never a derivative label.

Hyperparameter selection follows §5.5: `*_fair` is chosen by leave-one-
transition-out cross-validation on the n measurements, `*_oracle` by test error
and is labelled an upper bound wherever it appears.

Two efficiency tricks, both exact:

  * One 2000-step run is snapshotted at 20/100/500/2000, so the four `steps`
    values of the grid cost one run instead of four.
  * All CV folds and all hyperparameter configurations are trained *simultaneously*
    as a batched model: parameters carry a leading dimension F = folds x configs
    and Adam is elementwise, so the batched run is numerically identical to F
    separate runs but pays torch's per-op overhead once. The same full-data run
    supplies both the `fair` and the `oracle` candidate, so no refit is needed.

    python3 -m src.baselines --all
    python3 -m src.baselines --system rxn --change dev0 --net 0 --n 8 --probe
"""

from __future__ import annotations

import os

# Pin every BLAS/OpenMP backend to one thread BEFORE numpy or torch is imported,
# and before any worker is spawned (spawned children inherit this environment).
# The sweep gets its parallelism from the process pool; letting each worker open
# its own BLAS thread pool oversubscribes the machine ~9x and OpenBLAS *spins*
# while waiting, so every core reads as busy while almost nothing progresses.
# torch.set_num_threads(1) does not cover numpy's BLAS, which does the rollouts.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from . import data, metrics, nets, systems, train

RESULTS = os.path.join(systems.REPO, "results")
BASELINES_PATH = os.path.join(RESULTS, "baselines.jsonl")

METRIC_KEYS = [
    "traj_nmse_in", "traj_nmse_out", "traj_nmse_short", "traj_nmse_long",
    "traj_nmse_short_in", "traj_nmse_short_out",
    "neg_rate", "neg_rate_in", "neg_rate_out",
    "cons_drift", "cons_drift_in", "cons_drift_out",
    "blowup_rate", "blowup_rate_in", "blowup_rate_out",
    "param_rel_err", "param_rel_err_all", "param_rel_err_by", "param_est",
    "param_identified", "param_n_claimed",
    "frac_changed", "edit_norm_rel", "leak_preservation",
]


# --------------------------------------------------------------------------- #
# batched, differentiable-through-the-integrator fine-tuner
# --------------------------------------------------------------------------- #

class BatchedFit:
    """F independent fine-tunes of one starting network, run as one batched model.

    `kind` selects the baseline family:
      full   every weight and bias trainable                    (B1, B1_reg)
      last   only the output layer's W and b                    (B2)
      lora   rank-r adapters W_i + A_i @ B_i, biases frozen     (B2_lora)
    """

    def __init__(self, theta0: dict, arch: dict, kind: str, F: int,
                 lrs: np.ndarray, lams: np.ndarray, dtype=torch.float64):
        self.kind, self.F, self.dtype = kind, F, dtype
        self.keys = nets.keys_in_order(theta0)
        self.L = nets.n_layers(theta0)
        self.arch = arch
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=float), dtype=dtype)  # noqa: E731
        # frozen originals, broadcast over F
        self.base = {
            k: t(theta0[k])[None] if k.startswith("W") else t(theta0[k])[None, None]
            for k in self.keys
        }
        self.lo = t(arch["input_lo"])
        self.hi = t(arch["input_hi"])
        self.omean = t(arch["output_mean"])
        self.ostd = t(arch["output_std"])
        self.lr = t(lrs).reshape(F, 1, 1)
        self.lam = t(lams).reshape(F, 1, 1)

        cfg = systems.training_cfg()["finetune"]
        self.trainable: dict[str, torch.Tensor] = {}
        if kind == "full":
            for k in self.keys:
                self.trainable[k] = self.base[k].expand(F, *self.base[k].shape[1:]).clone()
        elif kind == "last":
            for k in (f"W{self.L-1}", f"b{self.L-1}"):
                self.trainable[k] = self.base[k].expand(F, *self.base[k].shape[1:]).clone()
        elif kind == "lora":
            r = int(cfg["lora_rank"])
            g = torch.Generator().manual_seed(12345)
            for i in range(self.L):
                din, dout = self.base[f"W{i}"].shape[1:]
                self.trainable[f"A{i}"] = (
                    torch.randn(F, din, r, generator=g, dtype=dtype)
                    * float(cfg["lora_init_std"])
                )
                self.trainable[f"B{i}"] = torch.zeros(F, r, dout, dtype=dtype)
        else:
            raise ValueError(kind)
        for v in self.trainable.values():
            v.requires_grad_(True)
        self.m = {k: torch.zeros_like(v) for k, v in self.trainable.items()}
        self.v = {k: torch.zeros_like(v) for k, v in self.trainable.items()}
        self.step_i = 0

    # -- parameter assembly ------------------------------------------------ #

    def theta(self) -> dict:
        if self.kind == "full":
            return dict(self.trainable)
        if self.kind == "last":
            out = {k: self.base[k].expand(self.F, *self.base[k].shape[1:])
                   for k in self.keys}
            out.update(self.trainable)
            return out
        out = {}
        for i in range(self.L):
            out[f"W{i}"] = self.base[f"W{i}"] + (
                self.trainable[f"A{i}"] @ self.trainable[f"B{i}"]
            )
            out[f"b{i}"] = self.base[f"b{i}"].expand(
                self.F, *self.base[f"b{i}"].shape[1:]
            )
        return out

    # -- forward / rollout ------------------------------------------------- #

    def rhs(self, th: dict, C: torch.Tensor) -> torch.Tensor:
        """Raw state (F, m, d) -> raw derivative (F, m, d)."""
        h = 2.0 * (C - self.lo) / (self.hi - self.lo) - 1.0
        for i in range(self.L):
            h = h @ th[f"W{i}"] + th[f"b{i}"]
            if i < self.L - 1:
                h = torch.tanh(h)
        return h * self.ostd + self.omean

    def rollout(self, th: dict, c0: torch.Tensor, dt: float, substeps: int):
        h = dt / substeps
        c = c0
        for _ in range(substeps):
            k1 = self.rhs(th, c)
            k2 = self.rhs(th, c + 0.5 * h * k1)
            k3 = self.rhs(th, c + 0.5 * h * k2)
            k4 = self.rhs(th, c + h * k3)
            c = c + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return c

    def losses(self, Ct: torch.Tensor, Cn: torch.Tensor, dt: float, substeps: int,
               regularize: bool):
        """Per-batch-element loss, shape (F,)."""
        th = self.theta()
        pred = self.rollout(th, Ct, dt, substeps)
        loss = ((pred - Cn) ** 2).mean(dim=(1, 2))
        if regularize:
            num = sum(
                ((th[k] - self.base[k]) ** 2).sum(dim=(1, 2)) for k in self.keys
            )
            denom = sum(int(np.prod(self.base[k].shape[1:])) for k in self.keys)
            loss = loss + self.lam.reshape(-1) * (num / denom)
        return loss

    # -- optimisation ------------------------------------------------------ #

    def adam_step(self, loss_sum: torch.Tensor, b1=0.9, b2=0.999, eps=1e-8):
        for v in self.trainable.values():
            if v.grad is not None:
                v.grad = None
        loss_sum.backward()
        self.step_i += 1
        t = self.step_i
        with torch.no_grad():
            for k, p in self.trainable.items():
                g = p.grad
                self.m[k].mul_(b1).add_(g, alpha=1 - b1)
                self.v[k].mul_(b2).addcmul_(g, g, value=1 - b2)
                mh = self.m[k] / (1 - b1**t)
                vh = self.v[k] / (1 - b2**t)
                p.sub_(self.lr * mh / (vh.sqrt() + eps))

    def numpy_theta(self) -> dict:
        """Leading dim F; biases squeezed back to (F, dout) so that indexing one
        element yields exactly the shapes src/nets.py expects."""
        with torch.no_grad():
            th = self.theta()
            return {
                k: (th[k] if k.startswith("W") else th[k].squeeze(1))
                .detach().numpy().copy()
                for k in self.keys
            }


def _run_fit(
    theta0: dict, arch: dict, kind: str, Ct: np.ndarray, Cn: np.ndarray,
    train_idx: np.ndarray, lrs: np.ndarray, lams: np.ndarray,
    dt: float, substeps: int, steps_max: int, snapshots: tuple[int, ...],
    val_idx: np.ndarray | None, dtype,
):
    """One batched fine-tune.

    `train_idx` is (F, m); `val_idx` is (F, g) or None. Returns
    (held_out_losses, weight_snapshots): the first is {step: (F,) array} when
    `val_idx` is given, the second is {step: numpy theta with leading F} when it
    is not. The CV pass needs only held-out losses, so it never materialises
    weights; the full-data pass needs weights, and F is small there.
    """
    F = train_idx.shape[0]
    fit = BatchedFit(theta0, arch, kind, F, lrs, lams, dtype=dtype)
    tt = lambda a: torch.as_tensor(np.asarray(a, dtype=float), dtype=dtype)  # noqa: E731
    Ct_tr, Cn_tr = tt(Ct[train_idx]), tt(Cn[train_idx])
    if val_idx is not None:
        Ct_va, Cn_va = tt(Ct[val_idx]), tt(Cn[val_idx])
    regularize = bool(np.any(lams > 0))
    want = set(int(s) for s in snapshots)
    val_hist, weights = {}, {}

    def record(step):
        if val_idx is None:
            weights[step] = fit.numpy_theta()
        else:
            with torch.no_grad():
                th = fit.theta()
                pred = fit.rollout(th, Ct_va, dt, substeps)
                val_hist[step] = ((pred - Cn_va) ** 2).mean(dim=(1, 2)).numpy().copy()

    if 0 in want:
        record(0)
    for _ in range(int(steps_max)):
        fit.adam_step(fit.losses(Ct_tr, Cn_tr, dt, substeps, regularize).sum())
        if fit.step_i in want:
            record(fit.step_i)
    return val_hist, weights


def _cv_folds(n: int, max_folds: int, rng: np.random.Generator):
    """Leave-one-transition-out when n <= max_folds (§5.5), otherwise an
    equal-size random partition into the largest divisor of n that fits. Any
    K < n is a compute deviation and is reported."""
    if n <= max_folds:
        return [np.array([i]) for i in range(n)], True
    K = max(k for k in range(2, max_folds + 1) if n % k == 0)
    perm = rng.permutation(n)
    return list(perm.reshape(K, n // K)), False


def finetune_candidates(
    theta0: dict, arch: dict, kind: str, m: dict, lrs, lams, cv_max_folds: int,
    seed_tag, dtype=torch.float64,
):
    """Returns (candidates, cv_table, loo_exact).

    `candidates[(ci, step)]` is a theta fitted on all n measurements with config
    `ci` for `step` Adam steps. `cv_table[(ci, step)]` is its leave-one-out CV
    loss. The `fair` variant picks the argmin of `cv_table`; the `oracle` variant
    picks the argmin of test error over the same candidates.
    """
    cfg = systems.training_cfg()["finetune"]
    steps_grid = tuple(int(s) for s in cfg["steps"])
    substeps = int(cfg["fit_substeps"])
    dt = float(m["dt"])
    Ct, Cn = m["c_t"], m["c_next"]
    n = Ct.shape[0]
    n_cfg = len(lrs)

    # --- CV pass: all folds x all configs at once
    rng = np.random.default_rng(systems.stable_seed(*seed_tag, "cv"))
    folds, loo_exact = _cv_folds(n, cv_max_folds, rng)
    K, g = len(folds), len(folds[0])
    tr, va = [], []
    for f in folds:
        mask = np.ones(n, dtype=bool)
        mask[f] = False
        rest = np.flatnonzero(mask)
        for _ in range(n_cfg):
            tr.append(rest)
            va.append(f)
    val_hist, _ = _run_fit(
        theta0, arch, kind, Ct, Cn, np.array(tr),
        np.tile(lrs, K), np.tile(lams, K),
        dt, substeps, max(steps_grid), steps_grid, np.array(va), dtype,
    )
    cv_table = {
        (ci, s): float(np.mean(val_hist[s].reshape(K, n_cfg)[:, ci]))
        for s in steps_grid
        for ci in range(n_cfg)
    }

    # --- full-data pass: supplies both the fair and the oracle candidate
    _, weights = _run_fit(
        theta0, arch, kind, Ct, Cn, np.tile(np.arange(n), (n_cfg, 1)),
        np.asarray(lrs), np.asarray(lams),
        dt, substeps, max(steps_grid), steps_grid, None, dtype,
    )
    cands = {
        (ci, s): {k: weights[s][k][ci] for k in nets.keys_in_order(theta0)}
        for s in steps_grid
        for ci in range(n_cfg)
    }
    return cands, cv_table, loo_exact, {"n_folds": K, "fold_size": g}


# --------------------------------------------------------------------------- #
# B3 -- fit the mechanism's parameters through the integrator
# --------------------------------------------------------------------------- #

def _mech_rollout(sysid: str, p: dict, c0: np.ndarray, dt: float, substeps: int):
    h = dt / substeps
    traj, _ = systems.rk4_rollout(
        lambda C: systems.f_mechanism(sysid, C, p), c0, h, substeps, substeps,
        sysid=sysid,
    )
    return traj[:, 0, :]


def fit_b3(sysid: str, m: dict, known: dict | None = None) -> dict:
    """`scipy.optimize.least_squares` on the mechanism's parameters, residuals
    taken through the integrator. `known` pins parameters whose values the tier
    hands over (T1: B3 becomes the mechanistic ceiling)."""
    cfg = systems.training_cfg()["system_id"]
    names = [k for k in systems.mechanism_params(sysid) if not (known or {}).get(k)]
    base = systems.base_params(sysid)
    fixed = dict(base)
    fixed.update(known or {})
    substeps = int(systems.training_cfg()["finetune"]["fit_substeps"])
    Ct, Cn, dt = m["c_t"], m["c_next"], float(m["dt"])
    if not names:
        return dict(fixed)

    def resid(x):
        p = dict(fixed)
        p.update({k: v for k, v in zip(names, x)})
        return (_mech_rollout(sysid, p, Ct, dt, substeps) - Cn).ravel()

    lo, hi = float(cfg["bounds"]["lo"]), float(cfg["bounds"]["hi"])
    best = None
    for fac in cfg["multistart_factors"]:
        x0 = np.clip([base[k] * float(fac) for k in names], lo, hi)
        try:
            r = least_squares(
                resid, x0, bounds=(lo, hi), max_nfev=int(cfg["max_nfev"])
            )
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    p = dict(fixed)
    if best is not None:
        p.update({k: float(v) for k, v in zip(names, best.x)})
    return p


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

def _record(sysid, change_id, net, n, rep, method, select, mt, fit_s, extra=None):
    rec = {
        "method": method, "select": select,
        "system": sysid, "change_id": change_id,
        "change_kind": data.change_kind(sysid, change_id),
        "net": int(net), "n": int(n), "rep": int(rep),
        "status": "done", "fit_seconds": float(fit_s),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    rec.update({k: mt.get(k) for k in METRIC_KEYS})
    if extra:
        rec.update(extra)
    return rec


def run_cell(sysid: str, change_id: str, net: int, n: int, rep: int,
             methods=None, dtype_name=None) -> list[dict]:
    """All baselines for one (system, change, net, n, rep) cell."""
    cfg = systems.training_cfg()["finetune"]
    methods = set(methods or systems.grid_cfg()["baselines"]["methods"])
    dtype = getattr(torch, dtype_name or cfg["dtype"])
    torch.set_num_threads(1)

    theta0, arch = train.load_base(sysid, net)
    ev = metrics.Evaluator(sysid, change_id)
    m = data.measurements(sysid, change_id, n, rep)
    out: list[dict] = []
    ref = ev.reference_metrics()

    if "B0" in methods:
        t0 = time.time()
        mt = ev.score_theta(theta0, theta0=theta0)
        out.append(_record(sysid, change_id, net, n, rep, "B0", "none", mt,
                           time.time() - t0, extra=ref))

    families = {
        "B1": ("full", cfg["lrs"], [0.0] * len(cfg["lrs"])),
        "B2": ("last", cfg["lrs"], [0.0] * len(cfg["lrs"])),
        "B2_lora": ("lora", cfg["lrs"], [0.0] * len(cfg["lrs"])),
    }
    if "B1_reg" in methods:
        combos = list(itertools.product(cfg["lrs"], cfg["reg_lambdas"]))
        families["B1_reg"] = (
            "full", [c[0] for c in combos], [c[1] for c in combos]
        )
    for name, (kind, lrs, lams) in families.items():
        if name not in methods:
            continue
        t0 = time.time()
        cands, cv_table, loo_exact, finfo = finetune_candidates(
            theta0, arch, kind, m, np.asarray(lrs, dtype=float),
            np.asarray(lams, dtype=float), int(cfg["cv_max_folds"]),
            (sysid, change_id, net, n, rep, name), dtype=dtype,
        )
        fit_s = time.time() - t0
        scored = {key: ev.score_theta(th, theta0=theta0) for key, th in cands.items()}
        fair_key = min(cv_table, key=cv_table.get)
        oracle_key = min(scored, key=lambda k: scored[k]["traj_nmse_out"])
        for select, key in (("fair", fair_key), ("oracle", oracle_key)):
            cf = {"sel_lr": float(lrs[key[0]]), "sel_steps": int(key[1]),
                  "sel_lambda": float(lams[key[0]]),
                  "cv_loss": cv_table[key], "cv_loo_exact": bool(loo_exact),
                  "cv_folds": finfo["n_folds"], "n_configs": len(lrs)}
            out.append(_record(sysid, change_id, net, n, rep, name, select,
                               scored[key], fit_s, extra={**ref, **cf}))

    if "B3" in methods:
        t0 = time.time()
        p = fit_b3(sysid, m)
        mt = ev.score_mechanism(p)
        out.append(_record(sysid, change_id, net, n, rep, "B3", "none", mt,
                           time.time() - t0, extra=ref))

    if "B5" in methods:
        t0 = time.time()
        log = train.retrain_b5(sysid, change_id, net)
        mt = ev.score_theta(log["theta"], theta0=theta0)
        out.append(_record(sysid, change_id, net, n, rep, "B5", "none", mt,
                           time.time() - t0,
                           extra={**ref, "b5_val_nmse": log["val_nmse"]}))
    return out


def cells(systems_list=None) -> list[tuple]:
    """The Phase 1 baseline grid (configs/grid.yaml -> baselines)."""
    g = systems.grid_cfg()["baselines"]
    budgets = systems.grid_cfg()["budgets"]
    out = []
    for sysid in systems_list or g["systems"]:
        for split in ("dev", "test"):
            for cid in data.change_ids(sysid, split):
                for net in range(systems.n_nets(sysid)):
                    for n in budgets:
                        for rep in g["full_grid_reps"]:
                            out.append((sysid, cid, net, n, rep))
                ex = g["extra_reps"]
                for net in ex["nets"]:
                    for n in ex["budgets"]:
                        for rep in ex["reps"]:
                            out.append((sysid, cid, net, n, rep))
    return out


def cell_key(c) -> str:
    return "|".join(str(x) for x in c)


def done_methods(path: str = BASELINES_PATH) -> dict[str, set]:
    """cell_key -> set of methods already recorded. Resumability is per (cell,
    method) so an interrupted or partial sweep -- e.g. the cheap baselines first,
    the expensive fine-tuners later -- never recomputes finished work (rule 4)."""
    seen: dict[str, set] = {}
    selections = {}
    if not os.path.exists(path):
        return seen
    with open(path) as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = cell_key((r["system"], r["change_id"], r["net"], r["n"], r["rep"]))
            method = r['method']
            selections.setdefault((k, method), set()).add(r.get('select', 'none'))
    for (key, method), choices in selections.items():
        required = {'fair', 'oracle'} if method in ('B1', 'B1_reg', 'B2', 'B2_lora') else {'none'}
        if required <= choices:
            seen.setdefault(key, set()).add(method)
    return seen


def append_atomic(records: list[dict], path: str = BASELINES_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    blob = "".join(json.dumps(r) + "\n" for r in records)
    with open(path, "a") as fh:
        fh.write(blob)
        fh.flush()
        os.fsync(fh.fileno())


def _worker(job):
    c, methods = job
    try:
        return c, run_cell(*c, methods=methods), None
    except Exception as exc:  # noqa: BLE001
        import traceback
        return c, [], traceback.format_exc(limit=4) or str(exc)


def pretrain_b5(systems_list=None) -> None:
    """B5 is one training per (system, change, net), shared by every budget and
    rep. Doing it up front keeps parallel workers from racing to train the same
    checkpoint five times over."""
    g = systems.grid_cfg()["baselines"]
    jobs = [
        (s, cid, net)
        for s in (systems_list or g["systems"])
        for split in ("dev", "test")
        for cid in data.change_ids(s, split)
        for net in range(systems.n_nets(s))
    ]
    torch.set_num_threads(4)
    t0 = time.time()
    for i, (s, cid, net) in enumerate(jobs, 1):
        log = train.retrain_b5(s, cid, net)
        if i % 10 == 0 or i == len(jobs):
            print(f"  B5 [{i}/{len(jobs)}] {s}/{cid}/net{net} "
                  f"roll_out={log['rollout_nmse_out']:.2e} "
                  f"{time.time()-t0:.0f}s elapsed", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--system", default=None)
    ap.add_argument("--change", default=None)
    ap.add_argument("--net", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--methods", default=None, help="comma-separated subset")
    ap.add_argument("--max-n", type=int, default=None,
                    help="only cells with n <= this budget")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-pretrain", action="store_true")
    ap.add_argument("--paired-manifests", nargs='+',
                    help="restrict to the exact measurement cells in these editor manifests")
    ap.add_argument("--probe", action="store_true",
                    help="time one cell and print, writing nothing")
    a = ap.parse_args()

    if a.probe:
        torch.set_num_threads(1)
        ms = a.methods.split(",") if a.methods else None
        t0 = time.time()
        recs = run_cell(a.system, a.change, a.net or 0, a.n, a.rep, methods=ms)
        print(f"cell took {time.time()-t0:.1f}s, {len(recs)} records")
        for r in recs:
            print(f"  {r['method']:8s} {r['select']:6s} "
                  f"out={r['traj_nmse_out']:.3e} in={r['traj_nmse_in']:.3e} "
                  f"fit={r['fit_seconds']:.1f}s "
                  f"lr={r.get('sel_lr')} steps={r.get('sel_steps')}")
        return

    want = (
        a.methods.split(",") if a.methods
        else list(systems.grid_cfg()["baselines"]["methods"])
    )
    if "B5" in want and not a.no_pretrain:
        print("pre-training B5 checkpoints...", flush=True)
        pretrain_b5([a.system] if a.system else None)
    print("thread pinning: "
          + ", ".join(f"{v}={os.environ.get(v)}" for v in
                      ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")), flush=True)

    if a.paired_manifests:
        from .harness.make_sandbox import parse_run_id
        paired = set()
        for manifest in a.paired_manifests:
            for rid in open(manifest).read().splitlines():
                spec = parse_run_id(rid)
                if spec['n']:
                    paired.add(tuple(spec[k] for k in ('system', 'change_id', 'net', 'n', 'rep')))
        todo = sorted(paired)
    else:
        todo = cells([a.system] if a.system else None)
    if a.change:
        todo = [c for c in todo if c[1] == a.change]
    if a.net is not None:
        todo = [c for c in todo if c[2] == a.net]
    if a.n is not None:
        todo = [c for c in todo if c[3] == a.n]
    if a.max_n is not None:
        todo = [c for c in todo if c[3] <= a.max_n]
    have = done_methods()
    jobs = []
    for c in todo:
        missing = [m for m in want if m not in have.get(cell_key(c), set())]
        if missing:
            jobs.append((c, missing))
    n_skipped = len(todo) - len(jobs)
    print(f"{len(jobs)} cells to run ({n_skipped} already complete for "
          f"methods {want})", flush=True)
    if not jobs:
        return

    # cheapest first so a partial run still covers the small budgets
    jobs.sort(key=lambda j: (j[0][3], j[0][0]))
    t0, n_done, failures = time.time(), 0, []
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for c, recs, err in pool.imap_unordered(_worker, jobs, chunksize=1):
            n_done += 1
            if err:
                failures.append((c, err))
                print(f"FAIL {cell_key(c)}: {err.splitlines()[-1]}", flush=True)
                continue
            append_atomic(recs)
            el = time.time() - t0
            print(f"[{n_done}/{len(jobs)}] {cell_key(c)} "
                  f"{el:.0f}s elapsed, eta {el/n_done*(len(jobs)-n_done)/60:.0f}min",
                  flush=True)
    print(f"done, {len(failures)} failures")
    for c, err in failures:
        print(cell_key(c), err)


if __name__ == "__main__":
    main()
