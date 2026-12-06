"""Base surrogate training and the B5 abundant-data reference.

Torch (float64, CPU) trains on (state, exact derivative) pairs; the result is
exported to the numpy format of `src/nets.py`, which is the single source of
truth for the forward pass. Every export is verified against the torch module
before it is written.

Acceptance has two parts (§5.4): (i) validation derivative NMSE <= 1e-3, and
(ii) base-system rollout trajectory NMSE on `test_out` <= 1e-2 at horizon T. A
net can pass (i) and fail (ii) -- small derivative errors compound over 500
integrator steps -- so (ii) is the one that matters.

    python3 -m src.train --all
    python3 -m src.train --system rxn --net 0
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from . import data, metrics, nets, systems

MODELS = data.MODELS


def torch_mlp(sizes) -> torch.nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(torch.nn.Linear(sizes[i], sizes[i + 1], dtype=torch.float64))
        if i < len(sizes) - 2:
            layers.append(torch.nn.Tanh())
    return torch.nn.Sequential(*layers)


def export(model: torch.nn.Sequential) -> dict:
    theta, i = {}, 0
    for mod in model:
        if isinstance(mod, torch.nn.Linear):
            theta[f"W{i}"] = mod.weight.detach().numpy().T.copy()
            theta[f"b{i}"] = mod.bias.detach().numpy().copy()
            i += 1
    return theta


def train_net(sysid: str, params: dict, net: int, tag: str = "base",
              cfg_override: dict | None = None) -> dict:
    """Train one surrogate on data generated at `params`. `tag` separates the base
    run from a B5 retrain so their data draws and inits differ. `cfg_override`
    (smoke tests only) replaces keys of `base_training`; it is recorded in the
    log as `cfg_override`."""
    cfg = dict(systems.training_cfg()["base_training"])
    cfg.update(cfg_override or {})
    arch = data.arch(sysid)
    sizes = arch["layer_sizes"]

    Str, Dtr, Sva, Dva = _training_set(sysid, params, f"{tag}{net}", cfg)
    Xtr = torch.as_tensor(nets.scale_inputs(Str, arch))
    Ttr = torch.as_tensor(nets.scale_outputs(Dtr, arch))
    Xva = torch.as_tensor(nets.scale_inputs(Sva, arch))
    Tva = torch.as_tensor(nets.scale_outputs(Dva, arch))

    torch.manual_seed(systems.stable_seed(sysid, tag, net, "init"))
    model = torch_mlp(sizes)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    lossf = torch.nn.MSELoss()
    gen = torch.Generator().manual_seed(systems.stable_seed(sysid, tag, net, "batch"))

    bs, max_steps = int(cfg["batch_size"]), int(cfg["max_steps"])
    val_every, patience = int(cfg["val_every"]), int(cfg["patience"])
    best = {"val": float("inf"), "step": 0, "state": None}
    t0, history, step = time.time(), [], 0
    for step in range(1, max_steps + 1):
        idx = torch.randint(0, Xtr.shape[0], (bs,), generator=gen)
        opt.zero_grad()
        lossf(model(Xtr[idx]), Ttr[idx]).backward()
        opt.step()
        if step % val_every == 0 or step == max_steps:
            with torch.no_grad():
                vl = float(lossf(model(Xva), Tva))
            history.append([step, vl])
            if vl < best["val"]:
                best = {"val": vl, "step": step,
                        "state": {k: v.detach().clone()
                                  for k, v in model.state_dict().items()}}
            elif step - best["step"] >= patience:
                break

    model.load_state_dict(best["state"])
    theta = export(model)

    with torch.no_grad():
        y_torch = model(Xva).numpy()
    export_err = float(np.max(np.abs(y_torch - nets.forward_norm(theta, Xva.numpy()))))
    assert export_err < 1e-10, f"numpy/torch mismatch {export_err:.3e} ({sysid})"

    # (i) validation derivative NMSE, raw units
    val_nmse = metrics._nmse(
        nets.predict(theta, Sva, arch), Dva, metrics._var(Dva[None])
    )
    # (ii) rollout NMSE on test_out of the system this net was trained on
    ev = metrics.Evaluator(sysid, None if tag == "base" else tag)
    roll = ev._traj_metrics(lambda C: nets.predict(theta, C, arch))

    return {
        "system": sysid, "tag": tag, "net": int(net),
        "params": {k: float(v) for k, v in params.items()},
        "layer_sizes": sizes, "param_count": nets.param_count(sizes),
        "steps_run": step, "best_step": best["step"],
        "val_mse_norm": best["val"], "val_nmse": val_nmse,
        "rollout_nmse_out": roll["traj_nmse_out"],
        "rollout_nmse_in": roll["traj_nmse_in"],
        "blowup_rate": roll["blowup_rate_out"],
        "accept_val_nmse": float(cfg["accept_val_nmse"]),
        "accept_rollout_nmse": float(cfg["accept_rollout_nmse"]),
        "passed_val": bool(val_nmse <= float(cfg["accept_val_nmse"])),
        "passed_rollout": bool(
            roll["traj_nmse_out"] <= float(cfg["accept_rollout_nmse"])
        ),
        "export_max_abs_err": export_err,
        "wall_s": time.time() - t0,
        "history": history,
        "theta": theta,
        **({"cfg_override": dict(cfg_override)} if cfg_override else {}),
    }


def _training_set(sysid: str, params: dict, tag: str, cfg: dict):
    """data.base_training_set, except that a smoke override of the data sizes
    (n_traj / n_val_traj / states_per_traj) is honoured. Without an override
    this is exactly data.base_training_set."""
    base = systems.training_cfg()["base_training"]
    keys = ("n_traj", "states_per_traj", "n_val_traj")
    if all(int(cfg[k]) == int(base[k]) for k in keys):
        return data.base_training_set(sysid, params, tag)
    Str, Dtr = data.derivative_pairs(
        sysid, params, int(cfg["n_traj"]), int(cfg["states_per_traj"]), (tag, "train")
    )
    Sva, Dva = data.derivative_pairs(
        sysid, params, int(cfg["n_val_traj"]), int(cfg["states_per_traj"]), (tag, "val")
    )
    return Str, Dtr, Sva, Dva


def train_base(sysid: str, net: int, force: bool = False,
               cfg_override: dict | None = None) -> dict:
    if systems.model_system(sysid) != sysid:
        raise SystemExit(
            f"{sysid} has no surrogate of its own: it uses "
            f"{systems.model_system(sysid)}'s nets (configs/systems.yaml model_source)"
        )
    out = os.path.join(MODELS, sysid, f"net{net}")
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "train_log.json")
    if (
        not force
        and os.path.exists(log_path)
        and os.path.exists(os.path.join(out, "theta0.npz"))
    ):
        with open(log_path) as fh:
            log = json.load(fh)
        log["skipped"] = True
        return log
    log = train_net(sysid, systems.base_params(sysid), net, tag="base",
                    cfg_override=cfg_override)
    theta = log.pop("theta")
    tmp = os.path.join(out, "_theta0_tmp.npz")
    nets.save_npz(tmp, theta)
    os.replace(tmp, os.path.join(out, "theta0.npz"))
    data.write_atomic_json(os.path.join(out, "norm.json"), data.arch(sysid))
    data.write_atomic_json(log_path, log)
    log["skipped"] = False
    return log


def load_base(sysid: str, net: int):
    # rxn_struct -> models/rxn/: the structural change is applied to rxn's nets
    out = os.path.join(MODELS, systems.model_system(sysid), f"net{net}")
    with open(os.path.join(out, "norm.json")) as fh:
        arch = json.load(fh)
    return nets.load_npz(os.path.join(out, "theta0.npz")), arch


def retrain_b5(sysid: str, change_id: str, net: int, force: bool = False) -> dict:
    """B5: retrain from scratch on abundant data from the CHANGED system. Not a
    competitor -- it is the reference for what the architecture can represent."""
    out = os.path.join(MODELS, sysid, f"net{net}", "b5")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{change_id}.npz")
    log_path = os.path.join(out, f"{change_id}.json")
    if not force and os.path.exists(path) and os.path.exists(log_path):
        with open(log_path) as fh:
            log = json.load(fh)
        log["skipped"] = True
        log["theta"] = nets.load_npz(path)
        return log
    p = systems.changed_params(sysid, data.change(sysid, change_id))
    log = train_net(sysid, p, net, tag=change_id)
    theta = log["theta"]
    tmp = os.path.join(out, f"_{change_id}_tmp.npz")
    nets.save_npz(tmp, theta)
    os.replace(tmp, path)
    data.write_atomic_json(log_path, {k: v for k, v in log.items() if k != "theta"})
    log["skipped"] = False
    return log


# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--system", default=None)
    ap.add_argument("--net", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument(
        "--smoke", action="store_true",
        help="pipeline check: apply configs/training.yaml `smoke_training` "
             "overrides. Requires WSP_MODELS_ROOT and WSP_TESTSETS_ROOT to point "
             "outside the repo, so nothing is written to models/ or truth/.")
    a = ap.parse_args()

    override = None
    if a.smoke:
        repo = os.path.realpath(systems.REPO) + os.sep
        for env in ("WSP_MODELS_ROOT", "WSP_TESTSETS_ROOT"):
            root = os.environ.get(env)
            if not root or os.path.realpath(root).startswith(repo):
                raise SystemExit(f"--smoke needs {env} set to a path outside {repo}")
        override = dict(systems.training_cfg()["smoke_training"])

    torch.set_num_threads(a.threads)
    sys_list = systems.all_systems() if (a.all or not a.system) else [a.system]
    rows = []
    for s in sys_list:
        n_list = range(systems.n_nets(s)) if a.net is None else [a.net]
        for k in n_list:
            log = train_base(s, k, force=a.force, cfg_override=override)
            rows.append(log)
            ok = "PASS" if (log["passed_val"] and log["passed_rollout"]) else "FAIL"
            print(
                f"{s:9s} net{k}  p={log['param_count']:5d}  "
                f"val_nmse={log['val_nmse']:.2e}  "
                f"roll_out={log['rollout_nmse_out']:.2e}  "
                f"roll_in={log['rollout_nmse_in']:.2e}  {ok}  "
                f"step={log['best_step']:5d}  {log['wall_s']:6.1f}s"
                f"{'  (cached)' if log.get('skipped') else ''}",
                flush=True,
            )
    bad = [r for r in rows if not (r["passed_val"] and r["passed_rollout"])]
    print(f"\n{len(rows)} nets, {len(bad)} failed acceptance")
    for r in bad:
        print(
            f"  FAIL {r['system']} net{r['net']} "
            f"val_nmse={r['val_nmse']:.2e} (<= {r['accept_val_nmse']:.0e}) "
            f"roll_out={r['rollout_nmse_out']:.2e} (<= {r['accept_rollout_nmse']:.0e})"
        )


if __name__ == "__main__":
    main()
