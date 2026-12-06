"""Builds a blinded sandbox for one run_id outside the repository.

    python3 -m src.harness.make_sandbox rxn_test0_net0_T3_n8_r0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil

import numpy as np

from .. import data, nets, systems, train
from .variant_policy import settings as variant_settings

REPO = systems.REPO
TRUTH = os.environ.get("WSP_RUN_TRUTH_DIR") or os.path.join(REPO, "truth")
PROMPTS = os.path.join(REPO, "prompts")
TMPL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sandbox_net.py.tmpl")

SANDBOX_ROOT = os.environ.get("WSP_SANDBOX_ROOT", "/tmp/wsp_sandboxes")

REPORT_SCHEMA = {
    "inferred_change": {
        "<parameter name from theory.md>": "<new value, a number>",
    },
    "confidence": "number between 0 and 1",
    "rationale": "string, under 300 words: what you found, what you changed, why",
    "n_evaluations": "integer: how many times you evaluated the network against "
                     "the measurements",
}

REPORT_SCHEMA_STRUCTURAL = dict(REPORT_SCHEMA, structural_change={
    "present": "true or false: is a process that theory.md does not list now present?",
    "description": "string: the new process in words or as a reaction",
    "rate_law": "string: its contribution to each d(state)/dt, as equations",
    "new_parameters": {"<name you give a new rate constant>": "<value, a number>"},
})

REPORT_SCHEMAS = {"structural": REPORT_SCHEMA_STRUCTURAL}

TIERS = {
    "T1": ("t1_known.md", "value"),
    "T2": ("t2_param_known.md", "parameter"),
    "T3": ("t3_unknown.md", "nothing"),
    "T4": ("t4_structural.md", "nothing"),
}


def run_id(system, change_id, net, tier, n, rep, variant=None) -> str:
    rid = f"{system}_{change_id}_net{net}_{tier}_n{n}_r{rep}"
    return f"{rid}_{variant}" if variant else rid


def parse_run_id(rid: str) -> dict:
    parts = rid.split("_")
    i = next(j for j, p in enumerate(parts) if p.startswith("net"))
    k = next(j for j, p in enumerate(parts) if p in TIERS)
    system = "_".join(parts[:i - 1])
    return {
        "run_id": rid,
        "system": system,
        "change_id": parts[i - 1],
        "net": int(parts[i][3:]),
        "tier": parts[k],
        "n": int(parts[k + 1][1:]),
        "rep": int(parts[k + 2][1:]),
        "variant": "_".join(parts[k + 3:]) or None,
    }


def assert_clean_root(path: str) -> None:
    """Ensure no repository instruction files exist in ancestors of `path`."""
    p = os.path.abspath(path)
    hits = []
    while True:
        for name in ("AGENTS.md", ".agent"):
            cand = os.path.join(p, name)
            if os.path.exists(cand):
                hits.append(cand)
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    if hits:
        raise RuntimeError(
            "BLINDING PRECONDITION FAILED: sandbox root has ancestor instruction files: "
            + ", ".join(hits)
        )


def sandbox_path(rid: str) -> str:
    """Use an opaque directory name so the room path never leaks metadata."""
    return os.path.join(SANDBOX_ROOT, "room_" + hashlib.sha256(rid.encode()).hexdigest()[:12])


def assert_truth_dir_safe() -> None:
    if os.environ.get("WSP_RUN_TRUTH_DIR"):
        t = os.path.realpath(TRUTH)
        if t.startswith(os.path.realpath(SANDBOX_ROOT)) or t.startswith(os.path.realpath("/tmp/wsp_sandboxes")):
            raise RuntimeError("WSP_RUN_TRUTH_DIR must not be under a sandbox root")


def starting_theta(spec):
    """Apply identical hidden-unit permutation (for perm0/perm1) for editor and scorer."""
    theta, arch = train.load_base(spec["system"], spec["net"])
    variant = spec.get("variant") or ""
    if re.fullmatch(r"perm\d+", variant):
        rng = np.random.default_rng(6100 + int(variant[4:]))
        perms = [rng.permutation(width) for width in arch["layer_sizes"][1:-1]]
        theta = nets.permute_hidden(theta, perms)
    return theta, arch


def _prompt_text(spec: dict, change: dict, variant_cfg: dict) -> str:
    name = variant_cfg.get("prompt") or TIERS[spec["tier"]][0]
    with open(os.path.join(PROMPTS, name)) as fh:
        task = fh.read()
    with open(os.path.join(PROMPTS, "common_rules.md")) as fh:
        rules = fh.read()
    sysid = spec["system"]
    task = task.replace("{N}", str(spec["n"]))
    if "{CHANGE_DESCRIPTION}" in task:
        task = task.replace("{CHANGE_DESCRIPTION}",
                            systems.change_description(sysid, change))
    if "{PARAM_DESCRIPTION}" in task:
        task = task.replace("{PARAM_DESCRIPTION}",
                            systems.param_description(sysid, change))
    leftover = [t for t in ("{N}", "{CHANGE_DESCRIPTION}", "{PARAM_DESCRIPTION}") if t in task]
    if leftover:
        raise RuntimeError(f"unfilled placeholders {leftover} in {name}")
    return task.rstrip() + "\n\n" + rules


def _net_py(sysid: str) -> str:
    with open(TMPL) as fh:
        src = fh.read()
    wrap = data.wrap_indices(sysid)
    if wrap:
        body = (
            "WRAP = %r\n\n\n"
            "def _wrap(c):\n"
            "    for i, period in WRAP.items():\n"
            "        c[:, i] = (c[:, i] + period / 2.0) %% period - period / 2.0\n"
            "    return c\n" % wrap
        )
    else:
        body = "\n\ndef _wrap(c):\n    return c\n"
    return src.replace("__WRAP__", body)


def build(spec: dict, force: bool = False) -> str:
    """Create the blinded sandbox and ground-truth scoring record."""
    rid = spec["run_id"]
    sysid = spec["system"]
    variant = spec.get("variant")
    vcfg = variant_settings(variant)
    change = data.change(sysid, spec["change_id"])

    sb = sandbox_path(rid)
    assert_truth_dir_safe()
    os.makedirs(SANDBOX_ROOT, exist_ok=True)
    assert_clean_root(SANDBOX_ROOT)
    if os.path.exists(sb):
        if not force:
            raise RuntimeError(f"{sb} exists; pass --force to rebuild")
        shutil.rmtree(sb)
    os.makedirs(os.path.join(sb, "out"))

    theta0, arch = starting_theta(spec)

    with open(os.path.join(sb, "TASK.md"), "w") as fh:
        fh.write(_prompt_text(spec, change, vcfg))

    with open(os.path.join(sb, "arch.json"), "w") as fh:
        json.dump({k: v for k, v in arch.items() if k != "system"}, fh, indent=1)

    nets.save_npz(os.path.join(sb, "theta0.npz"), theta0)
    if vcfg.get("weights_readable", True):
        nets.theta_to_json(os.path.join(sb, "theta0.json"), theta0)

    with open(os.path.join(sb, "net.py"), "w") as fh:
        fh.write(_net_py(sysid))

    if vcfg.get("theory", True):
        with open(os.path.join(sb, "theory.md"), "w") as fh:
            fh.write(systems.spec(sysid)["theory"])

    m = None
    if spec["n"] > 0:
        m = data.measurements(sysid, spec["change_id"], spec["n"], spec["rep"])
        with open(os.path.join(sb, "measurements.csv"), "w") as fh:
            fh.write(data.measurements_csv(sysid, m))

    with open(os.path.join(sb, "report_schema.json"), "w") as fh:
        json.dump(REPORT_SCHEMAS.get(vcfg.get("report_schema"), REPORT_SCHEMA),
                  fh, indent=1)

    _write_truth(spec, change, m)
    _verify(sb, spec)
    return sb


def _write_truth(spec: dict, change: dict, m) -> None:
    """Ground truth for scoring (stored outside the sandbox)."""
    sysid = spec["system"]
    rec = {
        "run_id": spec["run_id"],
        "system": sysid,
        "change_id": spec["change_id"],
        "change_kind": data.change_kind(sysid, spec["change_id"]),
        "net": spec["net"],
        "tier": spec["tier"],
        "n": spec["n"],
        "rep": spec["rep"],
        "variant": spec.get("variant"),
        "true_params": systems.changed_params(sysid, change),
        "base_params": systems.base_params(sysid),
        "changed_params": change["params"],
        "factors": change["factors"],
        "testset": f"truth/testsets/{sysid}__{spec['change_id']}.npz",
    }
    if m is not None:
        rec["measurement_t_start"] = np.asarray(m["t_start"]).tolist()
    if change.get("structural"):
        rec["structural"] = change["structural"]
    if change.get("hidden_params"):
        rec["hidden_params"] = change["hidden_params"]
    data.write_atomic_json(os.path.join(TRUTH, f"{spec['run_id']}.json"), rec)


ALLOWED = {"TASK.md", "arch.json", "theta0.npz", "theta0.json", "net.py",
           "theory.md", "measurements.csv", "report_schema.json", "out"}
FORBIDDEN_SUBSTRINGS = ["truth/", "baselines.jsonl", "runs.jsonl"]


def _verify(sb: str, spec: dict) -> None:
    """Verify sandbox whitelist and anti-leakage invariants."""
    present = set(os.listdir(sb))
    extra = present - ALLOWED
    if extra:
        raise RuntimeError(f"sandbox {sb} has unexpected files: {sorted(extra)}")
    if spec["n"] > 0 and "measurements.csv" not in present:
        raise RuntimeError("measurements.csv missing for a tier that needs it")
    if spec["n"] == 0 and "measurements.csv" in present:
        raise RuntimeError("measurements.csv present for a no-data tier")
    if os.listdir(os.path.join(sb, "out")):
        raise RuntimeError("out/ must start empty")

    change = data.change(spec["system"], spec["change_id"])
    told = TIERS[spec["tier"]][1] == "value"
    for fname in sorted(present - {"out", "theta0.npz"}):
        with open(os.path.join(sb, fname), errors="ignore") as fh:
            text = fh.read()
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in text:
                raise RuntimeError(f"{fname} mentions {bad!r}")

    if "theory.md" in present:
        with open(os.path.join(sb, "theory.md")) as fh:
            if fh.read() != systems.spec(spec["system"])["theory"]:
                raise RuntimeError("theory.md differs from configs/systems.yaml")

    if not told:
        with open(os.path.join(sb, "TASK.md")) as fh:
            task = fh.read()
        leak = systems.change_description(spec["system"], change)
        if leak and leak in task:
            raise RuntimeError(f"TASK.md leaks the changed value: {leak!r}")
        for k, v in change["params"].items():
            if re.search(rf"\b{re.escape(k)}\b[^\n]{{0,20}}{re.escape(f'{v:g}')}", task):
                raise RuntimeError(f"TASK.md leaks {k}={v:g}")

    st = change.get("structural") or {}
    if st:
        needles = [str(st[k]) for k in ("reaction", "rate_law", "effect") if st.get(k)]
        for fname in sorted(present - {"out", "theta0.npz"}):
            with open(os.path.join(sb, fname), errors="ignore") as fh:
                text = fh.read()
            for s in needles:
                if s in text:
                    raise RuntimeError(f"{fname} names the undisclosed structure")
            if st.get("param") and re.search(rf"\b{re.escape(st['param'])}\b", text):
                raise RuntimeError(f"{fname} names the hidden parameter")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    spec = parse_run_id(a.run_id)
    sb = build(spec, force=a.force)
    print(f"built {sb}")
    for f in sorted(os.listdir(sb)):
        print("   ", f)


if __name__ == "__main__":
    main()
