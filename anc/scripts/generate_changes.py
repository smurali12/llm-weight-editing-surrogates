"""Generate and verify deterministic dev and test change sets from configs/systems.yaml.

    python3 -m scripts.generate_changes
    python3 -m scripts.generate_changes --show-dev
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

from src import data, systems


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _sync_or_verify(path: str, built: dict, label: str) -> None:
    if os.path.exists(path):
        with open(path) as fh:
            on_disk = json.load(fh)
        ok = _digest(on_disk) == _digest(built)
        print(f"{label} ({path}) exists; matches generator: {ok}")
        if not ok:
            raise SystemExit(f"{path} differs from the deterministic generator")
    else:
        data.write_atomic_json(path, built)
        print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-dev", action="store_true")
    a = ap.parse_args()

    core = systems.build_change_sets()
    ext = systems.build_ext_change_sets()
    _sync_or_verify(os.path.join(data.TRUTH, "changes.json"), core, "core changes")
    _sync_or_verify(os.path.join(data.TRUTH, "changes_ext.json"), ext, "ext changes")

    for group_name, built in (("core", core), ("ext", ext)):
        for sysid, entry in built.items():
            print(f"  [{group_name}] {sysid}: dev={len(entry['dev'])} test={len(entry['test'])} (test values withheld)")
            if a.show_dev:
                for c in entry["dev"]:
                    shown = {k: c[k] for k in ("change_id", "params", "factors", "hidden_params") if k in c}
                    print("    ", json.dumps(shown))


if __name__ == "__main__":
    main()
