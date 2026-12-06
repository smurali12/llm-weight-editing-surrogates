# LLM Weight Editing of Scientific Surrogates — Reproducibility Package

This ancillary directory contains the prompt templates, configurations, and deterministic generation/evaluation code used in the paper.

## Directory Layout

- `prompts/`: Task prompt templates (`t1_known.md`, `t2_param_known.md`, `t3_unknown.md`, `t4_structural.md`), ablation prompt variants (`nophysics_variant.md`, `singleshot_variant.md`), and shared editing rules (`common_rules.md`).
- `configs/`: Fixed system specifications and RNG seeds (`systems.yaml`), network architectures (`nets.yaml`), training/baseline hyperparameters (`training.yaml`), experiment grid (`grid.yaml`), and sparse least-squares / grey-box / affine baseline configuration (`baselines_ext.yaml`).
- `src/`: Dynamical systems & RK4 integration (`systems.py`), dataset generation (`data.py`), neural surrogate forward/permutation utilities (`nets.py`), base & `B5` training (`train.py`), trajectory/parameter metrics (`metrics.py`), physics-blind & mechanistic baselines (`baselines.py`, `baselines_ext.py`), and blinded sandbox builder (`harness/make_sandbox.py`, `harness/variant_policy.py`, `harness/sandbox_net.py.tmpl`).
- `scripts/`: Deterministic change-set generator (`generate_changes.py`) and baseline runner (`run_baselines.sh`).

## Environment Setup

```bash
pip install -r requirements.txt
```

## Quick Start

All commands run from this `anc/` directory:

1. **Generate deterministic parameter/structural perturbations** (`truth/changes.json`, `truth/changes_ext.json`):
   ```bash
   python3 -m scripts.generate_changes
   ```
2. **Train base surrogate checkpoints** (`models/`):
   ```bash
   python3 -m src.train --all
   ```
3. **Build a blinded editor sandbox** (writes outside the repository to `$WSP_SANDBOX_ROOT` or `/tmp/wsp_sandboxes`):
   ```bash
   python3 -m src.harness.make_sandbox rxn_test0_net0_T3_n8_r0
   ```
4. **Run baselines**:
   ```bash
   ./scripts/run_baselines.sh --all --max-n 64
   ./scripts/run_baselines.sh --ext --new-systems
   ```
