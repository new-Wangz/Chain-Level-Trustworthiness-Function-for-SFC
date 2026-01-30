# Trusted SFC Experiments (V/E/S)

This repository contains a lightweight, fully self-contained experiment harness for **chain-level trust scoring** in Service Function Chains (SFCs). It simulates SFC instances, injects **decoupled anomalies** (VNF / link-trust / link-QoS / system-policy), and evaluates different scoring methods:

- **Proposed**: chain-level trust score combining VNF trust (V), environment/path trust (E), and system/policy evidence (S), with a chain-length penalty.
- **VNF-only**: uses only the chain-min VNF trust term (V), with the same length penalty.
- **Perf-only**: a QoS-only baseline (latency/loss/jitter proxy), intentionally *not* aligned with trust violations.

## File structure

```
.
├── README.md
├── requirements.txt
├── run.sh
├── configs/
│   ├── default.json         # reproducible default parameters
│   └── fast.json            # quick sanity run (smaller repeats/trials)
├── src/
│   └── trusted_sfc_experiments.py     # main entry (config-driven)
├── scripts/
│   └── quickstart.sh
└── outputs/                 # generated CSV/PNG files (gitignored)
```

## Environment

- Python 3.9+ (recommended 3.10/3.11)
- Dependencies: `numpy`, `matplotlib`

Install:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick run

Fast (recommended first):

```bash
CONFIG=configs/fast.json ./run.sh all
```

Default (paper-scale defaults):

```bash
./run.sh all
```

All outputs are written under `outputs/` (CSV + PNG).

## Commands

`run.sh` is a thin wrapper around `src/trusted_sfc_experiments.py`.

### 1) Validity (AUC/F1)

Computes **AUC** and **F1@0.5** for detecting **Bad** chains (label=1) using `bad_score = 1 - trust`.

```bash
./run.sh validity
# or override:
./run.sh validity --repeats 500 --L "5,10,20" --r "0,0.1,0.2,0.3"
```

Output: `outputs/validity_results.csv`

### 2) Robustness (AUC vs anomaly ratio)

Same CSV as validity, plus an example plot per chain length.

```bash
./run.sh robustness
```

Outputs:
- `outputs/validity_results.csv`
- `outputs/robustness_auc_L*.png`

### 3) Decision benefit (select best among K)

For each (L, r), sample **K candidates** and select the one with highest trust score; report the selected bad-rate.

```bash
./run.sh decision
# override:
./run.sh decision --K 20 --trials 2000
```

Outputs:
- `outputs/decision_results.csv`
- `outputs/decision_bad_rate_L*.png`

### 4) Ablation

Evaluates Proposed vs **No-E**, **No-S**, **No-length-penalty** variants.

```bash
./run.sh ablation
# override:
./run.sh ablation --L 10 --r 0.2 --repeats 8000
```

Outputs:
- `outputs/ablation_L{L}_r{r}.csv`
- `outputs/ablation_auc_L{L}_r{r}.png`

## Configuration

Defaults are stored in JSON so the experiment is reproducible and the CLI stays clean.

- `configs/default.json` has:
  - `common`: default `outdir/seed/L/r/alpha_len/W_*`
  - per-command sections: `validity/robustness/decision/ablation/all`
  - `model_params`: full `ModelParams` overrides (distribution + thresholds etc.)

### Overriding config

Option A — change the JSON file and re-run.

Option B — keep the config and override via CLI flags:

```bash
./run.sh validity --alpha_len 0.03 --W_V 0.7 --W_E 0.2 --W_S 0.1
```

> Note: due to `argparse` subcommands, `--config` must appear **before** the subcommand.
> `run.sh` already handles that ordering.

## Repro tips

- Keep `seed` fixed for deterministic runs:
  ```bash
  ./run.sh all --seed 0
  ```
- Use `default.json` for paper numbers, and `fast.json` for iteration.
- If you create new anomaly types / evidence channels, add them to `model_params` and document them.
