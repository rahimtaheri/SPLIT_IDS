# SPLIT-IDS

## Implemented components

| Component | Implementation |
|---|---|
| Data preparation | `split_ids/data.py` |
| Network | `split_ids/models.py` |
| Split protocol | `split_ids/training.py` |
| CLP and RLF | `split_ids/attacks.py` |
| Adaptive CLP | `split_ids/attacks.py`, `split_ids/training.py` |
| DensOut | `split_ids/defence.py` |
| Hybrid stress test | `split_ids/attacks.py`, `split_ids/data.py` |
| Evaluation | `split_ids/metrics.py` |
| Experiment grids | `split_ids/experiments.py` |
| Resource measurement | `split_ids/profiling.py` |
| Reports | `split_ids/reporting.py` |

## Installation

Use a fresh Python 3.11 virtual environment. Python 3.12 is also supported.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Windows activation: `.venv\Scripts\activate`. For CPU-only installation use the same PyTorch CPU index command. Linux CPU affinity is required when `one_core_affinity: true`; disable it explicitly for unsupported platforms and do not claim a one-core profile there.

Pinned dependencies describe the environment. The code runs on CPU only. A 4 GiB RSS check runs after each epoch. For strict resource profiling use a machine/container with one assigned CPU and a 4 GB memory. Hardware, allocator, measurement scope and software versions affect timing and memory results.

## Quick executable examples

Run from the repository root:

```bash
python scripts/make_demo.py
python -m unittest discover -s tests -v
python -m split_ids run --config configs/demo_no_attack.yaml --out outputs/demo_no_attack
python -m split_ids run --config configs/demo_clp.yaml --out outputs/demo_clp
python -m split_ids run --config configs/demo_densout.yaml --out outputs/demo_densout
python -m split_ids run --config configs/demo_adaptive.yaml --out outputs/demo_adaptive
python -m split_ids run --config configs/demo_hybrid.yaml --out outputs/demo_hybrid
python -m split_ids run --config configs/demo_flower.yaml --out outputs/demo_flower
```

The demo uses generated tabular data, explicitly chosen seeds and a short training schedule. It is not CIC traffic, a performance benchmark, or evidence supporting the manuscript's numerical results. Output directories must be new; completed or partial runs are not silently overwritten.

## Supply the CIC sub-datasets

Prepare one CSV per sub-dataset. Configure its path, label column, explicit benign/malicious label values, excluded identifier columns and feature columns. An empty `feature_columns: []` selects all remaining columns and requires them to be numeric. A `category_column`, if used, is excluded from features.

Rows with missing, infinite or non-numeric feature cells are dropped and counted. Labels outside the supplied mapping are rejected. No duplicate removal, feature selection, corrected CIC2017 variant, or category extraction is guessed. 

Input features are fitted/transformed with training-only min/max. Constant training features use sklearn's documented MinMaxScaler handling. Validation/test values can fall outside [0,1]; they are not silently clipped. SMOTE is applied independently to each client's training features, after scaling. This local SMOTE placement is a choice requiring review. Synthetic rows never enter validation or test. Insufficient minority samples cause a clear error rather than automatic adjustment of SMOTE neighbours.

For random client allocation, nearly equal chunks of a random permutation are used. Allocation is retried if a client lacks either class; the configured retry bound is explicit. Local stratification is configurable and must be confirmed. Split fractions are subject to integer rounding.

## Run experiment suites

After completing and reviewing config:

```bash
python -m split_ids check --config configs/paper_CIC2017_Bot.yaml
python -m split_ids prepare --config configs/paper_CIC2017_Bot.yaml --out outputs/prepared_bot
python -m split_ids suite --config configs/paper_CIC2017_Bot.yaml --name main --out results/main
python -m split_ids suite --config configs/paper_CIC2017_Bot.yaml --name ratio --out results/ratio
python -m split_ids suite --config configs/paper_CIC2017_Bot.yaml --name adaptive --out results/adaptive
python -m split_ids suite --config configs/paper_CIC2017_Bot.yaml --name sensitivity --out results/sensitivity
python -m split_ids suite --config configs/paper_CIC2017_Bot.yaml --name participants --out results/participants
```

Repeat with the Web, ICMP and UDP configs. The main grid uses 2/4/6/8 compromised clients; its poisoning ratio comes from the config. The ratio grid uses 0.1/0.2/0.3 with four compromised clients. Adaptive/sensitivity grids also use four compromised clients. The participant grid uses 5/10/15/20 clients without attack.

For the hybrid suite, make a copy of the completed config, set `partition.mode: manifest`, provide the extreme manifest, and run `--name hybrid`. Do not reuse the random partition and call it an extreme non-IID experiment. The chosen uniform bounded noise is configurable through its amplitude and clipping switch.


