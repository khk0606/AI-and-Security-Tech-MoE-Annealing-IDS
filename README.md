# [AI and Security Tech] MoE-Annealing for Intrusion Detection

Can a network intrusion detector make most decisions with a small set of NetFlow features? This project uses a mixture of experts (MoE) to rank 34 inputs, then searches the top 20 for a small subset to use in a first-stage decision tree. Only flows with an intermediate attack score go to a second-stage histogram gradient boosting model (HGB) using all 34 inputs.

## Datasets

[Download all four archives on GitHub Releases](https://github.com/khk0606/AI-and-Security-Tech-MoE-Annealing-IDS/releases/tag/datasets-v1)

## Architecture overview

![Adaptive MoE ranking and variable-size annealing for NF-UNSW-NB15-v2](docs/architecture.svg)

1. Split flows by source host into training, ranking, calibration and test partitions. Exclude IP addresses from the model inputs.
2. Train the experts and combine their predictions with a softmax gate. Rank each feature by the drop in host-balanced average precision when its values are shuffled within each source host.
3. Evaluate all 20 candidates together as a reference. Perturb the feature mask with decreasing Gaussian noise. Both the identities and the number of selected features can change at each step.
4. Train detectors on the training and ranking partitions. Use the calibration partition to select the subset and routing thresholds. Evaluate the frozen detector on held-out flows.

The calibration targets are at least 95% recall, at most 0.15% false positives and at most 15% of flows sent to stage two. Among feasible candidates, prefer fewer features, then less routing, higher recall and lower false positive rate. If no candidate qualifies, the runner reports a diagnostic fallback and marks it as infeasible.

## Run locally

Use Python 3.12. From the repository root, install the dependencies and inspect the saved v3 ranking without downloading any datasets.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python show_v3_moe_ranking.py --top 20
python -m unittest discover -s moe_pipeline/tests
```

### NF-UNSW-NB15-v2

Place the NF-UNSW-NB15-v2 CSV in `data/`. The loader reads the [34 model inputs](moe_pipeline/configs/nf_unsw_adaptive34.json), source host and binary label. The original 37-feature CSV before encoding is also supported. Fold numbers are 1–4. Each run needs a new output directory.

```bash
python run_moe_top20_reduction.py --version v2 --fold 3 \
  --source data/NF-UNSW-NB15-v2.csv --out runs/v2-fold3
```

Use `--method random` or `--method backward` with separate output directories for the feature selection comparisons. Each method has a budget of 16 evaluations including the reference. The annealing run starts at 19 features. The v2 search retains the first-stage tree alone if routing does not improve calibration recall.

### NF-UNSW-NB15-v3 and external evaluation

Supply each dataset as a ZIP containing its original flow CSV. Keep the original row order. The script samples 35% of source flows and 1.5% of each external dataset with seed 42, then checks timestamps and addresses. Omit the optional external arguments to run only the internal evaluation.

```bash
python run_moe_top20_reduction.py --version v3 --fold 3 \
  --source data/NF-UNSW-NB15-v3.zip \
  --external data/NF-ToN-IoT-v3.zip \
  --external data/NF-CSE-CIC-IDS2018-v3.zip \
  --out runs/v3-fold3
```

The v3 search starts at 19 and 4 features, with at most 16 evaluations per start. The main output directory contains the final `selected.json`, `moe_ranking.csv`, `comparison.csv` and `detector.joblib`. Per-start directories contain intermediate search results. Use the top-level selection for the final feature list. Only load model files you trust.

## Selected internal results on NF-UNSW-NB15

| Test split | Stage 1 features | Detection rate | Miss rate | False positive rate |
|---|---:|---:|---:|---:|
| [v2, fold 3](results/v2/fold_comparison.csv) | 12 | 98.11% | 1.89% | 0.262% |
| v3, 241,140 flows | 4 | 99.90% | 0.10% | 0.008% |

On the v3 test split, the decision tree classified **99.95% of flows** using just four features. The remaining **0.05%** went to the 34-feature HGB model.

The [four selected features](results/v3/selected.json) were **destination port**, **minimum IP packet length**, **DNS query type** and **longest flow packet**. They ranked 1st, 3rd, 4th and 11th in the MoE ranking. Annealing selected them together.

## Code guide

| File | Role |
|---|---|
| [Experiment runner](run_moe_top20_reduction.py) | Load data, train baselines, select features and evaluate the detector |
| [Adaptive MoE](moe_pipeline/adaptive_moe.py) | Train experts, fit the gate and rank features |
| [Annealing](moe_pipeline/annealing.py) | Generate and score variable-size candidate subsets |
| [Calibration](moe_pipeline/calibration.py) | Fit DT and HGB models and select routing thresholds |
| [Selective detector](moe_pipeline/selective_detector.py) | Apply the two-stage inference rule |
| [Search baselines](moe_pipeline/search_baselines.py) | Random search and backward selection |

The repository includes aggregate results and feature search histories. Trained models are excluded.
