# [AI and Security Tech] MoE-Annealing for Intrusion Detection

Can a network intrusion detector make most decisions with a small set of NetFlow features? This project uses a mixture of experts (MoE) to rank 34 inputs, then searches the top 20 for a small subset to use in a first-stage decision tree. Only flows with an intermediate attack score go to a second-stage histogram gradient boosting model (HGB) using all 34 inputs.

## Datasets

[Download all four archives on GitHub Releases](https://github.com/khk0606/AI-and-Security-Tech-MoE-Annealing-IDS/releases/tag/datasets-v1) or run this command from the repository root with Python 3.12.

```bash
python3.12 datasets/download.py
```

The script verifies SHA-256 checksums, extracts the v2 CSV and keeps the v3 ZIPs in `data/`. Use `--version v2` or `--version v3` to download just one experiment. See [individual downloads and original sources](datasets/README.md).

## Architecture

![Variable-size feature search and two-stage inference for NF-UNSW-NB15-v2 fold 3](docs/architecture.svg)

The figure shows **v2 fold 3**. The search selected 12 features for this fold. The separate **v3** experiment selected four. Both experiments allowed subsets of 4–19 features.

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

## What the experiments show

The [v2 runs](results/v2/fold_comparison.csv) selected 13, 11, 12 and 15 features across four folds. Folds 1 and 4 used diagnostic fallbacks. In fold 3 the detector achieved 98.11% detection, 1.89% misses and a 0.262% false positive rate, above the 0.2% test target.

The [v3 subset](results/v3/selected.json) contains destination port, minimum IP packet length, DNS query type and longest flow packet. These features ranked 1st, 3rd, 4th and 11th individually. The search evaluated them together.

| v3 test dataset | Flows | Detection | Miss | False positive | Routed to HGB |
|---|---:|---:|---:|---:|---:|
| NF-UNSW-NB15 | 241,140 | 99.90% | 0.10% | 0.008% | 0.05% |
| NF-ToN-IoT | 412,471 | 35.81% | 64.19% | 77.47% | 6.74% |
| NF-CSE-CIC-IDS2018 | 301,494 | 83.94% | 16.06% | 81.96% | 4.16% |

All v3 models used NF-UNSW for training and calibration. The external datasets were used for evaluation only. High false positive rates on both external datasets limit deployment on unfamiliar networks. Feature counts measure model inputs. Actual collection and processing costs depend on the deployment.

## Code guide

| File | Role |
|---|---|
| [Experiment runner](run_moe_top20_reduction.py) | Load data, train baselines, select features and evaluate the detector |
| [Adaptive MoE](moe_pipeline/adaptive_moe.py) | Train experts, fit the gate and rank features |
| [Annealing](moe_pipeline/annealing.py) | Generate and score variable-size candidate subsets |
| [Calibration](moe_pipeline/calibration.py) | Fit DT and HGB models and select routing thresholds |
| [Selective detector](moe_pipeline/selective_detector.py) | Apply the two-stage inference rule |
| [Search baselines](moe_pipeline/search_baselines.py) | Random search and backward selection |

The repository includes aggregate results and feature search histories. The dataset archives are hosted on GitHub Releases. Trained models are excluded.
