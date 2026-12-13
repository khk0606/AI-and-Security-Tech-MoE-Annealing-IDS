# NetFlow datasets

The four ZIP files total 1.34 GB. Allow 2 GB of free space for initial setup. Run `python3.12 datasets/download.py` from the repository root or use the direct links below.

| Archive | Use | University of Queensland source |
|---|---|---|
| [NF-UNSW-NB15-v2.zip](https://github.com/khk0606/AI-and-Security-Tech-MoE-Annealing-IDS/releases/download/datasets-v1/NF-UNSW-NB15-v2.zip) | Source, four folds | [10.48610/ffbb0c1](https://doi.org/10.48610/ffbb0c1) |
| [NF-UNSW-NB15-v3.zip](https://github.com/khk0606/AI-and-Security-Tech-MoE-Annealing-IDS/releases/download/datasets-v1/NF-UNSW-NB15-v3.zip) | Source, 35% sample | [10.48610/6e0eda1](https://doi.org/10.48610/6e0eda1) |
| [NF-ToN-IoT-v3.zip](https://github.com/khk0606/AI-and-Security-Tech-MoE-Annealing-IDS/releases/download/datasets-v1/NF-ToN-IoT-v3.zip) | External test, 1.5% sample | [10.48610/44d7c5e](https://doi.org/10.48610/44d7c5e) |
| [NF-CSE-CIC-IDS2018-v3.zip](https://github.com/khk0606/AI-and-Security-Tech-MoE-Annealing-IDS/releases/download/datasets-v1/NF-CSE-CIC-IDS2018-v3.zip) | External test, 1.5% sample | [10.48610/ece9b83](https://doi.org/10.48610/ece9b83) |

These are full archives. The runner samples v3 flows at runtime. The last archive contains the original NF-CICIDS2018-v3 CSV. Please cite the original creators and observe the terms listed in the linked records.

For manual setup, save the ZIP files in `data/` and run the download script to verify them against [SHA256SUMS](SHA256SUMS) and extract `data/NF-UNSW-NB15-v2.csv`. Existing archives are reused. Follow the [experiment instructions](../README.md#run-locally).
