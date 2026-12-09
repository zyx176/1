# FedReST

FedReST implements federated appliance-state recognition with self-supervised representation learning, evidence-weighted semantic prototypes, reliability-gated partial optimal transport, and function-preserving gradient projection (FPR).

## Repository layout

```text
models/          1D-CNN encoder and prediction heads
algorithms/      Client training, partial OT alignment, and FPR
data/            REFIT preprocessing, appliance metadata, windows, and label masks
utils/           Losses, threshold calibration, and evaluation metrics
configs/         REFIT 2014 comparison, ablation, and 2015 audit configs
scripts/         Experiment runner, smoke test, and result aggregation
main.py          Federated training entry point
requirements.txt Python dependencies
```

## Environment

Experiments were run with Python 3.9.23, PyTorch 2.5.1, CUDA 12.1, and an NVIDIA GeForce RTX 4080 SUPER GPU.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install a PyTorch CUDA build matching your local system for GPU execution.

## REFIT data

Download the [REFIT cleaned measurements](https://zenodo.org/records/5063428) (or see the [University of Strathclyde record](https://pureportal.strath.ac.uk/en/datasets/refit-electrical-load-measurements/)). The dataset is not included in this repository. Place the household CSV files under `data/REFIT_RAW_CSV/`:

```text
data/REFIT_RAW_CSV/
    CLEAN_House2.csv
    CLEAN_House3.csv
    CLEAN_House5.csv
    CLEAN_House7.csv
    CLEAN_House15.csv
    CLEAN_House20.csv
```

`House_2.csv` and `House2.csv` naming are also supported. Each file should contain `Unix`, `Aggregate`, and `Appliance1` through `Appliance9`. Build the monthly arrays for 2014 and 2015:

```bash
python data/preprocess_refit.py --raw-dir data/REFIT_RAW_CSV --output-dir data/REFIT_NPY_MONTHLY --houses 2 3 5 7 15 20 --split-year 2014
python data/preprocess_refit.py --raw-dir data/REFIT_RAW_CSV --output-dir data/REFIT_NPY_MONTHLY --houses 2 3 5 7 15 20 --split-year 2015
```

Channel mappings and on-state thresholds are defined in `data/refit_metadata.py`. Windowing, chronological month splits, and fixed label-mask generation are implemented in `data/dataset.py`.

## Running experiments

To verify core model, partial OT, and FPR operations without REFIT data:

```bash
python scripts/smoke_test.py
```

From the repository root, run the REFIT 2014 main comparison (3 rolling folds x 3 seeds):

```bash
python scripts/run_experiment.py --config configs/main_2014.json --output-root results/main_2014
python scripts/evaluate.py --config configs/main_2014.json --input-root results/main_2014
```

Run the component ablations (complete core, no-FPR, and mean-prototype controls) under the same folds and seeds:

```bash
python scripts/run_experiment.py --config configs/ablation_2014.json --output-root results/ablation_2014
python scripts/evaluate.py --config configs/ablation_2014.json --input-root results/ablation_2014
```

Run the REFIT 2015 generalization audit:

```bash
python scripts/run_experiment.py --config configs/robustness_2015.json --output-root results/robustness_2015
python scripts/evaluate.py --config configs/robustness_2015.json --input-root results/robustness_2015
```

Add `--dry-run` to preview commands without executing, or `--folds eval_07 --seeds 42` to run a single fold-seed pair (note that `evaluate.py` expects the full run matrix). Training, calibration, and test calendar months are disjoint; decision thresholds are fitted on the calibration month only, and Event F1 merges consecutive positive windows with one-to-one matching at IoU >= 0.1.