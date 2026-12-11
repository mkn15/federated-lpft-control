# Federated LP-FT vs a compute-matched local control (PneumoniaMNIST, OCTMNIST)

Code for the paper "Does Federation Help? Federated Linear-Probe-Then-Fine-Tune Against a Compute-Matched Local Control on Label-Skewed Medical Images".

## Contents
- `fl.py, fl2.py, fl3.py, fl4.py, fl5.py` – federated training, LP-FT stage 2 (`fl4.py`), baselines (FedProx, FedBN, FedU, MOCHA head-only port, Local) and Dirichlet partitioning (`fl.py: _dirichlet`).
- `real_run.py` – MedMNIST loading (training split only, 28x28 resized to 64x64), federation construction, evaluation.
- `colab_run.py` – driver: stages `tune`, `final`, `sweep` (report). Resumable; appends to jsonl files.
- `majority.py` – global and per-client majority-class baselines for the same final seeds.
- `pla_colab_single_v13.py` – single self-contained Colab file (embeds all modules); runs tune + final for one dataset over pools 1000/2500/4700 and saves to Google Drive.
- `build/make_single_v13.py` – script that generates the single file.
- `analysis/paired_stats.py` – paired 95% t-intervals and the size-dependence statistic from the result files.

## Install
```
pip install -r requirements.txt
```
MedMNIST data and the ImageNet weights for EfficientNet-B0 are downloaded on first use (internet needed). A GPU is recommended.

## Reproduce one dataset and one pool
Settings used in the paper (alpha 0.2, strict feasibility, 10 clients, 10 rounds, tuning seeds 100-105 with 2 used, final seeds 60-89):
```
python colab_run.py tune  --dataset octmnist --scenario label --pool 1000 --nc 4 --n_final 10 --out sweep_p1000 \
  --pretrained --device cuda --alpha 0.2 --strict_alpha --img 64 --rounds 10 --n_tune 2 --tune_seeds 100,101,102,103,104,105 \
  --final_seeds 60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89 \
  --lr1 0.003,0.01,0.03 --lrs 0.002,0.005,0.01 --mus 0.001,0.01,0.1 --Lk_u 0.01,0.03,0.1 --Lk_m 2,5,10 --max_ext 2 --bn train
python colab_run.py final  ...same arguments...
```
Use `--dataset pneumoniamnist --nc 2` for PneumoniaMNIST. Pool 4700 used `--n_final 5`. The primary analysis uses the first 5 feasible final seeds per pool; seeds whose Dirichlet draw is infeasible at alpha 0.2 are skipped.

Easier: upload `pla_colab_single_v13.py` to Colab (T4 GPU), mount Drive, set `ONLY = [1000]` (then `[2500]`, `[4700]`) and run it with `exec(open(file).read())`. Set `DATASET, SCENARIO, NC` at the top for the dataset (`octmnist`, 4 / `pneumoniamnist`, 2).

## Analyse
```
python analysis/paired_stats.py RESULTS_DIR octmnist
python analysis/paired_stats.py RESULTS_DIR pneumoniamnist
```

## Notes
- Tuning is on client validation data only; the validation sets are tiny, so tuning is not bit-reproducible and the chosen hyper-parameters can change between tuning runs (see the paper's limitations).
- The majority-class baselines are computed by `majority.py` from the final-seed files.
- Released under the MIT licence (see `LICENSE`).
