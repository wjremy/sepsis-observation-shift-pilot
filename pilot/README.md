# Pilot paper: re-learning how a model reads testing

This folder holds the 4-page pilot paper (PhysioNet 2019 sepsis data only) and only the code and results it needs. The built paper is `paper/pilot_paper.pdf`.

## Contents

| File or folder | What it is |
|---|---|
| `paper/` | LaTeX source (`main.tex`, `bibliography.bib`, course style files), figures, `pilot_paper.pdf` |
| `paper/make_figures.py` | Builds Figures 1 and 2 and `numbers.json` from `analysis/` |
| `paper/paired_diffs.py` | Paired differences (ours minus each baseline) with t intervals, writes `paired_diffs.csv` |
| `e25_sepsis_fixes.py` | E25, the real hospital pair A and B: transfer without adaptation, the no-testing model, few-label adaptation (Table 2, right panels of Figure 2) |
| `e26_sepsis_imposed.py` | E26s, imposed testing policies with the SIRS signs hidden: mismatch loss per policy change and few-label adaptation (Figure 1, left panels of Figure 2, Table 1) |
| `e29_controls.py` | E29: rate-matched reversal, doubled rate, routine to selective, equal-size weight controls, assay shift (Figure 1, Table 1, limitations) |
| `e30_firstlayer.py` | E30: whole-first-layer fine-tuning (Table 1, Figure 2) |
| `build_data_cache.py` | Builds the hourly PhysioNet 2019 cache `../data/e16_cache.npz` from the raw download |
| `data_utils.py` | Loading the cache, scaling, model inputs, AUROC and AUPRC |
| `train_utils.py` | Tensors, batches, training with early stopping, prediction |
| `finetune_utils.py` | Drawing the few-label subsamples and fine-tuning a source model |
| `gru_baseline.py` | The GRU (with a `no_testing` option that zeros the testing inputs) |
| `cluster/` | Slurm jobs for the student cluster, one per experiment |
| `analysis/` | Result tables (`*_runs.csv`, `*_summary.json`) that the paper reads |
| `out/` | Where the cluster jobs write their logs (empty in git) |

`data_utils.py`, `train_utils.py` and `finetune_utils.py` are trimmed copies of the project's earlier experiment code: only the definitions used here, unchanged. The experiment scripts were stripped of arms the paper does not report (trust-dial models, training from scratch); smoke runs give the same rows as the original code for every kept arm. The result tables hold only the arms in the paper.

Designs and pre-set decision rules are in `../SPEC.md` (E25, E26s, E29, E30).

## Outside this folder

- `../data/e16_cache.npz`: the hourly PhysioNet 2019 data cache (26 MB, in git; PhysioNet 2019 is CC BY 4.0). To rebuild it, download the raw data with `python data/fetch_physionet2019.py`, then run `build_data_cache.py`.
- `../results/E25/models`, `../results/E26s/models`, `../results/E29`: the source and reference models (58 checkpoints, 22 MB, in git), so E29 and E30 can be rerun without retraining them. Fine-tuned models and prediction files are not kept.

## How to rerun

From the repository root:

```
python pilot/e30_firstlayer.py --smoke --device cpu   # quick local check (same for the other scripts)
sbatch pilot/cluster/e30.sh                          # full run on the cluster
python pilot/paper/make_figures.py                   # figures and numbers
python pilot/paper/paired_diffs.py
cd pilot/paper && latexmk -pdf main.tex
```

Order of the full runs: E25 (`e25.sh`), E26s (`e26s.sh`), E29, E30. E29 and E30 reuse the E25 and E26s source models in `../results/`; with the checkpoints from git, E29 part 2 and E30 can start directly.
