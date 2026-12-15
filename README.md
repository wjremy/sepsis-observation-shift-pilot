# Re-learning how a model reads testing: few-label adaptation of sepsis models to observation shift

Wesley Remy, ETH Zurich, 2026.

A pilot study I set up and ran on my own ahead of a group project on deep time-series models under observation shift (ETH Zurich Deep Learning course, Fall 2026). The paper is [pilot/paper/pilot_paper.pdf](pilot/paper/pilot_paper.pdf).

Clinical time-series models learn from whether and when tests are ordered. That testing pattern reflects the habits of the hospital that supplied the training data, and it changes at a new hospital. We impose testing policies on real sepsis records (PhysioNet 2019), hide the clinical signs that drive testing, and compare with a model trained on the new policy, which isolates the loss caused by misreading the pattern. Changing how often tests are ordered costs a GRU at most 0.004 AUROC; reversing which patients are tested costs up to 0.036. Re-learning only the first-layer weights that read the measurement indicators and the time since each last measurement recovers 68% of that loss with 100 septic patients from the new hospital, against 44% for full fine-tuning. Between the two real hospitals in the data, it recovers 61% of the gap from A to B, against 29% for full fine-tuning.

## Layout

| Path | Contents |
|---|---|
| [pilot/](pilot/) | Experiment code, cluster jobs, result tables and the paper. Start with [pilot/README.md](pilot/README.md) |
| [SPEC.md](SPEC.md) | Designs and pre-set decision rules of the experiments in the paper (E25, E26s, E29, E30) |
| `data/` | The hourly PhysioNet 2019 cache used by every experiment, and the download script for the raw data |
| `results/` | Source and reference model checkpoints, so the later experiments can be rerun without retraining |

## Quick check

Python 3.11 with PyTorch, NumPy, pandas and scikit-learn. From the repository root:

```
python pilot/e30_firstlayer.py --smoke --device cpu
```

## Data

PhysioNet/Computing in Cardiology Challenge 2019 (Reyna et al., Critical Care Medicine 2020), open access under CC BY 4.0: https://physionet.org/content/challenge-2019/1.0.0/. `data/e16_cache.npz` is derived from it.
