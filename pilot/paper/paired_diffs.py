"""Paired differences against the better full fine-tuning per k, with t intervals."""
from pathlib import Path
import json
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent
rows = []
def add(name, q):
    for k in sorted(q.k.unique()):
        qk = q[q.k == k]
        piv = qk.pivot_table(index=["seed", "draw"], columns="arm", values="AUROC")
        full = max(["ft_full_k", "ft_full_lr1_k"], key=lambda a: piv[a].mean())
        for other in [full, "ft_out_k", "ft_values_k"]:
            d = (piv["ft_testing_k"] - piv[other]).dropna()
            m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            h = stats.t.ppf(0.975, len(d) - 1) * se
            rows.append(dict(setting=name, k=int(k), vs=other, diff=m, lo=m - h, hi=m + h, wins=int((d > 0).sum()), n=len(d)))
d = pd.read_csv(ROOT / "analysis/e26s_runs.csv")
for c in ["strong_flipped", "moderate_flipped"]:
    add(f"aug_{c}", d[(d.part == 2) & (d.condition == c)])
r = pd.read_csv(ROOT / "analysis/e25_runs.csv")
for dr in ["A_to_B", "B_to_A"]:
    add(f"real_{dr}", r[(r.part == 2) & (r.direction == dr)])
t = pd.DataFrame(rows)
t.to_csv(Path(__file__).parent / "paired_diffs.csv", index=False)
print(t.round(3).to_string(index=False))
