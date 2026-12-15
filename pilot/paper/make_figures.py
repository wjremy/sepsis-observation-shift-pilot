"""Figures and numbers for the pilot paper (E25 real pair, E26s/E29 imposed policies, E30 first layer)."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                     "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6})
numbers = {}

# ---------- Figure 1: mismatch loss per kind of policy change (strong informativeness) ----------
s = pd.read_csv(ROOT / "analysis/e26s_runs.csv").rename(columns={"eval": "ev"})
e29 = pd.read_csv(ROOT / "analysis/e29_runs.csv").rename(columns={"eval": "ev"})


def mismatch(df, cond, a_arm="gru_A"):
    q = df[(df.part == 1) & (df.condition == cond) & (df.ev == "B_test")]
    a = q[q.arm == a_arm].groupby("seed").AUROC.mean()
    b = q[q.arm == "gru_B"].groupby("seed").AUROC.mean()
    return (b - a).dropna()


bars = [("same", mismatch(s, "strong_same")),
        ("rate\n$\\times$0.5", mismatch(s, "strong_rate")),
        ("rate\n$\\times$2", mismatch(e29, "strong_rate_double")),
        ("selective\n$\\to$\nroutine", mismatch(s, "strong_uninformative")),
        ("routine\n$\\to$\nselective",mismatch(e29, "routine_to_selective", "gru_A_prime")),
        ("reversed,\nsame rate", mismatch(e29, "strong_flipped_ratematched")),
        ("reversed,\nmore tests", mismatch(s, "strong_flipped"))]
numbers["fig1"] = {k.replace("\n", " "): {"mean": float(v.mean()), "seeds": v.round(4).tolist()} for k, v in bars}
fig, ax = plt.subplots(figsize=(3.25, 1.6))
for i, (lab, v) in enumerate(bars):
    rev = lab.startswith("reversed")
    ax.bar(i, v.mean(), 0.6, color="#08519c" if rev else "#9ecae1")
    m = v.mean()  # whiskers span the two seeds (min to max)
    ax.errorbar(i, m, yerr=[[m - v.min()], [v.max() - m]], fmt="none",
                ecolor="black", elinewidth=0.6, capsize=2, capthick=0.6)
ax.axhline(0, color="black", lw=0.5)
ax.axhline(0.01, color="grey", lw=0.5, ls=":")
ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=5)
ax.set_ylabel("mismatch loss (AUROC)")
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_mismatch.pdf")

# ---------- Figure 2: share of the gap recovered ----------
e30_path = ROOT / "analysis/e30_runs.csv"
e30 = pd.read_csv(e30_path) if e30_path.exists() else None


def best_of(mn, arms):
    """Per k, the better (higher mean) of two learning-rate variants."""
    have = [a for a in arms if a in mn.index]
    return mn.loc[have].max(axis=0) if have else None


settings = {}
for c, title in [("strong_flipped", "Imposed reversal (strong)"), ("moderate_flipped", "Imposed reversal (moderate)")]:
    q1 = s[(s.part == 1) & (s.condition == c) & (s.ev == "B_test")]
    ga, gb = q1[q1.arm == "gru_A"].AUROC.mean(), q1[q1.arm == "gru_B"].AUROC.mean()
    q2 = s[(s.part == 2) & (s.condition == c)]
    if e30 is not None:
        q2 = pd.concat([q2, e30[e30.setting == c]])
    settings[title] = (q2.groupby(["arm", "k"]).AUROC.mean().unstack(), ga, gb)
r = pd.read_csv(ROOT / "analysis/e25_runs.csv")
for dr, title in [("A_to_B", "Real pair, A $\\to$ B"), ("B_to_A", "Real pair, B $\\to$ A")]:
    q1 = r[(r.direction == dr) & (r.part == 1)]
    ga, gb = q1[q1.arm == "gru_target_test"].AUROC.mean(), q1[q1.arm == "target_gru_target_test"].AUROC.mean()
    q2 = r[(r.direction == dr) & (r.part == 2)]
    if e30 is not None:
        q2 = pd.concat([q2, e30[e30.setting == dr]])
    settings[title] = (q2.groupby(["arm", "k"]).AUROC.mean().unstack(), ga, gb)
    numbers[f"real_{dr}_part1"] = q1.groupby("arm").AUROC.mean().to_dict()

LINES = [("ours", ["ft_testing_k"], "testing weights (ours)", "#1f5fa8", "-"),
         ("first", ["ft_firstlayer_k", "ft_firstlayer_lr10_k"], "whole first layer", "#6a3d9a", "--"),
         ("full", ["ft_full_k", "ft_full_lr1_k"], "full fine-tuning", "#c0504d", "-"),
         ("out", ["ft_out_k"], "output layer", "#7f7f7f", "-"),
         ("values", ["ft_values_k"], "value weights", "#e3a33b", "-")]
numbers["shares"] = {}
fig, axes = plt.subplots(1, 4, figsize=(6.75, 1.95), sharey=True)
for ax, (title, (mn, ga, gb)) in zip(axes, settings.items()):
    numbers["shares"][title] = {"source": ga, "reference": gb, "gap": gb - ga}
    for key, arms, lab, colr, ls in LINES:
        v = best_of(mn, arms)
        if v is None:
            continue
        sh = (v - ga) / (gb - ga)
        numbers["shares"][title][key] = sh.round(3).to_dict()
        ax.plot(sh.index, sh.values, ls, color=colr, marker="o", ms=2.5, lw=1, label=lab)
    ax.axhline(0, color="black", lw=0.5)
    ax.axhline(1, color="black", lw=0.5, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200], ["25", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_title(f"{title}\n(gap {gb - ga:.3f} AUROC)")
    ax.set_xlabel("septic patients at B")
    ax.set_ylim(-0.3, 1.1)
axes[0].set_ylabel("share of gap recovered")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
fig.tight_layout(pad=0.3, rect=(0, 0.09, 1, 1))
fig.savefig(OUT / "fig_recovery.pdf")

(OUT / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
print(json.dumps(numbers["fig1"], indent=0))
for t, v in numbers["shares"].items():
    print(t, {k: v[k] for k in v if k not in ("source", "reference")})
