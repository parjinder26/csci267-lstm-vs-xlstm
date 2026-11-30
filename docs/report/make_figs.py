"""Figures for the report. Run from the repo root: python docs/report/make_figs.py"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 9, "font.family": "Helvetica", "axes.spines.top": False, "axes.spines.right": False})
COL = {"lstm": "#2c5d9e", "slstm": "#c46a12", "transformer": "#6b6b6b"}
NAME = {"lstm": "LSTM (baseline)", "slstm": "sLSTM (modification)", "transformer": "Transformer"}
FIG = "docs/report/figs/"

# 1. Learning curves
c = json.load(open("docs/report/curves.json"))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
for ax, fi in zip(axes, (0, 5)):
    for m in ("lstm", "slstm", "transformer"):
        d = c[f"{fi}_{m}"]
        ep = range(1, len(d["val"]) + 1)
        ax.plot(ep, d["val"], color=COL[m], lw=1.8, label=NAME[m] + " val")
        ax.plot(ep, d["train"], color=COL[m], lw=1, ls="--", alpha=.8)
    ax.set_title(f"Fold {fi + 1} (test {d['fold']})", fontsize=9)
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, [x.replace(" val", "") for x in l] + [], loc="lower center", ncol=3, frameon=False, fontsize=8)
fig.text(0.99, 0.02, "solid = validation, dashed = training", ha="right", fontsize=7, color="#555")
plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig(FIG + "curves.png", dpi=220); plt.close()

# 2. Per-seed test log loss
s = pd.read_csv("results/move_slstm_year/summary.csv", index_col="model")
r = pd.read_csv("results/move_slstm_year/results_by_seed.csv")
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for k, m in enumerate(("lstm", "slstm", "transformer")):
    v = r[r.model == m]
    ax.scatter([k] * len(v), v.test_log_loss, color=COL[m], s=28, zorder=3)
    ax.plot([k - .22, k + .22], [v.test_log_loss.mean()] * 2, color=COL[m], lw=2)
ls = r[r.model.isin(["lstm", "slstm"])].pivot(index="seed", columns="model", values="test_log_loss")
for seed, row in ls.iterrows():
    ax.plot([0, 1], [row["lstm"], row["slstm"]], color="#bbb", lw=.8, zorder=1)
ax.axhline(s.loc["logistic", "test_log_loss"], color="#2e7d4f", ls=":", lw=1.2)
ax.text(2.45, s.loc["logistic", "test_log_loss"], "logistic", color="#2e7d4f", fontsize=7, va="bottom", ha="right")
ax.set_xticks([0, 1, 2], ["LSTM", "sLSTM", "Transformer"]); ax.set_xlim(-.5, 2.5)
ax.set_ylabel("test log loss (lower is better)")
ax.set_title("Each dot = one seed; grey lines pair seeds", fontsize=8)
plt.tight_layout(); plt.savefig(FIG + "seeds.png", dpi=220); plt.close()

# 3. Net points after costs
order = ["random", "gbm", "lstm", "slstm", "transformer", "logistic"]
lab = {"random": "Random alerts", "gbm": "Boosted trees", "lstm": "LSTM", "slstm": "sLSTM", "transformer": "Transformer", "logistic": "Logistic"}
fig, ax = plt.subplots(figsize=(3.6, 2.7))
vals = s.loc[order, "points"]; err = s.loc[order, "points_std"].fillna(0)
colors = [COL.get(m, "#9aa7b8") for m in order]
ax.barh([lab[m] for m in order], vals, xerr=err, color=colors, error_kw={"lw": 1, "capsize": 3})
ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("net points after costs, 120 test days")
ax.set_title("Mean ± 1 SD over seeds", fontsize=8)
plt.tight_layout(); plt.savefig(FIG + "points.png", dpi=220); plt.close()
print("figures written")
