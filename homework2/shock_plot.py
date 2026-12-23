"""Homework 2, Point 1 (comment) - figure F1.2: violations of the 1% VaR (model 11, AG-FHS) split by type of shock.
Responsible: member B. Run AFTER var_plots.py: it reads tables/var_dynamics/V3_local_global_0.01.csv.
Output: figures/F1.2_shocks_0.01.png
    python shock_plot.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from settings_hw2 import TABLE_DIR, FIG_DIR

ALPHA, MODEL = 0.01, "M11_AG_HS"
TYPES = {"LOCAL": ("Local (1-2 stocks)", "#9ecae1"), "INDEX-ONLY": ("Index only", "#bdbdbd"),       # type -> (label, colour)
         "SECTOR/MIXED": ("Sector / mixed", "#fdae6b"), "GLOBAL": ("Global", "#b2182b")}

if __name__ == "__main__":
    v = pd.read_csv(os.path.join(TABLE_DIR, "var_dynamics", f"V3_local_global_{ALPHA}.csv"), header=[0, 1], index_col=0)[MODEL]
    v = v[list(TYPES)]
    stocks = v.drop(index=["EWP", "SMI"])
    order = stocks.assign(share=stocks["GLOBAL"] / stocks.sum(axis=1)).sort_values("share").index   # by share of global violations
    names = ["SMI", "EWP"] + list(order)                             # barh draws from the bottom
    pos = [0, 1] + [i + 2.6 for i in range(len(order))]              # gap between the two aggregates and the stocks
    fig, ax = plt.subplots(figsize=(9, 5.6))
    left = pd.Series(0.0, index=names)
    for t, (lab, col) in TYPES.items():
        w = v.loc[names, t]
        ax.barh(pos, w, left=left.values, color=col, label=lab, edgecolor="white", height=0.78)
        for p, x, l in zip(pos, w, left):                            # number of violations inside every segment
            if x > 0:
                ax.text(l + x / 2, p, int(x), ha="center", va="center", fontsize=9, color="white" if t == "GLOBAL" else "black")
        left += w
    ax.axvline(12.56, color="black", ls="--", lw=1, label="expected (12.6)")   # 1% of 1,256 days
    ax.set_yticks(pos); ax.set_yticklabels(names)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel("violations of the 1% VaR")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, f"F1.2_shocks_{ALPHA}.png"), dpi=200); plt.close(fig)
    print("  figure F1.2 done")
