"""Why the GARCH persistence of SMB falls in Jul-Sep 2025: the days of Jul-Sep 2020 leave the rolling window.
    python smb_window_check.py"""
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from settings_hw2 import *
from common import backtest_dates
import garch_core as gc
from var_factors import joint_data

stocks, F, r = joint_data()
smb = stocks.join(F, how="inner")["SMB"]
win = lambda t: smb[smb.index < t].iloc[-W_ROLL:]            # Stage A window of day t
t1 = pd.read_csv(f"{OUT_DIR}/params/factors/factor_models.csv", index_col=0, parse_dates=True)["persist_SMB"].diff().idxmin()   # day of the fall
dates = backtest_dates(r); t0 = dates[dates >= t1 - pd.DateOffset(months=3)][0]   # first backtest day three months before
th, warm, ab = None, {}, {}
for t in dates:                                              # warm start as in stage_a: estimate of the previous day
    warm[t] = th
    th = gc.fit(win(t).values, "normal", th, gjr=False)
    ab[t] = th[3], th[5]                                     # alpha and beta of day t (stage_a saves only their sum)
ab = pd.DataFrame(ab, index=["alpha", "beta"]).T
A, D = win(t0), win(t1)
leave, enter = A[A.index < D.index[0]], D[D.index > A.index[-1]]
for name, x, s in (("A before", A, warm[t0]), ("B = A - leave", A.drop(leave.index), warm[t0]),
                   ("C = A + enter", pd.concat([A, enter]), warm[t0]), ("D after", D, warm[t1])):
    th = gc.fit(x.values, "normal", s, gjr=False)
    print(f"{name:14s} {x.index[0].date()} - {x.index[-1].date()}  alpha+beta = {th[3] + th[5]:.3f}")

v = smb["2016":].rolling(21).std()
plt.figure(figsize=(9, 3)); plt.plot(v, label="SMB, 21-day volatility")
plt.axvspan(leave.index[0], leave.index[-1], color="red", alpha=0.3, label="leave the window")
plt.axvspan(enter.index[0], enter.index[-1], color="green", alpha=0.3, label="enter the window")
plt.legend(); plt.tight_layout(); plt.savefig(f"{FIG_DIR}/FS1_smb_volatility.png", dpi=150)

fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)   # alpha and beta of SMB in 2025-2026, as in stage_a
for a, c in zip(ax, ab):
    a.plot(ab.loc["2025":, c]); a.set_ylabel(c)
    a.axvspan(t0, t1, color="red", alpha=0.3, label=f"tail leaves ({leave.index[0]:%d/%m}-{leave.index[-1]:%d/%m/%Y})")
ax[0].legend(fontsize=8); ax[0].set_title("SMB, AR(1)-GARCH(1,1) estimated every day (warm start as in stage_a)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/FS2_smb_alpha_beta.png", dpi=150)
