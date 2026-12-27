"""Homework 2 - currency choice: effect of the exchange rate on the USD returns, extreme values and regular days.
Responsible: member C. Supports the discussion of settings_hw2.CURRENCY = "USD" in the report (not a VaR model).

r_USD = r_CHF - dlog(USDCHF) (common.to_usd). The crash days are found in the data: the day of the largest fall of
dlog(USDCHF) (15/01/2015, end of the EUR/CHF floor at 1.20) and the next trading day. On the first one the Swiss stocks
fell in CHF but the franc appreciated by about 17% against the USD, so in USD one of the largest losses of the sample
becomes a gain. Which VaR models are affected: only those whose estimation window contains the crash, i.e. the
EXPANDING-window EVT models M06-M08 (var_evt.py); the 5-year rolling windows of the backtest (first one from about
October 2016) never contain it. To isolate the crash from the rest of the FX effect, three versions of the returns:
    CHF         returns in local currency
    USD         returns used by the pipeline (CURRENCY = "USD")
    USD_noshock USD returns with the FX change of the two crash days set to zero (on those days r = r_CHF, elsewhere USD)
Outputs (outputs/tables/currency/):
    C1_fx_crash.csv        r_CHF, dlog(USDCHF), r_USD on each of the two crash days, every series
    C2_loss_rank.csv       rank of the loss of the crash day among all daily losses of the sample, in CHF and USD
    C3_top_losses_<s>.csv  10 largest daily losses of EWP and SMI, CHF vs USD (dates and values)
    C4_evt_impact.csv      EVT on the expanding sample before the first backtest day: block maximum of the crash, GEV/GPD
                           shape, VaR of M06/M07/M08 in the three versions (difference USD - USD_noshock = effect of the crash)
    C4_summary.csv         mean and max over the series of that difference, every model and alpha
    C5_normal_days_<p>.csv the FX effect of EVERY day (crash days excluded): sd and 1%/5% quantiles in CHF and USD, share of
                           Var(r_USD) due to the FX terms (1 - Var CHF / Var USD), sd of dlog(USDCHF), corr(r_CHF, dlog FX),
                           share of days with |r_USD - r_CHF| > 0.5%; one file for
                           the estimation period (before BT_START) and one for the backtest period (descriptive, no forecast)
Figures (outputs/figures/currency/): FC0 overview, the starting point of the analysis (daily dlog(USDCHF) over the whole
sample: 15/01/2015 is the only large outlier), FC1 cumulative returns CHF vs USD,
FC2 rolling 1-year volatility (CHF, USD, FX).
Course references: block maxima, extremal index, GEV and GPD tail estimators [slides 6_qrm_05_EVT p.19, 48-51, 67-68]
(the same functions as var_evt.py); expanding window [slides 8_qrm_09_14_MC p.78].

    python currency_effect.py
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import genextreme
from settings_hw2 import *
from common import load_index, load_fx, backtest_dates, ensure_dirs, sample_quantile
from var_evt import block_maxima, extremal_index, fit_gev, fit_gpd, var_gpd   # same EVT estimators as M06-M08

warnings.filterwarnings("ignore")
OUT = os.path.join(TABLE_DIR, "currency")
FIG = os.path.join(FIG_DIR, "currency")
TOP_SERIES = [EWP, INDEX_NAME]                               # series of table C3


def returns_three_ways():
    """Daily log returns in % of stocks, EWP and index in CHF, USD and USD without the FX change of the crash days.
    Same construction as common.load_returns (EWP = mean of the 16 stock log returns), without the currency switch.
    Returns (returns, dlog(USDCHF), crash days): the day of the largest fall of dlog(USDCHF) and the next trading day."""
    r = pd.read_csv(RET_FILE, index_col=0, parse_dates=True).sort_index()
    stocks = list(RIC_TO_NAME.values())
    r = r.rename(columns=RIC_TO_NAME)[stocks]
    ix = load_index()
    if ix is not None:
        r = r.join(ix, how="inner")
    fx = load_fx()
    s = fx.reindex(fx.index.union(r.index)).ffill().reindex(r.index)   # FX close on each return day (as common.to_usd)
    dfx = 100 * np.log(s).diff()                             # dlog(USDCHF) in %, same interval as each return
    ok = dfx.notna()
    chf, dfx = r[ok], dfx[ok]
    i = dfx.index.get_loc(dfx.idxmin())                      # day of the largest fall of USD/CHF (largest appreciation of the franc)
    days = dfx.index[i:i + 2]                                # crash day and the next trading day
    dfx_no = dfx.where(~dfx.index.isin(days), 0.0)           # FX change of the crash days removed
    out = {"CHF": chf, "USD": chf.sub(dfx, axis=0), "USD_noshock": chf.sub(dfx_no, axis=0)}
    for v in out.values():
        v.insert(len(stocks), EWP, v[stocks].mean(axis=1))   # EWP rebuilt in each currency
    return out, dfx, days


def evt_first_day(L, a):
    """M06, M07, M08 loss quantiles (as return VaR, negative) on the expanding sample L, as in var_evt.run_series."""
    pg = fit_gev(block_maxima(L))
    theta = extremal_index(L, u_q=1 - a)                     # threshold u = 1 - alpha, as var_evt.run_series
    u = sample_quantile(L, GPD_U_Q)
    xi, beta = fit_gpd(L, u)
    p = 1 - a
    return {"gev_xi": -pg[0], "theta": theta, "gpd_xi": xi,
            "M06": -genextreme.ppf(p ** BLOCK, *pg), "M07": -genextreme.ppf(p ** (BLOCK * theta), *pg),
            "M08": -var_gpd(u, xi, beta, len(L), int((L > u).sum()), a)}


def normal_days(R, dfx, crash, period):
    """C5: the FX effect of every day, crash days excluded, on one period: "estimation" (before BT_START, the sample
    the models see at the start of the backtest) or "backtest" (BT_START - BT_END). r_USD = r_CHF - dlog FX, so
    Var(r_USD) = Var(r_CHF) + Var(dlog FX) - 2 Cov(r_CHF, dlog FX)."""
    days = dfx.index < BT_START if period == "estimation" else (dfx.index >= BT_START) & (dfx.index <= BT_END)
    keep = days & ~dfx.index.isin(crash)
    d = dfx[keep]
    rows = {}
    for n in R["CHF"].columns:
        c, u = R["CHF"][n][keep], R["USD"][n][keep]
        rows[n] = {"sd_CHF": c.std(), "sd_USD": u.std(), "FX_share": 1 - c.var() / u.var(),   # share of Var(r_USD) due to the FX terms
                   "sd_dlogFX": d.std(), "corr_CHF_dlogFX": c.corr(d),
                   "q01_CHF": c.quantile(0.01), "q01_USD": u.quantile(0.01), "q05_CHF": c.quantile(0.05), "q05_USD": u.quantile(0.05),
                   "share_absdiff_gt_0.5": (d.abs() > 0.5).mean()}
    return pd.DataFrame(rows).T


def plots(R, dfx, crash):
    """FC0, FC1, FC2 (see the docstring of the module)."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(dfx, color="0.4", lw=0.5)
    ax.scatter(crash, dfx.loc[crash], color="tab:red", s=18, zorder=3, label=" and ".join(f"{d:%d/%m/%Y}" for d in crash))
    ax.annotate(f"{dfx.loc[crash[0]]:.1f}%", (crash[0], dfx.loc[crash[0]]), xytext=(15, 0), textcoords="offset points", fontsize=8)
    ax.set_title("Daily dlog(USDCHF) (%)", fontsize=9); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "FC0_overview_fx.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for k, n in enumerate([EWP, INDEX_NAME]):
        if n not in R["CHF"]:
            continue
        for cur, c in (("CHF", "tab:red"), ("USD", "tab:blue")):
            ax[k].plot(R[cur][n].cumsum(), color=c, lw=0.9, label=f"{n} in {cur}")
        ax[k].axvline(crash[0], color="k", ls="--", lw=0.8, label=f"{crash[0]:%d/%m/%Y}: end of the EUR/CHF floor")
        ax[k].set_title(f"{n}: cumulative log return (%)", fontsize=9); ax[k].legend(fontsize=8); ax[k].grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "FC1_cumulative_returns.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    vol = lambda x: x.rolling(252).std() * np.sqrt(252)      # rolling 1-year volatility, annualised
    ax.plot(vol(R["CHF"][EWP]), color="tab:red", lw=0.9, label="EWP in CHF")
    ax.plot(vol(R["USD"][EWP]), color="tab:blue", lw=0.9, label="EWP in USD")
    ax.plot(vol(dfx), color="0.4", lw=0.9, label="dlog(USDCHF)")
    ax.axvline(crash[0], color="k", ls="--", lw=0.8)
    ax.set_title("Rolling 1-year volatility (annualised, %)", fontsize=9); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "FC2_rolling_volatility.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    ensure_dirs(); os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    R, dfx, crash = returns_three_ways()
    series = list(R["CHF"].columns)
    t1 = backtest_dates(R["USD"])[0]                         # first backtest day
    first_roll = R["USD"].index[R["USD"].index < t1][-W_ROLL]
    print(f"first backtest day {t1.date()}: its rolling window of {W_ROLL} days starts on {first_roll.date()} (after the crash of {crash[0].date()})")

    # C1: the FX crash found in the data, then the returns of the two crash days in CHF and USD, day by day
    big = dfx.abs().nlargest(2)                              # two largest FX moves of the sample (in absolute value)
    print(f"largest dlog(USDCHF): {dfx[big.index[0]]:.2f}% on {big.index[0].date()}; "
          f"second largest: {dfx[big.index[1]]:.2f}% on {big.index[1].date()}")
    c1 = {n: {f"{k}_{d.date()}": x for d in crash
              for k, x in (("CHF", R["CHF"].loc[d, n]), ("dlogFX", dfx.loc[d]), ("USD", R["USD"].loc[d, n]))} for n in series}
    c1 = pd.DataFrame(c1).T
    c1.round(3).to_csv(os.path.join(OUT, "C1_fx_crash.csv"), index_label="series")

    # C2: rank of the loss of the crash day among all daily losses (1 = largest loss of the sample)
    c2 = {}
    for n in series:
        row = {}
        for cur in ("CHF", "USD"):
            L = -R[cur][n].dropna()
            row[f"loss_{cur}"] = L.loc[crash[0]]
            row[f"rank_{cur}"] = int((L > L.loc[crash[0]]).sum() + 1)
        row["n_days"] = len(R["CHF"][n].dropna())
        c2[n] = row
    c2 = pd.DataFrame(c2).T
    c2.to_csv(os.path.join(OUT, "C2_loss_rank.csv"), index_label="series")

    # C3: 10 largest daily losses of EWP and index, CHF vs USD
    for n in [s for s in TOP_SERIES if s in series]:
        top = {cur: (-R[cur][n]).nlargest(10) for cur in ("CHF", "USD")}
        pd.DataFrame({"date_CHF": top["CHF"].index.date, "loss_CHF": top["CHF"].values.round(3),
                      "date_USD": top["USD"].index.date, "loss_USD": top["USD"].values.round(3)},
                     index=pd.RangeIndex(1, 11, name="rank")).to_csv(os.path.join(OUT, f"C3_top_losses_{n}.csv"))

    # C4: EVT on the expanding sample before the first backtest day, three versions of the returns
    c4 = []
    for n in series:
        for cur in ("CHF", "USD", "USD_noshock"):
            L = -R[cur][n].dropna()
            L = L[L.index < t1]                              # expanding window of the first backtest day
            blocks = len(L) // BLOCK                         # same blocks as block_maxima: the oldest incomplete block dropped
            Lb = L.iloc[-blocks * BLOCK:]
            k = Lb.index.get_indexer([crash[0]])[0] // BLOCK      # block that contains the crash day
            row = {"series": n, "currency": cur, "block_max_crash": Lb.values[k * BLOCK:(k + 1) * BLOCK].max()}
            for a in ALPHAS:
                e = evt_first_day(L.values, a)
                row.update({"gev_xi": e["gev_xi"], f"theta_{a}": e["theta"], "gpd_xi": e["gpd_xi"]})   # theta depends on alpha (u = 1 - alpha)
                row.update({f"{m}_{a}": e[m] for m in ("M06", "M07", "M08")})
            c4.append(row)
    c4 = pd.DataFrame(c4)
    c4.round(4).to_csv(os.path.join(OUT, "C4_evt_impact.csv"), index=False)

    # summary on screen: EWP and index
    for n in [s for s in TOP_SERIES if s in series]:
        print(f"\n  {n}: {crash[0].date()} return {c1.loc[n, f'CHF_{crash[0].date()}']:.2f}% in CHF, {c1.loc[n, f'USD_{crash[0].date()}']:.2f}% in USD; "
              f"loss rank {int(c2.loc[n, 'rank_CHF'])} in CHF, {int(c2.loc[n, 'rank_USD'])} in USD (of {int(c2.loc[n, 'n_days'])} days)")
        print(c4[c4.series == n].drop(columns="series").set_index("currency").round(3).to_string())
    v = c4.set_index(["series", "currency"])[[f"{m}_{a}" for a in ALPHAS for m in ("M06", "M07", "M08")]]
    c4s = (v.xs("USD", level=1) - v.xs("USD_noshock", level=1)).agg(["mean", "max"])   # effect of the crash days on the VaR, over the series
    c4s.round(4).to_csv(os.path.join(OUT, "C4_summary.csv"), index_label="stat")
    print(f"\n  effect of the crash days on the VaR of the first backtest day (USD - USD_noshock, % points), over the {len(series)} series:")
    print(c4s.round(3).to_string())

    # C5: FX effect of every day
    for period in ("estimation", "backtest"):
        c5 = normal_days(R, dfx, crash, period)
        c5.round(4).to_csv(os.path.join(OUT, f"C5_normal_days_{period}.csv"), index_label="series")
        print(f"\n  every day, {period} period (crash days excluded): sd and 1% quantile in CHF and USD")
        print(c5.loc[[s for s in TOP_SERIES if s in c5.index], ["sd_CHF", "sd_USD", "corr_CHF_dlogFX", "q01_CHF", "q01_USD"]].round(3).to_string())

    plots(R, dfx, crash)
    print(f"\n  tables written in {OUT}, figures in {FIG}")
