"""Homework 2 - currency choice: effect of the SNB shock of 15/01/2015 (end of the EUR/CHF floor) on the USD returns.
Responsible: member C. Supports the discussion of settings_hw2.CURRENCY = "USD" in the report (not a VaR model).

On 15-16/01/2015 the Swiss stocks fell in CHF, but the franc appreciated by about 15-20% against the USD on the same
days: r_USD = r_CHF - dlog(USDCHF) (common.to_usd), so in USD one of the largest losses of the sample becomes a gain.
Which VaR models are affected: only those whose estimation window contains January 2015, i.e. the EXPANDING-window
EVT models M06-M08 (var_evt.py); the 5-year rolling windows of the backtest (first one from about October 2016) never
contain it. To isolate the SNB days from the rest of the FX effect, three versions of the returns are compared:
    CHF       returns in local currency
    USD       returns used by the pipeline (CURRENCY = "USD")
    USD_noSNB USD returns with the FX change of 15-16/01/2015 set to zero (on those days r = r_CHF, elsewhere USD)
Outputs (outputs/tables/currency/):
    C1_snb_days.csv        r_CHF, dlog(USDCHF), r_USD on 15/01, 16/01 and their sum, every series
    C2_loss_rank.csv       rank of the 15/01 loss among all daily losses of the sample, in CHF and USD
    C3_top_losses_<s>.csv  10 largest daily losses of EWP and SMI, CHF vs USD (dates and values)
    C4_evt_impact.csv      EVT on the expanding sample before the first backtest day: January 2015 block maximum, GEV/GPD
                           shape, VaR of M06/M07/M08 in the three versions (difference USD - USD_noSNB = effect of the shock)
    C5_normal_days_<p>.csv the FX effect of EVERY day (SNB days excluded): sd and 1%/5% quantiles in CHF and USD, sd of
                           dlog(USDCHF), corr(r_CHF, dlog FX), share of days with |r_USD - r_CHF| > 0.5%; one file for
                           the estimation period (before BT_START) and one for the backtest period (descriptive, no forecast)
    C6_mapping_currency.csv  what if the factors had been converted to CHF: mapping of Stage A with stocks and factors in
                           USD (pipeline) or in CHF; averages over the backtest days of market beta, intercept and s2_eta
    C7_var_currency.csv    VaR of models M16-M22 in USD (pipeline outputs) and in CHF (var_factors.stage_a and stage_b run
                           once on stocks and factors in CHF, ~14 minutes, saved in outputs/currency/CHF/), each backtested
                           on the returns in its own currency with the tests of backtest_var.py: hit rate, UC, CC, DQ,
                           Berkowitz tail p-values (comparable across currencies), tick loss and its rank among the models
                           (comparable only within a currency: does the ranking of the models change with the currency?)
Factors in CHF: the four long-short factors (SMB, HML, RMW, CMA) are differences of two returns in the same currency,
so the FX change cancels; only the market factor changes. The CHF risk-free rate is not in the data: it is set to 0
(CHF rates between -0.75% and 1.75% a year in the sample: at most ~0.007% a day, and it enters only the intercepts).
Figures (outputs/figures/currency/): FC1 cumulative returns CHF vs USD, FC2 rolling 1-year volatility (CHF, USD, FX),
FC3 1% VaR of M17 in USD and in CHF for EWP, FC4 market beta and s2_eta of the EWP mapping in USD and in CHF.
Course references: block maxima, extremal index, GEV and GPD tail estimators [slides 6_qrm_05_EVT p.19, 48-51, 67-68]
(the same functions as var_evt.py); expanding window [slides 8_qrm_09_14_MC p.78]; Kupiec test [slides 8_qrm_09_14_MC p.89-90].

    python currency_effect.py
"""
import os, time, warnings
from functools import partial
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import genextreme
from settings_hw2 import *
from common import load_index, load_fx, backtest_dates, ensure_dirs, sample_quantile, run_parallel
from var_evt import block_maxima, extremal_index, fit_gev, fit_gpd, var_gpd   # same EVT estimators as M06-M08
from var_factors import load_factors, stage_a, stage_b, out_dirs, FACTORS   # the same factors and Stages A-B (M16-M22) of the pipeline
import tests_lib as tl

warnings.filterwarnings("ignore")
SNB_DAYS = pd.to_datetime(["2015-01-15", "2015-01-16"])     # announcement day (10:30 CET) and the following day
OUT = os.path.join(TABLE_DIR, "currency")
FIG = os.path.join(FIG_DIR, "currency")
MODELS_C7 = ["M16_CCC_N", "M17_DCC_N", "M18_CCC_FHS", "M19_DCC_FHS", "M21_X_SKT", "M22_X_SKT_ETA"]   # factor models of Stages A-B, in the two currencies
TOP_SERIES = [EWP, INDEX_NAME]                               # series of table C3


def returns_three_ways():
    """Daily log returns in % of stocks, EWP and index in CHF, USD and USD without the FX change of the SNB days.
    Same construction as common.load_returns (EWP = mean of the 16 stock log returns), without the currency switch."""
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
    dfx_no = dfx.where(~dfx.index.isin(SNB_DAYS), 0.0)       # FX change of the SNB days removed
    out = {"CHF": chf, "USD": chf.sub(dfx, axis=0), "USD_noSNB": chf.sub(dfx_no, axis=0)}
    for v in out.values():
        v.insert(len(stocks), EWP, v[stocks].mean(axis=1))   # EWP rebuilt in each currency
    return out, dfx


def evt_first_day(L, a):
    """M06, M07, M08 loss quantiles (as return VaR, negative) on the expanding sample L, as in var_evt.run_series."""
    pg = fit_gev(block_maxima(L))
    theta = extremal_index(L)
    u = sample_quantile(L, GPD_U_Q)
    xi, beta = fit_gpd(L, u)
    p = 1 - a
    return {"gev_xi": -pg[0], "theta": theta, "gpd_xi": xi,
            "M06": -genextreme.ppf(p ** BLOCK, *pg), "M07": -genextreme.ppf(p ** (BLOCK * theta), *pg),
            "M08": -var_gpd(u, xi, beta, len(L), int((L > u).sum()), a)}


def normal_days(R, dfx, period):
    """C5: the FX effect of every day, SNB days excluded, on one period: "estimation" (before BT_START, the sample
    the models see at the start of the backtest) or "backtest" (BT_START - BT_END). r_USD = r_CHF - dlog FX, so
    Var(r_USD) = Var(r_CHF) + Var(dlog FX) - 2 Cov(r_CHF, dlog FX)."""
    days = dfx.index < BT_START if period == "estimation" else (dfx.index >= BT_START) & (dfx.index <= BT_END)
    keep = days & ~dfx.index.isin(SNB_DAYS)
    d = dfx[keep]
    rows = {}
    for n in R["CHF"].columns:
        c, u = R["CHF"][n][keep], R["USD"][n][keep]
        rows[n] = {"sd_CHF": c.std(), "sd_USD": u.std(), "sd_dlogFX": d.std(), "corr_CHF_dlogFX": c.corr(d),
                   "q01_CHF": c.quantile(0.01), "q01_USD": u.quantile(0.01), "q05_CHF": c.quantile(0.05), "q05_USD": u.quantile(0.05),
                   "share_absdiff_gt_0.5": (d.abs() > 0.5).mean()}
    return pd.DataFrame(rows).T


def factors_in(cur, dfx):
    """Fama-French factors and risk-free rate in `cur`. USD: as published. CHF: SMB, HML, RMW, CMA are long-short in one
    currency, so the FX change cancels and they are unchanged; the market return is converted (r_CHF = r_USD + dlog FX,
    the inverse of common.to_usd) and the CHF risk-free rate is 0 (see the docstring of the module)."""
    F = load_factors()                                       # 5 factors and RF, in USD
    if cur == "USD":
        return F
    F_chf = F.copy()
    F_chf["Mkt-RF"] = F["Mkt-RF"] + F["RF"] + dfx.reindex(F.index)   # market in USD -> CHF, minus rf_CHF = 0 (NaN on non-stock days, dropped by the join in stage_a)
    F_chf["RF"] = 0.0
    return F_chf


def factor_models(cur, R, dfx, dates):
    """C6, C7: VaR/PIT and betas of models M16-M22 with stocks and factors in `cur`. Read from the folders of
    var_factors.out_dirs: the pipeline outputs for USD; for CHF, Stage A (~11 minutes) and Stage B (~3 minutes, in
    parallel) are run once and saved in outputs/currency/CHF/ (delete that folder to recompute them).
    Returns (VaR and PIT, betas and s2_eta) with (series, column) columns."""
    stocks = list(RIC_TO_NAME.values())
    names = stocks + [EWP]
    data = (R[cur][stocks], factors_in(cur, dfx), R[cur])   # stocks, factors and returns in this currency
    vdir, pdir = out_dirs(cur)
    if not os.path.exists(os.path.join(pdir, "betas.csv")):  # Stage A not computed yet in this currency
        t0 = time.time()
        stage_a(*data, dates, currency=cur)                  # the same Stage A of the pipeline (M16-M19)
        print(f"  M16-M19 in {cur} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    if not os.path.exists(os.path.join(vdir + "_x", f"{EWP}.csv")):   # Stage B not computed yet (it needs the betas of Stage A)
        t0 = time.time()
        run_parallel(partial(stage_b, currency=cur, data=data), names)   # the same Stage B of the pipeline (M21-M22)
        print(f"  M21-M22 in {cur} done in {(time.time() - t0) / 60:.1f} min", flush=True)
    read = lambda d, n: pd.read_csv(os.path.join(d, f"{n}.csv"), index_col=0, parse_dates=True)
    var = pd.concat({n: pd.concat([read(vdir, n), read(vdir + "_x", n)], axis=1) for n in names}, axis=1)
    return var, pd.read_csv(os.path.join(pdir, "betas.csv"), header=[0, 1], index_col=0, parse_dates=True)


def plots(R, dfx, mv):
    """FC1-FC4 (see the docstring of the module)."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for k, n in enumerate([EWP, INDEX_NAME]):
        if n not in R["CHF"]:
            continue
        for cur, c in (("CHF", "tab:red"), ("USD", "tab:blue")):
            ax[k].plot(R[cur][n].cumsum(), color=c, lw=0.9, label=f"{n} in {cur}")
        ax[k].axvline(SNB_DAYS[0], color="k", ls="--", lw=0.8, label="SNB 15/01/2015")
        ax[k].set_title(f"{n}: cumulative log return (%)", fontsize=9); ax[k].legend(fontsize=8); ax[k].grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "FC1_cumulative_returns.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4.5))
    vol = lambda x: x.rolling(252).std() * np.sqrt(252)      # rolling 1-year volatility, annualised
    ax.plot(vol(R["CHF"][EWP]), color="tab:red", lw=0.9, label="EWP in CHF")
    ax.plot(vol(R["USD"][EWP]), color="tab:blue", lw=0.9, label="EWP in USD")
    ax.plot(vol(dfx), color="0.4", lw=0.9, label="dlog(USDCHF)")
    ax.axvline(SNB_DAYS[0], color="k", ls="--", lw=0.8)
    ax.set_title("Rolling 1-year volatility (annualised, %)", fontsize=9); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "FC2_rolling_volatility.png"), dpi=130); plt.close(fig)

    a, m = min(ALPHAS), "M17_DCC_N"
    fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for k, (cur, c) in enumerate((("USD", "tab:blue"), ("CHF", "tab:red"))):
        v = mv[cur][0][(EWP, f"{m}_{a}")]
        ret = R[cur][EWP].reindex(v.index)
        ax[k].plot(ret, color="0.6", lw=0.6, label="return")
        ax[k].plot(v, color=c, lw=1, label=f"VaR {a:.0%} {m}")
        hit = ret < v
        ax[k].scatter(ret.index[hit], ret[hit], color="k", s=10, zorder=3, label=f"violations: {hit.sum()} ({hit.mean():.2%})")
        ax[k].set_title(f"EWP in {cur}", fontsize=9); ax[k].legend(fontsize=8); ax[k].grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "FC3_var_EWP_USD_CHF.png"), dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for cur, c in (("USD", "tab:blue"), ("CHF", "tab:red")):
        bet = mv[cur][1]
        ax[0].plot(bet[(EWP, "Mkt-RF")], color=c, lw=1, label=f"in {cur}")
        ax[1].plot(bet[(EWP, "s2_eta")], color=c, lw=1, label=f"in {cur}")
    ax[0].set_title("EWP: market beta of the mapping (5-year rolling window)", fontsize=9)
    ax[1].set_title("EWP: variance of the mapping residual s2_eta", fontsize=9)
    for x in ax:
        x.legend(fontsize=8); x.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "FC4_mapping_EWP.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    ensure_dirs(); os.makedirs(OUT, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    R, dfx = returns_three_ways()
    series = list(R["CHF"].columns)
    t1 = backtest_dates(R["USD"])[0]                         # first backtest day
    first_roll = R["USD"].index[R["USD"].index < t1][-W_ROLL]
    print(f"currency_snb: dlog(USDCHF) = {dfx.loc[SNB_DAYS[0]]:.2f}% on 15/01/2015, {dfx.loc[SNB_DAYS[1]]:.2f}% on 16/01/2015")
    print(f"  first rolling window of the backtest starts on {first_roll.date()}: it does not contain January 2015, "
          f"only the expanding-window EVT models (M06-M08) do")

    # C1: returns of the SNB days in CHF and USD
    c1 = {}
    for n in series:
        rc, ru = R["CHF"].loc[SNB_DAYS, n], R["USD"].loc[SNB_DAYS, n]
        c1[n] = {"CHF_15jan": rc.iloc[0], "CHF_16jan": rc.iloc[1], "CHF_2days": rc.sum(),
                 "dlogFX_2days": dfx.loc[SNB_DAYS].sum(), "USD_15jan": ru.iloc[0], "USD_16jan": ru.iloc[1], "USD_2days": ru.sum()}
    c1 = pd.DataFrame(c1).T
    c1.round(3).to_csv(os.path.join(OUT, "C1_snb_days.csv"), index_label="series")

    # C2: rank of the 15/01/2015 loss among all daily losses (1 = largest loss of the sample)
    c2 = {}
    for n in series:
        row = {}
        for cur in ("CHF", "USD"):
            L = -R[cur][n].dropna()
            row[f"loss_{cur}"] = L.loc[SNB_DAYS[0]]
            row[f"rank_{cur}"] = int((L > L.loc[SNB_DAYS[0]]).sum() + 1)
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
        for cur in ("CHF", "USD", "USD_noSNB"):
            L = -R[cur][n].dropna()
            L = L[L.index < t1]                              # expanding window of the first backtest day
            blocks = len(L) // BLOCK                         # same blocks as block_maxima: the oldest incomplete block dropped
            Lb = L.iloc[-blocks * BLOCK:]
            k = Lb.index.get_indexer([SNB_DAYS[0]])[0] // BLOCK   # block that contains 15/01/2015
            row = {"series": n, "currency": cur, "block_max_jan2015": Lb.values[k * BLOCK:(k + 1) * BLOCK].max()}
            for a in ALPHAS:
                e = evt_first_day(L.values, a)
                row.update({"gev_xi": e["gev_xi"], "theta": e["theta"], "gpd_xi": e["gpd_xi"]})
                row.update({f"{m}_{a}": e[m] for m in ("M06", "M07", "M08")})
            c4.append(row)
    c4 = pd.DataFrame(c4)
    c4.round(4).to_csv(os.path.join(OUT, "C4_evt_impact.csv"), index=False)

    # summary on screen: EWP and index
    for n in [s for s in TOP_SERIES if s in series]:
        print(f"\n  {n}: 15/01/2015 return {c1.loc[n, 'CHF_15jan']:.2f}% in CHF, {c1.loc[n, 'USD_15jan']:.2f}% in USD; "
              f"loss rank {int(c2.loc[n, 'rank_CHF'])} in CHF, {int(c2.loc[n, 'rank_USD'])} in USD (of {int(c2.loc[n, 'n_days'])} days)")
        print(c4[c4.series == n].drop(columns="series").set_index("currency").round(3).to_string())
    eff = c4.pivot(index="series", columns="currency", values=f"M08_{ALPHAS[-1]}")
    print(f"\n  effect of the SNB days on the M08 VaR at {ALPHAS[-1]:.0%} on the first backtest day (USD - USD_noSNB, in % points):")
    print((eff["USD"] - eff["USD_noSNB"]).round(3).to_string())

    # C5: FX effect of every day
    for period in ("estimation", "backtest"):
        c5 = normal_days(R, dfx, period)
        c5.round(4).to_csv(os.path.join(OUT, f"C5_normal_days_{period}.csv"), index_label="series")
        print(f"\n  every day, {period} period (SNB days excluded): sd and 1% quantile in CHF and USD")
        print(c5.loc[[s for s in TOP_SERIES if s in c5.index], ["sd_CHF", "sd_USD", "corr_CHF_dlogFX", "q01_CHF", "q01_USD"]].round(3).to_string())

    # C6, C7: factors converted to CHF - mapping and VaR of M16-M22 in the two currencies
    dates = backtest_dates(R["USD"])
    mv = {cur: factor_models(cur, R, dfx, dates) for cur in ("USD", "CHF")}
    names = list(RIC_TO_NAME.values()) + [EWP]
    c6 = pd.DataFrame({f"{k}_{cur}": [mv[cur][1][(n, col)].mean() for n in names]
                       for k, col in (("b_mkt", "Mkt-RF"), ("alpha", "alpha"), ("s2_eta", "s2_eta")) for cur in ("USD", "CHF")}, index=names)
    c6.round(4).to_csv(os.path.join(OUT, "C6_mapping_currency.csv"), index_label="series")
    # same tests as backtest_var.py [slides 8_qrm_09_14_MC p.89-100]. Hit rate and the p-values are scale-free, so they
    # can be compared across currencies; the tick loss is in % of the currency, so it only ranks the models WITHIN a currency
    c7 = []
    for n in names:
        for m in MODELS_C7:
            for a in ALPHAS:
                row = {"series": n, "model": m, "alpha": a}
                for cur in ("USD", "CHF"):
                    v = mv[cur][0][(n, f"{m}_{a}")].reindex(dates).values
                    r = R[cur][n].reindex(dates).values
                    u = mv[cur][0][(n, f"PIT_{m}")].reindex(dates).values
                    ok = np.isfinite(v) & np.isfinite(r)
                    I = (r[ok] < v[ok]).astype(int)          # hits, on the returns in the same currency
                    okp = ok & np.isfinite(u)
                    bk = tl.berkowitz(u[okp], a)
                    row.update({f"hit_{cur}": I.mean(), f"UC_p_{cur}": tl.kupiec_uc(I, a)[1], f"CC_p_{cur}": tl.christoffersen_cc(I, a)[1],
                                f"DQ_p_{cur}": tl.dq_test(I, v[ok], a)[1], f"BK_tail_p_{cur}": bk["tail_p"],
                                f"tick_{cur}": tl.tick_loss(r[ok], v[ok], a)})
                c7.append(row)
    c7 = pd.DataFrame(c7)
    for cur in ("USD", "CHF"):                               # rank of the tick loss among the models, same series, alpha and currency
        c7[f"tick_rank_{cur}"] = c7.groupby(["series", "alpha"])[f"tick_{cur}"].rank()
    c7.round(4).to_csv(os.path.join(OUT, "C7_var_currency.csv"), index=False)
    print("\n  mapping (averages over the backtest days):"); print(c6.round(3).to_string())
    rej = lambda p: (p < 0.05).sum()
    print(f"\n  VaR M16-M22 over the {len(names)} series: average hit rate, rejections at 5% of the tests, average tick-loss rank")
    print(c7.groupby(["alpha", "model"]).agg(**{f"{k}_{cur}": (f"{c}_{cur}", f) for k, c, f in
          (("hit", "hit", "mean"), ("UC", "UC_p", rej), ("CC", "CC_p", rej), ("DQ", "DQ_p", rej), ("BKt", "BK_tail_p", rej),
           ("rank", "tick_rank", "mean")) for cur in ("USD", "CHF")}).round(3).to_string())
    plots(R, dfx, mv)
    print(f"\n  tables written in {OUT}, figures in {FIG}")
