"""Homework 2, Point 1 (comment) - evolution of the VaR over the backtesting sample for the market index, the EWP and
one stock (PLOT_ASSET), and analysis of the violations (local vs global shocks).
Responsible: member B (reviewer: C).
Outputs:
  figures/F1.1_var_<series>_<alpha>.png   returns, VaR of three groups of models, violations, main market events
  tables/var_dynamics/V1_dynamics_<series>.csv
        per model: mean and std of VaR, largest one-day change (spikes), share of days with unchanged VaR
        (staleness of HS/EVT), correlation of |VaR| with the realised 21-day volatility at lags MIN_LAG..MAX_LAG, and the lag
        with the highest correlation (how many days the VaR needs to catch up with volatility); best_lag_unreliable =
        True when that correlation is below 0.3 or the lag is at the search limit: best_lag must then not be interpreted;
        incoherences: share of days with quantile crossing (VaR 1% > VaR 5%, i.e. the 1% VaR less extreme than
        the 5% VaR; VaR is a negative return quantile) [slides QR_2026 p.22-24], with VaR > 0 and with NaN
  tables/var_dynamics/V0_binomial_thresholds.csv
        probability, if the 16 stocks violated independently with probability alpha, of >= LOCAL_MAX+1 and
        >= GLOBAL_MIN simultaneous violations: justification of the LOCAL / GLOBAL thresholds
  tables/var_dynamics/V2_violation_dates_<model>_<alpha>.csv
        days ranked by number of stocks violating the VaR at the same time. GLOBAL if at least GLOBAL_MIN
        stocks violate, or the index and more than LOCAL_MAX stocks do; INDEX-ONLY if the index violates with at most
        LOCAL_MAX stocks (a mega-cap can move the index alone); LOCAL if at most LOCAL_MAX stocks violate and the index
        does not; SECTOR/MIXED otherwise. The EWP hit is reported but NOT used to classify (the EWP is the average of the
        same 16 stocks, so its violation is not independent evidence of a market-wide shock). Events are matched
        within +-EVENT_WINDOW trading days; the daily USD/CHF log change is reported because all series are in
        USD (settings.CURRENCY): an FX move hits every stock on the same day
  tables/var_dynamics/V3_local_global_<alpha>.csv  for each stock, the EWP, the index and each model: violations split in
        local/global; GLOBAL_of_which_europe = GLOBAL days on which the Fama-French Europe market factor is in its 5% tail
  tables/var_dynamics/V5_spikes_<series>_0.01.csv  five largest one-day increases of the VaR per model, with shock and event
  tables/var_dynamics/V4_unexplained_global_<model>_<alpha>.csv  GLOBAL days with no entry in EVENTS (list to complete)
Course references ("[slides X p.N]" = page N of the PDF X in "Market Risk Management slides"):
  - VaR over time with exceptions for one asset [slides 9_qrm_06_09_14_MC_addon p.38-41], [slides 8_qrm_09_14_MC p.79]
  - unconditional HS ignores volatility dynamics ("driving a car by only looking in the back mirror") [slides 8_qrm_09_14_MC p.13];
    GARCH VaR follows volatility [p.59-60]; clusters of extremes and extremal index [slides 6_qrm_05_EVT p.17]
  - an exceedance today should not raise the probability of one tomorrow (independence) [slides 8_qrm_09_14_MC p.82-83]
"""
import os, glob, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                                        # save figures without opening windows
import matplotlib.pyplot as plt
from scipy import stats
from settings_hw2 import *
from common import load_returns, load_var, load_fx, ensure_dirs

warnings.filterwarnings("ignore")
PLOT_ASSET = "UBS"        # stock commented in the report (Credit Suisse crisis, March 2023)
GLOBAL_MIN = 8            # at least 8 of 16 stocks violating on the same day -> global shock
LOCAL_MAX = 2             # at most 2 of 16 stocks violating (and not the index) -> local shock
# Thresholds (TABLE V0): if the 16 stocks violated independently with p = 5%, P(N >= 3) = 4.3% and P(N >= 8) = 3e-7
# (binomial B(16, 0.05)); at p = 1% they are 0.05% and ~1e-12. So 3+ simultaneous violations already point to a
# common shock and 8+ are practically impossible without one. (Stocks are correlated, so independence is only a reference.)
MAX_LAG = 250             # longest delay (trading days) searched between |VaR| and realised volatility
MIN_LAG = -21             # negative lag = the VaR moves BEFORE the 21-day realised volatility (itself a backward average)
EVENT_WINDOW = 2          # an event is matched to violation days within +-2 trading days
TAB = os.path.join(TABLE_DIR, "var_dynamics")
GROUPS = {"Unconditional (rolling / expanding)": ["M01_HS", "M03_T", "M08_GPD"],   # one panel per group of models
          "Conditional (GARCH, EWMA)": ["M09_AG_N", "M11_AG_HS", "M20_EWMA"],
          "Factor models": ["M17_DCC_N", "M19_DCC_FHS", "M21_X_SKT"]}
# Main market events of the backtesting sample: dates to be checked by the group before using them in the report
EVENTS = {"2021-11-26": "Omicron variant", "2022-01-24": "Fed and Ukraine fears",
          "2022-02-24": "Russia invades Ukraine", "2022-03-04": "Ukraine war sell-off",
          "2022-05-09": "May 2022 sell-off", "2022-06-13": "US inflation / Fed sell-off",
          "2022-06-16": "SNB surprise hike",
          "2022-07-05": "Recession fears", "2022-09-01": "Rate and growth fears",
          "2022-09-22": "Fed and SNB rate hikes", "2022-12-15": "Fed, SNB, ECB rate hikes",
          "2023-03-07": "Powell testimony", "2023-03-15": "Credit Suisse crisis",
          "2023-03-20": "UBS-CS takeover", "2024-08-02": "Global sell-off (US jobs, yen carry)",
          "2024-08-05": "Yen carry-trade unwind", "2024-11-06": "US election (USD jump)",
          "2025-04-03": "US tariffs announced", "2025-04-04": "US tariff sell-off", "2025-04-07": "US tariff sell-off",
          "2026-03-03": "Iran war sell-off", "2026-06-01": "Middle East escalation",
          "2026-09-09": "Oil price and rate fears"}
REF_MODELS = ["M01_HS", "M11_AG_HS"]   # reference models for the local/global analysis (unconditional vs conditional)


def plot_series(name, d, a):
    """FIGURE F1.1: returns, VaR of each group of models, violations (dots) and market events (dotted lines)."""
    groups = {g: [m for m in ms if f"{m}_{a}" in d] for g, ms in GROUPS.items()}
    groups = {g: ms for g, ms in groups.items() if ms}       # the index has no factor models -> 2 panels
    fig, axes = plt.subplots(len(groups) + 1, 1, figsize=(14, 1.9 + 3.2 * len(groups)), sharex=True,
                             gridspec_kw={"height_ratios": [1.5] + [3] * len(groups)})   # first row: names of the events
    axl, axes = axes[0], axes[1:]
    for ax, (g, ms) in zip(axes, groups.items()):
        ax.bar(d.index, d.ret, width=1.5, color="0.65", label="return")   # daily returns
        for m, size in zip(ms, (42, 18, 5)):                  # concentric dots: a common violation shows all the models
            v = d[f"{m}_{a}"]
            line, = ax.plot(d.index, v, lw=1, label=MODELS.get(m, m))     # VaR path
            hit = d.ret < v
            ax.scatter(d.index[hit], d.ret[hit], s=size, lw=0, zorder=3, color=line.get_color())   # violations, same colour
        for t in EVENTS:
            ax.axvline(pd.Timestamp(t), color="k", ls=":", lw=0.7)        # event dates
        ax.set_title(g, fontsize=10); ax.set_ylabel("%")
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.003, 1.0), frameon=False)   # outside: no violation hidden
    axl.axis("off"); axl.set_ylim(0, 1)
    gap, last = pd.Timedelta(days=30), None                   # minimum distance between two event names
    for t, lab in sorted(EVENTS.items()):
        t = pd.Timestamp(t)
        x = t if last is None else max(t, last + gap); last = x   # name moved to the right when too close to the previous one
        axl.plot([t, x], [0, 0.12], color="k", lw=0.5, clip_on=False)      # link between the name and its true date
        axl.text(x, 0.14, lab, fontsize=6.5, rotation=90, va="bottom", ha="center", clip_on=False)
    fig.suptitle(f"Fig F1.1 - {name}: daily returns and VaR {int(a * 100)}% (dots = violations)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"F1.1_var_{name}_{a}.png"), dpi=150); plt.close(fig)


def quantile_crossing(d):
    """Share of days on which the VaR at the smaller alpha is LESS extreme than the VaR at the larger alpha
    (VaR_1% > VaR_5% with VaR a negative return quantile): monotonicity of the quantile in alpha is violated
    [slides QR_2026 p.22-24]. Computed on the days on which both VaR are available."""
    lo, hi = min(ALPHAS), max(ALPHAS)
    out = {}
    for m in sorted({c.rsplit("_", 1)[0] for c in d.columns if c.startswith("M")}):
        c_lo, c_hi = f"{m}_{lo}", f"{m}_{hi}"
        if c_lo in d and c_hi in d:
            both = d[[c_lo, c_hi]].dropna()
            out[m] = (both[c_lo] > both[c_hi]).mean() if len(both) else np.nan
    return out


def dynamics(name, d, r_full):
    """TABLE V1: spikes, staleness, reaction to volatility and incoherences of each VaR series."""
    vol = r_full[name].dropna().rolling(21).std()                        # realised volatility over the last month (volatility clustering [slides 3_qrm_03 p.3])
    cross = quantile_crossing(d)
    rows = {}
    for c in [c for c in d.columns if c.startswith("M")]:
        v = d[c]
        dv = v.diff().abs()                                     # one-day changes of the VaR
        # pandas .corr drops the NaN pairs (np.corrcoef returns NaN as soon as one value is NaN, e.g. M14)
        corr = pd.Series({k: v.abs().corr(vol.shift(k).reindex(d.index)) for k in range(MIN_LAG, MAX_LAG + 1)})   # corr with volatility k days earlier
        ok = corr.dropna()
        rows[c] = {"mean_VaR": v.mean(), "std_VaR": v.std(), "max_abs_change": dv.max(),
                   "date_max_change": dv.idxmax().date() if dv.notna().any() else None,
                   "share_unchanged_days": (dv[dv.notna()] < 1e-10).mean(),
                   "corr_vol_lag0": corr[0], "best_lag": ok.idxmax() if len(ok) else np.nan,
                   "corr_vol_best": ok.max() if len(ok) else np.nan,
                   "best_lag_unreliable": (ok.max() < 0.3 or ok.idxmax() in (MIN_LAG, MAX_LAG)) if len(ok) else True,   # flat or censored curve
                   # incoherences
                   "share_quantile_crossing": cross.get(c.rsplit("_", 1)[0], np.nan),   # same value on the 1% and 5% rows
                   "share_VaR_positive": (v[v.notna()] > 0).mean(),   # VaR predicting a gain at the alpha quantile
                   "share_NaN": v.isna().mean()}                     # days without a forecast
    pd.DataFrame(rows).T.to_csv(os.path.join(TAB, f"V1_dynamics_{name}.csv"))


def binomial_thresholds(n_stocks):
    """TABLE V0: P(N >= LOCAL_MAX + 1) and P(N >= GLOBAL_MIN) for N ~ Binomial(n_stocks, alpha) (independent stocks)."""
    rows = [{"alpha": a, "n_stocks": n_stocks, "expected_violations": n_stocks * a,
             f"P(N>={LOCAL_MAX + 1})": stats.binom.sf(LOCAL_MAX, n_stocks, a),
             f"P(N>={GLOBAL_MIN})": stats.binom.sf(GLOBAL_MIN - 1, n_stocks, a)} for a in ALPHAS]
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(TAB, "V0_binomial_thresholds.csv"), index=False)
    return tab


def event_labels(index, w=EVENT_WINDOW):
    """For every day of `index`, the EVENTS within +-w trading days, e.g. 'Credit Suisse crisis (d=+1)'
    (d = trading days after the event; an event on a non-trading day is placed on the next trading day)."""
    labs = [[] for _ in range(len(index))]
    for t, lab in EVENTS.items():
        pe = index.searchsorted(pd.Timestamp(t))                 # first trading day on or after the event
        if pe >= len(index):
            continue
        for i in range(max(0, pe - w), min(len(index), pe + w + 1)):
            labs[i].append(f"{lab} (d={i - pe:+d})")
    return ["; ".join(x) for x in labs]


def fx_change(r_full, index):
    """Daily USD/CHF log change in % on the trading days of the returns (same interval as each return, see common.to_usd).
    r_USD = r_CHF - dlog(USDCHF): a positive value (USD stronger) lowers every USD return on that day. NaN if no FX file."""
    try:
        fx = load_fx()
    except FileNotFoundError:
        return pd.DataFrame(np.nan, index=index, columns=["USDCHF_dlog", "USDCHF_z"])   # same columns as below
    cal = r_full.index
    s = fx.reindex(fx.index.union(cal)).ffill().reindex(cal)
    dfx = 100 * np.log(s).diff()
    z = dfx / dfx.rolling(250, min_periods=60).std().shift(1)   # size of the move in units of past FX volatility
    return pd.DataFrame({"USDCHF_dlog": dfx, "USDCHF_z": z}).reindex(index)


def europe_market(index):
    """Fama-French Europe market factor (Mkt-RF, %, USD, FACTORS_FILE) on the backtest days, to tell a shock of the whole
    European market from a Swiss one: europe_tail = True if the factor is below its own 5% quantile of the previous W_ROLL
    days (no look-ahead). NaN where the factor is missing. None if the file is missing or not in Kenneth French's format."""
    try:
        with open(FACTORS_FILE) as f:
            lines = [ln.strip().split(",") for ln in f]
    except FileNotFoundError:
        print(f"  [skip] {FACTORS_FILE} not found: GLOBAL shocks are not split into Swiss and Europe-wide"); return None
    rows = [(ln[0].strip(), float(ln[1])) for ln in lines if len(ln) > 1 and len(ln[0].strip()) == 8 and ln[0].strip().isdigit()]
    if not rows:
        print(f"  [skip] {FACTORS_FILE}: no YYYYMMDD rows found"); return None
    m = pd.Series([v for _, v in rows], pd.to_datetime([d for d, _ in rows], format="%Y%m%d"))
    m = m[m > -99]                                            # -99.99 / -999 = missing in the French files
    q = m.rolling(W_ROLL).quantile(0.05).shift(1)             # quantile known the day before
    tail = (m < q).astype(object).where(q.notna())
    return pd.DataFrame({"europe_mkt": m, "europe_tail": tail}).reindex(index)


def spikes(name, d, a=0.01, n_top=5):
    """TABLE V5: for each model, the n_top largest one-day increases of risk (VaR moving down), with the return of the day
    before (shock_date: the shock that caused the revision) and the events within +-EVENT_WINDOW trading days of the shock."""
    lab = pd.Series(event_labels(d.index), d.index); rows = []
    for m in [m for ms in GROUPS.values() for m in ms if f"{m}_{a}" in d]:
        v = d[f"{m}_{a}"]; dv = v.diff()
        for t in dv.nsmallest(n_top).index:
            i = d.index.get_loc(t)
            rows.append({"model": m, "date": t.date(), "VaR_before": v.iloc[i - 1], "VaR_after": v.iloc[i],
                         "change": dv.iloc[i], "shock_date": d.index[i - 1].date(), "shock_return": d.ret.iloc[i - 1], "event": lab.iloc[i - 1]})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, f"V5_spikes_{name}_{a}.csv"), index=False)


def local_global(series, r_full):
    """TABLES V0, V2 and V3: are the violations caused by global (market-wide) or local (stock-specific) shocks?"""
    stocks = [s for s in RIC_TO_NAME.values() if s in series]
    D = {s: load_var(s, r_full) for s in stocks + [x for x in (EWP, INDEX_NAME) if x in series]}
    eu = europe_market(D[stocks[0]].index)                    # market factor of Europe: Swiss or Europe-wide shock?
    print(binomial_thresholds(len(stocks)).to_string(index=False))                     # TABLE V0
    for a in ALPHAS:
        split = {}
        for m in REF_MODELS:
            if not all(f"{m}_{a}" in D[x] for x in stocks):    # e.g. M01_HS when var_iid.py has not been run yet
                print(f"  [skip] {m}_{a}: forecasts not available for every stock (run the script that produces {m})")
                continue
            H = pd.DataFrame({s: D[s].ret < D[s][f"{m}_{a}"] for s in stocks})   # hits of every stock (days x stocks)
            n = H.sum(axis=1)                                   # number of stocks violating on each day
            n_miss = pd.DataFrame({s: D[s][f"{m}_{a}"].isna() for s in stocks}).sum(axis=1)   # stocks without a VaR: not "no violation"
            if INDEX_NAME in D:                                 # index hit: the market itself breaks its VaR
                idx = (D[INDEX_NAME].ret < D[INDEX_NAME][f"{m}_{a}"]).reindex(H.index, fill_value=False)
            else:
                idx = pd.Series(False, H.index)
            ewp = (D[EWP].ret < D[EWP][f"{m}_{a}"]).reindex(H.index, fill_value=False) if EWP in D else pd.Series(False, H.index)
            # classification: the EWP hit is NOT used (EWP = average of the same stocks, not independent evidence)
            # an index violation alone is not enough: the index contains the same stocks (a mega-cap can break it)
            kind = np.select([(n >= GLOBAL_MIN) | (idx & (n > LOCAL_MAX)), idx, n <= LOCAL_MAX],
                             ["GLOBAL", "INDEX-ONLY", "LOCAL"], "SECTOR/MIXED")     # classification of the day
            tab = pd.DataFrame({"n_stocks_violating": n, "n_stocks_missing_VaR": n_miss, f"{INDEX_NAME}_violates": idx,
                                "EWP_violates": ewp, "type": kind,
                                "stocks": H.apply(lambda x: ", ".join(x.index[x]), axis=1),
                                "event": event_labels(H.index)})          # events within +-EVENT_WINDOW trading days
            if eu is not None:
                tab = tab.join(eu)                                        # was the whole European market in its tail?
            tab = tab.join(fx_change(r_full, H.index))                    # USD/CHF move of the day (all series are in USD)
            tab = tab[(tab.n_stocks_violating > 0) | idx | ewp].sort_values("n_stocks_violating", ascending=False)
            tab.to_csv(os.path.join(TAB, f"V2_violation_dates_{m}_{a}.csv"), index_label="Date")   # TABLE V2
            todo = tab[(tab.type == "GLOBAL") & (tab.event == "")]        # global shocks with no entry in EVENTS
            todo.to_csv(os.path.join(TAB, f"V4_unexplained_global_{m}_{a}.csv"), index_label="Date")   # TABLE V4
            print(f"  {m}_{a}: {len(todo)} GLOBAL days without event, {int((todo.index > max(EVENTS)).sum())} after the last EVENTS date")
            K = pd.Series(kind, H.index)
            HH = H.assign(**{EWP: ewp, INDEX_NAME: idx})                  # stocks, portfolio and market index
            split[m] = pd.DataFrame({t: HH[K == t].sum() for t in ("LOCAL", "INDEX-ONLY", "SECTOR/MIXED", "GLOBAL")})   # hits per series and type
            if eu is not None:                                            # how many of the GLOBAL hits are Europe-wide
                split[m]["GLOBAL_of_which_europe"] = HH[(K == "GLOBAL") & eu.europe_tail.eq(True)].sum()
        if split:
            pd.concat(split, axis=1).to_csv(os.path.join(TAB, f"V3_local_global_{a}.csv"))                 # TABLE V3


if __name__ == "__main__":
    ensure_dirs(); os.makedirs(TAB, exist_ok=True)
    r = load_returns()
    series = [c for c in r.columns if glob.glob(os.path.join(VAR_DIR, "*", f"{c}.csv"))]   # series with forecasts of any script
    for name in [s for s in (INDEX_NAME, EWP, PLOT_ASSET) if s in series]:   # index, portfolio, one stock
        d = load_var(name, r)
        for a in ALPHAS:
            plot_series(name, d, a)                             # FIGURE F1.1
        dynamics(name, d, r)                                    # TABLE V1
        spikes(name, d)                                         # TABLE V5
        print(f"  {name}: figures and V1 table", flush=True)
    local_global(series, r)                                     # TABLES V0, V2, V3
    print("  V2/V3 local vs global violations done")
