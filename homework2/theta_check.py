"""Homework 2, models M07 and M14 - robustness of the extremal index theta to the threshold u.
Responsible: member B (model 14); the results for model 7 are for member A. Run after var_evt.py and var_garch.py.
NOTHING is re-estimated for the main results and no existing output is changed: the script only reads the saved files.

Choice made: var_evt.py and var_garch.py use u = 1 - alpha (95% loss quantile for the 5% VaR, 99% for the 1% VaR), as in
[slides 6_qrm_05_EVT p.52] and in Homework 1. This script compares it with u = 95% for both levels: is theta(99%) noisier,
does the currency matter, and how much does the 1% VaR change?

  - M14: residuals of the 1,260-day window of every day, filtered with the parameters saved in outputs/params/garch;
         the GEV of the day is recovered exactly from xi and the two saved VaR of M13 (two equations, two unknowns);
  - M07: raw losses, expanding window; GEV parameters saved in outputs/params/evt;
  - currency: theta(99%) of the residuals with returns in USD and in CHF, on the same days (one every STEP; GARCH re-fitted in CHF).
TABLE tables/garch_diag/D5_theta_threshold.csv

    python theta_check.py
"""
import os, warnings
import numpy as np
import pandas as pd
import common
from settings_hw2 import *
from common import load_returns, sample_quantile
import garch_core as gc

warnings.filterwarnings("ignore")
STEP, A = 20, 0.01                                           # days between two CHF estimates; VaR level under study
TAB = os.path.join(TABLE_DIR, "garch_diag")


def theta_raw(L, u_q, k=BLOCK):
    """Blocks estimator [slides 6_qrm_05_EVT p.50-51], as var_evt.extremal_index but NOT capped at 1."""
    n = len(L) // k; x = L[-n * k:]
    u = sample_quantile(x, u_q)
    N, G = (x > u).mean(), (x.reshape(n, k).max(axis=1) > u).mean()
    return np.log(1 - G) / (k * np.log(1 - N)) if 0 < N and G < 1 else np.nan


def gev_q(p, xi, mu, s):
    """Quantile of the GEV (xi = 0: Gumbel)."""
    y = -np.log(p)
    return np.where(np.abs(xi) < 1e-8, mu - s * np.log(y), mu + s / np.where(np.abs(xi) < 1e-8, 1, xi) * (y ** (-xi) - 1))


def summary(t95, t99, v95, v99, ret, tag):
    """Noise of theta (standard deviation over the backtest, before the cap) and effect of the threshold on the 1% VaR."""
    c = np.minimum(t99, 1)
    d = 100 * (v99 / v95 - 1)                                # % change of the VaR (positive = more conservative with 99%)
    return {f"{tag}_th95_mean": np.nanmean(t95), f"{tag}_th95_sd": np.nanstd(t95), f"{tag}_th99_mean": np.nanmean(t99),
            f"{tag}_th99_sd": np.nanstd(t99), f"{tag}_th99_min": np.nanmin(t99), f"{tag}_th99_max": np.nanmax(t99),
            f"{tag}_th99used_mean": np.nanmean(c), f"{tag}_dVaR_mean_pct": np.nanmean(d), f"{tag}_dVaR_absmax_pct": np.nanmax(np.abs(d)),
            f"{tag}_hits_95": int((ret < v95).sum()), f"{tag}_hits_99": int((ret < v99).sum())}


def one_series(s, r, chf):
    x = r[s].dropna()
    par = pd.read_csv(os.path.join(OUT_DIR, "params", "garch", f"{s}.csv"), index_col=0, parse_dates=True)
    var = pd.read_csv(os.path.join(VAR_DIR, "garch", f"{s}.csv"), index_col=0, parse_dates=True)
    pos = x.index.get_indexer(par.index); ret = x.reindex(par.index).values
    # ---- model 14
    th = par[[f"N_{p}" for p in gc.PARAM_NAMES]].values
    t95, t99 = np.empty(len(par)), np.empty(len(par))
    for k, i in enumerate(pos):
        L = -gc.forecast(th[k], x.values[i - W_ROLL:i])[0]   # losses of the standardised residuals of the window
        t95[k], t99[k] = theta_raw(L, 0.95), theta_raw(L, 0.99)
    err = np.nanmax(np.abs(np.minimum(t95, 1) - par["theta"].values)) if REFIT == 1 else np.nan   # must be 0: same theta as var_garch.py
    xi = par["gev_xi"].values
    qa, qb = [((par["mu"] - var[f"M13_AG_GEV_{a}"]) / par["sigma"]).values for a in (0.01, 0.05)]   # GEV quantiles of -z
    ga, gb = [gev_q((1 - a) ** BLOCK, xi, 0.0, 1.0) for a in (0.01, 0.05)]                         # same quantiles for mu = 0, sigma = 1
    sg = (qa - qb) / (ga - gb); mg = qa - sg * ga                                                 # scale and location of the GEV
    v = lambda t: par["mu"].values - par["sigma"].values * gev_q((1 - A) ** (BLOCK * np.minimum(t, 1)), xi, mg, sg)
    out = {"series": s, "check_theta95": err} | summary(t95, t99, v(par["theta"].values), v(t99), ret, "M14")
    out["check_VaR14"] = np.nanmax(np.abs(v(par["theta"].values) - var[f"M14_AG_GEVT_{A}"].values)) if "theta99" not in par else \
        np.nanmax(np.abs(v(t99) - var[f"M14_AG_GEVT_{A}"].values))   # must be ~0 (also after the switch of var_garch.py to 99%)
    # ---- currency: same days, CHF returns
    y = chf[s].dropna(); tc, tu, thc = [], [], None
    for k in range(0, len(par), STEP):
        j = y.index.get_loc(par.index[k]); w = y.values[j - W_ROLL:j]
        thc = gc.fit(w, "normal", thc); tc.append(theta_raw(-gc.forecast(thc, w)[0], 0.99)); tu.append(t99[k])
    out |= {"M14_th99_USD_mean": np.nanmean(tu), "M14_th99_USD_sd": np.nanstd(tu), "M14_th99_CHF_mean": np.nanmean(tc), "M14_th99_CHF_sd": np.nanstd(tc)}
    # ---- model 7
    f = os.path.join(OUT_DIR, "params", "evt", f"{s}.csv")
    if os.path.exists(f):
        e = pd.read_csv(f, index_col=0, parse_dates=True).reindex(par.index); Lall = -x.values
        s95 = np.array([theta_raw(Lall[:i], 0.95) for i in pos]); s99 = np.array([theta_raw(Lall[:i], 0.99) for i in pos])
        g = lambda t: -gev_q((1 - A) ** (BLOCK * np.minimum(t, 1)), e["gev_xi"].values, e["gev_mu"].values, e["gev_sigma"].values)
        out |= summary(s95, s99, g(e["theta"].values), g(s99), ret, "M07")
    return out


if __name__ == "__main__":
    os.makedirs(TAB, exist_ok=True)
    r = load_returns()
    common.CURRENCY = "CHF"; chf = load_returns(); common.CURRENCY = CURRENCY   # same data without the conversion to USD
    rows = []
    for s in [c for c in r.columns if os.path.exists(os.path.join(VAR_DIR, "garch", f"{c}.csv"))]:
        rows.append(one_series(s, r, chf)); print(f"  {s} done", flush=True)
    d = pd.DataFrame(rows).set_index("series")
    d.round(5).to_csv(os.path.join(TAB, "D5_theta_threshold.csv"))
    pd.set_option("display.width", 250)
    for tag in ("M14", "M07"):
        c = [k for k in d if k.startswith(tag)]
        if c:
            print(f"\n{tag} (1% VaR)\n" + d[c].rename(columns=lambda k: k[4:]).round(3).to_string())
            h = (d[f"{tag}_hits_99"] - d[f"{tag}_hits_95"]).abs()
            print(f"  average: theta sd {d[f'{tag}_th95_sd'].mean():.3f} at 95%, {d[f'{tag}_th99_sd'].mean():.3f} at 99%; VaR change "
                  f"{d[f'{tag}_dVaR_mean_pct'].mean():+.2f}% (largest one-day {d[f'{tag}_dVaR_absmax_pct'].max():.1f}%); "
                  f"violations change in {int((h > 0).sum())} of {int(h.notna().sum())} series, at most by {int(h.max())}")
    print("\nchecks (must be ~0, or NaN if REFIT > 1):", d.check_theta95.max(), d.check_VaR14.max())
