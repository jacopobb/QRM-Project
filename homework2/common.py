"""Homework 2 - shared helpers: data loading (16 stocks + EWP + market index), backtest dates, saving/loading VaR.
Shared data module. Responsible: member A (reviewer: D).
"""
import os, glob, warnings                                    # file handling and warnings
import numpy as np                                           # numerical arrays
import pandas as pd                                          # time series / tables
from settings_hw2 import *                                   # paths, sample dates, names


# ------------------------------------------------------------------ data
def load_index():
    """Market index prices -> log returns in % (same unit as the stock returns). None if the file is not there yet."""
    if not os.path.exists(INDEX_FILE):                       # index not downloaded yet
        warnings.warn(f"{INDEX_FILE} not found: the market index is skipped until it is downloaded.")
        return None                                          # the other series still run
    px = pd.read_csv(INDEX_FILE, index_col=0, parse_dates=True).sort_index().iloc[:, 0].astype(float)  # first column = Close
    px = px[~px.index.duplicated()].dropna()                 # drop duplicated dates and missing prices
    return (100 * np.log(px).diff()).dropna().rename(INDEX_NAME)   # daily log return in % [slides 5_qrm_03_04_addon p.8]


def load_fx():
    """Daily log change of the USD/CHF rate in % (CHF per 1 USD), dlog(USDCHF)_t = 100 log(S_t / S_t-1).
    Not needed when CURRENCY = "CHF"."""
    if not os.path.exists(FX_FILE):
        raise FileNotFoundError(f"{FX_FILE} not found: CURRENCY = 'USD' needs the USD/CHF closes (columns Date, Close, "
                                f"CHF per 1 USD, from 26/09/2011 to 30/09/2026). Download them or set CURRENCY = 'CHF'.")
    fx = pd.read_csv(FX_FILE, index_col=0, parse_dates=True).sort_index().iloc[:, 0].astype(float)   # first column = Close
    return fx[~fx.index.duplicated()].dropna()


def to_usd(r):
    """Converts daily CHF log returns in % into USD log returns in %.
    Value in USD of a CHF asset: P_USD = P_CHF / S, with S = CHF per 1 USD, so r_USD = r_CHF - 100 dlog(S).
    The FX close is taken on the same days as the returns (last available close if the FX market has no quote that
    day), so the FX change covers exactly the same interval as each stock return."""
    fx = load_fx()
    days = fx.index.union(r.index)
    s = fx.reindex(days).ffill().reindex(r.index)            # FX close on each return day (forward fill on missing days)
    if s.isna().any():
        first = s.index[s.isna()][-1].date()
        warnings.warn(f"USD/CHF rate missing up to {first}: those days are dropped.")
    dfx = 100 * np.log(s).diff()                             # FX log change between two consecutive return days
    return r.sub(dfx, axis=0).dropna(how="all")              # r_USD = r_CHF - dlog(USDCHF); first day (no FX change) dropped


def load_returns(with_index=True):
    """Daily log returns in % (in CURRENCY, see settings): the 16 stocks (company names), the EWP and, if available, the market index.
    EWP = simple average of the 16 log returns, as in HW1 (data_prep.equal_weighted_portfolio).
    The index is aligned to the trading days of the stocks (inner join), so all series share the same dates."""
    r = pd.read_csv(RET_FILE, index_col=0, parse_dates=True).sort_index()   # HW1 returns, one column per RIC
    r = r.rename(columns=RIC_TO_NAME)[list(RIC_TO_NAME.values())]           # RIC -> company name, fixed column order
    if with_index:                                                           # add the market index when requested
        ix = load_index()
        if ix is not None:
            r = r.join(ix, how="inner")                                      # keep only days on which both exist
    if CURRENCY == "USD":                                                    # same currency as the Fama-French factors
        r = to_usd(r)                                                        # stocks and index converted to USD
    stocks = list(RIC_TO_NAME.values())
    r.insert(len(stocks), EWP, r[stocks].mean(axis=1))                       # equally weighted portfolio (weights 1/16): historical portfolio returns [slides 9_qrm_06_09_14_MC_addon p.31]
    return r


def backtest_dates(r):
    """Trading days of the backtesting sample 1/10/2021 - 30/09/2026."""
    return r.loc[BT_START:BT_END].index                                      # inclusive on both ends


# ------------------------------------------------------------------ VaR storage
def save_var(script, series, df):
    """Writes the VaR forecasts of one script for one series in outputs/var/<script>/<series>.csv.
    Columns: <model code>_<alpha> (return quantile, negative number, in %)."""
    d = os.path.join(VAR_DIR, script)                        # one folder per script: no write conflicts between scripts
    os.makedirs(d, exist_ok=True)
    df.index.name = "Date"
    df.to_csv(os.path.join(d, f"{series}.csv"))


def load_var(series, r=None):
    """All VaR forecasts available for one series (every script), plus the realised return in column 'ret'."""
    files = sorted(glob.glob(os.path.join(VAR_DIR, "*", f"{series}.csv")))  # outputs of var_iid, var_evt, var_garch, ...
    parts = [pd.read_csv(f, index_col=0, parse_dates=True) for f in files]
    if not parts:
        raise FileNotFoundError(f"no VaR forecasts for {series} in {VAR_DIR}")
    out = pd.concat(parts, axis=1)                           # side by side, aligned on the date
    out = out[sorted(out.columns)]                           # columns ordered by model code (M01 ... M21)
    if r is None:
        r = load_returns()
    out.insert(0, "ret", r[series].reindex(out.index))       # realised return of each backtest day
    return out


# ------------------------------------------------------------------ helpers shared by the models (course conventions)
QUANTILE_METHOD = "interpolated_inverted_cdf"   # [slides 8_qrm_09_14_MC p.16-17]: order statistics r_[1] <= ... <= r_[T],
                                                # position k = T*alpha, linear interpolation between r_[m-1] and r_[m]
                                                # (= numpy method "interpolated_inverted_cdf", Hyndman-Fan type 4)


def sample_quantile(x, a, axis=None):
    """Empirical alpha-quantile as in the course: q(alpha) from the order statistics, interpolating at k = T*alpha.
    [slides 8_qrm_09_14_MC p.15-17]: empirical CDF F(x) = T^-1 sum I(r_t < x), q(alpha) = F^-1(alpha), interpolation."""
    return np.quantile(x, a, axis=axis, method=QUANTILE_METHOD)


def ecdf_pit(sample, x):
    """PIT of x under the empirical distribution of `sample` (HS / FHS models), u = (#{sample <= x} + 0.5) / (n + 1).
    [slides 8_qrm_09_14_MC p.94-95]: Rosenblatt transform x_{t+1} = F_hat(r_{t+1} | r_t) used by the Berkowitz test;
    the +0.5 / (n+1) continuity correction keeps u inside (0, 1), so Phi^-1(u) is finite."""
    sample = np.asarray(sample)
    return (np.sum(sample <= np.asarray(x)[..., None], axis=-1) + 0.5) / (sample.shape[-1] + 1)


def cornish_fisher_cdf(x, S, K):
    """Inverse of the Cornish-Fisher expansion: the probability u such that z_CF(u) = x (x standardised).
    [slides 8_qrm_09_14_MC p.19]: q_X(alpha) = mu + sigma [q + (q^2-1)S/6 + q(q^2-3)K/24 - q(2q^2-5)S^2/36], q = Phi^-1(alpha);
    the cubic in q is solved for the root closest to x and u = Phi(q). Used for the PIT of models M05 and M12."""
    from scipy.stats import norm
    coef = [K / 24 - S**2 / 18, S / 6, 1 - K / 8 + 5 * S**2 / 36, -S / 6 - x]   # cubic in q: z_CF(q) - x = 0
    roots = np.roots(coef) if abs(coef[0]) > 1e-12 else np.roots(coef[1:])
    real = roots[np.abs(roots.imag) < 1e-9].real
    q = real[np.argmin(np.abs(real - x))] if len(real) else x   # root closest to x (CF can be non-monotone)
    return norm.cdf(q)


def ensure_dirs():
    for d in (VAR_DIR, TABLE_DIR, FIG_DIR, LOG_DIR):         # create the output folders if missing
        os.makedirs(d, exist_ok=True)


def run_parallel(func, items, n_jobs=N_JOBS):
    """Runs func(item) for every item, in parallel processes (one series per process). Results keep the input order.
    Each series is independent of the others, so the numbers do not depend on the number of processes."""
    if n_jobs <= 1 or len(items) == 1:
        return [func(x) for x in items]                      # sequential run
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        return list(ex.map(func, items))                     # parallel run, same order as items
