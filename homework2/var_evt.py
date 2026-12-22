"""Homework 2, Point 1 - EVT VaR on the raw returns, i.i.d. assumption, EXPANDING window (all data before day t):
Responsible: member A (reviewer: D).
    M06 GEV on monthly block maxima of the losses, without extremal index (theta = 1)
    M07 GEV with the extremal index theta (blocks estimator)
    M08 GPD on the excesses over a threshold u = GPD_U_Q quantile of the losses.
Losses L = -returns. The loss quantile x_p (p = 1 - alpha) is turned into a return VaR = -x_p (negative number, in %).
Formulas of the course slides ("[slides X p.N]" = page N of the PDF X in "Market Risk Management slides"):
  GEV  x_p = G^-1(p^(m*theta)),  G = GEV of the block maxima, m = BLOCK       [slides 6_qrm_05_EVT p.48-51]
  GPD  x_p = u + beta/xi * ((alpha / (N_u/T))^(-xi) - 1)                       [slides 6_qrm_05_EVT p.67-68]
Expanding window: [slides 8_qrm_09_14_MC p.78] (expanding window estimate).
PIT (Berkowitz test, Point 2): empirical cdf of the returns in the body, EVT tail beyond the GPD threshold u.
Output: outputs/var/evt/<series>.csv (VaR, PIT) and outputs/params/evt/<series>.csv.

    python var_evt.py               # all series
    python var_evt.py EWP           # only some series
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import genextreme, genpareto                # GEV and GPD (scipy: GEV shape c = -xi)
from settings_hw2 import *
from common import load_returns, backtest_dates, save_var, ensure_dirs, run_parallel, sample_quantile, ecdf_pit

warnings.filterwarnings("ignore", category=RuntimeWarning)
SCRIPT = "evt"


def block_maxima(L, m=BLOCK):
    """Maxima of consecutive blocks of m days; the oldest incomplete block is dropped, so the last block ends at t-1.
    [slides 6_qrm_05_EVT p.19]: block maxima method, n = T/m blocks; when mn < T the excess observations are discarded."""
    n = len(L) // m                                          # number of complete blocks
    return L[-n * m:].reshape(n, m).max(axis=1)              # one maximum per block


def extremal_index(L, u_q=THETA_U_Q, k=BLOCK):
    """Blocks estimator: theta = log(1 - G(u)) / (k * log(1 - N(u))), u = u_q quantile of the losses,
    N(u) = share of days above u, G(u) = share of blocks whose maximum is above u. Clipped to (0, 1].
    [slides 6_qrm_05_EVT p.50-51]: blocks estimator theta_hat = (1/k) log(1-G(u)) / log(1-N(u)), u a loss quantile
    (the slides use 90%, 95%, 99% [p.52]); [p.16-17]: theta = 1 no clustering, theta < 1 clusters of extremes (GARCH)."""
    n = len(L) // k
    x = L[-n * k:]                                           # same blocks as the GEV
    u = sample_quantile(x, u_q)                              # threshold u = loss quantile [p.50]
    N_u, G_u = (x > u).mean(), (x.reshape(n, k).max(axis=1) > u).mean()   # N(u), G(u) [p.50]
    if G_u >= 1 or N_u <= 0:                                 # estimator not defined
        return np.nan
    return float(min(np.log(1 - G_u) / (k * np.log(1 - N_u)), 1.0))   # theta_hat [p.51]; theta > 1 -> 1 (no clustering)


def fit_gev(maxima, start=None):
    """GEV MLE (scipy: shape c = -xi). Warm start from the previous estimate.
    [slides 6_qrm_05_EVT p.18-19, 26]: maximum likelihood on the block maxima (SciPy genextreme)."""
    if start is None:
        return genextreme.fit(maxima)
    return genextreme.fit(maxima, start[0], loc=start[1], scale=start[2])


def fit_gpd(L, u, start=None):
    """GPD MLE on the excesses over u (location fixed at 0). Returns xi, beta.
    [slides 6_qrm_05_EVT p.54, 59-60]: GPD G_{xi,beta}(y), log-likelihood of the excess losses y_i = x_i - u (QML)."""
    exc = L[L > u] - u                                       # excesses over the threshold
    if start is None:
        xi, _, beta = genpareto.fit(exc, floc=0)
    else:
        xi, _, beta = genpareto.fit(exc, start[0], floc=0, scale=start[1])   # warm start
    return xi, beta


def var_gpd(u, xi, beta, T, N_u, a):
    """Loss quantile at level 1-a from the GPD tail estimator (xi -> 0 limit handled).
    [slides 6_qrm_05_EVT p.67-68]: F_bar(x) = F_bar(u) (1 + xi (x-u)/beta)^(-1/xi), F_bar(u) = N(u)/T,
    q_alpha = u + beta/xi [((1-alpha)/(N(u)/T))^(-xi) - 1]; [slides 8_qrm_09_14_MC p.50]."""
    if abs(xi) < 1e-8:                                       # exponential tail
        return u - beta * np.log(a / (N_u / T))
    return u + beta / xi * ((a / (N_u / T)) ** (-xi) - 1)    # [slides 6_qrm_05_EVT p.68]


def gpd_sf(x, u, xi, beta, T, N_u):
    """P(L > x) for x > u from the GPD tail estimator [slides 6_qrm_05_EVT p.68]."""
    if abs(xi) < 1e-8:
        return N_u / T * np.exp(-(x - u) / beta)
    return N_u / T * max(1 + xi * (x - u) / beta, 1e-300) ** (-1 / xi)


def gev_sf(x, u, pg, m_theta, T, N_u):
    """P(L > x) for x > u from the GEV-implied daily distribution H(x) = G(x)^(1/(m theta)) [slides 6_qrm_05_EVT p.48-51],
    spliced to the empirical distribution at u so that P(L > u) = N(u)/T (same tail weight as the GPD model)."""
    H = lambda v: genextreme.cdf(v, *pg) ** (1 / m_theta)    # daily loss cdf implied by the GEV of the maxima
    return N_u / T * (1 - H(x)) / max(1 - H(u), 1e-300)


def gev_pit(x, u, pg, m_theta, body, T, N_u):
    """PIT of a return with loss x under the GEV model, CONSISTENT with its VaR: PIT < alpha <=> violation of the VaR.
    Tail (x > u): P(L > x) = 1 - H(x), H(x) = G(x)^(1/(m theta)) [slides 6_qrm_05_EVT p.48-51], the same daily distribution
    whose quantile is the VaR. Body (x <= u): the empirical PIT `body`, rescaled linearly from [N(u)/T, 1] to
    [1 - H(u), 1], so that the distribution function is continuous at u."""
    H = lambda v: genextreme.cdf(v, *pg) ** (1 / m_theta)    # daily loss cdf implied by the GEV of the maxima
    if x > u:
        return 1 - H(x)
    p_u, q_u = 1 - H(u), N_u / T                             # P(L > u): GEV model and empirical
    return min(p_u + max(body - q_u, 0.0) * (1 - p_u) / (1 - q_u), 1 - 1e-6)


def run_series(name):
    t0 = time.time()
    r = load_returns()[name].dropna()
    dates = backtest_dates(r.to_frame())
    pos = r.index.get_indexer(dates)                         # position of each backtest day
    Lall = -r.values                                         # losses = - returns [slides 6_qrm_05_EVT p.50: x_t losses]

    rows, pg, pp = [], None, None                            # pg: GEV parameters, pp: GPD parameters (warm start)
    for k, i in enumerate(pos):
        L = Lall[:i]                                         # expanding window: all losses before day t
        if k % REFIT == 0:                                   # re-estimation day
            M = block_maxima(L)                              # monthly maxima
            pg = fit_gev(M, pg)                              # GEV fit (M06, M07)
            theta = {a: extremal_index(L, u_q=1 - a) for a in ALPHAS}   # extremal index (M07), threshold u = 1 - alpha [slides 6_qrm_05_EVT p.52], as in HW1
            u = sample_quantile(L, GPD_U_Q)                  # GPD threshold (M08): loss quantile [slides 6_qrm_05_EVT p.70]
            pp = fit_gpd(L, u, pp)                           # GPD fit
            T, N_u = len(L), int((L > u).sum())              # sample size and number of exceedances
        row = {"n_obs": len(L), "n_blocks": len(L) // BLOCK, "gev_xi": -pg[0], "gev_mu": pg[1], "gev_sigma": pg[2],
               "theta": theta[max(ALPHAS)], "theta99": theta[min(ALPHAS)], "gpd_u": u, "gpd_xi": pp[0], "gpd_beta": pp[1], "gpd_Nu": N_u}   # parameters of the day
        for a in ALPHAS:
            p = 1 - a                                        # loss quantile level
            row[f"M06_GEV_{a}"] = -genextreme.ppf(p ** BLOCK, *pg)                    # F(x)=G(x)^(1/m), i.i.d. case [p.46]
            row[f"M07_GEVT_{a}"] = -genextreme.ppf(p ** (BLOCK * theta[a]), *pg) if np.isfinite(theta[a]) else np.nan   # (1-alpha)^(m theta) quantile of the GEV [p.51]
            row[f"M08_GPD_{a}"] = -var_gpd(u, pp[0], pp[1], T, N_u, a)                # GPD tail quantile [p.68]
        # PIT of the realised return r_t = -L_t: empirical cdf of the past returns in the body, EVT tail beyond u
        xt, body = Lall[i], ecdf_pit(-L, -Lall[i])            # loss of day t, empirical PIT of r_t
        row["PIT_M06_GEV"] = gev_pit(xt, u, pg, BLOCK, body, T, N_u)          # consistent with the VaR of M06
        th5 = theta[max(ALPHAS)]                              # the PIT needs one distribution: theta at the 95% threshold
        row["PIT_M07_GEVT"] = gev_pit(xt, u, pg, BLOCK * th5, body, T, N_u) if np.isfinite(th5) else np.nan
        row["PIT_M08_GPD"] = gpd_sf(xt, u, pp[0], pp[1], T, N_u) if xt > u else body
        rows.append(row)

    res = pd.DataFrame(rows, index=dates)
    var_cols = [c for c in res.columns if c.startswith(("M0", "PIT_"))]   # VaR and PIT columns
    save_var(SCRIPT, name, res[var_cols])                    # -> outputs/var/evt/<series>.csv
    os.makedirs(os.path.join(OUT_DIR, "params", SCRIPT), exist_ok=True)
    res.drop(columns=var_cols).to_csv(os.path.join(OUT_DIR, "params", SCRIPT, f"{name}.csv"))   # EVT parameters over time
    print(f"  {name:16s} done in {time.time() - t0:6.1f}s", flush=True)
    return name


if __name__ == "__main__":
    ensure_dirs()
    series = sys.argv[1:] or list(load_returns().columns)
    print(f"var_evt: models M06-M08 on {len(series)} series, expanding window, refit every {REFIT} day(s), {N_JOBS} processes")
    run_parallel(run_series, series)
