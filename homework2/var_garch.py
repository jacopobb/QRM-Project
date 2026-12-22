"""Homework 2, Point 1 - conditional VaR, models M09-M15 (AR(1)-GJR-GARCH(1,1), rolling window of W_ROLL days)
and M20 (EWMA mean and variance with Gaussian quantile).
Responsible: member B (reviewer: C).
The same conditional mean/volatility is combined with different quantiles of the standardised innovations z:
    M09 Normal                       (parameters by Gaussian QML)
    M10 standardised Student-t       (parameters by Student-t MLE, df estimated)
    M11 Historical Simulation of z   (= Filtered Historical Simulation, 1 day)
    M12 Cornish-Fisher on the moments of z
    M13 GEV on the monthly block maxima of the losses -z, M14 the same with the extremal index
    M15 GPD on the excesses of -z over its GPD_U_Q quantile
M11-M15 use the residuals z of the Gaussian QML fit on the window (W_ROLL - 1 values).
VaR_t = mu_t + sigma_t * q_alpha(z), mu_t and sigma_t forecast at t-1 with data of the window only.
M20: m_t = lam*m_{t-1} + (1-lam)*r_{t-1}, s2_t = lam*s2_{t-1} + (1-lam)*(r_{t-1} - m_{t-1})^2, VaR_t = m_t + s_t*z_alpha.
Also writes the PIT u_t = F_t(r_t) of every model (columns PIT_<model>, Berkowitz test of Point 2) and, for Point 4,
the Expected Shortfall, PIT and scale of the GARCH-based models (outputs/es_inputs/garch/<series>.csv).

Course references ("[slides X p.N]" = page N of the PDF X in "Market Risk Management slides"):
  - dynamic HS / location-scale model VaR_t = mu_t+1 + sigma_t+1 VaR(Z), ES likewise [slides 8_qrm_09_14_MC p.23-24],
    [slides 4_qrm_04 p.46-47], [slides VaR_ES_extra_slides p.2, 5]
  - GARCH VaR q_alpha,t = mu + sigma_t F^-1(alpha; Theta) [slides 8_qrm_09_14_MC p.58-59]
  - GARCH + Cornish-Fisher [slides 8_qrm_09_14_MC p.68]; GARCH + EVT on the residuals [slides 6_qrm_05_EVT p.71]

    python var_garch.py             # all series
    python var_garch.py EWP SMI
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import genextreme
from settings_hw2 import *
from common import load_returns, backtest_dates, save_var, ensure_dirs, run_parallel, sample_quantile, ecdf_pit, cornish_fisher_cdf
import garch_core as gc                                      # AR(1)-GJR-GARCH estimation and filtering
from var_iid import cornish_fisher_z                         # same Cornish-Fisher formula as M05
from var_evt import block_maxima, extremal_index, fit_gev, fit_gpd, var_gpd, gpd_sf   # same EVT tools as M06-M08

warnings.filterwarnings("ignore")
SCRIPT = "garch"


def gpd_es_loss(q, u, xi, beta):
    """ES of the loss beyond its quantile q under the GPD tail (needs xi < 1).
    [slides 6_qrm_05_EVT p.69], [slides VaR_ES_extra_slides p.5], [slides 8_qrm_09_14_MC p.50]: ES = VaR/(1-xi) + (beta - xi u)/(1-xi)."""
    return q / (1 - xi) + (beta - xi * u) / (1 - xi) if xi < 1 else np.nan


def gev_pit(x, u, pg, m_theta, body, T, N_u):
    """PIT of a residual with loss x under the GEV model, CONSISTENT with its VaR: PIT < alpha <=> violation of the VaR.
    Tail (x > u): P(L > x) = 1 - H(x), H(x) = G(x)^(1/(m theta)) [slides 6_qrm_05_EVT p.48-51], the same daily distribution
    whose quantile is the VaR. Body (x <= u): the empirical PIT `body`, rescaled linearly from [N(u)/T, 1] to
    [1 - H(u), 1], so that the distribution function is continuous at u."""
    H = lambda v: genextreme.cdf(v, *pg) ** (1 / m_theta)    # daily loss cdf implied by the GEV of the maxima
    if x > u:
        return 1 - H(x)
    p_u, q_u = 1 - H(u), N_u / T                             # P(L > u): GEV model and empirical
    return min(p_u + max(body - q_u, 0.0) * (1 - p_u) / (1 - q_u), 1 - 1e-6)


def ewma_mean_var(x, lam=EWMA_LAMBDA, n_init=60):
    """EWMA forecasts for day t+1 made with data up to t:
        m_{t+1} = lam*m_t + (1-lam)*x_t ,   s2_{t+1} = lam*s2_t + (1-lam)*(x_t - m_t)^2.
    [slides 8_qrm_09_14_MC p.53-56]: RiskMetrics, sigma2_t = (1-lambda) r2_{t-1} + lambda sigma2_{t-1}, lambda = 0.94 for daily
    data [p.55], returns in deviation from the mean [p.54], VaR q_alpha,t = mu + sigma_t Phi^-1(alpha) [p.56];
    [slides 4_qrm_04 p.45]: exponential smoothing of (X_t+1 - mu_t+1)^2. The mean is also smoothed, as the assignment asks
    to "predict returns and variances using EWMA".
    Started with the mean/variance of the first n_init days. The weight of the starting value after 5 years is
    lam^1260 ~ 1e-34, so running the recursion on the whole sample is numerically identical to restarting it
    on each 5-year rolling window (and far faster)."""
    m = np.empty(len(x) + 1); s2 = np.empty(len(x) + 1)
    m[0], s2[0] = x[:n_init].mean(), x[:n_init].var(ddof=1)  # starting values
    for t in range(len(x)):
        s2[t + 1] = lam * s2[t] + (1 - lam) * (x[t] - m[t]) ** 2   # EWMA variance around the EWMA mean [p.55]
        m[t + 1] = lam * m[t] + (1 - lam) * x[t]                   # EWMA mean
    m[:n_init]  = np.nan; s2[:n_init] = np.nan  # no forecasts for the first n_init days
    return m[1:], s2[1:]           # element t = forecast for day t+1


def run_series(name):
    t0 = time.time()
    r = load_returns()[name].dropna()
    dates = backtest_dates(r.to_frame())
    pos = r.index.get_indexer(dates)
    if pos[0] < W_ROLL:                                      # the first rolling window must be complete (same check as var_iid.py)
        raise ValueError(f"{name}: not enough history before {BT_START} for a {W_ROLL}-day window")
    x = r.values

    m_ew, s2_ew = ewma_mean_var(x)                          # M20: EWMA forecasts (element i-1 = forecast for day i)
    var_rows, es_rows, par_rows = [], [], []                 # VaR and PIT, ES/PIT inputs of Point 4, parameters
    thN = thT = pg = pp = None                               # previous estimates (warm start)
    for k, i in enumerate(pos):
        w = x[i - W_ROLL:i]                                  # rolling window: the W_ROLL returns before day t [slides 8_qrm_09_14_MC p.78]
        if k % REFIT == 0:                                   # re-estimation day
            thN = gc.fit(w, "normal", thN); convN = gc.fit.converged   # Gaussian QML (M09, M11-M15) [slides 4_qrm_04 p.33-35]
            thT = gc.fit(w, "t", thT); convT = gc.fit.converged        # Student-t MLE (M10) [slides 5_qrm_03_04_addon p.43]
        z, mu, sig = gc.forecast(thN, w)                     # residuals z_t = (r_t - mu_t)/sigma_t and forecasts mu_t+1, sigma_t+1
        _, muT, sigT = gc.forecast(thT, w)                   # Student-t model: forecast for day t
        nu = thT[6]                                          # degrees of freedom
        L = -z                                               # losses of the standardised residuals (for EVT) [slides 6_qrm_05_EVT p.71]
        if k % REFIT == 0:
            pg = fit_gev(block_maxima(L), pg)                # GEV on monthly maxima of -z (M13, M14)
            theta = {a: extremal_index(L, u_q=1 - a) for a in ALPHAS}   # extremal index of -z (M14), threshold u = 1 - alpha [slides 6_qrm_05_EVT p.52], as in HW1
            u = sample_quantile(L, GPD_U_Q)                  # GPD threshold (M15)
            pp = fit_gpd(L, u, pp)                           # GPD on the excesses of -z
            N_u = int((L > u).sum())                         # number of exceedances
            assert N_u / len(L) >= max(ALPHAS), "GPD_U_Q too high: the GPD quantile needs alpha <= N_u/N [slides 8_qrm_09_14_MC p.50]"
        S, K = stats.skew(z, bias=False), stats.kurtosis(z, bias=False)   # moments of z (M12) [slides 8_qrm_09_14_MC p.68]
        rt = x[i]                                            # realised return of day t (used only for the PIT)
        zr = (rt - mu) / sig                                 # realised standardised residual
        vrow, erow = {}, {}
        for a in ALPHAS:
            p = 1 - a
            qz_hs = sample_quantile(z, a)                    # empirical quantile of z [slides 8_qrm_09_14_MC p.16-17, 24]
            q_gpd = var_gpd(u, pp[0], pp[1], len(L), N_u, a)    # loss quantile of z [slides 6_qrm_05_EVT p.68, 71]
            vrow[f"M09_AG_N_{a}"] = mu + sig * stats.norm.ppf(a)                                   # (9)  [slides 8_qrm_09_14_MC p.59]
            vrow[f"M10_AG_T_{a}"] = muT + sigT * gc.std_t_ppf(a, nu)                               # (10) [slides 8_qrm_09_14_MC p.59]
            vrow[f"M11_AG_HS_{a}"] = mu + sig * qz_hs                                              # (11) FHS 1 day [slides 8_qrm_09_14_MC p.23-24]
            vrow[f"M12_AG_CF_{a}"] = mu + sig * cornish_fisher_z(a, S, K)                          # (12) [slides 8_qrm_09_14_MC p.68]
            vrow[f"M13_AG_GEV_{a}"] = mu - sig * genextreme.ppf(p ** BLOCK, *pg)                   # (13) [slides 6_qrm_05_EVT p.71]
            vrow[f"M14_AG_GEVT_{a}"] = mu - sig * genextreme.ppf(p ** (BLOCK * theta[a]), *pg) if np.isfinite(theta[a]) else np.nan   # (14) [p.51, 71]
            vrow[f"M15_AG_GPD_{a}"] = mu - sig * q_gpd                                             # (15) [slides 6_qrm_05_EVT p.71]
            vrow[f"M20_EWMA_{a}"] = m_ew[i - 1] + np.sqrt(s2_ew[i - 1]) * stats.norm.ppf(a)        # (20) EWMA [slides 8_qrm_09_14_MC p.56]
            # Expected Shortfall (return units, negative) for Point 4: ES_t = mu_t+1 + sigma_t+1 ES(Z) [slides VaR_ES_extra_slides p.5]
            erow[f"ES_AG_N_{a}"] = mu - sig * stats.norm.pdf(stats.norm.ppf(a)) / a                # Gaussian ES [slides VaR_ES_extra_slides p.4]
            erow[f"ES_AG_T_{a}"] = muT + sigT * gc.std_t_es(a, nu)                                 # Student-t ES [slides 2_qrm_02 p.39-40]
            erow[f"ES_AG_HS_{a}"] = mu + sig * z[z <= qz_hs].mean()                                # FHS ES: mean of z in the tail [slides 8_qrm_09_14_MC p.49]
            erow[f"ES_AG_GPD_{a}"] = mu - sig * gpd_es_loss(q_gpd, u, pp[0], pp[1])                # GPD ES [slides 6_qrm_05_EVT p.69]
        # PIT u_t = F_t(r_t) of each model [slides 8_qrm_09_14_MC p.94-95, Rosenblatt transform], for the Berkowitz test
        body = ecdf_pit(z, zr)                               # empirical cdf of the residuals at the realised z_t
        vrow["PIT_M09_AG_N"] = stats.norm.cdf(zr)
        vrow["PIT_M10_AG_T"] = gc.std_t_cdf((rt - muT) / sigT, nu)
        vrow["PIT_M11_AG_HS"] = body
        vrow["PIT_M12_AG_CF"] = cornish_fisher_cdf(zr, S, K)
        vrow["PIT_M13_AG_GEV"] = gev_pit(-zr, u, pg, BLOCK, body, len(L), N_u)   # EVT tail beyond u, consistent with the VaR
        th5 = theta[max(ALPHAS)]                             # the PIT needs one distribution: theta at the 95% threshold
        vrow["PIT_M14_AG_GEVT"] = gev_pit(-zr, u, pg, BLOCK * th5, body, len(L), N_u) if np.isfinite(th5) else np.nan
        vrow["PIT_M15_AG_GPD"] = gpd_sf(-zr, u, pp[0], pp[1], len(L), N_u) if -zr > u else body
        vrow["PIT_M20_EWMA"] = stats.norm.cdf((rt - m_ew[i - 1]) / np.sqrt(s2_ew[i - 1]))
        # inputs of the ES backtests (Point 4): PIT and scale sigma_t of the four GARCH-based ES approaches
        erow["PIT_AG_N"], erow["PIT_AG_T"] = vrow["PIT_M09_AG_N"], vrow["PIT_M10_AG_T"]
        erow["PIT_AG_HS"], erow["PIT_AG_GPD"] = vrow["PIT_M11_AG_HS"], vrow["PIT_M15_AG_GPD"]
        erow["SIG_AG_N"] = erow["SIG_AG_HS"] = erow["SIG_AG_GPD"] = sig   # sigma_t of McNeil-Frey [slides ES_backtesting_slides p.6]
        erow["SIG_AG_T"] = sigT
        var_rows.append(vrow); es_rows.append(erow)
        par_rows.append(dict(zip([f"N_{n}" for n in gc.PARAM_NAMES], thN)) | dict(zip([f"T_{n}" for n in gc.PARAM_NAMES + ["nu"]], thT))
                        | {"N_conv": convN, "T_conv": convT, "mu": mu, "sigma": sig, "z_mean": z.mean(), "z_var": z.var(), "z_skew": S, "z_exkurt": K, "gev_xi": -pg[0], "theta": theta[max(ALPHAS)], "theta99": theta[min(ALPHAS)],
                           "gpd_u": u, "gpd_xi": pp[0], "gpd_beta": pp[1],
                           "ewma_mean": m_ew[i - 1], "ewma_sd": np.sqrt(s2_ew[i - 1])})   # parameters of the day

    save_var(SCRIPT, name, pd.DataFrame(var_rows, index=dates))   # -> outputs/var/garch/<series>.csv (VaR and PIT)
    for sub, rows in (("es_inputs", es_rows), ("params", par_rows)):   # ES/PIT inputs (Point 4) and parameters
        d = os.path.join(OUT_DIR, sub, SCRIPT); os.makedirs(d, exist_ok=True)
        pd.DataFrame(rows, index=pd.Index(dates, name="Date")).to_csv(os.path.join(d, f"{name}.csv"))
    print(f"  {name:16s} done in {time.time() - t0:6.1f}s", flush=True)
    return name


if __name__ == "__main__":
    ensure_dirs()
    series = sys.argv[1:] or list(load_returns().columns)
    print(f"var_garch: models M09-M15, M20 on {len(series)} series, AR(1)-GJR-GARCH(1,1), window {W_ROLL}, refit every {REFIT} day(s)")
    run_parallel(run_series, series)
