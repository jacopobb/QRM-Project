"""Homework 2, Point 1 - factor-based VaR (stocks and EWP only, NOT the market index):
Responsible: member C (reviewer: B). Bonus models (22+), if any, go in this script.
    mapping   r_i,t - rf_t = a_i + b_i' f_t + eta_i,t   (OLS on the 5-year rolling window, f = Fama-French Europe 5 factors)
    M16 / M17  CCC / DCC(1,1) on the factors, Gaussian, eta Gaussian and independent of the factors:
               VaR_i = rf + a_i + b_i' mu_f + z_alpha * sqrt(b_i' Sigma_f b_i + s2_eta,i)
    M18 / M19  CCC / DCC + Filtered Historical Simulation: devolatilised (and, for DCC, decorrelated) factor innovations
               taken jointly with the mapping residuals of the same day: one scenario for day t from every day of the
               window (no random draws, see the FHS block in stage_a)
    M21        X_i,t = b_i' f_t ; AR(1)-GJR-GARCH(1,1) with Hansen skewed-t innovations on X_i, VaR_i = VaR of X_i
    M22 (bonus) M21 + mapping residual eta_i,t ~ N(0, s2_eta,i) independent of X: VaR by Monte Carlo (N_SIM draws)
    M20_bis (bonus) M16 with the EWMA (RiskMetrics) mean and covariance of the factors instead of GARCH + CCC:
               VaR_i = rf + a_i + b_i' m_f + z_alpha * sqrt(b_i' S_f b_i + s2_eta,i)
Each factor follows an AR(1)-GARCH(1,1) (Gaussian QML): a diagonal VAR(1)-CCC/DCC-GARCH. EWP: weights 1/16 on the
stocks, so b_EWP = mean of the b_i and its residual is w'eta_t, whose sample variance (which includes the covariances of the
residuals across stocks) is used in the Gaussian models; in the FHS models the residuals of the same day are resampled jointly.
Factors and rf are in % (simple returns, USD, as published); stock returns are log returns in %, converted to USD
(settings_hw2.CURRENCY) so that returns, factors and risk-free rate are in the same currency - see README.
Also writes the PIT u_t = F_t(r_t) of every model (columns PIT_<model>) for the Berkowitz test of Point 2.

Course references ("[slides X p.N]" = page N of the PDF X in "Market Risk Management slides"):
  - Fama-French factors and time-series regression R_i,t - rf_t = alpha_i + sum_k beta_i,k F_k,t + eps_i,t
    [slides fama_french_slides p.4, 8-9]; observable factors as dimension reduction [slides 9_qrm_06_09_14_MC_addon p.3-4]
  - VARMA-CCC-GARCH on the factors, r_t = alpha + B F_t + eta_t with eta_t = 0 or independent Gaussian
    [slides 9_qrm_06_09_14_MC_addon p.32-33, 35]; factor models + MGARCH [slides 8_qrm_09_14_MC p.44]
  - CCC [slides 8_qrm_09_14_MC p.37-38], DCC [p.39-41]; variance-covariance VaR mu + sqrt(w' Sigma w) Phi^-1(alpha)
    [slides 8_qrm_09_14_MC p.9, 56, 62]
  - multivariate FHS: Z_s = Delta_s^-1 (X_s - mu_s), L_s = l(mu_t+1 + Delta_t+1 Z_s) [slides 8_qrm_09_14_MC p.25-26],
    Z_t = Sigma_t^-1/2 (r_t - mu) with Cholesky [p.67]

Stage A runs day by day (the factor models are common to all series); Stage B (M21-M22) runs one series per process;
Stage C (M20_bis) runs day by day like Stage A, with the betas saved by Stage A.
Report figures (outputs/figures): FF1 factor loadings of the EWP, FF2 GARCH persistence of the factors and DCC a+b.
    python var_factors.py
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import optimize, stats
from settings_hw2 import *
from common import load_returns, backtest_dates, save_var, ensure_dirs, run_parallel, sample_quantile, ecdf_pit
import garch_core as gc

warnings.filterwarnings("ignore")
SCRIPT = "factors"
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]             # Fama-French 5 factors [slides fama_french_slides p.9]
B_FILE = os.path.join(OUT_DIR, "params", SCRIPT, "betas.csv")   # betas and s2_eta of every day, read by Stage B (M21-M22)
N_SIM = 10000                                                # Monte Carlo draws per day for M22 (z and eta are continuous,
                                                             # so every draw is a new scenario, unlike the FHS of M18-M19)


# ------------------------------------------------------------------ data
def load_factors(path=FACTORS_FILE):
    """Reads the daily csv of the Kenneth French data library as downloaded (text header, then YYYYMMDD rows).
    Returns the 5 factors and the risk-free rate RF, in % per day (same reading as ff_common.load_ff of the course)."""
    rows, header = [], None
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            cells = [c.strip() for c in line.strip().split(",")]
            if header is None and "Mkt-RF" in cells:         # header line of the daily table
                header = cells[1:]
                continue
            if header is not None:
                if len(cells[0]) == 8 and cells[0].isdigit():    # data line: date YYYYMMDD + values
                    rows.append([cells[0]] + [float(c) for c in cells[1:len(header) + 1]])
                elif rows:
                    break                                    # end of the daily table (copyright line)
    if header is None:
        raise ValueError(f"{path}: header with 'Mkt-RF' not found")
    df = pd.DataFrame(rows, columns=["Date"] + header)
    df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
    return df.set_index("Date")[FACTORS + ["RF"]]            # factors and risk-free rate in % per day


def joint_data():
    """Stocks (16) and factors on the common trading days. EWP is built from the stocks inside the mapping."""
    r = load_returns(with_index=False)                       # the index is not used in the factor models
    stocks = [c for c in r.columns if c != EWP]
    return r[stocks], load_factors(), r


# ------------------------------------------------------------------ DCC(1,1), second step on the devolatilised factors
def dcc_filter(ab, Y, Pc):
    """DCC correlations as in the course: P_t = p( (1-a-b) P_c + a Y_t-1 Y_t-1' + b P_t-1 ), P_1 = P_c,
    where p() extracts the correlation matrix and Y_t are the devolatilised factors.
    [slides 8_qrm_09_14_MC p.39, eq. (134)] and [p.41]: Q_t = (1-a1-b1) P_c + a1 Y_t-1 Y_t-1' + b1 P_t-1, P_t = p(Q_t),
    recursion started from P_0 = P_c. Returns P_1..P_T (in-sample) and P_T+1 (forecast for day t)."""
    a, b = ab
    T, n = Y.shape
    P = np.empty((T + 1, n, n)); P[0] = Pc                   # P_1 = P_c (correlation targeting) [p.41]
    C = (1 - a - b) * Pc
    for t in range(T):
        Q = C + a * np.outer(Y[t], Y[t]) + b * P[t]          # Q_t+1 [p.41]
        d = np.sqrt(np.diag(Q))
        P[t + 1] = Q / np.outer(d, d)                        # P_t+1 = p(Q_t+1): correlation from covariance [p.39]
    return P[:-1], P[-1]


def dcc_nll(ab, Y, Pc):
    """Correlation part of the Gaussian log-likelihood (conditional ML [slides 8_qrm_09_14_MC p.41]), with minus sign."""
    if ab[0] < 0 or ab[1] < 0 or ab[0] + ab[1] >= 0.999:     # alpha, beta >= 0, alpha + beta < 1 [p.39]
        return 1e10
    P, _ = dcc_filter(ab, Y, Pc)
    sign, logdet = np.linalg.slogdet(P)                       # log det P_t for every t
    if np.any(sign <= 0):
        return 1e10
    quad = np.einsum("ti,ti->t", Y, np.linalg.solve(P, Y[:, :, None])[:, :, 0])   # Y_t' P_t^-1 Y_t
    return 0.5 * np.mean(logdet + quad)


def fit_dcc(Y, start=None):
    """DCC(1,1) parameters (a, b) by MLE, with P_c = sample correlation of Y (two-step estimation [slides 8_qrm_09_14_MC p.40-41])."""
    Pc = np.corrcoef(Y.T)                                     # estimate of P_c (variance targeting) [p.41]
    res = optimize.minimize(dcc_nll, start if start is not None else [0.02, 0.95], args=(Y, Pc), method="SLSQP",
                            bounds=[(0, 0.5), (0, 0.999)], constraints=[{"type": "ineq", "fun": lambda ab: 0.998 - ab[0] - ab[1]}])
    fit_dcc.converged = bool(res.success)                     # read by stage_a right after the call (as gc.fit.converged)
    return res.x, Pc


# ------------------------------------------------------------------ Stage A: M16-M19, day by day
def stage_a(stocks, F, r_all, dates):
    """M16-M19 for all series, day by day."""
    J = stocks.join(F, how="inner")                          # days with both stock returns and factors
    names = list(stocks.columns)
    w = np.full(len(names), 1 / len(names))                  # EWP weights
    th_f = [None] * len(FACTORS); ab = None                  # previous estimates (warm start)
    conv_f = [True] * len(FACTORS); conv_dcc = True          # convergence of the last estimates (saved in factor_models.csv)
    out, betas, pars = [], [], []
    t0 = time.time()
    for k, t in enumerate(dates):
        win = J.loc[J.index < t].iloc[-W_ROLL:]              # last W_ROLL common days before day t
        Fw, rf = win[FACTORS].values, win["RF"].values
        Y = win[names].values - rf[:, None]                  # excess returns R_i,t - rf_t [slides fama_french_slides p.4, 8]
        rf_next = rf[-1]                                     # risk-free rate for day t: last value known at t-1
        r_t = r_all.loc[t, names + [EWP]].values             # realised returns of day t (used only for the PIT)
        # 1) mapping: time-series OLS of every stock on the 5 factors [slides fama_french_slides p.4, 8]
        X = np.c_[np.ones(len(Fw)), Fw]                      # regressors: constant + factors
        coef = np.linalg.lstsq(X, Y, rcond=None)[0]           # (6, n_stocks)
        A, B = coef[0], coef[1:].T                            # intercepts a_i; betas B: (n_stocks, 5)
        E = Y - X @ coef                                      # mapping residuals eta_i,t
        # 2) univariate AR(1)-GARCH(1,1) on each factor [slides 9_qrm_06_09_14_MC_addon p.32]
        Z, mu_f, sd_f = [], [], []
        for j in range(len(FACTORS)):
            if k % REFIT == 0:
                th_f[j] = gc.fit(Fw[:, j], "normal", th_f[j], gjr=False)   # Gaussian QML on factor j, GARCH(1,1)
                conv_f[j] = gc.fit.converged
            z, m, s = gc.forecast(th_f[j], Fw[:, j])          # devolatilised factor Y_t = Delta_t^-1 (X_t - mu_t) and forecasts
            Z.append(z); mu_f.append(m); sd_f.append(s)
        Z, mu_f, sd_f = np.array(Z).T, np.array(mu_f), np.array(sd_f)   # Z: (W-1, 5)
        E1 = E[1:]                                              # residuals aligned with Z (AR(1) drops the first day)
        # 3) correlations: CCC (constant P_c) [slides 8_qrm_09_14_MC p.37-38] and DCC(1,1) [p.39-41]
        R_ccc = np.corrcoef(Z.T)                                # CCC: sample correlation of the devolatilised factors [p.38]
        if k % REFIT == 0:
            ab, _ = fit_dcc(Z, ab)                              # DCC parameters (a, b)
            conv_dcc = fit_dcc.converged
        R_path, R_dcc = dcc_filter(ab, Z, R_ccc)     # DCC correlations in the window and forecast for day t
        k_ols = X.shape[1]                                      # number of parameters of each mapping regression (constant + 5 factors)
        row, s2_e = {}, E.var(axis=0, ddof=k_ols)               # variances of the mapping residuals eta_i using unbiased OLS estimator  sum(eta^2)/(n - k)                                                           
        s2_ep = np.var(E @ w, ddof=k_ols)                       # variance of the EWP residual w'eta_t (= residual of the OLS of w'Y on the same regressors, hence the same n - k)
                                                        
        mean_i = rf_next + A + B @ mu_f                         # predicted mean return of every stock                               
        for lab, R, decor in (("CCC", R_ccc, None), ("DCC", R_dcc, R_path)):
            Sig = np.outer(sd_f, sd_f) * R                      # Sigma_t = Delta_t P_t Delta_t [slides 8_qrm_09_14_MC p.36-37]
            v_i = np.einsum("ij,jk,ik->i", B, Sig, B) + s2_e    # stock variance: b' Sigma b + independent eta [addon p.33]
            bp = w @ B                                          # EWP betas
            v_p = bp @ Sig @ bp + s2_ep                         # EWP variance: b_p' Sigma b_p + variance of the EWP residual w'eta
            # FHS [slides 8_qrm_09_14_MC p.25-26, 67]: e_s = L_s^-1 Y_s (L_s Cholesky of P_s), f* = mu + sd * (L_t e_s),
            # r* = rf + a + B f* + eta_s. With CCC, L_s = L_t and this is the historical simulation of Y_s itself [p.25-26].
            # One scenario from EVERY day s of the window.
            L_t = np.linalg.cholesky(R)                         # Cholesky of the correlation forecast for day t
            r_sim = np.empty((len(Z), len(names)))              # one simulated return vector per day s of the window
            for s in range(len(Z)):
                L_s = L_t if decor is None else np.linalg.cholesky(decor[s])   # CCC: same P every day; DCC: P_s of day s
                e_s = np.linalg.solve(L_s, Z[s])                # decorrelated factor shock of day s (5,)
                f_sim = mu_f + sd_f * (L_t @ e_s)               # factors for day t: shock of day s, mean/vol/correlation of day t
                r_sim[s] = rf_next + A + B @ f_sim + E1[s]      # stock returns for day t, mapping residual of the same day s
            p_sim = r_sim @ w                                   # simulated EWP return
            g = {"CCC": ("M16_CCC_N", "M18_CCC_FHS"), "DCC": ("M17_DCC_N", "M19_DCC_FHS")}[lab]
            for a in ALPHAS:
                za = stats.norm.ppf(a)
                for i, n in enumerate(names):
                    row[(n, f"{g[0]}_{a}")] = mean_i[i] + za * np.sqrt(v_i[i])   # Gaussian VaR (16 / 17) [slides 8_qrm_09_14_MC p.62]
                    row[(n, f"{g[1]}_{a}")] = sample_quantile(r_sim[:, i], a)    # FHS VaR (18 / 19): empirical quantile [p.66-67]
                row[(EWP, f"{g[0]}_{a}")] = w @ mean_i + za * np.sqrt(v_p)
                row[(EWP, f"{g[1]}_{a}")] = sample_quantile(p_sim, a)
            # PIT of the realised returns [slides 8_qrm_09_14_MC p.94-95]: Gaussian cdf, or empirical cdf of the simulations
            for i, n in enumerate(names):
                row[(n, f"PIT_{g[0]}")] = stats.norm.cdf((r_t[i] - mean_i[i]) / np.sqrt(v_i[i]))
                row[(n, f"PIT_{g[1]}")] = ecdf_pit(r_sim[:, i], r_t[i])
            row[(EWP, f"PIT_{g[0]}")] = stats.norm.cdf((r_t[-1] - w @ mean_i) / np.sqrt(v_p))
            row[(EWP, f"PIT_{g[1]}")] = ecdf_pit(p_sim, r_t[-1])
        out.append(row)
        betas.append(np.r_[np.c_[A, B, s2_e], [[w @ A, *(w @ B), s2_ep]]].ravel())   # alpha, betas and eta variance of stocks and EWP
        pars.append(np.r_[ab, [th[5] + th[3] for th in th_f], R_dcc[np.triu_indices(5, 1)],   # DCC, GARCH persistence, correlations
                          conv_dcc, conv_f])                    # convergence flags (1 = converged)
        if k % 100 == 0:
            print(f"  stage A day {k + 1}/{len(dates)} ({t.date()}), {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(out, index=dates)
    res.columns = pd.MultiIndex.from_tuples(res.columns)      # (series, model) columns
    res.index.name = "Date"
    for n in names + [EWP]:
        save_var(SCRIPT, n, res[n])                           # -> outputs/var/factors/<series>.csv (VaR and PIT)
    pdir = os.path.dirname(B_FILE); os.makedirs(pdir, exist_ok=True)   # outputs/params/factors
    cols = pd.MultiIndex.from_product([names + [EWP], ["alpha"] + FACTORS + ["s2_eta"]])
    pd.DataFrame(betas, index=pd.Index(dates, name="Date"), columns=cols).to_csv(B_FILE)   # betas and s2_eta over time (Stage B, report)
    pair = [f"rho_{FACTORS[i]}_{FACTORS[j]}" for i, j in zip(*np.triu_indices(5, 1))]
    conv_cols = ["dcc_conv"] + [f"conv_{f}" for f in FACTORS]
    P = pd.DataFrame(pars, index=pd.Index(dates, name="Date"),
                     columns=["dcc_a", "dcc_b"] + [f"persist_{f}" for f in FACTORS] + pair + conv_cols)
    P[conv_cols] = P[conv_cols].astype(int)
    P.to_csv(os.path.join(pdir, "factor_models.csv"))         # factor model parameters over time
    print("  stage A converged estimates (days out of " + str(len(dates)) + "): "
          + ", ".join(f"{c.replace('conv_', '').replace('_conv', '')} {P[c].sum()}" for c in conv_cols), flush=True)


# ------------------------------------------------------------------ Stage B: M21-M22, one series per process
def stage_b(name):
    """M21: X_t = b' f_t (beta-weighted combination of the factors), AR(1)-GJR-GARCH(1,1) with skewed-t innovations
    [slides 4_qrm_04 p.31-32], [slides 2_qrm_02 p.28]; the VaR of X is used as the VaR of the asset (no idiosyncratic
    part: it corresponds to eta_t = 0 in [slides 9_qrm_06_09_14_MC_addon p.33]).
    M22 (bonus): the same model of X plus the mapping residual eta_t ~ N(0, s2_eta), independent of the innovation of X:
    the second case of [slides 9_qrm_06_09_14_MC_addon p.33] ("eta_t is a vector of independent Gaussian random
    variables"), compared with eta_t = 0 in [p.35] ("with/without returns innovations").
    The sum skewed-t + Gaussian has
    no closed-form quantile, so the VaR comes from a Monte Carlo simulation [slides 8_qrm_09_14_MC p.46-47]."""
    t0 = time.time()
    stocks, F, r_all = joint_data()
    J = stocks.join(F, how="inner")
    dates = backtest_dates(r_all)
    bet = pd.read_csv(B_FILE, header=[0, 1], index_col=0, parse_dates=True)[name]   # betas and s2_eta of this series, every day
    i_ser = list(stocks.columns).index(name) if name in stocks.columns else len(stocks.columns)   # series number (EWP last), for the seed
    rows, th, n_conv = [], None, 0
    for k, t in enumerate(dates):
        Fw = J.loc[J.index < t, FACTORS].iloc[-W_ROLL:].values  # factors of the window
        X = Fw @ bet.loc[t, FACTORS].values                     # X = b' f with the betas of the current window
        if k % REFIT == 0:
            th = gc.fit(X, "skewt", th)                         # AR(1)-GJR-GARCH with skewed-t on X
            n_conv += gc.fit.converged                          # converged fits (printed in the log)
        _, m, s = gc.forecast(th, X)                            # forecast for day t
        # X has no constant and no risk-free rate: they are added back, so the VaR refers to the total return
        # r = rf + a + b'f (+ eta = 0), consistently with the mapping r - rf = a + b'f + eta
        shift = J.loc[J.index < t, "RF"].iloc[-1] + bet.loc[t, "alpha"]   # rf known at t-1 + intercept a of the window
        row = {f"M21_X_SKT_{a}": shift + m + s * gc.skewt_ppf(a, th[6], th[7]) for a in ALPHAS}   # (21): rf + a + mu + sigma q_skt(alpha)
        row["PIT_M21_X_SKT"] = float(gc.skewt_cdf((r_all.loc[t, name] - shift - m) / s, th[6], th[7]))   # PIT of the realised return
        
        # (22) M21 + eta: Monte Carlo [slides 8_qrm_09_14_MC p.46-47] with z ~ skewed-t (inverse cdf of uniform draws) and
        # eta ~ N(0, s2_eta) drawn independently [slides 9_qrm_06_09_14_MC_addon p.33]
        rng = np.random.default_rng([SEED, i_ser, k])           # different draws for eache series on which the function is runned
        z = gc.skewt_ppf(rng.random(N_SIM), th[6], th[7])       # skewed-t innovations of X: z = F_skt^-1(U), U uniform
        #(10000,) 
        eta = rng.normal(0.0, np.sqrt(bet.loc[t, "s2_eta"]), N_SIM)   # Gaussian mapping residuals (variance of the window, n - k)
        #(10000,)  
        r_sim = shift + m + s * z + eta                         # simulated returns of day t: rf + a + mu_X + sigma_X z + eta
        #(10000,) = () + () + () * (10000,) + (10000,) 
        for a in ALPHAS:
            row[f"M22_X_SKT_ETA_{a}"] = sample_quantile(r_sim, a)   # empirical quantile of the simulations [p.47-48]
        row["PIT_M22_X_SKT_ETA"] = ecdf_pit(r_sim, r_all.loc[t, name])   # PIT: empirical cdf of the simulations at r_t
        rows.append(row)
    save_var(SCRIPT + "_x", name, pd.DataFrame(rows, index=dates))   # -> outputs/var/factors_x/<series>.csv (VaR and PIT)
    n_fit = (len(dates) - 1) // REFIT + 1                       # number of estimations
    print(f"  M21-M22 {name:16s} done in {time.time() - t0:6.1f}s, converged {n_conv}/{n_fit}", flush=True)
    return name


# ------------------------------------------------------------------ Stage C: M20_bis (bonus), day by day
def ewma_mean_cov(F, lam=EWMA_LAMBDA, n_init=60):
    """Multivariate version of var_garch.ewma_mean_var (model 20), on the factors. Forecasts for day t+1 with data up to t:
        m_{t+1} = lam*m_t + (1-lam)*f_t ,   S_{t+1} = lam*S_t + (1-lam)*(f_t - m_t)(f_t - m_t)'
    RiskMetrics covariance matrix, same lambda for every variance and covariance [slides 8_qrm_09_14_MC p.53-56].
    Same start and whole-sample recursion as ewma_mean_var (weight of the start after 5 years: lam^1260 ~ 1e-34)."""
    T, n = F.shape
    m = np.empty((T + 1, n)); S = np.empty((T + 1, n, n))
    m[0], S[0] = F[:n_init].mean(axis=0), np.cov(F[:n_init].T)   # starting values
    for t in range(T):
        d = F[t] - m[t]                                       # factor shock around the EWMA mean
        S[t + 1] = lam * S[t] + (1 - lam) * np.outer(d, d)    # EWMA covariance [p.55]
        m[t + 1] = lam * m[t] + (1 - lam) * F[t]              # EWMA mean
    m[:n_init] = np.nan; S[:n_init] = np.nan                  # no forecasts for the first n_init days
    return m[1:], S[1:]                                       # element t = forecast for day t+1


def stage_c(stocks, F, r_all, dates):
    """M20_bis (bonus): model 16 with the factor mean and covariance from EWMA (fixed lambda, nothing estimated)
    instead of AR(1)-GARCH + CCC; model 20 (EWMA on the return itself) moved to the factors. Same mapping, betas and
    s2_eta of Stage A (betas.csv, EWP included), eta Gaussian and independent of the factors [slides 9_qrm_06_09_14_MC_addon p.33]:
        VaR_i = rf + a_i + b_i' m_f + sqrt(b_i' S_f b_i + s2_eta,i) Phi^-1(alpha)   [slides 8_qrm_09_14_MC p.56, 62]"""
    J = stocks.join(F, how="inner")                          # same common days as Stage A
    m_f, S_f = ewma_mean_cov(J[FACTORS].values)              # element i = forecast for the common day after day i
    bet = pd.read_csv(B_FILE, header=[0, 1], index_col=0, parse_dates=True)   # betas and s2_eta of every series, every day
    names = list(stocks.columns) + [EWP]
    out = {n: [] for n in names}
    for t in dates:
        i = J.index.searchsorted(t) - 1                      # last common day before t: data up to t-1
        rf_next, m, S = J["RF"].iloc[i], m_f[i], S_f[i]       # rf known at t-1, EWMA forecasts of the factors for day t
        for n in names:
            a_n, b_n, s2_eta = bet.loc[t, (n, "alpha")], bet.loc[t, n][FACTORS].values, bet.loc[t, (n, "s2_eta")]
            mean = rf_next + a_n + b_n @ m                          # predicted mean return of series n
            sd = np.sqrt(b_n @ S @ b_n + s2_eta)                     #predicted cvolatility  of series n
            row = {f"M20_bis_{a}": mean + sd * stats.norm.ppf(a) for a in ALPHAS}   # Gaussian VaR (20-bis)
            row["PIT_M20_bis"] = stats.norm.cdf((r_all.loc[t, n] - mean) / sd)    # PIT of the realised return
            out[n].append(row)
    for n in names:
        save_var(SCRIPT + "_ewma", n, pd.DataFrame(out[n], index=dates))   # -> outputs/var/factors_ewma/<series>.csv
    print(f"  M20_bis done: {len(names)} series, {len(dates)} days", flush=True)


# ------------------------------------------------------------------ report figures, from the Stage A outputs
def factor_figures():
    """FF1: factor loadings of the EWP over the backtest (betas.csv). FF2: GARCH persistence alpha + beta of each factor
    and DCC a + b (factor_models.csv)."""
    bet = pd.read_csv(B_FILE, header=[0, 1], index_col=0, parse_dates=True)[EWP]
    P = pd.read_csv(os.path.join(os.path.dirname(B_FILE), "factor_models.csv"), index_col=0, parse_dates=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    for name, title, lines in (("FF1_factor_betas_EWP", "EWP: factor loadings $b_P$ (rolling 1260 days)", {f: bet[f] for f in FACTORS}),
                               ("FF2_factor_persistence", r"GARCH persistence $\alpha_j+\beta_j$ and DCC $a+b$",
                                {**{f: P[f"persist_{f}"] for f in FACTORS}, "DCC a+b": P.dcc_a + P.dcc_b})):
        fig, ax = plt.subplots(figsize=(7, 3))
        for lab, y in lines.items():
            ax.plot(y.index, y, lw=1.2, label=lab, **({"color": "k", "ls": "--"} if lab == "DCC a+b" else {}))
        ax.set_title(title); ax.legend(ncol=6, fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    ensure_dirs()
    if not os.path.exists(FACTORS_FILE):                      # factors not downloaded yet
        sys.exit(f"ERROR: {FACTORS_FILE} not found. Download 'Europe 5 Factors [Daily]' (CSV) from the Kenneth French "
                 f"data library, unzip it and save the csv with this name.")
    stocks, F, r_all = joint_data()
    dates = backtest_dates(r_all)
    print(f"var_factors: {len(stocks.columns)} stocks + EWP, factors {F.index[0].date()} - {F.index[-1].date()}, "
          f"{len(stocks.join(F, how='inner'))} common days")
    if F.index[-1] < dates[-1] - pd.Timedelta(days=7):        # factors must cover the whole backtest
        print(f"WARNING: the factors end on {F.index[-1].date()}, before the end of the backtest ({dates[-1].date()}).")
    if "--only-m21" not in sys.argv:
        stage_a(stocks, F, r_all, dates)                      # M16-M19
        stage_c(stocks, F, r_all, dates)                      # M20_bis (needs the betas of Stage A)
        factor_figures()                                      # FF1, FF2 for the report
    run_parallel(stage_b, list(stocks.columns) + [EWP])       # M21-M22
