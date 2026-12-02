"""Homework 2 - statistical tests and loss functions shared by the backtesting scripts (Points 2, 3, 4).
Responsible: member D (reviewer: A); the ES-specific code (FZ0 loss, ES tests) is in es_hw2.py (member A).
All functions take numpy arrays; VaR/ES are return quantiles (negative numbers), hit I_t = 1{r_t < VaR_t}.

Course references in the comments: "[slides X p.N]" = page N of the PDF file X in the folder
"Market Risk Management slides" (or "Systemic Risk (and Quantile Regression)" for QR 2026.pdf).
"""
import numpy as np
from scipy import stats, optimize
from scipy.special import xlogy                              # x*log(y) with 0*log(0) = 0 (no hits / no transitions)


# ------------------------------------------------------------------ VaR coverage / independence
def kupiec_uc(I, a):
    """Kupiec (1995) unconditional coverage: LR_uc = -2 log[L(a)/L(pi_hat)] ~ chi2(1).
    [slides 8_qrm_09_14_MC p.89-90]: Hit H_t ~ Bernoulli(alpha) under H0, LR_UC with k exceedances out of M days;
    same formula as kupiec() in the professor's caviar_analysis.py."""
    n, n1 = len(I), int(I.sum()); n0 = n - n1; ph = n1 / n   # days M, hits k, non-hits, p_hat = k/M  [p.90]
    lr = -2 * (xlogy(n0, 1 - a) + xlogy(n1, a) - xlogy(n0, 1 - ph) - xlogy(n1, ph))   # LR_UC [p.90]
    return lr, stats.chi2.sf(lr, 1)                          # ~ chi2(1) [p.90]


def christoffersen_ind(I):
    """Christoffersen (1998) independence: first-order Markov chain vs i.i.d. hits, LR_ind ~ chi2(1).
    [slides 8_qrm_09_14_MC p.91-93]: transition probabilities p_ij, likelihoods L_m and L_b, LR_I = 2log L_m - 2log L_b."""
    a, b = I[:-1], I[1:]                                     # hit yesterday, hit today
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())   # transitions n_ij [p.91]
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)   # ML estimates [p.92]
    l0 = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)       # log L_b: Bernoulli, independence [p.92]
    l1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)   # log L_m: Markov chain [p.92]
    lr = max(-2 * (l0 - l1), 0.0)                            # LR_I [p.93]
    return lr, stats.chi2.sf(lr, 1), n11                     # ~ chi2(1); n11 = consecutive hits


def christoffersen_cc(I, a):
    """Conditional coverage LR_cc = LR_uc + LR_ind ~ chi2(2).  [slides 8_qrm_09_14_MC p.93]"""
    lr = kupiec_uc(I, a)[0] + christoffersen_ind(I)[0]       # LR_CC = LR_UC + LR_I [p.93]
    return lr, stats.chi2.sf(lr, 2)                          # ~ chi2(2) [p.93]


def berkowitz(u, a):
    """Berkowitz (2001) test on the PIT u_t = F_t(r_t) of the VaR model.
    [slides 8_qrm_09_14_MC p.94-97]:
      - Rosenblatt (1952): x_t = F_t(r_t) ~ U(0,1) under a correct model [p.94-95];
      - z_t = Phi^-1(x_t) ~ i.i.d. N(0,1) [p.95];
      - whole density: AR(1) z_t - mu = phi (z_{t-1} - mu) + e_t, e_t ~ N(0, sigma^2), H0: phi = 0, mu = 0, sigma = 1 [p.96];
        the TEST OF INDEPENDENCE required by the assignment is the LR test of phi = 0 (mu, sigma free) ~ chi2(1);
        the joint test (phi, mu, sigma) = (0, 0, 1) is the LR test ~ chi2(3);
      - tail test: z censored at VaR = Phi^-1(alpha), truncated-Normal likelihood in (mu, sigma),
        H0: mu = 0, sigma = 1, LR ~ chi2(2) [p.96-97].
    Returns a dict with the three LR statistics and p-values."""
    z = stats.norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))           # z_t = Phi^-1(x_t) [p.95] (clip: avoid +-infinity)
    y, x = z[1:], z[:-1]
    n = len(y)
    X = np.c_[np.ones(n), x]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]              # conditional Gaussian MLE of the AR(1) = OLS
    s2 = np.mean((y - X @ beta) ** 2)                        # ML variance of the AR(1) innovations
    ll1 = -0.5 * n * (np.log(2 * np.pi * s2) + 1)            # log-likelihood, unrestricted AR(1)
    s2_0 = np.var(y)                                         # phi = 0: i.i.d. N(mu, sigma^2), mu and sigma free
    ll0 = -0.5 * n * (np.log(2 * np.pi * s2_0) + 1)
    ll00 = np.sum(stats.norm.logpdf(y))                      # phi = 0, mu = 0, sigma = 1
    lr_ind = max(2 * (ll1 - ll0), 0.0)                       # independence: phi = 0
    lr_joint = max(2 * (ll1 - ll00), 0.0)                    # joint: (phi, mu, sigma) = (0, 0, 1)
    # tail test on the censored variable z* = z if z <= VaR, VaR otherwise, with VaR = Phi^-1(alpha) [p.96]
    c = stats.norm.ppf(a)
    tail, body = z[z <= c], int((z > c).sum())
    def ll_tail(th):                                         # truncated-Normal log-likelihood LogL(mu, sigma) [p.97]
        mu, sg = th[0], np.exp(th[1])
        return np.sum(stats.norm.logpdf((tail - mu) / sg) - np.log(sg)) + body * stats.norm.logsf((c - mu) / sg)
    if len(tail) >= 2:
        res = optimize.minimize(lambda th: -ll_tail(th), [0.0, 0.0], method="Nelder-Mead")
        lr_tail = max(2 * (-res.fun - ll_tail([0.0, 0.0])), 0.0)   # H0: mu = 0, sigma = 1 [p.97]
    else:
        lr_tail = np.nan                                     # fewer than 2 tail observations: not defined
    return {"ind_LR": lr_ind, "ind_p": stats.chi2.sf(lr_ind, 1),
            "joint_LR": lr_joint, "joint_p": stats.chi2.sf(lr_joint, 3),
            "tail_LR": lr_tail, "tail_p": stats.chi2.sf(lr_tail, 2) if np.isfinite(lr_tail) else np.nan}   # chi2(2) [p.97]


def dq_test(I, var, a, lags=4):
    """Engle-Manganelli (2004) Dynamic Quantile test: regress Hit_t = I_t - a on a constant, Hit_{t-1..t-lags}
    and VaR_t; DQ = b' X'X b / (a(1-a)) ~ chi2(lags + 2) under H0 (all coefficients zero).
    [slides 8_qrm_09_14_MC p.98-100]: Hit*_t = I(r_t < VaR_t) - alpha, auxiliary regression on information at t,
    DQ = delta' Z'Z delta / (alpha(1-alpha)) ~ chi2(q+1); [slides QR 2026 p.67]. Same regressors (constant, 4 lagged
    hits, VaR_t) and statistic as dq_test() in the professor's caviar_analysis.py."""
    H = I - a                                                # Hit*_t [p.98]
    T = len(H)
    X = np.column_stack([np.ones(T - lags)] + [H[lags - j - 1:T - j - 1] for j in range(lags)] + [var[lags:]])   # Z_t [p.99]
    y = H[lags:]
    b = np.linalg.pinv(X.T @ X) @ X.T @ y                    # OLS delta_hat (pinv: robust to collinearity with few hits)
    dq = b @ X.T @ X @ b / (a * (1 - a))                     # DQ statistic [p.100]
    return dq, stats.chi2.sf(dq, X.shape[1])                 # ~ chi2(q+1), q+1 = number of regressors [p.100]


# ------------------------------------------------------------------ loss functions
def tick_loss(r, var, a):
    """Check (tick) loss rho_alpha(r - VaR) = (alpha - 1{r < VaR})(r - VaR).
    [slides QR 2026 p.3-5]: check function of Koenker and Bassett, whose expected value is minimised by the
    alpha-quantile, i.e. by the VaR; [p.61-62]: used to compare VaR (CAViaR) models. Used for the MCS."""
    return (a - (r < var)) * (r - var)


def lopez_loss(r, var, a=None):
    """Lopez (1999) magnitude loss: 1 + (r - VaR)^2 on violation days, 0 otherwise.
    [slides 8_qrm_09_14_MC p.103] (Loss_2); [slides 9_qrm_06_09_14_MC_addon p.43-46] used in the DM tests."""
    return np.where(r < var, 1 + (r - var) ** 2, 0.0)


def qa_loss(r, var, a=None):
    """Quadratic absolute loss (|r| - |VaR|)^2 on every day of the backtest.
    [slides 8_qrm_09_14_MC p.106-107]: f = (|r_t| - |VaR|)^2 h(r_t) of the general loss of Caporin (2008), here with
    h(r_t) = 1 (whole support: it also penalises a VaR that is too conservative, opportunity cost [p.104-105]);
    [slides 9_qrm_06_09_14_MC_addon p.43, 45, 47] "quadratic absolute loss (for the entire time series)" in the DM tests."""
    return (np.abs(r) - np.abs(var)) ** 2


# ------------------------------------------------------------------ Diebold-Mariano
def nw_lrv(d, lags=None):
    """Newey-West long-run variance of d (Bartlett kernel): robust (HAC) variance [slides Slide_MCS p.4]."""
    T = len(d); d = d - d.mean()
    if lags is None:
        lags = int(np.floor(4 * (T / 100) ** (2 / 9)))       # usual automatic lag length
    v = d @ d / T                                            # variance
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / T # weighted autocovariances
    return v


def diebold_mariano(l1, l2, lags=None):
    """DM test on d = l1 - l2 (H0: equal expected loss). stat < 0: model 1 better. Two-sided p-value, N(0,1).
    [slides Slide_MCS p.2-4]: H0 E[l^m] = E[l^i], DM(m,i) = sqrt(T) mean(l^m - l^i) / sqrt(Var) -> N(0,1), robust variance;
    DM > 0: the loss of m is larger, i is preferred [p.4]. [slides 8_qrm_09_14_MC p.108]."""
    d = l1 - l2                                              # loss differential l^m - l^i [p.3]
    v = nw_lrv(d, lags)
    if v <= 0:                                               # identical losses
        return np.nan, np.nan
    s = d.mean() / np.sqrt(v / len(d))                       # DM statistic [p.3]
    return s, 2 * stats.norm.sf(abs(s))


# ------------------------------------------------------------------ Model Confidence Set
def block_indices(T, B, block, rng):
    """Circular block bootstrap: B index vectors of length T [slides Slide_MCS p.7: circular or stationary bootstrap]."""
    nb = int(np.ceil(T / block))                             # blocks per bootstrap sample
    starts = rng.integers(0, T, (B, nb))                     # random block starts
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % T   # consecutive days, wrapping at the end
    return idx.reshape(B, -1)[:, :T]


def mcs(L, names, alpha=0.10, B=1000, block=10, seed=42):
    """Model Confidence Set of Hansen, Lunde and Nason (2011), range statistic t_R.
    [slides Slide_MCS p.6-10]:
      - H0: all models in the set have the same expected loss [p.6];
      - t_R = max_{i,m} |L_i - L_m| / sqrt(Var(L_i - L_m)), variance and null distribution by circular bootstrap [p.7];
      - if H0 is rejected the worst model, argmax_i LF_i / sqrt(Var(LF_i)) with LF_i = sum_m (L_i - L_m), is removed [p.8];
      - recursive procedure; MCS p-value of the j-th excluded model = max of the p-values up to step j, last model = 1 [p.9-10].
    L: (T, m) losses. Returns a dict name -> MCS p-value; models with p-value >= alpha are in the MCS."""
    L = np.asarray(L, float); T, m = L.shape
    rng = np.random.default_rng(seed)
    idx = block_indices(T, B, block, rng)                    # same bootstrap samples for every elimination step
    Lbar = L.mean(axis=0)                                    # sample average loss of each model [p.6]
    Lbar_b = np.vstack([L[idx[i:i + 100]].mean(axis=1) for i in range(0, B, 100)])   # (B, m) bootstrap averages
    alive = list(range(m)); pvals = {}; pmax = 0.0           # models still in the set
    while len(alive) > 1:
        lb, lbb = Lbar[alive], Lbar_b[:, alive]
        D = lb[:, None] - lb[None, :]                        # pairwise L_i - L_m
        Db = lbb[:, :, None] - lbb[:, None, :]               # bootstrap pairwise differences (B, k, k)
        vD = ((Db - D) ** 2).mean(axis=0)                    # bootstrap Var(L_i - L_m) [p.7]
        vD[vD <= 1e-30] = np.nan                             # identical models: pair not informative
        if np.all(np.isnan(vD)):                             # remaining models have identical losses: none can be removed
            break
        tR = np.nanmax(np.abs(D) / np.sqrt(vD))              # t_R statistic [p.7]
        tRb = np.nanmax(np.abs(Db - D) / np.sqrt(vD), axis=(1, 2))   # bootstrap distribution of t_R under H0
        p = (tRb >= tR).mean()                               # p-value of H0 [p.7]
        pmax = max(pmax, p)                                  # MCS p-value: max of the p-values so far [p.9]
        LF, LFb = D.sum(axis=1), Db.sum(axis=2)              # LF_i = sum_m (L_i - L_m) [p.8]
        vLF = ((LFb - LF) ** 2).mean(axis=0)
        vLF[vLF <= 1e-30] = np.nan
        worst = alive[int(np.nanargmax(LF / np.sqrt(vLF)))] # elimination rule argmax LF_i Var(LF_i)^-1/2 [p.8]
        pvals[names[worst]] = pmax
        alive.remove(worst)                                  # eliminate it and repeat [p.9]
    for j in alive:
        pvals[names[j]] = 1.0                                # surviving model(s): p-value 1 [p.9]
    return pvals
