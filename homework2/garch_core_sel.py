"""Homework 2 - ARMA(1,1)-APARCH(1,1) with the choice of the ARMA order and of the variance equation by BIC.
Proposal of member C to REPLACE garch_core.py (member B): same functions, same names, same order, so the scripts only
change the import. With the default switches the numbers are those of garch_core.py. Lines that differ: "# SEL".

    r_t        = c + phi * r_{t-1} + ma * eps_{t-1} + eps_t ,     eps_t = sigma_t * z_t                     # SEL: + MA(1)
    sigma^d_t  = omega + (alpha + gamma * 1{eps_{t-1} < 0}) * |eps_{t-1}|^d + beta * sigma^d_{t-1}          # SEL: power d

With d = 2 the variance equation is the GJR-GARCH of garch_core.py (gamma = 0: GARCH). With d free it is the APARCH.
z_t ~ i.i.d. with mean 0 and variance 1: Normal, standardised Student-t, or Hansen (1994) skewed-t.
The variance recursion is a linear filter in eps^2, so it is computed with scipy.signal.lfilter (C speed).
sigma2 of the first residual is set to the sample variance of the residuals (backcast).
Used by: var_garch.py (M09-M15), var_factors.py (factor GARCH, M21), var_10d.py (FHS over 10 days).

Parameter vector: [c, phi, omega, alpha, gamma, beta] + density parameters (nu, lam) + [ma, d]
  A script that saves theta and rebuilds it later must also save EXTRA_PARAMS: filter_garch reads ma and d from the
  last two entries, so a theta of garch_core.py length would be read wrongly (e.g. garch_diag.py rebuilds theta from
  the N_<PARAM_NAMES> columns saved by var_garch.py). Persistence of the variance equation: (alpha + gamma/2) kappa(d) + beta.
Selection (select_model): BIC = -2 logL + k log n of 12 candidates, mean AR in {0,1} x MA in {0,1}, variance in
{GARCH, GJR, APARCH}, Gaussian QML, on one window;                                        

Course references ("[slides X p.N]" = page N of the PDF X in "Market Risk Management slides"):
  - ARMA model with GARCH errors, Definition 4.20 [slides 4_qrm_04 p.31-32]; GARCH(1,1) [p.26-27];
    GJR-GARCH sigma2_t = omega + alpha eps2_t-1 + delta eps2_t-1 I(eps_t-1 < 0) + beta sigma2_t-1 [slides 5_qrm_03_04_addon p.40]
  - conditional (Q)ML estimation, sigma2_0 = sample variance as starting value [slides 4_qrm_04 p.33-35]
  - standardised Student-t innovations [slides 5_qrm_03_04_addon p.43]; skew-t loss distribution [slides 2_qrm_02 p.28]
  - Filtered Historical Simulation [slides 8_qrm_09_14_MC p.64-66], [slides VaR_ES_extra_slides p.1]
"""
import numpy as np                                           # arrays
from scipy import optimize, stats                            # optimiser, distributions
from scipy.signal import lfilter                             # fast linear recursion
from scipy.special import gammaln                            # log-gamma for the t / skewed-t densities

PARAM_NAMES = ["c", "phi", "omega", "alpha", "gamma", "beta"]   # order of the parameter vector theta
DIST_PARAMS = {"normal": [], "t": ["nu"], "skewt": ["nu", "lam"]}  # extra parameters of each innovation density
EXTRA_PARAMS = ["ma", "delta"]                               # SEL: last two entries of theta, after the density parameters,
                                                             # so that theta[6] = nu and theta[7] = lam as in previous version


# ------------------------------------------------------------------ Hansen (1994) skewed-t, standardised (mean 0, var 1)
def _skt_abc(nu, lam):
    """Constants a, b, c of Hansen's skewed-t (nu = degrees of freedom, lam = skewness in (-1, 1))."""
    c = np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / np.sqrt(np.pi * (nu - 2))   # normalising constant
    a = 4 * lam * c * (nu - 2) / (nu - 1)                    # shift that makes the mean 0
    b = np.sqrt(1 + 3 * lam**2 - a**2)                       # scale that makes the variance 1
    return a, b, c


def skewt_logpdf(z, nu, lam):
    """Log-density of the standardised skewed-t."""
    a, b, c = _skt_abc(nu, lam)
    s = np.where(z < -a / b, 1 - lam, 1 + lam)               # different scale on the left and right of the mode
    return np.log(b) + np.log(c) - (nu + 1) / 2 * np.log1p(((b * z + a) / s) ** 2 / (nu - 2))


def skewt_cdf(z, nu, lam):
    """Cdf of the standardised skewed-t (used for the PIT of model M21)."""
    a, b, _ = _skt_abc(nu, lam)
    z = np.asarray(z, float)
    k = np.sqrt(nu / (nu - 2))
    lo = (1 - lam) * stats.t.cdf((b * z + a) / (1 - lam) * k, nu)                                   # left branch
    hi = (1 - lam) / 2 + (1 + lam) * (stats.t.cdf((b * z + a) / (1 + lam) * k, nu) - 0.5)           # right branch
    return np.where(z < -a / b, lo, hi)


def skewt_ppf(u, nu, lam):
    """Quantile function of the standardised skewed-t (inverse of the cdf, piecewise on the two sides)."""
    a, b, _ = _skt_abc(nu, lam)
    u = np.asarray(u, float)
    k = np.sqrt((nu - 2) / nu)                               # from a Student-t with nu df to unit variance
    lo = (1 - lam) / b * k * stats.t.ppf(u / (1 - lam), nu) - a / b                            # left branch
    hi = (1 + lam) / b * k * stats.t.ppf(0.5 + (u - (1 - lam) / 2) / (1 + lam), nu) - a / b   # right branch
    return np.where(u < (1 - lam) / 2, lo, hi)               # (1-lam)/2 = probability of the left branch


def std_t_ppf(u, nu):
    """Quantile of the Student-t rescaled to unit variance."""
    return stats.t.ppf(u, nu) * np.sqrt((nu - 2) / nu)


def std_t_cdf(z, nu):
    """Cdf of the unit-variance Student-t (used for the PIT in Point 4)."""
    return stats.t.cdf(z * np.sqrt(nu / (nu - 2)), nu)


def std_t_es(a, nu):
    """Expected shortfall (lower tail, negative number) of the unit-variance Student-t at level a."""
    q = stats.t.ppf(a, nu)                                   # a-quantile of the standard t
    return -stats.t.pdf(q, nu) / a * (nu + q**2) / (nu - 1) * np.sqrt((nu - 2) / nu)   # closed form, rescaled


# ------------------------------------------------------------------ filter and likelihood
def filter_garch(theta, r):
    """Residuals eps_t, variances sigma2_t (t = 1..T-1) and the one-step-ahead forecasts (mu_{T+1}, sigma2_{T+1})."""
    c, phi, omega, alpha, gamma, beta = theta[:6]            # mean and variance parameters
    ma, d = theta[-2], theta[-1]                             # SEL: MA coefficient and power of the variance recursion
    eps = lfilter([1.0], [1.0, ma], r[1:] - c - phi * r[:-1])   # residuals eps_t = r_t - c - phi r_{t-1} - ma eps_{t-1} 
    x = omega + (alpha + gamma * (eps < 0)) * np.abs(eps) ** d   # input of the filter: sigma^d_t = x_{t-1} + beta * sigma^d_{t-1} 
    s2 = np.empty_like(eps)
    s2[0] = (eps**2).mean()                                  # first variance = sample variance [slides 4_qrm_04 p.35]
    s2[1:] = lfilter([1.0], [1.0, -beta], x[:-1], zi=[beta * s2[0] ** (d / 2)])[0] ** (2 / d)   # GJR / APARCH recursion in sigma^d [slides 5_qrm_03_04_addon p.40] 
    mu_next = c + phi * r[-1] + ma * eps[-1]                 # conditional mean forecast for T+1 
    s2_next = (x[-1] + beta * s2[-1] ** (d / 2)) ** (2 / d)   # conditional variance forecast for T+1 [slides 4_qrm_04 p.43-44] 
    return eps, s2, mu_next, s2_next


def loglik(theta, r, dist):
    """Log-likelihood of the ARMA(1,1)-APARCH(1,1) with the chosen innovation density.
    [slides 4_qrm_04 p.33-35]: conditional likelihood prod f_Z((X_t - mu_t)/sigma_t)/sigma_t given the starting values."""
    eps, s2, _, _ = filter_garch(theta, r)
    if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):      # invalid variance path -> reject these parameters
        return -1e10
    z = eps / np.sqrt(s2)                                    # standardised residuals
    if dist == "normal":                                     # Gaussian log-density (QML)
        ll = -0.5 * (np.log(2 * np.pi) + np.log(s2) + z**2)
    elif dist == "t":                                        # unit-variance Student-t log-density
        nu = theta[6]
        ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
              - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(z**2 / (nu - 2)))
    else:                                                    # Hansen skewed-t log-density (Jacobian -0.5 log s2)
        ll = skewt_logpdf(z, theta[6], theta[7]) - 0.5 * np.log(s2)
    v = ll.sum()
    return v if np.isfinite(v) else -1e10


def kappa(d):                                                
    """E|z|^d for z ~ N(0, 1) (= 1 when d = 2): stationarity (alpha + gamma/2) kappa + beta < 1 of the power recursion."""
    return 2 ** (d / 2) * np.exp(gammaln((d + 1) / 2)) / np.sqrt(np.pi)


def start_values(r, dist, aparch=False):
    """Cold-start values: typical daily equity estimates."""
    v = r.var()
    th = [r.mean(), 0.0, 0.05 * v ** (0.75 if aparch else 1.0), 0.03, 0.08, 0.88]   # c, phi, omega, alpha, gamma, beta (SEL: omega in sigma^d units)
    return np.array(th + {"normal": [], "t": [8.0], "skewt": [8.0, -0.05]}[dist] + [0.0, 1.5 if aparch else 2.0])   # + nu (+ lam) + ma, d (SEL)


def bounds(r, dist, gjr=True, ar=True, ma=False, aparch=False):
    """Box constraints of the optimiser. gjr=False fixes gamma = 0 (plain GARCH(1,1) [slides 4_qrm_04 p.26-27])."""
    v = r.var()
    om = (1e-6 * min(v, 1.0) ** 1.5, 2 * max(v, 1.0) ** 1.5) if aparch else (1e-6 * v, 2 * v)   # omega in sigma^d units
    b = [(-abs(r.mean()) - 1, abs(r.mean()) + 1), (-0.99, 0.99) if ar else (0.0, 0.0), om, (0.0, 0.5),
         (-0.5, 0.5) if gjr else (0.0, 0.0), (0.0, 0.999)]
    b += {"normal": [], "t": [(2.1, 100.0)], "skewt": [(2.1, 100.0), (-0.95, 0.95)]}[dist]   # nu > 2: finite variance
    return b + [(-0.99, 0.99) if ma else (0.0, 0.0), (0.5, 3.0) if aparch else (2.0, 2.0)]   # ma (invertible), d


def fit(r, dist="normal", start=None, gjr=True, ar=True, ma=False, aparch=False):
    """MLE (Gaussian = QML) with SLSQP under the constraints alpha + gamma >= 0 and (alpha + gamma/2) kappa(d) + beta <= 0.999.
    `start` = previous estimate (warm start); a cold start is tried too if the warm start fails.
    gjr=False: plain GARCH (gamma = 0), used for the factors as in [slides 9_qrm_06_09_14_MC_addon p.32].
    Stationarity alpha + beta < 1 [slides 4_qrm_04 p.30]; Gaussian likelihood = QML, two-stage estimation (dynamics by
    QMLE, then the innovation distribution from the standardised residuals) [slides 4_qrm_04 p.37]."""
    r = np.asarray(r, float)
    cons = [{"type": "ineq", "fun": lambda th: th[3] + th[4]},                                    # news impact >= 0 for negative shocks
            {"type": "ineq", "fun": lambda th: 0.999 - (th[3] + th[4] / 2) * kappa(th[-1]) - th[5]}]   # stationarity (kappa(d), = 1 for d = 2)
    f = lambda th: -loglik(th, r, dist) / len(r)             # objective: minus the average log-likelihood
    bnd = bounds(r, dist, gjr, ar, ma, aparch)
    lo, hi = [b[0] for b in bnd], [b[1] for b in bnd]
    best = None
    for th0 in ([start] if start is not None else []) + [start_values(r, dist, aparch)]:   # warm start first, then cold start
        th0 = np.clip(th0, lo, hi)                           # starting point inside the bounds
        res = optimize.minimize(f, th0, method="SLSQP", bounds=bnd, constraints=cons,
                                options={"maxiter": 300, "ftol": 1e-9})
        if best is None or (res.success, -res.fun) > (best.success, -best.fun):   # a converged optimum first, then the likelihood
            best = res
        if res.success and start is not None:                # warm start converged: no need for the cold start
            break
    fit.converged = bool(best.success)                       # read by var_garch.py right after the call (saved in params/)
    fit.loglik = loglik(best.x, r, dist)                     
    return best.x


# ------------------------------------------------------------------ model selection (SEL: whole section)
def n_params(r, dist="normal", **spec):
    """Number of free parameters (bounds with lo < hi): the k of the BIC."""
    return sum(lo < hi for lo, hi in bounds(np.asarray(r, float), dist, **spec))


def select_model(r, dist="normal"):
    """AIC / BIC of the 12 candidates (AR in {0,1}) x (MA in {0,1}) x (GARCH, GJR, APARCH) on the window r.
    Returns (switches of the lowest BIC, table {name: {theta, logL, k, AIC, BIC}}); a fit that does not converge gets
    logL = -inf (AIC = BIC = inf). Name of a candidate: ARMA(p,q)-<variance>, e.g. ARMA(1,0)-GJR = the model of garch_core.py.
    The table has the columns of table D4 of garch_diag.py (same k and n), plus theta for the sign-bias test on the residuals."""
    r = np.asarray(r, float)
    n = len(r) - 1                                           # observations in the likelihood (the first day is lost)
    var_specs = {"GARCH": {"gjr": False, "aparch": False}, "GJR": {"gjr": True, "aparch": False},
                 "APARCH": {"gjr": True, "aparch": True}}
    tab, specs = {}, {}
    for p in (0, 1):
        for q in (0, 1):
            for vname, vs in var_specs.items():
                spec = {"ar": bool(p), "ma": bool(q), **vs}
                name = f"ARMA({p},{q})-{vname}"
                th = fit(r, dist, **spec)
                k, ll = n_params(r, dist, **spec), fit.loglik if fit.converged else -np.inf
                tab[name] = {"theta": th, "logL": ll, "k": k, "AIC": 2 * k - 2 * ll, "BIC": k * np.log(n) - 2 * ll}
                specs[name] = spec
    best = min(tab, key=lambda m: tab[m]["BIC"])
    return specs[best], tab


# ------------------------------------------------------------------ forecasting and simulation
def forecast(theta, r):
    """Fixed parameters, data up to T: standardised residuals z_1..z_{T-1} and (mu_{T+1}, sigma_{T+1})."""
    eps, s2, mu, s2n = filter_garch(theta, np.asarray(r, float))
    return eps / np.sqrt(s2), mu, np.sqrt(s2n)


def simulate_paths(theta, r, z_pool, h, n_sim, rng):
    """Filtered Historical Simulation of h-day cumulative log returns: z drawn with replacement from z_pool,
    mean and variance recursions updated along each path. Returns an (n_sim,) array of sums of h returns.
    [slides 8_qrm_09_14_MC p.64-66]: 1) draw h innovations from the standardised residuals {z_t}; 2) update
    sigma2_T+j = f(sigma2_T+j-1; Theta) and r_T+j = mu + sigma_T+j z_T+j; 3) cumulate r_T+1:T+h; repeat N times;
    VaR = empirical quantile of the N cumulated returns [p.66], [slides VaR_ES_extra_slides p.1]."""
    c, phi, omega, alpha, gamma, beta = theta[:6]
    ma, d = theta[-2], theta[-1]                             # 
    eps, s2, _, _ = filter_garch(theta, np.asarray(r, float))    # filtered state at the end of the window
    r_prev = np.full(n_sim, r[-1]); e_prev = np.full(n_sim, eps[-1]); s2_prev = np.full(n_sim, s2[-1])   # same start for all paths
    total = np.zeros(n_sim)                                  # cumulative return of each path
    for _ in range(h):                                       # one step per day
        s2_t = (omega + (alpha + gamma * (e_prev < 0)) * np.abs(e_prev) ** d + beta * s2_prev ** (d / 2)) ** (2 / d)   # variance of the next day (SEL: power d)
        e_t = np.sqrt(s2_t) * rng.choice(z_pool, n_sim, replace=True)              # bootstrapped standardised shock [p.65, step 1]
        r_t = c + phi * r_prev + ma * e_prev + e_t           # simulated return (SEL: + MA term)
        total += r_t                                         # cumulated return r_T+1:T+h [p.65-66, step 3]
        r_prev, e_prev, s2_prev = r_t, e_t, s2_t             # state for the next step
    return total
