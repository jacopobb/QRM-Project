from config import alpha, beta, pairs, pair_x2, window
from risk_estimator import estimate_risk_measures
from arch import arch_model
from joblib import Parallel, delayed
from scipy.optimize import brentq, minimize
from scipy.signal import lfilter
from scipy.special import gammaln, ndtr, ndtri, stdtr, stdtrit
from scipy.stats import norm, t
import pandas as pd
import numpy as np

#Points and weights of the integral used for the CoVaR, we compute them only once
NODES, WEIGHTS = np.polynomial.legendre.leggauss(400)


def standard_covar(rho, a, b, nu=None):
    #CoVaR of two standard variables with correlation rho: the x that solves P(r1 <= q, r2 <= x) = a * b
    #nu = None is the normal, otherwise it is a t with nu degrees of freedom
    #We take 400 crisis values u of r1 (all below q), with the weights of the Gauss-Legendre integral
    probability, weights = a * (NODES + 1) / 2, a * WEIGHTS / 2

    if nu is None:
        u = ndtri(probability)
        scale = np.sqrt(1 - rho ** 2)
        joint_probability = lambda x: weights @ ndtr((x - rho * u) / scale)
    else:
        u = stdtrit(nu, probability)
        scale = np.sqrt((1 - rho ** 2) * (nu + u ** 2) / (nu + 1))
        joint_probability = lambda x: weights @ stdtr(nu + 1, (x - rho * u) / scale)

    #We look for the solution between low and 50, low moves down if the tail is very heavy
    low = -10
    while joint_probability(low) > a * b:
        low = low * 2
    return brentq(lambda x: joint_probability(x) - a * b, low, 50)


def parametric_measures(s1, s2, rho, a, b, nu=None, x=None):
    #VaR, CoVaR and MES with a formula, from the two volatilities and the correlation
    if x is None:
        x = standard_covar(rho, a, b, nu)
    if nu is None:
        q = norm.ppf(a)
        return s1 * q, s2 * x, -rho * s2 * norm.pdf(q) / a

    #For the t, k brings the variance back to 1
    q = t.ppf(a, nu)
    k = np.sqrt((nu - 2) / nu)
    return s1 * k * q, s2 * k * x, -rho * s2 * k * t.pdf(q, nu) / a * (nu + q ** 2) / (nu - 1)


def estimate_normal(realized_variance, a, b):
    #A. Normal: RV and RC of the day are the variances and the covariance
    rv = realized_variance[realized_variance['Other'] == pair_x2]
    s1, s2 = np.sqrt(rv['RV1']), np.sqrt(rv['RV2'])
    rho = rv['RC'] / (s1 * s2)

    #The standard CoVaR depends only on rho: we solve it for 199 values of rho and we interpolate
    grid = np.linspace(-0.99, 0.99, 199)
    x = np.interp(rho, grid, [standard_covar(g, a, b) for g in grid])

    var, covar, mes = parametric_measures(s1, s2, rho, a, b, x=x)
    return pd.DataFrame({'Day': rv['Day'], 'Method': 'norm', 'Minutes': rv['Minutes'], 'Alpha': a, 'Beta': b,
                         'Crisis': rv['Crisis'], 'Other': pair_x2, 'VaR': var, 'CoVaR': covar, 'MES': mes})


def fit_garch(returns):
    #GARCH(1,1) with zero mean. We multiply by 1000: with 100 the variance of EURCHF is too small and the optimizer stops too early
    model = arch_model(returns * 1000, mean='Zero', p=1, q=1, rescale=False)
    variance = (returns * 1000).var()

    #Different starting points for alpha and beta (None is the one of the package), we keep the one with the best likelihood
    starts = [None] + [np.array([variance * (1 - a - b), a, b]) for a, b in [(0.05, 0.93), (0.1, 0.8), (0.001, 0.998)]]
    fits = [model.fit(disp='off', show_warning=False, starting_values=start) for start in starts]
    return max(fits, key=lambda fit: fit.loglikelihood)


def dcc_correlation(phi, psi, e1, e2):
    #Correlation of every day: Q_t = S * (1 - phi - psi) + phi * e_t-1 * e'_t-1 + psi * Q_t-1, starting from S
    q = []
    for product in (e1 * e1, e2 * e2, e1 * e2):
        s = product.mean()
        q.append(s + lfilter([0, phi], [1, -psi], product - s))
    return q[2] / np.sqrt(q[0] * q[1])


def fit_dcc(e1, e2, student):
    #We estimate phi and psi (and nu for the t) with the maximum likelihood
    def minus_likelihood(parameters):
        #persistence = phi + psi is always below 1, share is the part of phi
        persistence, share = parameters[0], parameters[1]
        rho = dcc_correlation(persistence * share, persistence * (1 - share), e1, e2)
        distance = (e1 ** 2 + e2 ** 2 - 2 * rho * e1 * e2) / (1 - rho ** 2)
        if not student:
            return np.mean(0.5 * np.log(1 - rho ** 2) + 0.5 * distance)
        nu = parameters[2]
        constant = gammaln((nu + 2) / 2) - gammaln(nu / 2) - np.log(nu - 2)
        return np.mean(0.5 * np.log(1 - rho ** 2) + (nu + 2) / 2 * np.log(1 + distance / (nu - 2))) - constant

    #Two starting points, we keep the best one
    bounds = [(0, 0.9999), (0.0001, 0.9999)] + ([(2.05, 200)] if student else [])
    fits = [minimize(minus_likelihood, start + ([8] if student else []), bounds=bounds, method='L-BFGS-B')
            for start in ([0.97, 0.03], [0.8, 0.1])]
    best = min(fits, key=lambda fit: fit.fun).x
    phi, psi = best[0] * best[1], best[0] * (1 - best[1])
    return phi, psi, best[2] if student else None


def estimate_day(day, returns):
    #B and C. DCC-GARCH and historical simulation for one day, returns is the window that ends with that day
    rows, parameters = [], []

    #GARCH(1,1) with zero mean for each pair
    volatility, shocks = {}, {}
    for pair in returns.columns:
        garch = fit_garch(returns[pair])
        volatility[pair] = garch.conditional_volatility.iloc[-1] / 1000
        shocks[pair] = garch.std_resid.to_numpy()

    for pair in returns.columns.drop(pair_x2):
        #Historical simulation: the Eq. (1) on the daily returns of the window
        r1, r2 = returns[pair].to_numpy(), returns[pair_x2].to_numpy()
        for a, b in zip(alpha, beta):
            rows.append((day, 'HS', 1440, a, b, pair, pair_x2, *estimate_risk_measures(r1, r2, a, b)))

        #DCC with normal shocks and with t shocks
        for method, student in [('DCC-n', False), ('DCC-t', True)]:
            phi, psi, nu = fit_dcc(shocks[pair], shocks[pair_x2], student)
            rho = dcc_correlation(phi, psi, shocks[pair], shocks[pair_x2])[-1]
            parameters.append((day, method, pair, pair_x2, phi, psi, nu, volatility[pair], volatility[pair_x2], rho))
            for a, b in zip(alpha, beta):
                measures = parametric_measures(volatility[pair], volatility[pair_x2], rho, a, b, nu)
                rows.append((day, method, 1440, a, b, pair, pair_x2, *measures))

    return rows, parameters


if __name__ == "__main__":
    realized_variance = pd.read_csv("Dataset/realized_variance.csv", parse_dates=['Day'])
    daily_returns = pd.read_csv("Dataset/daily_returns.csv", index_col='Day', parse_dates=['Day'])[pairs]

    #HS and DCC-GARCH: one window for each day, the first day is the number 3401
    days = range(window, len(daily_returns) + 1)
    print(f"HS and DCC-GARCH: {len(days)} days, from {daily_returns.index[window - 1].date()}")
    output = Parallel(n_jobs=-1, verbose=5)(
        delayed(estimate_day)(daily_returns.index[i - 1], daily_returns.iloc[i - window:i]) for i in days)

    columns = ['Day', 'Method', 'Minutes', 'Alpha', 'Beta', 'Crisis', 'Other', 'VaR', 'CoVaR', 'MES']
    daily_models = pd.DataFrame([row for rows, _ in output for row in rows], columns=columns)

    parameters = pd.DataFrame([row for _, rows in output for row in rows], columns=[
        'Day', 'Method', 'Crisis', 'Other', 'Phi', 'Psi', 'Nu', 'Vol1', 'Vol2', 'Rho'])
    parameters.to_csv("Dataset/dcc_parameters.csv", index=False)
    print("Biggest phi + psi, it must be below 1:", (parameters['Phi'] + parameters['Psi']).max())
    print(parameters.groupby(['Crisis', 'Method'])[['Phi', 'Psi', 'Nu', 'Vol1', 'Vol2', 'Rho']].median().round(4))

    #One csv for each couple of alpha and beta, as for the realized measures
    for a, b in zip(alpha, beta):
        benchmarks = pd.concat([estimate_normal(realized_variance, a, b),
                                daily_models[(daily_models['Alpha'] == a) & (daily_models['Beta'] == b)]], ignore_index=True)
        benchmarks.to_csv(f"Dataset/benchmarks_{a * 100:g}_{b * 100:g}.csv", index=False)

        #We print the median only for the days that all the models have
        common = benchmarks[benchmarks['Day'] >= daily_returns.index[window - 1]]
        print(f"Alpha {a * 100:g}%, Beta {b * 100:g}%")
        print(benchmarks.shape)
        print(common.groupby(['Method', 'Minutes'])[['VaR', 'CoVaR', 'MES']].median().round(5))
