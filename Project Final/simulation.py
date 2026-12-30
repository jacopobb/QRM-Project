from config import alpha, beta, H, var_x1, var_x2, rho, var_u1, var_u2, n_days, seed, dof, pair_x1, pair_x2, n_values, c_test
from risk_estimator import estimate_risk_measures
from joblib import Parallel, delayed
import pandas as pd
import numpy as np


def estimate_parameters(pair_x1, pair_x2):
    #We estimate the parameters of the simulation from our realized variances, with the median day
    rv = pd.read_csv("Dataset/realized_variance.csv")
    rv = rv[(rv['Crisis'] == pair_x1) & (rv['Other'] == pair_x2)].copy()
    rv['Corr'] = rv['RC'] / np.sqrt(rv['RV1'] * rv['RV2'])
    median = rv.groupby('Minutes')[['RV1', 'RV2', 'Corr']].median()

    #Noise: the realized variance is var_x + 2 * c * var_u, so we compare 1 minute (c = 1440) and 10 minutes (c = 144)
    var_u = (median.loc[1] - median.loc[10]) / (2 * (1440 - 144))

    #True variance: the realized variance at 1 minute without the noise
    var_x = median.loc[1] - 2 * 1440 * var_u

    #The correlation is taken at 10 minutes, where there is less noise
    return {'var_x1': float(var_x['RV1']), 'var_x2': float(var_x['RV2']), 'rho': float(median.loc[10, 'Corr']),
            'var_u1': float(var_u['RV1']), 'var_u2': float(var_u['RV2'])}


def draw_returns(distribution, sigma, size, rng):
    #We draw returns for two pairs from a normal or from a t distribution (Section 5), sigma is the covariance matrix of both
    #The two correlated normals are written by hand: rng.multivariate_normal crashes inside the parallel workers on Mac
    std_x1 = np.sqrt(sigma[0, 0])
    slope = sigma[0, 1] / std_x1
    std_x2 = np.sqrt(sigma[1, 1] - slope ** 2)
    z = rng.standard_normal((size, 2))
    returns = np.column_stack([std_x1 * z[:, 0], slope * z[:, 0] + std_x2 * z[:, 1]])

    if distribution == 't':
        #A t is a normal divided by a random number: with (dof - 2) the covariance is sigma, the one we measured
        chi2 = rng.chisquare(dof, size=(size, 1))
        returns = returns * np.sqrt((dof - 2) / chi2)
    return returns


def simulate_day(p, distribution, n, day):
    #We simulate one day of n returns: the true ones and the ones we observe with the noise
    rng = np.random.default_rng([seed, n, day])
    cov = p['rho'] * np.sqrt(p['var_x1'] * p['var_x2'])
    sigma = np.array([[p['var_x1'], cov], [cov, p['var_x2']]])

    #The covariance matrix is daily so we divide it by n
    true_returns = draw_returns(distribution, sigma / n, n, rng)

    #Noise: one for each price, so in the returns there is the difference between two consecutive noises
    noise = rng.normal(0, [np.sqrt(p['var_u1']), np.sqrt(p['var_u2'])], size=(n + 1, 2))
    return true_returns, true_returns + np.diff(noise, axis=0)


def estimate_methods(returns, c, a, b):
    #Overlapping and subsampling with c returns in one day, with c = n they are both the raw estimate
    n = len(returns)
    m = int(np.ceil(n / c))

    #Returns of m minutes starting from every minute, scaled with c^H as in the paper
    prices = np.vstack([np.zeros((1, 2)), np.cumsum(returns, axis=0)])
    scaled = (prices[m:] - prices[:-m]) * c ** H

    over = estimate_risk_measures(scaled[:, 0], scaled[:, 1], a, b)
    if m == 1:
        return over, over
    grids = [estimate_risk_measures(scaled[j::m, 0], scaled[j::m, 1], a, b) for j in range(m)]
    return over, np.mean(grids, axis=0)


def true_risk(p, distribution):
    #True VaR, CoVaR and MES for all the levels: 10 millions of daily returns, so the error is almost zero
    rng = np.random.default_rng(seed)
    cov = p['rho'] * np.sqrt(p['var_x1'] * p['var_x2'])
    sigma = np.array([[p['var_x1'], cov], [cov, p['var_x2']]])
    daily_returns = draw_returns(distribution, sigma, 10_000_000, rng)
    return {(a, b): estimate_risk_measures(daily_returns[:, 0], daily_returns[:, 1], a, b) for a, b in zip(alpha, beta)}


def run_case(source, p, distribution, true_values, n, c_list):
    #We simulate n_days days with n returns and we compare every method with the true values
    estimates = {}
    for day in range(n_days):
        true_returns, noisy_returns = simulate_day(p, distribution, n, day)
        for a, b in zip(alpha, beta):
            estimates.setdefault(('no noise', n, a, b), []).append(estimate_methods(true_returns, n, a, b)[0])
            estimates.setdefault(('raw', n, a, b), []).append(estimate_methods(noisy_returns, n, a, b)[0])
            for c in c_list:
                over, sub = estimate_methods(noisy_returns, c, a, b)
                estimates.setdefault(('over', c, a, b), []).append(over)
                estimates.setdefault(('sub', c, a, b), []).append(sub)

    results = []
    for (method, c, a, b), values in estimates.items():
        #Mean of the estimates and RMSE, the typical error of one day
        mean = np.mean(values, axis=0)
        rmse = np.sqrt(np.mean((np.array(values) - true_values[(a, b)]) ** 2, axis=0))
        for k, measure in enumerate(['VaR', 'CoVaR', 'MES']):
            results.append((source, distribution, a, b, n, c, method, measure, true_values[(a, b)][k], mean[k], rmse[k]))

    return pd.DataFrame(results, columns=['Parameters', 'Distribution', 'Alpha', 'Beta', 'N', 'C', 'Method',
                                          'Measure', 'True', 'Mean', 'RMSE'])


if __name__ == "__main__":
    #Two groups of parameters: the paper, to check the code, and our data, for the results
    paper = {'var_x1': var_x1, 'var_x2': var_x2, 'rho': rho, 'var_u1': var_u1, 'var_u2': var_u2}
    data = estimate_parameters(pair_x1, pair_x2)
    print(f"Parameters from {pair_x1} and {pair_x2}:")
    print(data)

    cases = [(source, p, distribution, true_risk(p, distribution))
             for source, p in [('paper', paper), ('data', data)] for distribution in ['normal', 't']]

    #Test A: n changes and c is 288 or 144
    test_a = Parallel(n_jobs=-1)(delayed(run_case)(*case, n, (288, 144)) for case in cases for n in n_values)
    test_a = pd.concat(test_a, ignore_index=True)
    test_a.to_csv("Dataset/simulation_n.csv", index=False)

    #Test B: n is 1440 and c changes
    test_b = Parallel(n_jobs=-1)(delayed(run_case)(*case, 1440, (c,)) for case in cases for c in c_test)
    test_b = pd.concat(test_b, ignore_index=True)
    test_b = test_b[test_b['Method'].isin(['over', 'sub'])]
    test_b.to_csv("Dataset/simulation_c.csv", index=False)

    #Check with the paper parameters: normal, 5%, n = 1440
    check = test_a[(test_a['Parameters'] == 'paper') & (test_a['Distribution'] == 'normal') & (test_a['Alpha'] == 0.05) & (test_a['N'] == 1440)]
    print("Check with the parameters of the paper")
    print(check.pivot(index=['Method', 'C'], columns='Measure', values='Mean').round(5))

    #Our parameters at 5%: mean of the VaR for every n, and the c with the smallest RMSE
    for distribution in ['normal', 't']:
        table = test_a[(test_a['Parameters'] == 'data') & (test_a['Distribution'] == distribution) & (test_a['Alpha'] == 0.05) & (test_a['Measure'] == 'VaR')]
        print(f"Our data, {distribution}: mean VaR for each n, the true value is {table['True'].iloc[0]:.5f}")
        table = table.assign(Name=table['Method'].where(~table['Method'].isin(['over', 'sub']), table['Method'] + ' ' + table['C'].astype(str)))
        print(table.pivot(index='N', columns='Name', values='Mean').round(5))

        table = test_b[(test_b['Parameters'] == 'data') & (test_b['Distribution'] == distribution) & (test_b['Alpha'] == 0.05)]
        best = table.loc[table.groupby(['Measure', 'Method'])['RMSE'].idxmin()]
        print(f"Our data, {distribution}: best c")
        print(best[['Measure', 'Method', 'C', 'RMSE']].round(5).to_string(index=False))