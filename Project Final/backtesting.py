from config import alpha, beta, pair_x2, benchmark, sig_level
from arch.covariance.kernel import QuadraticSpectral
from scipy.optimize import brentq
from scipy.stats import chi2
import pandas as pd
import numpy as np


def daily_scores(table, a, b):
    #Scores of each day (Appendix D): they are penalties, the lower the better
    x, y = table['x'], table['y']
    crisis = x <= table['VaR']

    #CoVaR and MES are evaluated only in the days when r1 is below its VaR
    score_var = (crisis - a) * (table['VaR'] - x)
    score_covar = crisis * ((y <= table['CoVaR']) - b) * (table['CoVaR'] - y)
    score_mes = crisis * (y - table['MES']) ** 2
    return pd.DataFrame({'VaR': score_var, 'CoVaR': score_covar, 'MES': score_mes})


def dm_test(difference):
    #Diebold-Mariano test on the differences (benchmark - method) of the two scores, the same of the R package CoQR
    #The covariance is HAC: it takes into account that the days are linked to each other
    n = len(difference)
    d = difference.mean().to_numpy()
    omega = np.asarray(QuadraticSpectral(difference.to_numpy()).cov.long_run) / n
    statistic = d @ np.linalg.inv(omega) @ d
    p_value = chi2.sf(statistic, df=2)

    #Limits of the VaR difference: they are the left and the right side of the ellipse in the Fig. E.11
    level = brentq(lambda v: 0.5 * (1 + v - chi2.cdf(chi2.ppf(1 - v, 2), 1)) - sig_level, 1e-10, 1 - 1e-10)
    limit = np.sqrt(chi2.ppf(1 - level, 2) * omega[0, 0])

    if p_value > sig_level:
        zone = 'yellow'
    elif d[0] < -limit:
        zone = 'red'
    elif d[0] > limit:
        zone = 'grey'
    elif d[1] >= 0:
        zone = 'green'
    else:
        zone = 'orange'
    return d, omega, limit, p_value, zone


def backtest(risk, daily_returns, a, b):
    #We compare all the methods for each pair, risk contains the realized measures and the benchmark models
    table_2, figures = [], []

    for pair, pair_risk in risk.groupby('Crisis'):
        #Scores of every method in the same days, with the returns that we really observed
        scores, hits = {}, {}
        for name, table in pair_risk.groupby('Name'):
            table = table.set_index('Day').sort_index()
            table['x'], table['y'] = daily_returns[pair], daily_returns[pair_x2]
            scores[name] = daily_scores(table, a, b)
            crisis = table['x'] <= table['VaR']
            hits[name] = (crisis.mean(), (table['y'] <= table['CoVaR'])[crisis].mean())

        for name, score in scores.items():
            row = {'Crisis': pair, 'Name': name, 'Hits VaR': hits[name][0], 'Hits CoVaR': hits[name][1],
                   'VaR': score['VaR'].mean() * 1e4, 'CoVaR': score['CoVaR'].mean() * 1e4, 'MES': score['MES'].mean() * 1e6}

            if name != benchmark:
                for measure in ['CoVaR', 'MES']:
                    difference = (scores[benchmark] - score)[['VaR', measure]]
                    d, omega, limit, p_value, zone = dm_test(difference)
                    row[f'Zone {measure}'], row[f'P {measure}'] = zone, p_value
                    figures.append((a, b, pair, name, measure, d[0], d[1], omega[0, 0], omega[0, 1], omega[1, 1],
                                    limit, p_value, zone))
            table_2.append(row)

    #The rank goes from the best method (1) to the worst one, for each pair
    table_2 = pd.DataFrame(table_2)
    for measure in ['VaR', 'CoVaR', 'MES']:
        table_2[f'Rank {measure}'] = table_2.groupby('Crisis')[measure].rank().astype(int)
    figures = pd.DataFrame(figures, columns=['Alpha', 'Beta', 'Crisis', 'Name', 'Measure', 'D VaR', 'D Measure',
                                             'Omega 11', 'Omega 12', 'Omega 22', 'Limit VaR', 'P', 'Zone'])
    return table_2, figures


if __name__ == "__main__":
    daily_returns = pd.read_csv("Dataset/daily_returns.csv", index_col='Day', parse_dates=['Day'])

    all_figures = []
    for a, b in zip(alpha, beta):
        #We put together the realized measures and the benchmark models, only with EURCHF as second pair
        level = f"{a * 100:g}_{b * 100:g}"
        risk = pd.concat([pd.read_csv(f"Dataset/daily_risk_{level}.csv", parse_dates=['Day']),
                          pd.read_csv(f"Dataset/benchmarks_{level}.csv", parse_dates=['Day'])], ignore_index=True)
        risk = risk[risk['Other'] == pair_x2]
        risk['Name'] = risk['Method'].where(risk['Minutes'] == 1440, risk['Method'] + '-' + risk['Minutes'].astype(str) + 'min')

        #Only the days that all the methods have
        first_day = risk[risk['Name'] == benchmark]['Day'].min()
        risk = risk[risk['Day'] >= first_day]

        table_2, figures = backtest(risk, daily_returns, a, b)
        table_2.to_csv(f"Dataset/table_2_{level}.csv", index=False)
        all_figures.append(figures)

        print(f"Alpha {a * 100:g}%, Beta {b * 100:g}%: {risk['Day'].nunique()} days from {first_day.date()}")
        print(table_2.round(4).to_string(index=False))

    pd.concat(all_figures, ignore_index=True).to_csv("Dataset/figures_dm.csv", index=False)