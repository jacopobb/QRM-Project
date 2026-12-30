import pandas as pd
import numpy as np
from risk_estimator import estimate_risk_measures
from MFDFA import MFDFA

def estimate_daily_risk(returns_matrix, alpha, beta, H, c_values, min_minutes):    #We estimate VaR, CoVaR and MES for each day, with raw 1 minute returns, overlapping and subsampling
    results = []

    #The day goes from 17:00 to 17:00 New York time: adding 7 hours, 17:00 becomes midnight of the next day
    day_label = (returns_matrix.index + pd.Timedelta(hours=7)).normalize()

    for day, day_returns in returns_matrix.groupby(day_label):
        #We skip the days with too many missing minutes
        if len(day_returns) < min_minutes:
            continue

        for c in c_values:
            #Length of the returns in minutes
            m = 1440 // c

            #Returns of m minutes starting from every minute, scaled to daily returns with c^H
            scaled_returns = day_returns.rolling(m).sum().dropna() * c ** H
            #Overlapping: one estimate with all the returns together (with m = 1 they are the raw returns)
            tables = {'over' if m > 1 else 'raw': estimate_all_pairs(scaled_returns, alpha, beta)}

            #Subsampling: we move the starting point j, one estimate for each grid and then the mean
            if m > 1:
                grids = [estimate_all_pairs(scaled_returns.iloc[j::m], alpha, beta) for j in range(m)]
                tables['sub'] = pd.concat(grids).groupby(['Crisis', 'Other'], as_index=False).mean()

            #We save the day, the method and the minutes
            for method, table in tables.items():
                table.insert(0, 'Day', day)
                table.insert(1, 'Method', method)
                table.insert(2, 'Minutes', m)
                results.append(table)

    #One single table with all the days and all the versions
    return pd.concat(results, ignore_index=True)


def estimate_all_pairs(returns_matrix, alpha, beta):
    #We estimate the three measures for every ordered combination of pairs
    results = []
    for pair_r1 in returns_matrix.columns:
        r1 = returns_matrix[pair_r1].to_numpy()
        for pair_r2 in returns_matrix.columns:
            if pair_r1 != pair_r2:
                r2 = returns_matrix[pair_r2].to_numpy()
                var, covar, mes = estimate_risk_measures(r1, r2, alpha, beta)
                results.append((pair_r1, pair_r2, var, covar, mes))

    return pd.DataFrame(results, columns=['Crisis', 'Other', 'VaR', 'CoVaR', 'MES'])

def estimate_realized_variance(returns_matrix, c_values, min_minutes):
    #We estimate the realized variances (RV1, RV2) and the realized covariance (RC) for each day
    results = []

    #Same day of estimate_daily_risk: from 17:00 to 17:00 New York time
    day_label = (returns_matrix.index + pd.Timedelta(hours=7)).normalize()

    for day, day_returns in returns_matrix.groupby(day_label):
        #We skip the days with too many missing minutes
        if len(day_returns) < min_minutes:
            continue

        for c in c_values:
            #Length of the returns in minutes
            m = 1440 // c

            #Returns of m minutes starting from every minute, NOT scaled: the sum is already daily
            m_returns = day_returns.rolling(m).sum().dropna()

            for pair_r1 in m_returns.columns:
                r1 = m_returns[pair_r1].to_numpy()
                for pair_r2 in m_returns.columns:
                    if pair_r1 != pair_r2:
                        r2 = m_returns[pair_r2].to_numpy()

                        #We divide by m because the returns contain m grids: it is the mean of the grids (subsampling)
                        rv1 = np.sum(r1 ** 2) / m
                        rv2 = np.sum(r2 ** 2) / m
                        rc = np.sum(r1 * r2) / m
                        results.append((day, m, pair_r1, pair_r2, rv1, rv2, rc))

    return pd.DataFrame(results, columns=['Day', 'Minutes', 'Crisis', 'Other', 'RV1', 'RV2', 'RC'])

def estimate_daily_H(returns_matrix, min_minutes):
    #We estimate the scaling index H for each day and each pair with the MFDFA
    results = []

    #Same day of estimate_daily_risk: from 17:00 to 17:00 New York time
    day_label = (returns_matrix.index + pd.Timedelta(hours=7)).normalize()

    #Lengths of the windows in minutes: 20 values from 10 minutes to 6 hours, equally spaced in log
    windows = np.unique(np.logspace(np.log10(10), np.log10(360), 20).astype(int))

    for day, day_returns in returns_matrix.groupby(day_label):
        #We skip the days with too many missing minutes
        if len(day_returns) < min_minutes:
            continue

        for pair in day_returns.columns:
            #Fluctuation of the 1 minute returns (not the prices) for each window, q = 2 is the standard case
            lag, fluctuation = MFDFA(day_returns[pair].to_numpy(), lag=windows, q=2, order=1)

            #The fluctuation grows as window^H: in log scale H is the slope of the line
            slope, intercept = np.polyfit(np.log(lag), np.log(fluctuation[:, 0]), 1)
            results.append((day, pair, slope))

    return pd.DataFrame(results, columns=['Day', 'Pair', 'H'])