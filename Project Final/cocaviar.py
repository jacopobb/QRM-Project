from config import alpha, beta, pairs, pair_x2, window_oos, refit_days, black_swans
from joblib import Parallel, delayed
from numba import njit
from scipy.optimize import minimize
import pandas as pd
import numpy as np

#Covariates of the 12 models (Table 3): name, method and minutes of the measure of the day before
MODELS = [('CoCAViaR', None, 0)] + \
         [(f"CoCAViaR-{method}-{m}min", method, m) for method, m in
          [('raw', 1), ('over', 5), ('over', 10), ('sub', 5), ('sub', 10),
           ('norm', 1), ('norm', 5), ('norm', 10), ('RV', 1), ('RV', 5), ('RV', 10)]]


@njit
def risk_path(theta, r1, r2, covariate, first):
    #Risk of each day: it uses only the returns, the covariate and the risk of the day before
    risk = np.empty(len(r1) + 1)
    risk[0] = first
    for i in range(1, len(risk)):
        risk[i] = theta[0] + theta[1] * r1[i - 1] + theta[2] * r2[i - 1] + theta[3] * risk[i - 1] + theta[4] * covariate[i - 1]
    return risk


@njit
def mean_score(theta, r1, r2, covariate, first, y, days, level):
    #Mean score of the days to evaluate: level > 0 is the score of a quantile (VaR, CoVaR), level = 0 is the one of the MES
    #A model with persistence out of (-1, 1) explodes, so we give it a very big score
    if abs(theta[3]) >= 0.999:
        return 1e10
    risk, total, count = first, 0.0, 0
    for i in range(len(y)):
        if i > 0:
            risk = theta[0] + theta[1] * r1[i - 1] + theta[2] * r2[i - 1] + theta[3] * risk + theta[4] * covariate[i - 1]
        if days[i]:
            count += 1
            if level > 0:
                total += ((y[i] <= risk) - level) * (risk - y[i])
            else:
                total += (y[i] - risk) ** 2
    return total / count


def fit(r1, r2, covariate, y, days, level, previous):
    #We look for the coefficients with the smallest score, starting from different points
    first = np.quantile(y[days], level) if level > 0 else np.mean(y[days])
    use_covariate = np.any(covariate != 0)

    starts = [] if previous is None else [previous]
    for a, c, d in [(-0.1, 0.9, 0), (-0.3, 0.6, 0), (-0.1, 0.5, 0.4), (-0.05, 0.1, 0.8)]:
        d = d if use_covariate else 0
        #omega is chosen so that the mean risk is equal to the first value
        omega = first * (1 - c) - a * (r1.mean() + r2.mean()) / 2 - d * covariate.mean()
        starts.append(np.array([omega, a / 2, a / 2, c, d]))

    #Without covariate the last coefficient is always zero, so we do not estimate it
    size = 5 if use_covariate else 4
    score = lambda theta: mean_score(np.append(theta, np.zeros(5 - size)), r1, r2, covariate, first, y, days, level)
    starts = sorted([s[:size] for s in starts], key=score)[:2]

    best = None
    for start in starts:
        #Two rounds of Nelder-Mead, the second one starts from the solution of the first one
        for _ in range(2):
            solution = minimize(score, start, method='Nelder-Mead', options={'maxiter': 2000, 'xatol': 1e-5, 'fatol': 1e-8})
            start = solution.x
        if best is None or solution.fun < best.fun:
            best = solution
    return np.append(best.x, np.zeros(5 - size)), first


def forecast_model(pair, name, a, b, data, first_position, window_size):
    #Forecasts of one model for one pair and one level, data has one row for each day
    x, y = data['r1'].to_numpy() * 100, data['r2'].to_numpy() * 100
    r1, r2 = np.abs(x), np.abs(y)

    #The covariates are only rescaled to the size of the returns, the optimizer works better
    covariates, scales = {}, {}
    for measure in ['VaR', 'CoVaR', 'MES']:
        size = np.abs(data[measure].to_numpy()[:first_position]).mean()
        scales[measure] = r1[:first_position].mean() / size if size > 0 else 0
        covariates[measure] = data[measure].to_numpy() * scales[measure]

    forecasts, coefficients, previous = [], [], {'VaR': None, 'CoVaR': None, 'MES': None}
    for t in range(first_position, len(data), refit_days):
        #The estimation uses the days from start to t - 1, the forecasts are for the days from t to end - 1
        start, end = t - window_size, min(t + refit_days, len(data))
        past, risk = slice(start, t), {}

        for measure in ['VaR', 'CoVaR', 'MES']:
            con = covariates[measure]
            if measure == 'VaR':
                target, days, level = x[past], np.ones(window_size, dtype=np.bool_), a
            else:
                #Second step: CoVaR and MES only use the days when r1 was below its estimated VaR
                target, days, level = y[past], x[past] <= risk['VaR'][:window_size], b if measure == 'CoVaR' else 0.0

            theta, first = fit(r1[past], r2[past], con[past], target, days, level, previous[measure])
            previous[measure] = theta
            #The risk of the last day (end - 1) uses the data until end - 2
            risk[measure] = risk_path(theta, r1[start:end - 1], r2[start:end - 1], con[start:end - 1], first)
            coefficients.append((data.index[t], name, pair, a, b, measure, theta[0] / 100, theta[1], theta[2], theta[3],
                                 theta[4] * scales[measure] / 100))

        for i in range(t, end):
            forecasts.append((data.index[i], name, pair, pair_x2, a, b, *[risk[m][i - start] / 100 for m in risk]))

    return forecasts, coefficients


def load_covariates(a, b, days):
    #Covariates of every model and pair, one row for each day, only with EURCHF as second pair
    level = f"{a * 100:g}_{b * 100:g}"
    risk = pd.concat([pd.read_csv(f"Dataset/daily_risk_{level}.csv", parse_dates=['Day']),
                      pd.read_csv(f"Dataset/benchmarks_{level}.csv", parse_dates=['Day'])], ignore_index=True)
    risk = risk[(risk['Other'] == pair_x2) & (risk['Minutes'] < 1440)]

    #For the RV models the covariate is RV1 for the VaR and RV2 for CoVaR and MES
    rv = pd.read_csv("Dataset/realized_variance.csv", parse_dates=['Day'])
    rv = rv[rv['Other'] == pair_x2].assign(Method='RV')
    rv['VaR'], rv['CoVaR'], rv['MES'] = rv['RV1'], rv['RV2'], rv['RV2']

    names = ['VaR', 'CoVaR', 'MES']
    tables = pd.concat([risk, rv])[['Method', 'Minutes', 'Crisis', 'Day'] + names].groupby(['Method', 'Minutes', 'Crisis'])
    return {key: table.set_index('Day')[names].reindex(days) for key, table in tables}


if __name__ == "__main__":
    daily_returns = pd.read_csv("Dataset/daily_returns.csv", index_col='Day', parse_dates=['Day'])[pairs]
    first_day = daily_returns.index[window_oos]
    print(f"Forecasts from {first_day.date()}, {len(daily_returns) - window_oos} days")
    covariates = {(a, b): load_covariates(a, b, daily_returns.index) for a, b in zip(alpha, beta)}

    #We do everything twice: with all the days and without the black swan in the estimation
    for suffix, removed in [('', []), ('_no2015', list(black_swans))]:
        tasks = []
        for a, b in zip(alpha, beta):
            for pair in daily_returns.columns.drop(pair_x2):
                for name, method, m in MODELS:
                    data = pd.DataFrame({'r1': daily_returns[pair], 'r2': daily_returns[pair_x2]})
                    names = ['VaR', 'CoVaR', 'MES']
                    data[names] = 0.0 if method is None else covariates[(a, b)][(method, m, pair)][names]
                    data = data.drop(index=pd.to_datetime(removed), errors='ignore')
                    first_position = data.index.get_loc(first_day)
                    tasks.append(delayed(forecast_model)(pair, name, a, b, data, first_position, first_position))

        output = Parallel(n_jobs=-1, verbose=5)(tasks)
        forecasts = pd.DataFrame([row for rows, _ in output for row in rows], columns=[
            'Day', 'Name', 'Crisis', 'Other', 'Alpha', 'Beta', 'VaR', 'CoVaR', 'MES'])
        coefficients = pd.DataFrame([row for _, rows in output for row in rows], columns=[
            'Day', 'Name', 'Crisis', 'Alpha', 'Beta', 'Measure', 'omega', 'A', 'B', 'C', 'D'])
        forecasts.to_csv(f"Dataset/cocaviar{suffix}.csv", index=False)
        coefficients.to_csv(f"Dataset/cocaviar_coefficients{suffix}.csv", index=False)

        #Check: the days below the VaR must be close to alpha
        x = daily_returns.stack().rename('x').rename_axis(['Day', 'Crisis']).reset_index()
        check = forecasts.merge(x, on=['Day', 'Crisis'])
        check['Hits VaR'] = check['x'] <= check['VaR']
        print("Forecasts", suffix, forecasts.shape)
        print(check.pivot_table(values='Hits VaR', index='Name', columns='Alpha').round(4))