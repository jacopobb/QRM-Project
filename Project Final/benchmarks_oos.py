from config import alpha, beta, pairs, pair_x2, window_oos, black_swans
from benchmarks import fit_dcc, parametric_measures
from risk_estimator import estimate_risk_measures
from arch import arch_model
from joblib import Parallel, delayed
from scipy.signal import lfilter
import pandas as pd
import numpy as np

#Out-of-sample version of benchmarks.py: HS and DCC-GARCH forecast the day t with the returns until t - 1


def next_correlation(phi, psi, e1, e2):
    #Correlation of the day after the last one: S * (1 - phi - psi) + phi * e_T * e'_T + psi * Q_T
    q = []
    for product in (e1 * e1, e2 * e2, e1 * e2):
        s = product.mean()
        last = lfilter([0, phi], [1, -psi], product - s)[-1]
        q.append(s + phi * (product[-1] - s) + psi * last)
    return q[2] / np.sqrt(q[0] * q[1])


def forecast_day(day, returns):
    #Forecast of one day, returns contains only the days before it
    rows = []

    #GARCH(1,1) of each pair and forecast of the volatility of the next day
    volatility, shocks = {}, {}
    for pair in returns.columns:
        garch = arch_model(returns[pair] * 100, mean='Zero', p=1, q=1, rescale=False).fit(disp='off', show_warning=False)
        volatility[pair] = np.sqrt(garch.forecast(horizon=1).variance.iloc[-1, 0]) / 100
        shocks[pair] = garch.std_resid.to_numpy()

    for pair in returns.columns.drop(pair_x2):
        #Historical simulation: the Eq. (1) on the returns before the day
        r1, r2 = returns[pair].to_numpy(), returns[pair_x2].to_numpy()
        for a, b in zip(alpha, beta):
            rows.append((day, 'HS', pair, pair_x2, a, b, *estimate_risk_measures(r1, r2, a, b)))

        #DCC with normal shocks and with t shocks
        for method, student in [('DCC-n', False), ('DCC-t', True)]:
            phi, psi, nu = fit_dcc(shocks[pair], shocks[pair_x2], student)
            rho = next_correlation(phi, psi, shocks[pair], shocks[pair_x2])
            for a, b in zip(alpha, beta):
                measures = parametric_measures(volatility[pair], volatility[pair_x2], rho, a, b, nu)
                rows.append((day, method, pair, pair_x2, a, b, *measures))
    return rows


if __name__ == "__main__":
    daily_returns = pd.read_csv("Dataset/daily_returns.csv", index_col='Day', parse_dates=['Day'])[pairs]

    #We do everything twice: with all the days and without the black swan in the estimation
    for suffix, removed in [('', []), ('_no2015', list(black_swans))]:
        output = Parallel(n_jobs=-1, verbose=5)(
            delayed(forecast_day)(daily_returns.index[i],
                                  daily_returns.iloc[i - window_oos:i].drop(index=pd.to_datetime(removed), errors='ignore'))
            for i in range(window_oos, len(daily_returns)))

        forecasts = pd.DataFrame([row for rows in output for row in rows], columns=[
            'Day', 'Name', 'Crisis', 'Other', 'Alpha', 'Beta', 'VaR', 'CoVaR', 'MES'])
        forecasts.to_csv(f"Dataset/benchmarks_oos{suffix}.csv", index=False)
        print("Forecasts of the benchmark models", suffix, forecasts.shape)
        print(forecasts.groupby(['Alpha', 'Name'])[['VaR', 'CoVaR', 'MES']].median().round(5))