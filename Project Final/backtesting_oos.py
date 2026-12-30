from config import alpha, beta
from backtesting import backtest
import pandas as pd

#Table 4: the same backtest of backtesting.py on the out-of-sample forecasts

if __name__ == "__main__":
    daily_returns = pd.read_csv("Dataset/daily_returns.csv", index_col='Day', parse_dates=['Day'])

    #With all the days and without the black swan in the estimation
    for suffix in ['', '_no2015']:
        risk = pd.concat([pd.read_csv(f"Dataset/cocaviar{suffix}.csv", parse_dates=['Day']),
                          pd.read_csv(f"Dataset/benchmarks_oos{suffix}.csv", parse_dates=['Day'])], ignore_index=True)

        all_figures = []
        for a, b in zip(alpha, beta):
            table_4, figures = backtest(risk[(risk['Alpha'] == a) & (risk['Beta'] == b)], daily_returns, a, b)
            table_4.to_csv(f"Dataset/table_4{suffix}_{a * 100:g}_{b * 100:g}.csv", index=False)
            all_figures.append(figures)

            print(f"Alpha {a * 100:g}%, Beta {b * 100:g}% {suffix}: {risk['Day'].nunique()} days")
            print(table_4.round(4).to_string(index=False))

        pd.concat(all_figures, ignore_index=True).to_csv(f"Dataset/figures_dm_oos{suffix}.csv", index=False)