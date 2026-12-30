from config import alpha, beta, pair_x2, benchmark
from backtesting import backtest
import pandas as pd

#Robustness: the same backtest of backtesting.py, but HS and DCC-GARCH are estimated without the black swan


def relative_score(table):
    #VaR score of each method compared with the one of the benchmark, for each pair: -20 means 20% less penalty
    reference = table[table['Name'] == benchmark].set_index('Crisis')['VaR']
    return (table['VaR'] / table['Crisis'].map(reference) - 1) * 100


if __name__ == "__main__":
    daily_returns = pd.read_csv("Dataset/daily_returns.csv", index_col='Day', parse_dates=['Day'])

    all_figures = []
    for a, b in zip(alpha, beta):
        #Realized measures (they do not change) and benchmark models without the black swan
        level = f"{a * 100:g}_{b * 100:g}"
        risk = pd.concat([pd.read_csv(f"Dataset/daily_risk_{level}.csv", parse_dates=['Day']),
                          pd.read_csv(f"Dataset/benchmarks_no2015_{level}.csv", parse_dates=['Day'])], ignore_index=True)
        risk = risk[risk['Other'] == pair_x2]
        risk['Name'] = risk['Method'].where(risk['Minutes'] == 1440, risk['Method'] + '-' + risk['Minutes'].astype(str) + 'min')
        first_day = risk[risk['Name'] == benchmark]['Day'].min()
        risk = risk[risk['Day'] >= first_day]

        table_2, figures = backtest(risk, daily_returns, a, b)
        table_2.to_csv(f"Dataset/table_2_no2015_{level}.csv", index=False)
        all_figures.append(figures)

        #We compare the results with the ones of backtesting.py
        original = pd.read_csv(f"Dataset/table_2_{level}.csv")
        original['Score %'], table_2['Score %'] = relative_score(original), relative_score(table_2)
        names = ['Crisis', 'Name', 'Hits VaR', 'VaR', 'Score %', 'Zone CoVaR', 'Zone MES']
        comparison = original[names].merge(table_2[names], on=['Crisis', 'Name'], suffixes=(' with', ' without'))
        comparison.to_csv(f"Dataset/comparison_no2015_{level}.csv", index=False)

        print(f"Alpha {a * 100:g}%, Beta {b * 100:g}%: {risk['Day'].nunique()} days from {first_day.date()}")
        print(comparison.round(4).to_string(index=False))

    pd.concat(all_figures, ignore_index=True).to_csv("Dataset/figures_dm_no2015.csv", index=False)