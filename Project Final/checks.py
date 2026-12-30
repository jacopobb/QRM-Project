from config import alpha, beta, pairs, pair_x2, benchmark, window, black_swans
import pandas as pd
import numpy as np
import os

#Last control before the report: it only reads the csv files and it does not change anything
#OK = correct, CHECK = we have to look at it before the report

NAMES = ['VaR', 'CoVaR', 'MES']
LEVELS = [(a, b, f"{a * 100:g}_{b * 100:g}") for a, b in zip(alpha, beta)]


def show(condition, text):
    print(("OK     " if condition else "CHECK  ") + text)


def read(name):
    return pd.read_csv(f"Dataset/{name}.csv", parse_dates=['Day'])


def check_dates():
    #1. Every csv must be newer than the csv used to create it, otherwise it contains old results
    order = [(['data'], ['daily_returns', 'realized_variance', 'daily_H'] + [f"daily_risk_{x}" for _, _, x in LEVELS]),
             (['realized_variance'], ['simulation_n', 'simulation_c'])]
    for _, _, x in LEVELS:
        for s in ['', '_no2015']:
            order += [(['daily_returns', 'realized_variance'], [f"benchmarks{s}_{x}"]),
                      ([f"benchmarks{s}_{x}", f"daily_risk_{x}"], [f"table_2{s}_{x}", f"figures_dm{s}"]),
                      (['daily_returns', f"daily_risk_{x}"], [f"cocaviar{s}"]),
                      (['daily_returns'], [f"benchmarks_oos{s}"]),
                      ([f"cocaviar{s}", f"benchmarks_oos{s}"], [f"table_4{s}_{x}", f"figures_dm_oos{s}"])]
    old = {f"{output} is older than {source}" for sources, outputs in order for source in sources for output in outputs
           if os.path.getmtime(f"Dataset/{output}.csv") < os.path.getmtime(f"Dataset/{source}.csv")}
    show(not old, "all the csv are up to date" if not old else "OLD FILES: " + "; ".join(sorted(old)))


def check_days(returns):
    #2. Same days everywhere, without missing values and without duplicates
    for name, keys in [('realized_variance', ['Minutes', 'Crisis', 'Other']), ('daily_H', ['Pair'])] + \
                      [(f"daily_risk_{x}", ['Method', 'Minutes', 'Crisis', 'Other']) for _, _, x in LEVELS]:
        table = read(name)
        same = table['Day'].drop_duplicates().sort_values().tolist() == returns.index.tolist()
        clean = np.isfinite(table.select_dtypes('number')).all().all() and not table.duplicated(keys + ['Day']).any()
        full = (table.groupby(keys).size() == len(returns)).all()
        show(same and clean and full, f"{name}: {table['Day'].nunique()} days, no missing values, no duplicates")


def check_variance(returns):
    #3. The mean of the squared daily returns must be close to the mean of the realized variance at 10 minutes
    #If it is much bigger the realized measures lose some movements (gaps), if it is much smaller there is noise in the prices
    rv = read('realized_variance')
    rv = rv[rv['Minutes'] == 10].drop_duplicates(['Day', 'Crisis']).pivot(index='Day', columns='Crisis', values='RV1')
    days = returns.index.difference(pd.to_datetime(list(black_swans)))
    for pair in pairs:
        ratio = (returns.loc[days, pair] ** 2).mean() / rv.loc[days, pair].mean()
        show(0.75 < ratio < 1.25, f"{pair}: squared daily returns / realized variance = {ratio:.2f}, it must be close to 1")


def check_signs(table, text):
    #4. The measures are losses: they must be negative and not absurd. Some exceptions are possible, not more than 1% of the days
    positive = [(table[measure] >= 0).mean() * 100 for measure in NAMES]
    big = [(table[measure] < -0.10).mean() * 100 for measure in NAMES]
    values = ", ".join(f"{measure} {p:.1f}% / {g:.1f}%" for measure, p, g in zip(NAMES, positive, big))
    show(max(positive + big) <= 1, f"{text}, positive / below -10%: {values}")
    if max(positive + big) > 1:
        strange = ((table[NAMES] >= 0) | (table[NAMES] < -0.10)).any(axis=1).groupby(table['Name']).mean() * 100
        print("          worst models: " + ", ".join(f"{name} {x:.1f}%" for name, x in strange.nlargest(3).items()))


def check_scores(risk, table, returns, a, b, text):
    #5. We compute again the scores with the formulas D.1 and D.2 of the paper, without using backtesting.py
    worst = 0
    for (pair, name), group in risk.groupby(['Crisis', 'Name']):
        x, y = returns.loc[group['Day'], pair].to_numpy(), returns.loc[group['Day'], pair_x2].to_numpy()
        var, covar, mes = (group[measure].to_numpy() for measure in NAMES)
        scores = [np.mean(((x >= var) - (1 - a)) * (x - var)) * 1e4,
                  np.mean((x < var) * ((y >= covar) - (1 - b)) * (y - covar)) * 1e4,
                  np.mean((x < var) * (y - mes) ** 2) * 1e6]
        row = table[(table['Crisis'] == pair) & (table['Name'] == name)].iloc[0]
        worst = max(worst, *[abs(row[measure] - score) for measure, score in zip(NAMES, scores)])
    show(worst < 1e-6, f"{text}: scores computed again, biggest difference {worst:.1e}, {risk['Day'].nunique()} days")


if __name__ == "__main__":
    returns = pd.read_csv("Dataset/daily_returns.csv", index_col='Day', parse_dates=['Day'])[pairs]
    print("1. Dates of the files")
    check_dates()

    print("2. Days")
    show(returns.index.is_unique and returns.notna().all().all(), f"daily_returns: {len(returns)} days")
    check_days(returns)

    print("3. Realized variance and daily returns")
    check_variance(returns)

    print("4. Signs and size of the measures")
    evaluated = returns.index[window - 1:]
    everything = {}
    for suffix in ['', '_no2015']:
        cocaviar, benchmarks_oos = read(f"cocaviar{suffix}"), read(f"benchmarks_oos{suffix}")
        for a, b, x in LEVELS:
            measures = pd.concat([read(f"daily_risk_{x}"), read(f"benchmarks{suffix}_{x}")])
            measures = measures[(measures['Other'] == pair_x2) & measures['Day'].isin(evaluated)]
            measures['Name'] = measures['Method'].where(measures['Minutes'] == 1440, measures['Method'] + '-' + measures['Minutes'].astype(str) + 'min')
            forecasts = pd.concat([cocaviar, benchmarks_oos])
            forecasts = forecasts[np.isclose(forecasts['Alpha'], a)]
            everything[(suffix, x)] = (measures, forecasts)
            check_signs(measures, f"in-sample{suffix} {x}")
            check_signs(forecasts, f"out-of-sample{suffix} {x}")

    #The scores of the realized measures and of the forecasts, for all the tables
    print("5. Scores")
    for (suffix, x), (measures, forecasts) in everything.items():
        a, b = [(a, b) for a, b, y in LEVELS if y == x][0]
        check_scores(measures, pd.read_csv(f"Dataset/table_2{suffix}_{x}.csv"), returns, a, b, f"table_2{suffix}_{x}")
        check_scores(forecasts, pd.read_csv(f"Dataset/table_4{suffix}_{x}.csv"), returns, a, b, f"table_4{suffix}_{x}")

    print(f"6. Volatility of {pair_x2} in {benchmark}: median of the model and of the real returns, without the black swan")
    parameters = read('dcc_parameters_no2015')
    model = parameters[parameters['Method'] == benchmark]['Vol2'].median()
    real = returns.loc[evaluated, pair_x2].std()
    show(0.7 < model / real < 1.3, f"model {model * 100:.2f}%, returns {real * 100:.2f}%")