from config import alpha, beta, pairs, window, black_swans
from benchmarks import estimate_day, estimate_normal
from joblib import Parallel, delayed
import pandas as pd

#Robustness: the same models of benchmarks.py, but the black swan is removed from the data used for the estimation
#The evaluated days are the same: the windows are the same of benchmarks.py, only without that day

if __name__ == "__main__":
    realized_variance = pd.read_csv("Dataset/realized_variance.csv", parse_dates=['Day'])
    daily_returns = pd.read_csv("Dataset/daily_returns.csv", index_col='Day', parse_dates=['Day'])[pairs]

    removed = pd.to_datetime(list(black_swans))
    print("Returns of the removed days:")
    print(daily_returns.loc[removed].round(4))

    #One window for each day, without the black swan
    windows = [daily_returns.iloc[i - window:i] for i in range(window, len(daily_returns) + 1)]
    print(f"HS and DCC-GARCH: {len(windows)} days, from {windows[0].index[-1].date()}")
    output = Parallel(n_jobs=-1, verbose=5)(
        delayed(estimate_day)(returns.index[-1], returns.drop(index=removed, errors='ignore')) for returns in windows)

    columns = ['Day', 'Method', 'Minutes', 'Alpha', 'Beta', 'Crisis', 'Other', 'VaR', 'CoVaR', 'MES']
    daily_models = pd.DataFrame([row for rows, _ in output for row in rows], columns=columns)

    parameters = pd.DataFrame([row for _, rows in output for row in rows], columns=[
        'Day', 'Method', 'Crisis', 'Other', 'Phi', 'Psi', 'Nu', 'Vol1', 'Vol2', 'Rho'])
    parameters.to_csv("Dataset/dcc_parameters_no2015.csv", index=False)

    #We compare the parameters with the ones estimated with the black swan
    names = ['Phi', 'Psi', 'Nu', 'Vol1', 'Vol2', 'Rho']
    original = pd.read_csv("Dataset/dcc_parameters.csv")
    print("Median parameters WITH the black swan:")
    print(original.groupby(['Method', 'Crisis'])[names].median().round(4))
    print("Median parameters WITHOUT the black swan:")
    print(parameters.groupby(['Method', 'Crisis'])[names].median().round(4))

    #One csv for each couple of alpha and beta, the normal does not change because it uses only the day itself
    for a, b in zip(alpha, beta):
        benchmarks = pd.concat([estimate_normal(realized_variance, a, b),
                                daily_models[(daily_models['Alpha'] == a) & (daily_models['Beta'] == b)]], ignore_index=True)
        benchmarks.to_csv(f"Dataset/benchmarks_no2015_{a * 100:g}_{b * 100:g}.csv", index=False)
        print(f"Alpha {a * 100:g}%, Beta {b * 100:g}%", benchmarks.shape)