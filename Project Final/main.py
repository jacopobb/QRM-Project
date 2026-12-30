from config import file_path, pairs, alpha, beta, H, c_values, min_minutes, pair_x2
from data_loader import load_data, get_returns, get_daily_returns, get_table_1
from realized_measures import estimate_daily_risk, estimate_realized_variance, estimate_daily_H
import pandas as pd
import os

#1. We load the data and save the resulting csv, but only if not present in the folder Dataset
if os.path.exists("Dataset/data.csv"):
    print("Dataset already exists. Loading from CSV.")
    ds = pd.read_csv("Dataset/data.csv", parse_dates=['DateTime'])
else:
    print("Dataset not found. Loading from raw data and saving to CSV.")
    ds, missing_table = load_data(file_path, pairs)
    os.makedirs("Dataset", exist_ok=True)
    ds.to_csv("Dataset/data.csv", index=False)
    missing_table.to_csv("Dataset/missing_table.csv", index=False)

#2. We create the matrix of the 1 minute log returns
returns_matrix = get_returns(ds)
print(returns_matrix.shape)
#2b. We create the daily returns and the Table 1 of the paper and save them
daily_returns = get_daily_returns(ds, returns_matrix, min_minutes)
daily_returns.to_csv("Dataset/daily_returns.csv")
print(daily_returns.shape)
print(daily_returns.std())

table_1 = get_table_1(returns_matrix, min_minutes, pair_x2)
table_1.to_csv("Dataset/table_1.csv", index=False)
print(table_1.round(4))

#3. We estimate the daily risk measures for each couple of alpha and beta and save one csv for each one
for a, b in zip(alpha, beta):
    daily_risk = estimate_daily_risk(returns_matrix, a, b, H, c_values, min_minutes)
    daily_risk.insert(3, 'Alpha', a)
    daily_risk.insert(4, 'Beta', b)
    daily_risk.to_csv(f"Dataset/daily_risk_{a * 100:g}_{b * 100:g}.csv", index=False)

    print(f"Alpha {a * 100:g}%, Beta {b * 100:g}%")
    print(daily_risk.shape)
    print(daily_risk.groupby(['Method', 'Minutes'])[['VaR', 'CoVaR', 'MES']].mean())
    
#4. We estimate the daily realized variance and covariance and save them
realized_variance = estimate_realized_variance(returns_matrix, c_values, min_minutes)
realized_variance.to_csv("Dataset/realized_variance.csv", index=False)

print(realized_variance.shape)
print(realized_variance.groupby(['Crisis', 'Minutes'])['RV1'].median() ** 0.5)

#5. We estimate the daily scaling index H, to verify the value of the config
daily_H = estimate_daily_H(returns_matrix, min_minutes)
daily_H.to_csv("Dataset/daily_H.csv", index=False)

print(daily_H.shape)
print(daily_H.groupby('Pair')['H'].quantile([0.05, 0.5, 0.95]).unstack())