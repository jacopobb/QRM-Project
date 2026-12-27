from config import file_path, pairs, alpha, beta, H, c_values, min_minutes
from data_loader import load_data, get_returns
from realized_measures import estimate_daily_risk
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

#3. We estimate the daily risk measures and save them
daily_risk = estimate_daily_risk(returns_matrix, alpha, beta, H, c_values, min_minutes)
daily_risk.to_csv("Dataset/daily_risk.csv", index=False)

print(daily_risk.shape)
print(daily_risk.groupby(['Method', 'Minutes'])[['VaR', 'CoVaR', 'MES']].mean())