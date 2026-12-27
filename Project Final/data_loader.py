import pandas as pd 
import numpy as np


def load_data(file_path, pairs):
    ds = pd.DataFrame()
    for pair in pairs:
        file_name = f"{file_path}{pair}.txt"
        data = pd.read_csv(file_name, sep=',', header=None, names=['Date', 'Time', 'Open', 'High', 'Low', 'Close','TickCount'])
        data['DateTime'] = pd.to_datetime(data['Date'] + ' ' + data['Time'], format='%m/%d/%Y %H:%M')
        data.drop(['Date', 'Time'], axis=1, inplace=True)
        data['Pair'] = pair
        ds = pd.concat([ds, data], axis=0, ignore_index=True)

    result, missing_table = ceck_minutes(ds)
    if result == False:
        print("There are missing minutes in the data, check missing_table")
        print(missing_table)
    print("Filling missing minutes with forward fill for gap of 5 minutes...")
    ds = ffill_minutes(ds)
    return ds, missing_table
    

def ceck_minutes(ds):
    #We want to ceck if there are missing minutes as in high frequency data is common
    #We start from sorting the data by Pair and DateTime
    ds = ds.sort_values(by=['Pair', 'DateTime'])

    #We create a new column with the time difference between each row and the previous one of the same pair
    ds['TimeDiff'] = ds.groupby('Pair')['DateTime'].diff()

    #If the difference is more than 1 minute there is a gap
    missing_table = ds[ds['TimeDiff'] > pd.Timedelta(minutes=1)]
    if len(missing_table) > 0:
       return False, missing_table[['Pair', 'DateTime', 'TimeDiff']]
    else:
       return True, None
    
def ffill_minutes(ds, max_missing=5):
    #We fill only the gaps up to max_missing minutes, so weekends and holidays are never touched
    ds = ds.sort_values(by=['Pair', 'DateTime'], ignore_index=True)
    ds['Filled'] = False

    #We count the missing minutes between each row and the next one of the same pair
    next_bar = ds.groupby('Pair')['DateTime'].shift(-1)
    missing = (next_bar - ds['DateTime']) / pd.Timedelta(minutes=1) - 1

    #We repeat the last row before each short gap, one time for each missing minute
    to_fill = missing[(missing >= 1) & (missing <= max_missing)].astype(int)
    new_rows = ds.loc[to_fill.index.repeat(to_fill)].copy()
    step = new_rows.groupby(level=0).cumcount() + 1
    new_rows['DateTime'] = new_rows['DateTime'] + pd.to_timedelta(step, unit='min')

    #The price does not move, so all the prices are the last Close and there are no ticks
    for col in ['Open', 'High', 'Low']:
        new_rows[col] = new_rows['Close']
    new_rows['TickCount'] = 0
    new_rows['Filled'] = True

    ds = pd.concat([ds, new_rows], ignore_index=True)
    print("Total filled rows:")
    print(ds['Filled'].sum())
    print("Total open gaps:")
    print(len(ceck_minutes(ds)[1]))
    return ds.sort_values(by=['Pair', 'DateTime'], ignore_index=True)

def get_returns(ds):
    #We create the matrix of the prices, only with the minutes where all the pairs have a price
    prices_matrix = ds.pivot(index='DateTime', columns='Pair', values='Close').dropna()

    #We flag the rows after a gap, their return is longer than 1 minute
    is_jump = prices_matrix.index.to_series().diff() > pd.Timedelta(minutes=1)

    #Log returns: log of the price minus log of the previous price
    returns_matrix = np.log(prices_matrix).diff()

    #We remove the jumps and the first row, that has no previous price
    returns_matrix = returns_matrix[~is_jump].dropna()
    return returns_matrix