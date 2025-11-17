# dataset_creation.py
import numpy as np
import pandas as pd
from src.data_collector.loader import *
from src.config import cfg

def combine_all():
    crypto = load_crypto()
    macro = load_macro_data()
    fng = load_fng()

    macro = macro.resample('1D').ffill()
    fng = fng.resample('1D').ffill()

    full = crypto.join([macro, fng], how='left')
    full = full.ffill().dropna()

    return full

def create_multichannel_dataset(df, fund_mean=None, fund_std=None):
    price = df[f'Close-{cfg.data.ticker}'].values
    volume = np.log1p(df[f'Volume-{cfg.data.ticker}'].values)
    fng = df['FNG'].values / 100.0
    fundamentals = df[['CPI', 'FED_RATE', 'DXY', 'VIX', 'SP500', 'WTI']].values

    if fund_mean is None:
        fund_mean = fundamentals.mean(axis=0)
    if fund_std is None:
        fund_std = fundamentals.std(axis=0)
    fundamentals = (fundamentals - fund_mean) / (fund_std + 1e-8)

    X, y = [], []
    n = len(price)
    ws, h, thr = cfg.model.window_size, cfg.model.horizon, cfg.model.threshold

    for i in range(n - ws - h):
        close_win = price[i:i+ws]
        close_ret = np.diff(np.log(close_win))
        close_ret = np.concatenate([close_ret, [0]])

        vol_win = volume[i:i+ws]
        vol_norm = (vol_win - vol_win.mean()) / (vol_win.std() + 1e-8)

        fng_val = fng[i + ws - 1]
        fng_win = np.full(ws, fng_val)

        fund_win = fundamentals[i + ws - 1]
        fund_stack = np.tile(fund_win.reshape(-1, 1), (1, ws))

        sample = np.vstack([close_ret, vol_norm, fng_win, fund_stack])
        X.append(sample)

        future_ret = price[i + ws + h] / price[i + ws] - 1
        y.append(1 if future_ret > thr else 0)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)