# src/data_collector/loader.py
import pandas as pd
import yfinance as yf
from fredapi import Fred
import requests
from src.config import cfg
from src.data_collector.binance_driver import recieve_from_binance
from binance.client import Client


def load_crypto():
    return recieve_from_binance(
        ticker=cfg.data.ticker.replace("-USD", "USDT"),
        start=cfg.data.start,
        stop=cfg.data.end,
        interval=cfg.data.interval
    ).add_suffix(f'-{cfg.data.ticker}')

def load_macro_data():
    fred = Fred(api_key=cfg.secrets.fred_api_key.get_secret_value())
    series = {
        "CPI": "CPIAUCSL",
        "FED_RATE": "FEDFUNDS",
        "DXY": "DTWEXBGS",
        "VIX": "VIXCLS",
        "SP500": "SP500",
        "WTI": "DCOILWTICO",
    }
    dfs = []
    for name, sid in series.items():
        try:
            s = fred.get_series(sid)
            df = pd.DataFrame(s, columns=[name])
            df.index = pd.to_datetime(df.index)
            dfs.append(df)
        except Exception as e:
            print(f"Error {name}: {e}")
    return pd.concat(dfs, axis=1)

def load_fng():
    url = "https://api.alternative.me/fng/?limit=0&format=json"
    res = requests.get(url).json()
    df = pd.DataFrame(res['data'])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit='s')
    df = df[["timestamp", "value"]].rename(columns={"value": "FNG"})
    df["FNG"] = pd.to_numeric(df["FNG"])
    return df.set_index("timestamp").sort_index()