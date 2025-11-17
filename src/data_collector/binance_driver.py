import pandas as pd
from binance.client import Client
from datetime import datetime


def recieve_from_binance(ticker, start, stop, interval):
    client = Client("", "")

    klines = client.get_historical_klines(ticker, interval, start, stop)

    df = pd.DataFrame(klines, columns=[
        'open_time', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_asset_volume', 'number_of_trades',
        'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'
    ])

    df = df[[
        'open_time', 'open', 'high', 'low', 'close', 'volume',
    ]]

    df.rename(
        columns={
            'open_time': 'Date',
            'open': 'Open',
            'high': 'High',
            'low': 'Low',
            'close': 'Close',
            'volume': 'Volume',
        },
        inplace=True
    )

    # Convert Date to datetime and set as index
    df['Date'] = pd.to_datetime(df['Date'], unit='ms')
    df.set_index('Date', inplace=True)

    # Ensure numeric columns
    df = df.astype(float)

    return df


if __name__ == '__main__':
    df = recieve_from_binance(
        ticker='BTCUSDT',
        interval=Client.KLINE_INTERVAL_5MINUTE,
        start='2024-07-18 10:00:00',
        stop='2024-07-18 11:00:00'
    )
    
    df.to_csv('datasets/test.csv')