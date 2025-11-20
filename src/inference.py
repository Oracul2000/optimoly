import torch
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.config import cfg
from src.data_collector.binance_driver import recieve_from_binance
from src.data_collector.loader import load_macro_data, load_fng
from src.data_collector.dataset_creation import create_one_multichannel_dataset
from src.tools.var_saver import load_var
from src.models.convo_v1.model import MultiChannelCryptoPredictor


def interval_to_timedelta(interval_str):
    """Convert interval string like '4h' to timedelta."""
    if 'h' in interval_str:
        hours = int(interval_str.replace('h', ''))
        return timedelta(hours=hours)
    elif 'd' in interval_str:
        days = int(interval_str.replace('d', ''))
        return timedelta(days=days)
    elif 'm' in interval_str:
        minutes = int(interval_str.replace('m', ''))
        return timedelta(minutes=minutes)
    else:
        raise ValueError(f"Unsupported interval: {interval_str}")


def get_latest_data(window_size):
    """Fetch and combine latest data for window_size candles."""
    now = datetime.now()
    # Fetch from a past date to ensure data availability
    start = '2018-01-01 00:00:00'
    stop = now.strftime('%Y-%m-%d %H:%M:%S')

    # Fetch crypto data
    crypto = recieve_from_binance(
        ticker=cfg.data.ticker.replace("-USD", "USDT"),
        start=start,
        stop=stop,
        interval=cfg.data.interval
    ).add_suffix(f'-{cfg.data.ticker}')

    # Fetch macro and fng
    macro = load_macro_data()
    fng = load_fng()

    # Slice to the period
    macro = macro.loc[start:stop]
    fng = fng.loc[start:stop]

    # Resample and combine
    macro = macro.resample('1D').ffill()
    fng = fng.resample('1D').ffill()

    full = crypto.join([macro, fng], how='left')
    full = full.ffill().dropna()

    # Take last window_size rows
    if len(full) < window_size:
        raise ValueError(f"Not enough data: got {len(full)}, need {window_size}")
    df_window = full.tail(window_size)

    return df_window


def run_inference():
    """Run inference and return probability."""
    # Load model
    model_path = f'./storage/{cfg.data.interval}/model.pth'
    model = MultiChannelCryptoPredictor()  # Use default lengths matching trained model
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()

    # Load fund_mean and fund_std
    fund_mean = load_var('fund_mean')
    fund_std = load_var('fund_std')

    # Get latest data
    df_window = get_latest_data(cfg.model.window_size)
    
    print(df_window)

    # Create dataset
    sample = create_one_multichannel_dataset(df_window, fund_mean, fund_std)

    # Run inference
    with torch.no_grad():
        input_tensor = torch.from_numpy(sample).unsqueeze(0)  # (1, 9, window_size)
        output = model(input_tensor)
        prob = output.item()

    return prob


if __name__ == '__main__':
    prob = run_inference()
    print(f"Prediction probability: {prob}")