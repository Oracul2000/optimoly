# src/main.py
import os

from src.config import cfg
from src.data_collector.dataset_creation import combine_all, create_multichannel_dataset

from src.tools.var_saver import *

if __name__ == "__main__":
    print(f"Режим: {os.getenv('ENV', 'base_1d')}")
    print(f"Тикер: {cfg.data.ticker}, Окно: {cfg.model.window_size}")
        
    df = combine_all()
    save_var(df, 'df')
    print(f"Данные: {len(df)} строк")

    split = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split], df.iloc[split:]
    save_var(train_df, 'train_df')

    fund_mean = train_df[['CPI', 'FED_RATE', 'DXY', 'VIX', 'SP500', 'WTI']].mean().values
    save_var(fund_mean, 'fund_mean')
    fund_std = train_df[['CPI', 'FED_RATE', 'DXY', 'VIX', 'SP500', 'WTI']].std().values
    save_var(fund_std, 'fund_std')
    X_train, y_train = create_multichannel_dataset(train_df, fund_mean, fund_std)
    save_var(X_train, 'X_train')
    save_var(y_train, 'y_train')
    X_test, y_test = create_multichannel_dataset(test_df, fund_mean, fund_std)
    save_var(X_test, 'X_test')
    save_var(y_test, 'y_test')
    print(df)    
    