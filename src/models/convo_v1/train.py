# src/training/trainer.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score
from imblearn.under_sampling import RandomUnderSampler
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from src.models.convo_v1.model import MultiChannelCryptoPredictor
from src.data_collector.dataset_creation import create_one_multichannel_dataset
from src.config import cfg


class CryptoTrainer:
    def __init__(
        self,
        X_train, y_train,
        X_val=None, y_val=None,
        X_test=None, y_test=None,
        device=None
    ):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.X_test = X_test
        self.y_test = y_test
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = MultiChannelCryptoPredictor().to(self.device)
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-5)

    def _prepare_loaders(self, X, y, batch_size, shuffle):
        dataset = TensorDataset(torch.tensor(X), torch.tensor(y).unsqueeze(1))
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    def save(self):
        torch.save(self.model.state_dict(), f'./storage/{cfg.data.interval}/model.pth')

    def train(self, epochs=30, batch_size=128):
        # Undersample
        rus = RandomUnderSampler(random_state=42)
        X_flat = self.X_train.reshape(self.X_train.shape[0], -1)
        X_res, y_res = rus.fit_resample(X_flat, self.y_train)
        X_res = X_res.reshape(-1, 9, cfg.model.window_size)

        train_loader = self._prepare_loaders(X_res, y_res, batch_size, shuffle=True)
        val_loader = self._prepare_loaders(self.X_val, self.y_val, batch_size, shuffle=False) if self.X_val is not None else None

        best_prec = 0.0
        best_state = None

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            for Xb, yb in train_loader:
                Xb, yb = Xb.to(self.device), yb.to(self.device)
                self.optimizer.zero_grad()
                preds = self.model(Xb)
                loss = self.criterion(preds, yb)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

            # Validation
            if val_loader:
                prec = self._evaluate(val_loader)
                print(f"Epoch {epoch+1:02d} | Loss={epoch_loss/len(train_loader):.4f} | Val Prec={prec:.2%}")
                if prec > best_prec:
                    best_prec = prec
                    best_state = self.model.state_dict().copy()
            else:
                print(f"Epoch {epoch+1:02d} | Loss={epoch_loss/len(train_loader):.4f}")

        if best_state:
            self.model.load_state_dict(best_state)
            torch.save(self.model.state_dict(), cfg.paths.model)
            print(f"\nSaved best model: {cfg.paths.model} | Prec={best_prec:.2%}")

    def _evaluate(self, loader):
        self.model.eval()
        preds_all, trues_all = [], []
        with torch.no_grad():
            for Xb, yb in loader:
                Xb = Xb.to(self.device)
                preds = self.model(Xb)
                preds_all.extend((preds.cpu().numpy() > 0.5).astype(int).flatten())
                trues_all.extend(yb.numpy().flatten())
        return precision_score(trues_all, preds_all)

    def backtest(self, df_test, fund_mean, fund_std, prob_threshold=None):
        prob_threshold = prob_threshold or cfg.model.prob_threshold
        window_size = cfg.model.window_size
        horizon = cfg.model.horizon

        self.model.eval()
        profits = []

        print("\n=== Бэктест ===")
        plt.figure(figsize=(12, 6))

        with torch.no_grad():
            for i in range(window_size, len(df_test) - horizon):
                print(2)
                window_df = df_test.iloc[i - window_size:i]
                sample = create_one_multichannel_dataset(
                    df_window=window_df,
                    global_fund_mean=fund_mean,
                    global_fund_std=fund_std
                )
                x = torch.tensor(sample).unsqueeze(0).to(self.device)
                prob = self.model(x).item()
                print(prob)

                if prob > prob_threshold:
                    entry = df_test[f'Close-{cfg.data.ticker}'].iloc[i]
                    exit_ = df_test[f'Close-{cfg.data.ticker}'].iloc[i + horizon]
                    pnl = exit_ / entry - 1
                    profits.append(pnl)
                    plt.scatter(df_test.index[i], entry, color='green', marker='^', s=80)

        if profits:
            total_return = np.prod([1 + p for p in profits]) - 1
            win_rate = np.mean([p > 0 for p in profits])
            print(f"Сделок: {len(profits)} | WinRate: {win_rate:.1%} | "
                  f"Mean PnL: {np.mean(profits)*100:+.2f}% | Total: {total_return*100:+.2f}%")
        else:
            print("Сделок не найдено.")

        plt.plot(df_test[f'Close-{cfg.data.ticker}'], label='Close')
        plt.title('Backtest')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.show()