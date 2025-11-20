# src/models/cnn.py
import torch
import torch.nn as nn


class MultiChannelCryptoPredictor(nn.Module):
    def __init__(self, in_channels: int = 9, lengths: list[int] = None):
        super().__init__()
        if lengths is None:
            lengths = [8, 12, 15, 20, 25]

        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels, 32, L, padding=L//2) for L in lengths
        ])
        self.norms = nn.ModuleList([nn.InstanceNorm1d(32) for _ in lengths])
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(32 * len(lengths), 128),
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Sigmoid()
        )

    def forward(self, x):
        feats = []
        for conv, norm in zip(self.convs, self.norms):
            h = torch.relu(norm(conv(x)))
            h = self.pool(h).flatten(1)
            feats.append(h)
        x = torch.cat(feats, dim=1)
        return self.classifier(x)