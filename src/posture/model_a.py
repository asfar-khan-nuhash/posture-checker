"""Model A: a small neural network, built from scratch, that judges form from keypoint features."""

import pandas as pd

import torch
from torch import nn
from torch.utils.data import Dataset


def feature_stats(frames: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.Series, pd.Series]:
    """Mean and spread of each feature in the training frames, used to scale every split the same way."""

    std = frames[feature_columns].std().replace(0, 1)  # a constant feature would mean dividing by 0
    
    return frames[feature_columns].mean(), std


class KeypointDataset(Dataset):
    """Frames as tensors: scaled features in, label (1 = good form) out."""

    def __init__(self, frames: pd.DataFrame, feature_columns: list[str],
                 mean: pd.Series, std: pd.Series, clip: float = 5.0):
        
        scaled = ((frames[feature_columns] - mean) / std).clip(-clip, clip)

        self.x = torch.tensor(scaled.to_numpy(), dtype=torch.float32)
        self.y = torch.tensor(frames["label"].to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[i], self.y[i]


class KeypointMLP(nn.Module):
    """Features → hidden → hidden/2 → one score (a logit: above 0 means good form)."""

    def __init__(self, n_inputs: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)  # (batch, 1) → (batch,)