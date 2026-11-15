"""Tests for Model A's data, network and training step."""
import pandas as pd

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from posture.model_a import KeypointDataset, KeypointMLP, feature_stats
from posture.training import evaluate_epoch, train_one_epoch


def test_scaling_uses_training_stats_and_clips():
    frames = pd.DataFrame({"a": [0.0, 2.0, 4.0], "b": [1.0, 1.0, 1.0], "label": [0, 1, 1]})
    
    mean, std = feature_stats(frames, ["a", "b"])  # a: mean 2, spread 2; b never changes
    data = KeypointDataset(frames, ["a", "b"], mean, std, clip=0.5)
    x, y = data[0]
    
    assert len(data) == 3
    assert x.tolist() == [-0.5, 0.0]  # a: (0 - 2) / 2 = -1, clipped to -0.5; b: 0, no dividing by 0
    assert y.item() == 0


def test_model_gives_one_score_per_frame():
    model = KeypointMLP(62)
    model.eval()
    
    assert model(torch.zeros(8, 62)).shape == (8,)


def test_model_can_memorise_one_small_batch():
    # The standard "is my training code wired correctly?" check: 16 random frames must be learnt perfectly
    torch.manual_seed(0)
    
    x, y = torch.randn(16, 62), torch.tensor([0.0, 1.0] * 8)
    loader = DataLoader(TensorDataset(x, y), batch_size=16)
    model = KeypointMLP(62, dropout=0.0)
    loss_fn = nn.BCEWithLogitsLoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.01)
    
    for _ in range(300):
        train_one_epoch(model, loader, loss_fn, optimiser, torch.device("cpu"))
    
    _, probs = evaluate_epoch(model, loader, loss_fn, torch.device("cpu"))
    
    assert ((probs > 0.5) == y.numpy().astype(bool)).all()