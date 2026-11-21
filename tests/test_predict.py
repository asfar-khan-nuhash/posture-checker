"""Tests for preparing a new video's frames and scoring them with a saved Model A."""

import numpy as np
import pandas as pd
import pytest
import torch

from posture.model_a import KeypointMLP
from posture.predict import frame_features, frame_probs, load_model_a


def fake_keypoints(visibility: list[float]) -> pd.DataFrame:
    """One made-up frame per visibility value, with random points (NaN visibility = no person found)."""
    rng = np.random.default_rng(0)
    rows = []
    
    for frame, v in enumerate(visibility):
        row = {"frame": frame, "width": 640, "height": 480}
        
        for i in range(33):
            row[f"x{i:02d}"] = rng.uniform(0.2, 0.8)
            row[f"y{i:02d}"] = rng.uniform(0.2, 0.8)
            row[f"z{i:02d}"] = rng.uniform(-0.1, 0.1)
            row[f"v{i:02d}"] = v
        rows.append(row)
    
    return pd.DataFrame(rows)


def test_frames_with_a_hidden_body_are_not_usable():
    frames = frame_features(fake_keypoints([0.9, 0.2, np.nan]), min_body_visibility=0.5)
    
    assert frames["usable"].tolist() == [True, False, False]
    assert frames.drop(columns="usable").iloc[1:].isna().all(axis=None)  # unusable frames get no features
    assert frames.shape[1] == 62 + 1  # 54 positions + 8 angles, and the usable flag


def test_a_saved_model_a_loads_and_gives_one_chance_per_frame(tmp_path):
    columns = [f"f{i}" for i in range(4)]
    model = KeypointMLP(len(columns), hidden=8, dropout=0.0)
    path = tmp_path / "model.pt"
    
    torch.save({"weights": model.state_dict(), "params": {"hidden": 8, "dropout": 0.0},
                "feature_columns": columns, "mean": [0.0] * 4, "std": [1.0] * 4}, path)

    loaded, saved = load_model_a(path)
    frames = pd.DataFrame(np.random.default_rng(0).normal(size=(5, 4)), columns=columns)
    probs = frame_probs(loaded, saved, frames, clip=5.0)
    
    assert not loaded.training  # evaluation mode: dropout off, batch norm uses its saved averages
    assert probs.shape == (5,)
    assert ((probs > 0) & (probs < 1)).all()
    assert probs == pytest.approx(frame_probs(loaded, saved, frames, clip=5.0))  # same input, same answer