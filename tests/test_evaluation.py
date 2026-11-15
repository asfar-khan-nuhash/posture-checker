"""Tests for the shared evaluation helper."""
import pandas as pd
import pytest

from posture.evaluation import evaluate


def scores(probs: list[float]) -> pd.DataFrame:
    """Two good videos (a, b) and two bad ones (c, d), two frames each."""
    
    return pd.DataFrame({
        "video_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
        "label": [1, 1, 1, 1, 0, 0, 0, 0],
        "prob": probs,
    })


def test_perfect_predictions_score_one():
    result = evaluate(scores([0.9, 0.8, 0.7, 0.9, 0.1, 0.2, 0.3, 0.1]))
    
    assert result["frame_f1"] == 1
    assert result["video_f1"] == 1
    assert result["video_auc"] == 1


def test_always_guessing_good_is_no_better_than_chance():
    result = evaluate(scores([0.9] * 8))
    
    assert result["frame_bal_acc"] == 0.5
    assert result["frame_f1"] == pytest.approx(1 / 3)
    assert result["frame_auc"] == 0.5


def test_a_video_is_judged_by_its_average_frame():
    # video a: frames 0.9 and 0.2 average 0.55, so the video counts as good
    result = evaluate(scores([0.9, 0.2, 0.8, 0.8, 0.1, 0.1, 0.2, 0.2]))
    
    assert result["frame_f1"] < 1
    assert result["video_f1"] == 1