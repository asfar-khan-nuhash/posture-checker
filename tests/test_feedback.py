"""Tests for the fault rules, their limits and the rating."""

import numpy as np
import pandas as pd
import pytest

from posture.feedback import check_rules, fault_limits, frame_measures, rating, video_measures

COLUMNS = ["nx11", "ny11", "nx12", "ny12", "nx23", "ny23", "nx24", "ny24", "nx25", "nx26", "nx27", "nx28",
           "left_elbow", "right_elbow", "left_hip", "right_hip", "left_knee", "right_knee"]


def make_frames(n: int, **values) -> pd.DataFrame:
    """n made-up frames: every column is 0 unless given (one number, or a list of n numbers)."""
    
    frames = pd.DataFrame(0.0, index=range(n), columns=COLUMNS)
    
    for name, value in values.items():
        frames[name] = value
    
    return frames


def test_lean_is_0_when_upright_and_90_when_flat():
    # frame 0: shoulders straight above the hips (y grows downwards); frame 1: level with them
    frames = make_frames(2, nx11=[0, 0.5], nx12=[0, 0.5], ny11=[-0.5, 0], ny12=[-0.5, 0])
    lean = frame_measures(frames, "squat")["lean"]
    
    assert lean.tolist() == pytest.approx([0, 90])


def test_knee_width_compares_the_knee_gap_with_the_ankle_gap():
    frames = make_frames(1, nx25=-0.1, nx26=0.1, nx27=-0.2, nx28=0.2)
    
    assert frame_measures(frames, "squat")["knee_width"].iloc[0] == pytest.approx(0.5)


def test_measures_are_read_at_the_bottom_of_each_rep():
    # two squats: knees bend to 90 and then 100 degrees, holding each bottom for 5 frames
    down, up = np.linspace(170, 90, 8), np.linspace(90, 170, 8)
    knee = np.concatenate([[170] * 5, down, [90] * 5, up, [170] * 5,
                           np.linspace(170, 100, 8), [100] * 5, np.linspace(100, 170, 8), [170] * 5])
    frames = make_frames(len(knee), left_knee=knee, right_knee=knee)
    measures, bottoms = video_measures(frames, "squat", min_drop=30, min_gap=10)
    
    assert len(bottoms) == 2
    assert measures["depth"] == pytest.approx(95)  # the median of 90 and 100


def test_a_video_with_no_usable_frame_gets_no_measures():
    frames = make_frames(20) * np.nan
    measures, bottoms = video_measures(frames, "push_up", min_drop=30, min_gap=10)
    
    assert len(bottoms) == 0
    assert all(np.isnan(value) for value in measures.values())


def test_limits_come_from_the_good_videos_percentile():
    good = pd.DataFrame({"exercise": "squat", "view": "front",
                         "depth": np.arange(100, 111), "knee_width": np.linspace(0, 1, 11),
                         "lean": 0.0, "body_line": 0.0})
    limits = fault_limits(good, percentile=0.9).set_index(["exercise", "view", "measure"])
    
    assert limits.loc[("squat", "front", "depth"), "limit"] == pytest.approx(109)  # 90% are at or below it
    assert limits.loc[("squat", "front", "knee_width"), "limit"] == pytest.approx(0.1)  # 90% are at or above it


def test_rules_flag_only_past_the_limit_and_only_in_their_views():
    limits = pd.DataFrame({"exercise": "squat", "fault": ["shallow squat", "knees caving in"],
                           "view": "front", "measure": ["depth", "knee_width"],
                           "direction": ["above", "below"], "limit": [110.0, 0.8]})
    checks = check_rules({"depth": 120.0, "knee_width": 0.9}, limits, "squat", "front")
    
    assert checks.loc[checks["flagged"], "fault"].tolist() == ["shallow squat"]
    assert check_rules({"depth": 120.0, "knee_width": 0.9}, limits, "squat", "side").empty


def test_the_rating_needs_the_model_and_the_rules_to_agree():
    
    assert rating(0.8, []) == "good"
    assert rating(0.8, ["shallow squat"]) == "needs work"
    assert rating(0.3, []) == "needs work"
    assert rating(0.3, ["shallow squat"]) == "poor"