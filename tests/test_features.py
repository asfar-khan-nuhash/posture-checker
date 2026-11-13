"""Tests for normalising keypoints, joint angles and finding rep bottoms."""

import numpy as np
import pandas as pd
import pytest

from posture.features import joint_angle, key_frames, normalise, rep_bottoms, smooth_angle


def fake_keypoints(scale: float = 1.0, shift: float = 0.0, shoulder_y: float = 0.2) -> pd.DataFrame:
    """One made-up frame: shoulders at y = shoulder_y, hips at y=0.5, every point scaled and shifted."""

    row = {"width": 100, "height": 100}
    
    for i in range(33):
        # Shoulder stay at shoulder_y, hips stay at 0.5 and other points are spread out
        y = shoulder_y if i in (11, 12) else 0.5 if i in (23, 24) else 0.3 + i / 100
        x = 0.4 if i % 2 else 0.6
        
        row[f"x{i:02d}"] = x * scale + shift
        row[f"y{i:02d}"] = y * scale + shift
        row[f"z{i:02d}"] = 0.0
        row[f"v{i:02d}"] = 0.9
    
    return pd.DataFrame([row])


def test_right_angle_is_90_degrees():
    a, b, c = np.array([1.0, 0.0]), np.array([0.0, 0.0]), np.array([0.0, 1.0])
    
    assert joint_angle(a, b, c) == pytest.approx(90)


def test_straight_line_is_180_degrees():
    a, b, c = np.array([-1.0, 0.0]), np.array([0.0, 0.0]), np.array([1.0, 0.0])
    
    assert joint_angle(a, b, c) == pytest.approx(180)


def test_hips_end_up_at_zero():
    norm = normalise(fake_keypoints()).iloc[0]

    assert (norm["nx23"] + norm["nx24"]) / 2 == pytest.approx(0)
    assert (norm["ny23"] + norm["ny24"]) / 2 == pytest.approx(0)


def test_a_torso_pointing_at_the_camera_does_not_blow_up():
    # shoulders almost on top of the hips: the torso looks only 1 pixel long
    norm = normalise(fake_keypoints(shoulder_y=0.49))

    assert norm.abs().max(axis=None) <= 1


def test_size_and_position_do_not_matter():
    small = normalise(fake_keypoints(scale=1.0, shift=0.0))
    big_and_moved = normalise(fake_keypoints(scale=1.5, shift=-0.1))
    
    pd.testing.assert_frame_equal(small, big_and_moved)


def test_finds_every_rep_bottom():
    frames = np.arange(100)
    angle = pd.Series(130 + 40 * np.cos(2 * np.pi * frames / 24))  # bottoms at 12, 36, 60, 84
    
    assert list(rep_bottoms(angle, min_drop=30, min_gap=10)) == [12, 36, 60, 84]


def test_no_pose_means_no_bottoms():
    angle = pd.Series([np.nan] * 50)
    
    assert len(rep_bottoms(angle, min_drop=30, min_gap=10)) == 0


def test_key_frames_surround_each_bottom():
    near = key_frames(10, bottoms=[0, 6], window=1)
    
    assert list(np.flatnonzero(near)) == [0, 1, 5, 6, 7]


def test_smoothing_fills_a_gap_inside_the_curve():
    angle = pd.Series([170.0, 160.0, np.nan, np.nan, 130.0, 120.0])
    
    assert smooth_angle(angle).notna().all()