"""Tests for frame sampling, resizing and choosing the main person."""

from types import SimpleNamespace

import numpy as np
import pytest

from posture.pose import pose_row, resize_longest, sample_frame_indices


def fake_pose(x0: float, y0: float, size: float) -> list:
    """33 made-up points spread over a size-by-size box starting at (x0, y0)."""
    
    return [
        SimpleNamespace(x=x0 + size * (i % 2), y=y0 + size * (i % 3) / 2, z=0.0, visibility=0.9)
        for i in range(33)
    ]

def test_keeps_two_of_every_three_frames():
    assert sample_frame_indices(9, src_fps=15, out_fps=10) == [0, 1, 3, 4, 6, 7]

def test_never_goes_past_the_last_frame():
    assert max(sample_frame_indices(301, src_fps=15, out_fps=10)) < 301

def test_rejects_a_higher_output_rate():
    with pytest.raises(ValueError):
        sample_frame_indices(100, src_fps=15, out_fps=30)

def test_resize_caps_the_longer_side_and_keeps_the_shape():
    image = np.zeros((1920, 1080, 3), dtype=np.uint8)
    assert resize_longest(image, 512).shape == (512, 288, 3)

def test_main_person_is_the_largest():
    small, large = fake_pose(0.1, 0.1, 0.1), fake_pose(0.4, 0.2, 0.5)
    row = pose_row(0, 0, (512, 288, 3), [small, large])
    assert row["n_poses"] == 2
    assert row["x11"] == large[11].x

def test_no_pose_gives_missing_values():
    row = pose_row(0, 0, (512, 288, 3), [])
    assert row["n_poses"] == 0
    assert np.isnan(row["x11"])