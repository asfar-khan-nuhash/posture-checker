"""Turn MediaPipe keypoints into features for model: normalised body positions and joint angles."""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from posture.pose import BODY, N_LANDMARKS

TORSO_MULTIPLIER = 2.5  # pose size is at least 2.5 torso lengths (based on MediaPipe's example)

# Each angle is measured at the middle point, between the lines to the other two
ANGLES = {
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),
    "left_shoulder": (13, 11, 23),
    "right_shoulder": (14, 12, 24),
    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),
    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),
}


def pixel_points(keypoints: pd.DataFrame) -> np.ndarray:
    """All 33 points in pixels, shape (frames, 33, 3). z uses the same scale as x, as MediaPipe intends."""

    width = keypoints[["width"]].to_numpy()
    height = keypoints[["height"]].to_numpy()
    
    x = keypoints[[f"x{i:02d}" for i in range(N_LANDMARKS)]].to_numpy() * width
    y = keypoints[[f"y{i:02d}" for i in range(N_LANDMARKS)]].to_numpy() * height
    z = keypoints[[f"z{i:02d}" for i in range(N_LANDMARKS)]].to_numpy() * width
    
    return np.stack([x, y, z], axis=-1)


def normalise(keypoints: pd.DataFrame) -> pd.DataFrame:
    """
    Body points 11-28 centred on the hips and divided by torso length (shoulders to hips).
    
    Pose size is the larger of 2.5 torso lengths and the distance from the hips to the
    farthest body point, both measured on the picture (MediaPipe's pose-classification
    example uses the same rule). Unlike torso length alone, it can't shrink to almost
    nothing when the torso points at the camera.
    """

    points = pixel_points(keypoints)

    hips = points[:, [23, 24]].mean(axis=1)
    shoulders = points[:, [11, 12]].mean(axis=1)
    torso = np.linalg.norm(shoulders[:, :2] - hips[:, :2], axis=1)
    
    farthest = np.linalg.norm(points[:, BODY, :2] - hips[:, None, :2], axis=2).max(axis=1)
    size = np.maximum(TORSO_MULTIPLIER * torso, farthest)
    size[size < 1] = np.nan  # a body under 1 pixel across means a broken pose
    scaled = (points - hips[:, None, :]) / size[:, None, None]

    columns = {}
    for i in BODY:
        for axis, name in enumerate("xyz"):
            columns[f"n{name}{i:02d}"] = scaled[:, i, axis]
    
    return pd.DataFrame(columns, index=keypoints.index)

# Angles and rep bottoms
def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The angle at b, in degrees, between the lines from b to a and from b to c. 180 = straight."""

    ba, bc = a - b, c - b
    lengths = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)

    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = (ba * bc).sum(axis=-1) / lengths
    
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))

def joint_angles(keypoints: pd.DataFrame) -> pd.DataFrame:
    """The eight joint angles in ANGLES, measured on the picture (x and y in pixels)."""

    points = pixel_points(keypoints)[:, :, :2]
    columns = {name: joint_angle(points[:, a], points[:, b], points[:, c])
               for name, (a, b, c) in ANGLES.items()}
    
    return pd.DataFrame(columns, index=keypoints.index)

def smooth_angle(angle: pd.Series) -> pd.Series:
    """Fill gaps inside the curve, then take a rolling median over 5 frames (half a second)."""

    return angle.interpolate(limit_area="inside").rolling(5, center=True, min_periods=1).median()

def rep_bottoms(angle: pd.Series, min_drop: float, min_gap: int) -> np.ndarray:
    """Positions where an angle curve reaches the bottom of a rep (a dip of at least min_drop degrees)."""

    smooth = smooth_angle(angle)
    
    if smooth.isna().all():
        return np.array([], dtype=int)
    
    filled = smooth.fillna(smooth.max()).to_numpy()
    bottoms, _ = find_peaks(-filled, prominence=min_drop, distance=min_gap)
    
    return bottoms

def key_frames(n_frames: int, bottoms: np.ndarray, window: int) -> np.ndarray:
    """True for frames within `window` frames of a rep bottom."""

    near = np.zeros(n_frames, dtype=bool)
    
    for bottom in bottoms:
        near[max(bottom - window, 0) : bottom + window + 1] = True
    
    return near