"""Fault rules from joint angles, coaching tips, and the rating, shared by the notebook and predict()."""

import numpy as np
import pandas as pd

from posture.features import rep_bottoms, smooth_angle

ALL_VIEWS = ("diagonal", "front", "side")
SIDE_VIEWS = ("diagonal", "side")  # where the body line and forward lean can be seen

# exercise: [(fault, measure, flagged when the measure is "above" or "below" its limit, views it can be seen in)]
RULES = {
    "push_up": [("shallow push-up", "depth", "above", ALL_VIEWS),
                ("hips out of line", "body_line", "below", SIDE_VIEWS)],
    "squat": [("shallow squat", "depth", "above", ALL_VIEWS),
              ("leaning forward", "lean", "above", SIDE_VIEWS),
              ("knees caving in", "knee_width", "below", ("front",))],
}

TIPS = {
    "shallow push-up": "Lower your chest until your elbows bend to about 90 degrees, then press back up.",
    "hips out of line": "Brace your stomach and squeeze your glutes: keep one straight line from shoulders to heels.",
    "shallow squat": "Sit your hips back and down until your thighs are about level with the floor.",
    "leaning forward": "Keep your chest up and your weight over the middle of your feet as you lower.",
    "knees caving in": "Push your knees out so they stay in line with your toes.",
}

MESSAGES = {
    "good": "Good form: the model and the rules agree.",
    "needs work": "Close: the model and the rules disagree, so check the tips and your key frames.",
    "poor": "Your form needs work: start with the tips below.",
}


# Measure functions
def frame_measures(frames: pd.DataFrame, exercise: str) -> pd.DataFrame:
    """The four measures the rules use, for every frame (NaN where a frame isn't usable).

    Works on the normalised points: they are the picture's pixels, moved and scaled the
    same way in x and y, so angles and ratios are the same as on the picture.
    """

    shoulder_x = frames[["nx11", "nx12"]].mean(axis=1)
    shoulder_y = frames[["ny11", "ny12"]].mean(axis=1)
    hip_x = frames[["nx23", "nx24"]].mean(axis=1)
    hip_y = frames[["ny23", "ny24"]].mean(axis=1)
    joints = ["left_elbow", "right_elbow"] if exercise == "push_up" else ["left_knee", "right_knee"]
    
    return pd.DataFrame({
        "depth": frames[joints].mean(axis=1),  # the rep angle: smaller = deeper
        "body_line": frames[["left_hip", "right_hip"]].mean(axis=1),  # shoulder-hip-knee: 180 = straight
        "lean": np.degrees(np.arctan2((shoulder_x - hip_x).abs(), hip_y - shoulder_y)),  # 0 = upright
        "knee_width": (frames["nx25"] - frames["nx26"]).abs() / (frames["nx27"] - frames["nx28"]).abs(),
    }, index=frames.index)


def video_measures(frames: pd.DataFrame, exercise: str, min_drop: float,
                   min_gap: int) -> tuple[dict, np.ndarray]:
    """Each measure at the bottom of the reps (median over reps), and where the rep bottoms are."""
    
    per_frame = frame_measures(frames, exercise)
    bottoms = rep_bottoms(per_frame["depth"], min_drop, min_gap)
    
    if len(bottoms):
        at = bottoms
    
    elif per_frame["depth"].notna().any():
        at = [int(np.nanargmin(smooth_angle(per_frame["depth"]).to_numpy()))]  # no clear rep: the deepest frame
    
    else:
        at = []  # no usable frame: nothing can be measured
    
    measures = {name: float(smooth_angle(values).iloc[at].median()) for name, values in per_frame.items()}
    
    return measures, bottoms


# Limits, checks and ratings
def fault_limits(good_videos: pd.DataFrame, percentile: float) -> pd.DataFrame:
    """Each rule's limit in each view: the value that `percentile` of good-form videos stay within."""
    
    rows = []
    
    for exercise, rules in RULES.items():
        for fault, measure, direction, views in rules:
            for view in views:
                chosen = (good_videos["exercise"] == exercise) & (good_videos["view"] == view)
                values = good_videos.loc[chosen, measure]
                share = percentile if direction == "above" else 1 - percentile
                
                rows.append({"exercise": exercise, "fault": fault, "view": view, "measure": measure,
                             "direction": direction, "limit": round(float(values.quantile(share)), 2),
                             "videos": int(values.notna().sum())})
    
    return pd.DataFrame(rows)


def check_rules(measures: dict, limits: pd.DataFrame, exercise: str, view: str) -> pd.DataFrame:
    """Every rule for this exercise and view: the video's value, the limit, and whether it's past it."""
    
    rules = limits[(limits["exercise"] == exercise) & (limits["view"] == view)].copy()
    rules["value"] = [float(measures[measure]) for measure in rules["measure"]]  # plain numbers, not text
    above = (rules["direction"] == "above") & (rules["value"] > rules["limit"])
    below = (rules["direction"] == "below") & (rules["value"] < rules["limit"])
    rules["flagged"] = above | below  # a measure that couldn't be taken (NaN) is never flagged
    
    return rules[["fault", "measure", "value", "limit", "flagged"]].reset_index(drop=True)


def rating(prob: float, faults: list[str]) -> str:
    """Both the model and the rules must agree before the rating is "good" (or "poor")."""
    
    model_good = prob >= 0.5
    rules_good = not faults  # an empty list counts as False
    
    if model_good and rules_good:
        return "good"
    
    if not model_good and not rules_good:
        return "poor"
    
    return "needs work"