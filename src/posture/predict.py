"""Score a new video end to end: video → keypoints → Model A → score, faults and tips. The app imports this."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from posture.features import joint_angles, normalise
from posture.feedback import MESSAGES, TIPS, check_rules, rating, video_measures
from posture.model_a import KeypointMLP
from posture.pose import BODY, extract_video, make_landmarker


@dataclass
class Feedback:
    """Everything the app shows for one video."""
    
    score: int                # Model A's chance of good form, 0-100
    band: str                 # "good", "needs work" or "poor"
    message: str
    faults: list[str]
    tips: list[str]           # one per fault
    checks: pd.DataFrame      # every rule: the video's value, the limit, flagged or not
    reps: int
    usable_share: float       # share of frames where the body was seen clearly
    keypoints: pd.DataFrame   # every sampled frame's points, for drawing the skeleton
    bottom_frames: list[int]  # frame numbers at the bottom of each rep


def frame_features(keypoints: pd.DataFrame, min_body_visibility: float) -> pd.DataFrame:
    """The 62 features and the usable flag for every frame, made exactly as for the training frames."""
    
    features = pd.concat([normalise(keypoints), joint_angles(keypoints)], axis=1)
    visibility = keypoints[[f"v{i:02d}" for i in BODY]].mean(axis=1)
    usable = (visibility >= min_body_visibility) & features.notna().all(axis=1)
    features[~usable] = np.nan  # unusable frames get no features
    
    return features.assign(usable=usable)


def load_model_a(path: Path) -> tuple[KeypointMLP, dict]:
    """A saved final Model A in evaluation mode, on the CPU (faster than the GPU for one small MLP)."""
    
    saved = torch.load(path, map_location="cpu")
    params = saved["params"]
    model = KeypointMLP(len(saved["feature_columns"]), params["hidden"], params["dropout"])
    model.load_state_dict(saved["weights"])
    
    return model.eval(), saved


@torch.no_grad()
def frame_probs(model: KeypointMLP, saved: dict, frames: pd.DataFrame, clip: float) -> np.ndarray:
    """Chance of good form for each frame, with the features scaled exactly as in training."""
    
    columns = saved["feature_columns"]
    mean, std = pd.Series(saved["mean"], index=columns), pd.Series(saved["std"], index=columns)
    scaled = ((frames[columns] - mean) / std).clip(-clip, clip)
    logits = model(torch.tensor(scaled.to_numpy(), dtype=torch.float32))
    
    return torch.sigmoid(logits).numpy()


def predict(video_path: Path, exercise: str, view: str, model_path: Path, pose_model_path: Path,
            bundle: dict) -> Feedback:
    """Score one video and name its faults, using the settings and limits saved in 11.2."""
    
    settings = bundle["settings"]
    
    with make_landmarker(pose_model_path, settings["pose_video_mode"],
                         settings["pose_min_detection"]) as landmarker:
        keypoints = extract_video(video_path, landmarker, settings["fps"], settings["frame_longest"],
                                  video_mode=settings["pose_video_mode"])
    
    frames = frame_features(keypoints, settings["min_body_visibility"])
    usable = frames[frames["usable"]]
    
    if len(usable) < settings["min_usable_frames"]:
        raise ValueError(f"The body was clear in only {len(usable)} frames: film the whole body, in good light.")

    model, saved = load_model_a(model_path)
    prob = float(frame_probs(model, saved, usable, settings["clip"]).mean())  # the video's score, as in evaluate
    measures, bottoms = video_measures(frames, exercise, settings["rep_min_drop"], settings["rep_min_gap"])
    checks = check_rules(measures, pd.DataFrame(bundle["limits"]), exercise, view)
    faults = checks.loc[checks["flagged"], "fault"].tolist()
    band = rating(prob, faults)
    
    return Feedback(score=round(prob * 100), band=band, message=MESSAGES[band], faults=faults,
                    tips=[TIPS[fault] for fault in faults], checks=checks, reps=len(bottoms),
                    usable_share=float(frames["usable"].mean()), keypoints=keypoints,
                    bottom_frames=keypoints["frame"].iloc[bottoms].tolist())