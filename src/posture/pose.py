"""Frame sampling and MediaPipe pose extraction, to be shared by the notebook and the application."""

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks.python import BaseOptions, vision

N_LANDMARKS = 33
# shoulders to ankles; points 0-10 are the blurred face, which are kept out of the body checks
BODY = range(11, 29)  

# Frame Helper Functions
def sample_frame_indices(total: int, src_fps: float, out_fps: float) -> list[int]:
    """Frame numbers to keep so a src_fps video is sampled at out_fps."""

    if out_fps > src_fps:
        raise ValueError(f"Can't sample at {out_fps} fps from a {src_fps} fps video")
    
    step = src_fps / out_fps
    return [int(k * step) for k in range(int(total / step))]


def resize_longest(image: np.ndarray, longest: int) -> np.ndarray:
    """Shrink an image so its longer side is `longest` pixels. Smaller images stay as they are."""

    height, width = image.shape[:2]
    scale = longest / max(height, width)
    
    if scale >= 1:
        return image
    
    size = (round(width * scale), round(height * scale))  # OpenCV wants (width, height)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def body_area(pose) -> float:
    """Area of the box around a pose's body points (11-28), as a fraction of the image."""

    xs = [pose[i].x for i in BODY]
    ys = [pose[i].y for i in BODY]
    
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def pose_row(index: int, timestamp_ms: int, shape: tuple, poses: list) -> dict:
    """One table row for one frame, using the person with the largest body box."""

    height, width = shape[:2]
    
    row = {"frame": index, "t_ms": timestamp_ms, "width": width, "height": height,
           "n_poses": len(poses)}
    
    main = max(poses, key=body_area) if poses else None
    
    for i in range(N_LANDMARKS):
        point = main[i] if main else None
        row[f"x{i:02d}"] = point.x if point else np.nan
        row[f"y{i:02d}"] = point.y if point else np.nan
        row[f"z{i:02d}"] = point.z if point else np.nan
        row[f"v{i:02d}"] = point.visibility if point else np.nan
    
    return row


# MediaPipe Helper Functions
def make_landmarker(
    model_path: Path, video_mode: bool = True, min_detection: float = 0.5
) -> vision.PoseLandmarker:
    """A MediaPipe pose landmarker that looks for up to two people."""

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
        running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
        num_poses=2,
        min_pose_detection_confidence=min_detection,
    )

    return vision.PoseLandmarker.create_from_options(options)


def extract_video(
    video_path: Path,
    landmarker: vision.PoseLandmarker,
    out_fps: float,
    longest: int,
    frames_dir: Path | None = None,
    video_mode: bool = True,
) -> pd.DataFrame:
    """
    Sample a video and find the main person's pose in every kept frame.
    If frames_dir is given, each kept frame is also saved there as a JPG.
    Returns one row per kept frame (see pose_row).
    """

    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    keep = set(sample_frame_indices(total, src_fps, out_fps))

    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    try:
        for index in range(total):
            ok, frame = cap.read()
            if not ok:
                break
            
            if index not in keep:
                continue
            
            frame = resize_longest(frame, longest)
            if frames_dir is not None:
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                (frames_dir / f"{index:05d}.jpg").write_bytes(jpg.tobytes())
            
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(index * 1000 / src_fps)
            
            if video_mode:
                result = landmarker.detect_for_video(image, timestamp_ms)
            else:
                result = landmarker.detect(image)
            
            rows.append(pose_row(index, timestamp_ms, rgb.shape, result.pose_landmarks))
    finally:
        cap.release()
   
    return pd.DataFrame(rows)