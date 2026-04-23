"""Frame extraction from video using OpenCV. Three strategies: all, uniform_fps, uniform_count."""
from typing import Optional
import cv2
import numpy as np


def extract_frames(
    video_path: str,
    strategy: str = "uniform_count",
    num_frames: Optional[int] = 30,
    fps_target: Optional[float] = None,
    start_s: Optional[float] = 0,
    end_s: Optional[float] = None,
) -> list[dict]:
    """
    Extract frames from a video file.

    Returns list of dicts: {global_index, timestamp_s, jpeg_bytes, width, height}
    """
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s = total_frames / video_fps if video_fps > 0 else 0

    if end_s is None or end_s > duration_s:
        end_s = duration_s

    start_frame = int((start_s or 0) * video_fps)
    end_frame = int(end_s * video_fps)
    end_frame = min(end_frame, total_frames)

    # Determine which frame indices to grab
    if strategy == "all":
        indices = list(range(start_frame, end_frame))

    elif strategy == "uniform_fps":
        target_fps = fps_target or 10.0
        step = max(1, int(video_fps / target_fps))
        indices = list(range(start_frame, end_frame, step))

    elif strategy == "uniform_count":
        count = min(num_frames or 30, end_frame - start_frame)
        if count <= 0:
            cap.release()
            return []
        indices = np.linspace(start_frame, end_frame - 1, count, dtype=int).tolist()

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    # Extract frames
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        h, w = frame.shape[:2]
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

        frames.append({
            "global_index": idx,
            "timestamp_s": idx / video_fps if video_fps > 0 else 0,
            "jpeg_bytes": jpeg.tobytes(),
            "width": w,
            "height": h,
        })

    cap.release()
    return frames
