from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2


def extract_video_frames(
    video_path: str | Path,
    output_dir: Path,
    fps: int,
    max_frames: int,
) -> Tuple[List[Path], float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")

    source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(int(round(source_fps / max(fps, 1))), 1)
    frame_paths: List[Path] = []
    frame_idx = 0
    saved_idx = 0

    while capture.isOpened() and saved_idx < max_frames:
        success, frame = capture.read()
        if not success:
            break
        if frame_idx % frame_interval == 0:
            frame_path = output_dir / f"frame_{saved_idx:05d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            frame_paths.append(frame_path)
            saved_idx += 1
        frame_idx += 1

    capture.release()
    return frame_paths, float(min(fps, max(1, round(source_fps))))


def build_video_from_frames(frame_dir: Path, output_path: Path, fps: float) -> Path:
    frame_paths = sorted(frame_dir.glob("*.jpg"))
    if not frame_paths:
        raise ValueError("No frames available to build annotated video.")
    first_frame = cv2.imread(str(frame_paths[0]))
    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path))
        writer.write(frame)
    writer.release()
    return output_path
