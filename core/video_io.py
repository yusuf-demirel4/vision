"""
video_io.py — Video ingestion and output stitching.

Uses Supervision utilities for frame extraction and video writing.
"""

from typing import List, Tuple

import cv2
import numpy as np
import supervision as sv


def get_video_info(video_path: str) -> sv.VideoInfo:
    """Return metadata (fps, resolution, total_frames) for a video file."""
    return sv.VideoInfo.from_video_path(video_path)


def extract_first_frame(video_path: str) -> np.ndarray:
    """
    Read only the first frame of a video.

    Returns:
        BGR numpy array (H, W, 3).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise IOError(f"Cannot read first frame from: {video_path}")
    return frame


def frame_generator(video_path: str, start_time: float = 0.0, end_time: float = None):
    """
    Yield frames one-by-one from a video file within the specified time range.

    Args:
        video_path: Path to the video file.
        start_time: Seconds to skip from the beginning.
        end_time: Seconds to stop processing at.

    Yields:
        (index, frame) tuples where frame is a BGR numpy array.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0 # fallback

    # Efficiently seek to start time
    if start_time > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, int(start_time * 1000))
        # The first frame read will now be close to start_time
        idx = int(start_time * fps)
    else:
        idx = 0

    end_frame = int(end_time * fps) if end_time is not None and end_time > 0 else float('inf')

    while True:
        if idx > end_frame:
            break
            
        ret, frame = cap.read()
        if not ret:
            break
            
        yield idx, frame
        idx += 1
        
    cap.release()


def write_video(
    frames: List[np.ndarray],
    video_info: sv.VideoInfo,
    output_path: str,
) -> str:
    """
    Stitch a list of annotated frames into an MP4 video.

    Args:
        frames: List of BGR numpy arrays (all same resolution).
        video_info: Supervision VideoInfo with fps / resolution metadata.
        output_path: Destination file path.

    Returns:
        The output_path for convenience.
    """
    with sv.VideoSink(target_path=output_path, video_info=video_info) as sink:
        for frame in frames:
            sink.write_frame(frame)
    return output_path
