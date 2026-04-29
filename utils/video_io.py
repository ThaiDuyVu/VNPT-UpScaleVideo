"""
utils/video_io.py
=================
Video I/O utilities.
Cung cấp thông tin video và extract frames.
KHÔNG chứa model logic.
"""

import subprocess
import json
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple, Union

import cv2
import numpy as np

from .logger import get_logger
from .file_utils import ensure_dir

logger = get_logger("utils.video_io")


# ============================================================
# VIDEO METADATA
# ============================================================

def get_video_info(video_path: Union[str, Path]) -> Dict:
    """
    Lấy metadata của video bằng ffprobe.

    Returns dict với keys:
        width, height, fps, num_frames, duration, codec
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams", "-show_format",
        str(video_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Fallback: dùng OpenCV
        return _get_video_info_cv2(video_path)

    data = json.loads(result.stdout)
    video_stream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"),
        None,
    )

    if not video_stream:
        return _get_video_info_cv2(video_path)

    # Parse FPS (có thể là fraction như "30000/1001")
    fps_str = video_stream.get("r_frame_rate", "30/1")
    fps = _parse_fps(fps_str)

    # Số frame
    nb_frames = video_stream.get("nb_frames")
    duration = float(data.get("format", {}).get("duration", 0))
    num_frames = int(nb_frames) if nb_frames else int(duration * fps)

    return {
        "width": int(video_stream.get("width", 0)),
        "height": int(video_stream.get("height", 0)),
        "fps": fps,
        "num_frames": num_frames,
        "duration": duration,
        "codec": video_stream.get("codec_name", "unknown"),
        "path": str(video_path),
    }


def _get_video_info_cv2(video_path: Path) -> Dict:
    """Fallback: dùng OpenCV để lấy video info."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "num_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "duration": 0.0,
        "codec": "unknown",
        "path": str(video_path),
    }
    fps = info["fps"] or 30.0
    info["duration"] = info["num_frames"] / fps
    cap.release()
    return info


def _parse_fps(fps_str: str) -> float:
    """Parse fps string như '30000/1001' → float."""
    if "/" in fps_str:
        num, den = fps_str.split("/")
        return float(num) / float(den)
    return float(fps_str)


# ============================================================
# FRAME EXTRACTION
# ============================================================

def extract_frames_from_video(
    video_path: Union[str, Path],
    output_dir: Union[str, Path],
    fps: Optional[float] = None,          # None = giữ nguyên fps gốc
    max_frames: Optional[int] = None,     # None = extract tất cả
    start_frame: int = 0,
    frame_format: str = "png",
    quality: int = 95,
    resize: Optional[Tuple[int, int]] = None,  # (H, W), None = giữ nguyên
) -> List[Path]:
    """
    Extract frames từ video ra thư mục.

    Args:
        video_path:   đường dẫn video input
        output_dir:   thư mục lưu frame
        fps:          fps extract, None = giữ nguyên
        max_frames:   giới hạn số frame, None = tất cả
        start_frame:  frame bắt đầu
        frame_format: "png" | "jpg"
        quality:      chất lượng jpg (95) hoặc png compress (1-9)
        resize:       (H, W) nếu muốn resize frame khi extract

    Returns:
        List[Path] các frame đã extract
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    ensure_dir(output_dir)

    info = get_video_info(video_path)
    source_fps = info["fps"]
    total_frames = info["num_frames"]

    logger.info(
        f"Extracting: {video_path.name} | "
        f"{info['width']}x{info['height']} | "
        f"{source_fps:.2f}fps | {total_frames} frames"
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    # Tính frame interval nếu muốn đổi fps
    if fps and fps < source_fps:
        frame_interval = round(source_fps / fps)
    else:
        frame_interval = 1

    saved_paths = []
    frame_idx = 0
    saved_idx = 0

    # Skip đến start_frame
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        frame_idx = start_frame

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            # Resize nếu cần
            if resize is not None:
                h, w = resize
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LANCZOS4)

            # Save frame
            frame_name = f"{saved_idx:06d}.{frame_format}"
            frame_path = output_dir / frame_name

            if frame_format == "png":
                cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            else:
                cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])

            saved_paths.append(frame_path)
            saved_idx += 1

            if max_frames and saved_idx >= max_frames:
                break

        frame_idx += 1

    cap.release()
    logger.info(f"Extracted {saved_idx} frames → {output_dir}")
    return saved_paths


def frame_generator(
    video_path: Union[str, Path],
    color_mode: str = "rgb",
) -> Generator[Tuple[int, np.ndarray], None, None]:
    """
    Generator yield từng frame của video.
    Dùng cho inference streaming — không load tất cả vào RAM.

    Yields:
        (frame_idx, frame_array) với frame_array là RGB uint8
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if color_mode == "rgb":
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        yield idx, frame
        idx += 1

    cap.release()