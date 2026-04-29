"""
utils/image_io.py
=================
Image read/write utilities.
Chuẩn hóa format: numpy uint8 BGR (OpenCV convention) hoặc RGB.
KHÔNG chứa model logic.
"""

import subprocess
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

from .logger import get_logger
from .file_utils import ensure_dir, list_files

logger = get_logger("utils.image_io")


# ============================================================
# READ / WRITE
# ============================================================

def read_image(
    path: Union[str, Path],
    color_mode: str = "rgb",       # "rgb" | "bgr" | "gray"
    dtype: str = "uint8",          # "uint8" | "float32"
) -> np.ndarray:
    """
    Đọc ảnh từ file.

    Args:
        path:       đường dẫn ảnh
        color_mode: "rgb" | "bgr" | "gray"
        dtype:      "uint8" [0,255] | "float32" [0,1]

    Returns:
        numpy array shape (H, W, C) hoặc (H, W) nếu gray
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Failed to read image: {path}")

    if color_mode == "rgb":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif color_mode == "gray":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # bgr: giữ nguyên

    if dtype == "float32":
        img = img.astype(np.float32) / 255.0

    return img


def write_image(
    img: np.ndarray,
    path: Union[str, Path],
    color_mode: str = "rgb",       # input format
    quality: int = 95,             # JPEG quality (PNG ignore)
) -> None:
    """
    Ghi ảnh ra file.

    Args:
        img:        numpy array (H,W,C) uint8 hoặc float32
        path:       đường dẫn output
        color_mode: format của img input ("rgb" | "bgr")
        quality:    JPEG quality nếu save .jpg
    """
    path = Path(path)
    ensure_dir(path.parent)

    # Convert float → uint8
    if img.dtype == np.float32 or img.dtype == np.float64:
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)

    # Convert RGB → BGR cho OpenCV
    if color_mode == "rgb" and len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    ext = path.suffix.lower()
    if ext in [".jpg", ".jpeg"]:
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 1]  # fast compress
    else:
        params = []

    success = cv2.imwrite(str(path), img, params)
    if not success:
        raise IOError(f"Failed to write image: {path}")


# ============================================================
# FRAME ↔ VIDEO
# ============================================================

def frames_to_video(
    frame_dir: Union[str, Path],
    output_path: Union[str, Path],
    fps: float = 30.0,
    frame_pattern: str = "%06d.png",
    codec: str = "libx264",
    crf: int = 18,
    audio_src: Optional[str] = None,
) -> None:
    """
    Merge frames thành video bằng FFmpeg.

    Args:
        frame_dir:      thư mục chứa frame đã đặt tên theo pattern
        output_path:    đường dẫn video output
        fps:            frame rate
        frame_pattern:  naming pattern, vd "%06d.png"
        codec:          video codec
        crf:            quality (thấp = tốt hơn)
        audio_src:      video gốc để copy audio (optional)
    """
    frame_dir = Path(frame_dir)
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(frame_dir / frame_pattern),
        "-c:v", codec,
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-preset", "slow",
    ]

    if audio_src:
        cmd += ["-i", str(audio_src), "-c:a", "aac", "-map", "0:v", "-map", "1:a"]

    cmd.append(str(output_path))

    logger.info(f"Merging frames → {output_path}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"FFmpeg merge failed:\n{result.stderr}")

    logger.info(f"Video saved: {output_path}")


def resize_image(
    img: np.ndarray,
    size: Tuple[int, int],             # (H, W)
    interpolation: str = "bicubic",
) -> np.ndarray:
    """Resize ảnh với interpolation method."""
    interp_map = {
        "nearest": cv2.INTER_NEAREST,
        "bilinear": cv2.INTER_LINEAR,
        "bicubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    interp = interp_map.get(interpolation, cv2.INTER_CUBIC)
    h, w = size
    return cv2.resize(img, (w, h), interpolation=interp)