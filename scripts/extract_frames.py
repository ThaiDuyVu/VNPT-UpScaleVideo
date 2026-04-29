"""
scripts/extract_frames.py
=========================
Script extract frames từ raw videos ra data/extracted_frames/.

Cấu trúc output:
    data/extracted_frames/
    ├── clip_1/
    │   ├── hr/        ← frame gốc (High Resolution)
    │   └── lr/        ← frame đã downscale (Low Resolution, giả lập)
    ├── clip_2/
    ...

Chạy:
    python scripts/extract_frames.py
    python scripts/extract_frames.py --config configs/dataset.yaml
    python scripts/extract_frames.py --clip clip_1  # chỉ extract 1 clip
"""

import argparse
import sys
from pathlib import Path

# Thêm root vào sys.path để import utils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from utils.logger import get_logger
from utils.file_utils import ensure_dir, list_files, list_subdirs, count_files
from utils.video_io import get_video_info, extract_frames_from_video
from configs.config_loader import load_config

logger = get_logger("scripts.extract_frames", log_file="outputs/logs/extract_frames.log")


# ============================================================
# CORE FUNCTIONS
# ============================================================

def create_lr_frames(
    hr_dir: Path,
    lr_dir: Path,
    scale_factor: int = 4,
    degradation: str = "bicubic",   # bicubic | area
) -> int:
    """
    Tạo LR frames bằng cách downscale HR frames.
    Đây là degradation simulation cơ bản.
    Augmentation phức tạp hơn (blur, noise, ...) nằm ở datasets/augmentations.py

    Args:
        hr_dir:       thư mục chứa HR frames
        lr_dir:       thư mục lưu LR frames
        scale_factor: downscale factor
        degradation:  phương pháp downscale

    Returns:
        Số frame đã tạo
    """
    ensure_dir(lr_dir)

    interp_map = {
        "bicubic": cv2.INTER_CUBIC,
        "area": cv2.INTER_AREA,       # tốt nhất cho downscale
        "bilinear": cv2.INTER_LINEAR,
    }
    interp = interp_map.get(degradation, cv2.INTER_AREA)

    hr_frames = list_files(hr_dir, extensions=["png", "jpg"])
    if not hr_frames:
        logger.warning(f"No HR frames found in: {hr_dir}")
        return 0

    count = 0
    for frame_path in hr_frames:
        img = cv2.imread(str(frame_path))
        if img is None:
            logger.warning(f"Cannot read frame: {frame_path}")
            continue

        h, w = img.shape[:2]
        lr_h, lr_w = h // scale_factor, w // scale_factor

        lr_img = cv2.resize(img, (lr_w, lr_h), interpolation=interp)

        lr_path = lr_dir / frame_path.name
        cv2.imwrite(str(lr_path), lr_img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        count += 1

    return count


def extract_clip(
    clip_dir: Path,
    output_base: Path,
    cfg,
    scale_factor: int = 4,
    overwrite: bool = False,
) -> dict:
    """
    Extract frames từ 1 clip directory (có thể chứa 1 hoặc nhiều video).

    Args:
        clip_dir:     thư mục clip (vd: data/raw_videos/clip_1/)
        output_base:  thư mục gốc output (data/extracted_frames/)
        cfg:          dataset config
        scale_factor: scale factor để tạo LR
        overwrite:    có extract lại nếu đã tồn tại

    Returns:
        dict stats
    """
    clip_name = clip_dir.name  # vd: "clip_1"
    clip_out = output_base / clip_name
    hr_dir = clip_out / "hr"
    lr_dir = clip_out / "lr"

    # Skip nếu đã extract và không overwrite
    if hr_dir.exists() and count_files(hr_dir, ["png"]) > 0 and not overwrite:
        existing = count_files(hr_dir, ["png"])
        logger.info(f"[SKIP] {clip_name}: {existing} frames already extracted")
        return {"clip": clip_name, "status": "skipped", "frames": existing}

    ensure_dir(hr_dir)
    ensure_dir(lr_dir)

    # Tìm video files trong clip dir
    video_exts = ["mp4", "avi", "mov", "mkv", "webm", "flv", "m4v"]
    video_files = list_files(clip_dir, extensions=video_exts)

    if not video_files:
        # Thử tìm trực tiếp (clip_dir chính là video file)
        logger.warning(f"No video files found in: {clip_dir}")
        return {"clip": clip_name, "status": "no_video", "frames": 0}

    total_frames = 0

    for video_path in video_files:
        info = get_video_info(video_path)
        logger.info(
            f"Processing: {video_path.name} | "
            f"{info['width']}x{info['height']} @ {info['fps']:.2f}fps | "
            f"{info['num_frames']} frames"
        )

        # Extract HR frames
        # Nếu nhiều video trong 1 clip → offset frame idx
        saved = extract_frames_from_video(
            video_path=video_path,
            output_dir=hr_dir,
            fps=None,                            # giữ fps gốc
            frame_format=cfg.video.frame_format,
        )
        total_frames += len(saved)

    # Tạo LR frames từ HR
    logger.info(f"Creating LR frames for {clip_name} (scale x{scale_factor})...")
    lr_count = create_lr_frames(
        hr_dir=hr_dir,
        lr_dir=lr_dir,
        scale_factor=scale_factor,
    )

    logger.info(
        f"✅ {clip_name}: {total_frames} HR frames, {lr_count} LR frames"
    )

    return {
        "clip": clip_name,
        "status": "done",
        "hr_frames": total_frames,
        "lr_frames": lr_count,
    }


def build_dataset_split(
    extracted_dir: Path,
    data_dir: Path,
    cfg,
) -> None:
    """
    Tạo symlink hoặc copy frames vào data/train, data/val, data/test
    theo split config trong dataset.yaml.

    Dùng symlink để tiết kiệm disk space.
    """
    split_cfg = cfg.split
    train_clips = [f"clip_{i}" for i in split_cfg.train_clips]
    val_clips   = [f"clip_{i}" for i in split_cfg.val_clips]
    test_clips  = [f"clip_{i}" for i in split_cfg.test_clips]

    split_map = {
        "train": train_clips,
        "val":   val_clips,
        "test":  test_clips,
    }

    for split_name, clips in split_map.items():
        split_dir = data_dir / split_name
        ensure_dir(split_dir)

        for clip_name in clips:
            src = extracted_dir / clip_name
            dst = split_dir / clip_name

            if not src.exists():
                logger.warning(f"Clip not found for split: {src}")
                continue

            if dst.exists() or dst.is_symlink():
                dst.unlink() if dst.is_symlink() else None

            try:
                dst.symlink_to(src.resolve())
                logger.info(f"  {split_name}/{clip_name} → symlink created")
            except Exception:
                # Windows không hỗ trợ symlink tốt → copy
                import shutil
                shutil.copytree(src, dst, dirs_exist_ok=True)
                logger.info(f"  {split_name}/{clip_name} → copied")

    logger.info("✅ Dataset split complete.")


def print_summary(stats: list, cfg) -> None:
    """In summary table sau khi extract."""
    print("\n" + "=" * 60)
    print("EXTRACTION SUMMARY")
    print("=" * 60)
    print(f"{'Clip':<15} {'Status':<12} {'HR Frames':<12} {'LR Frames':<12}")
    print("-" * 60)

    total_hr = 0
    total_lr = 0
    for s in stats:
        hr = s.get("hr_frames", s.get("frames", 0))
        lr = s.get("lr_frames", 0)
        total_hr += hr
        total_lr += lr
        print(f"{s['clip']:<15} {s['status']:<12} {hr:<12} {lr:<12}")

    print("-" * 60)
    print(f"{'TOTAL':<15} {'':<12} {total_hr:<12} {total_lr:<12}")
    print("=" * 60)

    # Split info
    split = cfg.split
    print(f"\nDataset split:")
    print(f"  Train: clip {split.train_clips}")
    print(f"  Val:   clip {split.val_clips}")
    print(f"  Test:  clip {split.test_clips}")


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Extract frames từ raw videos"
    )
    parser.add_argument(
        "--config", default="configs/dataset.yaml",
        help="Path to dataset config"
    )
    parser.add_argument(
        "--raw-dir", default=None,
        help="Override raw video directory"
    )
    parser.add_argument(
        "--out-dir", default=None,
        help="Override extracted frames directory"
    )
    parser.add_argument(
        "--clip", default=None,
        help="Chỉ extract 1 clip cụ thể (vd: clip_1)"
    )
    parser.add_argument(
        "--scale", type=int, default=4,
        help="Scale factor để tạo LR (default: 4)"
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Extract lại dù đã tồn tại"
    )
    parser.add_argument(
        "--no-split", action="store_true",
        help="Bỏ qua bước tạo train/val/test split"
    )
    args = parser.parse_args()

    # Load config
    cfg = load_config("dataset", config_dir=Path(args.config).parent)

    raw_dir = Path(args.raw_dir or cfg.paths.raw_videos)
    extracted_dir = Path(args.out_dir or cfg.paths.extracted_frames)
    data_dir = Path("data")

    logger.info(f"Raw videos dir:     {raw_dir}")
    logger.info(f"Output frames dir:  {extracted_dir}")
    logger.info(f"Scale factor:       x{args.scale}")

    # Tìm clip directories
    if args.clip:
        clip_dirs = [raw_dir / args.clip]
    else:
        clip_dirs = list_subdirs(raw_dir)
        if not clip_dirs:
            logger.error(f"No clip directories found in: {raw_dir}")
            sys.exit(1)

    logger.info(f"Found {len(clip_dirs)} clip(s): {[d.name for d in clip_dirs]}")

    # Extract từng clip
    stats = []
    for clip_dir in clip_dirs:
        stat = extract_clip(
            clip_dir=clip_dir,
            output_base=extracted_dir,
            cfg=cfg,
            scale_factor=args.scale,
            overwrite=args.overwrite,
        )
        stats.append(stat)

    # Build train/val/test split
    if not args.no_split:
        logger.info("Building dataset split...")
        build_dataset_split(
            extracted_dir=extracted_dir,
            data_dir=data_dir,
            cfg=cfg,
        )

    # Print summary
    print_summary(stats, cfg)


if __name__ == "__main__":
    main()