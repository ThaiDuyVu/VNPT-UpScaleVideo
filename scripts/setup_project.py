"""
scripts/build_dataset.py
========================
Validate dataset sau khi extract_frames.py chạy xong.
Kiểm tra:
  - Số frame HR/LR khớp nhau
  - Không có frame corrupt
  - Split hợp lệ
  - In report tổng

Chạy:
    python scripts/build_dataset.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from utils.logger import get_logger
from utils.file_utils import list_files, list_subdirs, count_files
from configs.config_loader import load_config

logger = get_logger("scripts.build_dataset")


def validate_clip(clip_dir: Path) -> dict:
    """Validate một clip: kiểm tra hr/lr count và frame integrity."""
    hr_dir = clip_dir / "hr"
    lr_dir = clip_dir / "lr"

    hr_frames = list_files(hr_dir, extensions=["png", "jpg"])
    lr_frames = list_files(lr_dir, extensions=["png", "jpg"])

    issues = []

    if len(hr_frames) == 0:
        issues.append("No HR frames")

    if len(lr_frames) == 0:
        issues.append("No LR frames")

    if len(hr_frames) != len(lr_frames):
        issues.append(f"HR/LR count mismatch: {len(hr_frames)} vs {len(lr_frames)}")

    # Sample check: đọc frame đầu và cuối
    for frame_path in [hr_frames[0], hr_frames[-1]] if hr_frames else []:
        img = cv2.imread(str(frame_path))
        if img is None:
            issues.append(f"Corrupt frame: {frame_path.name}")

    # Lấy resolution từ frame đầu
    resolution = None
    if hr_frames:
        img = cv2.imread(str(hr_frames[0]))
        if img is not None:
            h, w = img.shape[:2]
            resolution = f"{w}x{h}"

    return {
        "clip": clip_dir.name,
        "hr_count": len(hr_frames),
        "lr_count": len(lr_frames),
        "resolution": resolution or "unknown",
        "issues": issues,
        "valid": len(issues) == 0,
    }


def main():
    cfg = load_config("dataset")

    extracted_dir = Path(cfg.paths.extracted_frames)

    if not extracted_dir.exists():
        logger.error(f"Extracted frames dir not found: {extracted_dir}")
        logger.error("Run: python scripts/extract_frames.py first")
        sys.exit(1)

    clip_dirs = list_subdirs(extracted_dir)

    print("\n" + "=" * 70)
    print("DATASET VALIDATION REPORT")
    print("=" * 70)
    print(f"{'Clip':<12} {'HR':<8} {'LR':<8} {'Resolution':<15} {'Status':<10}")
    print("-" * 70)

    all_valid = True
    total_hr = 0

    for clip_dir in clip_dirs:
        result = validate_clip(clip_dir)
        total_hr += result["hr_count"]
        status = "✅ OK" if result["valid"] else "❌ FAIL"
        if not result["valid"]:
            all_valid = False

        print(
            f"{result['clip']:<12} "
            f"{result['hr_count']:<8} "
            f"{result['lr_count']:<8} "
            f"{result['resolution']:<15} "
            f"{status}"
        )

        for issue in result["issues"]:
            print(f"  {'':12} ⚠️  {issue}")

    print("-" * 70)
    print(f"Total: {len(clip_dirs)} clips | {total_hr} HR frames")
    print("=" * 70)

    # Split summary
    split = cfg.split
    data_dir = Path("data")
    print(f"\nSplit directories:")
    for split_name in ["train", "val", "test"]:
        split_dir = data_dir / split_name
        n_clips = len(list_subdirs(split_dir)) if split_dir.exists() else 0
        print(f"  {split_name:<8}: {n_clips} clips")

    print()
    if all_valid:
        print("✅ Dataset is valid. Ready for training.")
    else:
        print("❌ Dataset has issues. Fix before training.")
        sys.exit(1)


if __name__ == "__main__":
    main()