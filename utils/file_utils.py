"""
utils/file_utils.py
===================
Filesystem utility functions.
KHÔNG chứa model/data logic.
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional, Union


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Tạo thư mục nếu chưa tồn tại.
    Trả về Path object.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_files(
    directory: Union[str, Path],
    extensions: Optional[List[str]] = None,
    recursive: bool = False,
    sort: bool = True,
) -> List[Path]:
    """
    List files trong thư mục, filter theo extension.

    Args:
        directory:  thư mục cần list
        extensions: list extension cần filter, vd ['.png', '.jpg']
                    None = lấy tất cả
        recursive:  có tìm trong subfolder không
        sort:       sort theo tên file

    Returns:
        List[Path] các file tìm được
    """
    directory = Path(directory)
    if not directory.exists():
        return []

    pattern = "**/*" if recursive else "*"
    files = list(directory.glob(pattern))

    # Chỉ lấy file (không lấy folder)
    files = [f for f in files if f.is_file()]

    if extensions:
        exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
        files = [f for f in files if f.suffix.lower() in exts]

    if sort:
        files = sorted(files)

    return files


def list_subdirs(
    directory: Union[str, Path],
    sort: bool = True,
) -> List[Path]:
    """List tất cả subdirectory trong directory."""
    directory = Path(directory)
    if not directory.exists():
        return []
    subdirs = [d for d in directory.iterdir() if d.is_dir()]
    return sorted(subdirs) if sort else subdirs


def clean_dir(directory: Union[str, Path]) -> None:
    """Xóa toàn bộ nội dung trong thư mục (giữ folder)."""
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


def get_stem(path: Union[str, Path]) -> str:
    """Lấy tên file không có extension."""
    return Path(path).stem


def safe_copy(src: Union[str, Path], dst: Union[str, Path]) -> Path:
    """Copy file, tạo thư mục đích nếu chưa có."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy2(src, dst))


def count_files(
    directory: Union[str, Path],
    extensions: Optional[List[str]] = None,
) -> int:
    """Đếm số file trong thư mục."""
    return len(list_files(directory, extensions=extensions))