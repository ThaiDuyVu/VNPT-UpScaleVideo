"""
utils/logger.py
===============
Logger chuẩn dùng chung toàn project.
Ghi ra cả console lẫn file log.
KHÔNG chứa business logic.
"""

import logging
import sys
from pathlib import Path
from typing import Optional


# Cache để tránh tạo duplicate handler
_loggers = {}


def get_logger(
    name: str = "videosr",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Tạo hoặc lấy logger theo name.

    Args:
        name:     tên logger (thường là module name)
        log_file: path file log, None = chỉ log ra console
        level:    logging level (default INFO)

    Returns:
        logging.Logger
    """
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Tránh propagate lên root logger
    logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    _loggers[name] = logger
    return logger