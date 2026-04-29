"""
utils/tensor_utils.py
=====================
Numpy ↔ PyTorch tensor conversion và normalization.
Chuẩn hóa convention:
  - numpy: (H, W, C) uint8 RGB [0, 255]
  - tensor: (C, H, W) float32 [0.0, 1.0]
KHÔNG chứa model logic.
"""

from typing import List, Optional, Union

import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore


# ============================================================
# IMAGE ↔ TENSOR
# ============================================================

def img_to_tensor(
    img: np.ndarray,
    normalize: bool = False,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> torch.Tensor:
    """
    Chuyển numpy image (H,W,C) uint8/float32 → tensor (C,H,W) float32 [0,1].

    Args:
        img:       numpy array (H,W,C) RGB, uint8 hoặc float32
        normalize: có normalize theo mean/std không
        mean:      mean per channel, vd [0.485, 0.456, 0.406]
        std:       std per channel,  vd [0.229, 0.224, 0.225]

    Returns:
        torch.Tensor shape (C, H, W) float32
    """
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0

    # (H, W, C) → (C, H, W)
    tensor = torch.from_numpy(img.transpose(2, 0, 1)).contiguous()

    if normalize and mean is not None and std is not None:
        mean_t = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)
        tensor = (tensor - mean_t) / std_t

    return tensor


def tensor_to_img(
    tensor: torch.Tensor,
    denormalize: bool = False,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
    clamp: bool = True,
) -> np.ndarray:
    """
    Chuyển tensor (C,H,W) float32 → numpy (H,W,C) uint8 RGB [0,255].

    Args:
        tensor:      torch.Tensor (C, H, W) hoặc (1, C, H, W)
        denormalize: có denormalize theo mean/std không
        mean:        mean per channel
        std:         std per channel
        clamp:       có clamp về [0,1] trước khi convert không

    Returns:
        numpy array (H, W, C) uint8 RGB
    """
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)

    tensor = tensor.detach().float().cpu()

    if denormalize and mean is not None and std is not None:
        mean_t = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)
        tensor = tensor * std_t + mean_t

    if clamp:
        tensor = tensor.clamp(0.0, 1.0)

    # (C, H, W) → (H, W, C)
    img = tensor.numpy().transpose(1, 2, 0)
    img = (img * 255.0).round().astype(np.uint8)
    return img


def batch_img_to_tensor(
    imgs: List[np.ndarray],
    normalize: bool = False,
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> torch.Tensor:
    """
    Chuyển list numpy images → batch tensor (B, C, H, W).

    Args:
        imgs: list numpy array (H,W,C)

    Returns:
        torch.Tensor (B, C, H, W)
    """
    tensors = [img_to_tensor(img, normalize, mean, std) for img in imgs]
    return torch.stack(tensors, dim=0)


# ============================================================
# TEMPORAL SEQUENCE
# ============================================================

def frames_to_sequence_tensor(
    frames: List[np.ndarray],
) -> torch.Tensor:
    """
    Chuyển list frames [t-2..t+2] → tensor (T, C, H, W).

    Args:
        frames: list T numpy arrays (H, W, C) uint8

    Returns:
        torch.Tensor (T, C, H, W) float32 [0, 1]
    """
    tensors = [img_to_tensor(f) for f in frames]
    return torch.stack(tensors, dim=0)  # (T, C, H, W)


# ============================================================
# NORMALIZE / DENORMALIZE
# ============================================================

def normalize(
    tensor: torch.Tensor,
    mean: List[float],
    std: List[float],
) -> torch.Tensor:
    """Normalize tensor (C,H,W) hoặc (B,C,H,W)."""
    mean_t = torch.tensor(mean, dtype=torch.float32)
    std_t = torch.tensor(std, dtype=torch.float32)

    if tensor.dim() == 4:
        mean_t = mean_t.view(1, -1, 1, 1)
        std_t = std_t.view(1, -1, 1, 1)
    elif tensor.dim() == 3:
        mean_t = mean_t.view(-1, 1, 1)
        std_t = std_t.view(-1, 1, 1)

    return (tensor - mean_t.to(tensor.device)) / std_t.to(tensor.device)


def denormalize(
    tensor: torch.Tensor,
    mean: List[float],
    std: List[float],
) -> torch.Tensor:
    """Denormalize tensor."""
    mean_t = torch.tensor(mean, dtype=torch.float32)
    std_t = torch.tensor(std, dtype=torch.float32)

    if tensor.dim() == 4:
        mean_t = mean_t.view(1, -1, 1, 1)
        std_t = std_t.view(1, -1, 1, 1)
    elif tensor.dim() == 3:
        mean_t = mean_t.view(-1, 1, 1)
        std_t = std_t.view(-1, 1, 1)

    return tensor * std_t.to(tensor.device) + mean_t.to(tensor.device)


# ============================================================
# SHAPE HELPERS
# ============================================================

def check_tensor_shape(
    tensor: torch.Tensor,
    expected_shape: tuple,
    name: str = "tensor",
) -> None:
    """Assert tensor shape — dùng trong unit tests."""
    if tensor.shape != torch.Size(expected_shape):
        raise AssertionError(
            f"{name} shape mismatch: "
            f"expected {expected_shape}, got {tuple(tensor.shape)}"
        )


def to_device(
    tensor: Union[torch.Tensor, dict, list],
    device: Union[str, torch.device],
) -> Union[torch.Tensor, dict, list]:
    """
    Move tensor/dict/list of tensors sang device.
    Tiện dùng trong training loop.
    """
    if isinstance(tensor, torch.Tensor):
        return tensor.to(device)
    elif isinstance(tensor, dict):
        return {k: to_device(v, device) for k, v in tensor.items()}
    elif isinstance(tensor, (list, tuple)):
        return type(tensor)(to_device(v, device) for v in tensor)
    return tensor