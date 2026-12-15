"""Image quality and localisation metrics.

Imperceptibility compares container with cover. Recovery compares the revealed
secret with the original secret. The two use the same formulas but answer
different questions, so they are always reported separately.
"""

from __future__ import annotations

import torch
from skimage.metrics import structural_similarity


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean PSNR over a batch, in dB, for images in [0, 1]."""
    mse = ((a - b) ** 2).flatten(1).mean(dim=1).clamp_min(1e-10)
    return (-10.0 * torch.log10(mse)).mean().item()


def ssim(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean SSIM over a batch."""
    a_np = a.detach().permute(0, 2, 3, 1).cpu().numpy()
    b_np = b.detach().permute(0, 2, 3, 1).cpu().numpy()
    scores = [
        structural_similarity(x, y, channel_axis=2, data_range=1.0) for x, y in zip(a_np, b_np)
    ]
    return float(sum(scores) / len(scores))


def difference_map(revealed: torch.Tensor, secret: torch.Tensor) -> torch.Tensor:
    return (revealed - secret).abs().mean(dim=1, keepdim=True)


def iou(predicted: torch.Tensor, target: torch.Tensor) -> float:
    """Mean per-image intersection over union for binary masks."""
    predicted, target = predicted.flatten(1) > 0.5, target.flatten(1) > 0.5
    intersection = (predicted & target).sum(dim=1).float()
    union = (predicted | target).sum(dim=1).float()
    return torch.where(union > 0, intersection / union.clamp_min(1), 1.0).mean().item()
