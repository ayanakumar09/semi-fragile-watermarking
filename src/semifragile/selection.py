"""Channel selection for the revealing network."""

from __future__ import annotations

import torch

from .attacks import AttackModule
from .models import HidingNet, RevealingNet, embed


@torch.no_grad()
def channel_importance(
    hider: HidingNet,
    revealer: RevealingNet,
    loader,
    attack: AttackModule,
    alpha: float,
    device: torch.device,
    max_batches: int = 10,
) -> torch.Tensor:
    """I_c = E[|F_clean - F_tampered|], averaged over images and positions."""
    hider.eval()
    revealer.eval()
    total, batches = 0.0, 0
    for covers in loader:
        covers = covers.to(device)
        container = embed(covers, hider(covers.roll(1, 0)), alpha)
        attacked, _ = attack(container, covers)
        change = (revealer.features(container) - revealer.features(attacked)).abs()
        total = total + change.mean(dim=(0, 2, 3))
        batches += 1
        if batches == max_batches:
            break
    if batches == 0:
        raise ValueError("The loader returned no batches")
    return total / batches


def select_channels(revealer: RevealingNet, importance: torch.Tensor, keep: float = 0.5) -> None:
    """Keep the top ``keep`` share of channels and switch the rest off."""
    count = max(1, round(len(importance) * keep))
    mask = torch.zeros_like(importance)
    mask[importance.topk(count).indices] = 1.0
    revealer.channel_mask.copy_(mask.view(1, -1, 1, 1))
