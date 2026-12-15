"""Training and evaluation loops."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import metrics
from .attacks import AttackModule
from .models import HidingNet, RevealingNet, embed


@dataclass
class Params:
    """Values tuned by PSO. The defaults are the base paper's loss weights."""

    alpha: float = 0.1
    lambda_hide: float = 1.0
    lambda_reveal: float = 0.75


def train_epoch(
    hider: HidingNet,
    revealer: RevealingNet,
    loader,
    optimizer: torch.optim.Optimizer,
    attack: AttackModule,
    params: Params,
    device: torch.device,
) -> float:
    hider.train()
    revealer.train()
    total = 0.0
    for covers in loader:
        covers = covers.to(device)
        secrets = covers.roll(1, 0)  # never pairs an image with itself
        container = embed(covers, hider(secrets), params.alpha)
        attacked, mask = attack(container, covers)
        revealed = revealer(attacked)

        # The secret only has to be recoverable where nothing was tampered with.
        intact = 1 - mask
        hide_loss = F.mse_loss(container, covers)
        reveal_loss = ((revealed - secrets) ** 2 * intact).sum() / (3 * intact.sum())
        loss = params.lambda_hide * hide_loss + params.lambda_reveal * reveal_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def evaluate(
    hider: HidingNet,
    revealer: RevealingNet,
    loader,
    attack: AttackModule,
    alpha: float,
    device: torch.device,
    threshold: float = 0.05,
) -> dict[str, float]:
    """Average every metric over the whole loader."""
    hider.eval()
    revealer.eval()
    totals: dict[str, float] = {}
    for covers in loader:
        covers = covers.to(device)
        secrets = covers.roll(1, 0)
        container = embed(covers, hider(secrets), alpha)
        attacked, mask = attack(container, covers)
        predicted = metrics.difference_map(revealer(attacked), secrets) > threshold
        clean = revealer(container)
        scores = {
            "container_psnr": metrics.psnr(container, covers),
            "container_ssim": metrics.ssim(container, covers),
            "secret_psnr": metrics.psnr(clean, secrets),
            "secret_ssim": metrics.ssim(clean, secrets),
            "iou": metrics.iou(predicted, mask),
            # What a detector that flags every pixel would score.
            "iou_flag_everything": metrics.iou(torch.ones_like(mask), mask),
        }
        for name, value in scores.items():
            totals[name] = totals.get(name, 0.0) + value
    return {name: value / len(loader) for name, value in totals.items()}
