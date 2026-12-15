"""Hiding and revealing networks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        conv_block(in_channels, out_channels),
        conv_block(out_channels, out_channels),
    )


class HidingNet(nn.Module):
    """Three-level U-Net that maps a secret image to a residual in [-1, 1]."""

    def __init__(self, base: int = 64):
        super().__init__()
        self.pool = nn.AvgPool2d(2)
        self.enc1 = double_conv(3, base)
        self.enc2 = double_conv(base, base * 2)
        self.enc3 = double_conv(base * 2, base * 4)
        self.bottleneck = double_conv(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, 2)
        self.dec3 = double_conv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, 2)
        self.dec2 = double_conv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, 2)
        self.dec1 = double_conv(base * 2, base)
        self.out = nn.Sequential(nn.Conv2d(base, 3, 1), nn.Tanh())

    def forward(self, secret: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(secret)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        x = self.bottleneck(self.pool(e3))
        x = self.dec3(torch.cat([self.up3(x), e3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), e2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), e1], dim=1))
        return self.out(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = double_conv(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.net(x))


class RevealingNet(nn.Module):
    """Residual CNN that recovers the secret from a container image.

    ``channel_mask`` switches individual feature channels off. It starts as all
    ones and is set by :func:`semifragile.selection.select_channels`.
    """

    def __init__(self, base: int = 64, n_residual: int = 5):
        super().__init__()
        self.down1 = conv_block(3, base)
        self.down2 = conv_block(base, base * 2)
        self.residual = nn.Sequential(*[ResidualBlock(base * 2) for _ in range(n_residual)])
        self.up = nn.ConvTranspose2d(base * 2, base, 2, 2)
        # No BatchNorm or ReLU before the sigmoid: a ReLU would limit the
        # output to [0.5, 1] and make dark pixels impossible to recover.
        self.out = nn.Sequential(nn.Conv2d(base, 3, 3, padding=1), nn.Sigmoid())
        self.register_buffer("channel_mask", torch.ones(1, base * 2, 1, 1))

    def features(self, image: torch.Tensor) -> torch.Tensor:
        return self.residual(self.down2(F.avg_pool2d(self.down1(image), 2)))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.out(self.up(self.features(image) * self.channel_mask))


def embed(cover: torch.Tensor, residual: torch.Tensor, alpha: float) -> torch.Tensor:
    """Container = clamp(cover + alpha * residual, 0, 1)."""
    return torch.clamp(cover + alpha * residual, 0.0, 1.0)
