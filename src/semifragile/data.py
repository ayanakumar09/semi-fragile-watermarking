"""Image loading."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

EXTENSIONS = {".jpg", ".jpeg", ".png"}


class ImageFolder(Dataset):
    """All images under a folder, resized to a square RGB tensor in [0, 1]."""

    def __init__(self, paths: list[Path], image_size: int = 256):
        self.paths = paths
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        image = cv2.imread(str(self.paths[index]), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {self.paths[index]}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        size = (self.image_size, self.image_size)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)


def make_loaders(
    root: str,
    image_size: int = 256,
    batch_size: int = 4,
    workers: int = 2,
    max_images: int | None = None,
    seed: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Shuffle once with ``seed``, then split 80/10/10 into train, val and test."""
    paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in EXTENSIONS)
    order = np.random.default_rng(seed).permutation(len(paths))[:max_images]
    paths = [paths[i] for i in order]
    held_out = len(paths) // 10
    if held_out < 2 or batch_size < 2:
        raise ValueError("Need at least 20 images and a batch size of 2 or more")

    splits = paths[2 * held_out :], paths[:held_out], paths[held_out : 2 * held_out]
    loaders = []
    for i, split in enumerate(splits):
        loaders.append(
            DataLoader(
                ImageFolder(split, image_size),
                batch_size=min(batch_size, len(split)),
                shuffle=i == 0,
                drop_last=True,
                num_workers=workers,
            )
        )
    return tuple(loaders)
