"""Simulated edits: benign ones the watermark should survive, and malicious
ones it should break under."""

from __future__ import annotations

import random

import cv2
import numpy as np
import torch

MALICIOUS = ("patch", "copy_move", "splice", "inpaint")
BENIGN = ("none", "blur", "jpeg", "color")


def _to_uint8(image: torch.Tensor) -> np.ndarray:
    array = image.detach().permute(1, 2, 0).cpu().numpy()
    return (array * 255.0).round().clip(0, 255).astype(np.uint8)


def _to_tensor(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array.astype(np.float32) / 255.0).permute(2, 0, 1)


def blur(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (5, 5), 0)


def jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def color_shift(image: np.ndarray, hue: int, saturation: float) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + hue) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def apply_benign(image: np.ndarray, kind: str, jpeg_quality: tuple[int, int]) -> np.ndarray:
    if kind == "none":
        return image
    if kind == "blur":
        return blur(image)
    if kind == "jpeg":
        return jpeg(image, random.randint(*jpeg_quality))
    if kind == "color":
        return color_shift(image, random.randint(-10, 10), random.uniform(0.8, 1.2))
    raise ValueError(f"Unknown benign edit: {kind}")


def _random_box(height: int, width: int) -> tuple[int, int, int, int]:
    h = random.randint(height // 8, height // 4)
    w = random.randint(width // 8, width // 4)
    return random.randint(0, height - h), random.randint(0, width - w), h, w


def apply_malicious(
    image: np.ndarray, kind: str, donor: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Tamper with one random box. Returns the image and its ground-truth mask."""
    height, width = image.shape[:2]
    y, x, h, w = _random_box(height, width)
    out = image.copy()
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y : y + h, x : x + w] = 1

    if kind == "patch":
        out[y : y + h, x : x + w] = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    elif kind == "copy_move":
        sy, sx = y, x
        while (sy, sx) == (y, x):
            sy, sx = random.randint(0, height - h), random.randint(0, width - w)
        out[y : y + h, x : x + w] = image[sy : sy + h, sx : sx + w]
    elif kind == "splice":
        out[y : y + h, x : x + w] = donor[y : y + h, x : x + w]
    elif kind == "inpaint":
        out = cv2.inpaint(out, mask * 255, 3, cv2.INPAINT_TELEA)
    else:
        raise ValueError(f"Unknown malicious edit: {kind}")
    return out, mask


class AttackModule:
    """Applies one malicious edit, then one benign edit, to each image.

    The edits run in OpenCV and are not differentiable. Gradients are passed
    through untouched pixels with a straight-through estimator, so the reveal
    loss can still train the hiding network. Tampered pixels pass no gradient.
    """

    def __init__(
        self,
        malicious: tuple[str, ...] = MALICIOUS,
        benign: tuple[str, ...] = BENIGN,
        jpeg_quality: tuple[int, int] = (10, 30),
    ):
        self.malicious = malicious
        self.benign = benign
        self.jpeg_quality = jpeg_quality

    def __call__(
        self, container: torch.Tensor, covers: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return attacked images and masks (1 = tampered).

        ``covers`` supplies the unmarked donor images used for splicing.
        """
        images, masks = [], []
        for i in range(len(container)):
            image = _to_uint8(container[i])
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            if self.malicious:
                donor = _to_uint8(covers[(i + 1) % len(covers)])
                image, mask = apply_malicious(image, random.choice(self.malicious), donor)
            if self.benign:
                image = apply_benign(image, random.choice(self.benign), self.jpeg_quality)
            images.append(_to_tensor(image))
            masks.append(torch.from_numpy(mask.astype(np.float32))[None])

        attacked = torch.stack(images).to(container.device)
        mask = torch.stack(masks).to(container.device)
        passthrough = container * (1 - mask)
        return attacked + passthrough - passthrough.detach(), mask
