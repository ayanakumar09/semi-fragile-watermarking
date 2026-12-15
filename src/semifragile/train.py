"""Train the full pipeline: warm-up, channel selection, PSO, fine-tuning, test.

Example: python -m semifragile.train --data data/openimages --output outputs/run1
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .attacks import AttackModule
from .data import make_loaders
from .engine import Params, evaluate, train_epoch
from .models import HidingNet, RevealingNet
from .pso import maximise
from .selection import channel_importance, select_channels

BOUNDS = [(0.02, 0.3), (0.5, 2.0), (0.5, 2.0)]  # alpha, lambda_hide, lambda_reveal
PSNR_TARGET = 50.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", required=True, help="folder of images, searched recursively")
    p.add_argument("--output", default="outputs/run")
    p.add_argument("--image-size", type=int, default=256, help="must be a multiple of 8")
    p.add_argument("--max-images", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--finetune-epochs", type=int, default=10)
    p.add_argument("--keep-channels", type=float, default=0.5)
    p.add_argument("--threshold", type=float, default=0.05)
    p.add_argument("--particles", type=int, default=6)
    p.add_argument("--pso-iterations", type=int, default=5)
    p.add_argument("--no-selection", action="store_true", help="keep every channel")
    p.add_argument("--no-pso", action="store_true", help="keep the default parameters")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.image_size % 8:
        p.error("--image-size must be a multiple of 8")
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, test = make_loaders(
        args.data, args.image_size, args.batch_size, args.workers, args.max_images, args.seed
    )
    hider = HidingNet(args.base_channels).to(device)
    revealer = RevealingNet(args.base_channels).to(device)
    attack = AttackModule()
    params = Params()

    def optimizer(h, r):
        return torch.optim.Adam([*h.parameters(), *r.parameters()], lr=args.lr)

    def score(h, r, loader, alpha):
        return evaluate(h, r, loader, attack, alpha, device, args.threshold)

    def run(h, r, p, epochs, label):
        opt = optimizer(h, r)
        for epoch in range(epochs):
            loss = train_epoch(h, r, train, opt, attack, p, device)
            result = score(h, r, val, p.alpha)
            line = "  ".join(f"{k}={v:.3f}" for k, v in result.items())
            print(f"[{label} {epoch + 1}/{epochs}] loss={loss:.4f}  {line}", flush=True)

    run(hider, revealer, params, args.warmup_epochs, "warm-up")

    if not args.no_selection:
        importance = channel_importance(hider, revealer, val, attack, params.alpha, device)
        select_channels(revealer, importance, args.keep_channels)
        print(f"Kept {int(revealer.channel_mask.sum())} of {len(importance)} channels")

    if not args.no_pso:

        def objective(x: np.ndarray) -> float:
            # Same starting weights and random edits for every particle.
            set_seed(args.seed)
            p = Params(*map(float, x))
            h, r = copy.deepcopy(hider), copy.deepcopy(revealer)
            train_epoch(h, r, train, optimizer(h, r), attack, p, device)
            result = score(h, r, val, p.alpha)
            # PSNR is in dB and IoU is in [0, 1]. Without rescaling, PSNR
            # would decide the search on its own.
            quality = min(result["container_psnr"] / PSNR_TARGET, 1.0)
            return 0.5 * quality + 0.5 * result["iou"]

        best, best_score, _ = maximise(
            objective, BOUNDS, args.particles, args.pso_iterations, seed=args.seed
        )
        params = Params(*map(float, best))
        print(f"PSO: {params}, objective={best_score:.4f}")

    run(hider, revealer, params, args.finetune_epochs, "fine-tune")

    set_seed(args.seed)
    results = score(hider, revealer, test, params.alpha)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"hider": hider.state_dict(), "revealer": revealer.state_dict(), "params": asdict(params)},
        output / "model.pt",
    )
    report = {"test": results, "params": asdict(params), "config": vars(args)}
    (output / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
