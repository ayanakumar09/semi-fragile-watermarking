import random

import numpy as np
import pytest
import torch

from semifragile import metrics
from semifragile.attacks import BENIGN, MALICIOUS, AttackModule
from semifragile.models import HidingNet, RevealingNet, embed
from semifragile.pso import maximise
from semifragile.selection import channel_importance, select_channels


@pytest.fixture(autouse=True)
def seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture
def images():
    return torch.rand(3, 3, 64, 64)


def test_networks_keep_image_shape_and_range(images):
    residual = HidingNet(8)(images)
    revealed = RevealingNet(8)(images)
    assert residual.shape == revealed.shape == images.shape
    assert residual.abs().max() <= 1
    assert 0 <= revealed.min() and revealed.max() <= 1


def test_embed_stays_in_range(images):
    container = embed(images, torch.ones_like(images), 0.5)
    assert 0 <= container.min() and container.max() <= 1


@pytest.mark.parametrize("kind", MALICIOUS)
def test_malicious_edits_only_change_the_masked_area(images, kind):
    attacked, mask = AttackModule((kind,), ("none",))(images, images)
    change = (attacked - images).abs().amax(dim=1, keepdim=True)
    assert mask.flatten(1).sum(dim=1).min() > 0
    assert (change * (1 - mask)).max() < 1 / 255  # rounding to 8 bits only
    assert (change * mask).max() > 0.05


@pytest.mark.parametrize("kind", BENIGN)
def test_benign_edits_have_an_empty_mask(images, kind):
    attacked, mask = AttackModule((), (kind,))(images, images)
    assert attacked.shape == images.shape
    assert mask.sum() == 0


def test_gradient_flows_through_intact_pixels_only(images):
    container = images.clone().requires_grad_()
    attacked, mask = AttackModule()(container, images)
    attacked.sum().backward()
    assert torch.equal(container.grad, (1 - mask).expand_as(images))


def test_reveal_loss_reaches_the_hiding_network(images):
    hider, revealer = HidingNet(8), RevealingNet(8)
    container = embed(images, hider(images.roll(1, 0)), 0.1)
    attacked, _ = AttackModule()(container, images)
    revealer(attacked).mean().backward()
    assert hider.enc1[0][0].weight.grad.abs().sum() > 0


def test_channel_selection_keeps_the_most_important_half(images):
    hider, revealer = HidingNet(8), RevealingNet(8)
    scores = channel_importance(
        hider, revealer, [images], AttackModule(), 0.1, torch.device("cpu")
    )
    select_channels(revealer, scores, 0.5)
    kept = revealer.channel_mask.flatten().bool()
    assert kept.sum() == len(scores) // 2
    assert scores[kept].min() >= scores[~kept].max()


def test_metrics_on_known_values():
    a = torch.zeros(1, 3, 16, 16)
    assert metrics.psnr(a, a + 0.1) == pytest.approx(20.0, abs=1e-3)
    assert metrics.ssim(a, a) == pytest.approx(1.0)
    predicted, target = torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2)
    predicted[..., 0, :] = 1
    target[..., :, 0] = 1
    assert metrics.iou(predicted, target) == pytest.approx(1 / 3)


def test_pso_finds_a_known_maximum():
    best, _, history = maximise(
        lambda x: -((x - np.array([0.3, 1.2])) ** 2).sum(),
        [(0, 1), (0, 2)],
        particles=12,
        iterations=40,
    )
    assert best == pytest.approx([0.3, 1.2], abs=0.02)
    assert history == sorted(history)
