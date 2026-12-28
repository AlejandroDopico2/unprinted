"""Tests for GRPO primitives: group advantages, Schulman KL, and clipped GRPO loss.

Skipped in CI when torch is not installed.
"""

import math

import pytest

torch = pytest.importorskip("torch")

from unprinted.posttrain.grpo import (  # noqa: E402
    group_advantages,
    grpo_loss,
    kl_penalty,
)


def test_group_advantages_zero_mean_unit_std_per_group():
    rewards = torch.tensor(
        [
            [0.0, 0.2, 0.4, 0.6],
            [0.1, 0.9, 0.5, 0.5],
        ]
    )
    adv = group_advantages(rewards)
    assert adv.shape == rewards.shape
    assert torch.allclose(adv.mean(dim=-1), torch.zeros(2), atol=1e-6)
    assert torch.allclose(adv.std(dim=-1, unbiased=False), torch.ones(2), atol=1e-5)
    # Ordering within each group is preserved.
    assert adv[0, 3] > adv[0, 2] > adv[0, 1] > adv[0, 0]
    assert adv[1, 1] > adv[1, 2] > adv[1, 0]
    assert adv[1, 2].item() == pytest.approx(0.0, abs=1e-6)


def test_group_advantages_constant_group_is_zero_not_nan():
    rewards = torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.0, 1.0, 0.0, 1.0]])
    adv = group_advantages(rewards)
    assert not torch.isnan(adv).any()
    assert torch.allclose(adv[0], torch.zeros(4), atol=1e-6)
    assert torch.allclose(adv[1], torch.tensor([-1.0, 1.0, -1.0, 1.0]), atol=1e-5)


def test_kl_penalty_zero_when_equal_and_non_negative_otherwise():
    logps = torch.tensor([[-1.0, -2.5, -0.3]])
    assert torch.allclose(kl_penalty(logps, logps), torch.zeros_like(logps), atol=1e-6)

    # Shifted up and shifted down must both produce strictly positive KL.
    pol = torch.tensor([[-1.0, -2.0, -0.5, -3.0]])
    ref = torch.tensor([[-1.5, -1.2, -0.5, -2.0]])
    kl = kl_penalty(pol, ref)
    assert (kl >= 0).all()
    assert kl[0, 2].item() == pytest.approx(0.0, abs=1e-6)
    assert kl[0, 0].item() > 0.0
    assert kl[0, 1].item() > 0.0
    # Exact Schulman value for diff = ref - pol = -0.5: exp(-0.5) - (-0.5) - 1.
    expected = math.exp(-0.5) - (-0.5) - 1.0
    assert kl[0, 0].item() == pytest.approx(expected, abs=1e-5)


def test_grpo_loss_on_policy_first_step_has_zero_kl_and_zero_clip():
    pol = torch.tensor([[-1.0, -2.0, -1.5], [-0.5, -1.0, -2.0]], requires_grad=True)
    old = pol.detach().clone()
    ref = pol.detach().clone()
    adv = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[True, True, False], [True, True, True]])

    loss, mean_kl, clip_frac = grpo_loss(
        pol, old, ref, adv, mask, clip_eps=0.2, beta=0.04
    )

    # On the first PPO epoch (pol == old == ref): ratio == 1, kl == 0, clip == 0.
    # Valid tokens: 2 tokens with A=+1.0, 3 tokens with A=-1.0 -> mean(A) = (2 - 3)/5 = -0.2.
    # Loss = -mean(A) = +0.2.
    assert loss.item() == pytest.approx(0.2, abs=1e-5)
    assert mean_kl.item() == pytest.approx(0.0, abs=1e-6)
    assert clip_frac.item() == pytest.approx(0.0, abs=1e-6)

    # Gradient pushes positive-advantage tokens UP (negative grad on loss) and negative DOWN.
    loss.backward()
    assert pol.grad is not None
    assert (pol.grad[0, :2] < 0).all()
    assert pol.grad[0, 2].item() == pytest.approx(0.0, abs=1e-7)  # masked out
    assert (pol.grad[1, :] > 0).all()


def test_grpo_loss_clips_large_ratio_and_reports_clip_fraction():
    # Token 0 has ratio = exp(0.5) ~= 1.649 > 1.2 (clipped for A > 0).
    # Token 1 has ratio = 1.0 (not clipped).
    # Token 2 is masked out (even though ratio is huge, it must not count).
    old = torch.tensor([[-2.0, -2.0, -2.0]])
    pol = torch.tensor([[-1.5, -2.0, -0.1]], requires_grad=True)
    ref = old.clone()
    adv = torch.tensor([2.0])
    mask = torch.tensor([[True, True, False]])

    loss, mean_kl, clip_frac = grpo_loss(
        pol, old, ref, adv, mask, clip_eps=0.2, beta=0.0
    )

    # Surrogate for token 0 is clipped at 1.2 * 2.0 = 2.4; token 1 is 1.0 * 2.0 = 2.0.
    # Masked mean = -(2.4 + 2.0) / 2 = -2.2.
    assert loss.item() == pytest.approx(-2.2, abs=1e-5)
    assert clip_frac.item() == pytest.approx(0.5, abs=1e-6)
    assert mean_kl.item() > 0.0

    # Because token 0 is clipped (surr2 < surr1 with beta=0), its grad w.r.t. pol is 0!
    loss.backward()
    assert pol.grad is not None
    assert pol.grad[0, 0].item() == pytest.approx(0.0, abs=1e-6)
    assert pol.grad[0, 1].item() < 0.0
    assert pol.grad[0, 2].item() == pytest.approx(0.0, abs=1e-7)
