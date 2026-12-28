"""Specification of posttrain/dpo.py (TDD: these tests come first).

Uses a tiny GPT-2 with random weights: no download or GPU needed.
Skipped in CI when torch is not installed.
"""

import math

import pytest

torch = pytest.importorskip("torch")

from unprinted.card import Card  # noqa: E402
from unprinted.eval.validate import Violation  # noqa: E402
from unprinted.posttrain.dpo import (  # noqa: E402
    build_preference_pairs,
    dpo_loss,
    sequence_log_probs,
)
from unprinted.posttrain.reward import ScoredCard  # noqa: E402


def _scored(name: str, reward: float, *, accepted: bool = True, raw: str | None = None):
    card = Card(name=name, mana_cost="{W}{U}", type_line="Instant", text="Draw a card.")
    reasons = [] if accepted else [Violation("structure.test", "hard", "bad")]
    return ScoredCard(
        card=card,
        raw=raw or f"<START> <COLORS> WU <NAME> {name} <END>",
        accepted=accepted,
        reasons=reasons,
        quality=1.0 if accepted else 0.0,
        p_real=reward,
        reward=reward,
    )


# --- build_preference_pairs ---


def test_build_preference_pairs_picks_best_and_worst_per_group():
    prompt = "<START> <COLORS> WU <NAME>"
    group = [
        _scored("Mid", 0.50),
        _scored("Best", 0.85),
        _scored("Worst", 0.10, accepted=False),
    ]
    pairs = build_preference_pairs([(prompt, group)], min_margin=0.25)
    assert len(pairs) == 1
    p = pairs[0]
    assert p.prompt == prompt
    assert "Best" in p.chosen
    assert "Worst" in p.rejected
    assert p.chosen_reward == pytest.approx(0.85)
    assert p.rejected_reward == pytest.approx(0.10)


def test_build_preference_pairs_skips_small_margin_unaccepted_or_duplicates():
    prompt = "<START> <COLORS> R <NAME>"
    small_margin = [_scored("A", 0.60), _scored("B", 0.45)]
    unaccepted_best = [
        _scored("A", 0.80, accepted=False),
        _scored("B", 0.10, accepted=False),
    ]
    same_raw = [
        _scored("Same", 0.9, raw="<START> <COLORS> R <NAME> Same <END>"),
        _scored("Same", 0.1, raw="<START> <COLORS> R <NAME> Same <END>"),
    ]
    singleton = [_scored("Only", 0.9)]

    pairs = build_preference_pairs(
        [
            (prompt, small_margin),
            (prompt, unaccepted_best),
            (prompt, same_raw),
            (prompt, singleton),
        ],
        min_margin=0.25,
    )
    assert pairs == []

    # Allowing unaccepted chosen still lets unaccepted_best through.
    relaxed = build_preference_pairs(
        [(prompt, unaccepted_best)],
        min_margin=0.25,
        require_accepted_chosen=False,
    )
    assert len(relaxed) == 1


# --- sequence_log_probs ---


@pytest.fixture(scope="module")
def tiny_gpt2():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(vocab_size=32, n_positions=32, n_embd=16, n_layer=1, n_head=2)
    return GPT2LMHeadModel(config).eval()


def test_sequence_log_probs_masks_prompt_and_padding_and_keeps_grad(tiny_gpt2):
    # Sequence 0: prompt len 2 ([1, 2]), response len 3 ([3, 4, 5]), pad len 2 ([0, 0])
    # Sequence 1: prompt len 3 ([1, 2, 6]), response len 4 ([7, 8, 9, 10]), no pad
    input_ids = torch.tensor(
        [
            [1, 2, 3, 4, 5, 0, 0],
            [1, 2, 6, 7, 8, 9, 10],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    prompt_lens = [2, 3]

    logps = sequence_log_probs(tiny_gpt2, input_ids, attention_mask, prompt_lens)
    assert logps.shape == (2,)
    assert logps.requires_grad

    # Independent reference calculation on unpadded individual sequences.
    with torch.no_grad():
        logits0 = tiny_gpt2(input_ids=input_ids[:1, :5]).logits
        lp0 = torch.log_softmax(logits0[:, :-1], dim=-1)
        expected0 = sum(lp0[0, t - 1, input_ids[0, t]].item() for t in range(2, 5))

        logits1 = tiny_gpt2(input_ids=input_ids[1:]).logits
        lp1 = torch.log_softmax(logits1[:, :-1], dim=-1)
        expected1 = sum(lp1[0, t - 1, input_ids[1, t]].item() for t in range(3, 7))

    assert logps[0].item() == pytest.approx(expected0, abs=1e-4)
    assert logps[1].item() == pytest.approx(expected1, abs=1e-4)


# --- dpo_loss ---


def test_dpo_loss_at_initialization_equals_log_2():
    # When policy == reference, delta == 0 -> loss = -log(sigmoid(0)) = log(2).
    ref_c = torch.tensor([-10.0, -20.0])
    ref_r = torch.tensor([-12.0, -18.0])
    pol_c = ref_c.clone().requires_grad_(True)
    pol_r = ref_r.clone().requires_grad_(True)

    loss, margin, acc = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)
    assert loss.item() == pytest.approx(math.log(2), abs=1e-5)
    assert margin.item() == pytest.approx(0.0, abs=1e-5)
    assert acc.item() == pytest.approx(0.0)

    # Gradients must push chosen UP (negative grad on pol_c) and rejected DOWN (positive grad on pol_r).
    loss.backward()
    assert (pol_c.grad < 0).all()
    assert (pol_r.grad > 0).all()


def test_dpo_loss_decreases_when_policy_prefers_chosen():
    ref_c = torch.tensor([-10.0, -10.0])
    ref_r = torch.tensor([-10.0, -10.0])
    # Policy prefers chosen over rejected on example 0, opposite on example 1.
    pol_c = torch.tensor([-8.0, -12.0], requires_grad=True)
    pol_r = torch.tensor([-12.0, -9.0], requires_grad=True)

    loss_mixed, margin_mixed, acc_mixed = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)
    assert acc_mixed.item() == pytest.approx(0.5)
    # deltas: [+4, -3] -> beta * deltas = [+0.4, -0.3] -> mean = +0.05
    assert margin_mixed.item() == pytest.approx(0.05, abs=1e-5)

    # Strong preference for chosen on both -> much lower loss and 100% accuracy.
    pol_c_good = torch.tensor([-5.0, -5.0])
    pol_r_good = torch.tensor([-15.0, -15.0])
    loss_good, margin_good, acc_good = dpo_loss(
        pol_c_good, pol_r_good, ref_c, ref_r, beta=0.1
    )
    assert loss_good.item() < loss_mixed.item()
    assert margin_good.item() == pytest.approx(1.0, abs=1e-5)
    assert acc_good.item() == pytest.approx(1.0)
