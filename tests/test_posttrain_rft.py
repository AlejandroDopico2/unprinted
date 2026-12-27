"""Specification of posttrain/rft.py (TDD: these tests come first)."""

import pytest

from unprinted.card import Card
from unprinted.eval.validate import Violation
from unprinted.posttrain.reward import ScoredCard
from unprinted.posttrain.rft import select_rft_examples


def _scored(name: str, reward: float, *, accepted: bool = True, raw: str | None = None):
    card = Card(name=name, mana_cost="{R}", type_line="Instant", text="Draw a card.")
    reasons = [] if accepted else [Violation("structure.test", "hard", "bad")]
    return ScoredCard(
        card=card,
        raw=raw or f"<START> <COLORS> R <NAME> {name} <END>",
        accepted=accepted,
        reasons=reasons,
        quality=1.0,
        p_real=reward,
        reward=reward,
    )


def test_select_rft_filters_rejected_and_below_min_reward():
    items = [
        _scored("Good", 0.75, accepted=True),
        _scored("Borderline", 0.50, accepted=True),
        _scored("Low", 0.49, accepted=True),
        _scored("RejectedHigh", 0.95, accepted=False),
    ]
    selected = select_rft_examples(items, min_reward=0.50)
    assert [s.card.name for s in selected] == ["Good", "Borderline"]


def test_select_rft_deduplicates_by_raw_text():
    raw = "<START> <COLORS> R <NAME> Same <END>"
    items = [
        _scored("Same", 0.8, raw=raw),
        _scored("Same", 0.8, raw=raw),
        _scored("Other", 0.7),
    ]
    assert len(select_rft_examples(items, min_reward=0.5, deduplicate=True)) == 2
    assert len(select_rft_examples(items, min_reward=0.5, deduplicate=False)) == 3


def test_select_rft_top_fraction_keeps_highest_rewards():
    items = [
        _scored("C", 0.6),
        _scored("A", 0.9),
        _scored("D", 0.55),
        _scored("B", 0.8),
    ]
    selected = select_rft_examples(items, min_reward=0.5, top_fraction=0.5)
    assert [s.card.name for s in selected] == ["A", "B"]


def test_select_rft_top_fraction_on_empty_returns_empty():
    assert select_rft_examples([], min_reward=0.5, top_fraction=0.25) == []


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.1])
def test_select_rft_rejects_invalid_top_fraction(bad):
    with pytest.raises(ValueError):
        select_rft_examples([_scored("A", 0.8)], top_fraction=bad)
