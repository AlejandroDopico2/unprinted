"""Specification of posttrain/reward.py (TDD: these tests come first)."""

import pytest

from unprinted.card import Card
from unprinted.eval.colorpie import learn_pie
from unprinted.eval.novelty import NoveltyIndex
from unprinted.posttrain.reward import compute_reward, score_batch

TRAIN = [
    Card(
        "Lightning Bolt",
        "{R}",
        "Instant",
        text="~ deals 3 damage to any target.",
        rarity="common",
    ),
    Card("Grizzly Bears", "{1}{G}", "Creature — Bear", pt="2/2", rarity="common"),
    Card("Divination", "{2}{U}", "Sorcery", text="Draw two cards.", rarity="common"),
]
INDEX = NoveltyIndex(TRAIN)
PIE = learn_pie(TRAIN, min_count=1)


# --- compute_reward ---


def test_compute_reward_accepted_is_product():
    assert compute_reward(True, 0.8, 0.5) == pytest.approx(0.4)
    assert compute_reward(True, 1.0, 0.75) == pytest.approx(0.75)


def test_compute_reward_rejected_defaults_to_zero():
    assert compute_reward(False, 1.0, 0.99, n_reasons=2) == pytest.approx(0.0)


def test_compute_reward_rejected_with_penalty():
    assert compute_reward(
        False, 1.0, 0.9, n_reasons=3, rejection_penalty=0.25
    ) == pytest.approx(-0.75)


# --- score_batch ---


def test_score_batch_empty_does_not_call_discriminator():
    called = False

    def disc(cards):
        nonlocal called
        called = True
        return []

    assert score_batch([], index=INDEX, pie=PIE, discriminator=disc) == []
    assert not called


def test_score_batch_calls_discriminator_once_and_scores_cards():
    raw_valid = (
        "<START> <COLORS> R <NAME> Cinder Spark <COST> {1}{R} <TYPE> Sorcery "
        "<TEXT> Scry 2, then exile the top card of your library. <RARITY> common <END>"
    )
    raw_copied_name = (
        "<START> <COLORS> R <NAME> Lightning Bolt <COST> {1}{R} <TYPE> Sorcery "
        "<TEXT> Scry 2. <RARITY> common <END>"
    )
    raw_malformed = (
        "<START> <COLORS> G <NAME> Broken Elf <COST> {G} <TYPE> Creature — Elf "
        "<TEXT> Flying. <RARITY> common <END>"
    )

    calls = 0

    def disc(cards):
        nonlocal calls
        calls += 1
        assert [c.name for c in cards] == [
            "Cinder Spark",
            "Lightning Bolt",
            "Broken Elf",
        ]
        return [0.8, 0.9, 0.7]

    results = score_batch(
        [raw_valid, raw_copied_name, raw_malformed],
        index=INDEX,
        pie=PIE,
        discriminator=disc,
        rejection_penalty=0.2,
    )

    assert calls == 1
    assert len(results) == 3

    valid, copied, malformed = results
    assert valid.accepted
    assert valid.raw == raw_valid
    assert valid.p_real == pytest.approx(0.8)
    assert valid.reward == pytest.approx(valid.quality * 0.8)

    assert not copied.accepted
    assert any(r.rule == "novelty.name_copy" for r in copied.reasons)
    assert copied.reward == pytest.approx(-0.2 * len(copied.reasons))

    assert not malformed.accepted
    assert any(r.rule == "structure.creature_without_pt" for r in malformed.reasons)
    assert malformed.reward == pytest.approx(-0.2 * len(malformed.reasons))
