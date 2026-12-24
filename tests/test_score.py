"""Specification of eval/score.py (TDD: these tests come first)."""

import pytest

from unprinted.card import Card
from unprinted.eval.novelty import NoveltyIndex
from unprinted.eval.score import (
    SIMPLE_SCORE,
    Candidate,
    best_of,
    coherence_score,
    coverage,
    is_simple,
    judge,
    novelty_score,
    quality,
    reject_reasons,
)
from unprinted.eval.validate import Violation

BOLT = Card(
    "Lightning Bolt",
    "{R}",
    "Instant",
    text="Lightning Bolt deals 3 damage to any target.",
)
VISIONARY = Card(
    "Elvish Visionary",
    "{1}{G}",
    "Creature — Elf Shaman",
    pt="1/1",
    text="When this creature enters, draw a card.",
)
ANGEL = Card(
    "Serra Angel", "{3}{W}{W}", "Creature — Angel", pt="4/4", text="Flying, vigilance"
)
PRIEST = Card(
    "Tired Priest",
    "{W}",
    "Creature — Human Cleric",
    pt="1/1",
    text="When this creature dies, you gain 3 life.",
)
TRAIN = [BOLT, VISIONARY, ANGEL, PRIEST]

# Handmade table, so that these tests do not depend on learn_pie.
PIE = {
    "counter_spell": {"W": 0.04, "U": 0.90, "B": 0.02, "R": 0.02, "G": 0.02},
    "draw_cards": {"W": 0.04, "U": 0.50, "B": 0.26, "R": 0.03, "G": 0.17},
}


@pytest.fixture(scope="module")
def index():
    return NoveltyIndex(TRAIN)


def creature(text: str, name: str = "New Card", cost: str = "{2}{G}") -> Card:
    return Card(name, cost, "Creature — Elf", pt="2/2", text=text)


# Known phrases from two different cards: what we are looking for.
MIX = creature(
    "When this creature enters, draw a card. When this creature dies, scry 2."
)
GIBBERISH = creature("Card a enters draw creature this when dies life gain.")


def rules(reasons: list[Violation]) -> list[str]:
    return [r.rule for r in reasons]


# --- Coverage -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", True),
        ("Flying, vigilance", True),
        ("Flying (It can't be blocked except by creatures with flying.)", True),
        ("Flying, first strike, haste", True),  # 4 words
        ("Flying, first strike, haste, trample", False),  # 5 words
        ("When this creature enters, draw a card.", False),
    ],
)
def test_is_simple(text, expected):
    assert is_simple(creature(text)) is expected


def test_coverage_all_known(index):
    assert coverage(creature("When this creature enters, draw a card."), index) == 1.0
    # The name of the card is "~", as in the train cards.
    assert coverage(creature("New Card deals 3 damage to any target."), index) == 1.0


def test_coverage_none_known(index):
    assert coverage(GIBBERISH, index) == 0.0
    assert coverage(creature(""), index) == 0.0


def test_coverage_partial(index):
    # "when this creature" and "this creature enters" are known; "creature enters scry"
    # and "enters scry 2" are not.
    card = creature("When this creature enters, scry 2.")
    assert coverage(card, index) == pytest.approx(2 / 4)


def test_coverage_uses_the_shingle_size_of_the_index():
    # With pairs of words, only "enters scry" and "scry 2" are unknown.
    card = creature("When this creature enters, scry 2.")
    assert coverage(card, NoveltyIndex(TRAIN, n=2)) == pytest.approx(3 / 5)


def test_coverage_looks_at_all_the_cards_together(index):
    # Half of each card: neither is that similar, but all but the joint is known.
    card = creature("When this creature dies, draw a card.")
    _, similarity = index.nearest(card)
    assert coverage(card, index) > similarity


# --- Scores -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cov", "expected"), [(0.0, 0.0), (0.35, 0.5), (0.7, 1.0), (0.9, 1.0), (1.0, 1.0)]
)
def test_coherence_score(cov, expected):
    assert coherence_score(cov) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("similarity", "expected"),
    [(0.0, 1.0), (0.3, 1.0), (0.5, 1.0), (0.65, 0.5), (0.8, 0.0), (1.0, 0.0)],
)
def test_novelty_score(similarity, expected):
    assert novelty_score(similarity) == pytest.approx(expected)


def test_quality_of_simple_cards_is_fixed(index):
    assert quality(creature(""), index) == SIMPLE_SCORE
    assert quality(creature("Flying, vigilance"), index) == SIMPLE_SCORE


def test_quality_needs_both_coherence_and_novelty(index):
    assert quality(GIBBERISH, index) == 0.0  # novel but incoherent
    copy = creature("When this creature enters, draw a card.")
    assert quality(copy, index) == 0.0  # coherent but not novel
    assert quality(MIX, index) > SIMPLE_SCORE


def test_quality_multiplies(index):
    # Coverage 2/4 and similarity 2/7 (2 shared shingles; 4 + 5 - 2 in total).
    card = creature("When this creature enters, scry 2.")
    assert quality(card, index) == pytest.approx(0.5 / 0.7)


def test_quality_does_not_punish_an_invented_mechanic(index):
    card = creature(
        "When this creature enters, draw a card. When this creature dies, you gain 3 "
        "life. New Card deals 3 damage to any target. Dollify."
    )
    assert coverage(card, index) < 1.0
    assert quality(card, index) == 1.0


# --- Filter -------------------------------------------------------------------------


def test_good_card_has_no_reasons(index):
    assert reject_reasons(MIX, index, PIE) == []


def test_rejects_hard_violations(index):
    card = Card("New Card", "{2}{G}", "Creature — Elf", text=MIX.text)
    assert rules(reject_reasons(card, index, PIE)) == ["structure.creature_without_pt"]


def test_soft_violations_do_not_reject(index):
    card = creature("Vigilance", cost="")  # nonland without a cost: soft
    assert reject_reasons(card, index, PIE) == []


def test_rejects_copied_name(index):
    card = creature(MIX.text, name="serra  angel")
    assert rules(reject_reasons(card, index, PIE)) == ["novelty.name_copy"]


def test_rejects_exact_copy_only_once(index):
    card = Card("Zap", "{R}", "Instant", text="Zap deals 3 damage to any target.")
    assert rules(reject_reasons(card, index, PIE)) == ["novelty.exact_copy"]


def test_rejects_near_copy_and_names_the_original(index):
    card = creature("When this creature enters, draw a card.")
    (reason,) = reject_reasons(card, index, PIE)
    assert reason.rule == "novelty.near_copy"
    assert reason.severity == "hard"
    assert reason.message == "Rules text 100% similar to Elvish Visionary."


def test_simple_cards_are_not_near_copies(index):
    assert reject_reasons(creature("Flying, vigilance"), index, PIE) == []


def test_simple_cards_can_be_exact_copies(index):
    card = Card("Bird", "{3}{W}{W}", "Creature — Angel", pt="4/4", text=ANGEL.text)
    assert rules(reject_reasons(card, index, PIE)) == ["novelty.exact_copy"]


def test_rejects_off_color_and_lists_the_effects(index):
    card = Card(
        "New Card", "{R}{W}", "Instant", text="Counter target spell. Draw two cards."
    )
    (reason,) = reject_reasons(card, index, PIE)
    assert reason.rule == "color_pie.off_color"
    # Colors in WUBRG order, not in that of the cost (or of the set, which is random).
    assert reason.message == "Unusual effects for WR: counter spell, draw cards."


def test_reasons_accumulate_in_order(index):
    card = Card("Serra Angel", "{R}", "Creature — Elf", text="Counter target spell.")
    assert rules(reject_reasons(card, index, PIE)) == [
        "structure.creature_without_pt",
        "novelty.name_copy",
        "color_pie.off_color",
    ]


# --- Best of N ----------------------------------------------------------------------


def candidate(name: str, score: float, n_reasons: int = 0) -> Candidate:
    reasons = [Violation(f"test.{i}", "hard", "") for i in range(n_reasons)]
    return Candidate(Card(name), score, reasons)


def test_judge(index):
    good = judge(MIX, index, PIE)
    assert good.card is MIX
    assert good.score == quality(MIX, index)
    assert good.accepted
    copied = judge(creature(MIX.text, name="Serra Angel"), index, PIE)
    assert not copied.accepted
    assert rules(copied.reasons) == ["novelty.name_copy"]


def test_best_of_takes_the_highest_score():
    cards = [candidate("a", 0.2), candidate("b", 0.9), candidate("c", 0.5)]
    assert best_of(cards).card.name == "b"


def test_best_of_prefers_accepted_over_score():
    cards = [candidate("bad", 1.0, n_reasons=1), candidate("good", 0.1)]
    assert best_of(cards).card.name == "good"


def test_best_of_falls_back_to_the_least_bad():
    cards = [
        candidate("two", 1.0, n_reasons=2),
        candidate("one-low", 0.2, n_reasons=1),
        candidate("one-high", 0.6, n_reasons=1),
    ]
    best = best_of(cards)
    assert best.card.name == "one-high"
    assert not best.accepted  # the caller can tell, and warn


def test_best_of_tie_takes_the_first():
    assert best_of([candidate("a", 0.5), candidate("b", 0.5)]).card.name == "a"


def test_best_of_nothing():
    with pytest.raises(ValueError):
        best_of([])
