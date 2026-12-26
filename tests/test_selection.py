"""Specification of gpt2/selection.py (TDD: these tests come first).

The generator is a fake one that returns prepared cards: no model is needed.
"""

import pytest

from unprinted.card import Card
from unprinted.eval.novelty import NoveltyIndex
from unprinted.eval.score import judge
from unprinted.gpt2.constrained import CardConstraints, GeneratedCard
from unprinted.gpt2.selection import (
    BestOfGenerator,
    deal,
    format_selection,
    judge_request,
    select,
)

VISIONARY = Card(
    "Elvish Visionary",
    "{1}{G}",
    "Creature — Elf Shaman",
    pt="1/1",
    text="When this creature enters, draw a card.",
)
PRIEST = Card(
    "Tired Priest",
    "{W}",
    "Creature — Human Cleric",
    pt="1/1",
    text="When this creature dies, you gain 3 life.",
)
INDEX = NoveltyIndex([VISIONARY, PRIEST])
PIE = {}  # no known effects: nothing is off-color
ANY = CardConstraints()

GOOD_TEXT = "When this creature enters, draw a card. When this creature dies, scry 2."


def generated(name: str, text: str = GOOD_TEXT, pt="2/2", forced=False):
    card = {
        "name": name,
        "mana_cost": "{2}{G}",
        "type_line": "Creature — Elf",
        "pt": pt,
        "text": text,
    }
    return GeneratedCard(card, raw=f"raw {name}", forced=forced)


GOOD = generated("Good")
SIMPLE = generated("Simple", text="Flying")  # accepted, but with a low score
COPIED_NAME = generated("Tired Priest")
MALFORMED = generated("Malformed", pt="")
MALFORMED_COPIED_NAME = generated("Elvish Visionary", pt="")


def judge_score(card: GeneratedCard) -> float:
    return judge(Card.from_dict(card.card), INDEX, PIE).score


def rules(candidate) -> list[str]:
    return [r.rule for r in candidate.reasons]


# --- judge_request ----------------------------------------------------------------------


def test_judge_request_without_a_name_is_judge():
    card = Card.from_dict(COPIED_NAME.card)
    assert judge_request(card, ANY, INDEX, PIE) == judge(card, INDEX, PIE)
    assert rules(judge_request(card, ANY, INDEX, PIE)) == ["novelty.name_copy"]


def test_judge_request_forgives_the_name_the_user_asked_for():
    card = Card.from_dict(COPIED_NAME.card)
    verdict = judge_request(card, CardConstraints(name=card.name), INDEX, PIE)
    assert verdict.accepted
    assert verdict.card is card
    assert verdict.score == judge(card, INDEX, PIE).score


def test_judge_request_does_not_forgive_anything_else():
    card = Card.from_dict(MALFORMED_COPIED_NAME.card)
    verdict = judge_request(card, CardConstraints(name=card.name), INDEX, PIE)
    assert rules(verdict) == ["structure.creature_without_pt"]


# --- deal ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "n", "expected"),
    [
        (6, 2, [[0, 2, 4], [1, 3, 5]]),
        (7, 3, [[0, 3, 6], [1, 4], [2, 5]]),
        (2, 2, [[0], [1]]),
        (3, 1, [[0, 1, 2]]),
    ],
)
def test_deal(size, n, expected):
    assert deal(list(range(size)), n) == expected


# --- select -------------------------------------------------------------------------------


def test_select_keeps_the_best_and_the_others_in_order():
    selection = select([COPIED_NAME, SIMPLE, GOOD, MALFORMED], ANY, INDEX, PIE)
    assert selection.generated is GOOD
    assert selection.verdict.card.name == "Good"
    assert selection.verdict.accepted
    names = [c.card.name for c in selection.others]
    assert names == ["Tired Priest", "Simple", "Malformed"]
    assert rules(selection.others[0]) == ["novelty.name_copy"]


def test_select_falls_back_to_the_least_bad():
    selection = select([MALFORMED_COPIED_NAME, MALFORMED], ANY, INDEX, PIE)
    assert selection.generated is MALFORMED
    assert rules(selection.verdict) == ["structure.creature_without_pt"]


def test_select_with_scorer_breaks_ties_and_multiplies_score():
    good_a = generated("Good A")
    good_b = generated("Good B")
    # Both have identical quality; the scorer prefers Good B.
    weights = {"Good A": 0.2, "Good B": 0.9}
    selection = select(
        [good_a, good_b],
        ANY,
        INDEX,
        PIE,
        scorer=lambda cards: [weights[c.name] for c in cards],
    )
    assert selection.generated is good_b
    assert selection.verdict.score == pytest.approx(judge_score(good_b) * 0.9)
    assert selection.others[0].score == pytest.approx(judge_score(good_a) * 0.2)


def test_select_uses_the_constraints():
    group = [SIMPLE, COPIED_NAME]
    assert select(group, ANY, INDEX, PIE).generated is SIMPLE
    named = CardConstraints(name="Tired Priest")
    assert select(group, named, INDEX, PIE).generated is COPIED_NAME


def test_select_when_all_the_cards_have_the_same_name():
    # What happens when the user asks for a name.
    bad, good = generated("Zap", text="Flying"), generated("Zap")
    selection = select([bad, good], CardConstraints(name="Zap"), INDEX, PIE)
    assert selection.generated is good
    assert [c.score for c in selection.others] == [judge_score(bad)]


# --- BestOfGenerator ------------------------------------------------------------------------


class FakeGenerator:
    """Returns the cards it is given, and records what it is asked for."""

    def __init__(self, cards):
        self.cards = cards
        self.calls = []

    def generate(self, constraints, n=3, temperature=0.8):
        self.calls.append((constraints, n, temperature))
        return self.cards[:n]


def test_generate_chooses_the_best_of_each_group():
    fake = FakeGenerator([SIMPLE, COPIED_NAME, GOOD, MALFORMED])
    result = BestOfGenerator(fake, INDEX, PIE, candidates=2).generate(ANY, n=2)
    # Groups: Simple and Good; Tired Priest and Malformed (both with one reason: the
    # score decides, and on a tie the first one).
    assert [s.generated for s in result] == [GOOD, COPIED_NAME]


def test_generate_asks_for_n_times_candidates():
    fake = FakeGenerator([GOOD] * 20)
    constraints = CardConstraints(colors={"G"})
    best_of_n = BestOfGenerator(fake, INDEX, PIE, candidates=5)
    result = best_of_n.generate(constraints, n=3, temperature=1.2)
    assert fake.calls == [(constraints, 15, 1.2)]
    assert [len(s.others) for s in result] == [4, 4, 4]


def test_generate_uses_the_constraints_to_judge():
    fake = FakeGenerator([SIMPLE, COPIED_NAME])
    best_of_n = BestOfGenerator(fake, INDEX, PIE, candidates=2)
    named = CardConstraints(name="Tired Priest")
    assert best_of_n.generate(named, n=1)[0].generated is COPIED_NAME


def test_format_selection_explains_the_choice():
    text = format_selection(select([COPIED_NAME, GOOD], ANY, INDEX, PIE))
    assert "chosen among 2" in text
    assert 'Tired Priest: The name "Tired Priest" already exists.' in text
