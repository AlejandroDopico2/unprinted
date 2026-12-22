"""Specification of eval/novelty.py (TDD: these tests come first)."""

import random
import time

import pytest

from mtgforge.card import Card
from mtgforge.eval.novelty import (
    NoveltyIndex,
    jaccard,
    novelty,
    shingles,
)

BEARS = Card("Grizzly Bears", "{1}{G}", "Creature — Bear", pt="2/2")
SHOCK = Card("Shock", "{R}", "Instant", text="Shock deals 2 damage to any target.")
BOLT = Card(
    "Lightning Bolt",
    "{R}",
    "Instant",
    text="Lightning Bolt deals 3 damage to any target.",
)
ELVES = Card(
    "Llanowar Elves", "{G}", "Creature — Elf Druid", pt="1/1", text="{T}: Add {G}."
)
ANGEL = Card(
    "Serra Angel",
    "{3}{W}{W}",
    "Creature — Angel",
    pt="4/4",
    text="Flying, vigilance",
)
TRAIN = [BEARS, SHOCK, BOLT, ELVES, ANGEL]


@pytest.fixture(scope="module")
def index():
    return NoveltyIndex(TRAIN)


def test_shingles():
    assert shingles(["a", "b", "c", "d"]) == {("a", "b", "c"), ("b", "c", "d")}
    assert shingles(["a", "b", "c", "d"], n=2) == {("a", "b"), ("b", "c"), ("c", "d")}
    assert shingles(["flying"]) == {("flying",)}
    assert shingles([]) == set()


def test_jaccard():
    assert jaccard({1, 2}, {1, 2}) == 1.0
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard({1}, {2}) == 0.0
    assert jaccard(set(), set()) == 0.0


# --- Index ----------------------------------------------------------------------


def test_name_in_train(index):
    assert index.name_in_train(Card("lightning  bolt"))
    assert not index.name_in_train(Card("Lightning Strike"))
    assert not index.name_in_train(Card(""))


def test_exact_copy_ignores_name_and_reminder_text(index):
    renamed = Card("Zap", "{R}", "Instant", text="Zap deals 2 damage to any target.")
    assert index.is_exact_copy(renamed)
    vanilla = Card("Big Bear", "{1}{G}", "Creature — Bear", pt="2/2")
    assert index.is_exact_copy(vanilla)
    reminder = Card(
        "Sky Knight",
        "{3}{W}{W}",
        "Creature — Angel",
        pt="4/4",
        text="Flying (It can't be blocked except by creatures with flying or reach.), "
        "vigilance",
    )
    assert index.is_exact_copy(reminder)


def test_exact_copy_needs_same_cost_type_and_pt(index):
    pricier = Card("Zap", "{1}{R}", "Instant", text="~ deals 2 damage to any target.")
    assert not index.is_exact_copy(pricier)
    sorcery = Card("Zap", "{R}", "Sorcery", text="~ deals 2 damage to any target.")
    assert not index.is_exact_copy(sorcery)
    bigger = Card("Big Bear", "{1}{G}", "Creature — Bear", pt="3/3")
    assert not index.is_exact_copy(bigger)


def test_nearest_same_text_is_similarity_one(index):
    pricier = Card("Zap", "{1}{R}", "Instant", text="~ deals 3 damage to any target.")
    card, sim = index.nearest(pricier)
    assert card == BOLT
    assert sim == 1.0


def test_nearest_partial_overlap(index):
    card, sim = index.nearest(Card(text="~ deals 4 damage to any target."))
    assert card in (SHOCK, BOLT)
    # shingles: {~ deals 4, deals 4 damage, 4 damage to, damage to any, to any target}
    # they share 2 out of 8 distinct ones
    assert sim == pytest.approx(2 / 8)


def test_nearest_without_text_or_overlap(index):
    assert index.nearest(Card("Plain Bear", text="")) == (None, 0.0)
    assert index.nearest(Card(text="Shuffle your library.")) == (None, 0.0)


def test_nearest_is_fast():
    """28k train cards and hundreds of queries: no brute force."""
    rng = random.Random(0)
    vocab = [f"w{i}" for i in range(2000)]
    train = [
        Card(f"Card {i}", text=" ".join(rng.choices(vocab, k=20)))
        for i in range(30_000)
    ]
    big = NoveltyIndex(train)
    queries = [Card(text=" ".join(rng.choices(vocab, k=20))) for _ in range(300)]
    start = time.perf_counter()
    for q in queries:
        big.nearest(q)
    assert time.perf_counter() - start < 2.0


# --- Report --------------------------------------------------------------------


def test_novelty_report(index):
    cards = [
        Card(
            "Shock", "{R}", "Instant", text="~ deals 2 damage to any target."
        ),  # everything
        Card("Big Bear", "{1}{G}", "Creature — Bear", pt="2/2"),  # exact, no text
        Card(
            "Zap", "{1}{R}", "Instant", text="Zap deals 3 damage to any target."
        ),  # 1.0
        Card("Fresh", "{U}", "Instant", text="Shuffle your library."),  # new
    ]
    report = novelty(cards, index, threshold=0.8, examples=2)
    assert report.total == 4
    assert report.name_copies == 1
    assert report.exact_copies == 2
    assert report.near_copies == 2
    # mean over the 3 with text: (1.0 + 1.0 + 0.0) / 3
    assert report.mean_similarity == pytest.approx(2 / 3)
    assert len(report.examples) == 2
    assert {e[0] for e in report.examples} == {"Shock", "Zap"}
    assert all(sim == 1.0 for _, _, sim in report.examples)


def test_novelty_report_empty(index):
    report = novelty([], index)
    assert (report.total, report.mean_similarity, report.examples) == (0, 0.0, [])
