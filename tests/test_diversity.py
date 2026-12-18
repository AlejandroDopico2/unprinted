"""Especificación de eval/diversity.py (TDD: estos tests van primero)."""

import pytest

from mtgforge.card import Card
from mtgforge.eval.diversity import (
    color_category,
    distinct_n,
    distribution,
    diversity,
    duplicates,
    mana_value_bucket,
    ngrams,
    total_variation,
    type_category,
)

BEARS = Card("Grizzly Bears", "{1}{G}", "Creature — Bear", pt="2/2")
SHOCK = Card("Shock", "{R}", "Instant", text="Shock deals 2 damage to any target.")
FOREST = Card("Forest", "", "Basic Land — Forest", text="({T}: Add {G}.)")
COPTER = Card(
    "Smuggler's Copter",
    "{2}",
    "Artifact — Vehicle",
    pt="3/3",
    text="Flying\nCrew 1",
)
EMRAKUL = Card("Emrakul", "{15}", "Legendary Creature — Eldrazi", pt="15/15")
CHARM = Card("Azorius Charm", "{W}{U}", "Instant", text="Choose one —")


# --- n-gramas y distinct-n --------------------------------------------------------


def test_ngrams_keep_repetitions_and_order():
    assert ngrams(["a", "b", "a", "b"], 2) == [("a", "b"), ("b", "a"), ("a", "b")]
    assert ngrams(["a", "b"], 1) == [("a",), ("b",)]
    assert ngrams(["a", "b"], 3) == []
    assert ngrams([], 1) == []


def test_distinct_n_counts_across_texts():
    # unigramas: a b a | a c -> 5 totales, 3 distintos
    assert distinct_n([["a", "b", "a"], ["a", "c"]], 1) == pytest.approx(3 / 5)
    # bigramas: (a b) (b a) | (a c) -> 3 totales, 3 distintos
    assert distinct_n([["a", "b", "a"], ["a", "c"]], 2) == 1.0
    # el mismo texto dos veces: la mitad de los n-gramas sobran
    assert distinct_n([["a", "b"], ["a", "b"]], 2) == 0.5


def test_distinct_n_without_ngrams():
    assert distinct_n([], 1) == 0.0
    assert distinct_n([["a"], []], 2) == 0.0


def test_duplicates():
    assert duplicates(["a", "b", "a", "a"]) == 2
    assert duplicates(["a", "b"]) == 0
    assert duplicates([]) == 0
    assert duplicates([("x", 1), ("x", 1)]) == 1


# --- Categorías -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("type_line", "expected"),
    [
        ("Creature — Bear", "Creature"),
        ("Artifact Creature — Golem", "Creature"),
        ("Enchantment Creature — God", "Creature"),
        ("Basic Land — Forest", "Land"),
        ("Artifact Land", "Land"),
        ("Legendary Planeswalker — Liliana", "Planeswalker"),
        ("Battle — Siege", "Battle"),
        ("Instant", "Instant"),
        ("Kindred Sorcery — Elf", "Sorcery"),
        ("Artifact — Vehicle", "Artifact"),
        ("Enchantment Artifact", "Artifact"),
        ("Enchantment — Aura", "Enchantment"),
        ("Scheme", "Other"),
        ("", "Other"),
    ],
)
def test_type_category(type_line, expected):
    assert type_category(Card(type_line=type_line)) == expected


@pytest.mark.parametrize(
    ("card", "expected"),
    [
        (BEARS, "G"),
        (SHOCK, "R"),
        (COPTER, "Colorless"),
        (CHARM, "Multicolor"),
        (FOREST, "G"),  # las tierras, por el maná que producen (Card.colors)
        (Card("Wastes", "", "Basic Land"), "Colorless"),
    ],
)
def test_color_category(card, expected):
    assert color_category(card) == expected


@pytest.mark.parametrize(
    ("card", "expected"),
    [
        (FOREST, "land"),
        (Card("Ornithopter", "{0}", "Artifact Creature — Thopter", pt="0/2"), "0"),
        (SHOCK, "1"),
        (BEARS, "2"),
        (Card("Big", "{4}{G}{G}", "Creature — Wurm", pt="6/6"), "6"),
        (Card("Huge", "{5}{G}{G}", "Creature — Wurm", pt="7/7"), "7+"),
        (EMRAKUL, "7+"),
    ],
)
def test_mana_value_bucket(card, expected):
    assert mana_value_bucket(card) == expected


# --- Distribuciones -------------------------------------------------------------


def test_distribution():
    assert distribution(["a", "b", "a", "a"]) == {"a": 0.75, "b": 0.25}
    assert distribution([]) == {}


def test_total_variation():
    p = {"a": 0.5, "b": 0.5}
    assert total_variation(p, p) == 0.0
    assert total_variation({"a": 1.0}, {"b": 1.0}) == 1.0
    # |0.5 - 0.75| + |0.5 - 0.25| = 0.5 -> la mitad: 0.25
    assert total_variation(p, {"a": 0.75, "b": 0.25}) == pytest.approx(0.25)
    # valores que solo están en una: |0.5 - 0| + |0.5 - 0.5| + |0 - 0.5| = 1 -> 0.5
    assert total_variation(p, {"b": 0.5, "c": 0.5}) == pytest.approx(0.5)
    assert total_variation({}, {}) == 0.0


# --- Informe --------------------------------------------------------------------


def test_diversity_report():
    zap = Card("Zap", "{R}", "Instant", text="Zap deals 2 damage to any target.")
    cards = [SHOCK, zap, BEARS, Card("grizzly  bears", "{G}", "Creature — Bear")]
    report = diversity(cards, reference=[SHOCK, BEARS])

    assert report.total == 4
    # Shock y Zap: las mismas reglas (el nombre pasa a ~) y el texto, el mismo
    assert report.duplicate_cards == 1
    assert report.duplicate_names == 1  # "Grizzly Bears" y "grizzly  bears"
    # tokens: ~ deals 2 damage to any target, dos veces: 7 distintos de 14
    assert report.distinct_1 == pytest.approx(7 / 14)
    assert report.distinct_3 == pytest.approx(5 / 10)
    # tipos: 50 % Instant / 50 % Creature en las dos muestras
    assert report.tv_type == 0.0
    # costes: reference "1","2" = {1: 0.5, 2: 0.5}
    #         cards "1","1","2","1" = {1: 0.75, 2: 0.25} -> TV = 0.25
    assert report.tv_mana_value == pytest.approx(0.25)
    assert report.tv_color == 0.0


def test_diversity_report_empty():
    report = diversity([], reference=[SHOCK])
    assert report.total == 0
    assert report.distinct_1 == 0.0
    assert report.duplicate_cards == 0
