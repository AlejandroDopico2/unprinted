"""Especificación de eval/colorpie.py (TDD: estos tests van primero)."""

import pytest

from mtgforge.card import Card
from mtgforge.eval.colorpie import (
    EFFECTS,
    color_pie,
    effects,
    is_evaluable,
    learn_pie,
    off_color,
)

COUNTER = "Counter target spell."
HASTE = "Haste"


def spell(cost: str, text: str, name: str = "Test Card") -> Card:
    return Card(name, cost, "Instant", text=text)


# Tabla hecha a mano para no depender de learn_pie en los tests de off_color.
PIE = {
    "counter_spell": {"W": 0.04, "U": 0.90, "B": 0.02, "R": 0.02, "G": 0.02},
    "haste": {"W": 0.0, "U": 0.0, "B": 0.05, "R": 0.90, "G": 0.05},
}


# --- Diccionario y effects --------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Counter target spell.", {"counter_spell"}),
        ("Counter target creature spell.", {"counter_spell"}),
        ("Put a +1/+1 counter on target creature.", set()),
        ("Destroy target creature.", {"destroy_creature"}),
        ("Destroy target nonblack creature.", {"destroy_creature"}),
        ("Destroy target creature with flying.", set()),
        ("Destroy target artifact.", {"destroy_artifact"}),
        ("Test Card deals 3 damage to any target.", {"direct_damage"}),
        ("Draw two cards.", {"draw_cards"}),
        ("Target player discards two cards.", {"discard"}),
        ("You gain 3 life.", {"gain_life"}),
        ("{T}: Add {G}.", {"add_mana"}),
        ("Return target creature to its owner's hand.", {"bounce"}),
        (
            "Return target creature card from your graveyard to the battlefield.",
            {"reanimate"},
        ),
        ("Target creature you control fights another target creature.", {"fight"}),
        ("", set()),
    ],
)
def test_effects(text, expected):
    assert effects(spell("{1}", text)) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Flying", {"flying"}),
        ("Flying, vigilance", {"flying", "vigilance"}),
        ("First strike, lifelink, haste", {"first_strike", "lifelink", "haste"}),
        ("Haste (This creature can attack as soon as it comes in.)", {"haste"}),
        # Conceder o mencionar una keyword no es tenerla
        ("Target creature gains haste until end of turn.", set()),
        ("Creatures you control have flying.", set()),
    ],
)
def test_effects_keywords(text, expected):
    assert effects(spell("{1}", text)) == expected


def test_effects_looks_at_every_ability():
    text = "When Test Card enters, draw a card.\nTrample\n{T}: You gain 1 life."
    assert effects(spell("{1}", text)) == {"draw_cards", "trample", "gain_life"}


# --- learn_pie --------------------------------------------------------------------


def test_learn_pie_affinities_sum_one():
    cards = [
        spell("{U}", COUNTER),
        spell("{U}", COUNTER),
        spell("{R}", HASTE),
        spell("{G}", HASTE),
    ]
    pie = learn_pie(cards, min_count=1)
    assert set(pie) == {"counter_spell", "haste"}
    assert pie["counter_spell"] == {"W": 0, "U": 1, "B": 0, "R": 0, "G": 0}
    assert pie["haste"] == pytest.approx({"W": 0, "U": 0, "B": 0, "R": 0.5, "G": 0.5})


def test_learn_pie_corrects_for_color_size():
    # 1 de 4 rojas y 1 de 1 verdes tienen prisa: 0.25 frente a 1.0 -> 0.2 y 0.8.
    # Contando a secas saldría 0.5 y 0.5.
    cards = [spell("{R}", HASTE), *[spell("{R}", "")] * 3, spell("{G}", HASTE)]
    pie = learn_pie(cards, min_count=1)
    assert pie["haste"]["R"] == pytest.approx(0.2)
    assert pie["haste"]["G"] == pytest.approx(0.8)


def test_learn_pie_ignores_multicolor_colorless_and_lands():
    cards = [
        spell("{U}{R}", HASTE),
        spell("{2}", HASTE),
        Card("Hasty Land", "", "Land", text="Haste\n{T}: Add {R}."),
    ]
    assert learn_pie(cards, min_count=1) == {}


def test_learn_pie_drops_rare_effects():
    cards = [*[spell("{U}", COUNTER)] * 3, *[spell("{R}", HASTE)] * 2]
    assert set(learn_pie(cards, min_count=3)) == {"counter_spell"}


# --- is_evaluable y off_color -----------------------------------------------------


@pytest.mark.parametrize(
    ("card", "expected"),
    [
        (spell("{U}", COUNTER), True),
        (spell("{G}", COUNTER), True),  # se puede juzgar, y se sale
        (spell("{U}", ""), False),  # sin efectos
        (spell("{U}", "Draw a card."), False),  # efecto que no está en PIE
        (spell("{2}", COUNTER), False),  # incolora
        (Card("Land", "", "Land", text="Haste\n{T}: Add {G}."), False),
    ],
)
def test_is_evaluable(card, expected):
    assert is_evaluable(card, PIE) is expected


@pytest.mark.parametrize(
    ("card", "expected"),
    [
        (spell("{U}", COUNTER), set()),
        (spell("{G}", COUNTER), {"counter_spell"}),
        (spell("{W}", f"{COUNTER}\n{HASTE}"), {"counter_spell", "haste"}),
        (spell("{G}{U}", COUNTER), set()),  # el azul lo permite
        (spell("{G}{W}", COUNTER), {"counter_spell"}),  # ninguno lo permite
        (spell("{G}", HASTE), set()),  # justo en el umbral: no es menor
        (spell("{2}", COUNTER), set()),
        (Card("Land", "", "Land", text="Haste\n{T}: Add {W}."), set()),
        # draw_cards no está en PIE: no se sabe de qué color es, así que no se juzga
        (spell("{G}", f"{COUNTER}\nDraw a card."), {"counter_spell"}),
    ],
)
def test_off_color(card, expected):
    assert off_color(card, PIE, threshold=0.05) == expected


# --- Informe ----------------------------------------------------------------------


def test_color_pie_report():
    cards = [
        spell("{U}", COUNTER, "Good Counter"),
        spell("{G}", COUNTER, "Odd Bear"),
        spell("{W}{G}", f"{HASTE}\n{COUNTER}", "Odd Pair"),
        spell("{W}", f"{HASTE}\n{COUNTER}", "Very Odd"),
        spell("{R}", "", "No Effects"),
        spell("{2}", COUNTER, "Colorless"),
    ]
    report = color_pie(cards, PIE, threshold=0.05, examples=2)
    assert report.total == 6
    assert report.evaluated == 4
    assert report.off_color == 3
    # Odd Pair: el verde permite la prisa, así que solo falla counter_spell
    assert report.by_effect == {"counter_spell": 3, "haste": 1}
    assert report.examples == [
        ("Odd Bear", "G", ["counter_spell"]),
        ("Odd Pair", "WG", ["counter_spell"]),
    ]


def test_color_pie_report_empty():
    report = color_pie([], PIE)
    assert (report.total, report.evaluated, report.off_color) == (0, 0, 0)
    assert report.by_effect == {} and report.examples == []


def test_effect_names_are_unique_per_pattern():
    assert len({p.pattern for p in EFFECTS.values()}) == len(EFFECTS)
