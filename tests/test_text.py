"""Specification of eval/text.py."""

import pytest

from unprinted.card import Card
from unprinted.eval.text import (
    get_key,
    get_shingles,
    get_tokens,
    normalize_name,
    normalize_text,
    shingles,
    tokens,
)


def test_normalize_name():
    assert normalize_name("  Lightning   BOLT ") == "lightning bolt"
    assert normalize_name("Smuggler's Copter") == "smuggler's copter"


def test_normalize_text_drops_reminder_text_and_case():
    text = (
        "Flying (This creature can't be blocked except by creatures with flying.)\n"
        "When ~ enters, draw a card."
    )
    assert normalize_text(text) == "flying when ~ enters, draw a card."
    assert normalize_text("") == ""


def test_normalize_text_replaces_own_name():
    # Card.text has the real name (text_to_card undoes the ~)
    assert normalize_text("Shock deals 2 damage.", "Shock") == "~ deals 2 damage."
    # Legendary cards: the short name too
    text = "Whenever Nissa attacks, untap Nissa, Worldsoul Speaker."
    assert (
        normalize_text(text, "Nissa, Worldsoul Speaker")
        == "whenever ~ attacks, untap ~."
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("When ~ enters, draw a card.", ["when", "~", "enters", "draw", "a", "card"]),
        ("{T}: Add {G}.", ["{t}", "add", "{g}"]),
        ("Put a +1/+1 counter", ["put", "a", "+1/+1", "counter"]),
        (
            "gets -2/-2 until end of turn",
            ["gets", "-2/-2", "until", "end", "of", "turn"],
        ),
        ("can't block — {2/W}", ["can't", "block", "{2/w}"]),
        ("", []),
    ],
)
def test_tokens(text, expected):
    assert tokens(normalize_text(text)) == expected


def test_get_key_ignores_the_name():
    shock = Card("Shock", "{R}", "Instant", text="Shock deals 2 damage to any target.")
    zap = Card("Zap", "{R}", "Instant", text="Zap deals 2 damage to any target.")
    pricier = Card("Zap", "{1}{R}", "Instant", text=zap.text)
    assert get_key(shock) == get_key(zap)
    assert get_key(shock) != get_key(pricier)


def test_shingles():
    assert shingles(["a", "b", "c", "d"]) == {("a", "b", "c"), ("b", "c", "d")}
    assert shingles(["a", "b", "c", "d"], n=2) == {("a", "b"), ("b", "c"), ("c", "d")}
    assert shingles(["flying"]) == {("flying",)}
    assert shingles([]) == set()


def test_get_tokens_and_get_shingles_normalize_the_card():
    card = Card("Shock", text="Shock deals 2 damage. (Reminder.)")
    assert get_tokens(card) == ["~", "deals", "2", "damage"]
    assert get_shingles(card) == {("~", "deals", "2"), ("deals", "2", "damage")}
    assert get_shingles(card, n=4) == {("~", "deals", "2", "damage")}
    assert get_shingles(Card("Bear")) == set()
