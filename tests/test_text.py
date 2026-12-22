"""Specification of eval/text.py."""

import pytest

from mtgforge.card import Card
from mtgforge.eval.text import get_key, normalize_name, normalize_text, tokens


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
    # Card.text trae el nombre real (text_to_card deshace el ~)
    assert normalize_text("Shock deals 2 damage.", "Shock") == "~ deals 2 damage."
    # Legendarios: también el nombre corto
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
