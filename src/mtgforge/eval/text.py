"""Shared by the metrics: rules text normalization and card comparison."""

import re

from mtgforge.card import Card
from mtgforge.data.format import replace_self_references

# A symbol in braces ({t}, {2/w}) or a word that allows ~ + - / ' ("+1/+1", "can't").
# Everything else (, . : —) matches neither alternative and findall skips it.
TOKEN = re.compile(r"\{[^}]+\}|[\w~+\-/']+")


def normalize_name(name: str) -> str:
    """Lowercase (casefold) with collapsed spaces and no leading or trailing ones."""
    return " ".join(name.split()).casefold()


def normalize_text(text: str, name: str = "") -> str:
    """Rules text that can be compared between cards:

    - references to the card itself become "~" (Card.text has the real name:
      text_to_card undoes the "~");
    - no reminder text (what goes in parentheses);
    - lowercase, with spaces and line breaks collapsed into one space.
    """
    text = replace_self_references(text, name)
    text = re.sub(r"\([^)]*\)", " ", text)
    return normalize_name(text)


def tokens(text: str) -> list[str]:
    """Words of the normalized text. A symbol in braces ({T}, {2/W}) is one token; so
    are "+1/+1", "-2/-2" and "can't". Punctuation (, . : —) is not part of any token."""
    return TOKEN.findall(text)


def get_key(card: Card) -> tuple:
    """What defines a card besides its name: two cards with the same key are copies."""
    return (
        card.mana_cost,
        card.type_line,
        card.pt,
        tuple(tokens(normalize_text(card.text, card.name))),
    )
