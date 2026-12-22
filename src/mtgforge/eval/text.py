"""Shared by the metrics: rules text normalization and card comparison."""

import re

from mtgforge.card import Card
from mtgforge.data.format import replace_self_references

# Un símbolo entre llaves ({t}, {2/w}) o una palabra que admite ~ + - / ' ("+1/+1",
# "can't"). Lo demás (, . : —) no encaja en ninguna alternativa y findall lo salta.
TOKEN = re.compile(r"\{[^}]+\}|[\w~+\-/']+")


def normalize_name(name: str) -> str:
    """Minúsculas (casefold) y espacios colapsados, sin espacios en los extremos."""
    return " ".join(name.split()).casefold()


def normalize_text(text: str, name: str = "") -> str:
    """Texto de reglas comparable entre cartas:

    - las referencias a la propia carta pasan a "~" (Card.text trae el nombre real:
      text_to_card deshace el "~"). Ya hay una función para esto en data/format.py;
    - sin reminder text (lo que va entre paréntesis);
    - en minúsculas y con espacios y saltos de línea colapsados a un espacio.
    """
    text = replace_self_references(text, name)
    text = re.sub(r"\([^)]*\)", " ", text)
    return normalize_name(text)


def tokens(text: str) -> list[str]:
    """Palabras del texto normalizado. Un símbolo entre llaves ({T}, {2/W}) es un token;
    "+1/+1", "-2/-2" y "can't" también. La puntuación (, . : —) no forma parte de ningún
    token."""
    return TOKEN.findall(text)


def get_key(card: Card) -> tuple:
    """What defines a card besides its name: two cards with the same key are copies."""
    return (
        card.mana_cost,
        card.type_line,
        card.pt,
        tuple(tokens(normalize_text(card.text, card.name))),
    )
