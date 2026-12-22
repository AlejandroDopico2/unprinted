"""Terms that depend on the language of the cards.

English is the main language. Spanish is kept for the old model and to port it in the
future. Everything language-dependent should come from here.
"""

import re
from dataclasses import dataclass, field

DEFAULT_LANG = "en"


@dataclass(frozen=True)
class Language:
    code: str
    label: str
    # Canonical (English) card type -> how it appears in the type line.
    card_types: dict[str, str]
    # Verb of mana abilities ("{T}: Add {R}."), used to find the color of a land.
    add_mana: re.Pattern = field(repr=False)

    def card_type(self, canonical: str) -> str:
        return self.card_types[canonical]


_TYPES = [
    "Creature",
    "Instant",
    "Sorcery",
    "Enchantment",
    "Artifact",
    "Land",
    "Planeswalker",
    "Battle",
]

LANGUAGES = {
    "en": Language(
        code="en",
        label="English",
        card_types={t: t for t in _TYPES},
        add_mana=re.compile(r"\b[Aa]dd\b([^.]*)"),
    ),
    "es": Language(
        code="es",
        label="Español",
        card_types=dict(
            zip(
                _TYPES,
                [
                    "Criatura",
                    "Instantáneo",
                    "Conjuro",
                    "Encantamiento",
                    "Artefacto",
                    "Tierra",
                    "Planeswalker",
                    "Batalla",
                ],
                strict=True,
            )
        ),
        add_mana=re.compile(r"\b[Aa]grega\b([^.]*)"),
    ),
}


def get_language(code: str = DEFAULT_LANG) -> Language:
    try:
        return LANGUAGES[code]
    except KeyError:
        raise ValueError(
            f"Idioma no soportado: {code!r} (hay {sorted(LANGUAGES)})"
        ) from None
