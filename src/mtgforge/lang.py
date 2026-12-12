"""Términos que dependen del idioma de las cartas.

El inglés es el idioma principal. El español se mantiene para el modelo antiguo y para
portarlo en el futuro. Todo lo que dependa del idioma debería salir de aquí.
"""

import re
from dataclasses import dataclass, field

DEFAULT_LANG = "en"


@dataclass(frozen=True)
class Language:
    code: str
    label: str
    # Tipo de carta canónico (inglés) -> como aparece en la línea de tipo.
    card_types: dict[str, str]
    # Verbo de las habilidades de maná ("{T}: Add {R}."), para saber el color de una tierra.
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
