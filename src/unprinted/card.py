"""A card as an object: the raw fields plus already parsed properties.

`Card` must be able to represent badly formed cards: the model generates them, and
catching them is the validator's job (unprinted.eval). That is why the constructor never
fails or fixes anything: it stores the strings as they are, and the properties return
None or an empty value when they cannot interpret something.

    card = Card.from_dict(text_to_card(generated_text))
    card.is_creature, card.subtypes, card.colors, card.power

English only (Oracle text), like everything new in the project.
"""

import re
from dataclasses import asdict, dataclass, fields
from functools import cached_property

from unprinted.gpt2.constrained import (
    cost_colors,
    land_colors,
    mana_value,
    split_type_line,
)

# Supertypes: they go before the types ("Legendary Snow Creature").
SUPERTYPES = frozenset({"Basic", "Legendary", "Ongoing", "Snow", "World"})
# Known card types. Anything that is not a supertype is treated as a type even if it is
# not here ("Summon" on old cards, or a type made up by the model): that way the
# validator can catch it by comparing against this list.
CARD_TYPES = frozenset(
    {
        "Artifact",
        "Battle",
        "Conspiracy",
        "Creature",
        "Dungeon",
        "Enchantment",
        "Instant",
        "Kindred",
        "Land",
        "Phenomenon",
        "Plane",
        "Planeswalker",
        "Scheme",
        "Sorcery",
        "Vanguard",
    }
)

_SYMBOL = re.compile(r"\{([^}]*)\}")


@dataclass(frozen=True)
class Card:
    # Raw fields, as returned by text_to_card. All str; "" if missing.
    name: str = ""
    mana_cost: str = ""
    type_line: str = ""
    pt: str = ""
    loyalty: str = ""
    defense: str = ""
    text: str = ""
    rarity: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "Card":
        """From the text_to_card dict. Ignores unknown keys; None becomes ""."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: str(v or "") for k, v in d.items() if k in names})

    def to_dict(self) -> dict[str, str]:
        """Like text_to_card: only the non-empty fields."""
        return {k: v for k, v in asdict(self).items() if v}

    # --- Type line: "Legendary Artifact Creature — Elf Druid" ----------------------
    # cached_property works with frozen=True because it writes directly to the
    # instance __dict__ (it would not work with slots=True).

    @cached_property
    def _type_words(self) -> tuple[list[str], list[str]]:
        main, sub = split_type_line(self.type_line)
        return main.split(), sub.split()

    @cached_property
    def supertypes(self) -> frozenset[str]:
        """{"Legendary"}"""
        return frozenset(w for w in self._type_words[0] if w in SUPERTYPES)

    @cached_property
    def types(self) -> frozenset[str]:
        """{"Artifact", "Creature"}: everything before the dash that is not a supertype."""
        return frozenset(w for w in self._type_words[0] if w not in SUPERTYPES)

    @cached_property
    def subtypes(self) -> tuple[str, ...]:
        """("Elf", "Druid"), in order. Note: "Vehicle" and "Equipment" are subtypes."""
        return tuple(self._type_words[1])

    @property
    def unknown_types(self) -> frozenset[str]:
        """Types that are not in CARD_TYPES (made up or misspelled)."""
        return self.types - CARD_TYPES

    @property
    def is_creature(self) -> bool:
        return "Creature" in self.types

    @property
    def is_land(self) -> bool:
        return "Land" in self.types

    @property
    def is_planeswalker(self) -> bool:
        return "Planeswalker" in self.types

    @property
    def is_battle(self) -> bool:
        return "Battle" in self.types

    @property
    def is_instant_or_sorcery(self) -> bool:
        return bool(self.types & {"Instant", "Sorcery"})

    @property
    def is_permanent(self) -> bool:
        """Stays on the battlefield (neither an instant nor a sorcery)."""
        return bool(self.types) and not self.is_instant_or_sorcery

    @property
    def is_legendary(self) -> bool:
        return "Legendary" in self.supertypes

    # --- Power and toughness: "4/4", "*/*", "1+*/2" ----------------------------------

    @cached_property
    def _pt_parts(self) -> tuple[str, str] | None:
        parts = self.pt.split("/")
        if len(parts) != 2 or not all(p.strip() for p in parts):
            return None
        return parts[0].strip(), parts[1].strip()

    @property
    def power(self) -> str | None:
        """ "4", "*", "1+*"... None if there is no P/T or it is not shaped like X/Y."""
        return self._pt_parts[0] if self._pt_parts else None

    @property
    def toughness(self) -> str | None:
        return self._pt_parts[1] if self._pt_parts else None

    # --- Cost and color --------------------------------------------------------------

    @cached_property
    def cost_symbols(self) -> tuple[str, ...]:
        """("3", "U", "U") for "{3}{U}{U}". Does not check that the symbols are valid."""
        return tuple(_SYMBOL.findall(self.mana_cost))

    @property
    def mana_value(self) -> int:
        return mana_value(self.mana_cost)

    @cached_property
    def colors(self) -> frozenset[str]:
        """Colors of the cost; for lands, those of the mana they produce.

        Approximation: it does not see the color indicators of cards without a cost.
        """
        if self.is_land:
            return frozenset(land_colors(self.text))
        return frozenset(cost_colors(self.mana_cost))

    # --- Text ------------------------------------------------------------------------

    @property
    def abilities(self) -> list[str]:
        """One entry per ability (lines of the rules text, without the empty ones)."""
        return [line.strip() for line in self.text.split("\n") if line.strip()]
