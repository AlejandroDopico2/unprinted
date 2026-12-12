"""Una carta como objeto: los campos tal cual más propiedades ya analizadas.

`Card` tiene que poder representar cartas mal hechas: las genera el modelo y detectarlas
es trabajo del validador (mtgforge.eval). Por eso el constructor nunca falla ni corrige
nada: guarda los strings tal cual, y las propiedades devuelven None o un valor vacío
cuando no pueden interpretar algo.

    card = Card.from_dict(text_to_card(texto_generado))
    card.is_creature, card.subtypes, card.colors, card.power

Solo inglés (texto Oracle), como todo lo nuevo del proyecto.
"""

import re
from dataclasses import asdict, dataclass, fields
from functools import cached_property

from mtgforge.gpt2.constrained import (
    cost_colors,
    land_colors,
    mana_value,
    split_type_line,
)

# Supertipos: van delante de los tipos ("Legendary Snow Creature").
SUPERTYPES = frozenset({"Basic", "Legendary", "Ongoing", "Snow", "World"})
# Tipos de carta conocidos. Lo que no sea supertipo se trata como tipo aunque no esté
# aquí ("Summon" en cartas antiguas, o un tipo inventado por el modelo): así el
# validador puede detectarlo comparando con esta lista.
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
    # Campos crudos, como los devuelve text_to_card. Todos str; "" si faltan.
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
        """Desde el dict de text_to_card. Ignora claves desconocidas; None pasa a ""."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: str(v or "") for k, v in d.items() if k in names})

    def to_dict(self) -> dict[str, str]:
        """Como text_to_card: solo los campos no vacíos."""
        return {k: v for k, v in asdict(self).items() if v}

    # --- Línea de tipo: "Legendary Artifact Creature — Elf Druid" ------------------
    # cached_property funciona con frozen=True porque escribe directamente en el
    # __dict__ de la instancia (no funcionaría con slots=True).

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
        """{"Artifact", "Creature"}: todo lo que va antes de la raya y no es supertipo."""
        return frozenset(w for w in self._type_words[0] if w not in SUPERTYPES)

    @cached_property
    def subtypes(self) -> tuple[str, ...]:
        """("Elf", "Druid"), en orden. Ojo: "Vehicle" y "Equipment" son subtipos."""
        return tuple(self._type_words[1])

    @property
    def unknown_types(self) -> frozenset[str]:
        """Tipos que no son ninguno de CARD_TYPES (inventados o mal escritos)."""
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
        """Se queda en el campo de batalla (no es instantáneo ni conjuro)."""
        return bool(self.types) and not self.is_instant_or_sorcery

    @property
    def is_legendary(self) -> bool:
        return "Legendary" in self.supertypes

    # --- Fuerza y resistencia: "4/4", "*/*", "1+*/2" ---------------------------------

    @cached_property
    def _pt_parts(self) -> tuple[str, str] | None:
        parts = self.pt.split("/")
        if len(parts) != 2 or not all(p.strip() for p in parts):
            return None
        return parts[0].strip(), parts[1].strip()

    @property
    def power(self) -> str | None:
        """ "4", "*", "1+*"... None si no hay F/R o no tiene la forma X/Y."""
        return self._pt_parts[0] if self._pt_parts else None

    @property
    def toughness(self) -> str | None:
        return self._pt_parts[1] if self._pt_parts else None

    # --- Coste y color ---------------------------------------------------------------

    @cached_property
    def cost_symbols(self) -> tuple[str, ...]:
        """("3", "U", "U") para "{3}{U}{U}". No comprueba que sean símbolos válidos."""
        return tuple(_SYMBOL.findall(self.mana_cost))

    @property
    def mana_value(self) -> int:
        return mana_value(self.mana_cost)

    @cached_property
    def colors(self) -> frozenset[str]:
        """Colores del coste; en las tierras, los del maná que producen.

        Aproximación: no ve los indicadores de color de las cartas sin coste.
        """
        if self.is_land:
            return frozenset(land_colors(self.text))
        return frozenset(cost_colors(self.mana_cost))

    # --- Texto -----------------------------------------------------------------------

    @property
    def abilities(self) -> list[str]:
        """Una entrada por habilidad (líneas del texto de reglas, sin las vacías)."""
        return [line.strip() for line in self.text.split("\n") if line.strip()]
