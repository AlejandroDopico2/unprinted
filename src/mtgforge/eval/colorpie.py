"""Color pie: ¿los efectos de la carta encajan con sus colores?

Cada color de Magic tiene efectos propios (contrarrestar es azul, la prisa es roja). La
tabla efecto x color no se escribe a mano: se aprende de las cartas monocolor del train.
Después se mira qué cartas tienen algún efecto impropio de sus colores.

No es una regla absoluta: también hay cartas reales que se salen. Sirve para comparar
porcentajes con la referencia (split test), no para dar por inválida una carta.

Los tests de `tests/test_colorpie.py` son la especificación.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

from mtgforge.card import Card
from mtgforge.eval.novelty import normalize_text

COLORS = "WUBRG"

# efecto -> {color: afinidad}; las cinco afinidades de un efecto suman 1.
ColorPie = dict[str, dict[str, float]]


def _keyword(name: str) -> re.Pattern:
    """La habilidad es una lista de keywords que incluye `name` ("flying, haste").

    Así se distingue tener la keyword de mencionarla ("destroy target creature with
    flying") o concederla ("target creature gains haste").
    """
    return re.compile(rf"^(?:[a-z ]+,)* ?{name}(?: ?,[a-z ,]+)?$")


# Se buscan en cada habilidad por separado, ya normalizada (minúsculas, sin reminder
# text y con ~ en vez del nombre). `[^.]*` impide saltar a la frase siguiente.
EFFECTS: dict[str, re.Pattern] = {
    "counter_spell": re.compile(r"\bcounter target [^.]*\bspell"),
    "destroy_creature": re.compile(
        r"\bdestroy target [^.]*\bcreature\b(?! with flying)"
    ),
    "destroy_artifact": re.compile(r"\bdestroy target [^.]*\bartifact\b(?! creature)"),
    "direct_damage": re.compile(r"\bdeals (?:\d+|x) damage to (?:any target|target)"),
    "draw_cards": re.compile(r"\bdraw (?:a|two|three|four|x) cards?\b"),
    "discard": re.compile(r"\b(?:target|each) (?:player|opponent) discards"),
    "gain_life": re.compile(r"\byou gain (?:\d+|x) life"),
    "add_mana": re.compile(r"\badd (?:\{|one mana|two mana)"),
    "bounce": re.compile(r"\breturn target [^.]*\bto (?:its|their) owner's hand"),
    "reanimate": re.compile(
        r"\breturn target [^.]*\bcreature card [^.]*\bfrom your graveyard to the "
        r"battlefield"
    ),
    "fight": re.compile(r"\bfights?\b"),
    "flying": _keyword("flying"),
    "first_strike": _keyword("first strike"),
    "vigilance": _keyword("vigilance"),
    "lifelink": _keyword("lifelink"),
    "deathtouch": _keyword("deathtouch"),
    "menace": _keyword("menace"),
    "haste": _keyword("haste"),
    "trample": _keyword("trample"),
    "reach": _keyword("reach"),
}


def effects(card: Card) -> set[str]:
    """Nombres de los EFFECTS que aparecen en alguna habilidad de la carta.

    Se mira habilidad por habilidad (`card.abilities`), normalizando cada una con
    `normalize_text`: si se normaliza el texto entero se pierden los saltos de línea, y
    los patrones de keywords (que van de ^ a $) dejan de encajar.
    """
    effects_set = set()
    for ability in card.abilities:
        effects_set.update(
            {
                effect
                for effect, pattern in EFFECTS.items()
                if pattern.search(normalize_text(ability, card.name))
            }
        )

    return effects_set


def learn_pie(cards: list[Card], min_count: int = 50) -> ColorPie:
    """Aprende la afinidad de cada efecto con cada color.

    Solo cuentan las cartas monocolor que no son tierras. Para cada efecto y color:
    cartas de ese color con el efecto / cartas de ese color; luego se divide entre la
    suma de los cinco para que sumen 1. Los efectos con menos de `min_count` cartas se
    descartan (no salen en el resultado): con tan pocas, la proporción no es fiable.
    """
    color_effect_count = {effect: Counter() for effect in EFFECTS}
    color_count = Counter()

    for card in cards:
        if len(card.colors) != 1 or card.is_land:
            continue

        card_color = next(iter(card.colors))
        color_count[card_color] += 1
        for effect in effects(card):
            color_effect_count[effect][card_color] += 1

    pie = ColorPie()

    for effect, count in color_effect_count.items():
        if sum(count.values()) < min_count:
            continue

        rates = {
            c: count[c] / color_count[c] if color_count[c] else 0.0 for c in COLORS
        }
        total = sum(rates.values())
        pie[effect] = {k: v / total for k, v in rates.items()}

    return pie


def is_evaluable(card: Card, pie: ColorPie) -> bool:
    """¿Se puede juzgar? No es tierra, tiene algún color y algún efecto que esté en
    `pie`."""
    if card.is_land or not card.colors:
        return False

    return not effects(card).isdisjoint(pie)


def off_color(card: Card, pie: ColorPie, threshold: float = 0.05) -> set[str]:
    """Efectos de la carta impropios de sus colores.

    Un efecto es impropio si su afinidad es menor que `threshold` en TODOS los colores
    de la carta: en una multicolor basta con que uno lo permita. Si la carta no es
    evaluable, el conjunto vacío.
    """
    if not is_evaluable(card, pie):
        return set()

    return {
        effect
        for effect in effects(card)
        if effect in pie
        and all(pie[effect][color] < threshold for color in card.colors)
    }


@dataclass
class ColorPieReport:
    total: int = 0
    evaluated: int = 0  # las que cumplen is_evaluable: es el denominador de off_color
    off_color: int = 0  # cartas con al menos un efecto impropio
    # efecto -> cartas en las que es impropio
    by_effect: dict[str, int] = field(default_factory=dict)
    # Las primeras que se salen: (nombre, colores en orden WUBRG, efectos por orden
    # alfabético), p. ej. ("Odd Bear", "G", ["counter_spell"])
    examples: list[tuple[str, str, list[str]]] = field(default_factory=list)


def color_pie(
    cards: list[Card], pie: ColorPie, threshold: float = 0.05, examples: int = 5
) -> ColorPieReport:

    off_cards = []
    for card in cards:
        bad = off_color(card, pie, threshold)
        if bad:
            off_cards.append((card, bad))

    return ColorPieReport(
        total=len(cards),
        evaluated=sum(is_evaluable(c, pie) for c in cards),
        off_color=len(off_cards),
        by_effect=Counter(effect for _, bad in off_cards for effect in bad),
        examples=[
            (
                card.name,
                "".join(color for color in COLORS if color in card.colors),
                sorted(bad),
            )
            for card, bad in off_cards[:examples]
        ],
    )
