"""Color pie: do the effects of a card fit its colors?

Each Magic color has its own effects (countering is blue, haste is red). The effect x
color table is not written by hand: it is learned from the mono-colored train cards.
Then we look for cards with an effect that does not belong to their colors.

It is not an absolute rule: some real cards break it too. It is meant to compare
percentages with the reference (test split), not to declare a card invalid.

The tests in `tests/test_colorpie.py` are the specification.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

from unprinted.card import Card
from unprinted.eval.text import normalize_text

COLORS = "WUBRG"

# effect -> {color: affinity}; the five affinities of an effect add up to 1.
ColorPie = dict[str, dict[str, float]]


def _keyword(name: str) -> re.Pattern:
    """The ability is a list of keywords that includes `name` ("flying, haste").

    This tells having the keyword apart from mentioning it ("destroy target creature
    with flying") or granting it ("target creature gains haste").
    """
    return re.compile(rf"^(?:[a-z ]+,)* ?{name}(?: ?,[a-z ,]+)?$")


# Searched in each ability separately, already normalized (lowercase, no reminder text
# and ~ instead of the name). `[^.]*` prevents jumping to the next sentence.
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
    """Names of the EFFECTS that appear in any ability of the card.

    Each ability (`card.abilities`) is normalized on its own with `normalize_text`:
    normalizing the whole text would lose the line breaks, and the keyword patterns
    (which go from ^ to $) would no longer match.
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
    """Learns the affinity of each effect with each color.

    Only mono-colored nonland cards count. For each effect and color: cards of that
    color with the effect / cards of that color; then divided by the sum of the five so
    that they add up to 1. Effects with fewer than `min_count` cards are dropped (they
    are not in the result): with so few, the ratio is not reliable.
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
    """Can it be judged? It is not a land, has some color and some effect that is in
    `pie`."""
    if card.is_land or not card.colors:
        return False

    return not effects(card).isdisjoint(pie)


def off_color(card: Card, pie: ColorPie, threshold: float = 0.05) -> set[str]:
    """Effects of the card that do not belong to its colors.

    An effect is off-color if its affinity is below `threshold` in ALL the colors of the
    card: for a multicolor card, one color allowing it is enough. If the card is not
    evaluable, the empty set.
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
    evaluated: int = 0  # those that satisfy is_evaluable: the denominator of off_color
    off_color: int = 0  # cards with at least one off-color effect
    # effect -> cards in which it is off-color
    by_effect: dict[str, int] = field(default_factory=dict)
    # The first off-color cards: (name, colors in WUBRG order, effects in alphabetical
    # order), e.g. ("Odd Bear", "G", ["counter_spell"])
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
