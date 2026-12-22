"""Card validator: rules that a well-formed card always satisfies.

    validate(Card.from_dict(text_to_card(text))) -> list[Violation]

To run it on a dataset split: uv run python -m mtgforge.eval.check
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from mtgforge.card import CARD_TYPES, Card


@dataclass(frozen=True)
class Violation:
    rule: str  # "structure.pt_without_creature"
    severity: str  # "hard" | "soft"
    message: str  # for humans: the demo will show it


Rule = Callable[[Card], Violation | None]  # a rule = a small function
RULES: list[Rule] = []  # decorator that registers the rules

# Artifact subtypes that have P/T without being creatures (they become one when crewed
# or charged).
NONCREATURE_PT_SUBTYPES = {"Vehicle", "Spacecraft"}

# Power/toughness values: "3", "-1", "*", "1+*", "*+1", "7-*".
PT_VALUE = re.compile(r"-?\d+|\*|\d+[+-]\*|\*[+-]\d+")
LOYALTY_VALUE = re.compile(r"\d+|X")

# Valid mana symbols in a cost (comprehensive rules, 107.4), without braces.
# Two-color hybrids only exist in their canonical order: {W/U}, never {U/W}.
COLORS = "WUBRG"
HYBRID_PAIRS = {"W/U", "U/B", "B/R", "R/G", "G/W", "W/B", "U/R", "B/G", "R/W", "G/U"}
COST_SYMBOLS = (
    set(COLORS)
    | {"C", "S", "X", "Y", "Z"}
    | HYBRID_PAIRS
    | {f"{pair}/P" for pair in HYBRID_PAIRS}  # Phyrexian hybrid: {G/U/P}
    | {f"{c}/P" for c in COLORS}  # Phyrexian: {B/P}
    | {f"2/{c}" for c in COLORS}  # monocolored hybrid: {2/W}
    | {f"C/{c}" for c in COLORS}  # colorless hybrid: {C/W}
)


def rule(fn):
    RULES.append(fn)
    return fn


@rule
def pt_without_creature(card: Card) -> Violation | None:
    if (
        card.pt
        and not card.is_creature
        and not NONCREATURE_PT_SUBTYPES.intersection(card.subtypes)
    ):
        return Violation(
            rule="structure.pt_without_creature",
            severity="hard",
            message=f"Card has power/toughness {card.pt} but is not a creature: {card.type_line}.",
        )

    return None


@rule
def creature_without_pt(card: Card) -> Violation | None:
    if card.is_creature and not card.pt:
        return Violation(
            rule="structure.creature_without_pt",
            severity="hard",
            message=f"Creature without power/toughness: {card.type_line}.",
        )

    return None


@rule
def planeswalker_without_loyalty(card: Card) -> Violation | None:
    if card.is_planeswalker and not card.loyalty:
        return Violation(
            rule="structure.planeswalker_without_loyalty",
            severity="hard",
            message=f"Planeswalker without loyalty: {card.type_line}.",
        )

    return None


@rule
def loyalty_without_planeswalker(card: Card) -> Violation | None:
    if card.loyalty and not card.is_planeswalker:
        return Violation(
            rule="structure.loyalty_without_planeswalker",
            severity="hard",
            message=f"Card has loyalty ({card.loyalty}) but is not a planeswalker: {card.type_line}.",
        )

    return None


@rule
def nonland_without_cost(card: Card) -> Violation | None:
    if not card.is_land and not card.mana_cost:
        return Violation(
            rule="structure.nonland_without_cost",
            severity="soft",
            message=f"Nonland card without mana cost: {card.type_line}.",
        )

    return None


@rule
def land_with_cost(card: Card) -> Violation | None:
    if card.is_land and card.mana_cost:
        return Violation(
            rule="structure.land_with_cost",
            severity="hard",
            message=f"Card is a land but has mana cost {card.mana_value} ({card.mana_cost}).",
        )

    return None


@rule
def missing_type(card: Card) -> Violation | None:
    # A generation cut off before <TYPE>, or a type line with only subtypes.
    if not card.types:
        return Violation(
            rule="structure.missing_type",
            severity="hard",
            message=f"Card has no card type: {card.type_line or '(no type line)'}.",
        )

    return None


@rule
def unknown_type(card: Card) -> Violation | None:
    if card.unknown_types:
        unknown = ", ".join(sorted(card.unknown_types))
        return Violation(
            rule="structure.unknown_type",
            severity="hard",
            message=f"Unknown card type {unknown} (not one of {', '.join(sorted(CARD_TYPES))}).",
        )

    return None


@rule
def malformed_pt(card: Card) -> Violation | None:
    if not card.pt:
        return None
    parts = [card.power, card.toughness]
    if None in parts or not all(PT_VALUE.fullmatch(p) for p in parts):
        return Violation(
            rule="structure.malformed_pt",
            severity="hard",
            message=f"Malformed power/toughness: {card.pt!r}.",
        )

    return None


@rule
def malformed_loyalty(card: Card) -> Violation | None:
    if card.loyalty and not LOYALTY_VALUE.fullmatch(card.loyalty):
        return Violation(
            rule="structure.malformed_loyalty",
            severity="hard",
            message=f"Malformed loyalty: {card.loyalty!r}.",
        )

    return None


def cost_problem(cost: str) -> str | None:
    """What is wrong with a mana cost, or None if it is well formed."""
    if re.sub(r"\{[^}]*\}", "", cost):
        return "text outside mana symbols"
    symbols = re.findall(r"\{([^}]*)\}", cost)
    invalid = [s for s in symbols if s not in COST_SYMBOLS and not s.isdigit()]
    if invalid:
        return "invalid symbol " + ", ".join(f"{{{s}}}" for s in invalid)
    # Order: X/Y/Z first, then a single generic one, then the rest ({X}{2}{R}{R}).
    # The order of the colors is not checked: it is not strict WUBRG ({R}{W} in Boros).
    rank = [0 if s in "XYZ" else 1 if s.isdigit() else 2 for s in symbols]
    if rank != sorted(rank):
        return "X and generic mana must come first"
    if sum(s.isdigit() for s in symbols) > 1:
        return "more than one generic mana symbol"
    if "0" in symbols and len(symbols) > 1:
        return "{0} combined with other symbols"
    return None


@rule
def malformed_cost(card: Card) -> Violation | None:
    if card.mana_cost and (problem := cost_problem(card.mana_cost)):
        return Violation(
            rule="structure.malformed_cost",
            severity="hard",
            message=f"Malformed mana cost {card.mana_cost}: {problem}.",
        )

    return None


def validate(card: Card) -> list[Violation]:

    return [v for r in RULES if (v := r(card)) is not None]


if __name__ == "__main__":
    # The per-rule report is in check.py (so the data pipeline is not loaded here).
    from mtgforge.eval.check import main

    main()
