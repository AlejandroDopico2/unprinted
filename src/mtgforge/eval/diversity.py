"""Diversity: does the model generate variety or always repeat the same thing?

Novelty compares each card with the train split; diversity looks at the sample as a
whole:

- **distinct-n** (Li et al., 2016, https://arxiv.org/abs/1510.03055): distinct n-grams
  over total n-grams in the rules text of the whole sample. 1.0 = it never repeats a
  sequence of n words; close to 0 = always the same phrases.
- **repeated within the sample**: cards with the same rules and repeated names.
- **distribution vs. train**: type, color and cost. A model may have varied text and
  still generate almost only green creatures of cost 2. Measured with the total
  variation distance (TV): 0 = same distribution, 1 = no overlap.

Distinct-n and the repetitions depend on the sample size (more cards, more repetitions),
so only samples of the same size are comparable: `--sample` in `mtgforge.eval.metrics`.

The tests in `tests/test_diversity.py` are the specification.
"""

from collections import Counter
from collections.abc import Hashable
from dataclasses import dataclass

from mtgforge.card import Card
from mtgforge.eval.text import get_key, normalize_name, normalize_text, tokens

NGram = tuple[str, ...]

CATEGORIES = (
    "Creature",
    "Land",
    "Planeswalker",
    "Battle",
    "Instant",
    "Sorcery",
    "Artifact",
    "Enchantment",
)


def ngrams(words: list[str], n: int) -> list[NGram]:
    """All the n-grams, WITH repetitions and in order (unlike `shingles`, which is a
    set). With fewer than n words, none."""
    return list(zip(*[words[i:] for i in range(n)], strict=False))


def distinct_n(texts: list[list[str]], n: int) -> float:
    """Distinct n-grams / total n-grams, counting all the texts together. An n-gram
    repeated in two different texts counts as repeated. 0.0 if there are none."""
    unique = set()
    total = 0

    for text in texts:
        grams = ngrams(text, n)
        total += len(grams)
        unique.update(grams)

    return len(unique) / total if total else 0.0


def duplicates(items: list[Hashable]) -> int:
    """How many elements are equal to a previous one: [a, b, a, a] -> 2."""
    return len(items) - len(set(items))


def type_category(card: Card) -> str:
    """One category per card, the first match in this order: Creature, Land,
    Planeswalker, Battle, Instant, Sorcery, Artifact, Enchantment; otherwise, "Other".

    The order settles multiple types: Artifact Creature counts as Creature and
    Artifact Land as Land.
    """
    for cat in CATEGORIES:
        if cat in card.types:
            return cat

    return "Other"


def color_category(card: Card) -> str:
    """ "W", "U", "B", "R" or "G" if mono-colored; "Multicolor" or "Colorless"."""
    if not card.colors:
        return "Colorless"

    if len(card.colors) > 1:
        return "Multicolor"

    return next(iter(card.colors))


def mana_value_bucket(card: Card) -> str:
    """ "land" for lands; otherwise, the mana value: "0" ... "6", or "7+"."""
    if card.is_land:
        return "land"

    return str(card.mana_value) if card.mana_value < 7 else "7+"


def distribution(values: list[Hashable]) -> dict[Hashable, float]:
    """Relative frequency of each value (they add up to 1). Empty list -> {}."""
    counter = Counter(values)
    total = len(values)
    return {k: v / total for k, v in counter.items()}


def total_variation(p: dict, q: dict) -> float:
    """Total variation distance: half the sum of |p(x) - q(x)| over all the values of
    either one. A value missing from one counts as 0."""
    total_keys = p.keys() | q.keys()

    return 0.5 * sum([abs(p.get(k, 0) - q.get(k, 0)) for k in total_keys])


@dataclass
class DiversityReport:
    total: int = 0
    distinct_1: float = 0.0
    distinct_2: float = 0.0
    distinct_3: float = 0.0
    # same rules (cost, type, P/T and text) as a previous one
    duplicate_cards: int = 0
    duplicate_names: int = 0  # normalized name equal to a previous one
    tv_type: float = 0.0
    tv_color: float = 0.0
    tv_mana_value: float = 0.0


def diversity(cards: list[Card], reference: list[Card]) -> DiversityReport:
    """Diversity of `cards`; the distributions are compared with those of `reference`
    (the train split).

    The text of each card is normalized first (with ~ instead of the name): otherwise,
    names would inflate distinct-n.
    """

    def tv(category):
        p = distribution([category(c) for c in cards])
        q = distribution([category(c) for c in reference])
        return total_variation(p, q)

    card_tokens = [tokens(normalize_text(card.text, card.name)) for card in cards]

    report = DiversityReport(
        total=len(cards),
        distinct_1=distinct_n(card_tokens, n=1),
        distinct_2=distinct_n(card_tokens, n=2),
        distinct_3=distinct_n(card_tokens, n=3),
        duplicate_cards=duplicates(list(map(get_key, cards))),
        duplicate_names=duplicates(list(map(lambda x: normalize_name(x.name), cards))),
        tv_type=tv(type_category),
        tv_color=tv(color_category),
        tv_mana_value=tv(mana_value_bucket),
    )

    return report
