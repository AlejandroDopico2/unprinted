"""Novelty: are the generated cards new or (near) verbatim copies of the train split?

Three levels:

- **copied name**: the name already exists in train (ignoring case and spacing).
- **exact copy**: same cost, type line, P/T and rules words (tokens) as a train card,
  even with a different name. This also catches a copied vanilla creature (empty text).
- **near copy**: the most similar train card has a text similarity ≥ threshold. The
  similarity is the Jaccard index between the sets of word n-grams (shingles).

The tests in `tests/test_novelty.py` are the specification. To run it on real or
generated cards: `uv run python -m mtgforge.eval.metrics`.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from mtgforge.card import Card
from mtgforge.eval.text import get_key, normalize_name, normalize_text, tokens

Shingle = tuple[str, ...]


def shingles(words: list[str], n: int = 3) -> set[Shingle]:
    """N-grams of consecutive words. With fewer than n words (but at least one), the
    only shingle is the whole sequence; with no words, the empty set."""
    if not words:
        return set()

    if len(words) <= n:
        return {tuple(words)}

    return set(zip(*[words[i:] for i in range(n)], strict=False))


def jaccard(a: set, b: set) -> float:
    """|a ∩ b| / |a ∪ b|. Two empty sets give 0.0 (there is nothing to compare)."""
    if not a or not b:
        return 0.0

    intersec = a.intersection(b)
    return len(intersec) / (len(a) + len(b) - len(intersec))


class NoveltyIndex:
    """Index of the train cards to look for copies.

    Built once and queried many times. With ~28k train cards, comparing each generated
    card against all of them is too slow (there is a performance test): an inverted
    index (shingle -> cards) limits the search to the cards that share some shingle.
    """

    def __init__(self, cards: list[Card], n: int = 3):
        self.cards = cards
        self.n = n
        self.names = {normalize_name(c.name) for c in cards}
        self.cards_keys = {get_key(c) for c in cards}
        self.card_shingles = [self._shingles(c) for c in cards]

        self.index = defaultdict(list)
        for i, card_shingles in enumerate(self.card_shingles):
            for shingle in card_shingles:
                self.index[shingle].append(i)

    def name_in_train(self, card: Card) -> bool:
        if not card.name:
            return False

        return normalize_name(card.name) in self.names

    def is_exact_copy(self, card: Card) -> bool:
        """Same mana_cost, type_line, pt and tokens(normalize_text(text, name)) as some
        train card. Tokens rather than the text, so that dropping the reminder text does
        not leave spacing differences ("Flying , vigilance")."""

        return get_key(card) in self.cards_keys

    def nearest(self, card: Card) -> tuple[Card | None, float]:
        """Most similar train card by text, and its similarity.

        (None, 0.0) if the card has no text or shares no shingle with train. On a tie,
        any of the tied cards is fine.
        """
        query = self._shingles(card)
        max_sim = 0.0
        card_sim = None

        if not query:
            return (None, 0.0)

        shared = Counter()

        for shingle in query:
            if shingle in self.index:
                for similar_card_index in self.index[shingle]:
                    shared[similar_card_index] += 1

        if not shared:
            return (None, 0.0)

        for shared_card_index, coincidences in shared.items():
            sim = coincidences / (
                len(query) + len(self.card_shingles[shared_card_index]) - coincidences
            )
            if sim >= max_sim:
                max_sim = sim
                card_sim = self.cards[shared_card_index]

        return (card_sim, max_sim)

    def _shingles(self, card: Card) -> set[Shingle]:
        return shingles(tokens(normalize_text(card.text, card.name)), self.n)


@dataclass
class NoveltyReport:
    total: int = 0
    name_copies: int = 0
    exact_copies: int = 0
    near_copies: int = 0  # similarity ≥ threshold (includes exact copies with text)
    # Mean similarity to the nearest card, only over the cards with text.
    mean_similarity: float = 0.0
    # The most similar ones, in descending order: (name, name in train, similarity)
    examples: list[tuple[str, str, float]] = field(default_factory=list)


def novelty(
    cards: list[Card], index: NoveltyIndex, threshold: float = 0.8, examples: int = 5
) -> NoveltyReport:

    novelty_report = NoveltyReport(total=len(cards))
    sims = []

    for card in cards:
        novelty_report.name_copies += index.name_in_train(card)
        novelty_report.exact_copies += index.is_exact_copy(card)

        train_card, sim = index.nearest(card)

        if card.text:
            sims.append(sim)

        if sim >= threshold:
            novelty_report.near_copies += 1
        if train_card:
            novelty_report.examples.append((card.name, train_card.name, sim))

    novelty_report.examples = sorted(
        novelty_report.examples, reverse=True, key=lambda x: x[2]
    )[:examples]
    novelty_report.mean_similarity = sum(sims) / len(sims) if len(sims) else 0

    return novelty_report
