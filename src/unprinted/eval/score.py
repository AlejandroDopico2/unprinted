"""Scoring of one card, to keep the best of several (best-of-N).

The metrics (novelty, diversity, color pie) describe a set of cards; this module judges a
single one, in two steps:

1. Filter: `reject_reasons` lists why a card should not be shown (malformed, copied,
   off-color). No reasons = accepted.
2. Score: `quality` ranks the cards from 0 to 1. A good card uses phrases that exist in
   Magic (high coverage) without looking like one card in particular (low similarity).

Neither of the two is enough on its own: gibberish has similarity 0, and a copy has
coverage 1.
"""

from dataclasses import dataclass, field

from unprinted.card import Card
from unprinted.eval.colorpie import COLORS, ColorPie, off_color
from unprinted.eval.novelty import NoveltyIndex
from unprinted.eval.text import get_shingles, get_tokens
from unprinted.eval.validate import Violation, validate

# From this similarity to a train card, it is a near copy (same as in novelty()).
NEAR_COPY = 0.8
# Up to this similarity a card is as novel as it can be: being even less similar to the
# rest is not better, or gibberish would win.
NOVEL_ENOUGH = 0.5
# From this coverage a card is as coherent as it can be: 95 % of the real cards are above
# 0.67. A card with an invented mechanic among normal rules text loses nothing.
COHERENT_ENOUGH = 0.7
# With fewer words than this ("Flying, vigilance", or no text) neither the coverage nor
# the similarity mean anything: the card is simple, and gets a fixed score.
MIN_WORDS = 5
# Low, so that simple cards only win when the alternatives are bad: a few are fine.
SIMPLE_SCORE = 0.3


def is_simple(card: Card) -> bool:
    """Fewer than MIN_WORDS tokens of normalized text (reminder text does not count)."""
    return len(get_tokens(card)) < MIN_WORDS


def coverage(card: Card, index: NoveltyIndex) -> float:
    """Fraction of the shingles of the card that appear in ANY train card."""

    shingles = get_shingles(card, index.n)
    if not shingles:
        return 0.0

    return sum(s in index.index for s in shingles) / len(shingles)


def coherence_score(cov: float) -> float:
    """From coverage to a 0-1 score: grows in a straight line from 0 (coverage 0) to 1
    (COHERENT_ENOUGH), and stays at 1 from there."""
    return min(1, cov / COHERENT_ENOUGH)


def novelty_score(similarity: float) -> float:
    """From similarity to a 0-1 score: 1 up to NOVEL_ENOUGH, then falls in a straight
    line down to 0 at NEAR_COPY, and stays at 0 from there."""
    return max(0.0, min(1.0, (NEAR_COPY - similarity) / (NEAR_COPY - NOVEL_ENOUGH)))


def quality(card: Card, index: NoveltyIndex) -> float:
    """Score of the card, from 0 to 1.

    SIMPLE_SCORE for simple cards; for the rest, coherence × novelty. It is a product and
    not a mean so that both are needed: gibberish (1 in novelty) gets 0, not 0.5.
    """
    if is_simple(card):
        return SIMPLE_SCORE

    return coherence_score(coverage(card, index)) * novelty_score(
        index.nearest(card)[1]
    )


def _hard(rule: str, message: str) -> Violation:
    return Violation(rule=rule, severity="hard", message=message)


def reject_reasons(card: Card, index: NoveltyIndex, pie: ColorPie) -> list[Violation]:
    """Why the card should be discarded; empty if it is fine. In this order:

    - the "hard" violations of the validator, as they are (the "soft" ones do not count);
    - rule "novelty.name_copy": the name is in train;
    - rule "novelty.exact_copy": the rest of the card is in train;
    - rule "novelty.near_copy": similarity ≥ NEAR_COPY, unless the card is simple (there
      are many cards whose only text is "Flying") or already an exact copy;
    - rule "color_pie.off_color": some effect does not belong to its colors.

    The new ones are always "hard", and their message is for humans (the demo will show
    it).
    """
    reasons = [v for v in validate(card) if v.severity == "hard"]

    if index.name_in_train(card):
        reasons.append(
            _hard("novelty.name_copy", f'The name "{card.name}" already exists.')
        )

    if index.is_exact_copy(card):
        reasons.append(
            _hard(
                "novelty.exact_copy",
                "Same cost, type, stats and text as an existing card.",
            )
        )
    elif not is_simple(card):
        original, similarity = index.nearest(card)
        if original and similarity >= NEAR_COPY:
            reasons.append(
                _hard(
                    "novelty.near_copy",
                    f"Rules text {similarity:.0%} similar to {original.name}.",
                )
            )

    if bad := off_color(card, pie):
        colors = "".join(c for c in COLORS if c in card.colors)
        names = ", ".join(sorted(bad)).replace("_", " ")
        reasons.append(
            _hard("color_pie.off_color", f"Unusual effects for {colors}: {names}.")
        )

    return reasons


@dataclass(frozen=True)
class Candidate:
    """A card already judged."""

    card: Card
    score: float
    reasons: list[Violation] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return not self.reasons


def judge(card: Card, index: NoveltyIndex, pie: ColorPie) -> Candidate:
    """The card with its `quality` and its `reject_reasons`."""
    return Candidate(
        card, score=quality(card, index), reasons=reject_reasons(card, index, pie)
    )


def best_of(candidates: list[Candidate]) -> Candidate:
    """The best candidate: the accepted one with the highest score.

    If none is accepted, the least bad: the one with the fewest reasons and, among those,
    the highest score. On a tie, the first one. With an empty list, ValueError.
    """
    if not candidates:
        raise ValueError("best_of needs at least one candidate")

    return min(candidates, key=lambda x: (len(x.reasons), -x.score))
