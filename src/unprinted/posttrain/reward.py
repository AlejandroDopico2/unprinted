"""Shared reward function for post-training (RFT, DPO, and GRPO).

Combines the deterministic filter + quality score (`eval/score.py`) with the learned
real-vs-generated discriminator (`discriminator/train.py`) so all three post-training
methods optimize the exact same objective:

- Accepted cards: `quality(card) * P(real | card)` in `[0, 1]`.
- Rejected cards: `-rejection_penalty * len(reasons)` (`0.0` by default; set > 0 in
  GRPO if you want to distinguish 1 violation from several).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from unprinted.card import Card
from unprinted.data.format import text_to_card
from unprinted.eval.colorpie import ColorPie
from unprinted.eval.novelty import NoveltyIndex
from unprinted.eval.score import judge
from unprinted.eval.validate import Violation
from unprinted.paths import MODELS_DIR

DEFAULT_DISCRIMINATOR = MODELS_DIR / "discriminator_en"
DiscriminatorFn = Callable[[Sequence[Card]], list[float]]


@dataclass(frozen=True)
class ScoredCard:
    """A generated card with all intermediate signals and its final scalar reward."""

    card: Card
    raw: str
    accepted: bool
    reasons: list[Violation] = field(default_factory=list)
    quality: float = 0.0
    p_real: float = 0.0
    reward: float = 0.0


def compute_reward(
    accepted: bool,
    quality: float,
    p_real: float,
    *,
    n_reasons: int = 0,
    rejection_penalty: float = 0.0,
) -> float:
    """Scalar reward for one card.

    - If `accepted`: returns `quality * p_real`.
    - If not `accepted`: returns `-rejection_penalty * n_reasons` (0.0 when
      `rejection_penalty == 0.0`).
    """
    if accepted:
        return quality * p_real
    else:
        return -rejection_penalty * n_reasons


def score_batch(
    raw_texts: Sequence[str],
    *,
    index: NoveltyIndex,
    pie: ColorPie,
    discriminator: DiscriminatorFn,
    rejection_penalty: float = 0.0,
) -> list[ScoredCard]:
    """Parse, filter, score, and compute rewards for a batch of raw card strings.

    - Returns `[]` without calling `discriminator` when `raw_texts` is empty.
    - Parses each string with `Card.from_dict(text_to_card(raw))`.
    - Judges each card with `eval.score.judge(card, index, pie)`.
    - Calls `discriminator(cards)` once for the whole batch to get `p_real` values.
    - Computes each card's scalar reward with `compute_reward` and returns `ScoredCard`
      objects preserving input order.
    """
    if not raw_texts:
        return []

    cards = [Card.from_dict(text_to_card(raw)) for raw in raw_texts]
    candidates = [judge(card, index, pie) for card in cards]
    scores = discriminator([c.card for c in candidates])

    scored = []

    for card, raw, candidate, score in zip(
        cards, raw_texts, candidates, scores, strict=True
    ):
        scored_card = ScoredCard(
            card=card,
            raw=raw,
            accepted=candidate.accepted,
            reasons=candidate.reasons,
            quality=candidate.score,
            p_real=score,
            reward=compute_reward(
                candidate.accepted,
                candidate.score,
                score,
                n_reasons=len(candidate.reasons),
                rejection_penalty=rejection_penalty,
            ),
        )
        scored.append(scored_card)

    return scored


def load_reward_fn(
    discriminator_dir: Path | str = DEFAULT_DISCRIMINATOR,
    *,
    batch_size: int = 64,
    rejection_penalty: float = 0.0,
) -> Callable[[Sequence[str]], list[ScoredCard]]:
    """Load NoveltyIndex, ColorPie, and discriminator once; return a batch scorer."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from unprinted.data.build import load_cards
    from unprinted.discriminator.train import score_cards
    from unprinted.eval.check import to_card
    from unprinted.eval.colorpie import learn_pie

    train = [to_card(r) for r in load_cards("en", "train")]
    index = NoveltyIndex(train)
    pie = learn_pie(train)

    disc_tok = AutoTokenizer.from_pretrained(discriminator_dir)
    disc_model = AutoModelForSequenceClassification.from_pretrained(
        discriminator_dir, device_map="auto"
    ).eval()

    def _disc(cards: Sequence[Card]) -> list[float]:
        return score_cards(cards, disc_model, disc_tok, batch_size=batch_size)

    def _score(raw_texts: Sequence[str]) -> list[ScoredCard]:
        return score_batch(
            raw_texts,
            index=index,
            pie=pie,
            discriminator=_disc,
            rejection_penalty=rejection_penalty,
        )

    return _score
