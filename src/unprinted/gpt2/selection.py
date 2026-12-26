"""Best-of-N on top of the constrained generator: several cards per card shown.

    uv run python -m unprinted.gpt2.selection -n 3
    uv run python -m unprinted.gpt2.selection -n 2 --colors WU --type Creature
    uv run python -m unprinted.gpt2.selection -n 1 --name "Lightning Bolt"

ConstrainedGenerator knows what the user asks for (colors, type...) and eval.score knows
what a good card is; here they are put together. English only, like the scoring.
"""

import argparse
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

from unprinted.card import Card
from unprinted.eval.colorpie import ColorPie, learn_pie
from unprinted.eval.novelty import NoveltyIndex
from unprinted.eval.score import Candidate, best_of, judge
from unprinted.gpt2.constrained import (
    CardConstraints,
    ConstrainedGenerator,
    GeneratedCard,
)

CardScorer = Callable[[list[Card]], list[float]]


@dataclass(frozen=True)
class Selection:
    """A chosen card and the ones it was chosen from."""

    generated: GeneratedCard  # the chosen one, as it came out of the generator
    verdict: Candidate  # its score and, if no card was accepted, its reasons
    others: list[Candidate]  # the rest of the group, in the order they were generated


def judge_request(
    card: Card, constraints: CardConstraints, index: NoveltyIndex, pie: ColorPie
) -> Candidate:
    """Like `judge`, but if the user asked for a name (`constraints.name`), the reason
    "novelty.name_copy" does not count: the user chose it, not the model. The rest of
    the reasons still count."""
    candidate = judge(card, index, pie)

    if constraints.name:
        return dataclasses.replace(
            candidate,
            reasons=[v for v in candidate.reasons if v.rule != "novelty.name_copy"],
        )
    else:
        return candidate


def deal(pool: list[GeneratedCard], n: int) -> list[list[GeneratedCard]]:
    """Splits the pool into `n` groups, like dealing a deck of cards among n players:
    one for each, and start again. With 7 cards and n=3: [0, 3, 6], [1, 4], [2, 5].

    So, with at least n cards in the pool, no group is left empty.
    """
    return [pool[i::n] for i in range(n)]


def select(
    group: list[GeneratedCard],
    constraints: CardConstraints,
    index: NoveltyIndex,
    pie: ColorPie,
    scorer: CardScorer | None = None,
) -> Selection:
    """Judges the cards of a group (`judge_request`) and chooses the best (`best_of`).

    When `scorer` is given (e.g. the real/generated discriminator), each candidate's score
    is multiplied by its `scorer` value in a single batch call.
    GeneratedCard.card is a dict and the scoring works with Card: Card.from_dict.
    """
    candidates = [
        judge_request(Card.from_dict(c.card), constraints, index, pie) for c in group
    ]
    if scorer is not None:
        extra = scorer([c.card for c in candidates])
        candidates = [
            dataclasses.replace(c, score=c.score * s)
            for c, s in zip(candidates, extra, strict=True)
        ]
    best = best_of(candidates)
    i = candidates.index(best)
    return Selection(
        group[i], verdict=best, others=candidates[:i] + candidates[i + 1 :]
    )


class BestOfGenerator:
    """Same `generate` as ConstrainedGenerator, but each card is the best of several."""

    def __init__(
        self,
        generator: ConstrainedGenerator,
        index: NoveltyIndex,
        pie: ColorPie,
        candidates: int = 4,
        scorer: CardScorer | None = None,
    ):
        self.generator = generator
        self.index = index
        self.pie = pie
        self.candidates = candidates  # N: cards generated for each card shown
        self.scorer = scorer

    @classmethod
    def from_train(
        cls,
        generator: ConstrainedGenerator,
        candidates: int = 4,
        scorer: CardScorer | None = None,
    ):
        """With the index and the color pie of the train split (it takes a few
        seconds: better do it only once)."""
        from unprinted.data.build import load_cards
        from unprinted.eval.check import to_card

        train = [to_card(r) for r in load_cards("en", "train")]
        return cls(
            generator, NoveltyIndex(train), learn_pie(train), candidates, scorer=scorer
        )

    def generate(
        self, constraints: CardConstraints, n: int = 3, temperature: float = 1.0
    ) -> list[Selection]:
        """`n` cards, each one the best of its group.

        1. Ask the generator for a pool of n × candidates cards. If few free cards
           satisfy the constraints, it completes the pool with forced ones by itself.
        2. `deal` it into n groups and `select` from each one.
        """
        pool = self.generator.generate(constraints, n * self.candidates, temperature)
        return [
            select(g, constraints, self.index, self.pie, scorer=self.scorer)
            for g in deal(pool, n)
        ]


# --- Command line (done) ------------------------------------------------------------


def format_selection(selection: Selection) -> str:
    from unprinted.gpt2.generate import format_card

    verdict = selection.verdict
    lines = [format_card(selection.generated.card)]
    lines.append(
        f"→ score {verdict.score:.2f}, chosen among {len(selection.others) + 1}"
    )
    lines += [f"  warning: {r.message}" for r in verdict.reasons]
    for other in selection.others:
        why = " ".join(r.message for r in other.reasons) or "accepted"
        lines.append(f"    {other.score:.2f}  {other.card.name}: {why}")
    return "\n".join(lines)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-n", type=int, default=3, help="Cards to show")
    parser.add_argument(
        "--candidates", type=int, default=4, help="Cards per card shown"
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--model", help="Model folder")
    parser.add_argument("--name", default="")
    parser.add_argument("--colors", help='"WU"; "" for colorless. Default: any')
    parser.add_argument("--type", default="", help="Creature, Instant...")
    parser.add_argument("--subtype", default="")
    parser.add_argument(
        "--discriminator",
        nargs="?",
        const="models/discriminator_en",
        default=None,
        help="Optional discriminator checkpoint folder to multiply into the score",
    )
    args = parser.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from unprinted.eval.check import DEFAULT_MODEL

    model_dir = args.model or str(DEFAULT_MODEL)
    generator = ConstrainedGenerator(
        AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto").eval(),
        AutoTokenizer.from_pretrained(model_dir),
    )
    scorer = None
    if args.discriminator:
        from transformers import AutoModelForSequenceClassification

        from unprinted.discriminator.train import score_cards

        disc_tok = AutoTokenizer.from_pretrained(args.discriminator)
        disc_model = AutoModelForSequenceClassification.from_pretrained(
            args.discriminator, device_map="auto"
        ).eval()

        def scorer(cards: list[Card]) -> list[float]:
            return score_cards(cards, disc_model, disc_tok)

    constraints = CardConstraints(
        name=args.name,
        colors=None if args.colors is None else set(args.colors.upper()),
        card_type=args.type,
        subtype=args.subtype,
    )
    best_of_n = BestOfGenerator.from_train(generator, args.candidates, scorer=scorer)
    for selection in best_of_n.generate(constraints, args.n, args.temperature):
        print(format_selection(selection))
        print("-" * 60)


if __name__ == "__main__":
    main()
