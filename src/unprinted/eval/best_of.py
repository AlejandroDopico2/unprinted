"""Does best-of-N help? Same metrics as always, for several values of N.

    uv run python -m unprinted.eval.best_of                      # 100 cards, N = 1, 4, 8
    uv run python -m unprinted.eval.best_of --cards 200 --n 1 16 --temperature 1.2

It generates cards × max(N) cards once and splits them into groups: for each N, the best
of the first N of every group is kept. N = 1 is the model as it is.

Copies and off-color cards go down by construction (they are what the filter removes).
What has to be watched is the diversity: always choosing "the best" can narrow the
variety. It depends on the sample size, so only compare runs with the same --cards.
"""

import argparse
from collections import Counter

from unprinted.card import Card
from unprinted.data.build import load_cards
from unprinted.eval.check import DEFAULT_MODEL, generated_cards, one_line, to_card
from unprinted.eval.colorpie import color_pie, learn_pie
from unprinted.eval.diversity import diversity
from unprinted.eval.metrics import format_color_pie, format_diversity, format_novelty
from unprinted.eval.novelty import NoveltyIndex, novelty
from unprinted.eval.score import NEAR_COPY, Candidate, best_of, is_simple, judge


def pick(pool: list[Candidate], group_size: int, n: int) -> list[Candidate]:
    """The best of the first `n` candidates of each group of `group_size`."""
    return [best_of(pool[i : i + n]) for i in range(0, len(pool), group_size)]


def format_pool(pool: list[Candidate]) -> str:
    accepted = sum(c.accepted for c in pool)
    reasons = Counter(r.rule for c in pool for r in c.reasons)
    lines = [
        f"Filter · {len(pool)} generated cards",
        f"  accepted: {accepted} ({100 * accepted / len(pool):.1f} %)",
    ]
    lines += [f"  {n:>5}  {rule}" for rule, n in reasons.most_common()]
    return "\n".join(lines)


def format_picked(picked: list[Candidate]) -> str:
    total = len(picked)
    failed = sum(not c.accepted for c in picked)
    simple = sum(is_simple(c.card) for c in picked)
    return (
        f"Picked · {total} cards · mean score {sum(c.score for c in picked) / total:.3f}\n"
        f"  none accepted (least bad): {failed} ({100 * failed / total:.1f} %)\n"
        f"  simple cards: {simple} ({100 * simple / total:.1f} %)"
    )


def format_examples(picked: list[Candidate], k: int) -> str:
    lines = [f"Examples (first {k}):"]
    for c in picked[:k]:
        card = c.card
        why = f"  [{', '.join(r.rule for r in c.reasons)}]" if c.reasons else ""
        lines.append(f"  {c.score:.2f}  {card.name} {card.mana_cost}{why}")
        lines.append(f"        {card.type_line} {card.pt} | {one_line(card.text)}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--cards", type=int, default=100, help="Cards to keep")
    parser.add_argument("--n", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Model folder")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args(argv)
    if args.cards <= 0 or min(args.n) <= 0:
        parser.error("--cards and --n must be greater than 0")
    return args


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    train: list[Card] = [to_card(r) for r in load_cards("en", "train")]
    index, pie = NoveltyIndex(train), learn_pie(train)

    group_size = max(args.n)
    cards = generated_cards(
        args.model, args.cards * group_size, args.temperature, args.seed
    )
    pool = [judge(c, index, pie) for c in cards]
    print(format_pool(pool))

    for n in sorted(set(args.n)):
        picked = pick(pool, group_size, n)
        kept = [c.card for c in picked]
        title = f"best of {n} · T={args.temperature}"
        print(f"\n{'=' * 20} {title} {'=' * 20}")
        print(format_picked(picked))
        print(format_novelty(novelty(kept, index, NEAR_COPY, 0), title, NEAR_COPY))
        print(format_diversity(diversity(kept, reference=train), title))
        print(format_color_pie(color_pie(kept, pie, examples=0), title))
        print(format_examples(picked, args.examples))


if __name__ == "__main__":
    main()
