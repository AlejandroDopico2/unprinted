"""Quality metrics on real or generated cards: novelty, diversity and color pie.

    uv run python -m unprinted.eval.metrics                  # reference: test split
    uv run python -m unprinted.eval.metrics --sample 500     # 500 random test cards
    uv run python -m unprinted.eval.metrics --generate 500   # same options as check

Diversity depends on the sample size: to compare a model with the real cards, use the
same number in --sample and --generate.

Cards are always compared against the train split, so --split train and --split all make
no sense (they would be copies of themselves). The real cards set the reference: the test
split also has functional reprints and cycles, so its novelty is not 100 %.
"""

import argparse
import random
import sys
from collections import Counter

from unprinted.data.build import load_cards
from unprinted.eval.check import generated_cards, parse_args, to_card
from unprinted.eval.colorpie import ColorPieReport, color_pie, learn_pie
from unprinted.eval.diversity import DiversityReport, diversity
from unprinted.eval.novelty import NoveltyIndex, NoveltyReport, novelty

SAMPLE_SEED = 0


def format_novelty(
    report: NoveltyReport,
    title: str,
    threshold: float,
    copied_names: list[str] | None = None,
) -> str:
    def pct(n: int) -> str:
        return f"{100 * n / report.total:.1f} %" if report.total else "-"

    lines = [
        f"Novelty · {title} · {report.total} cards (vs. train)",
        f"  copied name:               {report.name_copies:>5} ({pct(report.name_copies)})",
        f"  exact copy:                {report.exact_copies:>5} ({pct(report.exact_copies)})",
        f"  near copy (sim ≥ {threshold:.2f}):    {report.near_copies:>5} "
        f"({pct(report.near_copies)})",
        f"  mean similarity to the nearest: {report.mean_similarity:.3f}",
    ]
    if copied_names:
        # Most repeated first: a name that comes up several times is memorized.
        counts = Counter(copied_names).most_common()
        shown = ", ".join(f"{n} ×{k}" if k > 1 else n for n, k in counts[:12])
        more = f" (+{len(counts) - 12})" if len(counts) > 12 else ""
        lines.append(f"  copied names: {shown}{more}")
    if report.examples:
        lines.append("  most similar:")
        lines += [
            f"    {sim:.2f}  {name}  ≈  {train_name}"
            for name, train_name, sim in report.examples
        ]
    return "\n".join(lines)


def format_diversity(report: DiversityReport, title: str) -> str:
    def pct(n: int) -> str:
        return f"{100 * n / report.total:.1f} %" if report.total else "-"

    distinct = " / ".join(
        f"{d:.3f}" for d in (report.distinct_1, report.distinct_2, report.distinct_3)
    )
    return "\n".join(
        [
            f"Diversity · {title} · {report.total} cards",
            f"  distinct-1/2/3 (text):     {distinct}",
            f"  repeated rules:            {report.duplicate_cards:>5} "
            f"({pct(report.duplicate_cards)})",
            f"  repeated names:            {report.duplicate_names:>5} "
            f"({pct(report.duplicate_names)})",
            "  distance to train (TV; 0 = same, 1 = no overlap):",
            f"    type {report.tv_type:.3f} · color {report.tv_color:.3f} · "
            f"cost {report.tv_mana_value:.3f}",
        ]
    )


def format_color_pie(report: ColorPieReport, title: str) -> str:
    def pct(n: int, total: int) -> str:
        return f"{100 * n / total:.1f} %" if total else "-"

    lines = [
        f"Color pie · {title} · {report.total} cards",
        f"  evaluable (with a color and a known effect): {report.evaluated} "
        f"({pct(report.evaluated, report.total)})",
        f"  off-color: {report.off_color} "
        f"({pct(report.off_color, report.evaluated)} of the evaluable)",
    ]
    if report.by_effect:
        ranked = sorted(report.by_effect.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.append("  by effect: " + ", ".join(f"{e} {n}" for e, n in ranked))
    if report.examples:
        lines.append("  examples:")
        lines += [
            f"    {name} ({colors}): {', '.join(names)}"
            for name, colors, names in report.examples
        ]
    return "\n".join(lines)


def parse_metrics_args(argv: list[str] | None) -> argparse.Namespace:
    """The options of check, plus --sample (only with real cards)."""
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--sample", type=int, metavar="N")
    known, rest = extra.parse_known_args(argv)
    args = parse_args(rest)
    args.sample = known.sample
    if args.split in ("train", "all"):
        sys.exit(
            f"--split {args.split} makes no sense: cards are compared against train"
        )
    if args.sample is not None and (args.generate or args.sample <= 0):
        sys.exit("--sample N (N > 0) is only for real cards; --generate already sets N")
    return args


def main(argv: list[str] | None = None, threshold: float = 0.8):
    args = parse_metrics_args(argv)

    train = [to_card(r) for r in load_cards(args.lang, "train")]
    index = NoveltyIndex(train)

    if args.generate:
        cards = generated_cards(args.model, args.generate, args.temperature, args.seed)
        title = f"{args.model} · T={args.temperature} · seed={args.seed}"
    else:
        cards = [to_card(r) for r in load_cards(args.lang, args.split)]
        title = f"{args.lang} · {args.split}"
        if args.sample:
            if args.sample > len(cards):
                sys.exit(f"--sample {args.sample}: the split only has {len(cards)}")
            cards = random.Random(SAMPLE_SEED).sample(cards, args.sample)
            title += f" (sample of {args.sample})"

    report = novelty(cards, index, threshold=threshold, examples=args.examples)
    copied = [c.name for c in cards if index.name_in_train(c)]
    print(format_novelty(report, title, threshold, copied))
    print()
    print(format_diversity(diversity(cards, reference=train), title))
    print()
    pie_report = color_pie(cards, learn_pie(train), examples=args.examples)
    print(format_color_pie(pie_report, title))


if __name__ == "__main__":
    main()
