"""Métricas de calidad sobre cartas reales o generadas: novedad, diversidad y color pie.

    uv run python -m mtgforge.eval.metrics                  # referencia: split test
    uv run python -m mtgforge.eval.metrics --sample 500     # 500 cartas al azar del test
    uv run python -m mtgforge.eval.metrics --generate 500   # mismas opciones que check

La diversidad depende del tamaño de la muestra: para comparar un modelo con las cartas
reales, usa el mismo número en --sample y --generate.

Siempre se compara contra el train, así que --split train y --split all no tienen sentido
(serían copias de sí mismas). Las cartas reales dan la referencia: el test también tiene
reimpresiones funcionales y ciclos, así que su novedad no es 100 %.
"""

import argparse
import random
import sys
from collections import Counter

from mtgforge.data.build import load_cards
from mtgforge.eval.check import generated_cards, parse_args, to_card
from mtgforge.eval.colorpie import ColorPieReport, color_pie, learn_pie
from mtgforge.eval.diversity import DiversityReport, diversity
from mtgforge.eval.novelty import NoveltyIndex, NoveltyReport, novelty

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
        f"Novedad · {title} · {report.total} cartas (frente al train)",
        f"  nombre copiado:            {report.name_copies:>5} ({pct(report.name_copies)})",
        f"  copia exacta:              {report.exact_copies:>5} ({pct(report.exact_copies)})",
        f"  casi copia (sim ≥ {threshold:.2f}):  {report.near_copies:>5} "
        f"({pct(report.near_copies)})",
        f"  similitud media con la más parecida: {report.mean_similarity:.3f}",
    ]
    if copied_names:
        # Las más repetidas primero: un nombre que sale varias veces está memorizado.
        counts = Counter(copied_names).most_common()
        shown = ", ".join(f"{n} ×{k}" if k > 1 else n for n, k in counts[:12])
        more = f" (+{len(counts) - 12})" if len(counts) > 12 else ""
        lines.append(f"  nombres copiados: {shown}{more}")
    if report.examples:
        lines.append("  más parecidas:")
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
            f"Diversidad · {title} · {report.total} cartas",
            f"  distinct-1/2/3 (texto):    {distinct}",
            f"  reglas repetidas:          {report.duplicate_cards:>5} "
            f"({pct(report.duplicate_cards)})",
            f"  nombres repetidos:         {report.duplicate_names:>5} "
            f"({pct(report.duplicate_names)})",
            "  distancia al train (TV; 0 = igual, 1 = sin solape):",
            f"    tipo {report.tv_type:.3f} · color {report.tv_color:.3f} · "
            f"coste {report.tv_mana_value:.3f}",
        ]
    )


def format_color_pie(report: ColorPieReport, title: str) -> str:
    def pct(n: int, total: int) -> str:
        return f"{100 * n / total:.1f} %" if total else "-"

    lines = [
        f"Color pie · {title} · {report.total} cartas",
        f"  evaluables (con color y algún efecto): {report.evaluated} "
        f"({pct(report.evaluated, report.total)})",
        f"  fuera de color: {report.off_color} "
        f"({pct(report.off_color, report.evaluated)} de las evaluables)",
    ]
    if report.by_effect:
        ranked = sorted(report.by_effect.items(), key=lambda kv: (-kv[1], kv[0]))
        lines.append("  por efecto: " + ", ".join(f"{e} {n}" for e, n in ranked))
    if report.examples:
        lines.append("  ejemplos:")
        lines += [
            f"    {name} ({colors}): {', '.join(names)}"
            for name, colors, names in report.examples
        ]
    return "\n".join(lines)


def parse_metrics_args(argv: list[str] | None) -> argparse.Namespace:
    """Las opciones de check, más --sample (solo con cartas reales)."""
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--sample", type=int, metavar="N")
    known, rest = extra.parse_known_args(argv)
    args = parse_args(rest)
    args.sample = known.sample
    if args.split in ("train", "all"):
        sys.exit(f"--split {args.split} no tiene sentido: se compara contra el train")
    if args.sample is not None and (args.generate or args.sample <= 0):
        sys.exit(
            "--sample N (N > 0) solo vale con cartas reales; con --generate ya eliges N"
        )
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
                sys.exit(f"--sample {args.sample}: el split solo tiene {len(cards)}")
            cards = random.Random(SAMPLE_SEED).sample(cards, args.sample)
            title += f" (muestra de {args.sample})"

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
