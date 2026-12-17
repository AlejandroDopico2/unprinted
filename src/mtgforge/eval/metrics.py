"""Métricas de calidad sobre cartas reales o generadas (por ahora, novedad).

    uv run python -m mtgforge.eval.metrics                  # referencia: split test
    uv run python -m mtgforge.eval.metrics --split val
    uv run python -m mtgforge.eval.metrics --generate 500   # mismas opciones que check

Siempre se compara contra el train, así que --split train y --split all no tienen sentido
(serían copias de sí mismas). Las cartas reales dan la referencia: el test también tiene
reimpresiones funcionales y ciclos, así que su novedad no es 100 %.
"""

import sys
from collections import Counter

from mtgforge.data.build import load_cards
from mtgforge.eval.check import generated_cards, parse_args, to_card
from mtgforge.eval.novelty import NoveltyIndex, NoveltyReport, novelty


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


def main(argv: list[str] | None = None, threshold: float = 0.8):
    args = parse_args(argv)
    if args.split in ("train", "all"):
        sys.exit(f"--split {args.split} no tiene sentido: se compara contra el train")

    train = [to_card(r) for r in load_cards(args.lang, "train")]
    index = NoveltyIndex(train)

    if args.generate:
        cards = generated_cards(args.model, args.generate, args.temperature, args.seed)
        title = f"{args.model} · T={args.temperature} · seed={args.seed}"
    else:
        cards = [to_card(r) for r in load_cards(args.lang, args.split)]
        title = f"{args.lang} · {args.split}"

    report = novelty(cards, index, threshold=threshold, examples=args.examples)
    copied = [c.name for c in cards if index.name_in_train(c)]
    print(format_novelty(report, title, threshold, copied))


if __name__ == "__main__":
    main()
