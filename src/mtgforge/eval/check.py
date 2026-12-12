"""Pasa cartas por el validador e imprime el resumen por regla.

Las cartas salen de un split del dataset o las genera un modelo:

    uv run python -m mtgforge.eval.check                 # split test
    uv run python -m mtgforge.eval.check --split train --examples 5
    uv run python -m mtgforge.eval.check --generate 500
    uv run python -m mtgforge.eval.check --generate 500 --model models/gpt2_cards_en_v1

Con cartas reales las infracciones hard deberían ser ~0 %: si una regla salta mucho,
la regla está mal planteada (o hay basura en los datos). Para comparar modelos, usa
el mismo --generate, --temperature y --seed.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from mtgforge.card import Card
from mtgforge.data.build import load_cards
from mtgforge.data.format import END, card_to_text, text_to_card
from mtgforge.eval.validate import Violation, validate
from mtgforge.paths import MODELS_DIR

DEFAULT_MODEL = MODELS_DIR / "gpt2_cards_en"


def to_card(record: dict) -> Card:
    """Registro del dataset -> Card, por el mismo camino que una carta generada."""
    return card_from_text(card_to_text(record))


def card_from_text(text: str) -> Card:
    """Texto serializado (p. ej. generado por el modelo) -> Card."""
    return Card.from_dict(text_to_card(text))


@dataclass
class Report:
    title: str
    total: int = 0
    with_hard: int = 0
    with_any: int = 0
    # (severidad, regla) -> cartas que la incumplen (nombre, mensaje)
    by_rule: dict[tuple[str, str], list[tuple[str, str]]] = field(
        default_factory=lambda: defaultdict(list)
    )

    def add(self, card: Card, violations: list[Violation]):
        self.total += 1
        self.with_any += bool(violations)
        self.with_hard += any(v.severity == "hard" for v in violations)
        # Una carta cuenta una vez por regla aunque la incumpla varias veces.
        for key in dict.fromkeys((v.severity, v.rule) for v in violations):
            message = next(v.message for v in violations if (v.severity, v.rule) == key)
            self.by_rule[key].append((card.name or "(sin nombre)", message))

    def pct(self, n: int) -> str:
        return f"{100 * n / self.total:.2f} %" if self.total else "-"

    def format(self, examples: int = 3) -> str:
        lines = [
            f"{self.title} · {self.total} cartas",
            f"  con alguna infracción hard: {self.with_hard} ({self.pct(self.with_hard)})",
            f"  con alguna infracción:      {self.with_any} ({self.pct(self.with_any)})",
        ]
        if not self.by_rule:
            return "\n".join(lines)
        width = max(len(rule) for _, rule in self.by_rule)
        lines += [
            "",
            f"  {'sev.':<5} {'regla':<{width}} {'cartas':>7} {'%':>8}   ejemplos",
        ]
        # Primero las hard, y dentro de cada severidad, las más frecuentes.
        order = sorted(
            self.by_rule, key=lambda k: (k[0] != "hard", -len(self.by_rule[k]))
        )
        for severity, rule in order:
            hits = self.by_rule[(severity, rule)]
            names = ", ".join(name for name, _ in hits[:examples])
            more = f" (+{len(hits) - examples})" if len(hits) > examples else ""
            lines.append(
                f"  {severity:<5} {rule:<{width}} {len(hits):>7} {self.pct(len(hits)):>8}"
                f"   {names}{more}"
            )
            lines.append(
                f"  {'':<5} {'':<{width}} {'':>7} {'':>8}   ↳ {one_line(hits[0][1])}"
            )
        return "\n".join(lines)


def generated_cards(
    model_dir: str,
    n: int,
    temperature: float,
    seed: int,
    batch_size: int = 64,
    max_new_tokens: int = 256,
) -> list[Card]:
    """Genera `n` cartas sin prompt (desde <START>) y las devuelve como Card.

    - Por lotes de `batch_size`: generar todas a la vez no cabe en la GPU (la KV cache
      ocupa ~19 MB por secuencia) y cada lote espera a su secuencia más larga.
    - La semilla se fija una vez, antes del bucle. Con la misma semilla, n y batch_size
      salen las mismas cartas; cambiar batch_size cambia las cartas.
    - Las truncadas (sin <END>, llegaron a max_new_tokens) se validan igual, pero se
      cuentan y se avisa: suelen ser bucles de texto repetido.
    """
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mtgforge.gpt2.generate import generate_cards

    transformers.set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto")

    cards, truncated = [], 0
    while len(cards) < n:
        k = min(batch_size, n - len(cards))
        texts = generate_cards(
            model,
            tokenizer,
            n=k,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        for text in texts:
            truncated += END not in text
            cards.append(card_from_text(text))

    print(f"Truncadas (sin {END}): {truncated} de {n} ({100 * truncated / n:.1f} %)")
    return cards


def one_line(text: str, width: int = 110) -> str:
    """Mensajes en una línea y acotados: las cartas generadas pueden traer texto
    de reglas metido en otros campos (con saltos de línea)."""
    text = " ⏎ ".join(line.strip() for line in text.splitlines() if line.strip())
    return text if len(text) <= width else text[: width - 1] + "…"


def check(cards: list[Card], title: str) -> Report:
    report = Report(title)
    for card in cards:
        report.add(card, validate(card))
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--lang", default="en")
    parser.add_argument("--examples", type=int, default=3, help="Ejemplos por regla")

    # De dónde salen las cartas: un split del dataset o un modelo (no las dos cosas).
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        help="Cartas reales de este split (por defecto, test)",
    )
    source.add_argument(
        "--generate", type=int, metavar="N", help="Genera N cartas con --model"
    )

    gen = parser.add_argument_group("generación (solo con --generate)")
    gen.add_argument("--model", default=str(DEFAULT_MODEL), help="Carpeta del modelo")
    gen.add_argument("--temperature", type=float, default=0.8)
    gen.add_argument("--seed", type=int, default=0)

    args = parser.parse_args(argv)
    if args.generate is None:
        args.split = args.split or "test"
        # Avisar en vez de ignorar en silencio las opciones de generación.
        defaults = {"model": str(DEFAULT_MODEL), "temperature": 0.8, "seed": 0}
        ignored = [k for k, v in defaults.items() if getattr(args, k) != v]
        if ignored:
            parser.error(f"--{', --'.join(ignored)} solo tiene sentido con --generate")
    elif args.generate <= 0:
        parser.error("--generate tiene que ser mayor que 0")
    return args


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.generate:
        cards = generated_cards(args.model, args.generate, args.temperature, args.seed)
        title = f"{Path(args.model).name} · T={args.temperature} · seed={args.seed}"
    else:
        split = None if args.split == "all" else args.split
        cards = [to_card(r) for r in load_cards(args.lang, split)]
        title = f"{args.lang} · {args.split}"
    print(check(cards, title).format(args.examples))


if __name__ == "__main__":
    main()
