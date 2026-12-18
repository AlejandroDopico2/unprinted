"""Diversidad: ¿el modelo genera variedad o repite siempre lo mismo?

La novedad compara cada carta con el train; la diversidad mira la muestra en conjunto:

- **distinct-n** (Li et al., 2016, https://arxiv.org/abs/1510.03055): n-gramas distintos
  entre n-gramas totales en el texto de reglas de toda la muestra. 1.0 = nunca repite
  una secuencia de n palabras; cerca de 0 = siempre las mismas frases.
- **repetidas dentro de la muestra**: cartas con las mismas reglas y nombres repetidos.
- **distribución frente al train**: tipo, color y coste. Un modelo puede ser variado en
  el texto y aun así generar casi solo criaturas verdes de coste 2. Se mide con la
  distancia de variación total (TV): 0 = misma distribución, 1 = no se solapan.

Distinct-n y las repeticiones dependen del tamaño de la muestra (con más cartas, más
repeticiones), así que solo se comparan muestras del mismo tamaño: `--sample` en
`mtgforge.eval.metrics`.

Los tests de `tests/test_diversity.py` son la especificación.
"""

from collections import Counter
from collections.abc import Hashable
from dataclasses import dataclass

from mtgforge.card import Card
from mtgforge.eval.novelty import get_key, normalize_name, normalize_text, tokens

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
    """Todos los n-gramas, CON repeticiones y en orden (a diferencia de `shingles`, que
    es un conjunto). Con menos de n palabras, ninguno."""
    return list(zip(*[words[i:] for i in range(n)], strict=False))


def distinct_n(texts: list[list[str]], n: int) -> float:
    """n-gramas distintos / n-gramas totales, contando todos los textos juntos. Un
    n-grama repetido en dos textos distintos cuenta como repetido. 0.0 si no hay
    ninguno."""
    unique = set()
    total = 0

    for text in texts:
        grams = ngrams(text, n)
        total += len(grams)
        unique.update(grams)

    return len(unique) / total if total else 0.0


def duplicates(items: list[Hashable]) -> int:
    """Cuántos elementos son iguales a alguno anterior: [a, b, a, a] -> 2."""
    return len(items) - len(set(items))


def type_category(card: Card) -> str:
    """Una categoría por carta, la primera que encaje en este orden: Creature, Land,
    Planeswalker, Battle, Instant, Sorcery, Artifact, Enchantment; si no, "Other".

    El orden decide los tipos múltiples: Artifact Creature cuenta como Creature y
    Artifact Land como Land.
    """
    for cat in CATEGORIES:
        if cat in card.types:
            return cat

    return "Other"


def color_category(card: Card) -> str:
    """ "W", "U", "B", "R" o "G" si es monocolor; "Multicolor" o "Colorless"."""
    if not card.colors:
        return "Colorless"

    if len(card.colors) > 1:
        return "Multicolor"

    return next(iter(card.colors))


def mana_value_bucket(card: Card) -> str:
    """ "land" para las tierras; si no, el valor de maná: "0" ... "6", o "7+"."""
    if card.is_land:
        return "land"

    return str(card.mana_value) if card.mana_value < 7 else "7+"


def distribution(values: list[Hashable]) -> dict[Hashable, float]:
    """Frecuencia relativa de cada valor (suman 1). Lista vacía -> {}."""
    counter = Counter(values)
    total = len(values)
    return {k: v / total for k, v in counter.items()}


def total_variation(p: dict, q: dict) -> float:
    """Distancia de variación total: la mitad de la suma de |p(x) - q(x)| sobre todos
    los valores de cualquiera de las dos. Lo que falta en una cuenta como 0."""
    total_keys = p.keys() | q.keys()

    return 0.5 * sum([abs(p.get(k, 0) - q.get(k, 0)) for k in total_keys])


@dataclass
class DiversityReport:
    total: int = 0
    distinct_1: float = 0.0
    distinct_2: float = 0.0
    distinct_3: float = 0.0
    # mismas reglas (coste, tipo, F/R y texto) que otra anterior
    duplicate_cards: int = 0
    duplicate_names: int = 0  # nombre normalizado igual a otro anterior
    tv_type: float = 0.0
    tv_color: float = 0.0
    tv_mana_value: float = 0.0


def diversity(cards: list[Card], reference: list[Card]) -> DiversityReport:
    """Diversidad de `cards`; las distribuciones se comparan con las de `reference`
    (el train).

    El texto de cada carta se tokeniza como en novelty (con el nombre cambiado por ~):
    si no, los nombres inflarían distinct-n. Para las cartas repetidas, la misma clave
    que la copia exacta de novelty: ¿cómo la reutilizas sin copiar el código?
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
