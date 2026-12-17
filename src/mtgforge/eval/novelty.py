"""Novedad: ¿las cartas generadas son nuevas o copias (casi) literales del train?

Tres niveles, de más a menos estricto:

- **nombre copiado**: el nombre ya existe en el train (sin distinguir mayúsculas ni
  espacios).
- **copia exacta**: mismo coste, misma línea de tipo, misma F/R y las mismas palabras
  de reglas (tokens) que una carta del train, aunque se llame distinto. Así se detecta también una criatura
  vanilla calcada (texto vacío).
- **casi copia**: la carta del train más parecida tiene una similitud de texto ≥ umbral.
  La similitud es la de Jaccard entre los conjuntos de n-gramas de palabras (shingles).

Los tests de `tests/test_novelty.py` son la especificación. Para lanzarlo sobre cartas
reales o generadas: `uv run python -m mtgforge.eval.metrics`.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from mtgforge.card import Card
from mtgforge.data.format import replace_self_references

Shingle = tuple[str, ...]

# Un símbolo entre llaves ({t}, {2/w}) o una palabra que admite ~ + - / ' ("+1/+1",
# "can't"). Lo demás (, . : —) no encaja en ninguna alternativa y findall lo salta.
TOKEN = re.compile(r"\{[^}]+\}|[\w~+\-/']+")


def normalize_name(name: str) -> str:
    """Minúsculas (casefold) y espacios colapsados, sin espacios en los extremos."""
    return " ".join(name.split()).casefold()


def normalize_text(text: str, name: str = "") -> str:
    """Texto de reglas comparable entre cartas:

    - las referencias a la propia carta pasan a "~" (Card.text trae el nombre real:
      text_to_card deshace el "~"). Ya hay una función para esto en data/format.py;
    - sin reminder text (lo que va entre paréntesis);
    - en minúsculas y con espacios y saltos de línea colapsados a un espacio.
    """
    text = replace_self_references(text, name)
    text = re.sub(r"\([^)]*\)", " ", text)
    return normalize_name(text)


def tokens(text: str) -> list[str]:
    """Palabras del texto normalizado. Un símbolo entre llaves ({T}, {2/W}) es un token;
    "+1/+1", "-2/-2" y "can't" también. La puntuación (, . : —) no forma parte de ningún
    token."""
    return TOKEN.findall(text)


def shingles(words: list[str], n: int = 3) -> set[Shingle]:
    """n-gramas de palabras consecutivas. Con menos de n palabras (pero alguna), el
    único shingle es la secuencia entera; sin palabras, el conjunto vacío."""
    if not words:
        return set()

    if len(words) <= n:
        return {tuple(words)}

    return set(zip(*[words[i:] for i in range(n)], strict=False))


def jaccard(a: set, b: set) -> float:
    """|a ∩ b| / |a u b|. Dos conjuntos vacíos dan 0.0 (no hay nada que comparar)."""
    if not a or not b:
        return 0.0

    intersec = a.intersection(b)
    return len(intersec) / (len(a) + len(b) - len(intersec))


class NoveltyIndex:
    """Índice de las cartas del train para buscar copias.

    Se construye una vez y se consulta muchas veces: con ~28k cartas en el train, comparar
    cada carta generada contra todas por fuerza bruta es demasiado lento (hay un test de
    rendimiento). Pista: ¿qué cartas pueden tener similitud > 0 con una consulta?
    """

    def __init__(self, cards: list[Card], n: int = 3):
        self.cards = cards
        self.n = n
        self.names = {normalize_name(c.name) for c in cards}
        self.cards_keys = {self._get_key(c) for c in cards}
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
        """Mismo mana_cost, type_line, pt y tokens(normalize_text(text, name)) que alguna
        carta del train. Tokens y no el texto, para que quitar el reminder text no deje
        diferencias de espacios ("Flying , vigilance")."""

        return self._get_key(card) in self.cards_keys

    def nearest(self, card: Card) -> tuple[Card | None, float]:
        """Carta del train más parecida por texto y su similitud.

        (None, 0.0) si la carta no tiene texto o no comparte ningún shingle con el train.
        Con empate, cualquiera de las empatadas vale.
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

    def _get_key(self, card: Card) -> tuple:
        return (
            card.mana_cost,
            card.type_line,
            card.pt,
            tuple(tokens(normalize_text(card.text, card.name))),
        )


@dataclass
class NoveltyReport:
    total: int = 0
    name_copies: int = 0
    exact_copies: int = 0
    near_copies: int = 0  # similitud ≥ umbral (incluye las copias exactas con texto)
    # Media de la similitud con la más parecida, solo sobre las cartas con texto.
    mean_similarity: float = 0.0
    # Las más parecidas, de mayor a menor similitud: (nombre, nombre en train, similitud)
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
