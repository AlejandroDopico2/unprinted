"""Generación de cartas con restricciones opcionales (nombre, colores, tipo, rareza...).

Funciona en cualquier idioma de mtgforge.lang (el de las cartas que genera el modelo).

GPT-2 genera de izquierda a derecha y los campos van en orden fijo (nombre, coste,
tipo, texto, rareza), así que no basta con ponerle un prefijo. Se combinan dos
estrategias:

1. Muestreo libre + filtrado: se generan cartas completas por lotes y se quedan las
   que cumplen las restricciones. Son las más coherentes, porque el modelo escribe el
   nombre "sabiendo" el resto de la carta.
2. Generación forzada campo a campo, si el filtrado no da suficientes: en cada campo
   se inserta lo que pide el usuario (o se elige entre varios candidatos uno que
   cumpla) y el modelo continúa a partir de ahí.
"""

import random
import re
from dataclasses import dataclass

from mtgforge.data.format import END, FIELDS, START, text_to_card
from mtgforge.lang import DEFAULT_LANG, get_language

COLOR_ORDER = "WUBRG"
RARITIES = ["common", "uncommon", "rare", "mythic"]

_SYMBOL = re.compile(r"\{([^}]+)\}")


def cost_colors(cost: str) -> set[str]:
    """Colores de un coste de maná, incluidos los híbridos ({G/W} -> {G, W})."""
    return {
        c for sym in _SYMBOL.findall(cost) for c in sym.split("/") if c in COLOR_ORDER
    }


def mana_value(cost: str) -> int:
    total = 0
    for sym in _SYMBOL.findall(cost):
        first = sym.split("/")[0]
        if first.isdigit():
            total += int(first)
        elif first not in ("X", "Y", "Z"):
            total += 1
    return total


def card_types(lang: str = DEFAULT_LANG) -> list[str]:
    """Tipos de carta en el idioma `lang`, para elegir en la demo."""
    return list(get_language(lang).card_types.values())


def land_colors(text: str, lang: str = DEFAULT_LANG) -> set[str]:
    """Colores del maná que produce una tierra ("{T}: Add {R} or {G}.")."""
    clauses = get_language(lang).add_mana.findall(text)
    return {c for clause in clauses for c in cost_colors(clause)}


def split_type_line(type_line: str) -> tuple[str, str]:
    main, _, sub = re.sub(r"\s+-\s+", " — ", type_line).partition("—")
    return main.strip(), sub.strip()


def is_land(type_line: str, lang: str = DEFAULT_LANG) -> bool:
    land = get_language(lang).card_type("Land").casefold()
    return land in split_type_line(type_line.casefold())[0]


@dataclass
class CardConstraints:
    name: str = ""
    # None = cualquier color; set() = incolora.
    colors: set[str] | None = None
    mana_value: int | None = None
    card_type: str = ""
    subtype: str = ""
    rarity: str = ""
    # Idioma de las cartas: el de card_type, subtype y el texto generado.
    lang: str = DEFAULT_LANG

    def __post_init__(self):
        if self.subtype and not self.card_type:
            self.card_type = get_language(self.lang).card_type("Creature")

    def is_empty(self) -> bool:
        return self == CardConstraints(lang=self.lang)

    def wants_land(self) -> bool:
        return is_land(self.card_type, self.lang)

    def type_ok(self, type_line: str) -> bool:
        main, sub = split_type_line(type_line.casefold())
        return self.card_type.casefold() in main and self.subtype.casefold() in sub

    def cost_ok(self, cost: str) -> bool:
        if self.mana_value is not None and mana_value(cost) != self.mana_value:
            return False
        return self.colors is None or cost_colors(cost) == self.colors

    def matches(self, card: dict) -> bool:
        if not card.get("name") or not card.get("type_line"):
            return False
        if is_land(card["type_line"], self.lang):
            # Las tierras no tienen coste: su color es el del maná que producen.
            colors_ok = (
                self.colors is None
                or land_colors(card.get("text", ""), self.lang) == self.colors
            )
            cost_ok = colors_ok and self.mana_value in (None, 0)
        else:
            cost_ok = self.cost_ok(card.get("mana_cost", ""))
        return (
            (not self.name or card["name"] == self.name)
            and self.type_ok(card["type_line"])
            and cost_ok
            and (not self.rarity or card.get("rarity") == self.rarity)
        )

    def fallback_cost(self) -> str:
        """Un coste que cumple las restricciones, por si el modelo no propone ninguno."""
        colors = [c for c in COLOR_ORDER if c in (self.colors or set())]
        if self.mana_value is not None:
            target = self.mana_value
        else:
            target = len(colors) + random.randint(1, 4)
        generic = max(target - len(colors), 0)
        pips = "".join(f"{{{c}}}" for c in colors)
        return (f"{{{generic}}}" if generic or not pips else "") + pips


@dataclass
class GeneratedCard:
    card: dict
    raw: str
    forced: bool


class ConstrainedGenerator:
    def __init__(self, model, tokenizer, batch_size=64, max_rounds=8):
        """batch_size y max_rounds fijan cuántas cartas libres se generan como mucho
        antes de pasar al modo forzado (en CPU conviene bajarlos)."""
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_rounds = max_rounds
        self.marker_ids = {
            t: tokenizer.convert_tokens_to_ids(t) for t in [*FIELDS.values(), END]
        }

    def _sample(self, prompt, n, temperature, stops, max_new_tokens=256):
        """Continúa `prompt` n veces hasta uno de los marcadores `stops`.

        Devuelve pares (texto generado sin el marcador final, marcador o None).
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            max_new_tokens=max_new_tokens,
            num_return_sequences=n,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=[self.marker_ids[s] for s in stops],
        )
        results = []
        for seq in outputs[:, inputs["input_ids"].shape[1] :]:
            ids = seq.tolist()
            stop = None
            for i, tok in enumerate(ids):
                marker = next((s for s in stops if self.marker_ids[s] == tok), None)
                if marker:
                    ids, stop = ids[:i], marker
                    break
            text = self.tokenizer.decode(ids, skip_special_tokens=False)
            results.append((text.replace(self.tokenizer.pad_token, "").strip(), stop))
        return results

    def sample_free(
        self, constraints, temperature, n=1, batch_size=None, max_rounds=None
    ):
        batch_size = batch_size or self.batch_size
        max_rounds = max_rounds or self.max_rounds
        prefix = START
        if constraints.name:
            # Se cierra el campo con el marcador siguiente para que el modelo no
            # alargue el nombre. Las tierras no tienen coste: pasan directamente al tipo.
            next_field = "type_line" if constraints.wants_land() else "mana_cost"
            prefix += f" {FIELDS['name']} {constraints.name} {FIELDS[next_field]}"
        accepted: dict[str, GeneratedCard] = {}
        for _ in range(max_rounds):
            for text, stop in self._sample(prefix, batch_size, temperature, [END]):
                if stop != END:
                    continue
                raw = f"{prefix} {text} {END}"
                card = text_to_card(raw)
                if constraints.matches(card):
                    accepted.setdefault(raw, GeneratedCard(card, raw, forced=False))
            if len(accepted) >= n:
                break
        return list(accepted.values())[:n]

    def sample_forced(self, constraints, temperature, candidates=16) -> GeneratedCard:
        all_markers = list(self.marker_ids)
        text = f"{START} {FIELDS['name']}"
        if constraints.name:
            text += f" {constraints.name}"
        else:
            name, _ = self._sample(text, 1, temperature, all_markers)[0]
            text += f" {name}"

        if not constraints.wants_land():
            text += f" {FIELDS['mana_cost']}"
            options = [
                c for c, _ in self._sample(text, candidates, temperature, all_markers)
            ]
            cost = next((c for c in options if constraints.cost_ok(c)), None)
            text += f" {cost or constraints.fallback_cost()}"

        text += f" {FIELDS['type_line']}"
        if constraints.card_type:
            text += f" {constraints.card_type}"
            if constraints.subtype:
                text += f" — {constraints.subtype}"

        # Resto de la carta: varias continuaciones y nos quedamos con una que cumpla
        # todo (p. ej. que una tierra produzca los colores pedidos).
        if constraints.rarity:
            stops = [FIELDS["rarity"], END]
            ending = f" {FIELDS['rarity']} {constraints.rarity} {END}"
        else:
            stops, ending = [END], f" {END}"
        options = [
            f"{text} {rest}{ending}"
            for rest, _ in self._sample(text, candidates, temperature, stops)
        ]
        raw = next(
            (o for o in options if constraints.matches(text_to_card(o))), options[0]
        )
        return GeneratedCard(text_to_card(raw), raw, forced=True)

    def generate(self, constraints: CardConstraints, n=3, temperature=0.8):
        if constraints.is_empty():
            # Sin restricciones casi todas valen: basta con lotes pequeños.
            cards = self.sample_free(constraints, temperature, n, n + 2, max_rounds=3)
        else:
            cards = self.sample_free(constraints, temperature, n)
        while len(cards) < n:
            cards.append(self.sample_forced(constraints, temperature))
        return cards
