"""Card generation with optional constraints (name, colors, type, rarity...).

Works in any language of unprinted.lang (that of the cards the model generates).

GPT-2 generates from left to right and the fields have a fixed order (name, cost, type,
text, rarity), so a prefix is not enough. Two strategies are combined:

1. Free sampling + filtering: whole cards are generated in batches and those that
   satisfy the constraints are kept. They are the most coherent ones, because the model
   writes the name "knowing" the rest of the card.
2. Forced generation field by field, if filtering does not yield enough: in each field
   we insert what the user asks for (or pick one of several candidates that satisfies
   it) and the model continues from there.
"""

import random
import re
from dataclasses import dataclass

from unprinted.data.format import END, FIELDS, START, format_colors, text_to_card
from unprinted.lang import DEFAULT_LANG, get_language

COLOR_ORDER = "WUBRG"
RARITIES = ["common", "uncommon", "rare", "mythic"]

_SYMBOL = re.compile(r"\{([^}]+)\}")


def cost_colors(cost: str) -> set[str]:
    """Colors of a mana cost, including hybrids ({G/W} -> {G, W})."""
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
    """Card types in the language `lang`, to choose from in the demo."""
    return list(get_language(lang).card_types.values())


def land_colors(text: str, lang: str = DEFAULT_LANG) -> set[str]:
    """Colors of the mana a land produces ("{T}: Add {R} or {G}.")."""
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
    # None = any color; set() = colorless.
    colors: set[str] | None = None
    mana_value: int | None = None
    card_type: str = ""
    subtype: str = ""
    rarity: str = ""
    # Language of the cards: that of card_type, subtype and the generated text.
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
            # Lands have no cost: their color is that of the mana they produce.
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
        """A cost that satisfies the constraints, in case the model does not propose one."""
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
        """batch_size and max_rounds set the maximum number of free cards generated
        before falling back to forced mode (lower them on CPU)."""
        self.model = model
        self.tokenizer = tokenizer
        self.has_colors = FIELDS["colors"] in tokenizer.get_vocab()
        self.batch_size = batch_size
        self.max_rounds = max_rounds
        markers = [v for k, v in FIELDS.items() if self.has_colors or k != "colors"]
        self.marker_ids = {
            t: tokenizer.convert_tokens_to_ids(t) for t in [*markers, END]
        }

    def _sample(self, prompt, n, temperature, stops, max_new_tokens=256):
        """Continues `prompt` n times until one of the `stops` markers.

        Returns pairs (generated text without the final marker, marker or None).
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
        if self.has_colors and constraints.colors is not None:
            prefix += f" {FIELDS['colors']} {format_colors(constraints.colors)} {FIELDS['name']}"
        if constraints.name:
            # The field is closed with the next marker so that the model does not
            # extend the name. Lands have no cost: they go straight to the type.
            next_field = "type_line" if constraints.wants_land() else "mana_cost"
            if FIELDS["name"] not in prefix:
                prefix += f" {FIELDS['name']}"
            prefix += f" {constraints.name} {FIELDS[next_field]}"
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
        if self.has_colors:
            if constraints.colors is not None:
                text = f"{START} {FIELDS['colors']} {format_colors(constraints.colors)} {FIELDS['name']}"
            else:
                color, _ = self._sample(
                    f"{START} {FIELDS['colors']}", 1, temperature, all_markers
                )[0]
                text = f"{START} {FIELDS['colors']} {color} {FIELDS['name']}"
        else:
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

        # Rest of the card: several continuations, and we keep one that satisfies
        # everything (e.g. that a land produces the requested colors).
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
            # Without constraints almost all are valid: small batches are enough.
            cards = self.sample_free(constraints, temperature, n, n + 2, max_rounds=3)
        else:
            cards = self.sample_free(constraints, temperature, n)
        while len(cards) < n:
            cards.append(self.sample_forced(constraints, temperature))
        return cards
