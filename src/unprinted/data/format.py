"""Text normalization and serialization of cards into a sequence for the models."""

import re

# Field markers. The order of FIELDS is the order in which the card is serialized: cost
# and type go before the text so that the text is conditioned on them.
START, END = "<START>", "<END>"
FIELDS = {
    "colors": "<COLORS>",
    "name": "<NAME>",
    "mana_cost": "<COST>",
    "type_line": "<TYPE>",
    "pt": "<PT>",
    "loyalty": "<LOYALTY>",
    "defense": "<DEFENSE>",
    "text": "<TEXT>",
    "rarity": "<RARITY>",
}
SPECIAL_TOKENS = [START, END, *FIELDS.values()]

COLOR_ORDER = "WUBRG"

# Cards refer to themselves by name ("Lightning Bolt deals 3 damage..."). We replace it
# with "~" (Scryfall's convention) so that the model does not have to copy the name and
# does not confuse it with the <NAME> marker.
SELF_REF = "~"

_CHAR_MAP = str.maketrans(
    {
        "\u2028": "\n",  # Unicode line separator
        "―": "—",  # horizontal bar -> em dash
        "–": "—",
        "−": "-",  # minus sign on planeswalkers
        "«": '"',
        "»": '"',
        "“": '"',
        "”": '"',
        "’": "'",
        "\xa0": " ",
    }
)


def normalize(text: str | None) -> str:
    if not text:
        return ""
    text = text.translate(_CHAR_MAP)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n+ *", "\n", text)
    return text.strip()


# Some Spanish printings come with their abilities glued together
# ("Encantar criatura.La criatura encantada..."): the line break is missing.
# The English Oracle text does not have this problem.
_GLUED_ABILITIES = re.compile(r"(?<=[a-záéíóúñ)])\.(?=[A-ZÁÉÍÓÚÑ¿¡{])")


def normalize_rules_text(text: str | None, fix_glued: bool = True) -> str:
    text = normalize(text)
    return _GLUED_ABILITIES.sub(".\n", text) if fix_glued else text


def normalize_type_line(text: str | None) -> str:
    # Some printings use a hyphen instead of the dash: "Criatura - Elfo".
    return re.sub(r"\s+-\s+", " — ", normalize(text))


def short_name(name: str) -> str:
    """How a card refers to itself in its text.

    Legendary cards with a comma use only the first part: "Geralf, Visionary Stitcher"
    calls himself "Geralf". The rest use the full name.
    """
    short = name.split(",")[0].strip()
    return short if "," in name and len(short) > 2 else name


def replace_self_references(text: str, name: str) -> str:
    """Replaces the card name (and the short name of legendary cards) with "~"."""
    if not name:
        return text
    text = text.replace(name, SELF_REF)
    short = short_name(name)
    if short != name:
        text = re.sub(rf"(?<!\w){re.escape(short)}(?!\w)", SELF_REF, text)
    return text


def card_fields(card: dict) -> dict[str, str]:
    """Fields of a processed card (see data/build.py), ready to be serialized."""
    pt = ""
    if card.get("power") or card.get("toughness"):
        pt = f"{card.get('power', '')}/{card.get('toughness', '')}"

    if card.get("colors"):
        colors = format_colors(card.get("colors"))
    elif card.get("color_identity") and not card.get("mana_cost"):
        colors = format_colors(card["color_identity"])
    elif card.get("mana_cost"):
        pips = [
            c
            for sym in re.findall(r"\{([^}]+)\}", card["mana_cost"])
            for c in sym.split("/")
        ]
        colors = format_colors(pips)
    else:
        colors = "C"

    return {
        "colors": colors,
        "name": card.get("name", ""),
        "mana_cost": card.get("mana_cost", ""),
        "type_line": card.get("type_line", ""),
        "pt": pt,
        "loyalty": card.get("loyalty", ""),
        "defense": card.get("defense", ""),
        "text": replace_self_references(card.get("text", ""), card.get("name", "")),
        "rarity": card.get("rarity", ""),
    }


def card_to_text(card: dict) -> str:
    fields = card_fields(card)
    parts = [START]
    for key, marker in FIELDS.items():
        if fields[key]:
            parts += [marker, fields[key]]
    parts.append(END)
    return " ".join(parts)


_FIELD_RE = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS) + ")")


def text_to_card(text: str) -> dict[str, str]:
    """(Lenient) inverse of card_to_text, to parse what a model generates."""
    marker_to_key = {v: k for k, v in FIELDS.items()}
    card: dict[str, str] = {}
    key = None
    for piece in _FIELD_RE.split(text):
        if piece in marker_to_key:
            key = marker_to_key[piece]
        elif piece == END:
            break
        elif piece == START:
            key = None
        elif key and piece.strip():
            card[key] = piece.strip()
    if "text" in card and card.get("name"):
        card["text"] = card["text"].replace(SELF_REF, short_name(card["name"]))
    return card


def format_colors(colors: list[str]) -> str:
    if not colors:
        return "C"

    ordered = "".join(c for c in COLOR_ORDER if c in colors)
    if not ordered:
        return "C"

    return ordered
