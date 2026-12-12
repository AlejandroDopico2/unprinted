"""Normalización de texto y serialización de cartas a una secuencia para los modelos."""

import re

# Marcadores de campo. El orden de FIELDS es el orden en que se serializa la carta:
# coste y tipo van antes del texto para que el texto quede condicionado por ellos.
START, END = "<START>", "<END>"
FIELDS = {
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

# Las cartas se refieren a sí mismas por su nombre ("El Relámpago hace 3 puntos...").
# Lo sustituimos por "~" (la convención de Scryfall) para que el modelo no tenga que
# copiar el nombre y no se confunda con el marcador <NAME>.
SELF_REF = "~"

_CHAR_MAP = str.maketrans(
    {
        " ": "\n",
        "―": "—",  # raya horizontal -> raya
        "–": "—",
        "−": "-",  # signo menos de los planeswalkers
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


# Algunas impresiones en español vienen con las habilidades pegadas
# ("Encantar criatura.La criatura encantada..."): falta el salto de línea.
# El texto Oracle en inglés no tiene ese problema.
_GLUED_ABILITIES = re.compile(r"(?<=[a-záéíóúñ)])\.(?=[A-ZÁÉÍÓÚÑ¿¡{])")


def normalize_rules_text(text: str | None, fix_glued: bool = True) -> str:
    text = normalize(text)
    return _GLUED_ABILITIES.sub(".\n", text) if fix_glued else text


def normalize_type_line(text: str | None) -> str:
    # Algunas impresiones usan un guion en lugar de la raya: "Criatura - Elfo".
    return re.sub(r"\s+-\s+", " — ", normalize(text))


def short_name(name: str) -> str:
    """Cómo se nombra a sí misma una carta en su texto.

    Las legendarias con coma usan solo la primera parte: "Geralf, Visionary Stitcher"
    se refiere a sí mismo como "Geralf". El resto, con el nombre completo.
    """
    short = name.split(",")[0].strip()
    return short if "," in name and len(short) > 2 else name


def replace_self_references(text: str, name: str) -> str:
    """Sustituye el nombre de la carta (y el nombre corto de legendarios) por "~"."""
    if not name:
        return text
    text = text.replace(name, SELF_REF)
    short = short_name(name)
    if short != name:
        text = re.sub(rf"(?<!\w){re.escape(short)}(?!\w)", SELF_REF, text)
    return text


def card_fields(card: dict) -> dict[str, str]:
    """Campos de una carta procesada (ver data/build.py), ya listos para serializar."""
    pt = ""
    if card.get("power") or card.get("toughness"):
        pt = f"{card.get('power', '')}/{card.get('toughness', '')}"
    return {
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
    """Inversa (tolerante) de card_to_text, para parsear lo que genera un modelo."""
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
